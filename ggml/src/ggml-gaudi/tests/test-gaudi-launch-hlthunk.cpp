/*
 * Copyright (c) 2023-2026 The ggml authors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

// test-gaudi-launch-hlthunk.cpp — the real launcher (H3 A6) against the CI
// stub: factory dispatch, kernel-ELF upload-once caching, and the journaled
// per-op launch sequence (TCL writes + CP_DMA + SOB). Numeric ADD execution
// stays card-only by design — the stub deliberately does not model TPCs.

#include "../gaudi-launch.h"

// h237: gaudi_build() is a header template over real ggml_tensor operands;
// the descriptor fold (type/ne -> gaudi_tensor_view) is the only thing this
// file needs from ggml, and the target already links it.
#include "ggml.h"

#include "../gaudi-hlthunk-shim.h"
#include "../gaudi-qids.h"
#include "../gaudi-scal-sync.h"  // S26 item 0: the fence-value predicates
#include "../gaudi-timing.h"
#include "../gaudi-tpc-elf.h"
#include "../test_stubs/hlthunk_stub_journal.h"
// vendored HabanaLabs uapi layout: anonymous struct/union members trip
// -Wpedantic; suppress at the include, keep the file upstream-verbatim
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#endif
#include "../vendor/gaudi2_packets.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <gtest/gtest.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace ggml::gaudi;

std::string stub_module_path() {
    if (const char * p = getenv("GGML_GAUDI_STUB_SO")) {
        return p;
    }
    char    buf[4096];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) {
        return "libggml-gaudi-stub.so";
    }
    buf[n] = '\0';
    std::string path(buf);
    return path.substr(0, path.find_last_of('/') + 1) + "libggml-gaudi-stub.so";
}

struct stub_journal_api {
    decltype(&ggml_gaudi_stub_journal_count) count;
    decltype(&ggml_gaudi_stub_journal_get)   get;
    decltype(&ggml_gaudi_stub_journal_reset) reset;
};

uint32_t count_opcodes(const ggml_gaudi_stub_journal_entry * e, uint8_t opcode) {
    const uint32_t n = e->num_packets < GGML_GAUDI_STUB_JOURNAL_MAX_PACKETS ? e->num_packets :
                                                                                 GGML_GAUDI_STUB_JOURNAL_MAX_PACKETS;
    uint32_t c = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (e->opcodes[i] == opcode) {
            c++;
        }
    }
    return c;
}

// N1: per-partition sync objects. Six partitions on one dcore must never
// share an SOB — that is the sustained-load reset the perf suite still hits
// (h4-notes §7/§8) — and the base must follow the submitting QMAN's dcore,
// because an SM may only be messaged from its own dcore (§17.2).
TEST(GaudiSoAddr, PerPartitionSlotsAreDistinctPerDcore) {
    EXPECT_EQ(gaudi_so_addr(0, 0), 0xFC1006D8u) << "dcore0 slot0 is the captured SO";
    EXPECT_EQ(gaudi_so_addr(0, 1), 0xFC1006E0u) << "slot stride is 8 B";
    EXPECT_EQ(gaudi_so_addr(0, 5), 0xFC1006D8u + 5u * 8u);
    EXPECT_EQ(gaudi_so_addr(1, 0), 0xFC3006D8u) << "one OBJS block (0x200000) per dcore";
    EXPECT_EQ(gaudi_so_addr(3, 5), 0xFC7006D8u + 5u * 8u);
    // out-of-range dcore (the dead 25th TPC) clamps to dcore0
    EXPECT_EQ(gaudi_so_addr(7, 0), 0xFC1006D8u);

    for (uint32_t i = 0; i < 6; ++i) {
        for (uint32_t j = i + 1; j < 6; ++j) {
            EXPECT_NE(gaudi_so_addr(0, i), gaudi_so_addr(0, j))
                << "partitions " << i << " and " << j << " share an SOB";
        }
    }
}


class HlthunkLauncherTest : public ::testing::Test {
  protected:
    void SetUp() override {
        setenv("GGML_GAUDI_FAKE", stub_module_path().c_str(), 1);
        setenv("GGML_GAUDI_KERNEL_PATH", GAUDI_KERNEL_ELF_DIR, 1);
        // These cases pin the per-op CS path (one submit + wait per launch, one
        // SB marker per partition, one staging copy per launch). The S11 batch
        // pass is the launcher's default since 2026-10-28 and defers the submit
        // to synchronize(), so opt out explicitly here.
        setenv("GGML_GAUDI_BATCH", "0", 1);
        // ... and they pin the partition *mechanism*, so the S13 chunk diet
        // (which scales the partition count down for elementwise kernels) is
        // off here: the policy is measured on the card, its mechanics are what
        // these cases assert.
        setenv("GGML_GAUDI_MIN_ITEMS_PER_PART", "0", 1);
        ASSERT_TRUE(gaudi_hlthunk_load());

        if (!journal.count) {
            void * h = dlopen(gaudi_hlthunk_loaded_path(), RTLD_NOLOAD | RTLD_NOW);
            ASSERT_NE(h, nullptr);
            journal.count = (decltype(journal.count)) dlsym(h, "ggml_gaudi_stub_journal_count");
            journal.get   = (decltype(journal.get)) dlsym(h, "ggml_gaudi_stub_journal_get");
            journal.reset = (decltype(journal.reset)) dlsym(h, "ggml_gaudi_stub_journal_reset");
            ASSERT_NE(journal.count, nullptr);
            ASSERT_NE(journal.get, nullptr);
            ASSERT_NE(journal.reset, nullptr);
        }
        journal.reset();
    }

    static stub_journal_api journal;
};

stub_journal_api HlthunkLauncherTest::journal = {};

// h237: the h234 sync(...) tag is a *fold* input, not an operand. It must set
// gaudi_launch_desc::sync and leave n_inputs/n_outputs/parts_hint/tensors
// untouched. This launcher has no device (device_fd() == -1), so gaudi_build()
// takes the raw-address path and never reaches the shim; launch()/synchronize()
// are inert because the descriptor alone is what the test asserts.
class inert_launcher : public launcher {
  public:
    int launch(const gaudi_launch_desc &) override { return 0; }
    int synchronize() override { return 0; }
    int device_fd() const override { return -1; }
};

// gaudi_build()'s own compile-time guard (gaudi-launch.h) is
//   static_assert(((desc_is_sync<Ts>::value ? 1 : 0) + ... + 0) <= 1,
//                 "gaudi_build: at most one sync tag");
// A failing static_assert cannot be exercised from a passing test, so pin the
// fold it is written against instead. If sync ever started consuming a tensor
// slot (desc_is_in/out), or stopped being counted as sync, this stops compiling.
template <typename... Ts>
constexpr uint32_t sync_tags_in_pack = ((desc_is_sync<Ts>::value ? 1u : 0u) + ... + 0u);
// The header's predicate, spelled the same way:
template <typename... Ts>
constexpr bool at_most_one_sync_tag = sync_tags_in_pack<Ts...> <= 1;
static_assert(at_most_one_sync_tag<sync_operand>, "one sync tag is legal");
static_assert(!at_most_one_sync_tag<sync_operand, sync_operand>,
              "a two-sync-tag pack must fail gaudi_build's <= 1 guard");
static_assert(sync_tags_in_pack<in_operand<trim_src>, hint_operand, sync_operand> == 1,
              "in()/hint() must not be counted as sync tags");

TEST(GaudiLaunchBuild, SyncTagFoldsWithoutChangingTheOperandPack) {
    inert_launcher l;

    // Two host tensors. With fd == -1 gaudi_tensor_addr() returns tensor->data
    // verbatim, so no ggml context, allocator or device is needed.
    float       in_data[8]  = {};
    float       out_data[4] = {};
    ggml_tensor t = {};
    t.type        = GGML_TYPE_F32;
    t.ne[0] = 8;
    t.ne[1] = t.ne[2] = t.ne[3] = 1;
    t.data  = in_data;
    ggml_tensor t2 = {};
    t2.type        = GGML_TYPE_F32;
    t2.ne[0] = 4;
    t2.ne[1] = t2.ne[2] = t2.ne[3] = 1;
    t2.data  = out_data;

    const launch_space space = { { 64, 0, 0, 0, 0 } };

    const gaudi_launch_desc desc_a = gaudi_build(l, "k", space, in(&t), out(&t2), hint(3));

    gaudi_sync_cfg cfg = {};
    cfg.mode           = 1;
    cfg.n_records      = 2;
    cfg.patch_carry    = 1;
    cfg.rec[0]         = { 0xA0000000ull, 64, 4 };
    cfg.rec[1]         = { 0xA0001000ull, 128, 2 };
    const gaudi_launch_desc desc_b =
        gaudi_build(l, "k", space, in(&t), out(&t2), hint(3), sync(cfg));

    // The operand pack is identical: the tag consumes no slot and changes no
    // count. Pin the values as well, so a pair of all-zero descriptors cannot
    // make the comparison vacuous.
    EXPECT_EQ(desc_a.n_inputs, 1u);
    EXPECT_EQ(desc_a.n_outputs, 1u);
    EXPECT_EQ(desc_a.parts_hint, 3u);
    EXPECT_EQ(desc_b.n_inputs, 1u);
    EXPECT_EQ(desc_b.n_outputs, 1u);
    EXPECT_EQ(desc_b.parts_hint, 3u);
    EXPECT_EQ(desc_a.n_inputs, desc_b.n_inputs);
    EXPECT_EQ(desc_a.n_outputs, desc_b.n_outputs);
    EXPECT_EQ(desc_a.parts_hint, desc_b.parts_hint);
    for (int i = 0; i < GAUDI_MAX_TENSORS; i++) {
        ASSERT_EQ(0, memcmp(&desc_a.tensors[i], &desc_b.tensors[i], sizeof(gaudi_tensor_view)))
            << "sync() changed tensor slot " << i;
    }
    EXPECT_EQ(desc_a.tensors[0].device_addr, (uint64_t) in_data);
    EXPECT_EQ(desc_a.tensors[0].element_size, 4u);
    EXPECT_EQ(desc_a.tensors[0].dims[0], 8u);
    EXPECT_EQ(desc_a.tensors[1].device_addr, (uint64_t) out_data);
    EXPECT_EQ(desc_a.tensors[1].dims[0], 4u);
    EXPECT_EQ(desc_a.tensors[2].device_addr, 0u) << "hint() must not consume a slot";

    // Only the sync record moves: desc_a keeps the launcher's own policy
    // (all-zero = mode 0), desc_b carries every field the caller set.
    EXPECT_EQ(desc_a.sync.mode, 0u) << "all-zero sync means the launcher's records";
    EXPECT_EQ(desc_a.sync.n_records, 0u);
    EXPECT_EQ(desc_a.sync.patch_carry, 0u);
    EXPECT_EQ(desc_a.sync.rec[0].va, 0u);

    EXPECT_EQ(desc_b.sync.mode, cfg.mode);
    EXPECT_EQ(desc_b.sync.n_records, cfg.n_records);
    EXPECT_EQ(desc_b.sync.patch_carry, cfg.patch_carry);
    for (int i = 0; i < 3; i++) {
        EXPECT_EQ(desc_b.sync.rec[i].va, cfg.rec[i].va) << "rec[" << i << "].va";
        EXPECT_EQ(desc_b.sync.rec[i].elems, cfg.rec[i].elems) << "rec[" << i << "].elems";
        EXPECT_EQ(desc_b.sync.rec[i].es, cfg.rec[i].es) << "rec[" << i << "].es";
    }
}

// The kernel .text upload is the one LIN_DMA a launch path is not allowed to
// confuse with the CB staging copy; identify it by the ELF's text size so the
// staging assertion stays exact as the image is packed smaller (GGML_GAUDI_
// IMG_SLOT, 64 B by default).
static uint32_t expected_kernel_text_size() {
    const std::string elf_path = std::string(GAUDI_KERNEL_ELF_DIR) + "/add_f32_gaudi2.o";
    FILE *            f        = fopen(elf_path.c_str(), "rb");
    if (f == nullptr) {
        return 0;
    }
    fseek(f, 0, SEEK_END);
    std::vector<uint8_t> buf((size_t) ftell(f));
    fseek(f, 0, SEEK_SET);
    const size_t got = fread(buf.data(), 1, buf.size(), f);
    fclose(f);
    if (got != buf.size()) {
        return 0;
    }
    tpc_elf     probe;
    std::string err;
    return load_tpc_elf(buf.data(), buf.size(), probe, err) ? probe.tpc_binary_size : 0;
}

TEST_F(HlthunkLauncherTest, LaunchSequenceJournaledAndUploadHappensOnce) {
    // single-CTA form: one CB per launch(), which the journal contract below
    // asserts. Partitioning is covered by PartitionedLaunchUsesOneCbPerTpc.
    setenv("GGML_GAUDI_TPC_PARTS", "1", 1);
    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    ASSERT_NE(l, nullptr);

    // operand VAs from the stub pool, like the backend's device buffers
    gaudi_launch_desc d = {};
    d.kernel_name        = "ggml_add_f32";
    d.index_space[0]     = 64;  // 4096 elements / 64 lanes per work item
    d.n_inputs           = 2;
    d.n_outputs          = 1;
    for (int i = 0; i < 3; i++) {
        d.tensors[i].device_addr  = 0xA0000000ull + (uint64_t) i * 0x100000;
        d.tensors[i].dims[0]      = 4096;
        d.tensors[i].element_size = 4;
    }

    ASSERT_EQ(l->launch(d), 0);
    ASSERT_EQ(l->launch(d), 0);
    EXPECT_EQ(l->synchronize(), 0);
    l->debug_dump();

    // expected ELF .text size (what the kernel upload LIN_DMA carries)
    tpc_elf    probe;
    std::string err;
    const std::string elf_path = std::string(GAUDI_KERNEL_ELF_DIR) + "/add_f32_gaudi2.o";
    FILE *           f         = fopen(elf_path.c_str(), "rb");
    ASSERT_NE(f, nullptr);
    fseek(f, 0, SEEK_END);
    std::vector<uint8_t> buf(ftell(f));
    fseek(f, 0, SEEK_SET);
    ASSERT_EQ(fread(buf.data(), 1, buf.size(), f), buf.size());
    fclose(f);
    ASSERT_TRUE(load_tpc_elf(buf.data(), buf.size(), probe, err)) << err;

    // Journal (§24 contract): one kernel-.text upload; per launch one LIN_DMA
    // CB that stages the TPC program into SRAM and one SRAM CB carrying the
    // five descriptor packets (4 WREG_32 + 1 WREG_BULK + the final execute
    // WREG_32). TPC launches use the direct-CS form, not the sched-ARC
    // envelope, and there is no completion-DB init.
    uint32_t uploads = 0, launches = 0, copies = 0;
    for (uint32_t i = 0; i < journal.count(); i++) {
        const ggml_gaudi_stub_journal_entry * e = journal.get(i);
        ASSERT_NE(e, nullptr);
        if (count_opcodes(e, PACKET_WREG_BULK) == 1) {
            EXPECT_EQ(e->sched_arc, 0u) << "TPC launches use the direct-CS form";
            EXPECT_EQ(count_opcodes(e, PACKET_WREG_32), 5u)
                << "icache hi/lo, qm_tensor_0, tpc_cmd, tpc_execute";
            EXPECT_EQ(count_opcodes(e, PACKET_CP_DMA), 0u);
            launches++;
        } else if (count_opcodes(e, PACKET_LIN_DMA) == 1) {
            if (e->lin_dma_size == probe.tpc_binary_size) {
                uploads++;
            } else {
                copies++;  // launch-CB staging copy
            }
        } else {
            ADD_FAILURE() << "unexpected CB in the launch path";
        }
    }
    EXPECT_EQ(uploads, 1u) << "kernel ELF must upload once across launches";
    EXPECT_EQ(launches, 2u);
    EXPECT_EQ(copies, 2u) << "one CB staging copy per launch";
}

TEST_F(HlthunkLauncherTest, UnknownKernelFailsCleanly) {
    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    ASSERT_NE(l, nullptr);

    gaudi_launch_desc d = {};
    d.kernel_name    = "ggml_nonexistent_f32";
    d.n_inputs       = 1;
    d.n_outputs      = 1;
    EXPECT_EQ(l->launch(d), -1);
}

// §27.5: the index space is split across dcore0's TPCs the way the HCK test
// core does it (one CB per TPC, tid_base = slice start). The stub's device has
// no partition cap, so GGML_GAUDI_TPC_PARTS is the deterministic input here.
TEST_F(HlthunkLauncherTest, PartitionedLaunchUsesOneCbPerTpc) {
    setenv("GGML_GAUDI_TPC_PARTS", "2", 1);
    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    ASSERT_NE(l, nullptr);

    gaudi_launch_desc d = {};
    d.kernel_name        = "ggml_add_f32";
    d.index_space[0]     = 8;  // 8 work items -> 2 partitions of 4
    d.n_inputs           = 2;
    d.n_outputs          = 1;
    for (int i = 0; i < 3; i++) {
        d.tensors[i].device_addr  = 0xA0000000ull + (uint64_t) i * 0x100000;
        d.tensors[i].dims[0]      = 512;
        d.tensors[i].element_size = 4;
    }

    ASSERT_EQ(l->launch(d), 0);

    // count the launch CBs and their queues: dcore0 TPC0/TPC1 = qid 20/24
    uint32_t launches = 0;
    uint32_t q20 = 0, q24 = 0;
    for (uint32_t i = 0; i < journal.count(); i++) {
        const ggml_gaudi_stub_journal_entry * e = journal.get(i);
        ASSERT_NE(e, nullptr);
        if (count_opcodes(e, PACKET_WREG_BULK) == 1) {
            launches++;
            q20 += e->qid == 20;
            q24 += e->qid == 24;
        }
    }
    EXPECT_EQ(launches, 2u) << "one CB per TPC partition";
    EXPECT_EQ(q20, 1u) << "partition 0 runs on TPC0 (qid 20)";
    EXPECT_EQ(q24, 1u) << "partition 1 runs on TPC1 (qid 24)";
    unsetenv("GGML_GAUDI_TPC_PARTS");
}

// A launch CB must carry NO sync-object update at all. The descriptor's SO
// word is a 15-bit counter; the old "+1" form (0x80000001) grew the object by
// one per partition per launch, and per-op mode reuses slots 0..5, so at
// 32,768 launches the SM raised "calculated SO value overflow/underflow" and
// reset the device (measured 2026-10-30; BATCH=0 died of it). The launcher
// waits on CS seqs and memory words, never on the SO, so the descriptor now
// writes 0 and the per-CB "reset" packet — which never reset anything
// (msg_short mode 0 is not "set") — is gone. Nothing in a launch CB may write
// a sync object, or the counter comes back.
TEST_F(HlthunkLauncherTest, LaunchCbWritesNoSyncObject) {
    setenv("GGML_GAUDI_TPC_PARTS", "2", 1);
    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    ASSERT_NE(l, nullptr);

    gaudi_launch_desc d = {};
    d.kernel_name        = "ggml_add_f32";
    d.index_space[0]     = 8;  // 8 work items -> 2 partitions of 4
    d.n_inputs           = 2;
    d.n_outputs          = 1;
    for (int i = 0; i < 3; i++) {
        d.tensors[i].device_addr  = 0xA0000000ull + (uint64_t) i * 0x100000;
        d.tensors[i].dims[0]      = 512;
        d.tensors[i].element_size = 4;
    }

    auto launch_msg_short = [&] {
        uint32_t n = 0;
        for (uint32_t i = 0; i < journal.count(); i++) {
            const ggml_gaudi_stub_journal_entry * e = journal.get(i);
            if (e != nullptr && count_opcodes(e, PACKET_WREG_BULK) == 1) {
                n += count_opcodes(e, PACKET_MSG_SHORT);
            }
        }
        return n;
    };

    ASSERT_EQ(l->launch(d), 0);
    EXPECT_EQ(launch_msg_short(), 0u) << "a partition CB must not update an SOB";

    unsetenv("GGML_GAUDI_TPC_PARTS");
}

// H4 Phase 1 (S1/S3): a partitioned launch is ONE CS — both TPC chunks share
// a seq with chunk_count 2 — and ONE staging LIN_DMA covers both slots (the
// old form paid one PDMA CS per partition).
TEST_F(HlthunkLauncherTest, PartitionedLaunchIsOneCsOneStagingCopy) {
    setenv("GGML_GAUDI_TPC_PARTS", "2", 1);
    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    ASSERT_NE(l, nullptr);

    gaudi_launch_desc d = {};
    d.kernel_name        = "ggml_add_f32";
    d.index_space[0]     = 8;  // 8 work items -> 2 partitions of 4
    d.n_inputs           = 2;
    d.n_outputs          = 1;
    for (int i = 0; i < 3; i++) {
        d.tensors[i].device_addr  = 0xA0000000ull + (uint64_t) i * 0x100000;
        d.tensors[i].dims[0]      = 512;
        d.tensors[i].element_size = 4;
    }

    ASSERT_EQ(l->launch(d), 0);

    const uint32_t text_size = expected_kernel_text_size();
    uint32_t launches = 0, group_stage = 0, other_lin = 0;
    uint64_t seqs[2]  = { 0, 0 };
    for (uint32_t i = 0; i < journal.count(); i++) {
        const ggml_gaudi_stub_journal_entry * e = journal.get(i);
        ASSERT_NE(e, nullptr);
        if (count_opcodes(e, PACKET_WREG_BULK) == 1) {
            ASSERT_LT(launches, 2u);
            seqs[launches] = e->seq;
            EXPECT_EQ(e->chunk_count, 2u) << "both partitions ride one CS";
            launches++;
        } else if (count_opcodes(e, PACKET_LIN_DMA) == 1) {
            if (text_size != 0 && e->lin_dma_size == text_size) {
                other_lin++;    // the kernel-.text upload
            } else {
                group_stage++;  // one copy for both SRAM slots (S3)
                // ...and it carries only the packed CB bytes, not one fixed
                // slot per partition (GGML_GAUDI_IMG_SLOT, see the launcher's
                // granule comment: the image crosses PCIe at ~4-5 GB/s).
                EXPECT_LT(e->lin_dma_size, 2u * 0x2000u)
                    << "the launch image must be packed, not slot-aligned";
            }
        } else {
            ADD_FAILURE() << "unexpected CB in the launch path";
        }
    }
    EXPECT_EQ(launches, 2u);
    EXPECT_EQ(seqs[0], seqs[1]) << "S1: the partitions are chunks of one CS";
    EXPECT_EQ(group_stage, 1u) << "S3: one staging copy for all partitions";
    EXPECT_EQ(other_lin, 1u) << "kernel ELF still uploads once";
    unsetenv("GGML_GAUDI_TPC_PARTS");
}

// S8/S11-lite: pipeline mode submits without waiting; each in-flight launch
// stages its CBs into its own SRAM slot (visible as distinct LIN_DMA dests),
// and synchronize() drains the queue. A shared slot would let the next launch
// overwrite a CB the QMAN has not executed yet.
TEST_F(HlthunkLauncherTest, PipelinedLaunchesUseDistinctSramSlots) {
    setenv("GGML_GAUDI_TPC_PARTS", "1", 1);
    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    ASSERT_NE(l, nullptr);

    gaudi_launch_desc d = {};
    d.kernel_name        = "ggml_add_f32";
    d.index_space[0]     = 64;
    d.n_inputs           = 2;
    d.n_outputs          = 1;
    for (int i = 0; i < 3; i++) {
        d.tensors[i].device_addr  = 0xA0000000ull + (uint64_t) i * 0x100000;
        d.tensors[i].dims[0]      = 4096;
        d.tensors[i].element_size = 4;
    }

    l->set_pipeline(true);
    ASSERT_EQ(l->launch(d), 0);
    ASSERT_EQ(l->launch(d), 0);
    l->set_pipeline(false);
    ASSERT_EQ(l->synchronize(), 0) << "synchronize must drain both pipelined CSs";

    std::vector<uint64_t> stage_dsts;
    const uint32_t        text_size = expected_kernel_text_size();
    for (uint32_t i = 0; i < journal.count(); i++) {
        const ggml_gaudi_stub_journal_entry * e = journal.get(i);
        ASSERT_NE(e, nullptr);
        if (count_opcodes(e, PACKET_LIN_DMA) == 1 &&
            (text_size == 0 || e->lin_dma_size != text_size)) {
            stage_dsts.push_back(e->lin_dma_dst);
        }
    }
    ASSERT_EQ(stage_dsts.size(), 2u) << "one staging copy per launch";
    EXPECT_NE(stage_dsts[0], stage_dsts[1]) << "pipelined launches must not share an SRAM slot";
    unsetenv("GGML_GAUDI_TPC_PARTS");
}

TEST_F(HlthunkLauncherTest, SteadyStateLaunchDoesNoHostRemap) {
    // S4/S5 (h4-oracle-notes §9): an hlthunk_memory_unmap costs ~190 us on the
    // card (a device-MMU teardown), and the launch path used to map + unmap the
    // staging source and a scratch CB per launch — 384 us of a 700 us launch at
    // N=K=4096. The staging image and its LIN_DMA CB are now allocated once and
    // stay mapped, so a warm launch must not touch either ioctl at all.
    setenv("GGML_GAUDI_TPC_PARTS", "2", 1);
    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    ASSERT_NE(l, nullptr);

    gaudi_launch_desc d = {};
    d.kernel_name        = "ggml_add_f32";
    d.index_space[0]     = 8;
    d.n_inputs           = 2;
    d.n_outputs          = 1;
    for (int i = 0; i < 3; i++) {
        d.tensors[i].device_addr  = 0xA0000000ull + (uint64_t) i * 0x100000;
        d.tensors[i].dims[0]      = 512;
        d.tensors[i].element_size = 4;
    }

    ASSERT_EQ(l->launch(d), 0);  // warm: SRAM slots + the staging buffer

    timing & t = timing::get();
    t.reset();
    ASSERT_EQ(l->launch(d), 0);
    ASSERT_EQ(l->launch(d), 0);

    EXPECT_EQ(t.host_map.n, 0u) << "the staging mapping must outlive the launch";
    // every unmap site, not just the aggregate bucket: a warm launch must take
    // none of them (h4-notes §25.6 splits the bucket per call site)
    EXPECT_EQ(t.unmap.n, 0u) << "each unmap is ~190 us on the card";
    EXPECT_EQ(t.unmap_cb.n, 0u) << "no command-buffer lifetime per launch";
    EXPECT_EQ(t.unmap_stage.n, 0u) << "no staging lifetime per launch";
    EXPECT_EQ(t.unmap_copy.n, 0u) << "no per-chunk host remap";
    EXPECT_EQ(t.unmap_d2h.n, 0u) << "no readback per launch";
    EXPECT_EQ(t.build.n, 2u) << "one CB build per launch";
    EXPECT_EQ(t.stage.n, 2u) << "one staging copy per launch";
    EXPECT_EQ(t.compute.n, 2u) << "one compute CS per launch";

    // teardown releases the two long-lived mappings the launcher owns
    l.reset();
    // teardown releases two long-lived mappings: the staging image (unmap_stage)
    // and the LIN_DMA CB built over it (unmap_cb) — one each
    EXPECT_EQ(t.unmap_stage.n, 1u) << "the staging image mapping";
    EXPECT_EQ(t.unmap_cb.n, 1u) << "its LIN_DMA command buffer";

    unsetenv("GGML_GAUDI_TPC_PARTS");
}

// S26 item 0: a launch's completion value is (generation << 8) | index, and
// both fields are exactly as wide as the hardware. These are the predicates
// the launcher's arm path evaluates, so the two silent-corruption cases — an
// 8-bit index wrap inside one pass and a 7-bit generation wrap across 127
// passes — are pinned on the host, no device needed.
TEST(OrderFenceValue, IndexFitsTheEightBitField) {
    using namespace ggml::gaudi::smsync;
    EXPECT_TRUE(fence_index_fits(1));
    EXPECT_TRUE(fence_index_fits(255));
    EXPECT_TRUE(fence_index_fits(256));   // indices 0..255: 256 launches is the max
    EXPECT_FALSE(fence_index_fits(257));  // (257 - 1) & 0xFF == 0 aliases launch 0
    EXPECT_FALSE(fence_index_fits(0));    // the arm has no target without a launch
    EXPECT_EQ(fence_so_value(1, 0), 0x100u);
    EXPECT_EQ(fence_so_value(127, 255), 0x7FFFu);
    // the largest legal count encodes index 255, i.e. exactly the 15-bit field
    EXPECT_EQ(fence_so_value(127, 256 - 1), 0x7FFFu);
    // what the guard exists to prevent: index 256 wraps to the first launch
    EXPECT_EQ(fence_so_value(1, 257 - 1) & 0xFFu, 0u);
}

TEST(OrderFenceValue, GenerationWrapsAt127) {
    using namespace ggml::gaudi::smsync;
    EXPECT_EQ(fence_generation(0), 1u);
    EXPECT_EQ(fence_generation(126), 127u);
    EXPECT_EQ(fence_generation(127), 1u);
    EXPECT_FALSE(fence_generation_wrap(0));  // a fresh process starts from zeroed SOBs
    EXPECT_FALSE(fence_generation_wrap(1));
    EXPECT_FALSE(fence_generation_wrap(126));
    EXPECT_TRUE(fence_generation_wrap(127));
    EXPECT_TRUE(fence_generation_wrap(254));
    EXPECT_FALSE(fence_generation_wrap(255));
    // why the wrap needs the reset: cycle 1's last pass leaves (127 << 8) | 255,
    // which is >= every target of cycle 2 (generation 1 is 0x1xx)
    EXPECT_GT(fence_so_value(fence_generation(126), 255),
              fence_so_value(fence_generation(127), 255));
}

} // namespace
