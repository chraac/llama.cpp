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

#include "knob_env.h"
#include "../gaudi-launch.h"
#include "../gaudi-mme-desc.h"       // h1391 gap A: mme_prepare_fp16_ab offset/slot-3 bounds
#include "../gaudi-pass-table.h"  // h1357: the L10 table + the merged-MME replay apply
#include "../gaudi-pass-fold.h"   // h1493: the L10 word fold (staged host source key test)
#include "../gaudi-scal-tpc-pass.h"  // h1391 gap B: prepared_mme_to_scal (the real arm-word builder)

// h237: gaudi_build() is a header template over real ggml_tensor operands;
// the descriptor fold (type/ne -> gaudi_tensor_view) is the only thing this
// file needs from ggml, and the target already links it.
#include "ggml.h"

#include "../gaudi-hlthunk-shim.h"
#include "../gaudi-qids.h"
#include "../gaudi-scal-sync.h"  // S26 item 0: the fence-value predicates
#include "../gaudi-timing.h"
#include "../gaudi-tpc-elf.h"
#include "../gaudi-tpc-desc.h"  // h1317 Item 36: the launch form + build_program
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

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <memory>
#include <set>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace ggml::gaudi;

// h1464 A2: build_program claims prefetched engines into a caller-owned
// tpc_prefetch_pass. The direct-build launch-form tests share this test set.
tpc::tpc_prefetch_pass g_test_prefetch_pass;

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
        env_writer::setenv("GGML_GAUDI_FAKE", stub_module_path().c_str(), 1);
        env_writer::setenv("GGML_GAUDI_KERNEL_PATH", GAUDI_KERNEL_ELF_DIR, 1);
        // These cases pin the per-op CS path (one submit + wait per launch, one
        // SB marker per partition, one staging copy per launch). The S11 batch
        // pass is the launcher's default since 2026-10-28 and defers the submit
        // to synchronize(), so opt out explicitly here.
        env_writer::setenv("GGML_GAUDI_BATCH", "0", 1);
        // h455: the kernel-ELF/LUT cache is now per-fd and process-wide, and
        // every stub launcher in this file reports the same fd. A shared cache
        // would let an earlier test's upload satisfy a later test, which is why
        // the "uploads once" assertions need the per-launcher cache. This is
        // the same knob the card A/B uses as its control.
        env_writer::setenv("GGML_GAUDI_KERNEL_CACHE", "0", 1);
        // ... and they pin the partition *mechanism*, so the S13 chunk diet
        // (which scales the partition count down for elementwise kernels) is
        // off here: the policy is measured on the card, its mechanics are what
        // these cases assert.
        env_writer::setenv("GGML_GAUDI_MIN_ITEMS_PER_PART", "0", 1);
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

// h1357: flush_pass() is the claim's pass-isolation hook. Its default must be a
// no-op so a launcher with no pending pass (the mock, or this inert one) keeps
// every non-batch path unchanged: the claim asks it before its cast and after
// its trim, and a mock that answered non-zero would make the claim fall back.
TEST(GaudiLaunchBuild, FlushPassDefaultIsAnInertZero) {
    inert_launcher l;
    EXPECT_EQ(l.flush_pass(), 0);
    EXPECT_EQ(l.flush_pass(), 0) << "the default flush must stay side-effect free";
}

// h1400: the K=2 cumulative pair's arena reservation hooks. A launcher with
// no batch arena (the mock, this inert one) must answer zero bytes per op and
// accept any reservation, so the pair path is unchanged where it does not
// implement them.
TEST(GaudiLaunchBuild, BatchArenaReservationDefaultsAreInert) {
    inert_launcher l;
    EXPECT_EQ(l.batch_arena_op_bytes(0), 0u);
    EXPECT_EQ(l.batch_arena_op_bytes(1), 0u);
    EXPECT_EQ(l.batch_arena_op_bytes(24), 0u);
    EXPECT_EQ(l.ensure_batch_arena(0), 0);
    EXPECT_EQ(l.ensure_batch_arena(1ull << 30), 0) << "an absent arena never refuses";
    EXPECT_EQ(l.ensure_batch_arena_lazy(0), 0);
    EXPECT_EQ(l.ensure_batch_arena_lazy(1ull << 30), 0) << "an absent arena never refuses the lazy form";
}

// h1452: the pure decision behind route C's lazy arena reservation. Three
// cases: the reservation fits (no-op, even with an open pass); it is short
// with an open pass (flush the pass, then reset); it is short with no open
// pass (reset only).
TEST(GaudiLaunchBuild, ArenaReservePlanFitsFlushesOrResets) {
    const uint64_t cap  = 48ull << 20;
    const uint64_t need = 3ull * (24ull * 0x2000ull + 8ull * 0x2000ull + (64ull << 10));
    EXPECT_EQ(arena_reserve_plan(0, cap, need, /*pass_open=*/false), arena_reserve_action::none)
        << "fits an empty arena";
    EXPECT_EQ(arena_reserve_plan(0, cap, need, /*pass_open=*/true), arena_reserve_action::none)
        << "fits with an open pass: the pass survives";
    EXPECT_EQ(arena_reserve_plan(cap - need, cap, need, /*pass_open=*/true), arena_reserve_action::none)
        << "exact fit is a no-op";
    EXPECT_EQ(arena_reserve_plan(cap - need + 1, cap, need, /*pass_open=*/true),
              arena_reserve_action::flush_reset)
        << "short with an open pass: flush then reset";
    EXPECT_EQ(arena_reserve_plan(cap - need + 1, cap, need, /*pass_open=*/false),
              arena_reserve_action::reset)
        << "short with no open pass: reset only";
    EXPECT_EQ(arena_reserve_plan(0, cap, cap + 1, /*pass_open=*/false), arena_reserve_action::reset)
        << "a need past the whole arena is short";
    EXPECT_EQ(arena_reserve_plan(cap, cap, 0xFFFFFFFFFFFFFFFFull, /*pass_open=*/true),
              arena_reserve_action::flush_reset)
        << "used + need must not wrap into a false fit";
}

// h1452: the tail-merge decision (true = skip the cut). At most 2 launches left
// (including the arriving one) with a certain count and the knob on skips the
// cut; 3 or more, an uncertain count, the knob off, or a skip already taken in
// this burst keeps the cut.
TEST(GaudiLaunchBuild, CutTailMergeDecision) {
    EXPECT_TRUE(cut_tail_merge_skip(/*knob_on=*/true, /*tail_already_merged=*/false, /*left=*/1, /*certain=*/true))
        << "1 launch left -> skip the cut";
    EXPECT_TRUE(cut_tail_merge_skip(true, false, 2, true)) << "2 launches left -> skip the cut";
    EXPECT_FALSE(cut_tail_merge_skip(true, false, 3, true)) << "3 launches left -> keep the cut";
    EXPECT_FALSE(cut_tail_merge_skip(true, false, 9, true));
    EXPECT_FALSE(cut_tail_merge_skip(true, false, 2, false)) << "uncertain keeps the cut";
    EXPECT_FALSE(cut_tail_merge_skip(true, false, 1, false));
    EXPECT_FALSE(cut_tail_merge_skip(false, false, 2, true)) << "knob off keeps the cut";
    EXPECT_FALSE(cut_tail_merge_skip(true, true, 2, true)) << "decision taken at most once per burst";
    EXPECT_FALSE(cut_tail_merge_skip(true, false, 0, true)) << "zero is not a tail";
}

// h1452: the pure burst lookahead. The F8-shaped case (two plain launches then a
// seam-claim boundary) yields 2 from the first plain node and 1 from the
// second; a longer burst yields more; an unknown node makes it uncertain; skip
// nodes cost nothing; the graph end closes the burst.
TEST(GaudiLaunchBuild, BurstLaunchLookaheadTwoPlainThenSeamClaim) {
    using k = burst_node_kind;
    const k f8[] = { k::plain_one, k::plain_one, k::boundary };
    auto    a    = burst_launch_lookahead(f8, 3, 0);
    EXPECT_EQ(a.launches_left, 2u);
    EXPECT_TRUE(a.certain);
    a = burst_launch_lookahead(f8, 3, 1);
    EXPECT_EQ(a.launches_left, 1u);
    EXPECT_TRUE(a.certain);
    a = burst_launch_lookahead(f8, 3, 2);
    EXPECT_EQ(a.launches_left, 0u);
    EXPECT_FALSE(a.certain) << "a boundary is not a countable launch here";

    const k longer[] = { k::plain_one, k::plain_one, k::plain_one, k::plain_one, k::boundary };
    a = burst_launch_lookahead(longer, 5, 0);
    EXPECT_EQ(a.launches_left, 4u) << "a longer burst yields more than 2";
    EXPECT_TRUE(a.certain);

    const k unk[] = { k::plain_one, k::plain_one, k::unknown };
    a = burst_launch_lookahead(unk, 3, 0);
    EXPECT_FALSE(a.certain) << "an unknown future node makes the count uncertain";
    a = burst_launch_lookahead(unk, 3, 0);
    EXPECT_FALSE(cut_tail_merge_skip(true, false, a.launches_left, a.certain)) << "uncertain -> keep cut";

    const k skips[] = { k::plain_one, k::skip, k::plain_one, k::boundary };
    a = burst_launch_lookahead(skips, 4, 0);
    EXPECT_EQ(a.launches_left, 2u);
    EXPECT_TRUE(a.certain);

    const k to_end[] = { k::plain_one, k::plain_one };
    a = burst_launch_lookahead(to_end, 2, 0);
    EXPECT_EQ(a.launches_left, 2u);
    EXPECT_TRUE(a.certain);

    a = burst_launch_lookahead(unk, 3, 2);
    EXPECT_FALSE(a.certain) << "an unknown current node is not a countable tail";
}

// h1452: the op-count cut condition: the old clause plus the merged-MoE graph
// exemption and the burst's tail-merge suppression.
TEST(GaudiLaunchBuild, OpCutFiresHonoursExemptionAndTailMerge) {
    EXPECT_TRUE(op_cut_fires(true, true, false, 1, 7, 7, true, /*exempt=*/false, /*tail_merged=*/false));
    EXPECT_FALSE(op_cut_fires(true, true, false, 1, 7, 7, true, /*exempt=*/true, /*tail_merged=*/false))
        << "a merged-MoE graph is exempt from the op-count cut";
    EXPECT_FALSE(op_cut_fires(true, true, false, 1, 7, 7, true, /*exempt=*/false, /*tail_merged=*/true))
        << "a merged tail keeps the cut off for the rest of the burst";
    EXPECT_FALSE(op_cut_fires(true, true, false, 1, 6, 7, true, false, false)) << "below the cut";
    EXPECT_FALSE(op_cut_fires(false, true, false, 1, 7, 7, true, false, false)) << "batch off";
    EXPECT_FALSE(op_cut_fires(true, false, false, 1, 7, 7, true, false, false)) << "cut disabled";
    EXPECT_FALSE(op_cut_fires(true, true, true, 1, 7, 7, true, false, false)) << "batched MoE op owns its pass";
    EXPECT_FALSE(op_cut_fires(true, true, false, 2, 7, 7, true, false, false)) << "prefill";
    EXPECT_FALSE(op_cut_fires(true, true, false, 1, 7, 7, false, false, false)) << "large graph";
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

// h1470: save/restore one backend knob around a test that overrides it, so an
// externally supplied value (e.g. a both-knobs-off gate) still reaches every
// other test in the binary.
struct knob_guard {
    const char * name;
    bool         had = false;
    std::string  saved;
    explicit knob_guard(const char * n) : name(n) {
        if (const char * v = ggml::gaudi::env_snapshot::instance().find(n)) {
            had   = true;
            saved = v;
        }
    }
    ~knob_guard() {
        if (had) {
            env_writer::setenv(name, saved.c_str(), 1);
        } else {
            env_writer::unsetenv(name);
        }
    }
};

TEST_F(HlthunkLauncherTest, LaunchSequenceJournaledAndUploadHappensOnce) {
    // single-CTA form: one CB per launch(), which the journal contract below
    // asserts. Partitioning is covered by PartitionedLaunchUsesOneCbPerTpc.
    // h1470: GGML_GAUDI_RESTAGE_SKIP now defaults ON and skips a byte-identical
    // restage, so this test (one CB staging copy per launch) opts out before
    // the launcher is constructed — the knob is read once there.
    knob_guard restage_guard("GGML_GAUDI_RESTAGE_SKIP");
    env_writer::setenv("GGML_GAUDI_RESTAGE_SKIP", "0", 1);
    env_writer::setenv("GGML_GAUDI_TPC_PARTS", "1", 1);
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

// h1470: GGML_GAUDI_RESTAGE_SKIP is default ON: two identical per-op launches
// stage the launch image once. The first launch copies its CB image into SRAM;
// the second finds the same ring slot holding the same bytes and skips the
// upload. The [gaudi-restage] census prints only at launcher teardown and this
// file has no observer for it, so the stub journal carries the copy count.
TEST_F(HlthunkLauncherTest, RepeatedIdenticalLaunchStagesOnce) {
    // The shipped default is what this test pins: clear ambient knob arms
    // (restored on exit) before the launcher reads them in its constructor.
    knob_guard restage_guard("GGML_GAUDI_RESTAGE_SKIP");
    knob_guard build_guard("GGML_GAUDI_BUILD_SKIP");
    knob_guard parts_guard("GGML_GAUDI_TPC_PARTS");
    env_writer::unsetenv("GGML_GAUDI_RESTAGE_SKIP");
    env_writer::unsetenv("GGML_GAUDI_BUILD_SKIP");
    env_writer::setenv("GGML_GAUDI_TPC_PARTS", "1", 1);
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

    const uint32_t text_size = expected_kernel_text_size();
    auto count_stage_copies = [&]() {
        uint32_t copies = 0;
        for (uint32_t i = 0; i < journal.count(); i++) {
            const ggml_gaudi_stub_journal_entry * e = journal.get(i);
            EXPECT_NE(e, nullptr);
            if (e != nullptr && count_opcodes(e, PACKET_LIN_DMA) == 1 &&
                (text_size == 0 || e->lin_dma_size != text_size)) {
                copies++;  // launch-CB staging copy
            }
        }
        return copies;
    };
    auto count_launches = [&]() {
        uint32_t launches = 0;
        for (uint32_t i = 0; i < journal.count(); i++) {
            const ggml_gaudi_stub_journal_entry * e = journal.get(i);
            EXPECT_NE(e, nullptr);
            if (e != nullptr && count_opcodes(e, PACKET_WREG_BULK) == 1) {
                launches++;
            }
        }
        return launches;
    };

    ASSERT_EQ(l->launch(d), 0);
    ASSERT_EQ(l->synchronize(), 0);
    const uint32_t first_copies = count_stage_copies();
    EXPECT_EQ(first_copies, 1u) << "the first launch stages its CB image once";

    journal.reset();
    ASSERT_EQ(l->launch(d), 0);
    ASSERT_EQ(l->synchronize(), 0);
    const uint32_t second_copies = count_stage_copies();
    EXPECT_EQ(second_copies, 0u) << "the second identical launch skips the byte-identical restage";
    EXPECT_EQ(count_launches(), 1u) << "the second launch still submits its compute CB";
    EXPECT_EQ(first_copies + second_copies, 1u) << "two identical launches stage once";
}

// h1317 Item 36: the scal-pass default for GGML_GAUDI_TPC_LAUNCH_FORM. The
// launcher constructor arms Synapse's vendor form as the process default when
// the scal pass is engaged; "default" restores our form, and the knob unset on
// the hlthunk route stays byte- and silence-identical. The pins drive
// tpc::build_program directly (a tiny three-tensor descriptor) so the bytes,
// not just the packet counts, are compared.

static tpc::desc launch_form_test_desc() {
    tpc::desc d = {};
    d.tensors[0]       = tpc::make_tensor_1d(0x0001001800000100ull, 64, 4);
    d.tensors[1]       = tpc::make_tensor_1d(0x0001001800000500ull, 64, 4);
    d.tensors[2]       = tpc::make_tensor_1d(0x0001001800000900ull, 64, 4);
    d.so.addr          = 0xFC1006D8u;
    d.so.message       = 0;
    d.k.kernel_base_lo = 0x00000200u;
    d.k.kernel_base_hi = 0x00010018u;
    d.k.tid[0][1]      = 1;
    d.k.kernel_config  = tpc::default_kernel_config(0);
    return d;
}

static std::vector<uint8_t> launch_form_build(uint64_t kernel_va,
                                              tpc::program_role role = tpc::program_role::op,
                                              uint32_t engine = tpc::tpc_engine_none) {
    cb::builder b;
    const tpc::desc d = launch_form_test_desc();
    tpc::build_program(b, d, kernel_va, nullptr, /*pulses*/ 0, /*exec_eng_barrier*/ true,
                       tpc::tpc_cmd_from_knob, role, engine, &g_test_prefetch_pass);
    return b.bytes();
}

// The same build, reporting the layout so a test can pin `prefixed` itself
// rather than infer it from the byte length.
static tpc::program_layout launch_form_build_lay(uint64_t kernel_va,
                                                 tpc::program_role role = tpc::program_role::op,
                                                 uint32_t engine = tpc::tpc_engine_none) {
    cb::builder b;
    const tpc::desc d = launch_form_test_desc();
    tpc::program_layout lay = tpc::build_program(b, d, kernel_va, nullptr, /*pulses*/ 0,
                                                 /*exec_eng_barrier*/ true, tpc::tpc_cmd_from_knob, role,
                                                 engine, &g_test_prefetch_pass);
    return lay;
}

// Today's form, built by hand: icache hi/lo, tensor0, the descriptor bulk,
// tpc_cmd = 0x1F, tpc_execute = 1. This is the byte reference pin (a)/(c)
// compare against and it does not go through the launch-form resolver.
static std::vector<uint8_t> launch_form_todays_bytes(uint64_t kernel_va) {
    cb::builder b;
    const tpc::desc d = launch_form_test_desc();
    b.wreg32(tpc::icache_base_hi, (uint32_t) (kernel_va >> 32), cb::barrier::none);
    b.wreg32(tpc::icache_base_lo, (uint32_t) kernel_va, cb::barrier::none);
    b.wreg32(tpc::qm_tensor_0, d.tensors[0].base_addr_lo, cb::barrier::none);
    b.wreg_bulk(tpc::qm_tensor_0 + 4, reinterpret_cast<const uint32_t *>(&d) + 1,
                (sizeof(tpc::desc) - 4) / sizeof(uint32_t), cb::barrier::none);
    b.wreg32(tpc::tpc_cmd, 0x1Fu, cb::barrier::eng);
    b.wreg32(tpc::tpc_execute, 1u, cb::barrier::eng);
    return b.bytes();
}

// WReg32 packet layout (vendor/gaudi2_packets.h): dword0 = value, dword1 = ctl
// with reg_offset at bits 8..23. Used to prove the vendor prefix targets
// tsb_cfg_mtrr_2 and writes tpc_cmd = 0x10.
static uint32_t launch_form_pkt_reg(const std::vector<uint8_t> & bytes, size_t pkt) {
    uint32_t ctl = 0;
    memcpy(&ctl, bytes.data() + pkt * sizeof(packet_wreg32) + sizeof(uint32_t), sizeof(ctl));
    return (ctl >> 8) & 0xFFFFu;
}
static uint32_t launch_form_pkt_val(const std::vector<uint8_t> & bytes, size_t pkt) {
    uint32_t val = 0;
    memcpy(&val, bytes.data() + pkt * sizeof(packet_wreg32), sizeof(val));
    return val;
}

TEST(LaunchForm, ScalPassDefaultIsVendorInitAndDefaultRestoresOurs) {
    const uint64_t kernel_va = 0x0001001800002000ull;

    // (a) knob unset, scal-pass default NOT armed -> today's bytes, unchanged.
    tpc::tpc_launch_form_reset_for_test();
    env_writer::unsetenv("GGML_GAUDI_TPC_LAUNCH_FORM");
    const tpc::tpc_launch_form_state lf_ours = tpc::tpc_launch_form();
    ASSERT_TRUE(lf_ours.ok);
    EXPECT_EQ(lf_ours.form, 0u) << "unset + not armed must resolve to our form";
    const std::vector<uint8_t> ours = launch_form_build(kernel_va);
    EXPECT_EQ(ours, launch_form_todays_bytes(kernel_va))
        << "our form must be byte-identical to the hand-built today's bytes";

    // reference: the explicit vendor form.
    tpc::tpc_launch_form_reset_for_test();
    env_writer::setenv("GGML_GAUDI_TPC_LAUNCH_FORM", "vendor", 1);
    ASSERT_EQ(tpc::tpc_launch_form().form, 1u);
    const std::vector<uint8_t> vendor_bytes = launch_form_build(kernel_va);
    ASSERT_EQ(vendor_bytes.size(), ours.size() + 16u * sizeof(packet_wreg32))
        << "the vendor form prepends 16 WReg32 packets (13 pad + icache lo/hi + prefetch cmd)";
    EXPECT_NE(vendor_bytes, ours);
    // the longer program must stay inside the scal pass's STATIC_DESC_V2 13-bit
    // size field (kDescSizeMax = 0x1FFF; the launch path's own cap is 0x2000).
    EXPECT_LE(vendor_bytes.size(), (size_t) 0x1FFF);
    // and the prefix is Synapse's: 13 zero WReg32s at tsb_cfg_mtrr_2, then
    // icache lo/hi and the prefetch tpc_cmd = 0x10.
    for (size_t i = 0; i < tpc::tpc_prefetch_padding_packets; i++) {
        EXPECT_EQ(launch_form_pkt_reg(vendor_bytes, i), tpc::tpc_pad_reg);
        EXPECT_EQ(launch_form_pkt_val(vendor_bytes, i), 0u);
    }
    EXPECT_EQ(launch_form_pkt_reg(vendor_bytes, 13), tpc::icache_base_lo);
    EXPECT_EQ(launch_form_pkt_reg(vendor_bytes, 14), tpc::icache_base_hi);
    EXPECT_EQ(launch_form_pkt_reg(vendor_bytes, 15), tpc::tpc_cmd);
    EXPECT_EQ(launch_form_pkt_val(vendor_bytes, 15), tpc::tpc_cmd_prefetch);

    // (c) explicit "default" WITH the scal-pass default armed -> today's bytes.
    tpc::tpc_launch_form_reset_for_test();
    env_writer::setenv("GGML_GAUDI_TPC_LAUNCH_FORM", "default", 1);
    tpc::tpc_arm_scal_pass_default(true);
    EXPECT_EQ(tpc::tpc_launch_form().form, 0u)
        << "\"default\" must restore our form even under the scal pass";
    EXPECT_EQ(launch_form_build(kernel_va), launch_form_todays_bytes(kernel_va));

    // (b) knob unset + scal-pass default armed -> vendor_init (h1331: the user's
    // decision of 2026-12-10; it was `vendor` under h1317 Item 36). A build that
    // names no engine keeps the prefix on every program, so the first program's
    // bytes equal the explicit vendor form; a later program on the same engine
    // drops the prefix, which is what tells the two defaults apart.
    tpc::tpc_launch_form_reset_for_test();
    g_test_prefetch_pass.clear();
    env_writer::unsetenv("GGML_GAUDI_TPC_LAUNCH_FORM");
    tpc::tpc_arm_scal_pass_default(true);
    const tpc::tpc_launch_form_state lf_armed = tpc::tpc_launch_form();
    ASSERT_TRUE(lf_armed.ok);
    EXPECT_EQ(lf_armed.form, 5u) << "armed + unset must resolve to the vendor_init form";
    EXPECT_EQ(launch_form_build(kernel_va), vendor_bytes)
        << "the armed default's first program (no engine named) must equal the explicit vendor form";
    const std::vector<uint8_t> armed_first  = launch_form_build(kernel_va, tpc::program_role::op, 3u);
    const std::vector<uint8_t> armed_second = launch_form_build(kernel_va, tpc::program_role::op, 3u);
    EXPECT_EQ(armed_first, vendor_bytes) << "the first program on an engine carries the prefix";
    EXPECT_NE(armed_second, vendor_bytes) << "a later program on that engine must not";
    EXPECT_EQ(armed_second.size(), launch_form_todays_bytes(kernel_va).size())
        << "a later program is the unprefixed body";
    g_test_prefetch_pass.clear();

    // (d) an unknown value still refuses: ok == false and no bytes are emitted.
    tpc::tpc_launch_form_reset_for_test();
    env_writer::setenv("GGML_GAUDI_TPC_LAUNCH_FORM", "bogus", 1);
    EXPECT_FALSE(tpc::tpc_launch_form().ok);
    cb::builder refused;
    const tpc::desc d = launch_form_test_desc();
    tpc::build_program(refused, d, kernel_va, nullptr, 0, /*exec_eng_barrier*/ true);
    EXPECT_TRUE(refused.bytes().empty()) << "a refused form must emit no bytes";

    // restore the process-wide state for any test that runs after this one.
    tpc::tpc_launch_form_reset_for_test();
    env_writer::unsetenv("GGML_GAUDI_TPC_LAUNCH_FORM");
}

// h1326: the two class-scoped vendor forms. Each is byte-identical to the
// existing "vendor" form on its own class and equal to that form minus the
// 16-packet prefix on the other class; the OTHER class's launch write still
// carries tpc_cmd 0x0f (only the prefix's presence changes).
TEST(LaunchForm, VendorWaitAndVendorOpScopeThePrefixToTheirClass) {
    const uint64_t kernel_va = 0x0001001800002000ull;

    // reference: the base vendor form, role-independent.
    tpc::tpc_launch_form_reset_for_test();
    env_writer::setenv("GGML_GAUDI_TPC_LAUNCH_FORM", "vendor", 1);
    const std::vector<uint8_t> vendor_sync = launch_form_build(kernel_va, tpc::program_role::sync);
    const std::vector<uint8_t> vendor_op   = launch_form_build(kernel_va, tpc::program_role::op);
    ASSERT_EQ(vendor_sync, vendor_op) << "the base vendor form must not depend on the role";
    ASSERT_EQ(vendor_sync.size(),
              launch_form_todays_bytes(kernel_va).size() + 16u * sizeof(packet_wreg32));

    // the no-prefix program: the vendor bytes without the 16-packet prefix.
    std::vector<uint8_t> no_prefix = vendor_sync;
    no_prefix.erase(no_prefix.begin(), no_prefix.begin() + 16 * sizeof(packet_wreg32));
    ASSERT_EQ(no_prefix.size(), launch_form_todays_bytes(kernel_va).size());

    // vendor_wait: the prefix on the sync class only.
    tpc::tpc_launch_form_reset_for_test();
    env_writer::setenv("GGML_GAUDI_TPC_LAUNCH_FORM", "vendor_wait", 1);
    ASSERT_TRUE(tpc::tpc_launch_form().ok);
    EXPECT_EQ(tpc::tpc_launch_form().form, 3u);
    EXPECT_EQ(launch_form_build(kernel_va, tpc::program_role::sync), vendor_sync)
        << "vendor_wait must keep the full prefix on a sync program";
    EXPECT_EQ(launch_form_build(kernel_va, tpc::program_role::op), no_prefix)
        << "vendor_wait must drop the prefix on an op program (launch tpc_cmd stays 0x0f)";

    // vendor_op: the mirror.
    tpc::tpc_launch_form_reset_for_test();
    env_writer::setenv("GGML_GAUDI_TPC_LAUNCH_FORM", "vendor_op", 1);
    ASSERT_TRUE(tpc::tpc_launch_form().ok);
    EXPECT_EQ(tpc::tpc_launch_form().form, 4u);
    EXPECT_EQ(launch_form_build(kernel_va, tpc::program_role::op), vendor_op)
        << "vendor_op must keep the full prefix on an op program";
    EXPECT_EQ(launch_form_build(kernel_va, tpc::program_role::sync), no_prefix)
        << "vendor_op must drop the prefix on a sync program (launch tpc_cmd stays 0x0f)";

    // an explicit new value still wins over the armed scal-pass default.
    tpc::tpc_launch_form_reset_for_test();
    env_writer::setenv("GGML_GAUDI_TPC_LAUNCH_FORM", "vendor_wait", 1);
    tpc::tpc_arm_scal_pass_default(true);
    EXPECT_EQ(tpc::tpc_launch_form().form, 3u) << "an explicit value must beat the armed default";

    // restore the process-wide state for any test that runs after this one.
    tpc::tpc_launch_form_reset_for_test();
    env_writer::unsetenv("GGML_GAUDI_TPC_LAUNCH_FORM");
}

// h1332/h1465: the pass arms the scal-pass default only when the scal session
// is up. On the CI stub (no scal_init) a flagless launcher has no scal session,
// so the pass must not engage and the scal-pass default launch form must not
// be armed: the process keeps our form.
TEST_F(HlthunkLauncherTest, DefaultScalPassCannotEngageWithoutTheShim) {
    env_writer::unsetenv("GGML_GAUDI_TPC_LAUNCH_FORM");
    tpc::tpc_launch_form_reset_for_test();
    {
        std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
        ASSERT_NE(l, nullptr);
        EXPECT_FALSE(tpc::tpc_scal_pass_default_armed())
            << "no scal session on the stub, so the pass default cannot arm";
        EXPECT_EQ(tpc::tpc_launch_form().form, 0u) << "the launcher keeps our form";
    }
    tpc::tpc_launch_form_reset_for_test();
}

// h1331: the icache base in the prefetch prefix is masked for every form whose
// engagement line says "masked to 0xFFFFE000" -- vendor, vendor_wait and
// vendor_op -- and unmasked only for vendor_nomask. The pins above use a
// 0x2000-aligned VA, where masked and unmasked are the same bytes; this one
// uses a VA whose low 13 bits are not zero, so the difference is visible.
TEST(LaunchForm, VendorFormsMaskTheIcacheBaseUnlessNomask) {
    const uint64_t kernel_va  = 0x0001001800002ABCull;
    const uint32_t masked_lo  = (uint32_t) (kernel_va & tpc::tpc_prefetch_align_mask);
    const uint32_t unmasked_lo = (uint32_t) kernel_va;
    ASSERT_NE(masked_lo, unmasked_lo) << "the pin VA must not be 0x2000-aligned";
    ASSERT_EQ(masked_lo, 0x00002000u);

    struct pin {
        const char * form;
        uint32_t     expect;  // tpc_launch_form_state::form
        bool         masked;
        tpc::program_role role;  // the class that carries the prefix
    };
    const pin pins[] = {
        { "vendor", 1u, true, tpc::program_role::op },
        { "vendor_nomask", 2u, false, tpc::program_role::op },
        { "vendor_wait", 3u, true, tpc::program_role::sync },
        { "vendor_op", 4u, true, tpc::program_role::op },
    };
    for (const pin & p : pins) {
        tpc::tpc_launch_form_reset_for_test();
        env_writer::setenv("GGML_GAUDI_TPC_LAUNCH_FORM", p.form, 1);
        ASSERT_TRUE(tpc::tpc_launch_form().ok) << p.form;
        ASSERT_EQ(tpc::tpc_launch_form().form, p.expect) << p.form;
        const std::vector<uint8_t> bytes = launch_form_build(kernel_va, p.role);
        // the prefixed program: 13 pads, icache lo, icache hi, the prefetch cmd.
        ASSERT_GT(bytes.size(), 16u * sizeof(packet_wreg32)) << p.form;
        EXPECT_EQ(launch_form_pkt_reg(bytes, 13), tpc::icache_base_lo) << p.form;
        EXPECT_EQ(launch_form_pkt_reg(bytes, 14), tpc::icache_base_hi) << p.form;
        EXPECT_EQ(launch_form_pkt_val(bytes, 13), p.masked ? masked_lo : unmasked_lo)
            << p.form << " must write the " << (p.masked ? "masked" : "unmasked") << " icache base";
        EXPECT_EQ(launch_form_pkt_val(bytes, 14), (uint32_t) (kernel_va >> 32)) << p.form;
    }

    // restore the process-wide state for any test that runs after this one.
    tpc::tpc_launch_form_reset_for_test();
    env_writer::unsetenv("GGML_GAUDI_TPC_LAUNCH_FORM");
}

// h1326 Item 1: vendor_init emits the prefix once per TPC engine per pass. The
// first program on an engine carries the full (masked) prefix, every later
// program on that engine is byte-identical to the other vendor forms' no-prefix
// program, a different engine is still first, and a fresh pass (the per-pass
// reset) prefixes every engine again. The rule is role-independent ("first
// program", op or sync alike).
TEST(LaunchForm, VendorInitPrefetchesOncePerEnginePerPass) {
    const uint64_t kernel_va = 0x0001001800002000ull;
    const uint32_t e0        = 0;  // two arbitrary distinct TPC launch queue ids
    const uint32_t e1        = 6;

    // reference: the vendor prefix program and the prefix-stripped body.
    tpc::tpc_launch_form_reset_for_test();
    env_writer::setenv("GGML_GAUDI_TPC_LAUNCH_FORM", "vendor", 1);
    const std::vector<uint8_t> vendor_first = launch_form_build(kernel_va, tpc::program_role::op);
    std::vector<uint8_t>       no_prefix    = vendor_first;
    no_prefix.erase(no_prefix.begin(), no_prefix.begin() + 16 * sizeof(packet_wreg32));
    ASSERT_EQ(no_prefix.size(), launch_form_todays_bytes(kernel_va).size());

    // vendor_init on a fresh set.
    tpc::tpc_launch_form_reset_for_test();
    g_test_prefetch_pass.clear();
    env_writer::setenv("GGML_GAUDI_TPC_LAUNCH_FORM", "vendor_init", 1);
    ASSERT_TRUE(tpc::tpc_launch_form().ok);
    EXPECT_EQ(tpc::tpc_launch_form().form, 5u);
    EXPECT_TRUE(tpc::tpc_launch_form_is_vendor_init());
    EXPECT_EQ(g_test_prefetch_pass.size(), 0u);

    // first program on e0: full masked prefix.
    const std::vector<uint8_t> e0_first = launch_form_build(kernel_va, tpc::program_role::op, e0);
    EXPECT_EQ(e0_first, vendor_first) << "the first program on an engine must carry the full prefix";
    for (size_t i = 0; i < tpc::tpc_prefetch_padding_packets; i++) {
        EXPECT_EQ(launch_form_pkt_reg(e0_first, i), tpc::tpc_pad_reg);
        EXPECT_EQ(launch_form_pkt_val(e0_first, i), 0u);
    }
    EXPECT_EQ(launch_form_pkt_reg(e0_first, 13), tpc::icache_base_lo);
    EXPECT_EQ(launch_form_pkt_reg(e0_first, 15), tpc::tpc_cmd);
    EXPECT_EQ(launch_form_pkt_val(e0_first, 15), tpc::tpc_cmd_prefetch);

    // second program on e0: no prefix, identical to the vendor no-prefix body.
    const std::vector<uint8_t> e0_second = launch_form_build(kernel_va, tpc::program_role::op, e0);
    EXPECT_EQ(e0_second, no_prefix)
        << "a later program on the same engine must equal the vendor no-prefix bytes";

    // a different engine is still first: full prefix.
    EXPECT_EQ(launch_form_build(kernel_va, tpc::program_role::op, e1), vendor_first);

    // a sync program follows the same per-engine rule (role-independent).
    EXPECT_EQ(launch_form_build(kernel_va, tpc::program_role::sync, e0), no_prefix);
    EXPECT_EQ(launch_form_build(kernel_va, tpc::program_role::sync, e1), no_prefix);

    // the per-pass reset makes every engine first again.
    g_test_prefetch_pass.clear();
    EXPECT_EQ(launch_form_build(kernel_va, tpc::program_role::op, e0), vendor_first);
    EXPECT_EQ(launch_form_build(kernel_va, tpc::program_role::sync, e1), vendor_first);

    // restore the process-wide state for any test that runs after this one.
    tpc::tpc_launch_form_reset_for_test();
    env_writer::unsetenv("GGML_GAUDI_TPC_LAUNCH_FORM");
}

// h1326: vendor_init's prefix masks the icache base (the form 1/3/4 rule),
// visible only with a VA whose low 13 bits are not zero.
TEST(LaunchForm, VendorInitMasksTheIcacheBase) {
    const uint64_t kernel_va   = 0x0001001800002ABCull;
    const uint32_t masked_lo   = (uint32_t) (kernel_va & tpc::tpc_prefetch_align_mask);
    const uint32_t unmasked_lo = (uint32_t) kernel_va;
    ASSERT_NE(masked_lo, unmasked_lo) << "the pin VA must not be 0x2000-aligned";

    tpc::tpc_launch_form_reset_for_test();
    g_test_prefetch_pass.clear();
    env_writer::setenv("GGML_GAUDI_TPC_LAUNCH_FORM", "vendor_init", 1);
    ASSERT_TRUE(tpc::tpc_launch_form().ok);
    const std::vector<uint8_t> bytes = launch_form_build(kernel_va, tpc::program_role::op, 3u);
    ASSERT_GT(bytes.size(), 16u * sizeof(packet_wreg32));
    EXPECT_EQ(launch_form_pkt_reg(bytes, 13), tpc::icache_base_lo);
    EXPECT_EQ(launch_form_pkt_val(bytes, 13), masked_lo)
        << "vendor_init must mask the icache base like forms 1/3/4";
    EXPECT_EQ(launch_form_pkt_val(bytes, 14), (uint32_t) (kernel_va >> 32));

    tpc::tpc_launch_form_reset_for_test();
    env_writer::unsetenv("GGML_GAUDI_TPC_LAUNCH_FORM");
}

// h1326: build_program reports whether THIS program emitted the vendor
// icache-prefetch prefix, from the same `prefetch` decision that emits it. The
// launcher records that fact per chunk (SCAL_PASS_CHUNK_PREFIXED) so the list
// cache's key can carry the prefix layout.
TEST(LaunchForm, ProgramLayoutReportsThePrefix) {
    const uint64_t kernel_va = 0x0001001800002000ull;
    const uint32_t e0        = 0;
    const uint32_t e1        = 6;

    // our form: no prefix ever.
    tpc::tpc_launch_form_reset_for_test();
    env_writer::unsetenv("GGML_GAUDI_TPC_LAUNCH_FORM");
    EXPECT_FALSE(launch_form_build_lay(kernel_va).prefixed);

    // the vendor forms emit it on every program.
    tpc::tpc_launch_form_reset_for_test();
    env_writer::setenv("GGML_GAUDI_TPC_LAUNCH_FORM", "vendor", 1);
    EXPECT_TRUE(launch_form_build_lay(kernel_va).prefixed);
    // an engine-less vendor_init build keeps the legacy per-program prefix.
    tpc::tpc_launch_form_reset_for_test();
    g_test_prefetch_pass.clear();
    env_writer::setenv("GGML_GAUDI_TPC_LAUNCH_FORM", "vendor_init", 1);
    EXPECT_TRUE(launch_form_build_lay(kernel_va).prefixed)
        << "an engine-less caller must keep the safe over-prefetch";
    EXPECT_TRUE(launch_form_build_lay(kernel_va, tpc::program_role::sync, e0).prefixed)
        << "the first program on an engine is prefixed";
    EXPECT_FALSE(launch_form_build_lay(kernel_va, tpc::program_role::op, e0).prefixed)
        << "a later program on a prefetched engine is not";
    EXPECT_TRUE(launch_form_build_lay(kernel_va, tpc::program_role::op, e1).prefixed)
        << "a different engine is still first";

    // and the flag agrees with the bytes: a prefixed program is exactly 16
    // WReg32 packets longer than the no-prefix body.
    tpc::tpc_launch_form_reset_for_test();
    env_writer::unsetenv("GGML_GAUDI_TPC_LAUNCH_FORM");
    const std::vector<uint8_t> plain = launch_form_build(kernel_va);
    tpc::tpc_launch_form_reset_for_test();
    env_writer::setenv("GGML_GAUDI_TPC_LAUNCH_FORM", "vendor", 1);
    const std::vector<uint8_t> prefixed = launch_form_build(kernel_va);
    EXPECT_EQ(prefixed.size(), plain.size() + 16u * sizeof(packet_wreg32));

    tpc::tpc_launch_form_reset_for_test();
    env_writer::unsetenv("GGML_GAUDI_TPC_LAUNCH_FORM");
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
    env_writer::setenv("GGML_GAUDI_TPC_PARTS", "2", 1);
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
    env_writer::unsetenv("GGML_GAUDI_TPC_PARTS");
}

// h1365: the FA decode fill. Its index space is 24 items (24 q heads x 1
// token) at the 27B decode shape, and the small-graph decode cap is 16; the
// S13 items/8 floor would cut 24 items to 3 partitions. A launch that declares
// its items streams (gaudi_launch_desc::items_are_streams, set by the FA
// dispatch alongside parts_hint = items) is exempt from the floor and fills
// every TPC, while an ordinary non-stream decode launch keeps the floor and
// prefill keeps the every-TPC policy.
TEST_F(HlthunkLauncherTest, StreamItemsLiftDecodeFloorAndPrefillIsUnchanged) {
    env_writer::setenv("GGML_GAUDI_MIN_ITEMS_PER_PART", "8", 1);
    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    ASSERT_NE(l, nullptr);
    l->graph_begin(24);  // the 27B decode graph shape (<= kSmallGraphMax)

    auto make_desc = [](uint32_t items, uint32_t cols, uint32_t hint, bool streams) {
        gaudi_launch_desc d = {};
        d.kernel_name        = "ggml_add_f32";
        d.index_space[0]     = items;
        d.index_space[1]     = cols;
        d.parts_hint         = hint;
        d.items_are_streams  = streams;
        d.n_inputs           = 2;
        d.n_outputs          = 1;
        for (int i = 0; i < 3; i++) {
            d.tensors[i].device_addr  = 0xA0000000ull + (uint64_t) i * 0x100000;
            d.tensors[i].dims[0]      = 512;
            d.tensors[i].element_size = 4;
        }
        return d;
    };
    auto launch_qids = [&] {
        std::vector<uint32_t> qids;
        for (uint32_t i = 0; i < journal.count(); i++) {
            const ggml_gaudi_stub_journal_entry * e = journal.get(i);
            EXPECT_NE(e, nullptr);
            if (e != nullptr && count_opcodes(e, PACKET_WREG_BULK) == 1) {
                qids.push_back(e->qid);
            }
        }
        return qids;
    };

    // Control: a non-stream decode launch keeps the items/8 floor: 24/8 = 3.
    journal.reset();
    ASSERT_EQ(l->launch(make_desc(24, 1, 0, false)), 0);
    EXPECT_EQ(launch_qids().size(), 3u) << "the items/8 floor still applies to ordinary decode launches";

    // FA decode: hint = 24 items, stream flag set -> one head per TPC.
    journal.reset();
    ASSERT_EQ(l->launch(make_desc(24, 1, 24, true)), 0);
    const std::vector<uint32_t> stream_qids = launch_qids();
    EXPECT_EQ(stream_qids.size(), 24u) << "stream launch fills every TPC (24 heads -> 24 partitions)";
    EXPECT_EQ(std::set<uint32_t>(stream_qids.begin(), stream_qids.end()).size(), 24u)
        << "each partition runs on its own TPC";

    // Prefill (cols > 1) was already outside the floor and stays every-TPC.
    journal.reset();
    ASSERT_EQ(l->launch(make_desc(48, 2, 0, false)), 0);
    EXPECT_EQ(launch_qids().size(), 24u) << "prefill policy unchanged";

    env_writer::setenv("GGML_GAUDI_MIN_ITEMS_PER_PART", "0", 1);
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
    env_writer::setenv("GGML_GAUDI_TPC_PARTS", "2", 1);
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

    env_writer::unsetenv("GGML_GAUDI_TPC_PARTS");
}

// H4 Phase 1 (S1/S3): a partitioned launch is ONE CS — both TPC chunks share
// a seq with chunk_count 2 — and ONE staging LIN_DMA covers both slots (the
// old form paid one PDMA CS per partition).
TEST_F(HlthunkLauncherTest, PartitionedLaunchIsOneCsOneStagingCopy) {
    env_writer::setenv("GGML_GAUDI_TPC_PARTS", "2", 1);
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
    env_writer::unsetenv("GGML_GAUDI_TPC_PARTS");
}

// S8/S11-lite: pipeline mode submits without waiting; each in-flight launch
// stages its CBs into its own SRAM slot (visible as distinct LIN_DMA dests),
// and synchronize() drains the queue. A shared slot would let the next launch
// overwrite a CB the QMAN has not executed yet.
TEST_F(HlthunkLauncherTest, PipelinedLaunchesUseDistinctSramSlots) {
    env_writer::setenv("GGML_GAUDI_TPC_PARTS", "1", 1);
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
    env_writer::unsetenv("GGML_GAUDI_TPC_PARTS");
}

TEST_F(HlthunkLauncherTest, SteadyStateLaunchDoesNoHostRemap) {
    // S4/S5 (h4-oracle-notes §9): an hlthunk_memory_unmap costs ~190 us on the
    // card (a device-MMU teardown), and the launch path used to map + unmap the
    // staging source and a scratch CB per launch — 384 us of a 700 us launch at
    // N=K=4096. The staging image and its LIN_DMA CB are now allocated once and
    // stay mapped, so a warm launch must not touch either ioctl at all.
    env_writer::setenv("GGML_GAUDI_TPC_PARTS", "2", 1);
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

    env_writer::unsetenv("GGML_GAUDI_TPC_PARTS");
}

// ---------------------------------------------------------------------------
// h240: the sync(...) tag's RUNTIME branch (gaudi-launch-hlthunk.cpp:1157-1190)
//
// Once a descriptor carries mode 1, the launcher replaces its policy records
// with the caller's: the loop at :1162-1170 writes `d.sync.rec[r]` into the
// descriptor slots past n_tensors (r < n_records && va != 0, else an empty
// tensor_desc), and tpc::build_program() emits the whole descriptor (all 16
// tensor records) as one WRegBulk, so the records reach the CB payload. The
// stub journal records opcodes, not payload bytes, so the observable surface
// is the launcher's own CB dump (GGML_GAUDI_CB_DUMP:
// <seq>_<kernel>_p<part>.{bin,txt}). The launcher snapshots that env var in
// its constructor (gaudi-launch-hlthunk.cpp:124), so every case below sets it
// before create_launcher(). The .txt `t<i>` lines come from the template
// descriptor (pd); the .bin is the final per-partition CB, i.e. after the
// patch_carry write.
//
// Guard: n_inputs + n_outputs must stay <= 12 (GAUDI_MAX_TENSORS,
// gaudi-launch.h:44) in these hand-built descriptors. Two bounds meet here:
// the launcher copies d.tensors[0..n_tensors) (the entry copy below the
// guard) from a 12-entry gaudi_launch_desc array, so n_tensors >= 13 already
// reads past the caller's struct; and the tag branch writes
// tpc::desc::tensors[n_tensors + 2] (:1165), the legacy mail branch writes
// the same index (:1189), and the dump walks n_tensors + 3 records
// (:2086-2087), past the 16-entry tpc::desc array at n_tensors >= 14.
// launch()'s `n_tensors > 16` check was therefore dead
// for this struct: it admitted 13..16, which are out of bounds on the caller
// side. gaudi_build() caps a real operand pack at 12, so production never
// reaches it; these cases stay at 3. h243 closed the gap: launch() now rejects
// n_tensors > GAUDI_MAX_TENSORS at entry (LaunchRejectsOperandsPastTheCallerArray).
// ---------------------------------------------------------------------------

struct cb_dump_txt {
    uint32_t records   = 0;
    uint32_t part      = 0;
    uint32_t n_inputs  = 0;
    uint32_t n_outputs = 0;
    uint32_t off_pub   = 0;
    uint64_t pub_va    = 0;
    uint64_t carry     = 0;
    struct record {
        uint64_t base   = 0;
        uint32_t config = 0;
        uint32_t dim0   = 0;
    };
    std::vector<record> t;
};

// Parses one <seq>_<kernel>_p<part>.txt sidecar (cb_dump, launcher :2069-2094).
static bool parse_cb_dump_txt(const std::string & path, cb_dump_txt & out) {
    FILE * f = fopen(path.c_str(), "rb");
    if (f == nullptr) {
        return false;
    }
    char     line[512];
    unsigned a = 0, b = 0, c = 0;
    while (fgets(line, sizeof(line), f) != nullptr) {
        if (sscanf(line, "part %u parts %u qid %u", &out.part, &a, &b) == 3) {
            continue;
        }
        if (sscanf(line, "records %u n_inputs %u n_outputs %u", &out.records, &out.n_inputs,
                   &out.n_outputs) == 3) {
            continue;
        }
        unsigned long long pv = 0, cv = 0;
        if (sscanf(line, "pub_va 0x%llx carry 0x%llx", &pv, &cv) == 2) {
            out.pub_va = pv;
            out.carry  = cv;
            continue;
        }
        if (sscanf(line, "off_so %u off_tid_base %u off_tid_size %u off_pub %u", &a, &b, &c,
                   &out.off_pub) == 4) {
            continue;
        }
        if (line[0] == 't' && line[1] >= '0' && line[1] <= '9') {
            unsigned           ti = 0, d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, cfg = 0;
            unsigned long long base = 0;
            if (sscanf(line, "t%u %llx config 0x%x dims %u %u %u %u %u", &ti, &base, &cfg, &d0,
                       &d1, &d2, &d3, &d4) == 8) {
                if (out.t.size() <= ti) {
                    out.t.resize(ti + 1);
                }
                out.t[ti].base   = base;
                out.t[ti].config = cfg;
                out.t[ti].dim0   = d0;
            }
        }
    }
    fclose(f);
    return true;
}

static std::string cb_dump_path(const std::string & dir, uint32_t seq, uint32_t part,
                                const char * ext) {
    char name[64];
    snprintf(name, sizeof(name), "%06u_%s_p%u.%s", seq, "ggml_add_f32", part, ext);
    return dir + "/" + name;
}

static bool read_file_bytes(const std::string & path, std::vector<uint8_t> & out) {
    FILE * f = fopen(path.c_str(), "rb");
    if (f == nullptr) {
        return false;
    }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n <= 0) {
        fclose(f);
        return false;
    }
    out.resize((size_t) n);
    const size_t got = fread(out.data(), 1, out.size(), f);
    fclose(f);
    return got == out.size();
}

static uint64_t bin_u64(const std::vector<uint8_t> & b, uint32_t off) {
    uint64_t v = 0;
    memcpy(&v, b.data() + off, sizeof(v));
    return v;
}

// One private CB-dump directory per case (the cb_dump seq counter is per
// launcher, so the directories keep cases from colliding). Restores the two
// env vars on scope exit, including gtest's ASSERT return.
struct cb_dump_env {
    std::string dir;
    explicit cb_dump_env(const char * tag) {
        char tmpl[64];
        snprintf(tmpl, sizeof(tmpl), "/tmp/gaudi-synctag-%s-XXXXXX", tag);
        if (char * p = mkdtemp(tmpl)) {
            dir = p;
        }
        if (!dir.empty()) {
            env_writer::setenv("GGML_GAUDI_CB_DUMP", dir.c_str(), 1);
            env_writer::setenv("GGML_GAUDI_CB_DUMP_MAX", "16", 1);  // <= 4 dumps per case
        }
    }
    ~cb_dump_env() {
        env_writer::unsetenv("GGML_GAUDI_CB_DUMP");
        env_writer::unsetenv("GGML_GAUDI_CB_DUMP_MAX");
        if (dir.empty()) {
            return;
        }
        if (DIR * d = opendir(dir.c_str())) {
            while (struct dirent * e = readdir(d)) {
                if (e->d_name[0] == '.') {
                    continue;
                }
                remove((dir + "/" + e->d_name).c_str());
            }
            closedir(d);
        }
        rmdir(dir.c_str());
    }
};

// 3 operands, 8 work items: the same add_f32 descriptor the other cases in
// this file use, plus room for the three record slots (n_tensors = 3 <= 13).
static gaudi_launch_desc add_desc_u32() {
    gaudi_launch_desc d = {};
    d.kernel_name       = "ggml_add_f32";
    d.index_space[0]    = 8;
    d.n_inputs          = 2;
    d.n_outputs         = 1;
    for (int i = 0; i < 3; i++) {
        d.tensors[i].device_addr  = 0xA0000000ull + (uint64_t) i * 0x100000;
        d.tensors[i].dims[0]      = 512;
        d.tensors[i].element_size = 4;
    }
    return d;
}

// ENGAGEMENT PROOF: this case fails if the record loop at :1162-1170 is
// stubbed to a no-op (or if tag_sync/kernel_mail stops recognizing the tag):
// the t<n..n+2> lines would then carry tensor_desc{} -- base/config/dim0 all
// zero -- instead of the caller's records.
TEST_F(HlthunkLauncherTest, SyncTagRecordsLandInTheCb) {
    env_writer::setenv("GGML_GAUDI_TPC_PARTS", "1", 1);
    cb_dump_env dump("land");
    ASSERT_FALSE(dump.dir.empty()) << "mkdtemp failed";

    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    ASSERT_NE(l, nullptr);

    gaudi_launch_desc d = add_desc_u32();
    d.sync.mode         = 1;
    d.sync.n_records    = 3;
    d.sync.rec[0]       = { 0xB0000000ull, 64, 4 };
    d.sync.rec[1]       = { 0xB0001000ull, 128, 2 };
    d.sync.rec[2]       = { 0xB0002000ull, 32, 1 };
    ASSERT_EQ(l->launch(d), 0);

    cb_dump_txt t;
    ASSERT_TRUE(parse_cb_dump_txt(cb_dump_path(dump.dir, 0, 0, "txt"), t));
    // records = n_tensors + 3 when the launcher binds the tag (:1203, :1374)
    ASSERT_EQ(t.records, 6u) << "n_tensors + the three sync records";
    ASSERT_EQ(t.t.size(), 6u);

    // make_tensor_1d(va, elems, es) sets base = va, dim0 = elems and
    // config = element_size_type(es) | mask<<8 | last<<16 (gaudi-tpc-desc.h:162)
    // with element_size_type(1/2/4) = 0/1/2 (:128-136), so config = es_type |
    // 0x100 for a 1-D record.
    EXPECT_EQ(t.t[3].base, 0xB0000000ull) << "rec[0].va";
    EXPECT_EQ(t.t[3].dim0, 64u) << "rec[0].elems";
    EXPECT_EQ(t.t[3].config, 0x102u) << "rec[0].es = 4";
    EXPECT_EQ(t.t[4].base, 0xB0001000ull) << "rec[1].va";
    EXPECT_EQ(t.t[4].dim0, 128u) << "rec[1].elems";
    EXPECT_EQ(t.t[4].config, 0x101u) << "rec[1].es = 2";
    EXPECT_EQ(t.t[5].base, 0xB0002000ull) << "rec[2].va";
    EXPECT_EQ(t.t[5].dim0, 32u) << "rec[2].elems";
    EXPECT_EQ(t.t[5].config, 0x100u) << "rec[2].es = 1";
    env_writer::unsetenv("GGML_GAUDI_TPC_PARTS");
}

TEST_F(HlthunkLauncherTest, SyncTagEmptyRecordsStayEmpty) {
    env_writer::setenv("GGML_GAUDI_TPC_PARTS", "1", 1);
    cb_dump_env dump("empty");
    ASSERT_FALSE(dump.dir.empty()) << "mkdtemp failed";

    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    ASSERT_NE(l, nullptr);

    gaudi_launch_desc d = add_desc_u32();
    d.sync.mode         = 1;
    d.sync.n_records    = 2;                      // rec[2] is past n_records
    d.sync.rec[0]       = { 0xB0000000ull, 64, 4 };
    d.sync.rec[1]       = { 0ull, 0, 4 };         // inside n_records, va == 0
    d.sync.rec[2]       = { 0xB0003000ull, 8, 4 };  // r >= n_records
    ASSERT_EQ(l->launch(d), 0);

    cb_dump_txt t;
    ASSERT_TRUE(parse_cb_dump_txt(cb_dump_path(dump.dir, 0, 0, "txt"), t));
    ASSERT_EQ(t.records, 6u) << "n_records only gates va assignment, not the dump";
    ASSERT_EQ(t.t.size(), 6u);
    EXPECT_EQ(t.t[3].base, 0xB0000000ull) << "non-vacuity: rec[0] is bound";
    EXPECT_EQ(t.t[4].base, 0u) << "a va == 0 record stays tensor_desc{}";
    EXPECT_EQ(t.t[4].config, 0u);
    EXPECT_EQ(t.t[4].dim0, 0u);
    EXPECT_EQ(t.t[5].base, 0u) << "r >= n_records stays tensor_desc{}";
    EXPECT_EQ(t.t[5].config, 0u);
    EXPECT_EQ(t.t[5].dim0, 0u);
    env_writer::unsetenv("GGML_GAUDI_TPC_PARTS");
}

// h234's contract: mode 0 is the launcher's own policy, whatever the other
// sync fields say. The CB must stay byte-identical to a no-tag launch and the
// dump must not bind the three records.
TEST_F(HlthunkLauncherTest, SyncTagModeZeroKeepsTheCbByteIdentical) {
    env_writer::setenv("GGML_GAUDI_TPC_PARTS", "1", 1);
    cb_dump_env dump("identity");
    ASSERT_FALSE(dump.dir.empty()) << "mkdtemp failed";

    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    ASSERT_NE(l, nullptr);

    const gaudi_launch_desc plain = add_desc_u32();
    ASSERT_EQ(l->launch(plain), 0);  // seq 0

    gaudi_launch_desc tagged = add_desc_u32();
    tagged.sync.mode         = 0;  // launcher default, despite the fields below
    tagged.sync.n_records    = 3;
    tagged.sync.patch_carry  = 1;
    tagged.sync.rec[0]       = { 0xB0000000ull, 64, 4 };
    tagged.sync.rec[1]       = { 0xB0001000ull, 128, 2 };
    tagged.sync.rec[2]       = { 0xB0002000ull, 32, 1 };
    ASSERT_EQ(l->launch(tagged), 0);  // seq 1

    std::vector<uint8_t> a, b;
    ASSERT_TRUE(read_file_bytes(cb_dump_path(dump.dir, 0, 0, "bin"), a));
    ASSERT_TRUE(read_file_bytes(cb_dump_path(dump.dir, 1, 0, "bin"), b));
    ASSERT_EQ(a.size(), b.size());
    EXPECT_EQ(0, memcmp(a.data(), b.data(), a.size()))
        << "mode 0 must reproduce the launcher's CB byte-for-byte";

    cb_dump_txt t;
    ASSERT_TRUE(parse_cb_dump_txt(cb_dump_path(dump.dir, 1, 0, "txt"), t));
    EXPECT_EQ(t.records, 3u) << "mode 0 never appends the three records";
    EXPECT_EQ(t.off_pub, 0u) << "off_pub is only set when the records are bound";
    env_writer::unsetenv("GGML_GAUDI_TPC_PARTS");
}

// patch_carry 0/1. The carry is the word the SAME partition published on its
// previous launch:
//   pub_va = slot_base + i*sizeof(int32_t)          (:1312); slot_base == 0 in
//                                                     the per-op path (:664-668)
//   carry  = (pub_behalf_ && pub_op_) ? pub_take(p.qid) : 0   (:1317)
//   pub_put(qid, pub_va)                             (:1405-1406, outside if(batch_))
// With 2 partitions, partition 1 has pub_va = 4, so its second launch's carry
// is 4. patch_carry=1 writes make_tensor_1d(carry,1,4) at tensor_off(n_tensors
// + 2) (:1350-1359); patch_carry=0 leaves the tag's rec[2] (0xB0002000).
TEST_F(HlthunkLauncherTest, SyncTagPatchCarryFollowsTheFlag) {
    env_writer::setenv("GGML_GAUDI_TPC_PARTS", "2", 1);

    {
        cb_dump_env dump("carry1");
        ASSERT_FALSE(dump.dir.empty()) << "mkdtemp failed";
        std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
        ASSERT_NE(l, nullptr);

        gaudi_launch_desc d = add_desc_u32();
        d.sync.mode         = 1;
        d.sync.n_records    = 3;
        d.sync.patch_carry  = 1;
        d.sync.rec[2]       = { 0xB0002000ull, 32, 1 };
        ASSERT_EQ(l->launch(d), 0);  // seq 0 p0, seq 1 p1
        ASSERT_EQ(l->launch(d), 0);  // seq 2 p0, seq 3 p1

        cb_dump_txt t;
        ASSERT_TRUE(parse_cb_dump_txt(cb_dump_path(dump.dir, 3, 1, "txt"), t));
        EXPECT_EQ(t.pub_va, 4u) << "partition 1's pub word (slot_base + 1*4)";
        EXPECT_EQ(t.carry, 4u) << "= partition 1's pub word from launch 1";
        ASSERT_NE(t.off_pub, 0u);
        std::vector<uint8_t> cb;
        ASSERT_TRUE(read_file_bytes(cb_dump_path(dump.dir, 3, 1, "bin"), cb));
        ASSERT_LE((size_t) t.off_pub + 8, cb.size());
        EXPECT_EQ(bin_u64(cb, t.off_pub), 4ull)
            << "patch_carry=1 must write the carried word into tensor n_tensors+2";
    }

    {
        cb_dump_env dump("carry0");
        ASSERT_FALSE(dump.dir.empty()) << "mkdtemp failed";
        std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
        ASSERT_NE(l, nullptr);

        gaudi_launch_desc d = add_desc_u32();
        d.sync.mode         = 1;
        d.sync.n_records    = 3;
        d.sync.patch_carry  = 0;  // keep the tag's record
        d.sync.rec[2]       = { 0xB0002000ull, 32, 1 };
        ASSERT_EQ(l->launch(d), 0);
        ASSERT_EQ(l->launch(d), 0);

        cb_dump_txt t;
        ASSERT_TRUE(parse_cb_dump_txt(cb_dump_path(dump.dir, 3, 1, "txt"), t));
        EXPECT_EQ(t.carry, 4u) << "the carry is still computed, just not applied";
        ASSERT_NE(t.off_pub, 0u);
        std::vector<uint8_t> cb;
        ASSERT_TRUE(read_file_bytes(cb_dump_path(dump.dir, 3, 1, "bin"), cb));
        ASSERT_LE((size_t) t.off_pub + 8, cb.size());
        EXPECT_EQ(bin_u64(cb, t.off_pub), 0xB0002000ull)
            << "patch_carry=0 must leave the caller's rec[2] in the CB";
    }
    env_writer::unsetenv("GGML_GAUDI_TPC_PARTS");
}

// The CB bytes are the build key's proxy: key_nt = n_tensors + 3 when the tag
// is bound (:1203) feeds both arena_key_desc (:1206/:2344) and
// build_cache_material (:1222/:2294), so a record change must move the CB and
// an identical descriptor must reproduce it. (The key VALUE is not exposed.)
TEST_F(HlthunkLauncherTest, SyncTagCbDiscriminatesOnARecord) {
    env_writer::setenv("GGML_GAUDI_TPC_PARTS", "1", 1);
    cb_dump_env dump("key");
    ASSERT_FALSE(dump.dir.empty()) << "mkdtemp failed";

    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    ASSERT_NE(l, nullptr);

    gaudi_launch_desc d = add_desc_u32();
    d.sync.mode         = 1;
    d.sync.n_records    = 3;
    d.sync.rec[0]       = { 0xB0000000ull, 64, 4 };
    d.sync.rec[1]       = { 0xB0001000ull, 128, 2 };
    d.sync.rec[2]       = { 0xB0002000ull, 32, 1 };
    ASSERT_EQ(l->launch(d), 0);  // seq 0
    ASSERT_EQ(l->launch(d), 0);  // seq 1: same cfg

    gaudi_launch_desc d2 = d;
    d2.sync.rec[0]       = { 0xB0004000ull, 64, 4 };  // only rec[0].va moves
    ASSERT_EQ(l->launch(d2), 0);  // seq 2

    std::vector<uint8_t> cb0, cb1, cb2;
    ASSERT_TRUE(read_file_bytes(cb_dump_path(dump.dir, 0, 0, "bin"), cb0));
    ASSERT_TRUE(read_file_bytes(cb_dump_path(dump.dir, 1, 0, "bin"), cb1));
    ASSERT_TRUE(read_file_bytes(cb_dump_path(dump.dir, 2, 0, "bin"), cb2));
    ASSERT_EQ(cb0.size(), cb1.size());
    EXPECT_EQ(0, memcmp(cb0.data(), cb1.data(), cb0.size()))
        << "the same tag cfg must reproduce the CB";
    ASSERT_EQ(cb0.size(), cb2.size());
    EXPECT_NE(0, memcmp(cb0.data(), cb2.data(), cb0.size()))
        << "a single record change must move the CB bytes (the key input)";
    env_writer::unsetenv("GGML_GAUDI_TPC_PARTS");
}

// h243 Item 1: the operand cap is the caller's array, not the hardware's 16.
// The census of every production descriptor site (gaudi-ops.cpp) found none
// above 11 operands -- gaudi_build()'s static_assert caps the variadic path at
// GAUDI_MAX_TENSORS, and the largest hand-built descriptor is
// d4_launch_fused_q4k's 11 (asserted there) -- so Falsifier B (a legitimate
// 13+ operand launch) does not fire and launch() rejects at the array bound.
//
// GUARD PROOF: the second block's EXPECT_EQ(l->launch(d), -1) is the
// assertion that dies if the reject is removed or widened back to 16 -- a
// 13-operand descriptor would fall through the check, read past the caller's
// 12-entry tensors[] in the entry copy, and return 0.
TEST_F(HlthunkLauncherTest, LaunchRejectsOperandsPastTheCallerArray) {
    env_writer::setenv("GGML_GAUDI_TPC_PARTS", "1", 1);
    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    ASSERT_NE(l, nullptr);

    // The boundary itself stays launchable: n_tensors == GAUDI_MAX_TENSORS
    // reads exactly the 12-entry array, and even the widest mail form
    // (an explicit tag, n_records = 3) keeps tpc::desc in bounds
    // (12 + 3 records = 15 <= 16).
    {
        gaudi_launch_desc d = {};
        d.kernel_name       = "ggml_add_f32";
        d.index_space[0]    = 8;
        d.n_inputs          = GAUDI_MAX_TENSORS - 1;
        d.n_outputs         = 1;
        for (int i = 0; i < GAUDI_MAX_TENSORS; i++) {
            d.tensors[i].device_addr  = 0xA0000000ull + (uint64_t) i * 0x100000;
            d.tensors[i].dims[0]      = 512;
            d.tensors[i].element_size = 4;
        }
        d.sync.mode      = 1;
        d.sync.n_records = 3;
        for (int r = 0; r < 3; r++) {
            d.sync.rec[r] = { 0xB0000000ull + (uint64_t) r * 0x1000, 8, 4 };
        }
        EXPECT_EQ(l->launch(d), 0) << GAUDI_MAX_TENSORS << " operands must stay launchable";
    }

    // One past the array: n_tensors == GAUDI_MAX_TENSORS + 1 makes the entry
    // copy read d.tensors[12], past the caller's struct member. This is the
    // reject the h243 guard adds.
    {
        gaudi_launch_desc d = {};
        d.kernel_name       = "ggml_add_f32";
        d.index_space[0]    = 8;
        d.n_inputs          = GAUDI_MAX_TENSORS;  // 12 inputs + 1 output = 13
        d.n_outputs         = 1;
        for (int i = 0; i < GAUDI_MAX_TENSORS; i++) {
            d.tensors[i].device_addr  = 0xA0000000ull + (uint64_t) i * 0x100000;
            d.tensors[i].dims[0]      = 512;
            d.tensors[i].element_size = 4;
        }
        EXPECT_EQ(l->launch(d), -1)
            << (GAUDI_MAX_TENSORS + 1) << " operands read past the caller's tensors[] array";
    }
    env_writer::unsetenv("GGML_GAUDI_TPC_PARTS");
}

// ---------------------------------------------------------------------------
// h1257 item 2 -- the claimed-unary ordering edges the claim's graph rewrite
// must keep (card-free).
//
// h1248's model-free race rung was 21/21 SAME in every arm, which by its
// pre-registered reading points at M2, the model graph. The claim predicate
// (ggml-gaudi.cpp:2127, `claim_all`) only changes PLACEMENT, but it removes the
// CPU islands between the delta tower's unaries and their neighbours, so each
// unary now shares a batched pass with its producer and consumer:
//
//   SILU      SSM_CONV -> SILU -> q/k/v views         (qwen35.cpp:428-434)
//   SIGMOID   MUL_MAT/reshape -> SIGMOID -> GDN       (qwen35.cpp:403)
//   SOFTPLUS  MUL_MAT -> ADD -> SOFTPLUS -> x-scale   (qwen35.cpp:407-410)
//
// The descriptor is `in(flat(a)) + out(flat(dst))` (gaudi-ops.cpp:2446-2455),
// and ggml's graph allocator may put dst on the producer's dead buffer: the
// 27B's delta gate does exactly that (ADD dst == SOFTPLUS dst == MUL dst at
// va 0x...9100, the stored 27B OP_TRACE for build 6811c6316b). This test
// MODELS the launcher's pass-local range tracker
// (gaudi-launch-hlthunk.cpp:1243-1345) over that three-unary subgraph and pins
// the two edges an in-place claimed unary must keep:
//
//   RAW  the unary's input waits on the producer that truly wrote its range
//        (an INPUT only orders against `wrote` records -- h150, :1277)
//   WAR  the unary's OUTPUT waits on every earlier READER of its range
//        (`consumer_writes`, :1255-1261)
//
// The plants are the M2 dropped-edge variants. A plant's dropped edge must
// FAIL the pin: if a dropped edge still passed, the pin would be blind and the
// EXPECT_FALSE below fails. The prevdep fallback (:1322) is deliberately NOT
// modelled -- it would order every op after its predecessor and mask exactly
// the dropped edge this file is about.
// ---------------------------------------------------------------------------
namespace claim_edges {

struct rec {
    uint64_t lo, hi;
    bool     wrote;
};

struct op {
    std::vector<rec> tensors;  // inputs first, then outputs
    size_t           n_inputs;
};

enum class plant {
    none,
    drop_input_raw,   // M2: "in-place means the input is already ordered"
    drop_output_war,  // M2: "order writers only"
};

struct writer {
    uint64_t lo, hi;
    int      op;
    bool     wrote;
};

// The launcher's scan verbatim (:1249-1345) over a pass-local writer list.
std::vector<int> deps_for(const std::vector<writer> & writers, const op & o, plant p) {
    std::vector<int> deps;
    for (size_t t = 0; t < o.tensors.size(); t++) {
        const uint64_t lo     = o.tensors[t].lo;
        const uint64_t hi     = o.tensors[t].hi;
        const bool     writes = t >= o.n_inputs;
        uint64_t       c_lo = 0, c_hi = 0;
        bool           have = false;
        for (auto it = writers.rbegin(); it != writers.rend(); ++it) {
            if (it->lo >= hi || lo >= it->hi) {
                continue;  // no overlap with this operand
            }
            if (!writes) {
                if (p == plant::drop_input_raw) {
                    continue;  // the plant: no RAW edge at all
                }
                if (!it->wrote) {
                    continue;  // h150: a read-only record is not a RAW producer
                }
            } else if (p == plant::drop_output_war && !it->wrote) {
                continue;  // the plant: outputs order writers only
            }
            if (have && it->lo >= c_lo && it->hi <= c_hi) {
                continue;  // every byte already covered by a newer writer
            }
            if (std::find(deps.begin(), deps.end(), it->op) == deps.end()) {
                deps.push_back(it->op);
            }
            c_lo = have ? std::min(c_lo, it->lo) : it->lo;
            c_hi = have ? std::max(c_hi, it->hi) : it->hi;
            have = true;
        }
    }
    return deps;
}

std::vector<std::vector<int>> run(const std::vector<op> & ops, plant p) {
    std::vector<writer>           writers;
    std::vector<std::vector<int>> all;
    for (size_t i = 0; i < ops.size(); i++) {
        all.push_back(deps_for(writers, ops[i], p));
        for (const rec & r : ops[i].tensors) {
            writers.push_back({ r.lo, r.hi, (int) i, r.wrote });
        }
    }
    return all;
}

bool has(const std::vector<std::vector<int>> & d, size_t i, int dep) {
    return std::find(d[i].begin(), d[i].end(), dep) != d[i].end();
}

// One pass holding the three claimed unaries, each an in-place
// producer -> unary -> consumer chain; the SILU chain has a sibling reader of
// the same range, placed before the unary (the WAR case). Distinct buffer
// addresses per chain: whichever pair shares a pass, only the chain ranges
// overlap.
constexpr uint64_t S0 = 0x100000, G0 = 0x200000, A0 = 0x300000, A1 = 0x400000;
constexpr uint64_t XS = 0x500000, XG = 0x600000, XA = 0x700000;
constexpr uint64_t W  = 0x900000, B = 0x910000;
constexpr uint64_t N  = 192;  // 48 f32, the delta gate's width

std::vector<op> three_unary_pass(bool claimed) {
    // rec is {lo, hi}: a range of N bytes at `base`, not {base, length}.
    auto rng = [](uint64_t base, bool wrote) { return rec{ base, base + N, wrote }; };
    std::vector<op> ops;
    if (claimed) {
        ops.push_back({ { rng(W, false), rng(S0, true) }, 1 });                          // 0 SSM_CONV -> S0
        ops.push_back({ { rng(S0, false) }, 1 });                                        // 1 sibling reader
        ops.push_back({ { rng(S0, false), rng(S0, true) }, 1 });                         // 2 SILU in place
        ops.push_back({ { rng(S0, false), rng(XS, true) }, 1 });                         // 3 consumer
        ops.push_back({ { rng(W, false), rng(G0, true) }, 1 });                          // 4 MUL_MAT -> G0
        ops.push_back({ { rng(G0, false), rng(G0, true) }, 1 });                         // 5 SIGMOID in place
        ops.push_back({ { rng(G0, false), rng(XG, true) }, 1 });                         // 6 GDN consumer
        ops.push_back({ { rng(W, false), rng(A0, true) }, 1 });                          // 7 MUL_MAT -> A0
        ops.push_back({ { rng(A0, false), rng(B, false), rng(A1, true) }, 2 });          // 8 ADD -> A1
        ops.push_back({ { rng(A1, false), rng(A1, true) }, 1 });                         // 9 SOFTPLUS in place
        ops.push_back({ { rng(A1, false), rng(B, false), rng(A1, true) }, 2 });          // 10 scale MUL -> A1
        ops.push_back({ { rng(A1, false), rng(XA, true) }, 1 });                         // 11 GDN consumer
    } else {
        // No claim: each unary is a CPU island, so it is not in this pass.
        ops.push_back({ { rng(W, false), rng(S0, true) }, 1 });                          // 0 SSM_CONV
        ops.push_back({ { rng(S0, false) }, 1 });                                        // 1 sibling reader
        ops.push_back({ { rng(S0, false), rng(XS, true) }, 1 });                         // 2 consumer
        ops.push_back({ { rng(W, false), rng(G0, true) }, 1 });                          // 3 MUL_MAT
        ops.push_back({ { rng(G0, false), rng(XG, true) }, 1 });                         // 4 GDN consumer
        ops.push_back({ { rng(W, false), rng(A0, true) }, 1 });                          // 5 MUL_MAT
        ops.push_back({ { rng(A0, false), rng(B, false), rng(A1, true) }, 2 });          // 6 ADD
        ops.push_back({ { rng(A1, false), rng(B, false), rng(A1, true) }, 2 });          // 7 scale MUL
        ops.push_back({ { rng(A1, false), rng(XA, true) }, 1 });                         // 8 GDN consumer
    }
    return ops;
}

}  // namespace claim_edges

TEST(GaudiClaimEdges, ClaimedUnariesKeepTheirRawAndWarEdges) {
    using namespace claim_edges;
    const auto d = run(three_unary_pass(true), plant::none);

    // SILU: RAW on its producer, WAR on the earlier sibling reader.
    EXPECT_TRUE(has(d, 2, 0)) << "SILU input must wait on SSM_CONV's write";
    EXPECT_TRUE(has(d, 2, 1)) << "SILU output must wait on the earlier reader (WAR)";
    EXPECT_TRUE(has(d, 3, 2)) << "the SILU consumer must wait on the SILU write";
    // SIGMOID and SOFTPLUS keep every chain edge, the fused write included.
    EXPECT_TRUE(has(d, 5, 4)) << "SIGMOID input must wait on its MUL_MAT";
    EXPECT_TRUE(has(d, 6, 5)) << "the GDN must wait on the SIGMOID write";
    EXPECT_TRUE(has(d, 8, 7)) << "ADD must wait on its MUL_MAT";
    EXPECT_TRUE(has(d, 9, 8)) << "SOFTPLUS must wait on the ADD";
    EXPECT_TRUE(has(d, 10, 9)) << "the scale MUL must wait on the SOFTPLUS";
    EXPECT_TRUE(has(d, 11, 10)) << "the GDN must wait on the fused MUL";

    // The three claimed unaries coexist in one pass but their ranges are
    // disjoint, so no ordering edge between any two is needed -- and therefore
    // none can be dropped. This is the item-1 negative, pinned.
    EXPECT_FALSE(has(d, 2, 5)) << "SILU must not order on SIGMOID (disjoint)";
    EXPECT_FALSE(has(d, 5, 2)) << "SIGMOID must not order on SILU (disjoint)";
    EXPECT_FALSE(has(d, 2, 9)) << "SILU must not order on SOFTPLUS (disjoint)";
    EXPECT_FALSE(has(d, 9, 2)) << "SOFTPLUS must not order on SILU (disjoint)";
    EXPECT_FALSE(has(d, 5, 9)) << "SIGMOID must not order on SOFTPLUS (disjoint)";
}

TEST(GaudiClaimEdges, DroppedEdgePlantsFailThePins) {
    using namespace claim_edges;
    // Plant 1: M2's "in-place means already ordered". The input-RAW pin must
    // go false, or the pin above is blind.
    const auto in = run(three_unary_pass(true), plant::drop_input_raw);
    EXPECT_FALSE(has(in, 2, 0)) << "the input-RAW plant did not drop the SILU RAW edge";

    // Plant 2: M2's "order writers only". The output-WAR pin must go false.
    const auto out = run(three_unary_pass(true), plant::drop_output_war);
    EXPECT_FALSE(has(out, 2, 1)) << "the output-WAR plant did not drop the SILU WAR edge";
}

TEST(GaudiClaimEdges, ControlWithoutTheClaimIsUnchanged) {
    using namespace claim_edges;
    // With the unaries unclaimed they are CPU islands and absent from this
    // pass; the device ops keep the edges they always had, and two readers of
    // one range still do not order each other (h150).
    const auto d = run(three_unary_pass(false), plant::none);
    EXPECT_TRUE(has(d, 2, 0)) << "the SILU consumer still waits on the SSM_CONV write";
    EXPECT_TRUE(has(d, 4, 3)) << "the GDN still waits on its MUL_MAT";
    EXPECT_TRUE(has(d, 7, 6)) << "the scale MUL still waits on the ADD";
    EXPECT_TRUE(has(d, 8, 7)) << "the GDN still waits on the scale MUL";
    EXPECT_FALSE(has(d, 2, 1)) << "two readers must not create a WAR edge";
}

// h1357/h1391: L10 stores a pass that carries merged MME records and its
// liveness rule is unchanged. The same arena/repack stamps and word record find
// the entry; a changed generation, base, repack generation, word record, or a
// chunk past the live arena window does not. The full ordered MME record
// vector survives the store intact.
TEST(GaudiPassTable, MmePassFoundOnlyUnderMatchingStamps) {
    prepared_pass_table   table;
    constexpr uint64_t    key       = 0x1234;
    constexpr uint64_t    sram      = 0x90000000ull;
    constexpr uint64_t    window    = 0x10000;
    std::vector<uint64_t> words     = { 0x11, 0x22 };

    prepared_pass_table::entry e;
    e.gen        = 7;
    e.base       = sram;
    e.gen_repack = 3;
    e.words      = words;
    prepared_pass_table::pass p;
    p.ops = 6;
    for (uint32_t i = 0; i < 6; i++) {
        p.chunks.push_back({ sram + 0x40u + (uint64_t) i * 0x20u, 24u, 20u + i });
    }
    p.mmes.resize(2);
    p.mmes[0].present      = true;
    p.mmes[0].raw.present  = 1;
    p.mmes[0].raw.cb_bytes = 768;
    p.mmes[0].raw.cb_dev_va = sram + 0x10000u;
    p.mmes[0].raw.recipe_base_offset = 0x820;
    p.mmes[0].raw.target_value = 5;
    p.mmes[0].raw.cmpt_group_index = 0;
    p.mmes[0].after_chunks = 1;
    p.mmes[0].cb0.assign(768, 0xA5);
    p.mmes[0].cb1.assign(768, 0x5A);
    p.mmes[0].fenced  = false;
    p.mmes[0].mme_req = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_RESETS;
    p.mmes[1].present      = true;
    p.mmes[1].raw.present  = 1;
    p.mmes[1].raw.cb_bytes = 776;
    p.mmes[1].raw.cb_dev_va = sram + 0x20000u;
    p.mmes[1].raw.recipe_base_offset = 0x820;
    p.mmes[1].raw.target_value = 5;
    p.mmes[1].raw.cmpt_group_index = 0;
    p.mmes[1].after_chunks = 4;
    p.mmes[1].cb0.assign(776, 0xC3);
    p.mmes[1].cb1.assign(776, 0x3C);
    p.mmes[1].fenced  = true;
    p.mmes[1].mme_req = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR | GAUDI_MME_REQ_RESETS |
                        GAUDI_MME_REQ_REARM;
    ASSERT_TRUE(prepared_mme_valid(p));
    e.passes.push_back(std::move(p));

    ASSERT_EQ(table.insert(key, std::move(e), /*repack_moved=*/false, /*multi_on=*/true), -1);

    const prepared_pass_table::entry * hit = table.find(key, words, 7, sram, 3, sram, (size_t) window);
    ASSERT_NE(hit, nullptr);
    ASSERT_EQ(hit->passes.size(), 1u);
    ASSERT_EQ(hit->passes[0].mmes.size(), 2u);
    EXPECT_TRUE(hit->passes[0].mmes[0].present);
    EXPECT_EQ(hit->passes[0].mmes[0].after_chunks, 1u);
    EXPECT_EQ(hit->passes[0].mmes[0].cb0, std::vector<uint8_t>(768, 0xA5));
    EXPECT_EQ(hit->passes[0].mmes[0].cb1, std::vector<uint8_t>(768, 0x5A));
    EXPECT_EQ(hit->passes[0].mmes[0].mme_req,
              GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_RESETS);
    EXPECT_FALSE(hit->passes[0].mmes[0].fenced);
    EXPECT_EQ(hit->passes[0].mmes[1].after_chunks, 4u);
    EXPECT_EQ(hit->passes[0].mmes[1].raw.cb_dev_va, sram + 0x20000u);
    EXPECT_EQ(hit->passes[0].mmes[1].cb0, std::vector<uint8_t>(776, 0xC3));
    EXPECT_TRUE(hit->passes[0].mmes[1].fenced);
    EXPECT_EQ(hit->passes[0].mmes[1].mme_req,
              GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR | GAUDI_MME_REQ_RESETS |
                  GAUDI_MME_REQ_REARM);
    EXPECT_TRUE(prepared_mme_valid(hit->passes[0]));
    // The store rule: depth 1 and vendor_init are required, named otherwise.
    EXPECT_EQ(prepared_mme_store_refusal(hit->passes[0], true, true), nullptr);
    const char * depth_why = prepared_mme_store_refusal(hit->passes[0], false, true);
    ASSERT_NE(depth_why, nullptr);
    EXPECT_NE(std::string(depth_why).find("depth > 1"), std::string::npos);
    const char * form_why = prepared_mme_store_refusal(hit->passes[0], true, false);
    ASSERT_NE(form_why, nullptr);
    EXPECT_NE(std::string(form_why).find("vendor_init"), std::string::npos);
    // An empty MME list is every pre-change pass and is always storable.
    prepared_pass_table::pass plain;
    EXPECT_EQ(prepared_mme_store_refusal(plain, false, false), nullptr);

    // Every stamp the rule checks rejects the entry when it differs.
    EXPECT_EQ(table.find(key, words, 8, sram, 3, sram, (size_t) window), nullptr) << "arena generation";
    EXPECT_EQ(table.find(key, words, 7, sram + 0x1000u, 3, sram, (size_t) window), nullptr) << "arena base";
    EXPECT_EQ(table.find(key, words, 7, sram, 4, sram, (size_t) window), nullptr) << "repack generation";
    EXPECT_EQ(table.find(key, { 0x11, 0x23 }, 7, sram, 3, sram, (size_t) window), nullptr) << "word record";
    EXPECT_EQ(table.find(key, words, 7, sram, 3, sram, /*arena_used=*/0x40), nullptr) << "arena window";

    // The record validity names each refusal: a dropped/invalid record is
    // refused, never skipped.
    auto refusal = [](const prepared_pass_table::pass & x) {
        const char * w = prepared_mme_refusal(x);
        return w == nullptr ? std::string() : std::string(w);
    };
    const prepared_pass_table::pass good = hit->passes[0];
    auto expect = [&](prepared_pass_table::pass bad, const char * needle) {
        EXPECT_NE(refusal(bad).find(needle), std::string::npos) << refusal(bad);
    };
    {
        prepared_pass_table::pass bad = good;
        bad.mmes[0].present = false;
        expect(bad, "not present");
    }
    {
        prepared_pass_table::pass bad = good;
        bad.mmes[1].raw.present = 0;
        expect(bad, "no raw dispatch");
    }
    {
        prepared_pass_table::pass bad = good;
        bad.mmes[1].raw.cb_dev_va = 0;
        expect(bad, "no CB device VA");
    }
    {
        prepared_pass_table::pass bad = good;
        bad.mmes[0].raw.cb_bytes = 700;
        expect(bad, "neither 768 nor 776");
    }
    {
        prepared_pass_table::pass bad = good;
        bad.mmes[1].fenced = false;  // 776 B must be fenced
        expect(bad, "fenced flag");
    }
    {
        prepared_pass_table::pass bad = good;
        bad.mmes[1].after_chunks = 7;  // > chunks.size()
        expect(bad, "anchor is past the chunk list");
    }
    {
        prepared_pass_table::pass bad = good;
        bad.mmes[0].cb1.resize(100);
        expect(bad, "image size");
    }
    {
        prepared_pass_table::pass bad = good;
        bad.mmes[0].raw.cb_dev_va = 0x100u;  // < recipe_base_offset 0x820
        expect(bad, "underflows");
    }
    {
        prepared_pass_table::pass bad = good;
        bad.mmes[0].mme_req = 0x1000u;
        expect(bad, "unknown requirement bits");
    }
    {
        prepared_pass_table::pass bad = good;
        bad.mmes[0].after_chunks = 5;
        bad.mmes[1].after_chunks = 4;
        expect(bad, "non-decreasing");
    }
}

// h1391: queueing two MME records appends in order, each with its own anchor
// (the TPC-chunk count when it was queued), its exact CB images, its fenced
// state derived from cb_bytes and its requirement bitmask. raw.present == 0 is
// refused and leaves the list unchanged.
TEST(GaudiMmeQueue, TwoRecordsKeepOrderAnchorsAndRequirements) {
    std::vector<prepared_pass_table::mme_record> pending;
    gaudi_raw_dispatch raw0{};
    raw0.present            = 1;
    raw0.cb_bytes           = 776;
    raw0.cb_dev_va          = 0x10000000ull;
    raw0.recipe_base_offset = 0x820;
    raw0.target_value       = 5;
    raw0.cmpt_group_index   = 0;
    gaudi_raw_dispatch raw1 = raw0;
    raw1.cb_bytes           = 768;
    raw1.cb_dev_va          = 0x20000000ull;
    raw1.cmpt_group_index   = 1;

    std::vector<uint8_t> img0(776, 0x11), img0b(776, 0x22);
    std::vector<uint8_t> img1(768, 0x33), img1b(768, 0x44);
    const uint32_t       req0 = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_RESETS;
    const uint32_t       req1 = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR |
                          GAUDI_MME_REQ_RESETS | GAUDI_MME_REQ_REARM;
    ASSERT_TRUE(prepared_mme_queue(pending, raw0, 2, img0, img0b, req0));
    ASSERT_TRUE(prepared_mme_queue(pending, raw1, 5, img1, img1b, req1));
    ASSERT_EQ(pending.size(), 2u);
    EXPECT_EQ(pending[0].after_chunks, 2u);
    EXPECT_EQ(pending[0].raw.cb_dev_va, 0x10000000ull);
    EXPECT_EQ(pending[0].raw.cb_bytes, 776u);
    EXPECT_EQ(pending[0].raw.target_value, 5u);
    EXPECT_EQ(pending[0].raw.cmpt_group_index, 0u);
    EXPECT_TRUE(pending[0].fenced);
    EXPECT_EQ(pending[0].mme_req, req0);
    EXPECT_EQ(pending[0].cb0, img0);
    EXPECT_EQ(pending[0].cb1, img0b);
    EXPECT_EQ(pending[1].after_chunks, 5u);
    EXPECT_EQ(pending[1].raw.cb_dev_va, 0x20000000ull);
    EXPECT_EQ(pending[1].raw.cb_bytes, 768u);
    EXPECT_EQ(pending[1].raw.cmpt_group_index, 1u);
    EXPECT_FALSE(pending[1].fenced);
    EXPECT_EQ(pending[1].mme_req, req1);
    EXPECT_EQ(pending[1].cb0, img1);
    EXPECT_EQ(pending[1].cb1, img1b);

    gaudi_raw_dispatch empty{};
    EXPECT_FALSE(prepared_mme_queue(pending, empty, 6, img0, img0b, req0));
    EXPECT_EQ(pending.size(), 2u);
}

// h1391: the strip-per-pass fallback helper flushes once per strip (and the
// boundary-cost plan lives at its declaration in gaudi-launch.h).
TEST(GaudiMmeStripFallback, FlushesPassBetweenStrips) {
    struct counting_launcher : launcher {
        int flushes = 0;
        int launch(const gaudi_launch_desc &) override { return 0; }
        int synchronize() override { return 0; }
        int flush_pass() override {
            flushes++;
            return 0;
        }
    };
    counting_launcher l;
    for (int s = 0; s < 5; s++) {
        EXPECT_EQ(gaudi_launcher_strip_per_pass_flush(l), 0);
    }
    EXPECT_EQ(l.flushes, 5);
}

// h1357/h1391: the replay apply half, driven with a fake sink. A pass that
// carries MME records clears the cast/fence flags, installs the full vector,
// and copies every record's two images to its own CB VA and one stride later.
// A pass without records touches nothing; an invalid record or a copy failure
// clears the whole pending list and names the refusal.
TEST(GaudiPassReplay, MmeApplyPublishesBothImagesAndLeavesSignalsOff) {
    prepared_pass_table::pass p;
    p.chunks.resize(5);
    p.mmes.resize(2);
    p.mmes[0].present       = true;
    p.mmes[0].raw.present   = 1;
    p.mmes[0].raw.cb_bytes  = 776;
    p.mmes[0].raw.cb_dev_va = 0xABCD0000ull;
    p.mmes[0].after_chunks  = 1;
    p.mmes[0].cb0.assign(776, 0x11);
    p.mmes[0].cb1.assign(776, 0x22);
    p.mmes[0].fenced        = true;
    p.mmes[0].mme_req       = GAUDI_MME_REQ_RESETS | GAUDI_MME_REQ_REARM;
    p.mmes[1].present       = true;
    p.mmes[1].raw.present   = 1;
    p.mmes[1].raw.cb_bytes  = 768;
    p.mmes[1].raw.cb_dev_va = 0xCDEF0000ull;
    p.mmes[1].after_chunks  = 4;
    p.mmes[1].cb0.assign(768, 0x33);
    p.mmes[1].cb1.assign(768, 0x44);
    p.mmes[1].fenced        = false;
    p.mmes[1].mme_req       = GAUDI_MME_REQ_CAST_MONITORS;

    std::vector<prepared_pass_table::mme_record> pending;
    bool                                         cast_armed = true, fence_armed = true;
    std::vector<uint64_t>                        copied_at;
    std::vector<std::vector<uint8_t>>            copied_img;
    auto                                         copy = [&](uint64_t va, const std::vector<uint8_t> & img) {
        copied_at.push_back(va);
        copied_img.push_back(img);
        return true;
    };
    std::string why;
    ASSERT_TRUE(mme_replay_apply(p, pending, cast_armed, fence_armed, copy, &why)) << why;
    EXPECT_EQ(pending.size(), 2u);
    EXPECT_FALSE(cast_armed) << "a replay must not re-arm the cast signal";
    EXPECT_FALSE(fence_armed) << "a replay must not re-arm the widen fence";
    ASSERT_EQ(copied_at.size(), 4u);
    EXPECT_EQ(copied_at[0], 0xABCD0000ull);
    EXPECT_EQ(copied_at[1], 0xABCD0000ull + 0x400u) << "engine 1 is one seam stride later";
    EXPECT_EQ(copied_at[2], 0xCDEF0000ull);
    EXPECT_EQ(copied_at[3], 0xCDEF0000ull + 0x400u);
    EXPECT_EQ(copied_img[0], p.mmes[0].cb0);
    EXPECT_EQ(copied_img[1], p.mmes[0].cb1);
    EXPECT_EQ(copied_img[2], p.mmes[1].cb0);
    EXPECT_EQ(copied_img[3], p.mmes[1].cb1);
    EXPECT_EQ(pending[0].after_chunks, 1u);
    EXPECT_EQ(pending[1].after_chunks, 4u);
    EXPECT_EQ(pending[1].raw.cb_bytes, 768u);
    EXPECT_EQ(pending[0].mme_req, p.mmes[0].mme_req);

    // A pass without an MME leaves the pending list and flags untouched.
    prepared_pass_table::pass plain;
    int                       copies2 = 0;
    bool                      cast2 = true, fence2 = true;
    auto                      noop = [&](uint64_t, const std::vector<uint8_t> &) {
        copies2++;
        return true;
    };
    EXPECT_TRUE(mme_replay_apply(plain, pending, cast2, fence2, noop));
    EXPECT_EQ(pending.size(), 2u);
    EXPECT_TRUE(cast2);
    EXPECT_TRUE(fence2);
    EXPECT_EQ(copies2, 0);

    // An invalid record is refused by name and abandons the whole list.
    prepared_pass_table::pass bad = p;
    bad.mmes[1].after_chunks      = 9;
    std::vector<prepared_pass_table::mme_record> pending3;
    bool                                         cast3 = true, fence3 = true;
    int                                          copies3 = 0;
    auto                                         count_copy = [&](uint64_t, const std::vector<uint8_t> &) {
        copies3++;
        return true;
    };
    std::string why3;
    EXPECT_FALSE(mme_replay_apply(bad, pending3, cast3, fence3, count_copy, &why3));
    EXPECT_TRUE(pending3.empty()) << "a refused replay must never fold records later";
    EXPECT_EQ(copies3, 0);
    EXPECT_NE(why3.find("anchor is past the chunk list"), std::string::npos) << why3;

    // A refused copy abandons the dispatch set (including records published
    // before the failing one).
    std::vector<prepared_pass_table::mme_record> pending4 = { p.mmes[0] };
    bool                                         cast4 = true, fence4 = true;
    int                                          copies4 = 0;
    auto                                         fail_second = [&](uint64_t, const std::vector<uint8_t> &) {
        copies4++;
        return copies4 < 3;
    };
    std::string why4;
    EXPECT_FALSE(mme_replay_apply(p, pending4, cast4, fence4, fail_second, &why4));
    EXPECT_TRUE(pending4.empty()) << "a failed restore must never fold the dispatch later";
    EXPECT_EQ(copies4, 3);
    EXPECT_NE(why4.find("publish failed"), std::string::npos) << why4;
}

// h1391 gap B: the cast SOB target is the producer launch's ACTUAL partition
// count (captured in launch() from part_list.size() via
// gaudi_mme_cast_sod_for_parts and attached to the next queued MME record).
// The record's scal_pass_mme builder arms both cast monitors -- and their
// per-op re-arm words -- at that target; the MME monitor stays at 2. A K=1
// cast keeps cast_sod=1 and the exact pre-h1391 arm words (0x2FD80 / 0x4FE80)
// and monitor ids (1300/1301/1302).
TEST(GaudiMmeCastSod, MonitorTargetFollowsPartitionCountAndK1IsIdentical) {
    EXPECT_EQ(gaudi_mme_cast_sod_for_parts(4), 4u);
    EXPECT_EQ(gaudi_mme_cast_sod_for_parts(24), 24u);
    EXPECT_EQ(gaudi_mme_cast_sod_for_parts(1), 1u);
    EXPECT_EQ(gaudi_mme_cast_sod_for_parts(0), 1u) << "a cast never arms a monitor at 0";

    gaudi_raw_dispatch raw{};
    raw.present            = 1;
    raw.cb_bytes           = 776;
    raw.cb_dev_va          = 0x10000000ull;
    raw.recipe_base_offset = 0x820;
    raw.recipe_base_index  = 0;
    raw.target_value       = 5;
    raw.cmpt_group_index   = 0;
    raw.static_chunks      = 2;
    raw.static_ecb_list_eng_offset_chunks = 1;
    raw.single_static_chunk               = 1;
    const std::vector<uint8_t> img0(776, 0x11), img1(776, 0x22);
    const uint32_t             req = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR |
                         GAUDI_MME_REQ_RESETS | GAUDI_MME_REQ_REARM;

    // A 4-partition producer launch (parts_hint = 4): the queued record carries
    // cast_sod = 4 and its cast monitors arm at 4.
    std::vector<prepared_pass_table::mme_record> pending;
    ASSERT_TRUE(prepared_mme_queue(pending, raw, 1, img0, img1, req, gaudi_mme_cast_sod_for_parts(4)));
    ASSERT_EQ(pending.size(), 1u);
    EXPECT_EQ(pending[0].cast_sod, 4u);
    scal_pass_mme m4 = prepared_mme_to_scal(pending[0], 0);
    EXPECT_EQ(m4.n_mon, 3u);
    EXPECT_EQ(m4.n_arm, 3u);
    EXPECT_EQ(m4.mon[0].id, 1300u);
    EXPECT_EQ(m4.mon[1].id, 1301u);
    EXPECT_EQ(m4.mon[2].id, 1302u);
    EXPECT_EQ(m4.mon[0].arm_word, sm_objs::mon_arm_for_sob(0x401u, 4u, false));
    EXPECT_EQ(m4.mon[1].arm_word, sm_objs::mon_arm_for_sob(0x401u, 4u, false));
    EXPECT_EQ(m4.mon[2].arm_word, sm_objs::mon_arm_for_sob(0x400u, 2u, false));
    EXPECT_EQ(m4.arm[0].val, m4.mon[0].arm_word);
    EXPECT_EQ(m4.arm[1].val, m4.mon[1].arm_word);
    EXPECT_EQ(m4.arm[2].val, m4.mon[2].arm_word);
    EXPECT_NE(m4.mon[0].arm_word, sm_objs::mon_arm_for_sob(0x401u, 1u, false))
        << "a 4-partition cast must not arm the monitor at the old fixed 1";

    // A K=1 cast (the default): cast_sod = 1 and the identical arm words and
    // monitor/reset addresses as before.
    pending.clear();
    ASSERT_TRUE(prepared_mme_queue(pending, raw, 1, img0, img1, req));
    ASSERT_EQ(pending.size(), 1u);
    EXPECT_EQ(pending[0].cast_sod, 1u);
    scal_pass_mme m1 = prepared_mme_to_scal(pending[0], 0);
    EXPECT_EQ(m1.mon[0].arm_word, 0x2FD80u) << "mon 1300 on cast SOB 0x401 target 1";
    EXPECT_EQ(m1.mon[1].arm_word, 0x2FD80u) << "mon 1301 on cast SOB 0x401 target 1";
    EXPECT_EQ(m1.mon[2].arm_word, 0x4FE80u) << "mon 1302 on MME SOB 0x400 target 2";
    EXPECT_EQ(m1.arm[0].val, 0x2FD80u);
    EXPECT_EQ(m1.arm[1].val, 0x2FD80u);
    EXPECT_EQ(m1.arm[2].val, 0x4FE80u);
    EXPECT_EQ(m1.reset[0].addr, (uint32_t) (smsync::sob_addr(0, 0x400) & 0xFFFFFFFFull));
    EXPECT_EQ(m1.reset[1].addr, (uint32_t) (smsync::sob_addr(0, 0x401) & 0xFFFFFFFFull));
    EXPECT_EQ(m1.recipe_base_va, raw.cb_dev_va - raw.recipe_base_offset);

    // Record ri > 0 uses its own disjoint objects (SOB 0x402/0x403, monitors
    // 1303+) and arms its cast monitors at the record's own cast_sod.
    scal_pass_mme m14 = prepared_mme_to_scal(pending[0], 1);
    EXPECT_EQ(m14.mon[0].id, 1303u);
    EXPECT_EQ(m14.mon[0].arm_word, sm_objs::mon_arm_for_sob(0x403u, 1u, false));
    EXPECT_EQ(m14.mon[2].arm_word, sm_objs::mon_arm_for_sob(0x402u, 2u, false));
}

// h1391 gap B: cast_sod rides the L10 pass-cache record (store -> find ->
// replay apply) and a zero cast_sod is refused by name.
TEST(GaudiPassTable, CastSodRoundTripsAndZeroIsRefused) {
    prepared_pass_table   table;
    constexpr uint64_t    key    = 0x55AA;
    constexpr uint64_t    sram   = 0x90000000ull;
    constexpr uint64_t    window = 0x10000;
    std::vector<uint64_t> words  = { 0x71 };

    prepared_pass_table::pass p;
    p.chunks.resize(2);
    p.chunks[0] = { sram + 0x40u, 24u, 20u };
    p.chunks[1] = { sram + 0x60u, 24u, 21u };
    p.mmes.resize(1);
    p.mmes[0].present                   = true;
    p.mmes[0].raw.present               = 1;
    p.mmes[0].raw.cb_bytes              = 776;
    p.mmes[0].raw.cb_dev_va             = sram + 0x5000u;
    p.mmes[0].raw.recipe_base_offset    = 0x820;
    p.mmes[0].raw.target_value          = 5;
    p.mmes[0].raw.cmpt_group_index      = 0;
    p.mmes[0].after_chunks              = 1;
    p.mmes[0].cb0.assign(776, 0xAA);
    p.mmes[0].cb1.assign(776, 0xBB);
    p.mmes[0].fenced   = true;
    p.mmes[0].mme_req  = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR;
    p.mmes[0].cast_sod = 4;
    ASSERT_TRUE(prepared_mme_valid(p));
    EXPECT_EQ(p.mmes[0].cast_sod, 4u);

    prepared_pass_table::entry e;
    e.gen        = 1;
    e.base       = sram;
    e.gen_repack = 0;
    e.words      = words;
    e.passes.push_back(p);
    ASSERT_EQ(table.insert(key, std::move(e), /*repack_moved=*/false, /*multi_on=*/true), -1);
    const prepared_pass_table::entry * hit = table.find(key, words, 1, sram, 0, sram, (size_t) window);
    ASSERT_NE(hit, nullptr);
    ASSERT_EQ(hit->passes[0].mmes.size(), 1u);
    EXPECT_EQ(hit->passes[0].mmes[0].cast_sod, 4u);

    std::vector<prepared_pass_table::mme_record> pending;
    bool                                         cast_armed = true, fence_armed = true;
    int                                          copies     = 0;
    auto                                         copy       = [&](uint64_t, const std::vector<uint8_t> &) {
        copies++;
        return true;
    };
    std::string why;
    ASSERT_TRUE(mme_replay_apply(hit->passes[0], pending, cast_armed, fence_armed, copy, &why)) << why;
    ASSERT_EQ(pending.size(), 1u);
    EXPECT_EQ(pending[0].cast_sod, 4u);
    EXPECT_EQ(copies, 2);

    // cast_sod = 0 is refused by name: validity, the store rule, and replay.
    prepared_pass_table::pass bad = p;
    bad.mmes[0].cast_sod          = 0;
    const char * why_val          = prepared_mme_refusal(bad);
    ASSERT_NE(why_val, nullptr);
    EXPECT_NE(std::string(why_val).find("cast_sod"), std::string::npos) << why_val;
    const char * why_store = prepared_mme_store_refusal(bad, true, true);
    ASSERT_NE(why_store, nullptr);
    EXPECT_NE(std::string(why_store).find("cast_sod"), std::string::npos) << why_store;
    std::vector<prepared_pass_table::mme_record> pending_bad = { p.mmes[0] };
    bool                                         cast_b = true, fence_b = true;
    int                                          copies_b = 0;
    auto                                         copy_b = [&](uint64_t, const std::vector<uint8_t> &) {
        copies_b++;
        return true;
    };
    std::string why_b;
    EXPECT_FALSE(mme_replay_apply(bad, pending_bad, cast_b, fence_b, copy_b, &why_b));
    EXPECT_TRUE(pending_bad.empty());
    EXPECT_EQ(copies_b, 0);
    EXPECT_NE(why_b.find("cast_sod"), std::string::npos) << why_b;

    // Above the 15-bit monitor target field is refused too (no silent mask).
    prepared_pass_table::pass huge = p;
    huge.mmes[0].cast_sod          = 0x8000u;
    const char * why_huge          = prepared_mme_refusal(huge);
    ASSERT_NE(why_huge, nullptr);
    EXPECT_NE(std::string(why_huge).find("cast_sod"), std::string::npos) << why_huge;

    // A default-constructed record keeps cast_sod = 1 (the K=1 casts).
    prepared_pass_table::mme_record dflt;
    EXPECT_EQ(dflt.cast_sod, 1u);
}

// h1395: a strip graph is the cast pass followed by one K=1 MME-bearing pass
// per strip (6 passes for 5 strips), and it stores/replays as one ordered
// multi-pass entry: every strip record keeps its anchor, its two CB images
// (fenced 776 B), its requirement mask and its 24-part cast_sod; a replay
// re-publishes both images at raw.cb_dev_va and +stride and clears the one-shot
// flags; the key is stable across two identical graphs (words record decides);
// an arena generation change or a table clear (what arena_reset() does when
// the 48 MiB CB arena wraps) drops the entry; and a graph with three strip
// MUL_MATs (18 passes) exceeds the 16-pass cap and is refused by name.
TEST(GaudiPassTable, StripK1PassEntriesRoundTripAndKeyIsStable) {
    using namespace ggml::gaudi;
    prepared_pass_table   table;
    constexpr uint64_t    key     = 0x1395;
    constexpr uint64_t    sram    = 0x90000000ull;
    constexpr uint64_t    window  = 0x40000;
    constexpr uint32_t    n_strip = 5;
    std::vector<uint64_t> words   = { 0x5100, 0x5200, 0x5300 };

    prepared_pass_table::entry e;
    e.gen        = 4;
    e.base       = sram;
    e.gen_repack = 2;
    e.words      = words;
    // pass 0: the A activation cast, no MME.
    prepared_pass_table::pass cast_pass;
    cast_pass.ops = 1;
    cast_pass.chunks.push_back({ sram + 0x40u, 64u, 20u });
    e.passes.push_back(std::move(cast_pass));
    // passes 1..5: one K=1 strip pass each (cast signal/dequant/store chunks
    // plus the merged fenced ab MME record anchored after the dequant chunks).
    for (uint32_t s = 0; s < n_strip; s++) {
        prepared_pass_table::pass p;
        p.ops = 3;
        for (uint32_t i = 0; i < 4; i++) {
            p.chunks.push_back({ sram + 0x1000u + (uint64_t) (s * 4u + i) * 0x40u, 24u, 20u + i });
        }
        prepared_pass_table::mme_record m;
        m.present                = true;
        m.raw.present            = 1;
        m.raw.cb_bytes           = prepared_mme_fenced_bytes;
        m.raw.cb_dev_va          = 0x100000000ull + 0x820u;
        m.raw.recipe_base_offset = 0x820u;
        m.raw.target_value       = 5;
        m.raw.cmpt_group_index   = 0;
        m.after_chunks           = 1;
        m.cb0.assign(prepared_mme_fenced_bytes, (uint8_t) (0xA0u + s));
        m.cb1.assign(prepared_mme_fenced_bytes, (uint8_t) (0xB0u + s));
        m.fenced   = true;
        m.cast_sod = 24u;
        m.mme_req  = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR | GAUDI_MME_REQ_RESETS |
                    GAUDI_MME_REQ_REARM;
        p.mmes.push_back(std::move(m));
        ASSERT_TRUE(prepared_mme_valid(p));
        e.passes.push_back(std::move(p));
    }
    ASSERT_EQ(e.passes.size(), n_strip + 1u);
    const prepared_pass_table::entry stored = e;
    ASSERT_EQ(table.insert(key, std::move(e), /*repack_moved=*/false, /*multi_on=*/true), -1);

    // Stable across two identical graphs: the same key + word record hits.
    for (int graph = 0; graph < 2; graph++) {
        const prepared_pass_table::entry * hit = table.find(key, words, 4, sram, 2, sram, (size_t) window);
        ASSERT_NE(hit, nullptr);
        ASSERT_EQ(hit->passes.size(), n_strip + 1u);
        EXPECT_EQ(hit->passes[0].mmes.size(), 0u);
        for (uint32_t s = 0; s < n_strip; s++) {
            const prepared_pass_table::pass & p = hit->passes[s + 1u];
            ASSERT_EQ(p.mmes.size(), 1u);
            EXPECT_EQ(p.mmes[0].cast_sod, 24u);
            EXPECT_EQ(p.mmes[0].after_chunks, 1u);
            EXPECT_EQ(p.mmes[0].raw.cb_bytes, prepared_mme_fenced_bytes);
            EXPECT_TRUE(p.mmes[0].fenced);
            EXPECT_EQ(p.mmes[0].cb0, std::vector<uint8_t>(prepared_mme_fenced_bytes, (uint8_t) (0xA0u + s)));
            EXPECT_EQ(p.mmes[0].cb1, std::vector<uint8_t>(prepared_mme_fenced_bytes, (uint8_t) (0xB0u + s)));
            EXPECT_EQ(prepared_mme_store_refusal(p, /*queue_depth_one=*/true, /*vendor_init_form=*/true), nullptr);
        }
    }
    // Replay apply: every strip record's two images are re-published at the
    // stored CB VA and one stride later, and both one-shot flags are cleared.
    const prepared_pass_table::entry * hit = table.find(key, words, 4, sram, 2, sram, (size_t) window);
    ASSERT_NE(hit, nullptr);
    {
        std::vector<prepared_pass_table::mme_record> pending;
        bool                                         cast_armed = true, fence_armed = true;
        std::vector<std::pair<uint64_t, size_t>>     published;
        std::string                                  why;
        auto copy = [&](uint64_t va, const std::vector<uint8_t> & img) {
            published.push_back({ va, img.size() });
            return true;
        };
        ASSERT_TRUE(mme_replay_apply(hit->passes[1], pending, cast_armed, fence_armed, copy, &why)) << why;
        EXPECT_FALSE(cast_armed);
        EXPECT_FALSE(fence_armed);
        ASSERT_EQ(pending.size(), 1u);
        EXPECT_EQ(pending[0].cast_sod, 24u);
        ASSERT_EQ(published.size(), 2u);
        EXPECT_EQ(published[0].first, 0x100000000ull + 0x820u);
        EXPECT_EQ(published[1].first, 0x100000000ull + 0x820u + prepared_mme_engine_stride);
        EXPECT_EQ(published[0].second, prepared_mme_fenced_bytes);
    }
    // An arena generation/base change rejects the entry (find's stamp rule),
    // and the arena_reset() clear drops it outright.
    EXPECT_EQ(table.find(key, words, 5, sram, 2, sram, (size_t) window), nullptr) << "arena generation";
    EXPECT_EQ(table.find(key, words, 4, sram + 0x40u, 2, sram, (size_t) window), nullptr) << "arena base";
    table.clear();
    EXPECT_EQ(table.keys(), 0u);
    EXPECT_EQ(table.find(key, words, 4, sram, 2, sram, (size_t) window), nullptr);

    // Three strip MUL_MATs (3 x 6 = 18 passes) exceed max_passes = 16 and are
    // refused by name (counted as caps), not silently truncated.
    prepared_pass_table::entry big;
    big.gen    = 4;
    big.base   = sram;
    big.words  = words;
    big.passes = stored.passes;
    for (uint32_t k = 0; k < 2; k++) {
        for (const prepared_pass_table::pass & p : stored.passes) {
            big.passes.push_back(p);
        }
    }
    ASSERT_EQ(big.passes.size(), 3u * (n_strip + 1u));
    const int refused = table.insert(key, std::move(big), /*repack_moved=*/false, /*multi_on=*/true);
    EXPECT_EQ(refused, pass_cache_refused_caps);
    EXPECT_EQ(table.keys(), 0u) << "a cap-refused insert must not create an entry";
}

// h1391 gap A: two prepares on one launcher at offsets 0x820 and 0x100 share
// the one fixed 4 KiB slot-3 allocation/recipe base and return distinct,
// non-overlapping CB VAs (record 0 at base+0x820..0xF28, record 1 at
// base+0x100..0x808). An offset whose pair extent exceeds the slot-3 window is
// refused by name.
TEST_F(HlthunkLauncherTest, MmePrepareOffsetsShareOneSlotThreeBase) {
    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    ASSERT_NE(l, nullptr);
    ASSERT_GE(l->device_fd(), 0);

    using namespace ggml::gaudi;
    mme::desc_shape    shape = { 512, 256, 256 };
    mme::seam_operands ops   = { 0x100000ull, 0x200000ull, 0x300000ull, 0xFC101000u, /*bind_sob=*/true };

    gaudi_raw_dispatch r0{}, r1{}, r_bad{};
    std::string        err;
    ASSERT_TRUE(mme_prepare_fp16_ab(*l, shape, ops, &r0, mme::desc_dtype::fp16, &err, /*fence=*/true,
                                    /*trace=*/false))
        << err;
    EXPECT_EQ(r0.recipe_base_offset, 0x820u);
    EXPECT_EQ(r0.cb_bytes, mme::mme_fenced_cb_bytes);

    ASSERT_TRUE(mme_prepare_fp16_ab(*l, shape, ops, &r1, mme::desc_dtype::fp16, &err, /*fence=*/true,
                                    /*trace=*/false, /*recipe_base_offset=*/0x100u))
        << err;
    EXPECT_EQ(r1.recipe_base_offset, 0x100u);

    const uint64_t base0 = r0.cb_dev_va - r0.recipe_base_offset;
    const uint64_t base1 = r1.cb_dev_va - r1.recipe_base_offset;
    EXPECT_EQ(base0, base1) << "both records share the slot-3 allocation and recipe base";
    EXPECT_NE(r0.cb_dev_va, r1.cb_dev_va) << "record 1 must not overwrite record 0's CB";
    // Record 1's pair (offset 0x100: 0x100..0x808) ends before record 0's CB
    // (0x820) and both live inside the 4 KiB slot-3 window.
    EXPECT_LE(r1.cb_dev_va + mme::seam_engine_stride + r1.cb_bytes, r0.cb_dev_va);
    EXPECT_LE(r0.cb_dev_va + mme::seam_engine_stride + r0.cb_bytes, base0 + mme::mme_cb_slot3_bytes);

    // Exact boundary, pair extent (chunk 1 at +0x400 included): 0x900 + 0x400
    // + 768 = 0x1000 fits; one byte past (0x901) and the fenced CB at 0x900
    // (0x900 + 0x400 + 776 = 0x1008) do not. 0xF00 is out of bounds.
    EXPECT_TRUE(mme::mme_cb_slot3_fits(0x900u, mme::mme_cb_bytes)) << "768 B at 0x900 lands exactly on 0x1000";
    EXPECT_FALSE(mme::mme_cb_slot3_fits(0x901u, mme::mme_cb_bytes));
    EXPECT_FALSE(mme::mme_cb_slot3_fits(0x900u, mme::mme_fenced_cb_bytes));
    EXPECT_FALSE(mme::mme_cb_slot3_fits(0xF00u, mme::mme_fenced_cb_bytes));
    EXPECT_FALSE(mme::mme_cb_slot3_fits(0xF00u, mme::mme_cb_bytes));
    err.clear();
    EXPECT_FALSE(mme_prepare_fp16_ab(*l, shape, ops, &r_bad, mme::desc_dtype::fp16, &err, /*fence=*/true,
                                     /*trace=*/false, /*recipe_base_offset=*/0xF00u));
    EXPECT_NE(err.find("out of bounds"), std::string::npos) << err;
}

// h1394: the cumulative-SOB K=2 chain. Record 0 owns the two shared resets
// (0x400, 0x401) and its three monitors; record 1 owns its three monitors and
// no reset. Cast monitor targets are the cumulative cast_sod sums (24 then 48),
// MME monitor targets 2 then 4; monitor ids are 1306/1307/1310 (record 0) and
// 1308/1309/1311 (record 1), disjoint from the K=1/disjoint ids so the
// launcher's once-per-process arming can mix chains. Total per-op LBWs are
// 2 resets + 6 arms = 8 = 96 B. The TEST-ONLY plant forces record 1's cast
// target to 1.
// h1455: with the residency knob unset (the default ON) the hlthunk launcher
// still answers "not enabled" when the scal session is absent (the CI stub),
// so the dense claim's allow_resident=true request falls back to the shared
// slot-3 path byte for byte and the acquire/validate bridges stay inert
// (token 0 / false).
TEST(GaudiMmeResidentLaunch, MmeCbResidentFallsBackWithoutScal) {
    // Restore the knobs unconditionally, including on an early ASSERT return.
    struct env_guard {
        const char * name;
        bool         had = false;
        std::string  saved;
        explicit env_guard(const char * n) : name(n) {
            if (const char * v = ggml::gaudi::env_snapshot::instance().find(n)) {
                had   = true;
                saved = v;
            }
        }
        ~env_guard() {
            if (had) {
                env_writer::setenv(name, saved.c_str(), 1);
            } else {
                env_writer::unsetenv(name);
            }
        }
    };
    env_guard knob_guard("GGML_GAUDI_MME_CB_RESIDENT");
    env_guard batch_guard("GGML_GAUDI_BATCH");
    env_guard fake_guard("GGML_GAUDI_FAKE");
    env_guard path_guard("GGML_GAUDI_KERNEL_PATH");
    env_guard cache_guard("GGML_GAUDI_KERNEL_CACHE");
    env_writer::unsetenv("GGML_GAUDI_MME_CB_RESIDENT");
    env_writer::unsetenv("GGML_GAUDI_BATCH");
    env_writer::setenv("GGML_GAUDI_FAKE", stub_module_path().c_str(), 1);
    env_writer::setenv("GGML_GAUDI_KERNEL_PATH", GAUDI_KERNEL_ELF_DIR, 1);
    env_writer::setenv("GGML_GAUDI_KERNEL_CACHE", "0", 1);
    ASSERT_TRUE(gaudi_hlthunk_load());
    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    ASSERT_NE(l, nullptr);
    ASSERT_GE(l->device_fd(), 0);

    using namespace ggml::gaudi;
    EXPECT_FALSE(gaudi_launcher_mme_cb_resident_enabled(*l))
        << "the stub has no scal session, so residency cannot engage";
    EXPECT_FALSE(gaudi_launcher_mme_cb_resident_validate(*l, 1, 0x10000000ull + 0x820u, 0x820u, 0x1234u));

    struct stub_builder final : mme::mme_cb_resident_builder {
        int builds = 0;
        bool build(const mme::mme_cb_resident_key & k, uint64_t, uint8_t * cb0, uint8_t * cb1,
                   std::string *) override {
            builds++;
            std::memset(cb0, 0x11, k.cb_bytes);
            std::memset(cb1, 0x22, k.cb_bytes);
            return true;
        }
    } builder;
    const mme::mme_cb_resident_key key = mme::mme_resident_key_for(
        mme::desc_shape{ 1, 256, 512 }, mme::seam_operands{ 0x100000ull, 0x200000ull, 0x300000ull, 0xFC101000u, true },
        mme::desc_dtype::fp16, /*fenced=*/true, /*w_transposed=*/true, 0x820u);
    const mme::mme_cb_resident_result res = gaudi_launcher_mme_cb_resident_acquire(*l, key, builder);
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.token, 0u);
    EXPECT_EQ(res.base_va, 0u);
    EXPECT_EQ(builder.builds, 0) << "a disabled bridge never builds";

    mme::desc_shape    shape = { 512, 256, 256 };
    mme::seam_operands ops   = { 0x100000ull, 0x200000ull, 0x300000ull, 0xFC101000u, /*bind_sob=*/true };
    gaudi_raw_dispatch r0{}, r1{};
    std::string        err;
    ASSERT_TRUE(mme_prepare_fp16_ab(*l, shape, ops, &r0, mme::desc_dtype::fp16, &err, /*fence=*/true,
                                    /*trace=*/false, /*recipe_base_offset=*/0x820u, 0, 0, /*fast_moe=*/false,
                                    /*allow_resident=*/true))
        << err;
    ASSERT_TRUE(mme_prepare_fp16_ab(*l, shape, ops, &r1, mme::desc_dtype::fp16, &err, /*fence=*/true,
                                    /*trace=*/false, /*recipe_base_offset=*/0x100u, 0, 0, /*fast_moe=*/false,
                                    /*allow_resident=*/true))
        << err;
    EXPECT_EQ(r0.cb_dev_va - r0.recipe_base_offset, r1.cb_dev_va - r1.recipe_base_offset)
        << "the fallback keeps the one shared slot-3 base";
    EXPECT_EQ(r0.recipe_base_offset, 0x820u);
    EXPECT_EQ(r1.recipe_base_offset, 0x100u);
}

TEST(GaudiMmeCumulative, ChainTargetsMonitorsAndPlant) {
    using namespace ggml::gaudi;
    prepared_pass_table::mme_record recs[2] = {};
    for (uint32_t ri = 0; ri < 2; ri++) {
        auto & m                     = recs[ri];
        m.present                    = true;
        m.raw.present                = 1;
        m.raw.cb_bytes               = 776;
        m.raw.cb_dev_va              = 0x200000000ull + (ri == 0 ? 0x820u : 0x100u);
        m.raw.recipe_base_offset     = ri == 0 ? 0x820u : 0x100u;
        m.raw.recipe_base_index      = 0;
        m.raw.target_value           = 5;
        m.raw.cmpt_group_index       = 0;
        m.raw.static_chunks          = 2;
        m.raw.static_ecb_list_eng_offset_chunks = 1;
        m.after_chunks               = 24u + 24u * ri;
        m.fenced                     = true;
        m.mme_req                    = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR | GAUDI_MME_REQ_RESETS |
                    GAUDI_MME_REQ_REARM | GAUDI_MME_REQ_CUMULATIVE;
        m.cast_sod                   = 24u;
    }
    const scal_pass_mme m0 = prepared_mme_cumulative_to_scal(recs, 2, 0);
    const scal_pass_mme m1 = prepared_mme_cumulative_to_scal(recs, 2, 1);
    EXPECT_EQ(m0.recipe_base_va, 0x200000000ull);
    EXPECT_EQ(m0.cb_va_offset, 0x820u);
    EXPECT_EQ(m1.cb_va_offset, 0x100u);
    EXPECT_EQ(m0.recipe_base_va, m1.recipe_base_va) << "one shared slot-3 recipe base";
    EXPECT_EQ(m0.after_chunks, 24u);
    EXPECT_EQ(m1.after_chunks, 48u);
    EXPECT_EQ(m0.mme_req & GAUDI_MME_REQ_CUMULATIVE, GAUDI_MME_REQ_CUMULATIVE);

    EXPECT_EQ(m0.n_reset, 2u) << "record 0 resets the two shared SOBs";
    EXPECT_EQ(m0.reset[0].addr, (uint32_t) (smsync::sob_addr(0, 0x400) & 0xFFFFFFFFull));
    EXPECT_EQ(m0.reset[0].val, 0u);
    EXPECT_EQ(m0.reset[1].addr, (uint32_t) (smsync::sob_addr(0, 0x401) & 0xFFFFFFFFull));
    EXPECT_EQ(m0.reset[1].val, 0u);
    EXPECT_EQ(m1.n_reset, 0u) << "record 1 carries no resets";
    EXPECT_EQ(m0.n_mon + m1.n_mon, 6u);
    EXPECT_EQ(m0.n_arm + m1.n_arm, 6u);
    EXPECT_EQ(m0.n_reset + m0.n_arm + m1.n_reset + m1.n_arm, 8u) << "96 B of LBWs";

    // Record 0: cast pair 1306/1307 at target 24, MME monitor 1310 at target 2.
    EXPECT_EQ(m0.mon[0].id, 1306u);
    EXPECT_EQ(m0.mon[1].id, 1307u);
    EXPECT_EQ(m0.mon[2].id, 1310u);
    EXPECT_EQ(m0.mon[0].pay, 0x1000007ffc0ca2dcull);
    EXPECT_EQ(m0.mon[1].pay, 0x1000007ffc4ca2dcull);
    EXPECT_EQ(m0.mon[2].pay, 0x1000007ffc00a2dcull);
    EXPECT_EQ(m0.mon[0].arm_word, sm_objs::mon_arm_for_sob(0x401u, 24u, false));
    EXPECT_EQ(m0.mon[1].arm_word, sm_objs::mon_arm_for_sob(0x401u, 24u, false));
    EXPECT_EQ(m0.mon[2].arm_word, sm_objs::mon_arm_for_sob(0x400u, 2u, false));
    for (uint32_t mi = 0; mi < 3u; mi++) {
        EXPECT_EQ(m0.arm[mi].addr,
                  (uint32_t) (smsync::mon_addr(0, m0.mon[mi].id, smsync::mon_reg::arm) & 0xFFFFFFFFull));
        EXPECT_EQ(m0.arm[mi].val, m0.mon[mi].arm_word);
    }

    // Record 1: cast pair 1308/1309 at target 48, MME monitor 1311 at target 4.
    EXPECT_EQ(m1.mon[0].id, 1308u);
    EXPECT_EQ(m1.mon[1].id, 1309u);
    EXPECT_EQ(m1.mon[2].id, 1311u);
    EXPECT_EQ(m1.mon[0].arm_word, sm_objs::mon_arm_for_sob(0x401u, 48u, false));
    EXPECT_EQ(m1.mon[1].arm_word, sm_objs::mon_arm_for_sob(0x401u, 48u, false));
    EXPECT_EQ(m1.mon[2].arm_word, sm_objs::mon_arm_for_sob(0x400u, 4u, false));
    for (uint32_t mi = 0; mi < 3u; mi++) {
        EXPECT_EQ(m1.arm[mi].addr,
                  (uint32_t) (smsync::mon_addr(0, m1.mon[mi].id, smsync::mon_reg::arm) & 0xFFFFFFFFull));
        EXPECT_EQ(m1.arm[mi].val, m1.mon[mi].arm_word);
    }

    // The one-time arming program per record holds three monitors (180 B).
    uint8_t arm_out[256] = {};
    EXPECT_EQ(scal_tpc_pass_build_arm(m0.mon, m0.n_mon, arm_out, sizeof(arm_out)), 15u * SCAL_PASS_LBW_WRITE_BYTES);
    EXPECT_EQ(scal_tpc_pass_build_arm(m1.mon, m1.n_mon, arm_out, sizeof(arm_out)), 15u * SCAL_PASS_LBW_WRITE_BYTES);

    // TEST-ONLY negative plant: record 1's cast target becomes 1; everything
    // else (record 0, the MME monitor target) stays.
    const scal_pass_mme p0 = prepared_mme_cumulative_to_scal(recs, 2, 0, /*plant=*/true);
    const scal_pass_mme p1 = prepared_mme_cumulative_to_scal(recs, 2, 1, /*plant=*/true);
    EXPECT_EQ(p0.mon[0].arm_word, m0.mon[0].arm_word);
    EXPECT_EQ(p1.mon[0].arm_word, sm_objs::mon_arm_for_sob(0x401u, 1u, false));
    EXPECT_EQ(p1.mon[1].arm_word, sm_objs::mon_arm_for_sob(0x401u, 1u, false));
    EXPECT_EQ(p1.mon[2].arm_word, m1.mon[2].arm_word);
    EXPECT_EQ(p1.n_mon, m1.n_mon);
    EXPECT_EQ(p1.n_arm, m1.n_arm);

    // K=1 / disjoint conversion is untouched: record 0 still uses 1300..1302.
    const scal_pass_mme d0 = prepared_mme_to_scal(recs[0], 0);
    EXPECT_EQ(d0.mon[0].id, 1300u);
    EXPECT_EQ(d0.mon[1].id, 1301u);
    EXPECT_EQ(d0.mon[2].id, 1302u);
    EXPECT_EQ(d0.mon[2].arm_word, sm_objs::mon_arm_for_sob(0x400u, 2u, false));
}

// h1394: the L10 pass record validates the cumulative-chain flag: all-or-none,
// exactly two records, and the cumulative cast_sod sum inside the 15-bit arm
// target. A valid cumulative pass stores and replays its flag bits.
TEST(GaudiPassTable, CumulativeChainValidationAndReplay) {
    using namespace ggml::gaudi;
    prepared_pass_table::pass p;
    p.chunks.resize(4);
    for (uint32_t i = 0; i < 4; i++) {
        p.chunks[i] = { 0x90000000ull + 0x40u + (uint64_t) i * 0x20u, 24u, 20u + i };
    }
    p.mmes.resize(2);
    const uint32_t req = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR | GAUDI_MME_REQ_RESETS |
                         GAUDI_MME_REQ_REARM | GAUDI_MME_REQ_CUMULATIVE;
    for (uint32_t ri = 0; ri < 2; ri++) {
        auto & m                     = p.mmes[ri];
        m.present                    = true;
        m.raw.present                = 1;
        m.raw.cb_bytes               = 776;
        m.raw.cb_dev_va              = 0x90005000ull + (uint64_t) ri * 0x400ull;
        m.raw.recipe_base_offset     = ri == 0 ? 0x820u : 0x100u;
        m.raw.recipe_base_index      = 0;
        m.raw.target_value           = 5;
        m.raw.cmpt_group_index       = 0;
        m.after_chunks               = 1u + 2u * ri;
        m.cb0.assign(776, (uint8_t) (0x10 + ri));
        m.cb1.assign(776, (uint8_t) (0x20 + ri));
        m.fenced                     = true;
        m.mme_req                    = req;
        m.cast_sod                   = 24u;
    }
    ASSERT_TRUE(prepared_mme_valid(p));
    EXPECT_EQ(prepared_mme_store_refusal(p, true, true), nullptr);

    prepared_pass_table table;
    constexpr uint64_t  key    = 0xC0FFEE;
    constexpr uint64_t  sram   = 0x90000000ull;
    std::vector<uint64_t> words = { 0x31, 0x32 };
    prepared_pass_table::entry e;
    e.gen = 1; e.base = sram; e.gen_repack = 0; e.words = words; e.passes.push_back(p);
    ASSERT_EQ(table.insert(key, std::move(e), false, true), -1);
    const prepared_pass_table::entry * hit = table.find(key, words, 1, sram, 0, sram, 0x10000);
    ASSERT_NE(hit, nullptr);
    EXPECT_EQ(hit->passes[0].mmes[0].mme_req, req);
    EXPECT_EQ(hit->passes[0].mmes[1].mme_req, req);

    std::vector<prepared_pass_table::mme_record> pending;
    bool cast_armed = true, fence_armed = true;
    int copies = 0;
    std::string why;
    ASSERT_TRUE(mme_replay_apply(hit->passes[0], pending, cast_armed, fence_armed,
                                 [&](uint64_t, const std::vector<uint8_t> &) { copies++; return true; }, &why));
    EXPECT_EQ(pending.size(), 2u);
    EXPECT_EQ(pending[0].mme_req & GAUDI_MME_REQ_CUMULATIVE, GAUDI_MME_REQ_CUMULATIVE);
    EXPECT_EQ(pending[1].mme_req & GAUDI_MME_REQ_CUMULATIVE, GAUDI_MME_REQ_CUMULATIVE);
    EXPECT_EQ(pending[0].cast_sod, 24u);
    EXPECT_EQ(pending[1].cast_sod, 24u);
    EXPECT_EQ(copies, 4);

    auto refusal = [](const prepared_pass_table::pass & x) {
        const char * w = prepared_mme_refusal(x);
        return w == nullptr ? std::string() : std::string(w);
    };
    {
        prepared_pass_table::pass bad = p;
        bad.mmes[1].mme_req &= ~GAUDI_MME_REQ_CUMULATIVE;
        const std::string r = refusal(bad);
        EXPECT_NE(r.find("mix cumulative"), std::string::npos) << r;
    }
    {
        prepared_pass_table::pass bad = p;
        bad.mmes.resize(1);
        const std::string r = refusal(bad);
        EXPECT_NE(r.find("exactly 2 records"), std::string::npos) << r;
    }
    {
        prepared_pass_table::pass bad = p;
        bad.mmes[0].cast_sod = 20000u;
        bad.mmes[1].cast_sod = 20000u;
        const std::string r = refusal(bad);
        EXPECT_NE(r.find("15-bit monitor target"), std::string::npos) << r;
    }
    {
        prepared_pass_table::pass bad = p;
        bad.mmes[0].mme_req = 0x1000u;  // still an unknown bit
        const std::string r = refusal(bad);
        EXPECT_NE(r.find("unknown requirement bits"), std::string::npos) << r;
    }
}

// h1394: the view span used by the launcher's range tracking respects explicit
// element strides; dense views keep the exact old product.
TEST(GaudiLaunchDesc, ViewSpanBytesRespectStrides) {
    using namespace ggml::gaudi;
    gaudi_tensor_view v = {};
    v.element_size      = 4;
    v.dims[0]           = 64;
    v.dims[1]           = 64;
    v.dims[2]           = 16;
    EXPECT_EQ(gaudi_view_span_bytes(v), (uint64_t) 64 * 64 * 16 * 4) << "all-zero strides = dense product";
    v.strides[0] = 1;
    v.strides[1] = 64;
    v.strides[2] = 17408;  // stripped dst {64, nb, n_tok} token stride N
    EXPECT_EQ(gaudi_view_span_bytes(v), ((uint64_t) (16 - 1) * 17408 + (uint64_t) 64 * 64) * 4);
    v.element_size = 2;
    v.strides[2]   = 4096;  // strip src token stride strip_n (dense)
    EXPECT_EQ(gaudi_view_span_bytes(v), (uint64_t) 64 * 64 * 16 * 2);

    gaudi_tensor_view w = {};
    w.element_size      = 1;
    w.dims[0]           = 4;
    w.dims[1]           = 3;
    w.strides[0]        = 2;
    w.strides[1]        = 8;
    EXPECT_EQ(gaudi_view_span_bytes(w), (uint64_t) 22 + 1u);
}

// h1400: the real launcher's batch-arena reservation hooks report the same
// worst-case per-launch append the auto-flush guard in launch() uses
// (parts * 0x2000 + 8 * 0x2000 + 64 KiB), and are inert when the image arena
// is off. Only the formula and the no-arena answer are pinned here; the
// arena-reset branch needs a real batch session with a nearly full arena.
TEST_F(HlthunkLauncherTest, BatchArenaReservationBytesMatchTheAutoFlushGuard) {
    env_writer::setenv("GGML_GAUDI_BATCH", "1", 1);
    env_writer::unsetenv("GGML_GAUDI_IMG_ARENA");
    {
        std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
        ASSERT_NE(l, nullptr);
        const uint64_t base  = 8ull * 0x2000ull + (64ull << 10);
        const uint64_t op24  = 24ull * 0x2000ull + base;
        const uint64_t op1   = 1ull * 0x2000ull + base;
        EXPECT_EQ(l->batch_arena_op_bytes(24), op24);
        EXPECT_EQ(l->batch_arena_op_bytes(1), op1);
        EXPECT_EQ(l->ensure_batch_arena(0), 0);
        // The pair path's reservation is 2 dequant + 2 store launches.
        const uint64_t pair_need = 2ull * (l->batch_arena_op_bytes(24) + l->batch_arena_op_bytes(1));
        EXPECT_EQ(pair_need, 2ull * (op24 + op1));
        EXPECT_LT(pair_need, 1ull << 20) << "the pair's reservation must fit an empty arena";
    }
    env_writer::setenv("GGML_GAUDI_IMG_ARENA", "0", 1);
    {
        std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
        ASSERT_NE(l, nullptr);
        EXPECT_EQ(l->batch_arena_op_bytes(24), 0u) << "no image arena = no reservation";
        EXPECT_EQ(l->ensure_batch_arena(1ull << 30), 0) << "no image arena = never refuses";
    }
    env_writer::unsetenv("GGML_GAUDI_IMG_ARENA");
    env_writer::setenv("GGML_GAUDI_BATCH", "0", 1);
}

// h1452: the merged-MoE graph exemption flag's life cycle on the real launcher:
// reset at graph_begin(), set by exempt_graph_from_op_cut() (the merged route-C
// dispatch), and the tail-merge lookahead is requested only when the cut is
// enabled and the constructor-read tail knob is ON.
TEST_F(HlthunkLauncherTest, CutExemptFlagLifecycleAndTailKnob) {
    env_writer::setenv("GGML_GAUDI_BATCH", "1", 1);
    env_writer::unsetenv("GGML_GAUDI_BATCH_CUT_OPS");
    env_writer::unsetenv("GGML_GAUDI_BATCH_CUT_TAIL_MERGE");
    {
        std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
        ASSERT_NE(l, nullptr);
        EXPECT_FALSE(l->cut_exempt_graph());
        EXPECT_TRUE(l->cut_tail_lookahead_wanted()) << "batch + cut 7 + tail merge default ON";
        l->exempt_graph_from_op_cut();
        EXPECT_TRUE(l->cut_exempt_graph()) << "set by the merged route-C dispatch hook";
        l->graph_begin(4);
        EXPECT_FALSE(l->cut_exempt_graph()) << "graph_begin resets the exemption";
    }
    env_writer::setenv("GGML_GAUDI_BATCH_CUT_TAIL_MERGE", "0", 1);
    {
        std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
        ASSERT_NE(l, nullptr);
        EXPECT_FALSE(l->cut_tail_lookahead_wanted()) << "GGML_GAUDI_BATCH_CUT_TAIL_MERGE=0";
    }
    env_writer::unsetenv("GGML_GAUDI_BATCH_CUT_TAIL_MERGE");
    env_writer::setenv("GGML_GAUDI_BATCH_CUT_OPS", "0", 1);
    {
        std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
        ASSERT_NE(l, nullptr);
        EXPECT_FALSE(l->cut_tail_lookahead_wanted()) << "cut disabled";
    }
    env_writer::unsetenv("GGML_GAUDI_BATCH_CUT_OPS");
    env_writer::setenv("GGML_GAUDI_BATCH", "0", 1);
}

// h1403 (W8): the MME -> TPC fence fan-out record. One armed monitor performs
// up to 4 payload writes (mon config wr_num = count-1) from consecutive
// payload banks, one per active TPC's CP_FENCE3_RDATA[4] register; monitor ids
// 1312..1335 are reserved for the chain (disjoint from 1300..1311). Only armed
// entries carry a per-op re-arm word: 2 cast + ceil(n/4) fan-out <= 8 LBW.
TEST(GaudiMmeFanout, MonitorGroupsAndArmWords) {
    using namespace ggml::gaudi;
    prepared_pass_table::mme_record rec{};
    rec.present                               = true;
    rec.raw.present                           = 1;
    rec.raw.cb_bytes                          = 776;
    rec.raw.cb_dev_va                         = 0x100000820ull;
    rec.raw.recipe_base_offset                = 0x820;
    rec.raw.recipe_base_index                 = 0;
    rec.raw.target_value                      = 5;
    rec.raw.cmpt_group_index                  = 0;
    rec.raw.static_chunks                     = 2;
    rec.raw.static_ecb_list_eng_offset_chunks = 1;
    rec.after_chunks                          = 48;
    rec.fenced                                = true;
    rec.mme_req = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR | GAUDI_MME_REQ_RESETS |
                  GAUDI_MME_REQ_REARM | GAUDI_MME_REQ_TPC_FANOUT;
    rec.cast_sod  = 24;
    rec.fence_tpc = { 0, 1, 6, 7, 23 };
    const scal_pass_mme m = prepared_mme_to_scal(rec, 0);
    EXPECT_EQ(m.n_mon, 7u) << "2 cast monitors + 5 destination banks";
    EXPECT_EQ(m.n_arm, 4u) << "2 cast + 2 armed fan-out monitors (groups of 4)";
    EXPECT_EQ(m.mon[0].id, 1300u);
    EXPECT_EQ(m.mon[1].id, 1301u);
    EXPECT_EQ(m.mon[2].id, 1312u);
    EXPECT_EQ(m.mon[2].pay, gaudi_mme_tpc_fence3_addr(0u));
    EXPECT_EQ(m.mon[2].pay, 0x1000007ffc00a2dcull) << "TPC0 is the shipped single-part payload";
    EXPECT_EQ(m.mon[2].config, 3u << 5) << "wr_num=3: four payload writes";
    EXPECT_EQ(m.mon[2].arm_word, sm_objs::mon_arm_for_sob(0x400u, 2u, false));
    for (uint32_t d = 1; d < 4u; d++) {
        EXPECT_EQ(m.mon[2 + d].id, 1312u + d);
        EXPECT_EQ(m.mon[2 + d].pay, gaudi_mme_tpc_fence3_addr(rec.fence_tpc[d]));
        EXPECT_EQ(m.mon[2 + d].config, 0u);
        EXPECT_EQ(m.mon[2 + d].arm_word, 0u) << "a payload bank is never armed";
    }
    EXPECT_EQ(gaudi_mme_tpc_fence3_addr(6u), 0x1000007ffc20a2dcull) << "dcore1/tpc0";
    EXPECT_EQ(m.mon[6].id, 1316u) << "second group's armed monitor";
    EXPECT_EQ(m.mon[6].pay, gaudi_mme_tpc_fence3_addr(23u));
    EXPECT_EQ(m.mon[6].pay, 0x1000007ffc65a2dcull) << "dcore3/tpc5";
    EXPECT_EQ(m.mon[6].config, 0u) << "tail group count 1 -> wr_num 0";
    EXPECT_EQ(m.mon[6].arm_word, sm_objs::mon_arm_for_sob(0x400u, 2u, false));
    // only the armed monitors are re-armed per op, in record order
    EXPECT_EQ(m.arm[0].addr, (uint32_t) (smsync::mon_addr(0, 1300u, smsync::mon_reg::arm) & 0xFFFFFFFFull));
    EXPECT_EQ(m.arm[1].addr, (uint32_t) (smsync::mon_addr(0, 1301u, smsync::mon_reg::arm) & 0xFFFFFFFFull));
    EXPECT_EQ(m.arm[2].addr, (uint32_t) (smsync::mon_addr(0, 1312u, smsync::mon_reg::arm) & 0xFFFFFFFFull));
    EXPECT_EQ(m.arm[3].addr, (uint32_t) (smsync::mon_addr(0, 1316u, smsync::mon_reg::arm) & 0xFFFFFFFFull));
    EXPECT_EQ(m.arm[2].val, m.mon[2].arm_word);
    EXPECT_EQ(m.arm[3].val, m.mon[6].arm_word);

    // the one-time arming builder: an armed slot is 5 LBW (config, addr lo/hi,
    // data, arm), a payload bank 4 LBW (no arm).
    uint8_t arm_out[256] = {};
    EXPECT_EQ(scal_tpc_pass_build_arm(m.mon + 2, 4, arm_out, sizeof(arm_out)), 17u * SCAL_PASS_LBW_WRITE_BYTES);
    EXPECT_EQ(scal_tpc_pass_build_arm(m.mon + 6, 1, arm_out, sizeof(arm_out)), 5u * SCAL_PASS_LBW_WRITE_BYTES);

    // the full 24-TPC fan-out: 2 + 24 entries, 2 + 6 = 8 re-arm LBWs (the cap).
    rec.fence_tpc.clear();
    for (uint32_t t = 0; t < 24u; t++) {
        rec.fence_tpc.push_back((uint8_t) t);
    }
    scal_pass_mme m24 = prepared_mme_to_scal(rec, 0);
    EXPECT_EQ(m24.n_mon, 26u);
    EXPECT_EQ(m24.n_arm, 8u);
    for (uint32_t g = 0; g < 6u; g++) {
        EXPECT_EQ(m24.mon[2 + 4u * g].id, gaudi_mme_fanout_mon_base(g));
        EXPECT_EQ(m24.mon[2 + 4u * g].config, 3u << 5);
        EXPECT_EQ(m24.mon[2 + 4u * g].arm_word, sm_objs::mon_arm_for_sob(0x400u, 2u, false));
        for (uint32_t j = 1; j < 4u; j++) {
            EXPECT_EQ(m24.mon[2 + 4u * g + j].arm_word, 0u);
            EXPECT_EQ(m24.mon[2 + 4u * g + j].pay, gaudi_mme_tpc_fence3_addr(4u * g + j));
        }
    }
    EXPECT_EQ(gaudi_mme_fanout_mon_base(5u) + 3u, 1335u);

    // the merged scheduler program with a full fan-out record fits one 256-B
    // chunk: header 48 + resets 2*12 + arms 8*12 + (3 TPC lists + 1 MME)*12.
    m24.arm_due = false;
    m24.after_chunks = 48u;
    std::vector<scal_pass_chunk> chunks;
    for (uint32_t l = 0; l < 3u; l++) {
        for (uint32_t t = 0; t < 24u; t++) {
            chunks.push_back({ 0x10000000ull + (uint64_t) chunks.size() * 0x800ull, 256u, gaudi2_tpc_qid(t, 0), 0u });
        }
    }
    scal_pass_opts o{};
    o.recipe_base_va = 0x10000000ull;
    o.mmes.push_back(m24);
    std::vector<uint8_t> area(8192u, 0), prog(256u, 0);
    scal_tpc_pass_plan   plan{};
    std::string          err;
    ASSERT_TRUE(scal_tpc_pass_build(chunks.data(), chunks.size(), o, area.data(), (uint32_t) area.size(),
                                    0x10000000u, prog.data(), (uint32_t) prog.size(), &plan, &err))
        << err;
    EXPECT_EQ(plan.n_lists, 4u) << "3 TPC lists (amax, quant, epilogue) + 1 MME dispatch";
    EXPECT_EQ(plan.n_descriptors, 72u);
    EXPECT_EQ(plan.program_bytes, 216u);
}

// h1403 (W8): the fan-out record's L10 validation and round trip.
TEST(GaudiPassTable, FanoutRecordValidationAndRoundTrip) {
    using namespace ggml::gaudi;
    prepared_pass_table::pass p;
    p.chunks.resize(2);
    p.chunks[0] = { 0x90000040ull, 24u, 20u };
    p.chunks[1] = { 0x90000060ull, 24u, 21u };
    p.mmes.resize(1);
    auto & m                      = p.mmes[0];
    m.present                     = true;
    m.raw.present                 = 1;
    m.raw.cb_bytes                = 776;
    m.raw.cb_dev_va               = 0x90005000ull;
    m.raw.recipe_base_offset      = 0x820;
    m.raw.target_value            = 5;
    m.raw.cmpt_group_index        = 0;
    m.after_chunks                = 2;
    m.cb0.assign(776, 0x11);
    m.cb1.assign(776, 0x22);
    m.fenced = true;
    m.mme_req = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR | GAUDI_MME_REQ_RESETS |
                GAUDI_MME_REQ_REARM | GAUDI_MME_REQ_TPC_FANOUT;
    m.cast_sod  = 24;
    m.fence_tpc = { 0, 3, 7 };
    ASSERT_TRUE(prepared_mme_valid(p));
    EXPECT_EQ(prepared_mme_store_refusal(p, true, true), nullptr);

    prepared_pass_table   table;
    constexpr uint64_t    key   = 0xF1403;
    constexpr uint64_t    sram  = 0x90000000ull;
    std::vector<uint64_t> words = { 0x41 };
    prepared_pass_table::entry e;
    e.gen = 1;
    e.base = sram;
    e.gen_repack = 0;
    e.words = words;
    e.passes.push_back(p);
    ASSERT_EQ(table.insert(key, std::move(e), false, true), -1);
    const prepared_pass_table::entry * hit = table.find(key, words, 1, sram, 0, sram, 0x10000);
    ASSERT_NE(hit, nullptr);
    ASSERT_EQ(hit->passes[0].mmes.size(), 1u);
    EXPECT_EQ(hit->passes[0].mmes[0].fence_tpc, (std::vector<uint8_t>{ 0, 3, 7 }));
    std::vector<prepared_pass_table::mme_record> pending;
    bool                                         cast_a = true, fence_a = true;
    int                                          copies = 0;
    std::string                                  why;
    ASSERT_TRUE(mme_replay_apply(hit->passes[0], pending, cast_a, fence_a,
                                 [&](uint64_t, const std::vector<uint8_t> &) { copies++; return true; }, &why))
        << why;
    ASSERT_EQ(pending.size(), 1u);
    EXPECT_EQ(pending[0].mme_req & GAUDI_MME_REQ_TPC_FANOUT, GAUDI_MME_REQ_TPC_FANOUT);
    EXPECT_EQ(pending[0].fence_tpc, (std::vector<uint8_t>{ 0, 3, 7 }));
    EXPECT_EQ(copies, 2);

    auto refusal = [](const prepared_pass_table::pass & x) {
        const char * w = prepared_mme_refusal(x);
        return w == nullptr ? std::string() : std::string(w);
    };
    {
        prepared_pass_table::pass bad = p;
        bad.mmes[0].fence_tpc.clear();
        EXPECT_NE(refusal(bad).find("no TPC destinations"), std::string::npos) << refusal(bad);
    }
    {
        prepared_pass_table::pass bad = p;
        bad.mmes[0].fence_tpc         = { 0, 0 };
        EXPECT_NE(refusal(bad).find("repeats"), std::string::npos) << refusal(bad);
    }
    {
        prepared_pass_table::pass bad = p;
        bad.mmes[0].fence_tpc         = { 24 };
        EXPECT_NE(refusal(bad).find("outside 0..23"), std::string::npos) << refusal(bad);
    }
    {
        prepared_pass_table::pass bad = p;
        bad.mmes[0].fence_tpc.assign(25, 0);
        EXPECT_NE(refusal(bad).find("too many"), std::string::npos) << refusal(bad);
    }
    {
        prepared_pass_table::pass bad = p;
        bad.mmes[0].mme_req &= ~GAUDI_MME_REQ_TPC_FANOUT;
        EXPECT_NE(refusal(bad).find("without the fan-out bit"), std::string::npos) << refusal(bad);
    }
    {
        prepared_pass_table::pass bad = p;
        bad.mmes[0].mme_req |= GAUDI_MME_REQ_CUMULATIVE;
        EXPECT_NE(refusal(bad).find("mutually exclusive"), std::string::npos) << refusal(bad);
    }
    {
        prepared_pass_table::pass bad = p;
        bad.mmes.push_back(p.mmes[0]);
        EXPECT_NE(refusal(bad).find("only MME record"), std::string::npos) << refusal(bad);
    }
}


// h1410: the grouped multi-program MME pass (one 256-B program per record) and
// the per-record monitor id banks.
TEST(GaudiMmeFanout, MultiBankMonitorLayout) {
    using namespace ggml::gaudi;
    prepared_pass_table::mme_record rec{};
    rec.present                               = true;
    rec.raw.present                           = 1;
    rec.raw.cb_bytes                          = 776;
    rec.raw.cb_dev_va                         = 0x100000820ull;
    rec.raw.recipe_base_offset                = 0x820;
    rec.raw.recipe_base_index                 = 0;
    rec.raw.target_value                      = 5;
    rec.raw.cmpt_group_index                  = 0;
    rec.raw.static_chunks                     = 2;
    rec.raw.static_ecb_list_eng_offset_chunks = 1;
    rec.after_chunks                          = 3;
    rec.prog_first                            = 0;
    rec.prog_last                             = 5;
    rec.fenced                                = true;
    rec.mme_req = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR | GAUDI_MME_REQ_RESETS |
                  GAUDI_MME_REQ_REARM | GAUDI_MME_REQ_TPC_FANOUT;
    rec.cast_sod  = 8;
    rec.fence_tpc = { 0, 1, 2, 3, 4 };
    // record 1, bank base 1344 + (1*2+0)*28 = 1400
    const scal_pass_mme m1 = prepared_mme_to_scal(rec, 1, /*multi_bank=*/true, 1400u);
    EXPECT_EQ(m1.mon[0].id, 1400u);
    EXPECT_EQ(m1.mon[1].id, 1401u);
    EXPECT_EQ(m1.mon[2].id, 1402u);
    EXPECT_EQ(m1.mon[6].id, 1406u);
    for (uint32_t d = 0; d < 5u; d++) {
        EXPECT_EQ(m1.mon[2 + d].id, 1402u + d);
        EXPECT_EQ(m1.mon[2 + d].pay, gaudi_mme_tpc_fence3_addr(rec.fence_tpc[d]));
    }
    EXPECT_EQ(m1.mon[2].arm_word, sm_objs::mon_arm_for_sob(gaudi_mme_sob_mme(1), 2u, false));
    EXPECT_EQ(m1.mon[0].arm_word, sm_objs::mon_arm_for_sob(gaudi_mme_sob_cast(1), 8u, false));
    EXPECT_EQ(m1.reset[0].addr, (uint32_t) (smsync::sob_addr(0, gaudi_mme_sob_mme(1)) & 0xFFFFFFFFull));
    EXPECT_EQ(m1.reset[1].addr, (uint32_t) (smsync::sob_addr(0, gaudi_mme_sob_cast(1)) & 0xFFFFFFFFull));
    // 2 cast + 2 armed fan-out groups = 4 re-arm words
    EXPECT_EQ(m1.n_arm, 4u);
    // the legacy single-record layout is byte-for-byte unchanged
    const scal_pass_mme m0 = prepared_mme_to_scal(rec, 0);
    EXPECT_EQ(m0.mon[0].id, 1300u);
    EXPECT_EQ(m0.mon[2].id, 1312u);
}

// h1412: the legacy fan-out monitor re-arm must compare the destination TPC
// identity, not only the destination count. A rotated single-record MoE chunk
// has one destination on every pass (count 1) but a different TPC each time;
// its monitor payload address is that TPC's fence register, so a count-only
// check left the previous pass's fence address in place (the epilogue then
// waits on a fence nobody credits).
TEST(GaudiMmeFanout, CastChainMonitorLayout) {
    using namespace ggml::gaudi;
    prepared_pass_table::mme_record rec{};
    rec.present                               = true;
    rec.raw.present                           = 1;
    rec.raw.cb_bytes                          = 776;
    rec.raw.cb_dev_va                         = 0x100000820ull;
    rec.raw.recipe_base_offset                = 0x820;
    rec.raw.recipe_base_index                 = 0;
    rec.raw.target_value                      = 5;
    rec.raw.cmpt_group_index                  = 0;
    rec.raw.static_chunks                     = 2;
    rec.raw.static_ecb_list_eng_offset_chunks = 1;
    rec.after_chunks                          = 3;
    rec.prog_first                            = 0;
    rec.prog_last                             = 5;
    rec.fenced                                = true;
    rec.mme_req = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR | GAUDI_MME_REQ_RESETS |
                  GAUDI_MME_REQ_REARM | GAUDI_MME_REQ_TPC_FANOUT | GAUDI_MME_REQ_CAST_CHAIN;
    rec.cast_sod  = 1;
    rec.fence_tpc = { 7 };
    const uint32_t mon_base      = 1344u + (2u * 2u + 0u) * 28u;
    const uint32_t prev_cast_sob = gaudi_mme_sob_cast(1u);
    const uint64_t chain_pay     = gaudi_mme_tpc_fence2_addr(7u);
    // h1412: fence 2 is one fence-id stride (5 RDATA regs * 4 B = 0x14) below
    // fence 3 on the same TPC, so the cast chain and the MME->epilogue widen
    // never share a counter.
    EXPECT_EQ(gaudi_mme_tpc_fence3_addr(7u) - gaudi_mme_tpc_fence2_addr(7u), 0x14ull);
    const scal_pass_mme m = prepared_mme_to_scal(rec, 2u, /*multi_bank=*/true, mon_base, mon_base + 3u,
                                                 prev_cast_sob, 4u, chain_pay);
    ASSERT_EQ(m.n_mon, 4u);
    EXPECT_EQ(m.mon[3].id, mon_base + 3u);
    EXPECT_EQ(m.mon[3].pay, chain_pay);
    EXPECT_EQ(m.mon[3].config, 0u);
    EXPECT_EQ(m.mon[3].arm_word, sm_objs::mon_arm_for_sob(prev_cast_sob, 4u, false));
    EXPECT_EQ(m.n_arm, 4u) << "the chain monitor is re-armed with the other armed monitors";
    EXPECT_TRUE(m.has_arm_reset);
    EXPECT_EQ(m.arm_reset_sob, prev_cast_sob);
    EXPECT_EQ(m.arm_reset.addr, (uint32_t) (smsync::sob_addr(0, prev_cast_sob) & 0xFFFFFFFFull));
    EXPECT_EQ(m.arm_reset.val, 0u);
    // Without the chain arguments the monitor set is unchanged.
    const scal_pass_mme m0 = prepared_mme_to_scal(rec, 2u, /*multi_bank=*/true, mon_base);
    EXPECT_EQ(m0.n_mon, 3u);
    EXPECT_FALSE(m0.has_arm_reset);
}

TEST(GaudiMmeFanout, ReArmOnDestinationTpcChange) {
    using namespace ggml::gaudi;
    // first use: nothing armed yet
    EXPECT_FALSE(mme_fanout_group_matches({}, { 4 }, 0));
    // same single destination: no re-arm
    EXPECT_TRUE(mme_fanout_group_matches({ 4 }, { 4 }, 0));
    // count unchanged (both 1) but the destination TPC moved: re-arm
    EXPECT_FALSE(mme_fanout_group_matches({ 4 }, { 9 }, 0));
    // dense prefix: same destinations / count match, longer list matches the
    // prefix, an in-prefix identity change does not
    EXPECT_TRUE(mme_fanout_group_matches({ 0, 1, 2, 3 }, { 0, 1, 2, 3 }, 0));
    EXPECT_TRUE(mme_fanout_group_matches({ 0, 1, 2, 3, 4 }, { 0, 1 }, 0));
    EXPECT_FALSE(mme_fanout_group_matches({ 0, 1, 2, 3 }, { 0, 1, 2, 4 }, 0));
    // a group not yet covered by the armed list needs arming; a later group
    // that matches the armed prefix does not
    EXPECT_FALSE(mme_fanout_group_matches({ 0, 1, 2, 3 }, { 0, 1, 2, 3, 4 }, 1));
    EXPECT_TRUE(mme_fanout_group_matches({ 0, 1, 2, 3, 4, 5, 6, 7 }, { 0, 1, 2, 3, 4, 5 }, 1));
    EXPECT_FALSE(mme_fanout_group_matches({ 0, 1, 2, 3, 4, 5, 6, 7 }, { 0, 1, 2, 3, 4, 5, 9, 7 }, 1));
    EXPECT_FALSE(mme_fanout_group_matches({}, {}, 0));
}

TEST(GaudiPassTable, GroupedMmeRecordValidation) {
    using namespace ggml::gaudi;
    prepared_pass_table::pass p;
    p.chunks.resize(4);
    p.mmes.resize(2);
    for (size_t i = 0; i < 2; i++) {
        auto & m                      = p.mmes[i];
        m.present                     = true;
        m.raw.present                 = 1;
        m.raw.cb_bytes                = 776;
        m.raw.cb_dev_va               = 0x90007000ull + i * 0x1000ull + 0x820ull;
        m.raw.recipe_base_offset      = 0x820;
        m.raw.recipe_base_index       = 0;
        m.raw.target_value            = 5;
        m.raw.cmpt_group_index        = 0;
        m.raw.static_chunks           = 2;
        m.raw.static_ecb_list_eng_offset_chunks = 1;
        m.after_chunks                = 1u + 2u * (uint32_t) i;
        m.prog_first                  = 2u * (uint32_t) i;
        m.prog_last                   = 2u * (uint32_t) i + 2u;
        m.cb0.assign(776, 0x11);
        m.cb1.assign(776, 0x22);
        m.fenced = true;
        m.mme_req = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR | GAUDI_MME_REQ_RESETS |
                    GAUDI_MME_REQ_REARM | GAUDI_MME_REQ_TPC_FANOUT;
        m.cast_sod  = 8;
        m.fence_tpc = { 0, 1 };
    }
    EXPECT_EQ(prepared_mme_refusal(p), nullptr);
    EXPECT_NE(std::string(prepared_mme_store_refusal(p, true, true)).find("grouped multi-program"),
              std::string::npos);
    {
        prepared_pass_table::pass bad = p;
        bad.mmes[1].prog_first        = 1;
        bad.mmes[1].after_chunks      = 1;
        EXPECT_NE(std::string(prepared_mme_refusal(bad)).find("contiguous"), std::string::npos);
    }
    {
        prepared_pass_table::pass bad = p;
        bad.mmes[1].prog_last         = 3;
        bad.mmes[1].after_chunks      = 2;
        EXPECT_NE(std::string(prepared_mme_refusal(bad)).find("do not cover"), std::string::npos);
    }
    {
        prepared_pass_table::pass bad = p;
        bad.mmes[0].after_chunks      = 2;
        EXPECT_NE(std::string(prepared_mme_refusal(bad)).find("outside its program"), std::string::npos);
    }
}

// h1457: the shapes this lane did NOT open stay on the uncached path. A
// grouped multi-program MME pass is still refused for L10 replay storage
// (existing rule) and is ineligible for the list cache; a deferred (batched
// MoE) CB record is ineligible for the list cache, and the grouped deferred
// shape stays refused for L10 storage too.
TEST(GaudiPassTable, GroupedAndDeferredRecordsStayRefusedAndUncached) {
    using namespace ggml::gaudi;
    prepared_pass_table::pass grouped;
    grouped.chunks.resize(4);
    grouped.mmes.resize(2);
    for (size_t i = 0; i < 2; i++) {
        auto & m                                 = grouped.mmes[i];
        m.present                                = true;
        m.raw.present                            = 1;
        m.raw.cb_bytes                           = 776;
        m.raw.cb_dev_va                          = 0x90007000ull + i * 0x1000ull + 0x820ull;
        m.raw.recipe_base_offset                 = 0x820;
        m.raw.recipe_base_index                  = 0;
        m.raw.target_value                       = 5;
        m.raw.cmpt_group_index                   = 0;
        m.raw.static_chunks                      = 2;
        m.raw.static_ecb_list_eng_offset_chunks  = 1;
        m.after_chunks                           = 1u + 2u * (uint32_t) i;
        m.prog_first                             = 2u * (uint32_t) i;
        m.prog_last                              = 2u * (uint32_t) i + 2u;
        m.cb0.assign(776, 0x11);
        m.cb1.assign(776, 0x22);
        m.fenced = true;
        m.mme_req = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR | GAUDI_MME_REQ_RESETS |
                    GAUDI_MME_REQ_REARM | GAUDI_MME_REQ_TPC_FANOUT;
        m.cast_sod  = 8;
        m.fence_tpc = { 0, 1 };
    }
    ASSERT_EQ(prepared_mme_refusal(grouped), nullptr);

    // Grouped multi-record: refused for L10 store, ineligible for the cache.
    const char * why = prepared_mme_store_refusal(grouped, /*queue_depth_one=*/true, /*vendor_init_form=*/true);
    ASSERT_NE(why, nullptr);
    EXPECT_NE(std::string(why).find("grouped multi-program"), std::string::npos);
    scal_pass_opts grouped_opts{};
    grouped_opts.recipe_base_va = 0x10000u;
    for (uint32_t i = 0; i < 2; i++) {
        grouped_opts.mmes.push_back(prepared_mme_to_scal(grouped.mmes[i], i));
    }
    EXPECT_FALSE(scal_list_cache_mme_eligible(grouped_opts, 4));

    // One record carrying a program chunk range (grouped by prog_first !=
    // prog_last) is ineligible too.
    {
        scal_pass_opts o{};
        o.recipe_base_va = 0x10000u;
        o.mmes.push_back(prepared_mme_to_scal(grouped.mmes[0], 0));
        ASSERT_LT(o.mmes[0].prog_first, o.mmes[0].prog_last);
        EXPECT_FALSE(scal_list_cache_mme_eligible(o, 4));
    }

    // A dense single non-grouped, non-deferred record is eligible; the
    // launcher's deferred flag (set for a cb_deferred record) turns it off.
    prepared_pass_table::mme_record single = grouped.mmes[0];
    single.prog_first                       = 0;
    single.prog_last                        = 0;
    single.after_chunks                     = 1;
    single.mme_req = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR | GAUDI_MME_REQ_RESETS |
                     GAUDI_MME_REQ_REARM;
    single.fence_tpc.clear();
    {
        scal_pass_opts o{};
        o.recipe_base_va = 0x10000u;
        o.mmes.push_back(prepared_mme_to_scal(single, 0));
        EXPECT_TRUE(scal_list_cache_mme_eligible(o, 4));
        o.mme_cb_deferred = true;
        EXPECT_FALSE(scal_list_cache_mme_eligible(o, 4));
    }

    // The batched-MoE shape (grouped records with cb_deferred) stays refused
    // for L10 storage by the grouped rule.
    {
        prepared_pass_table::pass deferred = grouped;
        for (auto & m : deferred.mmes) {
            m.cb_deferred = true;
        }
        const char * defer_why = prepared_mme_store_refusal(deferred, true, true);
        ASSERT_NE(defer_why, nullptr);
        EXPECT_NE(std::string(defer_why).find("grouped multi-program"), std::string::npos);
    }

    // h1455 rule kept: a cb_deferred record may never carry a resident token.
    {
        prepared_pass_table::pass pdef;
        pdef.chunks.resize(4);
        prepared_pass_table::mme_record bad = single;
        bad.cb_deferred                     = true;
        bad.resident_token                  = 0x55u;
        bad.resident_digest                 = 0x66u;
        bad.cb0.assign(776, 0x11);
        bad.cb1.assign(776, 0x22);
        pdef.mmes.push_back(bad);
        const char * resident_why = prepared_mme_refusal(pdef);
        ASSERT_NE(resident_why, nullptr);
        EXPECT_NE(std::string(resident_why).find("deferred"), std::string::npos);
    }
}


// h1457 review: pins the pre-existing admission of a single non-grouped
// cb_deferred record for L10 storage. See prepared_mme_store_refusal's comment
// in gaudi-pass-table.h: it is correct today only because the replay's
// mme_replay_apply republishes cb0/cb1 at the persisted scratch VA AND the
// launcher flush's deferred publish rewrites the same pair. Any future change
// that makes a single-record slice honour prog_first/prog_last, or drops
// either redundant publish, must revisit this test and the gate.
TEST(GaudiPassTable, SingleNonGroupedDeferredRecordAdmittedForStoreToday) {
    using namespace ggml::gaudi;
    prepared_pass_table::pass      p;
    prepared_pass_table::mme_record m{};
    p.chunks.resize(4);
    m.present                               = true;
    m.raw.present                           = 1;
    m.raw.cb_bytes                          = 776;
    m.raw.cb_dev_va                         = 0x90000820ull;
    m.raw.recipe_base_offset                = 0x820;
    m.raw.recipe_base_index                 = 0;
    m.raw.target_value                      = 5;
    m.raw.cmpt_group_index                  = 0;
    m.raw.static_chunks                     = 2;
    m.raw.static_ecb_list_eng_offset_chunks = 1;
    m.after_chunks                          = 1;
    m.prog_first                            = 0;
    m.prog_last                             = 0;
    m.fenced                                = true;
    m.mme_req = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR | GAUDI_MME_REQ_RESETS |
                GAUDI_MME_REQ_REARM;
    m.cast_sod    = 1;
    m.cb_deferred = true;
    m.cb0.assign(776, 0xA1);
    m.cb1.assign(776, 0xB2);
    p.mmes.push_back(m);

    // Admitted today by both gates.
    ASSERT_EQ(prepared_mme_refusal(p), nullptr);
    ASSERT_EQ(prepared_mme_store_refusal(p, /*queue_depth_one=*/true, /*vendor_init_form=*/true), nullptr);

    // The replay half: mme_replay_apply republishes both stored images to the
    // persisted scratch VA (publish 1 of 2); the flush's deferred-publish loop
    // then rewrites the same pair at the same VA (publish 2 of 2). That
    // redundancy is what makes the admission safe for a K=1 record the pass
    // builder treats as non-grouped.
    struct copy_rec {
        uint64_t             va;
        std::vector<uint8_t> image;
    };
    std::vector<prepared_pass_table::mme_record> pending;
    std::vector<copy_rec>                        copies;
    bool                                         cast_armed = true, fence_armed = true;
    auto copy = [&](uint64_t va, const std::vector<uint8_t> & image) {
        copies.push_back({ va, image });
        return true;
    };
    std::string err;
    ASSERT_TRUE(mme_replay_apply(p, pending, cast_armed, fence_armed, copy, &err)) << err;
    ASSERT_EQ(pending.size(), 1u);
    EXPECT_TRUE(pending[0].cb_deferred);
    ASSERT_EQ(copies.size(), 2u);  // publish 1 of 2: replay images for engine 0 and 1
    EXPECT_EQ(copies[0].va, m.raw.cb_dev_va);
    EXPECT_EQ(copies[0].image, m.cb0);
    EXPECT_EQ(copies[1].va, m.raw.cb_dev_va + prepared_mme_engine_stride);
    EXPECT_EQ(copies[1].image, m.cb1);
}

// h1417 (FP8 #1): the hoisted F8 MoE pass shares one cast SOB 0x401 across
// all records: record 0 resets 0x401 and every record's cast monitors watch it
// at the shared cast's cut target; records ri > 0 reset only their own MME
// SOB (their per-op program must not clear the shared cast) and their one-time
// arming program resets 0x401 before arming (level-triggered arm, h1394).
TEST(GaudiMmeFanout, SharedCastMonitorLayout) {
    using namespace ggml::gaudi;
    prepared_pass_table::mme_record rec{};
    rec.present                               = true;
    rec.raw.present                           = 1;
    rec.raw.cb_bytes                          = 776;
    rec.raw.cb_dev_va                         = 0x100000820ull;
    rec.raw.recipe_base_offset                = 0x820;
    rec.raw.recipe_base_index                 = 0;
    rec.raw.target_value                      = 5;
    rec.raw.cmpt_group_index                  = 0;
    rec.raw.static_chunks                     = 2;
    rec.raw.static_ecb_list_eng_offset_chunks = 1;
    rec.after_chunks                          = 3;
    rec.prog_first                            = 2;
    rec.prog_last                             = 5;
    rec.fenced                                = true;
    rec.mme_req = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR | GAUDI_MME_REQ_RESETS |
                  GAUDI_MME_REQ_REARM | GAUDI_MME_REQ_TPC_FANOUT | GAUDI_MME_REQ_CAST_SHARED;
    rec.cast_sod  = 1;
    rec.fence_tpc = { 5 };
    const uint32_t mon_base = 1344u + (2u * 2u + 0u) * 28u;
    const scal_pass_mme m2  = prepared_mme_to_scal(rec, 2u, /*multi_bank=*/true, mon_base);
    ASSERT_EQ(m2.n_reset, 1u) << "record 2 must not reset the shared cast SOB 0x401";
    EXPECT_EQ(m2.reset[0].addr, (uint32_t) (smsync::sob_addr(0, gaudi_mme_sob_mme(2)) & 0xFFFFFFFFull));
    EXPECT_EQ(m2.mon[0].arm_word, sm_objs::mon_arm_for_sob(gaudi_mme_sob_cast(0), 1u, false));
    EXPECT_EQ(m2.mon[1].arm_word, sm_objs::mon_arm_for_sob(gaudi_mme_sob_cast(0), 1u, false));
    EXPECT_EQ(m2.mon[2].arm_word, sm_objs::mon_arm_for_sob(gaudi_mme_sob_mme(2), 2u, false));
    EXPECT_EQ(m2.n_mon, 3u);
    EXPECT_EQ(m2.n_arm, 3u);
    EXPECT_EQ(m2.arm[0].addr,
              (uint32_t) (smsync::mon_addr(0, mon_base + 0u, smsync::mon_reg::arm) & 0xFFFFFFFFull));
    EXPECT_EQ(m2.arm[1].addr,
              (uint32_t) (smsync::mon_addr(0, mon_base + 1u, smsync::mon_reg::arm) & 0xFFFFFFFFull));
    EXPECT_EQ(m2.arm[2].addr,
              (uint32_t) (smsync::mon_addr(0, mon_base + 2u, smsync::mon_reg::arm) & 0xFFFFFFFFull));
    EXPECT_TRUE(m2.has_arm_reset);
    EXPECT_EQ(m2.arm_reset_sob, gaudi_mme_sob_cast(0));
    EXPECT_EQ(m2.arm_reset.addr, (uint32_t) (smsync::sob_addr(0, gaudi_mme_sob_cast(0)) & 0xFFFFFFFFull));
    EXPECT_EQ(m2.arm_reset.val, 0u);

    // Record 0 (the owner) resets both its own SOBs and needs no arm reset.
    const scal_pass_mme m0 = prepared_mme_to_scal(rec, 0u, /*multi_bank=*/true, 1344u);
    ASSERT_EQ(m0.n_reset, 2u);
    EXPECT_EQ(m0.reset[0].addr, (uint32_t) (smsync::sob_addr(0, gaudi_mme_sob_mme(0)) & 0xFFFFFFFFull));
    EXPECT_EQ(m0.reset[1].addr, (uint32_t) (smsync::sob_addr(0, gaudi_mme_sob_cast(0)) & 0xFFFFFFFFull));
    EXPECT_EQ(m0.mon[0].arm_word, sm_objs::mon_arm_for_sob(gaudi_mme_sob_cast(0), 1u, false));
    EXPECT_FALSE(m0.has_arm_reset);

    // Without the shared bit record 2 keeps its own cast SOB and reset (the
    // h1412 per-record layout, byte for byte).
    rec.mme_req &= ~GAUDI_MME_REQ_CAST_SHARED;
    const scal_pass_mme p2 = prepared_mme_to_scal(rec, 2u, /*multi_bank=*/true, mon_base);
    ASSERT_EQ(p2.n_reset, 2u);
    EXPECT_EQ(p2.reset[1].addr, (uint32_t) (smsync::sob_addr(0, gaudi_mme_sob_cast(2)) & 0xFFFFFFFFull));
    EXPECT_EQ(p2.mon[0].arm_word, sm_objs::mon_arm_for_sob(gaudi_mme_sob_cast(2), 1u, false));
    EXPECT_FALSE(p2.has_arm_reset);
}

// h1419 fix: a grouped pass's cached monitor bank matches only when the armed
// state, the TPC destination list and the monitor topology signature agree.
// The hoisted shared-cast record (no chain monitor +3) must not serve a later
// cast-chain record on the same TPC list.
// h1463 P7: the destination list is a fixed ordered array; a reordered list
// with the same TPCs is a different bank, because the monitors are configured
// in list order.
TEST(GaudiMmeFanout, MonitorBankTopologyMatch) {
    using namespace ggml::gaudi;
    const gaudi_mme_tpc_list tpcs = gaudi_mme_tpc_list_of({ 5 });
    const uint32_t shared = gaudi_mme_mon_sig(GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR |
                                              GAUDI_MME_REQ_RESETS | GAUDI_MME_REQ_REARM |
                                              GAUDI_MME_REQ_TPC_FANOUT | GAUDI_MME_REQ_CAST_SHARED);
    const uint32_t chain = gaudi_mme_mon_sig(GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR |
                                             GAUDI_MME_REQ_RESETS | GAUDI_MME_REQ_REARM |
                                             GAUDI_MME_REQ_TPC_FANOUT | GAUDI_MME_REQ_CAST_CHAIN);
    // Same topology matches (RESETS/REARM do not change the monitor set).
    EXPECT_TRUE(gaudi_mme_bank_matches(true, tpcs, shared, tpcs, shared));
    EXPECT_EQ(shared, gaudi_mme_mon_sig(GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR |
                                        GAUDI_MME_REQ_TPC_FANOUT | GAUDI_MME_REQ_CAST_SHARED));
    // Topology mismatch: a shared-cast bank cannot serve a cast-chain record.
    EXPECT_FALSE(gaudi_mme_bank_matches(true, tpcs, shared, tpcs, chain));
    // TPC mismatch: same topology, a different destination list / count.
    EXPECT_FALSE(gaudi_mme_bank_matches(true, tpcs, shared, gaudi_mme_tpc_list_of({ 4 }), shared));
    EXPECT_FALSE(gaudi_mme_bank_matches(true, tpcs, shared, gaudi_mme_tpc_list{}, shared));
    // An unarmed bank never matches.
    EXPECT_FALSE(gaudi_mme_bank_matches(false, tpcs, shared, tpcs, shared));
    // Order matters: the same TPCs in a different order are a different bank.
    EXPECT_TRUE(gaudi_mme_bank_matches(true, gaudi_mme_tpc_list_of({ 5, 7, 23 }), shared,
                                       gaudi_mme_tpc_list_of({ 5, 7, 23 }), shared));
    EXPECT_FALSE(gaudi_mme_bank_matches(true, gaudi_mme_tpc_list_of({ 5, 7, 23 }), shared,
                                        gaudi_mme_tpc_list_of({ 23, 5, 7 }), shared));
    // The fixed list keeps the order and the highest index.
    const gaudi_mme_tpc_list l = gaudi_mme_tpc_list_of({ 23, 5 });
    EXPECT_EQ(2, l.n);
    EXPECT_EQ(23, l.tpcs[0]);
    EXPECT_EQ(5, l.tpcs[1]);
}

// h1464 H2: the grouped MME monitor bank formula 1344 + key * 28 must stay
// inside the per-dcore 2048-id monitor space for the 12-record cap. 12 records
// use keys 0..23 (highest id 2015); a 13th record reaches key 25 (base 2044,
// highest id 2071 > 2047) and overflows.
TEST(GaudiMmeFanout, GroupedMonitorBankIdsStayInsideThePerDcoreSpace) {
    using namespace ggml::gaudi;
    EXPECT_EQ(GAUDI_MME_MONITORS_PER_DCORE, 2048u);
    EXPECT_EQ(gaudi_mme_grouped_mon_base(0u), 1344u);
    EXPECT_EQ(gaudi_mme_grouped_mon_base(23u), 1988u);
    EXPECT_EQ(gaudi_mme_grouped_max_mon_id(12u), 2015u);
    EXPECT_LT(gaudi_mme_grouped_max_mon_id(12u), GAUDI_MME_MONITORS_PER_DCORE);
    EXPECT_EQ(gaudi_mme_grouped_mon_base(25u), 2044u);
    EXPECT_GE(gaudi_mme_grouped_max_mon_id(13u), GAUDI_MME_MONITORS_PER_DCORE)
        << "a 13th grouped record reaches key 25 and overflows the monitor id space";
}

TEST(GaudiScalPass, GroupedSharedCastProgram) {
    using namespace ggml::gaudi;
    // Same two-record chunk geometry as GroupedMultiProgramMmePass; every
    // record is a shared-cast record. Record 0 keeps its 2 resets (144 B);
    // record 1 drops the cast-0x401 reset (1 reset + 3 arms = 48 B LBW) ->
    // 132 B, 12 B smaller than the per-record control (288 -> 276 B).
    std::vector<scal_pass_chunk> chunks;
    for (uint32_t g = 0; g < 2u; g++) {
        for (uint32_t i = 0; i < 2u; i++) {
            chunks.push_back({ 0x10000000ull + (uint64_t) chunks.size() * 0x800ull, 256u, gaudi2_tpc_qid(g, 0), 0u });
        }
    }
    scal_pass_opts o{};
    o.recipe_base_va = 0x10000000ull;
    o.mmes.resize(2);
    for (uint32_t r = 0; r < 2u; r++) {
        prepared_pass_table::mme_record rec{};
        rec.present                               = true;
        rec.raw.present                           = 1;
        rec.raw.cb_bytes                          = 776;
        rec.raw.cb_dev_va                         = 0x90007000ull + r * 0x1000ull + 0x820ull;
        rec.raw.recipe_base_offset                = 0x820;
        rec.raw.recipe_base_index                 = 0;
        rec.raw.target_value                      = 5;
        rec.raw.cmpt_group_index                  = 0;
        rec.raw.static_chunks                     = 2;
        rec.raw.static_ecb_list_eng_offset_chunks = 1;
        rec.after_chunks                          = 1u + 2u * r;
        rec.prog_first                            = 2u * r;
        rec.prog_last                             = 2u * r + 2u;
        rec.fenced                                = true;
        rec.mme_req = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR | GAUDI_MME_REQ_RESETS |
                      GAUDI_MME_REQ_REARM | GAUDI_MME_REQ_TPC_FANOUT | GAUDI_MME_REQ_CAST_SHARED;
        rec.cast_sod  = 1;
        rec.fence_tpc = { (uint8_t) r };
        o.mmes[r]     = prepared_mme_to_scal(rec, r, /*multi_bank=*/true, 1344u + (r * 2u) * 28u);
        o.mmes[r].arm_due = false;
    }
    std::vector<uint8_t> area(8192u, 0), prog(7168u, 0);
    scal_tpc_pass_plan plan{};
    std::string        err;
    ASSERT_TRUE(scal_tpc_pass_build(chunks.data(), chunks.size(), o, area.data(), (uint32_t) area.size(),
                                    0x10000000ull, prog.data(), (uint32_t) prog.size(), &plan, &err))
        << err;
    EXPECT_EQ(plan.n_programs, 2u);
    EXPECT_EQ(plan.program_size[0], 144u);
    EXPECT_EQ(plan.program_size[1], 132u) << "record 1 omits the shared-cast SOB reset";
    EXPECT_EQ(plan.program_bytes, 276u);
    EXPECT_EQ(plan.n_lists, 6u);
}

// h1417: the shared-cast bit is a pass-level property: all-or-none, at least
// two grouped records with one cast_sod, and mutually exclusive with the
// cast chain and the cumulative chain.
TEST(GaudiPassTable, SharedCastValidation) {
    using namespace ggml::gaudi;
    prepared_pass_table::pass p;
    p.chunks.resize(4);
    p.mmes.resize(2);
    for (size_t i = 0; i < 2; i++) {
        auto & m                      = p.mmes[i];
        m.present                     = true;
        m.raw.present                 = 1;
        m.raw.cb_bytes                = 776;
        m.raw.cb_dev_va               = 0x90007000ull + i * 0x1000ull + 0x820ull;
        m.raw.recipe_base_offset      = 0x820;
        m.raw.recipe_base_index       = 0;
        m.raw.target_value            = 5;
        m.raw.cmpt_group_index        = 0;
        m.raw.static_chunks           = 2;
        m.raw.static_ecb_list_eng_offset_chunks = 1;
        m.after_chunks                = 1u + 2u * (uint32_t) i;
        m.prog_first                  = 2u * (uint32_t) i;
        m.prog_last                   = 2u * (uint32_t) i + 2u;
        m.cb0.assign(776, 0x11);
        m.cb1.assign(776, 0x22);
        m.fenced = true;
        m.mme_req = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR | GAUDI_MME_REQ_RESETS |
                    GAUDI_MME_REQ_REARM | GAUDI_MME_REQ_TPC_FANOUT | GAUDI_MME_REQ_CAST_SHARED;
        m.cast_sod  = 1;
        m.fence_tpc = { 0, 1 };
    }
    EXPECT_EQ(prepared_mme_refusal(p), nullptr);
    // Still a grouped multi-program pass: never stored for L10 replay.
    EXPECT_NE(std::string(prepared_mme_store_refusal(p, true, true)).find("grouped multi-program"),
              std::string::npos);
    {
        prepared_pass_table::pass bad = p;
        bad.mmes[1].mme_req &= ~GAUDI_MME_REQ_CAST_SHARED;
        EXPECT_NE(std::string(prepared_mme_refusal(bad)).find("mix shared-cast"), std::string::npos);
    }
    {
        prepared_pass_table::pass bad = p;
        bad.mmes[1].cast_sod          = 2;
        EXPECT_NE(std::string(prepared_mme_refusal(bad)).find("disagree on cast_sod"), std::string::npos);
    }
    {
        prepared_pass_table::pass bad = p;
        bad.mmes[1].mme_req |= GAUDI_MME_REQ_CAST_CHAIN;
        EXPECT_NE(std::string(prepared_mme_refusal(bad)).find("mixes shared-cast and cast-chain"),
                  std::string::npos);
    }
    {
        prepared_pass_table::pass bad = p;
        bad.mmes.resize(1);
        EXPECT_NE(std::string(prepared_mme_refusal(bad)).find("at least 2 records"), std::string::npos);
    }
}

TEST(GaudiScalPass, GroupedMultiProgramMmePass) {
    using namespace ggml::gaudi;
    // Two records, each owning 2 chunks on ONE TPC (so each chunk is its own
    // list): 2 TPC lists + 1 MME per program; 2 programs.
    std::vector<scal_pass_chunk> chunks;
    for (uint32_t g = 0; g < 2u; g++) {
        for (uint32_t i = 0; i < 2u; i++) {
            chunks.push_back({ 0x10000000ull + (uint64_t) chunks.size() * 0x800ull, 256u, gaudi2_tpc_qid(g, 0), 0u });
        }
    }
    scal_pass_opts o{};
    o.recipe_base_va = 0x10000000ull;
    o.mmes.resize(2);
    for (uint32_t r = 0; r < 2u; r++) {
        prepared_pass_table::mme_record rec{};
        rec.present                               = true;
        rec.raw.present                           = 1;
        rec.raw.cb_bytes                          = 776;
        rec.raw.cb_dev_va                         = 0x90007000ull + r * 0x1000ull + 0x820ull;
        rec.raw.recipe_base_offset                = 0x820;
        rec.raw.recipe_base_index                 = 0;
        rec.raw.target_value                      = 5;
        rec.raw.cmpt_group_index                  = 0;
        rec.raw.static_chunks                     = 2;
        rec.raw.static_ecb_list_eng_offset_chunks = 1;
        rec.after_chunks                          = 1u + 2u * r;
        rec.prog_first                            = 2u * r;
        rec.prog_last                             = 2u * r + 2u;
        rec.fenced                                = true;
        rec.mme_req = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR | GAUDI_MME_REQ_RESETS |
                      GAUDI_MME_REQ_REARM | GAUDI_MME_REQ_TPC_FANOUT;
        rec.cast_sod  = 8;
        rec.fence_tpc = { (uint8_t) r };
        o.mmes[r]     = prepared_mme_to_scal(rec, r, /*multi_bank=*/true, 1344u + (r * 2u) * 28u);
        o.mmes[r].arm_due = false;
    }
    std::vector<uint8_t> area(8192u, 0), prog(7168u, 0);
    scal_tpc_pass_plan plan{};
    std::string        err;
    ASSERT_TRUE(scal_tpc_pass_build(chunks.data(), chunks.size(), o, area.data(), (uint32_t) area.size(),
                                    0x10000000ull, prog.data(), (uint32_t) prog.size(), &plan, &err))
        << err;
    EXPECT_EQ(plan.n_programs, 2u);
    EXPECT_EQ(plan.n_lists, 6u) << "2 TPC lists + 1 MME per program";
    EXPECT_EQ(plan.n_descriptors, 4u);
    EXPECT_EQ(plan.program_offset[0], 0u);
    // header 48 + resets 2*12 + arms (2 cast + 1 fan-out)*12 + 3 dispatches*12 = 144
    EXPECT_EQ(plan.program_size[0], 144u);
    EXPECT_EQ(plan.program_offset[1], 144u);
    EXPECT_EQ(plan.program_size[1], 144u);
    EXPECT_EQ(plan.program_bytes, 288u);
    EXPECT_EQ(plan.max_program_bytes, 144u);
    EXPECT_EQ(plan.area_bytes, 4u * SCAL_PASS_LIST_PAIR_BYTES + 2u * SCAL_PASS_MME_PAIR_BYTES);
    EXPECT_EQ(plan.program_dispatches[0], 3u);
    EXPECT_EQ(plan.program_dispatches[1], 3u);
    // the two programs are not identical (different SOB reset / rebase words)
    EXPECT_NE(std::memcmp(prog.data(), prog.data() + 144u, 144u), 0);
    // a broken grouping is refused by name
    {
        scal_pass_opts bad = o;
        bad.mmes[1].prog_first = 1;
        scal_tpc_pass_plan p2{};
        std::string        e2;
        EXPECT_FALSE(scal_tpc_pass_build(chunks.data(), chunks.size(), bad, area.data(), (uint32_t) area.size(),
                                         0x10000000ull, prog.data(), (uint32_t) prog.size(), &p2, &e2));
        EXPECT_NE(e2.find("not contiguous"), std::string::npos) << e2;
    }
}

// ---------------------------------------------------------------------------
// h1414: the build-skip CB cache under the default form, vendor_init and the
// fence-head variants. These cases drive the real launcher and read the
// emitted CB bytes from GGML_GAUDI_CB_DUMP (the stub journal carries opcodes,
// not payload bytes); the cache's counters/entry count come from the launcher's
// test hooks. Every launcher gets GGML_GAUDI_SO_FIXED so the per-op path's SO
// slot does not advance between launches (the hit the cache is built to serve)
// and explicitly sets the cache on/off through the hook (independent of the
// process's GGML_GAUDI_BUILD_CACHE parse).
// ---------------------------------------------------------------------------

static bool bc_read_cb(const std::string & dir, uint32_t seq, std::vector<uint8_t> & out) {
    return read_file_bytes(cb_dump_path(dir, seq, 0, "bin"), out);
}

static gaudi_launch_desc bc_desc(uint64_t base = 0xA0000000ull) {
    gaudi_launch_desc d = add_desc_u32();
    for (int i = 0; i < 3; i++) {
        d.tensors[i].device_addr = base + (uint64_t) i * 0x100000;
    }
    return d;
}

static void bc_prep_env() {
    env_writer::setenv("GGML_GAUDI_BATCH", "0", 1);  // the stub's 1 MiB SRAM cannot host a pass image
    env_writer::setenv("GGML_GAUDI_TPC_PARTS", "1", 1);
    env_writer::setenv("GGML_GAUDI_SO_FIXED", "0xFC1006D8", 1);
}

static void bc_restore_env() {
    env_writer::unsetenv("GGML_GAUDI_SO_FIXED");
    env_writer::unsetenv("GGML_GAUDI_TPC_PARTS");
    env_writer::setenv("GGML_GAUDI_BATCH", "0", 1);
    env_writer::unsetenv("GGML_GAUDI_TPC_LAUNCH_FORM");
    tpc::tpc_launch_form_reset_for_test();
}

// A temp directory of symlinks to every kernel ELF in `src`, and no
// tpc_func_lut*.bin: a launcher whose loader resolves there builds its CBs
// without the 8 LUT WReg32s (luts == nullptr).
struct bc_nolut_dir {
    std::string dir;
    bc_nolut_dir() {
        char tmpl[64];
        snprintf(tmpl, sizeof(tmpl), "/tmp/gaudi-bc-nolut-XXXXXX");
        if (char * p = mkdtemp(tmpl)) {
            dir = p;
        }
    }
    ~bc_nolut_dir() {
        if (dir.empty()) {
            return;
        }
        if (DIR * d = opendir(dir.c_str())) {
            while (struct dirent * e = readdir(d)) {
                if (e->d_name[0] == '.') {
                    continue;
                }
                unlink((dir + "/" + e->d_name).c_str());
            }
            closedir(d);
        }
        rmdir(dir.c_str());
    }
    bool link_objs(const std::string & src) {
        DIR * d = opendir(src.c_str());
        if (d == nullptr) {
            return false;
        }
        bool ok = true;
        while (struct dirent * e = readdir(d)) {
            const std::string name = e->d_name;
            if (name.size() < 3 || name.compare(name.size() - 2, 2, ".o") != 0) {
                continue;
            }
            if (symlink((src + "/" + name).c_str(), (dir + "/" + name).c_str()) != 0) {
                ok = false;
                break;
            }
        }
        closedir(d);
        return ok;
    }
};

// (c) the knob parse: opt-in (absent, empty or exactly "0" = OFF).
TEST(GaudiBuildCache, KnobParseOptIn) {
    using ggml::gaudi::build_cache_knob_on;
    EXPECT_FALSE(build_cache_knob_on(nullptr)) << "unset must be OFF (opt-in)";
    EXPECT_FALSE(build_cache_knob_on("")) << "empty (compose forwards unset as \"\") must be OFF";
    EXPECT_FALSE(build_cache_knob_on("0"));
    EXPECT_TRUE(build_cache_knob_on("1"));
    EXPECT_TRUE(build_cache_knob_on("00"));
    EXPECT_TRUE(build_cache_knob_on("false"));
}

// h1459: the GGML_GAUDI_PASS_CACHE parse is default ON (not_zero form):
// unset, empty and any value but exactly "0" are ON; exactly "0" is OFF.
TEST(GaudiPassCache, KnobParseDefaultOn) {
    using ggml::gaudi::pass_cache_knob_on;
    EXPECT_TRUE(pass_cache_knob_on(nullptr)) << "unset must be ON (default ON)";
    EXPECT_TRUE(pass_cache_knob_on("")) << "empty (compose forwards unset as \"\") must be ON";
    EXPECT_TRUE(pass_cache_knob_on("1"));
    EXPECT_FALSE(pass_cache_knob_on("0")) << "exactly \"0\" is the opt-out";
    EXPECT_TRUE(pass_cache_knob_on("00"));
    EXPECT_TRUE(pass_cache_knob_on("on"));
    EXPECT_TRUE(pass_cache_knob_on("false"));
}

// (a) default form: first launch = miss, second = hit; the hit bytes and the
// dump sidecar layout equal a cache-off fresh build; a different tensor
// address misses and produces different bytes; the original hits again.
TEST_F(HlthunkLauncherTest, GaudiBuildCacheHitBytesMatchFreshUnderDefaultForm) {
    bc_prep_env();
    env_writer::unsetenv("GGML_GAUDI_TPC_LAUNCH_FORM");
    tpc::tpc_launch_form_reset_for_test();
    const gaudi_launch_desc d0 = bc_desc();
    gaudi_launch_desc       d1 = d0;
    d1.tensors[0].device_addr += 0x01000000ull;  // one operand moves

    std::vector<uint8_t> a0, a1, b0, c0;
    cb_dump_txt          t_hit{};
    uint64_t             hits = 0, misses = 0, clears = 0;
    uint32_t             entries = 0;
    {
        cb_dump_env dump("bcon");
        ASSERT_FALSE(dump.dir.empty());
        std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
        ASSERT_NE(l, nullptr);
        l->set_build_cache_for_test(true, 16384);

        ASSERT_EQ(l->launch(d0), 0);  // seq 0: miss
        ASSERT_EQ(l->launch(d0), 0);  // seq 1: hit
        ASSERT_TRUE(bc_read_cb(dump.dir, 0, a0));
        ASSERT_TRUE(bc_read_cb(dump.dir, 1, a1));
        ASSERT_TRUE(parse_cb_dump_txt(cb_dump_path(dump.dir, 1, 0, "txt"), t_hit));
        l->build_cache_stats_for_test(&hits, &misses, &entries, &clears);
        EXPECT_EQ(misses, 1u);
        EXPECT_EQ(hits, 1u);
        EXPECT_EQ(entries, 1u);
        EXPECT_EQ(clears, 0u);
        EXPECT_EQ(a0, a1) << "the hit must return the fresh CB bytes";

        // Cache off on the SAME launcher: a fresh build with the same kernel
        // and LUT VAs must equal the cached bytes.
        l->set_build_cache_for_test(false, 16384);
        ASSERT_EQ(l->launch(d0), 0);  // seq 2: cache off -> fresh build
        ASSERT_TRUE(bc_read_cb(dump.dir, 2, b0));
        EXPECT_EQ(b0, a0) << "cache-off fresh bytes must equal the cache-on miss/hit bytes";
        cb_dump_txt t_off{};
        ASSERT_TRUE(parse_cb_dump_txt(cb_dump_path(dump.dir, 2, 0, "txt"), t_off));
        EXPECT_EQ(t_off.records, t_hit.records);
        EXPECT_EQ(t_off.off_pub, t_hit.off_pub);
        EXPECT_EQ(t_off.pub_va, t_hit.pub_va);
        EXPECT_EQ(t_off.carry, t_hit.carry);
        ASSERT_EQ(t_off.t.size(), t_hit.t.size());
        for (size_t i = 0; i < t_off.t.size(); i++) {
            EXPECT_EQ(t_off.t[i].base, t_hit.t[i].base) << "tensor record " << i;
            EXPECT_EQ(t_off.t[i].config, t_hit.t[i].config);
            EXPECT_EQ(t_off.t[i].dim0, t_hit.t[i].dim0);
        }
        l->build_cache_stats_for_test(&hits, &misses, &entries, &clears);
        EXPECT_EQ(hits, 1u);
        EXPECT_EQ(misses, 1u);
        EXPECT_EQ(entries, 1u);

        l->set_build_cache_for_test(true, 16384);
        ASSERT_EQ(l->launch(d1), 0);  // seq 3: different tensor address -> miss
        ASSERT_TRUE(bc_read_cb(dump.dir, 3, c0));
        EXPECT_NE(c0, a0) << "a different operand address must build different bytes";
        ASSERT_EQ(l->launch(d0), 0);  // seq 4: d0 again -> hit
        std::vector<uint8_t> a4;
        ASSERT_TRUE(bc_read_cb(dump.dir, 4, a4));
        EXPECT_EQ(a4, a0) << "the original descriptor must still hit its own bytes";
        l->build_cache_stats_for_test(&hits, &misses, &entries, &clears);
        EXPECT_EQ(misses, 2u);
        EXPECT_EQ(hits, 2u);
        EXPECT_EQ(entries, 2u);
    }
    bc_restore_env();
}

// (a) vendor_init (form 5): the per-engine prefix alternates launch by launch.
// The first launch on an unseen engine is prefixed (miss), the second is plain
// (miss: different prefix state, different bytes), a repeat is a plain hit, a
// fresh pass makes the prefixed record hit again, and the hit path marks the
// engine so the next launch is the plain hit. Compared byte-for-byte with the
// cache-off arm. (The per-engine tracking is forced on a non-batch launcher:
// the CI stub has no SRAM for a batch pass; the code path is the same.)
TEST_F(HlthunkLauncherTest, GaudiBuildCacheVendorInitPrefixAlternatesAndIsKeyed) {
    bc_prep_env();
    env_writer::setenv("GGML_GAUDI_TPC_LAUNCH_FORM", "vendor_init", 1);
    tpc::tpc_launch_form_reset_for_test();
    ASSERT_EQ(tpc::tpc_launch_form().form, 5u);
    const gaudi_launch_desc d = bc_desc();

    std::vector<uint8_t> P, U;
    uint64_t             hits = 0, misses = 0, clears = 0;
    uint32_t             entries = 0;
    {
        cb_dump_env dump("bcv5on");
        ASSERT_FALSE(dump.dir.empty());
        std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
        ASSERT_NE(l, nullptr);
        l->set_build_cache_for_test(true, 16384);
        l->set_per_engine_prefix_for_test(true);

        ASSERT_EQ(l->launch(d), 0);  // seq 0: unseen engine -> prefixed, miss
        ASSERT_EQ(l->launch(d), 0);  // seq 1: engine seen -> plain, miss
        ASSERT_EQ(l->launch(d), 0);  // seq 2: plain -> hit
        ASSERT_TRUE(bc_read_cb(dump.dir, 0, P));
        ASSERT_TRUE(bc_read_cb(dump.dir, 1, U));
        std::vector<uint8_t> u2;
        ASSERT_TRUE(bc_read_cb(dump.dir, 2, u2));
        l->build_cache_stats_for_test(&hits, &misses, &entries, &clears);
        EXPECT_EQ(misses, 2u) << "a different prefix state must miss";
        EXPECT_EQ(hits, 1u);
        EXPECT_EQ(entries, 2u);
        ASSERT_EQ(P.size(), U.size() + 16u * sizeof(packet_wreg32))
            << "the prefixed template is the plain one plus the 16-packet prefix";
        EXPECT_NE(P, U);
        EXPECT_EQ(u2, U) << "the second plain launch must hit the plain template";

        l->reset_prefetch_pass_for_test();  // a fresh pass: every engine is unseen again
        ASSERT_EQ(l->launch(d), 0);  // seq 3: prefixed again -> must HIT the stored prefixed bytes
        std::vector<uint8_t> p3;
        ASSERT_TRUE(bc_read_cb(dump.dir, 3, p3));
        EXPECT_EQ(p3, P) << "the prefixed record must still be keyed and hit";
        l->build_cache_stats_for_test(&hits, &misses, &entries, &clears);
        EXPECT_EQ(hits, 2u);
        EXPECT_EQ(misses, 2u);

        // The hit on seq 3 must have marked the engine: the next launch is plain.
        ASSERT_EQ(l->launch(d), 0);  // seq 4: plain -> hit U, not P
        std::vector<uint8_t> p4;
        ASSERT_TRUE(bc_read_cb(dump.dir, 4, p4));
        EXPECT_EQ(p4, U) << "a cache hit must advance the per-engine pass set like a build";
        l->build_cache_stats_for_test(&hits, &misses, &entries, &clears);
        EXPECT_EQ(hits, 3u);
        EXPECT_EQ(misses, 2u);
        EXPECT_EQ(entries, 2u);

        // Cache off on the SAME launcher: the fresh prefixed and plain builds
        // must match the cache-on bytes.
        l->set_build_cache_for_test(false, 16384);
        l->reset_prefetch_pass_for_test();
        ASSERT_EQ(l->launch(d), 0);  // seq 5: cache off, fresh prefixed
        ASSERT_EQ(l->launch(d), 0);  // seq 6: cache off, fresh plain
        std::vector<uint8_t> p_off, u_off;
        ASSERT_TRUE(bc_read_cb(dump.dir, 5, p_off));
        ASSERT_TRUE(bc_read_cb(dump.dir, 6, u_off));
        EXPECT_EQ(p_off, P) << "cache-off prefixed bytes must equal the cache-on miss";
        EXPECT_EQ(u_off, U) << "cache-off plain bytes must equal the cache-on miss/hit";
        l->build_cache_stats_for_test(&hits, &misses, &entries, &clears);
        EXPECT_EQ(hits, 3u);
        EXPECT_EQ(misses, 2u);
        EXPECT_EQ(entries, 2u);
    }
    bc_restore_env();
}

// (a)+(b) fence-head variants: id 2 (cast-chain) and id 3 (widen), with
// differing targets and both heads on one launch, are part of the record
// identity: each variant misses and yields its own bytes, a repeat hits, and
// the cache-off arm emits the same bytes for every variant.
TEST_F(HlthunkLauncherTest, GaudiBuildCacheFenceHeadVariantsAreKeyed) {
    bc_prep_env();
    env_writer::unsetenv("GGML_GAUDI_TPC_LAUNCH_FORM");
    tpc::tpc_launch_form_reset_for_test();
    const gaudi_launch_desc d = bc_desc();

    std::vector<uint8_t> H2, H3, H2t2, Hboth;
    uint64_t             hits = 0, misses = 0, clears = 0;
    uint32_t             entries = 0;
    {
        cb_dump_env dump("bcheadon");
        ASSERT_FALSE(dump.dir.empty());
        std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
        ASSERT_NE(l, nullptr);
        l->set_build_cache_for_test(true, 16384);

        l->set_next_fence_head_for_test(0, 2, 1, 1);  // seq 0: id 2, target 1
        ASSERT_EQ(l->launch(d), 0);
        l->set_next_fence_head_for_test(1, 3, 1, 1);  // seq 1: id 3, target 1
        ASSERT_EQ(l->launch(d), 0);
        l->set_next_fence_head_for_test(0, 2, 1, 2);  // seq 2: id 2, target 2
        ASSERT_EQ(l->launch(d), 0);
        l->set_next_fence_head_for_test(0, 2, 1, 1);  // seq 3: repeat seq 0 -> hit
        ASSERT_EQ(l->launch(d), 0);
        l->set_next_fence_head_for_test(0, 2, 1, 1);  // seq 4: both heads -> miss
        l->set_next_fence_head_for_test(1, 3, 1, 1);
        ASSERT_EQ(l->launch(d), 0);
        l->set_next_fence_head_for_test(0, 2, 1, 1);  // seq 5: both again -> hit
        l->set_next_fence_head_for_test(1, 3, 1, 1);
        ASSERT_EQ(l->launch(d), 0);

        ASSERT_TRUE(bc_read_cb(dump.dir, 0, H2));
        ASSERT_TRUE(bc_read_cb(dump.dir, 1, H3));
        ASSERT_TRUE(bc_read_cb(dump.dir, 2, H2t2));
        std::vector<uint8_t> r3, h4, r5;
        ASSERT_TRUE(bc_read_cb(dump.dir, 3, r3));
        ASSERT_TRUE(bc_read_cb(dump.dir, 4, h4));
        ASSERT_TRUE(bc_read_cb(dump.dir, 5, r5));
        Hboth = h4;
        EXPECT_EQ(H3.size(), H2.size()) << "both single-head variants carry one 8 B head";
        EXPECT_NE(H3, H2) << "id 2 and id 3 must not share bytes";
        EXPECT_EQ(H2t2.size(), H2.size());
        EXPECT_NE(H2t2, H2) << "a different fence target must not share bytes";
        EXPECT_EQ(r3, H2) << "the id 2/target 1 launch must hit its own record";
        ASSERT_GE(H2.size(), 16u);
        ASSERT_GE(Hboth.size(), 24u);
        EXPECT_EQ(H2.size() % 64u, 0u) << "the CB is 64-B aligned";
        EXPECT_EQ(Hboth.size() % 64u, 0u);
        EXPECT_LE(Hboth.size(), H2.size() + 64u) << "two heads add 16 pre-align bytes";
        EXPECT_NE(Hboth, H2);
        EXPECT_EQ(r5, Hboth) << "the two-head launch must hit its own record";
        // The head packets are the first bytes: H2 starts with the id 2 packet,
        // Hboth with the id 2 packet then the id 3 packet, and the programme
        // after the heads is the same body (its first min() bytes match).
        EXPECT_EQ(0, memcmp(Hboth.data(), H2.data(), 8)) << "two-head starts with the id 2 packet";
        EXPECT_EQ(0, memcmp(Hboth.data() + 8, H3.data(), 8)) << "then the id 3 packet";
        EXPECT_NE(0, memcmp(H2.data(), H3.data(), 8)) << "id 2 and id 3 head packets differ";
        EXPECT_EQ(0, memcmp(H2.data() + 8, Hboth.data() + 16, std::min(H2.size() - 8, Hboth.size() - 16)))
            << "the body after the head(s) is the same program";

        l->build_cache_stats_for_test(&hits, &misses, &entries, &clears);
        EXPECT_EQ(misses, 4u);
        EXPECT_EQ(hits, 2u);
        EXPECT_EQ(entries, 4u);

        // Cache off on the SAME launcher: every variant's fresh bytes must
        // equal the cached bytes for that variant.
        l->set_build_cache_for_test(false, 16384);
        l->set_next_fence_head_for_test(0, 2, 1, 1);  // seq 6
        ASSERT_EQ(l->launch(d), 0);
        l->set_next_fence_head_for_test(1, 3, 1, 1);  // seq 7
        ASSERT_EQ(l->launch(d), 0);
        l->set_next_fence_head_for_test(0, 2, 1, 2);  // seq 8
        ASSERT_EQ(l->launch(d), 0);
        l->set_next_fence_head_for_test(0, 2, 1, 1);  // seq 9
        l->set_next_fence_head_for_test(1, 3, 1, 1);
        ASSERT_EQ(l->launch(d), 0);
        std::vector<uint8_t> o0, o1, o2, o3;
        ASSERT_TRUE(bc_read_cb(dump.dir, 6, o0));
        ASSERT_TRUE(bc_read_cb(dump.dir, 7, o1));
        ASSERT_TRUE(bc_read_cb(dump.dir, 8, o2));
        ASSERT_TRUE(bc_read_cb(dump.dir, 9, o3));
        EXPECT_EQ(o0, H2);
        EXPECT_EQ(o1, H3);
        EXPECT_EQ(o2, H2t2);
        EXPECT_EQ(o3, Hboth);
    }
    bc_restore_env();
}

// (a) an op chunk with and without LUTs: both configurations hit their own
// bytes on the cache and match the cache-off fresh build; the LUT chunk is the
// no-LUT chunk plus the 8 LUT WReg32 packets.
TEST_F(HlthunkLauncherTest, GaudiBuildCacheOpChunkWithAndWithoutLuts) {
    const std::string lut_full = std::string(GAUDI_KERNEL_ELF_DIR) + "/tpc_func_lut.bin";
    const std::string lut_32   = std::string(GAUDI_KERNEL_ELF_DIR) + "/tpc_func_lut32.bin";
    if (access(lut_full.c_str(), R_OK) != 0 && access(lut_32.c_str(), R_OK) != 0) {
        GTEST_SKIP() << "no tpc_func_lut*.bin staged in " << GAUDI_KERNEL_ELF_DIR;
    }
    bc_nolut_dir nolut;
    ASSERT_FALSE(nolut.dir.empty());
    ASSERT_TRUE(nolut.link_objs(GAUDI_KERNEL_ELF_DIR)) << "cannot link the kernel ELFs into the temp dir";

    bc_prep_env();
    env_writer::unsetenv("GGML_GAUDI_TPC_LAUNCH_FORM");
    tpc::tpc_launch_form_reset_for_test();
    const gaudi_launch_desc d = bc_desc();

    std::vector<uint8_t> with_lut, without_lut;
    {
        // with LUTs: the staged kernel dir.
        env_writer::setenv("GGML_GAUDI_KERNEL_PATH", GAUDI_KERNEL_ELF_DIR, 1);
        env_writer::setenv("GGML_GAUDI_LUT_PARTIAL", "1", 1);  // probe-only if only the 32-bit payload is staged
        std::vector<uint8_t> a, b, c;
        {
            cb_dump_env dump("bcluton");
            ASSERT_FALSE(dump.dir.empty());
            std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
            ASSERT_NE(l, nullptr);
            l->set_build_cache_for_test(true, 16384);
            ASSERT_EQ(l->launch(d), 0);  // seq 0: miss
            ASSERT_EQ(l->launch(d), 0);  // seq 1: hit
            uint64_t hits = 0, misses = 0, clears = 0;
            uint32_t entries = 0;
            l->build_cache_stats_for_test(&hits, &misses, &entries, &clears);
            EXPECT_EQ(misses, 1u);
            EXPECT_EQ(hits, 1u);
            EXPECT_EQ(entries, 1u);
            ASSERT_TRUE(bc_read_cb(dump.dir, 0, a));
            ASSERT_TRUE(bc_read_cb(dump.dir, 1, b));
            EXPECT_EQ(a, b) << "the LUT chunk must hit its own bytes";
            l->set_build_cache_for_test(false, 16384);
            ASSERT_EQ(l->launch(d), 0);  // seq 2: cache off, fresh build
            ASSERT_TRUE(bc_read_cb(dump.dir, 2, c));
            EXPECT_EQ(a, c) << "the cache-off LUT bytes must equal the cache-on hit";
            l->build_cache_stats_for_test(&hits, &misses, &entries, &clears);
            EXPECT_EQ(hits, 1u);
            EXPECT_EQ(misses, 1u);
        }
        with_lut = a;
        env_writer::unsetenv("GGML_GAUDI_LUT_PARTIAL");
    }
    {
        // without LUTs: the symlink dir with no tpc_func_lut*.bin.
        env_writer::setenv("GGML_GAUDI_KERNEL_PATH", nolut.dir.c_str(), 1);
        std::vector<uint8_t> a, b, c;
        {
            cb_dump_env dump("bcnoluton");
            ASSERT_FALSE(dump.dir.empty());
            std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
            ASSERT_NE(l, nullptr);
            l->set_build_cache_for_test(true, 16384);
            ASSERT_EQ(l->launch(d), 0);  // seq 0: miss
            ASSERT_EQ(l->launch(d), 0);  // seq 1: hit
            uint64_t hits = 0, misses = 0, clears = 0;
            uint32_t entries = 0;
            l->build_cache_stats_for_test(&hits, &misses, &entries, &clears);
            EXPECT_EQ(misses, 1u);
            EXPECT_EQ(hits, 1u);
            EXPECT_EQ(entries, 1u);
            ASSERT_TRUE(bc_read_cb(dump.dir, 0, a));
            ASSERT_TRUE(bc_read_cb(dump.dir, 1, b));
            EXPECT_EQ(a, b) << "the no-LUT chunk must hit its own bytes";
            l->set_build_cache_for_test(false, 16384);
            ASSERT_EQ(l->launch(d), 0);  // seq 2: cache off, fresh build
            ASSERT_TRUE(bc_read_cb(dump.dir, 2, c));
            EXPECT_EQ(a, c);
        }
        without_lut = a;
    }
    ASSERT_EQ(with_lut.size(), without_lut.size() + 8u * sizeof(packet_wreg32))
        << "the LUT chunk is the bare chunk plus 8 LUT WReg32 packets";
    EXPECT_NE(with_lut, without_lut);
    env_writer::setenv("GGML_GAUDI_KERNEL_PATH", GAUDI_KERNEL_ELF_DIR, 1);
    bc_restore_env();
}

// (b) the stored record is the verdict, not the hash: a planted wrong byte in
// any compared field of the stored record must make the next identical launch
// MISS (hits stays 0), rebuild the correct bytes, and never reuse the record.
TEST_F(HlthunkLauncherTest, GaudiBuildCachePlantedRecordByteForcesMiss) {
    bc_prep_env();
    env_writer::unsetenv("GGML_GAUDI_TPC_LAUNCH_FORM");
    tpc::tpc_launch_form_reset_for_test();
    const gaudi_launch_desc d = bc_desc();

    const struct {
        const char * tag;
        uint32_t     what;  // 0 desc byte, 1 prefix state, 2 fence target, 3 fence id
        bool         head;
    } cases[] = {
        { "desc", 0, false },
        { "pref", 1, false },
        { "ftgt", 2, true },
        { "fid", 3, true },
    };
    for (const auto & c : cases) {
        cb_dump_env dump(c.tag);
        ASSERT_FALSE(dump.dir.empty());
        std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
        ASSERT_NE(l, nullptr);
        l->set_build_cache_for_test(true, 16384);
        if (c.head) {
            l->set_next_fence_head_for_test(0, 2, 1, 1);
        }
        ASSERT_EQ(l->launch(d), 0) << c.tag;  // seq 0: miss, 1 stored record
        if (c.head) {
            l->set_next_fence_head_for_test(0, 2, 1, 1);
        }
        ASSERT_TRUE(l->build_cache_corrupt_for_test(c.what)) << c.tag;
        ASSERT_EQ(l->launch(d), 0) << c.tag;  // seq 1: must MISS and rebuild
        uint64_t hits = 0, misses = 0, clears = 0;
        uint32_t entries = 0;
        l->build_cache_stats_for_test(&hits, &misses, &entries, &clears);
        EXPECT_EQ(hits, 0u) << c.tag << ": the planted record was served on a hit";
        EXPECT_EQ(misses, 2u) << c.tag;
        EXPECT_EQ(entries, 1u) << c.tag << ": same hash bucket (the stats count distinct keys); "
                                          "the verdict compare rejected the planted record and pushed a rebuild";
        std::vector<uint8_t> cb0, cb1;
        ASSERT_TRUE(bc_read_cb(dump.dir, 0, cb0)) << c.tag;
        ASSERT_TRUE(bc_read_cb(dump.dir, 1, cb1)) << c.tag;
        EXPECT_EQ(cb0, cb1) << c.tag << ": the rebuilt bytes must equal the fresh build";
    }
    bc_restore_env();
}

// (d) the capacity bound: reaching it clears the whole map (bounded growth),
// and lookups after the clear stay correct (every re-launch rebuilds the same
// bytes the pre-clear build produced).
TEST_F(HlthunkLauncherTest, GaudiBuildCacheCapacityBoundClearsAndLookupsStayCorrect) {
    bc_prep_env();
    env_writer::unsetenv("GGML_GAUDI_TPC_LAUNCH_FORM");
    tpc::tpc_launch_form_reset_for_test();
    cb_dump_env dump("bccap");
    ASSERT_FALSE(dump.dir.empty());
    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    ASSERT_NE(l, nullptr);
    const uint32_t bound = 3;
    l->set_build_cache_for_test(true, bound);

    gaudi_launch_desc ds[4];
    for (int i = 0; i < 4; i++) {
        ds[i] = bc_desc(0xA0000000ull + (uint64_t) i * 0x04000000ull);
    }
    ASSERT_EQ(l->launch(ds[0]), 0);  // seq 0: miss, entries 1
    ASSERT_EQ(l->launch(ds[1]), 0);  // seq 1: miss, entries 2
    ASSERT_EQ(l->launch(ds[2]), 0);  // seq 2: miss, entries 3 (the bound)
    uint64_t hits = 0, misses = 0, clears = 0;
    uint32_t entries = 0;
    l->build_cache_stats_for_test(&hits, &misses, &entries, &clears);
    EXPECT_EQ(entries, bound);
    EXPECT_EQ(clears, 0u);

    ASSERT_EQ(l->launch(ds[3]), 0);  // seq 3: at the bound -> clear, insert ds[3]
    l->build_cache_stats_for_test(&hits, &misses, &entries, &clears);
    EXPECT_EQ(clears, 1u) << "the bound must clear the map";
    EXPECT_EQ(entries, 1u) << "only the new record remains after the clear";
    EXPECT_EQ(misses, 4u);

    ASSERT_EQ(l->launch(ds[3]), 0);  // seq 4: hit the new record
    ASSERT_EQ(l->launch(ds[2]), 0);  // seq 5: was cleared -> miss, rebuilds
    ASSERT_EQ(l->launch(ds[0]), 0);  // seq 6: was cleared -> miss, rebuilds
    ASSERT_EQ(l->launch(ds[0]), 0);  // seq 7: hit
    l->build_cache_stats_for_test(&hits, &misses, &entries, &clears);
    EXPECT_EQ(hits, 2u);
    EXPECT_EQ(misses, 6u);
    EXPECT_EQ(entries, bound);
    EXPECT_EQ(clears, 1u) << "the map never exceeded the bound, so no second clear";

    std::vector<uint8_t> cb[8];
    for (uint32_t i = 0; i < 8; i++) {
        ASSERT_TRUE(bc_read_cb(dump.dir, i, cb[i])) << "seq " << i;
    }
    EXPECT_EQ(cb[4], cb[3]) << "the surviving record hits its own bytes";
    EXPECT_EQ(cb[5], cb[2]) << "a cleared descriptor rebuilds byte-identically";
    EXPECT_EQ(cb[6], cb[0]) << "a cleared descriptor rebuilds byte-identically";
    EXPECT_EQ(cb[7], cb[0]) << "and then hits its rebuilt record";
    EXPECT_NE(cb[0], cb[1]) << "non-vacuity: distinct descriptors differ";
    bc_restore_env();
}

// h1464 A9: an entry stored by the launcher carries the insert-time
// arena/word verdicts so an L10 hit skips the per-chunk and per-word rescans;
// hand-built entries keep the live fallback, and resident-token validation
// skips the structural re-check.
TEST(GaudiPassTable, StoredEntryVerdictsSkipPerHitRescans) {
    prepared_pass_table table;
    constexpr uint64_t  key  = 0x55;
    constexpr uint64_t  sram = 0x90000000ull;
    prepared_pass_table::entry e;
    e.gen        = 1;
    e.base       = sram;
    e.gen_repack = 0;
    e.words      = { 1, 2 };
    prepared_pass_table::pass p;
    p.ops = 1;
    p.chunks.push_back({ sram + 0x40u, 24u, 20u });
    e.passes.push_back(std::move(p));
    e.arena_checked = true;
    e.arena_live    = true;
    e.words_checked = true;
    e.words_pure    = true;
    ASSERT_EQ(table.insert(key, std::move(e), /*repack_moved=*/false, /*multi_on=*/true), -1);

    // The stored verdict is used: a narrower live window still hits.
    const prepared_pass_table::entry * hit = table.find(key, { 1, 2 }, 1, sram, 0, sram, /*arena_used=*/0x10u);
    ASSERT_NE(hit, nullptr);
    EXPECT_TRUE(hit->arena_checked);
    EXPECT_TRUE(hit->arena_live);
    EXPECT_TRUE(hit->words_checked);
    EXPECT_TRUE(hit->words_pure);

    // A stored dead verdict never hits even inside a wider window.
    prepared_pass_table::entry dead = *hit;
    dead.words                      = { 3, 4 };
    dead.arena_live                 = false;
    ASSERT_EQ(table.insert(key, std::move(dead), /*repack_moved=*/false, /*multi_on=*/true), -1);
    EXPECT_EQ(table.find(key, { 3, 4 }, 1, sram, 0, sram, /*arena_used=*/0x1000u), nullptr);

    // Token-only refusal skips the structural re-check (the entry was
    // validated at store); the full refusal still catches the structural fault.
    prepared_pass_table::pass bad;
    bad.mmes.resize(1);
    bad.mmes[0].present = false;
    auto validate = [](uint64_t, uint64_t, uint32_t, uint64_t) { return false; };
    EXPECT_EQ(prepared_mme_resident_tokens_refusal(bad, validate), nullptr);
    EXPECT_NE(prepared_mme_resident_refusal(bad, validate), nullptr);
}

// h1493 (Phase 3 Item 2): the L10 staged host-activation copy (h2d) record.
// The table stores the copies beside the fills, ordered by the pass they
// precede; the replay helper re-issues every copy recorded for pass i BEFORE
// pass i is submitted (mirroring pass_cache_replay's fill cursor), so a
// prepared-pass hit refreshes the stage scratch from the live host source.
// Plant: a replay that skipped the h2d copies records only the two pass
// events, so the ASSERT_EQ(events.size(), 5) / per-event EXPECTs fail.
TEST(GaudiPassTable, StagedH2DCopiesReplayBeforeTheirPass) {
    using namespace ggml::gaudi;
    prepared_pass_table table;
    constexpr uint64_t   key     = 0x1493;
    constexpr uint64_t   sram    = 0x90000000ull;
    constexpr uint64_t   window  = 0x10000;
    constexpr uint64_t   stage_a = 0x100000000ull;
    constexpr uint64_t   stage_b = 0x100020000ull;
    constexpr uint64_t   host_a  = 0x7f0000001000ull;
    constexpr uint64_t   host_b  = 0x7f0000200000ull;
    constexpr uint64_t   nbytes  = 12582912ull;  // 6144 * 512 * 4

    prepared_pass_table::entry e;
    e.gen        = 3;
    e.base       = sram;
    e.gen_repack = 1;
    e.words      = { 0x1493, 0x4242 };
    prepared_pass_table::pass p0;
    p0.ops = 1;
    p0.chunks.push_back({ sram + 0x40u, 64u, 20u });
    prepared_pass_table::pass p1;
    p1.ops = 1;
    p1.chunks.push_back({ sram + 0x800u, 64u, 20u });
    e.passes.push_back(std::move(p0));
    e.passes.push_back(std::move(p1));
    // Pass 0 holds two staged casts (two distinct stage slots); pass 1 one.
    e.h2ds.push_back({ 0u, stage_a, host_a, nbytes });
    e.h2ds.push_back({ 0u, stage_b, host_b, nbytes });
    e.h2ds.push_back({ 1u, stage_a, host_b, nbytes });
    const prepared_pass_table::entry stored = e;  // entry copy keeps the records
    ASSERT_EQ(stored.h2ds.size(), 3u);
    ASSERT_EQ(table.insert(key, std::move(e), /*repack_moved=*/false, /*multi_on=*/true), -1);

    const prepared_pass_table::entry * hit = table.find(key, { 0x1493, 0x4242 }, 3, sram, 1, sram, (size_t) window);
    ASSERT_NE(hit, nullptr);
    ASSERT_EQ(hit->h2ds.size(), 3u);
    EXPECT_EQ(hit->h2ds[0].pass_ordinal, 0u);
    EXPECT_EQ(hit->h2ds[0].dst_va, stage_a);
    EXPECT_EQ(hit->h2ds[0].src_host, host_a);
    EXPECT_EQ(hit->h2ds[0].nbytes, nbytes);
    EXPECT_EQ(hit->h2ds[1].pass_ordinal, 0u);
    EXPECT_EQ(hit->h2ds[1].dst_va, stage_b);
    EXPECT_EQ(hit->h2ds[1].src_host, host_b);
    EXPECT_EQ(hit->h2ds[2].pass_ordinal, 1u);
    EXPECT_EQ(hit->h2ds[2].dst_va, stage_a);
    EXPECT_EQ(hit->h2ds[2].src_host, host_b);

    // Replay order, exactly as pass_cache_replay runs it: the copies for
    // ordinal i are re-issued before pass i is submitted, and (h1493 stage
    // fix) every ordinal that carries a copy first retires the pending passes
    // -- the producer pass was just submitted by the previous iteration's
    // flush and may be the claimed MUL writing the host source -- BEFORE the
    // first copy callback fires.
    enum event_kind { copy_ev, pass_ev, drain_ev };
    struct event {
        event_kind kind;
        uint64_t   value;  // pass index, or the staged copy's src_host
    };
    std::vector<event> events;
    size_t             cursor = 0;
    auto               drain  = [&]() {
        events.push_back({ drain_ev, 0 });
        return true;
    };
    auto copy = [&](const prepared_pass_table::h2d_copy & h) {
        events.push_back({ copy_ev, h.src_host });
        return true;
    };
    for (uint32_t i = 0; i < (uint32_t) hit->passes.size(); i++) {
        ASSERT_TRUE(prepared_replay_h2ds_retiring(*hit, cursor, i, drain, copy));
        events.push_back({ pass_ev, (uint64_t) i });
    }
    ASSERT_TRUE(prepared_replay_h2ds_after(*hit, cursor, copy));
    EXPECT_EQ(cursor, 3u);
    const std::vector<event> expected = {
        { drain_ev, 0 }, { copy_ev, host_a }, { copy_ev, host_b }, { pass_ev, 0 },
        { drain_ev, 0 }, { copy_ev, host_b }, { pass_ev, 1 },
    };
    ASSERT_EQ(events.size(), expected.size());
    for (size_t k = 0; k < expected.size(); k++) {
        EXPECT_EQ(events[k].kind, expected[k].kind) << "event " << k;
        EXPECT_EQ(events[k].value, expected[k].value) << "event " << k;
    }
    // Every copy fires only after the pending passes were drained for that
    // ordinal (and the drain resets at each pass event).
    bool drained_since_pass = false;
    for (size_t k = 0; k < events.size(); k++) {
        if (events[k].kind == drain_ev) {
            drained_since_pass = true;
        } else if (events[k].kind == copy_ev) {
            EXPECT_TRUE(drained_since_pass) << "copy " << k << " fired before the pending passes were drained";
        } else {  // pass_ev: the next ordinal must drain again before its copies
            drained_since_pass = false;
        }
    }

    // A failed drain stops the replay BEFORE the copy fires (the copy callback
    // must not read a possibly-stale host source) and leaves the cursor on the
    // first copy of that ordinal.
    size_t                drain_fail_cursor = 0;
    std::vector<uint64_t> copied_after_fail;
    int                   drain_calls = 0;
    auto                  second_drain_fails = [&]() {
        return ++drain_calls != 2;  // ordinal 0 drains, ordinal 1 fails
    };
    auto record_copy = [&](const prepared_pass_table::h2d_copy & h) {
        copied_after_fail.push_back(h.src_host);
        return true;
    };
    ASSERT_TRUE(prepared_replay_h2ds_retiring(*hit, drain_fail_cursor, 0, second_drain_fails, record_copy));
    EXPECT_EQ(drain_fail_cursor, 2u);
    EXPECT_EQ(copied_after_fail.size(), 2u);
    EXPECT_FALSE(prepared_replay_h2ds_retiring(*hit, drain_fail_cursor, 1, second_drain_fails, record_copy));
    EXPECT_EQ(copied_after_fail.size(), 2u) << "a failed drain must not fire the copy callback";
    EXPECT_EQ(drain_fail_cursor, 2u) << "the cursor stops before the skipped copy";

    // A failed copy stops the replay and leaves the cursor on the failed record
    // (the launcher then fails the graph rather than submitting a stale stage).
    size_t                fail_cursor = 0;
    std::vector<uint64_t> attempted;
    auto                  ok_drain    = []() { return true; };
    auto                  fail_second = [&](const prepared_pass_table::h2d_copy & h) {
        attempted.push_back(h.src_host);
        return attempted.size() != 2;
    };
    EXPECT_FALSE(prepared_replay_h2ds_retiring(*hit, fail_cursor, 0, ok_drain, fail_second));
    EXPECT_EQ(attempted.size(), 2u);
    EXPECT_EQ(attempted[1], host_b);
    EXPECT_EQ(fail_cursor, 1u) << "the cursor stops on the copy that failed";
}

// h1493 (Phase 3 Item 2): the L10 word record distinguishes the host source
// pointer of a staged cast even when the cast's descriptor input VA is the
// same stage_va and the shape is the same. The words are folded from the ggml
// graph nodes (gaudi_pass_words: src[s]->data -> PC_SRC_VA), never from the
// launcher descriptor, so swapping the descriptor's device_addr to scratch
// leaves the host source in the key; changing it changes the key, the words,
// and the table verdict. The stage_va itself is not a key word: it rides in
// the stored pass chunks and the stored h2d_copy as one matched pair.
TEST(GaudiPassFold, StagedHostSourceChangesTheL10KeyAndWords) {
    using namespace ggml::gaudi;
    constexpr uint64_t stage_va = 0x100000000ull;  // the same stage slot for both
    constexpr uint64_t dst_va   = 0x50000000ull;
    constexpr uint64_t w_va     = 0x30000000ull;

    ggml_tensor w{}, x_a{}, x_b{}, dst{};
    auto init_tensor = [](ggml_tensor & t, ggml_op op, ggml_type type, uint64_t addr, int64_t ne0, int64_t ne1) {
        std::memset(&t, 0, sizeof(t));
        t.op    = op;
        t.type  = type;
        t.flags = GGML_TENSOR_FLAG_COMPUTE;
        t.data  = reinterpret_cast<void *>((uintptr_t) addr);
        t.ne[0] = ne0;
        t.ne[1] = ne1;
        t.ne[2] = 1;
        t.ne[3] = 1;
        const size_t es = (type == GGML_TYPE_F32) ? 4u : 2u;
        t.nb[0] = es;
        t.nb[1] = es * (size_t) ne0;
        t.nb[2] = t.nb[1] * (size_t) ne1;
        t.nb[3] = t.nb[2];
    };
    init_tensor(w, GGML_OP_NONE, GGML_TYPE_F32, w_va, 6144, 5120);
    init_tensor(x_a, GGML_OP_NONE, GGML_TYPE_F32, 0x7f0000001000ull, 6144, 512);
    init_tensor(x_b, GGML_OP_NONE, GGML_TYPE_F32, 0x7f0000200000ull, 6144, 512);
    init_tensor(dst, GGML_OP_MUL_MAT, GGML_TYPE_F32, dst_va, 5120, 512);
    dst.src[0] = &w;
    dst.src[1] = &x_a;
    const ggml_tensor *   nodes[1] = { &dst };
    std::vector<uint64_t> words_a, words_b;
    const uint64_t        key_a = gaudi_pass_words_fast(nodes, 1, words_a, nullptr, nullptr, nullptr);
    dst.src[1]                  = &x_b;
    const uint64_t        key_b = gaudi_pass_words_fast(nodes, 1, words_b, nullptr, nullptr, nullptr);

    // Different host source -> different key AND different word record.
    EXPECT_NE(key_a, key_b);
    EXPECT_NE(words_a, words_b);
    ASSERT_EQ(words_a.size(), words_b.size());
    // The host pointer is a folded PC_SRC_VA word (a staged cast's node still
    // names the host tensor); the stage scratch VA is never folded.
    const uint64_t host_a = (uint64_t) (uintptr_t) x_a.data;
    const uint64_t host_b = (uint64_t) (uintptr_t) x_b.data;
    EXPECT_NE(std::find(words_a.begin(), words_a.end(), host_a), words_a.end());
    EXPECT_NE(std::find(words_b.begin(), words_b.end(), host_b), words_b.end());
    EXPECT_EQ(std::find(words_a.begin(), words_a.end(), stage_va), words_a.end());

    // Table verdict: entry A (stored under A's key/words, with its h2d copy
    // recorded for the same stage_va) never replays for graph B; a lookup with
    // A's key but B's words (a hash collision candidate) also misses, because
    // the word record is the verdict; a matching lookup returns A's own copy.
    prepared_pass_table       table;
    constexpr uint64_t        sram = 0x90000000ull;
    prepared_pass_table::entry e;
    e.gen        = 1;
    e.base       = sram;
    e.gen_repack = 0;
    e.words      = words_a;
    prepared_pass_table::pass p;
    p.ops = 1;
    p.chunks.push_back({ sram + 0x40u, 64u, 20u });
    e.passes.push_back(std::move(p));
    e.h2ds.push_back({ 0u, stage_va, host_a, (uint64_t) 6144u * 512u * 4u });
    ASSERT_EQ(table.insert(key_a, std::move(e), /*repack_moved=*/false, /*multi_on=*/true), -1);

    EXPECT_EQ(table.find(key_b, words_b, 1, sram, 0, sram, 0x1000u), nullptr)
        << "the same stage slot and shape with another host source must miss";
    EXPECT_EQ(table.find(key_a, words_b, 1, sram, 0, sram, 0x1000u), nullptr)
        << "the word record is the verdict, not the key";
    const prepared_pass_table::entry * hit = table.find(key_a, words_a, 1, sram, 0, sram, 0x1000u);
    ASSERT_NE(hit, nullptr);
    ASSERT_EQ(hit->h2ds.size(), 1u);
    EXPECT_EQ(hit->h2ds[0].dst_va, stage_va);
    EXPECT_EQ(hit->h2ds[0].src_host, host_a);
    EXPECT_EQ(hit->h2ds[0].nbytes, (uint64_t) 6144u * 512u * 4u);
    // ... and a matching replay re-issues that exact recorded copy before pass 0.
    std::vector<uint64_t> replayed;
    size_t                cursor = 0;
    ASSERT_TRUE(prepared_replay_h2ds(*hit, cursor, 0, [&](const prepared_pass_table::h2d_copy & h) {
        replayed.push_back(h.dst_va);
        replayed.push_back(h.src_host);
        replayed.push_back(h.nbytes);
        return true;
    }));
    EXPECT_EQ(replayed, (std::vector<uint64_t>{ stage_va, host_a, 6144ull * 512ull * 4ull }));
}

} // namespace
