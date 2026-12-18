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
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

// test-gaudi-scal-stream.cpp — the scal-ccb transport (H3c) against the CI
// stub: ARC block maps, ccb registration, the PI doorbell, 256-byte window
// padding, and a full UPDATE_RECIPE_BASE_V2 + DISPATCH_COMPUTE_ECB_LIST_V3
// launch whose static descriptor lands in the stub's Tier-3 scheduler and runs
// the CB through the Tier-2 interpreter. Linux-only (procfs + stub module).

#include "knob_env.h"
#include "../gaudi-cb.h"
#include "../gaudi-ecb-list.h"
#include "../gaudi-tpc-desc.h"  // h1337 Item 3: the widen head-fence layout pin
#include "../gaudi-hlthunk-session.h"
#include "../gaudi-hlthunk-shim.h"
#include "../gaudi-qids.h"
#include "../gaudi-scal-stream.h"
#include "../gaudi-scal-sync.h"  // h1337 Item 3: smsync::mon_addr (the arming pin)
#include "../gaudi-scal-tpc-pass.h"
#include "../gaudi-pass-table.h"       // h1394: cumulative-chain record + conversion
#include "../gaudi-scal-pass-knobs.h"  // h1327: the scal-pass knobs (read once per process)
#include "../gaudi-pass-queue.h"       // the pending-pass bookkeeping (depth 2 launch queue)
#include "../test_stubs/hlthunk_stub_journal.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <utility>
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

struct stub_api {
    decltype(&ggml_gaudi_stub_journal_count) count;
    decltype(&ggml_gaudi_stub_journal_get)   get;
    decltype(&ggml_gaudi_stub_journal_reset) journal_reset;
    decltype(&ggml_gaudi_stub_scal_step)     scal_step;
    decltype(&ggml_gaudi_stub_scal_pi)       scal_pi;
    decltype(&ggml_gaudi_stub_scal_ci)       scal_ci;
    decltype(&ggml_gaudi_stub_scal_reset)    scal_reset;
};

class ScalStreamTest : public ::testing::Test {
  protected:
    static void SetUpTestSuite() {
        env_writer::setenv("GGML_GAUDI_FAKE", stub_module_path().c_str(), 1);
        ASSERT_TRUE(gaudi_hlthunk_load());

        fd = hlthunk_open(HLTHUNK_DEVICE_GAUDI2, nullptr);
        ASSERT_GE(fd, 0);

        void * h = dlopen(gaudi_hlthunk_loaded_path(), RTLD_NOLOAD | RTLD_NOW);
        ASSERT_NE(h, nullptr);
        api.count         = (decltype(api.count)) dlsym(h, "ggml_gaudi_stub_journal_count");
        api.get           = (decltype(api.get)) dlsym(h, "ggml_gaudi_stub_journal_get");
        api.journal_reset = (decltype(api.journal_reset)) dlsym(h, "ggml_gaudi_stub_journal_reset");
        api.scal_step     = (decltype(api.scal_step)) dlsym(h, "ggml_gaudi_stub_scal_step");
        api.scal_pi       = (decltype(api.scal_pi)) dlsym(h, "ggml_gaudi_stub_scal_pi");
        api.scal_ci       = (decltype(api.scal_ci)) dlsym(h, "ggml_gaudi_stub_scal_ci");
        api.scal_reset    = (decltype(api.scal_reset)) dlsym(h, "ggml_gaudi_stub_scal_reset");
        ASSERT_NE(api.count, nullptr);
        ASSERT_NE(api.get, nullptr);
        ASSERT_NE(api.scal_step, nullptr);
        ASSERT_NE(api.scal_reset, nullptr);
    }

    void SetUp() override {
        ggml::gaudi::scal_pass_knobs::instance().reset();  // h1327: the knobs are read once per process; every test starts fresh
        // h1332: GGML_GAUDI_SCAL_PASS_ROUTE now defaults to the vendor route,
        // which needs the operand shim this CI stub does not have. Every test in
        // this file except the route test drives the raw-ring control, so pin the
        // explicit opt-out here; the route test unsets/changes it itself.
        env_writer::setenv("GGML_GAUDI_SCAL_PASS_ROUTE", "0", 1);
        ggml::gaudi::scal_pass_knobs::instance().reset();
        // drop the transport first so its ring mapping is unmapped, then
        // reset the emulated FW state (ccb[] entries, CIs, PI doorbells)
        scal_stream::release(fd);
        api.scal_reset();
        api.journal_reset();
    }

    static void TearDownTestSuite() {
        scal_stream::release(fd);  // never leave a registered ring behind
    }

    static int      fd;
    static stub_api api;
};

int      ScalStreamTest::fd  = -1;
stub_api ScalStreamTest::api = {};

// a 4-byte sched NOP that pads `pad_bytes` total (>= 4, dword multiple)
std::vector<uint8_t> sched_nop_packet(uint32_t pad_bytes) {
    std::vector<uint8_t> pkt(pad_bytes, 0);
    const uint32_t       word = sched_nop_word((pad_bytes - 4) / 4);
    memcpy(pkt.data(), &word, sizeof(word));
    return pkt;
}

// h1311 A4 — decode a 256-B static list into its descriptors.
struct decoded_desc {
    uint32_t cb_size;
    uint32_t addr_index;
    uint32_t addr_offset;
    uint32_t cpu_index;
};

std::vector<decoded_desc> decode_static_list(const uint8_t * list) {
    uint32_t list_size = 0;
    memcpy(&list_size, list, sizeof(list_size));
    list_size = (list_size >> 8) & 0xFFFFFF;
    std::vector<decoded_desc> out;
    uint32_t                  off = 4;
    while (off + 4 <= list_size) {
        uint32_t w0 = 0;
        memcpy(&w0, list + off, sizeof(w0));
        const uint32_t cmd = w0 & 0xF;
        if (cmd == ECB_CMD_LIST_SIZE) {
            off += 4;
            continue;
        }
        // h1317: the FW decodes static descriptors on nibble
        // STATIC_DESC_V2 = 5 (ecb::kStaticDescV2Fw), NOT the stale vendored
        // ECB_CMD_STATIC_DESC_V2 (= 4, which the card's FW reads as
        // SCHED_DMA_V2). Decode on the FW value the builder now emits.
        if (cmd == ecb::kStaticDescV2Fw) {
            uint32_t aoff = 0;
            memcpy(&aoff, list + off + 4, sizeof(aoff));
            out.push_back({ (w0 >> 16) & 0x1FFFu, (w0 >> 29) & 0x7u, aoff, (w0 >> 8) & 0xFFu });
            off += 8;
            continue;
        }
        if (cmd == ECB_CMD_NOP) {
            off += 4 + 4 * ((w0 >> 9) & 0x7FFFFFu);
            continue;
        }
        break;
    }
    return out;
}


// h1311: the scal-active predicate sees a real scal facility — the acquired
// ccb ring — turn ON, and release turn it back OFF. SetUp releases any ring
// and resets the emulated FW before each test, so the session starts OFF.
TEST_F(ScalStreamTest, ScalActiveTracksRingFacility) {
    hlthunk_session & sess = gaudi_session_for_fd(fd);
    EXPECT_FALSE(sess.scal_active());

    scal_stream * ss = scal_stream::acquire(fd);
    ASSERT_NE(ss, nullptr);
    EXPECT_TRUE(sess.scal_active());

    scal_stream::release(fd);
    EXPECT_FALSE(sess.scal_active());
}

TEST_F(ScalStreamTest, AcquireMapsArcBlocksAndHostRing) {
    std::string err;
    scal_stream * ss = scal_stream::acquire(fd, &err);
    ASSERT_NE(ss, nullptr) << err;

    // region 9 of the ARC host window: core addresses start at 0x90000000
    EXPECT_EQ(ss->ring_core_addr(), CORE_REGION_PCI);
    EXPECT_EQ(ss->ring_size(), CCB_MIN_SIZE);
    EXPECT_EQ(ss->ecb_area_core_addr(), CORE_REGION_PCI + CCB_MIN_SIZE);
    EXPECT_EQ(ss->ecb_area_size(), CCB_MIN_SIZE);
    EXPECT_EQ(ss->ring_dev_va(), ARC_HOST_WINDOW_HPAGE + CORE_REGION_PCI);

    ASSERT_TRUE(ss->refresh_fw());
    EXPECT_TRUE(ss->fw().mapped);
    EXPECT_FALSE(ss->fw().init_complete());  // the stub FW waits for the canary
    EXPECT_FALSE(ss->fw().faulted());
    for (uint32_t i = 0; i < SCHED_ARC_MAX_STREAMS; i++) {
        EXPECT_EQ(ss->fw().ccb_addr[i], 0u);
        EXPECT_EQ(ss->fw().ccb_size[i], 0u);
    }

    // acquire is a per-fd singleton
    EXPECT_EQ(scal_stream::acquire(fd), ss);
    EXPECT_EQ(scal_stream::find(fd), ss);
}

TEST_F(ScalStreamTest, RegisterRingWritesCcbEntry) {
    scal_stream * ss = scal_stream::acquire(fd);
    ASSERT_NE(ss, nullptr);

    ASSERT_TRUE(ss->register_ring(CCB_DEFAULT_STREAM_ID));
    EXPECT_TRUE(ss->registered());
    ASSERT_TRUE(ss->refresh_fw());
    EXPECT_EQ(ss->fw().ccb_addr[CCB_DEFAULT_STREAM_ID], CORE_REGION_PCI);
    EXPECT_EQ(ss->fw().ccb_size[CCB_DEFAULT_STREAM_ID], CCB_MIN_SIZE);

    // and teardown clears it again (no FW polling unmapped memory)
    scal_stream::release(fd);
    scal_stream * again = scal_stream::acquire(fd);
    ASSERT_NE(again, nullptr);
    uint32_t entry[CCB_T_DWORDS] = { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu };
    ASSERT_TRUE(again->read_dccm(CCB_DEFAULT_STREAM_ID * CCB_T_DWORDS * 4, entry, sizeof(entry)));
    EXPECT_EQ(entry[CCB_FIELD_ADDR / 4], 0u);
    EXPECT_EQ(entry[CCB_FIELD_SIZE / 4], 0u);
    EXPECT_EQ(entry[CCB_FIELD_CTXT / 4], 0u);
}

TEST_F(ScalStreamTest, HeartbeatTicksWithFirmwareSteps) {
    scal_stream * ss = scal_stream::acquire(fd);
    ASSERT_NE(ss, nullptr);
    ASSERT_TRUE(ss->refresh_fw());
    const uint32_t before = ss->fw().heartbeat;

    api.scal_step(fd);
    ASSERT_TRUE(ss->refresh_fw());
    EXPECT_GT(ss->fw().heartbeat, before);
}

TEST_F(ScalStreamTest, ActivateFwSetsCanary) {
    scal_stream * ss = scal_stream::acquire(fd);
    ASSERT_NE(ss, nullptr);
    std::string err;
    ASSERT_TRUE(ss->activate_fw(&err)) << err;
    EXPECT_TRUE(ss->fw().init_complete());
}

TEST_F(ScalStreamTest, SubmitNoopReachesTheConsumer) {
    scal_stream * ss = scal_stream::acquire(fd);
    ASSERT_NE(ss, nullptr);
    ASSERT_TRUE(ss->register_ring(CCB_DEFAULT_STREAM_ID));

    const std::vector<uint8_t> nop = sched_nop_packet(4);
    ASSERT_TRUE(ss->submit_packet(nop.data(), (uint32_t) nop.size()));
    EXPECT_EQ(ss->pi(), 4u);
    EXPECT_EQ(api.scal_pi(fd, CCB_DEFAULT_STREAM_ID), 4u);
    EXPECT_EQ(api.scal_ci(fd, CCB_DEFAULT_STREAM_ID), 0u);

    EXPECT_EQ(api.scal_step(fd), 1u);
    EXPECT_EQ(api.scal_ci(fd, CCB_DEFAULT_STREAM_ID), 4u);
}

TEST_F(ScalStreamTest, SubmitPadsToTheNextWindow) {
    scal_stream * ss = scal_stream::acquire(fd);
    ASSERT_NE(ss, nullptr);
    ASSERT_TRUE(ss->register_ring(CCB_DEFAULT_STREAM_ID));

    // 200 bytes lands the PI at offset 200; a 100-byte packet would straddle
    // the 256-byte FW window, so a 56-byte NOP pad must be inserted
    const std::vector<uint8_t> first = sched_nop_packet(200);
    ASSERT_TRUE(ss->submit_packet(first.data(), (uint32_t) first.size()));
    std::vector<uint8_t> second(100, 0xAB);
    const uint32_t       second_word = sched_nop_word(24);  // 100 bytes total
    memcpy(second.data(), &second_word, sizeof(second_word));
    ASSERT_TRUE(ss->submit_packet(second.data(), (uint32_t) second.size()));

    EXPECT_EQ(ss->pi(), 200u + 56u + 100u);
    uint32_t pad_word = 0;
    memcpy(&pad_word, ss->ring() + 200, sizeof(pad_word));
    EXPECT_EQ(pad_word, sched_nop_word(13));          // (56 - 4) / 4 padding dwords
    EXPECT_EQ(ss->ring()[256], sched_nop_word(24) & 0xFF);  // the packet moved whole
    EXPECT_EQ(ss->ring()[260], 0xAB);                  // ... and kept its payload

    // the emulator walks all three commands (pad NOP included)
    EXPECT_EQ(api.scal_step(fd), 3u);
    EXPECT_EQ(api.scal_ci(fd, CCB_DEFAULT_STREAM_ID), 200u + 56u + 100u);
}

TEST_F(ScalStreamTest, FullDispatchRunsTheCb) {
    scal_stream * ss = scal_stream::acquire(fd);
    ASSERT_NE(ss, nullptr);
    ASSERT_TRUE(ss->register_ring(CCB_DEFAULT_STREAM_ID));

    // the "kernel": a CB that copies 16 bytes (Tier-2 interprets LIN_DMA)
    uint8_t src[16];
    uint8_t dst[16] = {};
    for (uint32_t i = 0; i < sizeof(src); i++) {
        src[i] = (uint8_t) (0x40 + i);
    }

    uint64_t cb_handle = 0;
    ASSERT_EQ(hlthunk_request_command_buffer(fd, 64, &cb_handle), 0);
    uint64_t cb_va = 0;
    ASSERT_EQ(hlthunk_get_mapped_cb_device_va_by_handle(fd, cb_handle, &cb_va), 0);

    cb::builder b;
    b.lin_dma((uint64_t) (uintptr_t) src, (uint64_t) (uintptr_t) dst, sizeof(src));
    ASSERT_LE(b.bytes().size(), 64u);
    memcpy((void *) (uintptr_t) cb_handle, b.bytes().data(), b.bytes().size());

    // ECB list pair: dynamic at the area base, static 0x100 later
    const uint32_t dyn_core  = ss->ecb_area_core_addr();
    const uint32_t stat_core = dyn_core + 0x100;
    ASSERT_EQ(ecb::build_dynamic_ecb_list(ss->ecb_area(), ss->ecb_area_size()), ecb::DYNAMIC_LIST_SIZE);
    const ecb::static_desc desc = { (uint32_t) b.bytes().size(), /*addr_index=*/0, /*addr_offset=*/0,
                                    CPU_ID_TPC_QMAN_ARC0 };
    ASSERT_EQ(ecb::build_static_ecb_list(ss->ecb_area() + 0x100, ss->ecb_area_size() - 0x100, &desc, 1),
              ECB_CHUNK_SIZE);

    ecb::compute_launch launch = {};
    launch.recipe_base             = cb_va;
    launch.recipe_base_index       = RECIPE_IDX_PATCHING;
    launch.engine_group            = SCHED_GROUP_TPC_COMPUTE;
    launch.dynamic_list_core_addr  = dyn_core;
    launch.static_list_core_addr   = stat_core;
    launch.static_list_bytes       = ECB_CHUNK_SIZE;
    launch.dynamic_list_bytes      = ecb::DYNAMIC_LIST_SIZE;

    uint8_t program[ecb::LAUNCH_PROGRAM_SIZE] = {};
    ASSERT_EQ(ecb::build_compute_launch(program, sizeof(program), launch), sizeof(program));
    ASSERT_TRUE(ss->submit_packet(program, sizeof(program)));

    // two sched commands consumed, one CB dispatched and interpreted
    EXPECT_EQ(api.scal_step(fd), 2u);
    ASSERT_EQ(api.count(), 1u);
    const ggml_gaudi_stub_journal_entry * e = api.get(0);
    ASSERT_NE(e, nullptr);
    EXPECT_EQ(e->scal_stream, 1u);
    EXPECT_EQ(e->scal_stream_id, CCB_DEFAULT_STREAM_ID);
    EXPECT_EQ(e->malformed, 0u);
    EXPECT_EQ(e->arc_cpu_id, CPU_ID_TPC_QMAN_ARC0);
    EXPECT_EQ(e->arc_eng_group, SCHED_GROUP_TPC_COMPUTE);
    EXPECT_EQ(e->cb_size, (uint32_t) b.bytes().size());
    EXPECT_EQ(memcmp(dst, src, sizeof(src)), 0);
}

// ---------------------------------------------------------------------------
// h1311 A4 — one pass as a sequence of per-launch lists (gaudi-scal-tpc-pass)
// ---------------------------------------------------------------------------

namespace {

// tpc index -> a stream-0 qid (the launcher's own mapping)
uint32_t tpc_qid(uint32_t t) { return gaudi2_tpc_qid(t, 0); }

// h1331: the pre-h1331 grouping rule, computed independently in the test: a new
// list whenever the chunk's engine already appears in the list being built.
// Element i is chunk i's list index.
std::vector<uint32_t> old_rule_list_of(const std::vector<uint32_t> & tpc_in) {
    std::vector<uint32_t> list_of(tpc_in.size());
    uint32_t              mask = 0;
    uint32_t              nl   = 0;
    for (size_t i = 0; i < tpc_in.size(); i++) {
        const uint32_t bit = 1u << tpc_in[i];
        if ((mask & bit) != 0) {
            nl++;
            mask = 0;
        }
        list_of[i] = nl;
        mask |= bit;
    }
    return list_of;
}

// list index per chunk -> list index -> chunk indices, for comparing against the
// builder's output.
std::vector<std::vector<uint32_t>> lists_from_list_of(const std::vector<uint32_t> & list_of) {
    std::vector<std::vector<uint32_t>> out;
    for (size_t i = 0; i < list_of.size(); i++) {
        if (out.size() <= list_of[i]) {
            out.resize(list_of[i] + 1);
        }
        out[list_of[i]].push_back((uint32_t) i);
    }
    return out;
}

// The grouping the builder produced, read back from the built static lists. The
// chunks in these tests use cb_va = base + 0x40 * i, so a descriptor's
// addr_offset identifies its chunk.
std::vector<std::vector<uint32_t>> grouping_from_area(const std::vector<uint8_t> & area, uint32_t n_lists) {
    std::vector<std::vector<uint32_t>> out(n_lists);
    for (uint32_t l = 0; l < n_lists; l++) {
        const auto descs = decode_static_list(area.data() + (size_t) l * SCAL_PASS_LIST_PAIR_BYTES +
                                              STATIC_COMPUTE_ECB_LIST_BUFF_SIZE);
        for (const decoded_desc & d : descs) {
            EXPECT_EQ(d.addr_offset % 0x40u, 0u) << "list " << l << " offset " << d.addr_offset;
            out[l].push_back(d.addr_offset / 0x40u);
        }
    }
    return out;
}

}  // namespace

// (a)-(d): the grouping rule and every descriptor field, from the built bytes.
TEST_F(ScalStreamTest, ScalTpcPassGroupsByEngineKeepingArrayOrder) {
    constexpr uint64_t base = 0x10000u;
    // tpc indices 0,5,0,12,5,0,23 -> three lists:
    //   L0 {0,5}   L1 {0,12,5}   L2 {0,23}
    const uint32_t      tpc_in[7] = { 0, 5, 0, 12, 5, 0, 23 };
    scal_pass_chunk     chunks[7];
    for (uint32_t i = 0; i < 7; i++) {
        chunks[i] = { base + 0x40ull * i, 24u, tpc_qid(tpc_in[i]) };
    }
    scal_pass_opts opts{};
    opts.recipe_base_va = base;
    // h1317 Item 31: switch is now the builder default; pin the pre-Item-31
    // bytes explicitly with the pad end (the A/B control).
    opts.list_end = scal_pass_list_end::pad;

    std::vector<uint8_t>        area(16384, 0);
    std::vector<uint8_t>        program(SCAL_PASS_PROGRAM_LIMIT, 0);
    scal_tpc_pass_plan          plan;
    std::string                 err;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks, 7, opts, area.data(), (uint32_t) area.size(), 0x90010000u,
                                                 program.data(), (uint32_t) program.size(), &plan, &err))
        << err;
    ASSERT_EQ(plan.n_lists, 3u);
    ASSERT_EQ(plan.n_descriptors, 7u);
    EXPECT_EQ(plan.area_bytes, 3u * SCAL_PASS_LIST_PAIR_BYTES);
    EXPECT_EQ(plan.program_bytes, SCAL_PASS_UPDATE_BYTES + SCAL_PASS_NOP_BYTES + 3 * SCAL_PASS_DISPATCH_BYTES);
    EXPECT_LE(plan.program_bytes, SCAL_PASS_PROGRAM_LIMIT);

    // the recipe update registers one base at index 0 for the TPC group
    uint32_t w0 = 0, w1 = 0, lo = 0, hi = 0;
    memcpy(&w0, program.data(), 4);
    memcpy(&w1, program.data() + 4, 4);
    memcpy(&lo, program.data() + 8, 4);
    memcpy(&hi, program.data() + 12, 4);
    EXPECT_EQ(w0 & 0x1F, SCHED_CMD_UPDATE_RECIPE_BASE_V2);
    EXPECT_EQ((w0 >> 5) & 0x7, 1u);              // one base
    EXPECT_EQ((w0 >> 16) & 0xF, 0u);             // index = RECIPE_IDX_PATCHING
    EXPECT_EQ(w1 & 0xFF, SCHED_GROUP_TPC_COMPUTE);
    EXPECT_EQ(((uint64_t) lo | ((uint64_t) hi << 32)), base);

    // h1317: EVERY static descriptor's word0 carries the FW nibble 5
    // (ecb::kStaticDescV2Fw) and never the vendored ECB_CMD_STATIC_DESC_V2
    // (= 4), which the card's firmware decodes as SCHED_DMA_V2 and does not
    // fetch. This is the trap that left h1314's pass submitted but never run.
    {
        uint32_t descs_seen = 0;
        for (uint32_t l = 0; l < plan.n_lists; l++) {
            const uint8_t * stat =
                area.data() + (size_t) l * SCAL_PASS_LIST_PAIR_BYTES + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
            uint32_t list_size = 0;
            memcpy(&list_size, stat, 4);
            list_size = (list_size >> 8) & 0xFFFFFF;
            uint32_t off = 4;
            while (off + 8 <= list_size) {
                uint32_t dw0 = 0;
                memcpy(&dw0, stat + off, 4);
                const uint32_t cmd = dw0 & 0xF;
                if (cmd == ECB_CMD_NOP) {
                    off += 4 + 4 * ((dw0 >> 9) & 0x7FFFFFu);
                    continue;
                }
                EXPECT_EQ(cmd, ecb::kStaticDescV2Fw) << "list " << l << " descriptor nibble";
                EXPECT_NE(cmd, ECB_CMD_STATIC_DESC_V2);
                off += 8;
                descs_seen++;
            }
        }
        EXPECT_EQ(descs_seen, plan.n_descriptors);
    }

    // per-engine, per-list bookkeeping; addresses encode chunk index
    std::vector<int> last_chunk_for_tpc(24, -1);
    uint32_t         seen = 0;
    for (uint32_t l = 0; l < plan.n_lists; l++) {
        const auto descs = decode_static_list(area.data() + (size_t) l * SCAL_PASS_LIST_PAIR_BYTES +
                                              STATIC_COMPUTE_ECB_LIST_BUFF_SIZE);
        // (a) one descriptor per engine at most
        uint32_t mask = 0;
        for (const decoded_desc & d : descs) {
            ASSERT_LT(d.cpu_index, 24u);
            const uint32_t bit = 1u << d.cpu_index;
            EXPECT_EQ(mask & bit, 0u) << "list " << l << " repeats engine " << d.cpu_index;
            mask |= bit;
        }
        for (const decoded_desc & d : descs) {
            // the descriptor's offset identifies its chunk (0x40 apart)
            ASSERT_EQ(d.addr_offset % 0x40u, 0u);
            const uint32_t i = d.addr_offset / 0x40u;
            ASSERT_LT(i, 7u);
            // (b) every engine's chunks appear in array order across the lists
            EXPECT_GT((int) i, last_chunk_for_tpc[d.cpu_index])
                << "engine " << d.cpu_index << " chunk " << i << " after " << last_chunk_for_tpc[d.cpu_index];
            last_chunk_for_tpc[d.cpu_index] = (int) i;
            // (c) group-local tpc index, never the global ARC id
            EXPECT_EQ(d.cpu_index, tpc_in[i]);
            EXPECT_NE(d.cpu_index, gaudi2_queue_to_arc_cpu(chunks[i].qid));
            // (d) offset = cb_va - recipe_base
            EXPECT_EQ(d.addr_offset, chunks[i].cb_va - base);
            EXPECT_EQ(d.cb_size, chunks[i].cb_size);
            EXPECT_EQ(d.addr_index, RECIPE_IDX_PATCHING);
            seen++;
        }
    }
    EXPECT_EQ(seen, 7u);
}

// h1319 Item 0: the plan carries the number of DISTINCT TPC engines the pass
// names (popcount of the builder's engine mask), so the per-pass trace line can
// print `engines=<n>`. A one-engine pass reports 1; a multi-engine pass reports
// the count of distinct engines, independent of how the chunks group into lists.
TEST_F(ScalStreamTest, ScalTpcPassEngineCount) {
    constexpr uint64_t base = 0x10000u;

    auto build = [&](const uint32_t * tpc_in, size_t n, scal_tpc_pass_plan * plan) {
        std::vector<scal_pass_chunk> chunks(n);
        for (size_t i = 0; i < n; i++) {
            chunks[i] = { base + 0x40ull * i, 24u, tpc_qid(tpc_in[i]) };
        }
        scal_pass_opts              opts{};
        opts.recipe_base_va = base;
        std::vector<uint8_t>        area(16384, 0);
        std::vector<uint8_t>        program(SCAL_PASS_PROGRAM_LIMIT, 0);
        std::string                 err;
        return ggml::gaudi::scal_tpc_pass_build(chunks.data(), n, opts, area.data(), (uint32_t) area.size(),
                                                0x90010000u, program.data(), (uint32_t) program.size(), plan, &err);
    };

    // one engine, three chunks -> still one distinct engine
    {
        const uint32_t       one[3] = { 4, 4, 4 };
        scal_tpc_pass_plan   plan;
        std::string          err;
        ASSERT_TRUE(build(one, 3, &plan)) << err;
        EXPECT_EQ(plan.n_engines, 1u);
    }

    // several engines {2, 9, 15} over 5 chunks -> three distinct engines
    {
        const uint32_t       multi[5] = { 2, 9, 2, 15, 9 };
        scal_tpc_pass_plan   plan;
        std::string          err;
        ASSERT_TRUE(build(multi, 5, &plan)) << err;
        EXPECT_EQ(plan.n_engines, 3u);
        // and the fan-out is independent of the list grouping
        EXPECT_EQ(plan.n_lists, 2u);  // L0 {2,9}, L1 {2,15,9}
        EXPECT_EQ(plan.n_descriptors, 5u);
    }
}

// h1331 (a): with every chunk flag zero the split rounding is exactly today's
// grouping, compared against the rule recomputed here in the test.
TEST_F(ScalStreamTest, ScalTpcPassSplitZeroFlagsReproducesTodaysGrouping) {
    constexpr uint64_t          base = 0x10000u;
    const std::vector<uint32_t> tpc_in = { 0, 5, 0, 12, 5, 0, 23 };
    std::vector<scal_pass_chunk> chunks(tpc_in.size());
    for (size_t i = 0; i < tpc_in.size(); i++) {
        chunks[i] = { base + 0x40ull * i, 24u, tpc_qid(tpc_in[i]) };  // flags = 0
        EXPECT_EQ(chunks[i].flags, 0u);
    }
    scal_pass_opts opts{};
    opts.recipe_base_va = base;  // split is the default rounding
    EXPECT_EQ((int) opts.rounding, (int) scal_pass_rounding::split);

    std::vector<uint8_t> area(16384, 0);
    std::vector<uint8_t> program(SCAL_PASS_PROGRAM_LIMIT, 0);
    scal_tpc_pass_plan   plan;
    std::string          err;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks.data(), chunks.size(), opts, area.data(),
                                                 (uint32_t) area.size(), 0x90010000u, program.data(),
                                                 (uint32_t) program.size(), &plan, &err)) << err;

    const auto expected = lists_from_list_of(old_rule_list_of(tpc_in));
    ASSERT_EQ(plan.n_lists, expected.size());
    EXPECT_EQ(plan.n_descriptors, (uint32_t) tpc_in.size());
    EXPECT_EQ(grouping_from_area(area, plan.n_lists), expected);
    EXPECT_EQ(plan.n_lists, 3u);  // L0 {0,5}  L1 {0,12,5}  L2 {0,23}
}

// h1331 (b): flags set, split rounding. The flags change nothing: wait chunks
// stay where today's rule puts them (in this array that is their own list) and
// the rest group as today, byte for byte.
TEST_F(ScalStreamTest, ScalTpcPassSplitIgnoresRoundMarks) {
    constexpr uint64_t          base = 0x10000u;
    // two leading waits on distinct engines, then op/pub chunks whose first
    // chunk repeats a wait's engine (so today's rule starts the second list
    // there: the waits end up in a list of their own).
    const std::vector<uint32_t> tpc_in = { 3, 7, 3, 9, 3, 7 };
    const std::vector<uint32_t> flags  = { SCAL_PASS_CHUNK_BEGINS_ROUND, SCAL_PASS_CHUNK_BEGINS_ROUND, 0, 0, 0, 0 };
    std::vector<scal_pass_chunk> chunks(tpc_in.size());
    std::vector<scal_pass_chunk> plain(tpc_in.size());
    for (size_t i = 0; i < tpc_in.size(); i++) {
        chunks[i] = { base + 0x40ull * i, 24u, tpc_qid(tpc_in[i]), flags[i] };
        plain[i]  = { base + 0x40ull * i, 24u, tpc_qid(tpc_in[i]) };  // flags = 0
    }
    scal_pass_opts opts{};
    opts.recipe_base_va = base;

    std::vector<uint8_t> area(16384, 0), area_plain(16384, 0);
    std::vector<uint8_t> program(SCAL_PASS_PROGRAM_LIMIT, 0);
    scal_tpc_pass_plan   plan, plan_plain;
    std::string          err;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks.data(), chunks.size(), opts, area.data(),
                                                 (uint32_t) area.size(), 0x90010000u, program.data(),
                                                 (uint32_t) program.size(), &plan, &err)) << err;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(plain.data(), plain.size(), opts, area_plain.data(),
                                                 (uint32_t) area_plain.size(), 0x90010000u, program.data(),
                                                 (uint32_t) program.size(), &plan_plain, &err)) << err;

    // the default path's bytes are unchanged by the flags
    EXPECT_EQ(area, area_plain);
    EXPECT_EQ(plan.n_lists, plan_plain.n_lists);

    // and today's rule is what the test computes: L0 {0,1}  L1 {2,3}  L2 {4,5}
    const auto expected = lists_from_list_of(old_rule_list_of(tpc_in));
    EXPECT_EQ(grouping_from_area(area, plan.n_lists), expected);
    ASSERT_EQ(plan.n_lists, 3u);
    // the waits are in their own list; no wait shares a list with a non-wait
    const auto grouping = grouping_from_area(area, plan.n_lists);
    for (uint32_t l = 0; l < grouping.size(); l++) {
        bool has_wait = false, has_plain = false;
        for (uint32_t i : grouping[l]) {
            ((flags[i] & SCAL_PASS_CHUNK_BEGINS_ROUND) != 0 ? has_wait : has_plain) = true;
        }
        EXPECT_FALSE(has_wait && has_plain) << "list " << l << " mixes a wait with a non-wait";
    }
    EXPECT_EQ(grouping[0], (std::vector<uint32_t>{ 0, 1 }));  // both waits, nothing else
}

// h1331 (c): the one-op-carrier shape. The waits lead the array, so the
// segment-wise merge gives them one list and the chunks after them one merged
// list (engine repeats allowed, array order), cut at the list's 30-descriptor
// budget. An engine's descriptors are never out of array order.
TEST_F(ScalStreamTest, ScalTpcPassMergePutsWaitsFirstAndCutsAtTheDescriptorBudget) {
    constexpr uint64_t base = 0x10000u;
    // two leading waits on distinct engines (one wait list) + 35 non-wait
    // chunks cycling 17 engines (so repeats are everywhere).
    std::vector<uint32_t>        tpc_in;
    std::vector<scal_pass_chunk> chunks;
    tpc_in.push_back(3);
    tpc_in.push_back(7);
    for (uint32_t i = 0; i < 35; i++) {
        tpc_in.push_back(i % 17u);
    }
    const size_t n = tpc_in.size();
    for (size_t i = 0; i < n; i++) {
        const uint32_t fl = i < 2 ? SCAL_PASS_CHUNK_BEGINS_ROUND : 0u;
        chunks.push_back({ base + 0x40ull * i, 24u, tpc_qid(tpc_in[i]), fl });
    }

    scal_pass_opts opts{};
    opts.recipe_base_va = base;
    opts.rounding       = scal_pass_rounding::merge;

    std::vector<uint8_t> area(16384, 0);
    std::vector<uint8_t> program(SCAL_PASS_PROGRAM_LIMIT, 0);
    scal_tpc_pass_plan   plan;
    std::string          err;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks.data(), n, opts, area.data(), (uint32_t) area.size(),
                                                 0x90010000u, program.data(), (uint32_t) program.size(), &plan,
                                                 &err)) << err;

    // waits: one list {0,1}; every non-wait: 30 descriptors, then 5 -> L1, L2.
    ASSERT_EQ(plan.n_lists, 3u);
    EXPECT_EQ(plan.n_descriptors, (uint32_t) n);
    const auto grouping = grouping_from_area(area, plan.n_lists);
    ASSERT_EQ(grouping.size(), 3u);
    EXPECT_EQ(grouping[0], (std::vector<uint32_t>{ 0, 1 }));
    std::vector<uint32_t> want1, want2;
    for (uint32_t i = 2; i < 2 + 30; i++) {
        want1.push_back(i);
    }
    for (uint32_t i = 2 + 30; i < (uint32_t) n; i++) {
        want2.push_back(i);
    }
    EXPECT_EQ(grouping[1], want1);  // exactly the 30-descriptor budget, array order
    EXPECT_EQ(grouping[2], want2);  // the remainder, array order

    // No list mixes a wait with a non-wait, and per-engine order is the array
    // order (the merge's safety property).
    std::vector<int> last_chunk_for_tpc(24, -1);
    for (uint32_t l = 0; l < grouping.size(); l++) {
        bool has_wait = false, has_plain = false;
        ASSERT_LE(grouping[l].size(), (size_t) ecb::MAX_STATIC_DESCS_2CHUNK) << "list " << l;
        for (uint32_t i : grouping[l]) {
            const bool is_wait = (chunks[i].flags & SCAL_PASS_CHUNK_BEGINS_ROUND) != 0;
            (is_wait ? has_wait : has_plain) = true;
            EXPECT_GT((int) i, last_chunk_for_tpc[tpc_in[i]])
                << "engine " << tpc_in[i] << " chunk " << i << " after " << last_chunk_for_tpc[tpc_in[i]];
            last_chunk_for_tpc[tpc_in[i]] = (int) i;
        }
        EXPECT_FALSE(has_wait && has_plain) << "list " << l << " mixes a wait with a non-wait";
    }

    // A pass with no waits merges every chunk into one list.
    scal_pass_opts plain_opts = opts;
    for (scal_pass_chunk & c : chunks) {
        c.flags = 0;
    }
    scal_tpc_pass_plan plain_plan;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks.data(), 3, plain_opts, area.data(), (uint32_t) area.size(),
                                                 0x90010000u, program.data(), (uint32_t) program.size(), &plain_plan,
                                                 &err)) << err;
    EXPECT_EQ(plain_plan.n_lists, 1u);
    EXPECT_EQ(plain_plan.n_descriptors, 3u);
}

// h1331 (c2): the product carrier's shape. Its wait chunks sit BETWEEN ops, not
// at the front, so the merge is segment-wise: each wait opens its own list, the
// chunks after it up to the next wait merge into one list, and no chunk is
// MOVED (the lists concatenated in order are 0..n-1). Split on the same array
// is today's rule and differs.
TEST_F(ScalStreamTest, ScalTpcPassMergeKeepsInterleavedWaitsInPlace) {
    constexpr uint64_t base = 0x10000u;
    // op(e0), op(e5), WAIT(e9), op(e9), op(e5), WAIT(e7), op(e7), closer(e0)
    const std::vector<uint32_t> tpc_in = { 0, 5, 9, 9, 5, 7, 7, 0 };
    const std::vector<uint32_t> flags  = { 0, 0, SCAL_PASS_CHUNK_BEGINS_ROUND, 0, 0,
                                           SCAL_PASS_CHUNK_BEGINS_ROUND, 0, 0 };
    std::vector<scal_pass_chunk> chunks(tpc_in.size());
    for (size_t i = 0; i < tpc_in.size(); i++) {
        chunks[i] = { base + 0x40ull * i, 24u, tpc_qid(tpc_in[i]), flags[i] };
    }

    scal_pass_opts opts{};
    opts.recipe_base_va = base;
    opts.rounding       = scal_pass_rounding::merge;

    std::vector<uint8_t> area(16384, 0);
    std::vector<uint8_t> program(SCAL_PASS_PROGRAM_LIMIT, 0);
    scal_tpc_pass_plan   plan;
    std::string          err;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks.data(), chunks.size(), opts, area.data(),
                                                 (uint32_t) area.size(), 0x90010000u, program.data(),
                                                 (uint32_t) program.size(), &plan, &err)) << err;

    // [op op] [wait] [op op] [wait] [op closer]
    ASSERT_EQ(plan.n_lists, 5u);
    const auto grouping = grouping_from_area(area, plan.n_lists);
    ASSERT_EQ(grouping.size(), 5u);
    EXPECT_EQ(grouping[0], (std::vector<uint32_t>{ 0, 1 }));
    EXPECT_EQ(grouping[1], (std::vector<uint32_t>{ 2 }));
    EXPECT_EQ(grouping[2], (std::vector<uint32_t>{ 3, 4 }));
    EXPECT_EQ(grouping[3], (std::vector<uint32_t>{ 5 }));
    EXPECT_EQ(grouping[4], (std::vector<uint32_t>{ 6, 7 }));

    // no chunk is moved: the lists concatenated in order are 0..n-1
    std::vector<uint32_t> flat, want;
    for (const auto & l : grouping) {
        flat.insert(flat.end(), l.begin(), l.end());
    }
    for (uint32_t i = 0; i < (uint32_t) tpc_in.size(); i++) {
        want.push_back(i);
    }
    EXPECT_EQ(flat, want);

    // no list mixes a wait with a non-wait; per-engine order is the array order
    std::vector<int> last_chunk_for_tpc(24, -1);
    for (uint32_t l = 0; l < grouping.size(); l++) {
        bool has_wait = false, has_plain = false;
        for (uint32_t i : grouping[l]) {
            ((flags[i] & SCAL_PASS_CHUNK_BEGINS_ROUND) != 0 ? has_wait : has_plain) = true;
            EXPECT_GT((int) i, last_chunk_for_tpc[tpc_in[i]])
                << "engine " << tpc_in[i] << " chunk " << i << " after " << last_chunk_for_tpc[tpc_in[i]];
            last_chunk_for_tpc[tpc_in[i]] = (int) i;
        }
        EXPECT_FALSE(has_wait && has_plain) << "list " << l << " mixes a wait with a non-wait";
    }

    // split on the same array is today's rule and differs: {0,1,2} {3,4,5} {6,7}
    scal_pass_opts split_opts = opts;
    split_opts.rounding       = scal_pass_rounding::split;
    std::vector<uint8_t> split_area(16384, 0);
    scal_tpc_pass_plan   split_plan;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks.data(), chunks.size(), split_opts, split_area.data(),
                                                 (uint32_t) split_area.size(), 0x90010000u, program.data(),
                                                 (uint32_t) program.size(), &split_plan, &err)) << err;
    const auto split_grouping = grouping_from_area(split_area, split_plan.n_lists);
    EXPECT_EQ(split_grouping, lists_from_list_of(old_rule_list_of(tpc_in)));
    EXPECT_NE(split_grouping, grouping);
}

// h1331 (d): GGML_GAUDI_SCAL_PASS_ROUNDING's parse, through the test-scope
// env_writer (the knob class reads once per process and the writer re-reads it).
TEST_F(ScalStreamTest, ScalTpcPassRoundingKnob) {
    using ggml::gaudi::scal_pass_knobs;
    env_writer::unsetenv("GGML_GAUDI_SCAL_PASS_ROUNDING");
    EXPECT_EQ((int) scal_pass_knobs::instance().rounding(), (int) scal_pass_rounding::split);

    env_writer::setenv("GGML_GAUDI_SCAL_PASS_ROUNDING", "merge", 1);
    EXPECT_EQ((int) scal_pass_knobs::instance().rounding(), (int) scal_pass_rounding::merge);

    for (const char * v : { "split", "0", "" }) {
        env_writer::setenv("GGML_GAUDI_SCAL_PASS_ROUNDING", v, 1);
        EXPECT_EQ((int) scal_pass_knobs::instance().rounding(), (int) scal_pass_rounding::split) << "value '" << v << "'";
    }
    // anything else is split (with a named warning)
    env_writer::setenv("GGML_GAUDI_SCAL_PASS_ROUNDING", "round", 1);
    EXPECT_EQ((int) scal_pass_knobs::instance().rounding(), (int) scal_pass_rounding::split);
    env_writer::unsetenv("GGML_GAUDI_SCAL_PASS_ROUNDING");

    // the name table
    EXPECT_STREQ(scal_pass_rounding_name(scal_pass_rounding::split), "split");
    EXPECT_STREQ(scal_pass_rounding_name(scal_pass_rounding::merge), "merge");
}


// h1317 Item 29: the two program-shape knobs. `cpu_all` names a ONE-engine
// pass's descriptors CPU_INDEX_ALL (0xFE) and is refused for a multi-engine
// pass (descriptors keep their group-local tags); `list_end=switch` ends each
// static list with Synapse's switch_cq NOP while the descriptors and the
// scheduler program are unchanged. Item 31 made switch the DEFAULT; the pins
// here use the pad end explicitly (the A/B control), and
// ScalTpcPassListEndDefaultsToSwitch pins the default end.
TEST_F(ScalStreamTest, ScalTpcPassCpuAllAndSwitchEnd) {
    constexpr uint64_t base = 0x10000u;
    const uint32_t     one_engine[3] = { 7, 7, 7 };
    scal_pass_chunk    chunks[3];
    for (uint32_t i = 0; i < 3; i++) {
        chunks[i] = { base + 0x40ull * i, 24u, tpc_qid(one_engine[i]) };
    }
    std::vector<uint8_t> area(16384, 0);
    std::vector<uint8_t> program(SCAL_PASS_PROGRAM_LIMIT, 0);
    scal_tpc_pass_plan   plan;
    std::string          err;

    // (1) one-partition pass + cpu_all: every descriptor is CPU_INDEX_ALL.
    scal_pass_opts opts{};
    opts.recipe_base_va = base;
    opts.cpu_all        = true;
    opts.list_end       = scal_pass_list_end::pad;  // Item 31: pin the control bytes
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks, 3, opts, area.data(), (uint32_t) area.size(),
                                                 0x90010000u, program.data(), (uint32_t) program.size(), &plan, &err))
        << err;
    ASSERT_EQ(plan.n_lists, 3u);
    for (uint32_t l = 0; l < plan.n_lists; l++) {
        const auto descs = decode_static_list(area.data() + (size_t) l * SCAL_PASS_LIST_PAIR_BYTES +
                                              STATIC_COMPUTE_ECB_LIST_BUFF_SIZE);
        ASSERT_EQ(descs.size(), 1u);
        EXPECT_EQ(descs[0].cpu_index, 0xFEu) << "list " << l;
        EXPECT_EQ(descs[0].addr_offset, chunks[l].cb_va - base);
    }

    // (2) the guard: a multi-engine pass keeps its per-engine tags.
    const uint32_t    multi_eng[3] = { 0, 5, 12 };
    scal_pass_chunk   multi[3];
    for (uint32_t i = 0; i < 3; i++) {
        multi[i] = { base + 0x40ull * i, 24u, tpc_qid(multi_eng[i]) };
    }
    scal_tpc_pass_plan multi_plan;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(multi, 3, opts, area.data(), (uint32_t) area.size(), 0x90010000u,
                                                 program.data(), (uint32_t) program.size(), &multi_plan, &err))
        << err;
    ASSERT_EQ(multi_plan.n_lists, 1u);  // three distinct engines -> one list
    {
        const auto descs = decode_static_list(area.data() + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE);
        ASSERT_EQ(descs.size(), 3u);
        for (uint32_t i = 0; i < 3; i++) {
            EXPECT_EQ(descs[i].cpu_index, multi_eng[i]) << "descriptor " << i;
        }
    }

    // (3) list_end=switch changes only the list's tail NOP: the scheduler
    // program is byte-identical to the pad build and each list ends with a
    // switch_cq NOP (bit 8) right after its last descriptor.
    scal_pass_opts pad_opts = opts;
    pad_opts.cpu_all        = false;
    std::vector<uint8_t> pad_area(16384, 0), switch_area(16384, 0);
    std::vector<uint8_t> pad_prog(SCAL_PASS_PROGRAM_LIMIT, 0), switch_prog(SCAL_PASS_PROGRAM_LIMIT, 0);
    scal_tpc_pass_plan pad_plan, switch_plan;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks, 3, pad_opts, pad_area.data(), (uint32_t) pad_area.size(),
                                                 0x90010000u, pad_prog.data(), (uint32_t) pad_prog.size(),
                                                 &pad_plan, &err)) << err;
    scal_pass_opts switch_opts = pad_opts;
    switch_opts.list_end       = scal_pass_list_end::switch_cq;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks, 3, switch_opts, switch_area.data(),
                                                 (uint32_t) switch_area.size(), 0x90010000u, switch_prog.data(),
                                                 (uint32_t) switch_prog.size(), &switch_plan, &err)) << err;
    EXPECT_EQ(pad_plan.program_bytes, switch_plan.program_bytes);
    EXPECT_EQ(pad_prog, switch_prog);
    EXPECT_NE(pad_area, switch_area);
    for (uint32_t l = 0; l < switch_plan.n_lists; l++) {
        const uint8_t * pad_stat = pad_area.data() + (size_t) l * SCAL_PASS_LIST_PAIR_BYTES +
                                   STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
        const uint8_t * switch_stat = switch_area.data() + (size_t) l * SCAL_PASS_LIST_PAIR_BYTES +
                                      STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
        // one descriptor -> the trailing NOP is at offset 12
        uint32_t pad_nop = 0, switch_nop = 0;
        memcpy(&pad_nop, pad_stat + 12, sizeof(pad_nop));
        memcpy(&switch_nop, switch_stat + 12, sizeof(switch_nop));
        EXPECT_EQ(pad_nop & (1u << 8), 0u) << "list " << l;
        EXPECT_NE(switch_nop & (1u << 8), 0u) << "list " << l;
        EXPECT_EQ(decode_static_list(pad_stat).size(), decode_static_list(switch_stat).size());
    }
}

// h1317 Item 31: the default end is Synapse's switch-CQ NOP. The pure builder's
// default opts produce it, and the env read (GGML_GAUDI_SCAL_PASS_LIST_END)
// yields switch for unset/empty/switch and pad for pad, with any other value
// falling back to switch. Every pin above that needed the pre-Item-31 bytes
// passes list_end = pad explicitly; this test pins the new default on both the
// pure build and the real submit path.
TEST_F(ScalStreamTest, ScalTpcPassListEndDefaultsToSwitch) {
    // (a) the builder's default opts and the name table.
    scal_pass_opts defaults{};
    EXPECT_EQ((int) defaults.list_end, (int) scal_pass_list_end::switch_cq);
    EXPECT_STREQ(scal_pass_list_end_name(defaults.list_end), "switch");
    EXPECT_STREQ(scal_pass_list_end_name(scal_pass_list_end::pad), "pad");

    // (b) the pure builder: default opts -> switch end on every list; the same
    // chunks with explicit pad differ ONLY in the tail NOP; an explicit switch
    // matches the default byte for byte.
    constexpr uint64_t base = 0x10000u;
    const uint32_t     tpc_in[3] = { 0, 5, 12 };  // distinct engines -> ONE list (a list starts on a repeat)
    scal_pass_chunk    chunks[3];
    for (uint32_t i = 0; i < 3; i++) {
        chunks[i] = { base + 0x40ull * i, 24u, tpc_qid(tpc_in[i]) };
    }
    std::vector<uint8_t> def_area(16384, 0), pad_area(16384, 0), sw_area(16384, 0);
    std::vector<uint8_t> program(SCAL_PASS_PROGRAM_LIMIT, 0);
    scal_tpc_pass_plan   plan;
    std::string          err;

    scal_pass_opts def_opts{};
    def_opts.recipe_base_va = base;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks, 3, def_opts, def_area.data(),
                                                 (uint32_t) def_area.size(), 0x90010000u, program.data(),
                                                 (uint32_t) program.size(), &plan, &err)) << err;
    EXPECT_EQ((int) plan.list_end, (int) scal_pass_list_end::switch_cq);

    scal_pass_opts pad_opts = def_opts;
    pad_opts.list_end       = scal_pass_list_end::pad;
    scal_tpc_pass_plan pad_plan;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks, 3, pad_opts, pad_area.data(),
                                                 (uint32_t) pad_area.size(), 0x90010000u, program.data(),
                                                 (uint32_t) program.size(), &pad_plan, &err)) << err;
    EXPECT_EQ((int) pad_plan.list_end, (int) scal_pass_list_end::pad);

    scal_pass_opts sw_opts = def_opts;
    sw_opts.list_end       = scal_pass_list_end::switch_cq;
    scal_tpc_pass_plan sw_plan;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks, 3, sw_opts, sw_area.data(),
                                                 (uint32_t) sw_area.size(), 0x90010000u, program.data(),
                                                 (uint32_t) program.size(), &sw_plan, &err)) << err;

    ASSERT_EQ(plan.n_lists, 1u);
    ASSERT_EQ(plan.n_descriptors, 3u);
    EXPECT_EQ(def_area, sw_area);   // the default IS the switch end
    EXPECT_NE(def_area, pad_area);  // pad differs
    for (uint32_t l = 0; l < plan.n_lists; l++) {
        const uint8_t * def_stat = def_area.data() + (size_t) l * SCAL_PASS_LIST_PAIR_BYTES +
                                   STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
        const uint8_t * pad_stat = pad_area.data() + (size_t) l * SCAL_PASS_LIST_PAIR_BYTES +
                                   STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
        const uint32_t n_desc = 3u;  // all three chunks share the one list
        const uint32_t tail   = 4u + 8u * n_desc;
        uint32_t       def_nop = 0, pad_nop = 0;
        memcpy(&def_nop, def_stat + tail, sizeof(def_nop));
        memcpy(&pad_nop, pad_stat + tail, sizeof(pad_nop));
        EXPECT_NE(def_nop & (1u << 8), 0u) << "default list " << l << " must end switch";
        EXPECT_EQ(pad_nop & (1u << 8), 0u) << "pad list " << l << " must not end switch";
    }

    // (c) the env read, through the real submit path: unset / empty / "switch"
    // -> the switch end; "pad" -> the pad end; an unknown value -> a named
    // warning and the switch end. The one-list ECB area is read back from the
    // stream after each submit.
    uint8_t  src[16] = {};
    uint8_t  dst[16] = {};
    uint64_t cb_handle = 0;
    ASSERT_EQ(hlthunk_request_command_buffer(fd, 64, &cb_handle), 0);
    uint64_t cb_va = 0;
    ASSERT_EQ(hlthunk_get_mapped_cb_device_va_by_handle(fd, cb_handle, &cb_va), 0);
    cb::builder b;
    b.lin_dma((uint64_t) (uintptr_t) src, (uint64_t) (uintptr_t) dst, sizeof(src));
    memcpy((void *) (uintptr_t) cb_handle, b.bytes().data(), b.bytes().size());
    scal_pass_chunk one = { cb_va, (uint32_t) b.bytes().size(), tpc_qid(0) };
    scal_pass_opts  sub_opts{};
    sub_opts.recipe_base_va = cb_va;
    sub_opts.expected_delta = 0;  // submit, do not wait on the stub's unmodelled READBLOCK
    sub_opts.timeout_us     = 1000;
    sub_opts.list_home      = scal_pass_list_home::ecb_area;  // no operand shim on the stub

    auto submit_end = [&](const char * value) -> scal_pass_list_end {
        if (value == nullptr) {
            env_writer::unsetenv("GGML_GAUDI_SCAL_PASS_LIST_END");
        } else {
            env_writer::setenv("GGML_GAUDI_SCAL_PASS_LIST_END", value, 1);
        }
        ggml::gaudi::scal_pass_knobs::instance().reset();
        scal_tpc_pass_plan p;
        std::string        e;
        EXPECT_TRUE(ggml::gaudi::scal_tpc_pass_submit(fd, &one, 1, sub_opts, &e, &p)) << e;
        scal_stream * ss = scal_stream::acquire(fd);
        EXPECT_NE(ss, nullptr);
        uint32_t tail_nop = 0;
        memcpy(&tail_nop, ss->ecb_area() + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE + 12, sizeof(tail_nop));
        EXPECT_EQ((int) p.list_end, (tail_nop & (1u << 8)) != 0 ? (int) scal_pass_list_end::switch_cq
                                                                : (int) scal_pass_list_end::pad);
        return p.list_end;
    };

    EXPECT_EQ((int) submit_end(nullptr), (int) scal_pass_list_end::switch_cq);   // unset
    EXPECT_EQ((int) submit_end(""), (int) scal_pass_list_end::switch_cq);        // empty
    EXPECT_EQ((int) submit_end("switch"), (int) scal_pass_list_end::switch_cq);  // explicit
    EXPECT_EQ((int) submit_end("pad"), (int) scal_pass_list_end::pad);           // control
    EXPECT_EQ((int) submit_end("bogus"), (int) scal_pass_list_end::switch_cq);   // warn + default
    env_writer::unsetenv("GGML_GAUDI_SCAL_PASS_LIST_END");
}

// (e) the one-chunk program limit: 14 dispatches fit, 40 are refused by name
// and the full submit path makes no submission for the refused pass. This is
// the split-OFF control (h1317 Item 38): the pre-Item-38 single program and its
// refusal, byte for byte. With split on (the default) the 40-list pass is
// scheduled as several programs instead — ScalTpcPassSplitFortyOneEngine.
TEST_F(ScalStreamTest, ScalTpcPassProgramFitsOneChunkAndRefusesForty) {
    constexpr uint64_t base = 0x10000u;
    scal_pass_chunk    chunks[64];
    for (uint32_t i = 0; i < 64; i++) {
        chunks[i] = { base + 0x40ull * i, 24u, tpc_qid(0) };  // same engine -> one list per chunk
    }
    scal_pass_opts opts{};
    opts.recipe_base_va = base;
    opts.split          = false;  // Item 38: pin the pre-split single program
    // h1317: the stub has no scal operand shim, so the submit path is driven
    // through its explicit pre-h1317 ECB-area control. The refusal below is the
    // builder's, before any home is touched.
    opts.list_home = scal_pass_list_home::ecb_area;

    std::vector<uint8_t> area(65536, 0);
    std::vector<uint8_t> program(SCAL_PASS_PROGRAM_LIMIT, 0);
    scal_tpc_pass_plan   plan;
    std::string          err;

    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks, 14, opts, area.data(), (uint32_t) area.size(),
                                                 0x90010000u, program.data(), (uint32_t) program.size(), &plan, &err))
        << err;
    EXPECT_EQ(plan.n_lists, 14u);
    EXPECT_EQ(plan.program_bytes, 24u + 12u * 14u);  // 192 B
    EXPECT_LE(plan.program_bytes, SCAL_PASS_PROGRAM_LIMIT);
    EXPECT_EQ(SCAL_PASS_MAX_DISPATCHES, 19u);

    // 40 launches -> 504 B: the builder refuses by name and writes nothing
    std::fill(area.begin(), area.end(), 0xA5);
    std::fill(program.begin(), program.end(), 0xA5);
    EXPECT_FALSE(ggml::gaudi::scal_tpc_pass_build(chunks, 40, opts, area.data(), (uint32_t) area.size(),
                                                  0x90010000u, program.data(), (uint32_t) program.size(), nullptr,
                                                  &err));
    EXPECT_NE(err.find("exceeds one"), std::string::npos) << err;
    EXPECT_NE(err.find("256"), std::string::npos) << err;
    EXPECT_EQ(area[0], 0xA5u);     // no list written
    EXPECT_EQ(program[0], 0xA5u);  // no program written

    // and through the real submit path: refused before any ring or submit. The
    // submit reads the split knob once per process (the struct field is
    // overridden), so set it OFF explicitly and reset the cached value.
    env_writer::setenv("GGML_GAUDI_SCAL_PASS_SPLIT", "0", 1);
    ggml::gaudi::scal_pass_knobs::instance().reset();
    EXPECT_FALSE(ggml::gaudi::scal_tpc_pass_submit(fd, chunks, 40, opts, &err));
    env_writer::unsetenv("GGML_GAUDI_SCAL_PASS_SPLIT");
    ggml::gaudi::scal_pass_knobs::instance().reset();
    EXPECT_NE(err.find("exceeds one"), std::string::npos) << err;
    EXPECT_EQ(api.scal_pi(fd, CCB_DEFAULT_STREAM_ID), 0u);
    EXPECT_EQ(api.count(), 0u);
}

// (e2) h1317 Item 38: split on. 40 one-engine chunks form 40 lists (a repeated
// engine starts a new list); the barrier-less 256-B window holds 19, so they are
// scheduled as THREE programs of 19, 19 and 2. The lists themselves are untouched
// (list l stays at l*SCAL_PASS_LIST_PAIR_BYTES) and every dispatch packet points
// at its own list's dynamic core address.
TEST_F(ScalStreamTest, ScalTpcPassSplitFortyOneEngine) {
    constexpr uint64_t base  = 0x10000u;
    constexpr uint32_t n     = 40;
    constexpr uint32_t core0 = 0x90010000u;
    scal_pass_chunk    chunks[n];
    for (uint32_t i = 0; i < n; i++) {
        chunks[i] = { base + 0x40ull * i, 24u, tpc_qid(0) };  // one engine -> one list per chunk
    }
    scal_pass_opts opts{};
    opts.recipe_base_va = base;
    opts.split          = true;  // (the struct default too)
    opts.list_end       = scal_pass_list_end::switch_cq;

    std::vector<uint8_t> area(SCAL_PASS_DEFAULT_AREA, 0);
    std::vector<uint8_t> program(SCAL_PASS_MAX_PROGRAM_STAGE, 0);
    scal_tpc_pass_plan   plan;
    std::string          err;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks, n, opts, area.data(), (uint32_t) area.size(), core0,
                                                 program.data(), (uint32_t) program.size(), &plan, &err))
        << err;

    ASSERT_EQ(plan.n_lists, n);
    ASSERT_EQ(plan.n_programs, 3u);
    EXPECT_EQ(plan.program_dispatches[0], 19u);
    EXPECT_EQ(plan.program_dispatches[1], 19u);
    EXPECT_EQ(plan.program_dispatches[2], 2u);
    EXPECT_EQ(plan.program_size[0], 24u + 19u * 12u);  // 252
    EXPECT_EQ(plan.program_size[1], 24u + 19u * 12u);
    EXPECT_EQ(plan.program_size[2], 24u + 2u * 12u);   // 48
    EXPECT_EQ(plan.program_bytes, 252u + 252u + 48u);  // the SUM across programs
    EXPECT_EQ(plan.max_program_bytes, 252u);
    EXPECT_EQ(plan.area_bytes, n * SCAL_PASS_LIST_PAIR_BYTES);
    EXPECT_EQ(plan.program_offset[0], 0u);
    EXPECT_EQ(plan.program_offset[1], plan.program_size[0]);
    EXPECT_EQ(plan.program_offset[2], plan.program_size[0] + plan.program_size[1]);
    for (uint32_t p = 0; p < plan.n_programs; p++) {
        EXPECT_LE(plan.program_size[p], SCAL_PASS_PROGRAM_LIMIT) << "program " << p;
    }

    // Every dispatch packet points at ITS list's dynamic core address. The
    // barrier-less layout is header (24 B) + one 12-B dispatch per list.
    uint32_t l = 0;
    for (uint32_t p = 0; p < plan.n_programs; p++) {
        const uint8_t * pp = program.data() + plan.program_offset[p];
        uint32_t        w0 = 0;
        memcpy(&w0, pp, sizeof(w0));
        EXPECT_EQ(w0 & 0x1F, SCHED_CMD_UPDATE_RECIPE_BASE_V2) << "program " << p;
        for (uint32_t k = 0; k < plan.program_dispatches[p]; k++, l++) {
            uint32_t     dw0 = 0, dw1 = 0, dw2 = 0;
            const size_t off = 24u + 12u * (size_t) k;
            memcpy(&dw0, pp + off, 4);
            memcpy(&dw1, pp + off + 4, 4);
            memcpy(&dw2, pp + off + 8, 4);
            EXPECT_EQ(dw0 & 0x1F, SCHED_CMD_DISPATCH_COMPUTE_ECB_LIST_V3 & 0x1F)
                << "program " << p << " list " << l;
            EXPECT_EQ(dw1, sched_dispatch_ecb_list_word1(STATIC_COMPUTE_ECB_LIST_BUFF_SIZE, 0));
            const uint32_t dyn_core = core0 + l * SCAL_PASS_LIST_PAIR_BYTES;
            EXPECT_EQ(dw2, sched_dispatch_ecb_list_word2_hi24(dyn_core)) << "program " << p << " list " << l;
            EXPECT_EQ(dw2, dyn_core);  // 256-aligned -> the high-24 form carries the address
        }
    }
    EXPECT_EQ(l, n);

    // The list area is exactly what the single-program (split-off) builder
    // produces for the same chunks: the first 19 fit one program, and every
    // remaining list is compared against a one-chunk reference (the list bytes
    // depend only on the chunk, not on its list index).
    {
        std::vector<uint8_t> ref_area(SCAL_PASS_MAX_DISPATCHES * SCAL_PASS_LIST_PAIR_BYTES, 0);
        std::vector<uint8_t> ref_prog(SCAL_PASS_PROGRAM_LIMIT, 0);
        scal_pass_opts       ref_opts = opts;
        ref_opts.split                = false;
        scal_tpc_pass_plan ref_plan;
        ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks, SCAL_PASS_MAX_DISPATCHES, ref_opts, ref_area.data(),
                                                     (uint32_t) ref_area.size(), core0, ref_prog.data(),
                                                     (uint32_t) ref_prog.size(), &ref_plan, &err))
            << err;
        ASSERT_EQ(ref_plan.n_programs, 1u);
        EXPECT_EQ(memcmp(area.data(), ref_area.data(), (size_t) SCAL_PASS_MAX_DISPATCHES * SCAL_PASS_LIST_PAIR_BYTES), 0);
    }
    for (uint32_t i = SCAL_PASS_MAX_DISPATCHES; i < n; i++) {
        std::vector<uint8_t> ref_area(SCAL_PASS_LIST_PAIR_BYTES, 0);
        std::vector<uint8_t> ref_prog(SCAL_PASS_PROGRAM_LIMIT, 0);
        scal_pass_opts       ref_opts = opts;
        ref_opts.split                = false;
        scal_tpc_pass_plan ref_plan;
        ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(&chunks[i], 1, ref_opts, ref_area.data(),
                                                     (uint32_t) ref_area.size(), core0, ref_prog.data(),
                                                     (uint32_t) ref_prog.size(), &ref_plan, &err))
            << err;
        EXPECT_EQ(memcmp(area.data() + (size_t) i * SCAL_PASS_LIST_PAIR_BYTES, ref_area.data(),
                         SCAL_PASS_LIST_PAIR_BYTES), 0) << "list " << i;
    }
}

// (e3) the same 40 one-engine chunks with the barrier bracket on. Each list
// then costs 32 B (alloc 12 + dispatch 12 + dispatch barrier 8), so the window
// holds 7 and the pass is 6 programs of 7,7,7,7,7 and 5dispatches, each <= 256 B.
TEST_F(ScalStreamTest, ScalTpcPassSplitFortyOneEngineBracketed) {
    constexpr uint64_t base  = 0x10000u;
    constexpr uint32_t n     = 40;
    constexpr uint32_t core0 = 0x90010000u;
    scal_pass_chunk    chunks[n];
    for (uint32_t i = 0; i < n; i++) {
        chunks[i] = { base + 0x40ull * i, 24u, tpc_qid(0) };
    }
    scal_pass_opts opts{};
    opts.recipe_base_va  = base;
    opts.split           = true;
    opts.barrier_bracket = true;
    opts.list_end        = scal_pass_list_end::switch_cq;

    std::vector<uint8_t> area(SCAL_PASS_DEFAULT_AREA, 0);
    std::vector<uint8_t> program(SCAL_PASS_MAX_PROGRAM_STAGE, 0);
    scal_tpc_pass_plan   plan;
    std::string          err;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks, n, opts, area.data(), (uint32_t) area.size(), core0,
                                                 program.data(), (uint32_t) program.size(), &plan, &err))
        << err;

    ASSERT_EQ(plan.n_lists, n);
    ASSERT_EQ(plan.n_programs, 6u);  // ceil(40 / 7)
    const uint32_t expect_disp[6] = { 7, 7, 7, 7, 7, 5 };
    uint32_t       l              = 0;
    for (uint32_t p = 0; p < plan.n_programs; p++) {
        EXPECT_EQ(plan.program_dispatches[p], expect_disp[p]) << "program " << p;
        const uint32_t expect_bytes = 24u + expect_disp[p] * 32u;
        EXPECT_EQ(plan.program_size[p], expect_bytes) << "program " << p;
        EXPECT_LE(plan.program_size[p], SCAL_PASS_PROGRAM_LIMIT) << "program " << p;
        // bracket layout: header(24) + [alloc 12 + dispatch 12 + barrier 8] per list
        const uint8_t * pp = program.data() + plan.program_offset[p];
        EXPECT_LE(24u + 32u * plan.program_dispatches[p], plan.program_size[p]);
        for (uint32_t k = 0; k < plan.program_dispatches[p]; k++, l++) {
            uint32_t     dw0 = 0, dw2 = 0;
            const size_t doff = 24u + 32u * (size_t) k + 12u;  // after the alloc barrier
            memcpy(&dw0, pp + doff, 4);
            memcpy(&dw2, pp + doff + 8, 4);
            EXPECT_EQ(dw0 & 0x1F, SCHED_CMD_DISPATCH_COMPUTE_ECB_LIST_V3 & 0x1F)
                << "program " << p << " list " << l;
            const uint32_t dyn_core = core0 + l * SCAL_PASS_LIST_PAIR_BYTES;
            EXPECT_EQ(dw2, sched_dispatch_ecb_list_word2_hi24(dyn_core)) << "program " << p << " list " << l;
        }
    }
    EXPECT_EQ(l, n);
    EXPECT_EQ(plan.max_program_bytes, 24u + 7u * 32u);  // 248
}

// (e4) h1317 Item 38: the split knob, off. With split OFF the pre-Item-38
// single program refuses 20 lists with today's exact text, through the builder
// and through the real submit path (which reads GGML_GAUDI_SCAL_PASS_SPLIT once
// per process; the test resets the cached value after each change). The env is
// ON for unset / empty / any value but exactly "0".
TEST_F(ScalStreamTest, ScalTpcPassSplitOffRefusesTwenty) {
    EXPECT_TRUE(scal_pass_opts{}.split);  // default ON

    constexpr uint64_t base = 0x10000u;
    scal_pass_chunk    chunks[20];
    for (uint32_t i = 0; i < 20; i++) {
        chunks[i] = { base + 0x40ull * i, 24u, tpc_qid(0) };  // 20 lists
    }
    scal_pass_opts opts{};
    opts.recipe_base_va = base;
    opts.split          = false;

    std::vector<uint8_t> area(SCAL_PASS_DEFAULT_AREA, 0);
    std::vector<uint8_t> program(SCAL_PASS_MAX_PROGRAM_STAGE, 0);
    std::fill(area.begin(), area.end(), 0xA5);
    std::fill(program.begin(), program.end(), 0xA5);
    std::string err;
    EXPECT_FALSE(ggml::gaudi::scal_tpc_pass_build(chunks, 20, opts, area.data(), (uint32_t) area.size(),
                                                  0x90010000u, program.data(), (uint32_t) program.size(), nullptr,
                                                  &err));
    EXPECT_NE(err.find("exceeds one"), std::string::npos) << err;
    EXPECT_NE(err.find("264"), std::string::npos) << err;  // 24 + 20*12
    EXPECT_EQ(area[0], 0xA5u);     // no list written
    EXPECT_EQ(program[0], 0xA5u);  // no program written

    // The env path: one CB reused by all 20 chunks, the ECB list home (no shim).
    uint8_t  src[16] = {};
    uint8_t  dst[16] = {};
    uint64_t cb_handle = 0;
    ASSERT_EQ(hlthunk_request_command_buffer(fd, 64, &cb_handle), 0);
    uint64_t cb_va = 0;
    ASSERT_EQ(hlthunk_get_mapped_cb_device_va_by_handle(fd, cb_handle, &cb_va), 0);
    cb::builder b;
    b.lin_dma((uint64_t) (uintptr_t) src, (uint64_t) (uintptr_t) dst, sizeof(src));
    memcpy((void *) (uintptr_t) cb_handle, b.bytes().data(), b.bytes().size());
    const uint32_t cb_bytes = (uint32_t) b.bytes().size();
    scal_pass_chunk many[20];
    for (uint32_t i = 0; i < 20; i++) {
        many[i] = { cb_va, cb_bytes, tpc_qid(0) };
    }
    scal_pass_opts sub{};
    sub.recipe_base_va = cb_va;
    sub.expected_delta = 0;
    sub.timeout_us     = 1000;
    sub.list_home      = scal_pass_list_home::ecb_area;

    // exactly "0" -> off -> the pre-Item-38 refusal, before any submit
    env_writer::setenv("GGML_GAUDI_SCAL_PASS_SPLIT", "0", 1);
    ggml::gaudi::scal_pass_knobs::instance().reset();
    err.clear();
    EXPECT_FALSE(ggml::gaudi::scal_tpc_pass_submit(fd, many, 20, sub, &err));
    EXPECT_NE(err.find("exceeds one"), std::string::npos) << err;
    EXPECT_EQ(api.scal_pi(fd, CCB_DEFAULT_STREAM_ID), 0u);
    EXPECT_EQ(api.count(), 0u);

    // unset / empty / "1" / an unknown value -> ON -> 20 lists fit 2 programs
    auto splits_two = [&](const char * value) {
        if (value == nullptr) {
            env_writer::unsetenv("GGML_GAUDI_SCAL_PASS_SPLIT");
        } else {
            env_writer::setenv("GGML_GAUDI_SCAL_PASS_SPLIT", value, 1);
        }
        ggml::gaudi::scal_pass_knobs::instance().reset();
        scal_tpc_pass_plan p{};
        std::string        e;
        EXPECT_TRUE(ggml::gaudi::scal_tpc_pass_submit(fd, many, 20, sub, &e, &p)) << e;
        EXPECT_EQ(p.n_programs, 2u) << "value " << (value != nullptr ? value : "(unset)");
        EXPECT_EQ(p.program_dispatches[0], 19u);
        EXPECT_EQ(p.program_dispatches[1], 1u);
    };
    splits_two(nullptr);  // unset -> on (the default)
    splits_two("");       // empty -> on
    splits_two("1");      // any value but "0" -> on
    splits_two("bogus");  // unknown -> on (never off)
    env_writer::unsetenv("GGML_GAUDI_SCAL_PASS_SPLIT");
    ggml::gaudi::scal_pass_knobs::instance().reset();
}

// (e5) h1317 Item 38: the pass's LIST AREA, not the single-program window, is
// the ceiling. 10 lists fit one program, so only the area can refuse: give it 9
// pairs and the new, named refusal fires before anything is written. Through the
// real submit the ECB home is 64 KiB (128 pairs), so 129 lists are refused by
// the same message and nothing is submitted.
TEST_F(ScalStreamTest, ScalTpcPassSplitAreaRefusal) {
    constexpr uint64_t base = 0x10000u;
    scal_pass_chunk    chunks[10];
    for (uint32_t i = 0; i < 10; i++) {
        chunks[i] = { base + 0x40ull * i, 24u, tpc_qid(0) };  // 10 lists
    }
    scal_pass_opts opts{};
    opts.recipe_base_va = base;
    opts.split          = true;

    std::vector<uint8_t> area(9 * SCAL_PASS_LIST_PAIR_BYTES, 0);  // 9 pairs, needs 10
    std::vector<uint8_t> program(SCAL_PASS_MAX_PROGRAM_STAGE, 0);
    std::fill(area.begin(), area.end(), 0xA5);
    std::fill(program.begin(), program.end(), 0xA5);
    std::string err;
    EXPECT_FALSE(ggml::gaudi::scal_tpc_pass_build(chunks, 10, opts, area.data(), (uint32_t) area.size(),
                                                  0x90010000u, program.data(), (uint32_t) program.size(), nullptr,
                                                  &err));
    EXPECT_NE(err.find("list area holds"), std::string::npos) << err;
    EXPECT_NE(err.find("10 lists"), std::string::npos) << err;
    EXPECT_NE(err.find("5120"), std::string::npos) << err;        // 10 * 512
    EXPECT_NE(err.find("4608"), std::string::npos) << err;        // the 9-pair area
    EXPECT_EQ(area[0], 0xA5u);     // no list written
    EXPECT_EQ(program[0], 0xA5u);  // no program written

    // submit path: 129 lists exceed the 64 KiB (128-pair) ECB home.
    uint8_t  src[16] = {};
    uint8_t  dst[16] = {};
    uint64_t cb_handle = 0;
    ASSERT_EQ(hlthunk_request_command_buffer(fd, 64, &cb_handle), 0);
    uint64_t cb_va = 0;
    ASSERT_EQ(hlthunk_get_mapped_cb_device_va_by_handle(fd, cb_handle, &cb_va), 0);
    cb::builder b;
    b.lin_dma((uint64_t) (uintptr_t) src, (uint64_t) (uintptr_t) dst, sizeof(src));
    memcpy((void *) (uintptr_t) cb_handle, b.bytes().data(), b.bytes().size());
    std::vector<scal_pass_chunk> many(129, scal_pass_chunk{ cb_va, (uint32_t) b.bytes().size(), tpc_qid(0) });
    scal_pass_opts               sub{};
    sub.recipe_base_va = cb_va;
    sub.expected_delta = 0;
    sub.timeout_us     = 1000;
    sub.list_home      = scal_pass_list_home::ecb_area;
    err.clear();
    EXPECT_FALSE(ggml::gaudi::scal_tpc_pass_submit(fd, many.data(), many.size(), sub, &err));
    EXPECT_NE(err.find("list area holds"), std::string::npos) << err;
    EXPECT_NE(err.find("129 lists"), std::string::npos) << err;
    EXPECT_EQ(api.scal_pi(fd, CCB_DEFAULT_STREAM_ID), 0u);
    EXPECT_EQ(api.count(), 0u);
}

// (e6) h1317 Item 38: every pre-Item-38 shape is unchanged. A 5-list pass fits
// one window, so split ON produces exactly ONE program, byte-identical to the
// split-OFF build (program and list area), with program_bytes == the single
// program's size and max_program_bytes == program_bytes.
TEST_F(ScalStreamTest, ScalTpcPassSplitSingleProgramUnchanged) {
    constexpr uint64_t base = 0x10000u;
    scal_pass_chunk    chunks[5];
    for (uint32_t i = 0; i < 5; i++) {
        chunks[i] = { base + 0x40ull * i, 24u, tpc_qid(0) };  // 5 lists
    }
    scal_pass_opts opts{};
    opts.recipe_base_va = base;
    opts.split          = true;
    opts.list_end       = scal_pass_list_end::switch_cq;

    std::vector<uint8_t> on_area(SCAL_PASS_DEFAULT_AREA, 0), off_area(SCAL_PASS_DEFAULT_AREA, 0);
    std::vector<uint8_t> on_prog(SCAL_PASS_MAX_PROGRAM_STAGE, 0), off_prog(SCAL_PASS_MAX_PROGRAM_STAGE, 0);
    scal_tpc_pass_plan   on_plan, off_plan;
    std::string          err;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks, 5, opts, on_area.data(), (uint32_t) on_area.size(),
                                                 0x90010000u, on_prog.data(), (uint32_t) on_prog.size(), &on_plan,
                                                 &err)) << err;
    scal_pass_opts off_opts = opts;
    off_opts.split          = false;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks, 5, off_opts, off_area.data(), (uint32_t) off_area.size(),
                                                 0x90010000u, off_prog.data(), (uint32_t) off_prog.size(), &off_plan,
                                                 &err)) << err;

    ASSERT_EQ(on_plan.n_programs, 1u);
    EXPECT_EQ(on_plan.program_offset[0], 0u);
    EXPECT_EQ(on_plan.program_bytes, 24u + 5u * 12u);  // 84
    EXPECT_EQ(on_plan.program_size[0], on_plan.program_bytes);
    EXPECT_EQ(on_plan.max_program_bytes, on_plan.program_bytes);
    EXPECT_EQ(on_plan.program_bytes, off_plan.program_bytes);
    EXPECT_EQ(memcmp(on_prog.data(), off_prog.data(), on_plan.program_bytes), 0);
    EXPECT_EQ(on_area, off_area);
}

// (e2) h1313: the shape the launcher hook hands the unit — a decode pass's
// chunk array in the launcher's per-queue order — and the host cost of building
// its lists. A folded pass is modelled as N rounds of 12 distinct engines (one
// op round + the tail/closer rounds), an unfolded one as the same with the wait
// chunks kept separate. The unit's own grouping turns each round into one
// per-launch list, so the dispatch count equals the number of rounds.
TEST_F(ScalStreamTest, ScalTpcPassHookEngagementAndBuildCost) {
    auto rounds = [](uint32_t nr, std::vector<scal_pass_chunk> & out) {
        out.clear();
        for (uint32_t r = 0; r < nr; r++) {
            for (uint32_t e = 0; e < 12; e++) {
                const uint32_t sz = (e == 0) ? 3264u : ((e & 1u) ? 1664u : 1600u);
                out.push_back({ 0x180000u + 0x1000ull * out.size(), sz, tpc_qid(e) });
            }
        }
    };
    scal_pass_opts opts{};
    opts.recipe_base_va = 0x180000u;

    std::vector<uint8_t>  area(65536, 0);
    std::vector<uint8_t>  program(SCAL_PASS_PROGRAM_LIMIT, 0);
    scal_tpc_pass_plan    plan;
    std::string           err;

    std::vector<scal_pass_chunk> folded, unfolded;
    rounds(9, folded);    // ~9 dispatches with the wait fold
    rounds(15, unfolded); // ~15 unfolded
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(folded.data(), folded.size(), opts, area.data(),
                                                 (uint32_t) area.size(), 0x90010000u, program.data(),
                                                 (uint32_t) program.size(), &plan, &err))
        << err;
    const scal_tpc_pass_plan folded_plan = plan;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(unfolded.data(), unfolded.size(), opts, area.data(),
                                                 (uint32_t) area.size(), 0x90010000u, program.data(),
                                                 (uint32_t) program.size(), &plan, &err))
        << err;
    const scal_tpc_pass_plan unfolded_plan = plan;

    // The engagement line the hook emits on the launcher side names exactly
    // these two numbers; print the same shape here against the CI stub.
    fprintf(stderr,
            "[gaudi-scal-pass] folded chunks=%zu lists=%u descriptors=%u program=%uB area=%uB | "
            "unfolded chunks=%zu lists=%u descriptors=%u program=%uB area=%uB\n",
            folded.size(), folded_plan.n_lists, folded_plan.n_descriptors, folded_plan.program_bytes,
            folded_plan.area_bytes, unfolded.size(), unfolded_plan.n_lists, unfolded_plan.n_descriptors,
            unfolded_plan.program_bytes, unfolded_plan.area_bytes);

    EXPECT_EQ(folded_plan.n_lists, 9u);
    EXPECT_EQ(folded_plan.n_descriptors, (uint32_t) folded.size());
    EXPECT_EQ(folded_plan.program_bytes, 16u + 8u + 12u * 9u);  // 132 B, one 256-B chunk
    EXPECT_EQ(unfolded_plan.n_lists, 15u);
    EXPECT_EQ(unfolded_plan.program_bytes, 16u + 8u + 12u * 15u);  // 204 B
    EXPECT_LE(folded_plan.program_bytes, SCAL_PASS_PROGRAM_LIMIT);
    EXPECT_LE(unfolded_plan.program_bytes, SCAL_PASS_PROGRAM_LIMIT);

    // Item 4: the host cost of building the lists per flush. The unit is
    // rebuilt from the stored chunk array at flush time; measure the pure
    // build (256 B of program per launch plus the two 256-B list halves).
    constexpr uint32_t iters = 20000;
    const auto         t0    = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < iters; i++) {
        ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(folded.data(), folded.size(), opts, area.data(),
                                                     (uint32_t) area.size(), 0x90010000u, program.data(),
                                                     (uint32_t) program.size(), nullptr, nullptr));
    }
    const auto   t1  = std::chrono::steady_clock::now();
    const double us  = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    fprintf(stderr, "[gaudi-scal-pass] build cost: %.3f us/flush for %zu chunks / %u lists (%u B program)\n",
            us, folded.size(), folded_plan.n_lists, folded_plan.program_bytes);
    EXPECT_LT(us, 100.0);

    // The unit engagement on the stub (the exact call the launcher hook makes:
    // expected_delta == 0, so the submit does not wait on the stub's unmodelled
    // READBLOCK) is ScalTpcPassSubmitRunsEveryDescriptor below: it asserts every
    // executed descriptor is a scal-stream row, i.e. no legacy compute CS.
}

// (f) every out-of-contract chunk is a named refusal, not a submit.
TEST_F(ScalStreamTest, ScalTpcPassRefusesOutOfContractChunks) {
    constexpr uint64_t base = 0x10800u;
    std::vector<uint8_t> area(4096, 0);
    std::vector<uint8_t> program(SCAL_PASS_PROGRAM_LIMIT, 0);
    scal_pass_opts       opts{};
    opts.recipe_base_va = base;
    std::string err;

    auto refused = [&](const scal_pass_chunk & c, const char * needle) {
        err.clear();
        EXPECT_FALSE(ggml::gaudi::scal_tpc_pass_build(&c, 1, opts, area.data(), (uint32_t) area.size(), 0x90010000u,
                                                      program.data(), (uint32_t) program.size(), nullptr, &err));
        EXPECT_NE(err.find(needle), std::string::npos) << err;
    };

    // the isolated 25th TPC (qid 44 -> index 24) is outside the group-local range
    refused({ base + 0x40, 24u, 44u }, "not a stream-0 TPC launch queue");
    // an MME launch queue
    refused({ base + 0x40, 24u, 16u }, "not a stream-0 TPC launch queue");
    // a stream-1 TPC queue (qid 21), not the launcher's stream-0 launch queue
    refused({ base + 0x40, 24u, 21u }, "not a stream-0 TPC launch queue");
    // the 13-bit size field
    refused({ base + 0x40, 0x2000u, tpc_qid(3) }, "13-bit descriptor field");
    // zero size
    refused({ base + 0x40, 0u, tpc_qid(3) }, "zero-length");
    // below the recipe base (the offset would underflow)
    refused({ base - 4u, 24u, tpc_qid(3) }, "below recipe_base_va");

    EXPECT_EQ(api.scal_pi(fd, CCB_DEFAULT_STREAM_ID), 0u);
    EXPECT_EQ(api.count(), 0u);
}

// The submit path end to end against the stub scheduler: one list, three
// engines, group-local cpu_index, and each descriptor's CB actually runs.
// The stub does not model the sync-object READBLOCK, so the wait is contracted
// to expected_delta == 0; the submit itself is the real scal_stream packet.
TEST_F(ScalStreamTest, ScalTpcPassSubmitRunsEveryDescriptor) {
    constexpr uint32_t n = 3;
    const uint32_t     tpc_in[n] = { 0, 7, 23 };

    uint8_t src[n][16];
    uint8_t dst[n][16] = {};
    for (uint32_t i = 0; i < n; i++) {
        for (uint32_t j = 0; j < 16; j++) {
            src[i][j] = (uint8_t) (0x10 * (i + 1) + j);
        }
    }

    // three CBs in one allocation, 64 B apart: recipe_base = its base VA
    constexpr uint32_t stride = 64;
    uint64_t           cb_handle = 0;
    ASSERT_EQ(hlthunk_request_command_buffer(fd, stride * n, &cb_handle), 0);
    uint64_t cb_va = 0;
    ASSERT_EQ(hlthunk_get_mapped_cb_device_va_by_handle(fd, cb_handle, &cb_va), 0);
    uint32_t cb_bytes = 0;
    for (uint32_t i = 0; i < n; i++) {
        cb::builder b;
        b.lin_dma((uint64_t) (uintptr_t) src[i], (uint64_t) (uintptr_t) dst[i], sizeof(src[i]));
        ASSERT_LE(b.bytes().size(), stride);
        memcpy((void *) (uintptr_t) (cb_handle + i * stride), b.bytes().data(), b.bytes().size());
        cb_bytes = (uint32_t) b.bytes().size();
    }

    scal_pass_chunk chunks[n];
    for (uint32_t i = 0; i < n; i++) {
        chunks[i] = { cb_va + i * stride, cb_bytes, tpc_qid(tpc_in[i]) };
    }
    scal_pass_opts opts{};
    opts.recipe_base_va = cb_va;
    opts.sob_addr       = 0x400;
    opts.expected_delta = 0;  // the stub cannot model the SOB read (READBLOCK)
    opts.timeout_us     = 1000;
    // h1317: with no scal operand shim on the stub, the submit drives its
    // explicit pre-h1317 ECB-area control. The default home is scal_dram; the
    // ScalTpcPassScalDramRefusesWithoutShim test pins that default and refusal.
    opts.list_home = scal_pass_list_home::ecb_area;

    std::string err;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_submit(fd, chunks, n, opts, &err)) << err;

    // h1317 Item 3: with the knob unset the ring keeps the raw default id.
    EXPECT_EQ(scal_stream::acquire(fd)->stream_id(), CCB_DEFAULT_STREAM_ID);

    // the emulated FW runs the one dispatched list: recipe update + NOP + dispatch
    EXPECT_EQ(api.scal_step(fd), 3u);
    ASSERT_EQ(api.count(), (uint32_t) n);
    for (uint32_t i = 0; i < n; i++) {
        const ggml_gaudi_stub_journal_entry * e = api.get(i);
        ASSERT_NE(e, nullptr);
        EXPECT_EQ(e->malformed, 0u);
        EXPECT_EQ(e->scal_stream, 1u);
        EXPECT_EQ(e->scal_stream_id, CCB_DEFAULT_STREAM_ID);
        EXPECT_EQ(e->arc_eng_group, SCHED_GROUP_TPC_COMPUTE);
        // group-local tpc index, NOT the global ARC id
        EXPECT_EQ(e->arc_cpu_id, tpc_in[i]);
        EXPECT_NE(e->arc_cpu_id, gaudi2_queue_to_arc_cpu(chunks[i].qid));
        EXPECT_EQ(memcmp(dst[i], src[i], sizeof(src[i])), 0);
    }
}


// h1317 Item 2: the default list home is the scal-DRAM home, and a scal_dram
// submit with no operand shim REFUSES by name — it never falls back to the ECB
// area the card proved is not executed. The CI stub has no scal_init, so this
// is exactly the shim-absent path.
TEST_F(ScalStreamTest, ScalTpcPassScalDramRefusesWithoutShim) {
    scal_pass_opts opts{};
    EXPECT_EQ(opts.list_home, scal_pass_list_home::scal_dram);
    EXPECT_EQ(std::string(scal_pass_list_home_name(opts.list_home)), "scal_dram");
    EXPECT_EQ(std::string(scal_pass_list_home_name(scal_pass_list_home::ecb_area)), "ecb_area");

    uint8_t src[16] = {};
    uint8_t dst[16] = {};
    uint64_t cb_handle = 0;
    ASSERT_EQ(hlthunk_request_command_buffer(fd, 64, &cb_handle), 0);
    uint64_t cb_va = 0;
    ASSERT_EQ(hlthunk_get_mapped_cb_device_va_by_handle(fd, cb_handle, &cb_va), 0);
    cb::builder b;
    b.lin_dma((uint64_t) (uintptr_t) src, (uint64_t) (uintptr_t) dst, sizeof(src));
    ASSERT_LE(b.bytes().size(), 64u);
    memcpy((void *) (uintptr_t) cb_handle, b.bytes().data(), b.bytes().size());
    const uint32_t cb_bytes = (uint32_t) b.bytes().size();

    const uint32_t tpc_in[2] = { 0, 1 };
    scal_pass_chunk chunks[2] = {
        { cb_va, cb_bytes, tpc_qid(tpc_in[0]) },
        { cb_va, cb_bytes, tpc_qid(tpc_in[1]) },
    };
    opts.recipe_base_va = cb_va;

    std::string        err;
    scal_tpc_pass_plan plan;
    EXPECT_FALSE(ggml::gaudi::scal_tpc_pass_submit(fd, chunks, 2, opts, &err, &plan));
    EXPECT_NE(err.find("scal operand shim"), std::string::npos) << err;
    EXPECT_NE(err.find("GGML_GAUDI_SCAL_OPERANDS"), std::string::npos) << err;

    // a refusal is neither a submit nor a fallback: no list home was allocated,
    // no packet reached the ring and no descriptor ran.
    scal_stream * ss = scal_stream::acquire(fd);
    ASSERT_NE(ss, nullptr);
    EXPECT_EQ(ss->list_home_va(), 0u);
    EXPECT_EQ(ss->list_home_core(), 0u);
    EXPECT_EQ(api.scal_pi(fd, CCB_DEFAULT_STREAM_ID), 0u);
    EXPECT_EQ(api.count(), 0u);
}

TEST_F(ScalStreamTest, ScalTpcPassRingStreamKnob) {
    uint8_t  src[16] = {};
    uint8_t  dst[16] = {};
    uint64_t cb_handle = 0;
    ASSERT_EQ(hlthunk_request_command_buffer(fd, 64, &cb_handle), 0);
    uint64_t cb_va = 0;
    ASSERT_EQ(hlthunk_get_mapped_cb_device_va_by_handle(fd, cb_handle, &cb_va), 0);
    cb::builder b;
    b.lin_dma((uint64_t) (uintptr_t) src, (uint64_t) (uintptr_t) dst, sizeof(src));
    memcpy((void *) (uintptr_t) cb_handle, b.bytes().data(), b.bytes().size());
    scal_pass_chunk chunk = { cb_va, (uint32_t) b.bytes().size(), tpc_qid(0) };
    scal_pass_opts  opts{};
    opts.recipe_base_va = cb_va;
    opts.list_home      = scal_pass_list_home::ecb_area;  // no operand shim on the stub
    std::string err;

    // h1317 Item 3: "0" is compute0's firmware index, not an OFF value.
    env_writer::setenv("GGML_GAUDI_SCAL_PASS_STREAM", "0", 1);
    ggml::gaudi::scal_pass_knobs::instance().reset();  // h1327: the knobs are read once per process
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_submit(fd, &chunk, 1, opts, &err)) << err;
    EXPECT_EQ(scal_stream::acquire(fd)->stream_id(), 0u);
    env_writer::unsetenv("GGML_GAUDI_SCAL_PASS_STREAM");
    ggml::gaudi::scal_pass_knobs::instance().reset();  // h1327: the knobs are read once per process

    // unset -> the raw ring's default; the unit re-registers when the id moves.
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_submit(fd, &chunk, 1, opts, &err)) << err;
    EXPECT_EQ(scal_stream::acquire(fd)->stream_id(), CCB_DEFAULT_STREAM_ID);
}

// h1317/h1332: the route knob. The default flipped to the vendor route on
// 2026-12-10: unset / empty select `vendor` (refused by name here because the
// CI stub has no operand shim), "0" is the explicit raw-ring opt-out, and an
// unknown value is a named warning + the new vendor default. Under
// GGML_GAUDI_SCAL_PASS=0 the unset route follows the pass knob back to the raw
// ring, i.e. exactly the pre-flip behaviour.
TEST_F(ScalStreamTest, ScalTpcPassRouteDefaultsToVendorAndZeroIsTheOptOut) {
    uint8_t  src[16] = {};
    uint8_t  dst[16] = {};
    uint64_t cb_handle = 0;
    ASSERT_EQ(hlthunk_request_command_buffer(fd, 64, &cb_handle), 0);
    uint64_t cb_va = 0;
    ASSERT_EQ(hlthunk_get_mapped_cb_device_va_by_handle(fd, cb_handle, &cb_va), 0);
    cb::builder b;
    b.lin_dma((uint64_t) (uintptr_t) src, (uint64_t) (uintptr_t) dst, sizeof(src));
    memcpy((void *) (uintptr_t) cb_handle, b.bytes().data(), b.bytes().size());
    scal_pass_chunk chunk = { cb_va, (uint32_t) b.bytes().size(), tpc_qid(0) };
    scal_pass_opts  opts{};
    opts.recipe_base_va = cb_va;
    opts.list_home      = scal_pass_list_home::ecb_area;  // no operand shim on the stub

    EXPECT_EQ(std::string(scal_pass_route_name(scal_pass_route::raw_ring)), "raw_ring");
    EXPECT_EQ(std::string(scal_pass_route_name(scal_pass_route::vendor)), "vendor");

    // (a) unset route with the pass knob unset -> the vendor default. The stub
    // has no shim, so the submit refuses by name: no ring, no packet, no run.
    env_writer::unsetenv("GGML_GAUDI_SCAL_PASS");
    env_writer::unsetenv("GGML_GAUDI_SCAL_PASS_ROUTE");
    ggml::gaudi::scal_pass_knobs::instance().reset();  // h1327: the knobs are read once per process
    std::string        err;
    scal_tpc_pass_plan plan;
    EXPECT_FALSE(ggml::gaudi::scal_tpc_pass_submit(fd, &chunk, 1, opts, &err, &plan));
    EXPECT_EQ(plan.route, scal_pass_route::vendor);
    EXPECT_STREQ(plan.stream_name, "compute0");
    EXPECT_NE(err.find("vendor route"), std::string::npos) << err;
    EXPECT_NE(err.find("GGML_GAUDI_SCAL_OPERANDS"), std::string::npos) << err;
    scal_stream * ss = scal_stream::acquire(fd);
    ASSERT_NE(ss, nullptr);
    EXPECT_FALSE(ss->registered());
    EXPECT_EQ(api.scal_pi(fd, CCB_DEFAULT_STREAM_ID), 0u);
    EXPECT_EQ(api.count(), 0u);

    // (b) exactly "0" -> the raw ccb ring; the pass runs as before the flip.
    env_writer::setenv("GGML_GAUDI_SCAL_PASS_ROUTE", "0", 1);
    ggml::gaudi::scal_pass_knobs::instance().reset();  // h1327: the knobs are read once per process
    scal_tpc_pass_plan plan0;
    err.clear();
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_submit(fd, &chunk, 1, opts, &err, &plan0)) << err;
    EXPECT_EQ(plan0.route, scal_pass_route::raw_ring);
    EXPECT_STREQ(plan0.stream_name, "");
    EXPECT_TRUE(ss->registered());
    EXPECT_EQ(ss->stream_id(), CCB_DEFAULT_STREAM_ID);
    EXPECT_GT(api.scal_pi(fd, CCB_DEFAULT_STREAM_ID), 0u);

    // (c) an unknown value is a named warning + the new vendor default (the
    // refusal here is the missing shim, not the value).
    env_writer::setenv("GGML_GAUDI_SCAL_PASS_ROUTE", "bogus", 1);
    ggml::gaudi::scal_pass_knobs::instance().reset();  // h1327: the knobs are read once per process
    scal_tpc_pass_plan plan2;
    err.clear();
    EXPECT_FALSE(ggml::gaudi::scal_tpc_pass_submit(fd, &chunk, 1, opts, &err, &plan2));
    EXPECT_EQ(plan2.route, scal_pass_route::vendor);

    // (d) GGML_GAUDI_SCAL_PASS=0 with the route unset -> the raw ring: the
    // opt-out restores the pre-flip route selection.
    env_writer::unsetenv("GGML_GAUDI_SCAL_PASS_ROUTE");
    env_writer::setenv("GGML_GAUDI_SCAL_PASS", "0", 1);
    ggml::gaudi::scal_pass_knobs::instance().reset();  // h1327: the knobs are read once per process
    scal_tpc_pass_plan plan3;
    err.clear();
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_submit(fd, &chunk, 1, opts, &err, &plan3)) << err;
    EXPECT_EQ(plan3.route, scal_pass_route::raw_ring);

    env_writer::unsetenv("GGML_GAUDI_SCAL_PASS_ROUTE");
    env_writer::unsetenv("GGML_GAUDI_SCAL_PASS");
    ggml::gaudi::scal_pass_knobs::instance().reset();  // h1327: the knobs are read once per process
}

// h1317: the vendor route refuses by name when there is no scal handle (the CI
// stub has no scal_init and no libscal compute0). It must not register the raw
// ring, submit a packet, or run a descriptor.
TEST_F(ScalStreamTest, ScalTpcPassVendorRouteRefusesWithoutShim) {
    uint8_t  src[16] = {};
    uint8_t  dst[16] = {};
    uint64_t cb_handle = 0;
    ASSERT_EQ(hlthunk_request_command_buffer(fd, 64, &cb_handle), 0);
    uint64_t cb_va = 0;
    ASSERT_EQ(hlthunk_get_mapped_cb_device_va_by_handle(fd, cb_handle, &cb_va), 0);
    cb::builder b;
    b.lin_dma((uint64_t) (uintptr_t) src, (uint64_t) (uintptr_t) dst, sizeof(src));
    memcpy((void *) (uintptr_t) cb_handle, b.bytes().data(), b.bytes().size());
    scal_pass_chunk chunk = { cb_va, (uint32_t) b.bytes().size(), tpc_qid(0) };
    scal_pass_opts  opts{};
    opts.recipe_base_va = cb_va;
    opts.list_home      = scal_pass_list_home::ecb_area;  // isolate the vendor refusal

    env_writer::setenv("GGML_GAUDI_SCAL_PASS_ROUTE", "vendor", 1);
    ggml::gaudi::scal_pass_knobs::instance().reset();  // h1327: the knobs are read once per process
    std::string        err;
    scal_tpc_pass_plan plan;
    EXPECT_FALSE(ggml::gaudi::scal_tpc_pass_submit(fd, &chunk, 1, opts, &err, &plan));
    env_writer::unsetenv("GGML_GAUDI_SCAL_PASS_ROUTE");
    ggml::gaudi::scal_pass_knobs::instance().reset();  // h1327: the knobs are read once per process

    EXPECT_NE(err.find("vendor route"), std::string::npos) << err;
    EXPECT_NE(err.find("GGML_GAUDI_SCAL_OPERANDS"), std::string::npos) << err;
    // the plan reports the route it selected ...
    EXPECT_EQ(plan.route, scal_pass_route::vendor);
    EXPECT_STREQ(plan.stream_name, "compute0");

    // ... and the refusal is neither a ring registration nor a submit nor a run.
    scal_stream * ss = scal_stream::acquire(fd);
    ASSERT_NE(ss, nullptr);
    EXPECT_FALSE(ss->registered());
    EXPECT_EQ(ss->stream_id(), CCB_DEFAULT_STREAM_ID);
    EXPECT_EQ(api.scal_pi(fd, CCB_DEFAULT_STREAM_ID), 0u);
    EXPECT_EQ(api.count(), 0u);
}

TEST_F(ScalStreamTest, SubmitRejectsUnregisteredStream) {
    scal_stream * ss = scal_stream::acquire(fd);
    ASSERT_NE(ss, nullptr);
    const std::vector<uint8_t> nop = sched_nop_packet(4);
    std::string                err;
    EXPECT_FALSE(ss->submit_packet(nop.data(), (uint32_t) nop.size(), &err));
    EXPECT_FALSE(err.empty());

    ASSERT_TRUE(ss->register_ring(CCB_DEFAULT_STREAM_ID));
    EXPECT_FALSE(ss->submit_packet(nop.data(), 3, &err));   // not a dword multiple
    EXPECT_FALSE(ss->submit_packet(nop.data(), 300, &err)); // outside one window
}

// h1322 lever A: GGML_GAUDI_SCAL_PASS_TRACE's parse. Unset (nullptr), empty and
// exactly "0" are OFF; any other value ("1") is ON. This is the exact parse
// scal_pass_trace_enabled() caches (a plain getenv + strcmp, not env_on, whose
// "0" arm is ON), exposed as a pure predicate because the cache binds once per
// process and one gtest binary cannot exercise several values through it.
TEST_F(ScalStreamTest, ScalTpcPassTraceKnobParse) {
    EXPECT_FALSE(ggml::gaudi::scal_pass_trace_value_on(nullptr));  // unset
    EXPECT_FALSE(ggml::gaudi::scal_pass_trace_value_on(""));       // empty
    EXPECT_FALSE(ggml::gaudi::scal_pass_trace_value_on("0"));      // exactly "0"
    EXPECT_TRUE(ggml::gaudi::scal_pass_trace_value_on("1"));       // on
    EXPECT_TRUE(ggml::gaudi::scal_pass_trace_value_on("anything-else"));
}

// ---------------------------------------------------------------------------
// h1322 lever E2: the list-layer cache, host-only (no card, no submit). The
// build+stage callback runs the REAL scal_tpc_pass_build into a host buffer at
// core base+off, so the "identical program bytes" assertion compares real
// builder output across a miss and a hit.
// ---------------------------------------------------------------------------
struct list_cache_probe {
    uint32_t             stage_calls  = 0;  // build+stage invocations
    uint32_t             submit_calls = 0;  // times the caller would submit
    uint32_t             last_off     = 0;
    uint32_t             core_base    = 0x52000000u;
    std::vector<uint8_t> last_program;
};

static bool run_cache_pass(scal_list_cache & cache, const scal_pass_chunk * chunks, size_t n,
                           const scal_pass_opts & opts, uint64_t recipe_base, list_cache_probe * probe,
                           scal_tpc_pass_plan * plan_out, std::string * err) {
    std::vector<uint8_t> built_program;
    const uint8_t *      program_ptr = nullptr;
    scal_tpc_pass_plan   plan;
    auto build_stage = [&](uint32_t off, scal_tpc_pass_plan * p, std::vector<uint8_t> * prog,
                           std::string * e) -> bool {
        probe->stage_calls++;
        probe->last_off = off;
        std::vector<uint8_t> area(n * SCAL_PASS_LIST_PAIR_BYTES, 0);
        prog->assign(SCAL_PASS_MAX_PROGRAM_STAGE, 0);
        return scal_tpc_pass_build(chunks, n, opts, area.data(), (uint32_t) area.size(),
                                   probe->core_base + off, prog->data(), (uint32_t) prog->size(), p, e);
    };
    if (!scal_tpc_pass_cache_select(cache, chunks, n, opts, recipe_base, &plan, &program_ptr, &built_program,
                                    build_stage, err)) {
        return false;
    }
    probe->submit_calls++;
    probe->last_program.assign(program_ptr, program_ptr + plan.program_bytes);
    if (plan_out != nullptr) {
        *plan_out = plan;
    }
    return true;
}

// (a) key off: the stage runs once per pass, as before.
TEST(ScalListCacheHost, OffStagesEveryPass) {
    scal_pass_chunk chunks[2] = { { 0x10000u, 24u, tpc_qid(0) }, { 0x10100u, 24u, tpc_qid(0) } };
    scal_pass_opts  opts{};
    opts.recipe_base_va = 0x10000u;
    scal_list_cache cache;
    const scal_list_cache_cfg cfg = scal_list_cache_parse("0");  // exactly "0" = OFF (the A/B control)
    ASSERT_FALSE(cfg.on);
    cache.configure(cfg.on, cfg.budget);
    list_cache_probe probe;
    std::string      err;
    for (int i = 0; i < 3; i++) {
        ASSERT_TRUE(run_cache_pass(cache, chunks, 2, opts, opts.recipe_base_va, &probe, nullptr, &err)) << err;
    }
    EXPECT_EQ(probe.stage_calls, 3u);   // every pass builds + stages
    EXPECT_EQ(probe.submit_calls, 3u);
    EXPECT_EQ(cache.hits(), 0u);
    EXPECT_EQ(cache.entries(), 0u);
}

// (b) key on, the same chunk list twice: one stage, two submits, identical
// program bytes.
TEST(ScalListCacheHost, HitSkipsTheStageAndKeepsTheBytes) {
    scal_pass_chunk chunks[3] = {
        { 0x10000u, 24u, tpc_qid(0) }, { 0x10100u, 24u, tpc_qid(0) }, { 0x10200u, 24u, tpc_qid(0) } };
    scal_pass_opts opts{};
    opts.recipe_base_va = 0x10000u;
    scal_list_cache cache;
    cache.configure(true, SCAL_PASS_LIST_CACHE_DEFAULT_BUDGET);
    list_cache_probe probe;
    std::string      err;
    ASSERT_TRUE(run_cache_pass(cache, chunks, 3, opts, opts.recipe_base_va, &probe, nullptr, &err)) << err;
    const std::vector<uint8_t> first     = probe.last_program;
    const uint32_t             first_off = probe.last_off;
    ASSERT_TRUE(run_cache_pass(cache, chunks, 3, opts, opts.recipe_base_va, &probe, nullptr, &err)) << err;
    EXPECT_EQ(probe.stage_calls, 1u);   // one stage across both passes
    EXPECT_EQ(probe.submit_calls, 2u);  // two submits
    EXPECT_EQ(cache.hits(), 1u);
    EXPECT_EQ(probe.last_off, first_off);
    EXPECT_EQ(probe.last_program, first);  // identical program bytes on the hit
    EXPECT_FALSE(first.empty());
}

// (c) two different chunk lists of the same length get different keys.
TEST(ScalListCacheHost, DifferentListsSameLengthDifferentKeys) {
    scal_pass_chunk a[2] = { { 0x10000u, 24u, tpc_qid(0) }, { 0x10100u, 24u, tpc_qid(0) } };
    scal_pass_chunk b[2] = { { 0x10000u, 24u, tpc_qid(0) }, { 0x10900u, 24u, tpc_qid(0) } };  // 2nd differs
    scal_pass_opts  opts{};
    opts.recipe_base_va = 0x10000u;
    const auto ma  = scal_list_cache_key_material(a, 2, opts, opts.recipe_base_va);
    const auto mb  = scal_list_cache_key_material(b, 2, opts, opts.recipe_base_va);
    const auto ma2 = scal_list_cache_key_material(a, 2, opts, opts.recipe_base_va);
    EXPECT_EQ(ma.size(), mb.size());  // same length
    EXPECT_NE(scal_list_cache_key(ma), scal_list_cache_key(mb));
    EXPECT_EQ(scal_list_cache_key(ma), scal_list_cache_key(ma2));  // determinism
}

// (d) an evicted entry is staged again.
TEST(ScalListCacheHost, EvictedEntryIsStagedAgain) {
    scal_pass_opts opts{};
    opts.recipe_base_va = 0x10000u;
    scal_list_cache cache;
    cache.configure(true, 1024);  // exactly two 512-B list slots
    list_cache_probe probe;
    std::string      err;
    scal_pass_chunk  a = { 0x10000u, 24u, tpc_qid(0) };  // one chunk -> one list -> 512 B
    scal_pass_chunk  b = { 0x10100u, 24u, tpc_qid(0) };
    scal_pass_chunk  c = { 0x10200u, 24u, tpc_qid(0) };
    ASSERT_TRUE(run_cache_pass(cache, &a, 1, opts, opts.recipe_base_va, &probe, nullptr, &err)) << err;  // off 0
    ASSERT_TRUE(run_cache_pass(cache, &b, 1, opts, opts.recipe_base_va, &probe, nullptr, &err)) << err;  // off 512
    EXPECT_EQ(probe.stage_calls, 2u);
    EXPECT_EQ(cache.entries(), 2u);
    // c does not fit: the table clears and c stages at 0
    ASSERT_TRUE(run_cache_pass(cache, &c, 1, opts, opts.recipe_base_va, &probe, nullptr, &err)) << err;
    EXPECT_EQ(probe.stage_calls, 3u);
    EXPECT_EQ(cache.entries(), 1u);  // only c survives
    // a was evicted, so it must build + stage again
    ASSERT_TRUE(run_cache_pass(cache, &a, 1, opts, opts.recipe_base_va, &probe, nullptr, &err)) << err;
    EXPECT_EQ(probe.stage_calls, 4u);
    EXPECT_EQ(probe.submit_calls, 4u);
    EXPECT_EQ(cache.hits(), 0u);  // every pass here was a miss (eviction cleared a and b)
}

// (e) unset / empty is ON with the 32 MiB default budget.
TEST(ScalListCacheHost, UnsetIsOnWithDefaultBudget) {
    const scal_list_cache_cfg unset = scal_list_cache_parse(nullptr);
    EXPECT_TRUE(unset.on);
    EXPECT_TRUE(unset.budget_is_default);
    EXPECT_EQ(unset.budget, SCAL_PASS_LIST_CACHE_DEFAULT_BUDGET);

    const scal_list_cache_cfg empty = scal_list_cache_parse("");
    EXPECT_TRUE(empty.on);
    EXPECT_TRUE(empty.budget_is_default);
    EXPECT_EQ(empty.budget, SCAL_PASS_LIST_CACHE_DEFAULT_BUDGET);

    EXPECT_EQ(SCAL_PASS_LIST_CACHE_DEFAULT_BUDGET, 32u * 1024u * 1024u);
}

// (f) an unparsable value, or one below one 64 KiB area, selects the default.
TEST(ScalListCacheHost, BelowMinimumOrUnparsableSelectsDefault) {
    const uint32_t def = SCAL_PASS_LIST_CACHE_DEFAULT_BUDGET;
    for (const char * v : { "1", "65535", "0x10", "notanumber", "12x" }) {
        const scal_list_cache_cfg c = scal_list_cache_parse(v);
        EXPECT_TRUE(c.on) << v;
        EXPECT_TRUE(c.budget_is_default) << v;
        EXPECT_EQ(c.budget, def) << v;
    }
    // A well-formed budget at or above one area is taken as the budget (and is
    // rounded down to a whole 256-byte list slot).
    const scal_list_cache_cfg custom = scal_list_cache_parse("1048576");  // 1 MiB
    EXPECT_TRUE(custom.on);
    EXPECT_FALSE(custom.budget_is_default);
    EXPECT_EQ(custom.budget, 1048576u);
}

// (g) a pass whose worst case exceeds an empty home is staged at 0 and never
// recorded.
TEST(ScalListCacheHost, PassLargerThanEmptyHomeStagesAtZeroAndIsNotCached) {
    scal_pass_opts opts{};
    opts.recipe_base_va = 0x10000u;
    scal_list_cache cache;
    cache.configure(true, 512);  // one 512-B list slot; a 2-chunk pass needs 1024 B
    list_cache_probe probe;
    std::string      err;
    scal_pass_chunk  chunks[2] = { { 0x10000u, 24u, tpc_qid(0) }, { 0x10100u, 24u, tpc_qid(0) } };
    ASSERT_TRUE(run_cache_pass(cache, chunks, 2, opts, opts.recipe_base_va, &probe, nullptr, &err)) << err;
    EXPECT_EQ(probe.stage_calls, 1u);
    EXPECT_EQ(probe.last_off, 0u);   // staged at 0
    EXPECT_EQ(cache.entries(), 0u);  // never recorded
    EXPECT_EQ(cache.hits(), 0u);
    // The same pass again: still not cached, so it builds and stages again.
    ASSERT_TRUE(run_cache_pass(cache, chunks, 2, opts, opts.recipe_base_va, &probe, nullptr, &err)) << err;
    EXPECT_EQ(probe.stage_calls, 2u);
    EXPECT_EQ(probe.submit_calls, 2u);
    EXPECT_EQ(cache.entries(), 0u);
}

// (h) after an all-or-nothing eviction, no entry of the old generation is found.
TEST(ScalListCacheHost, EvictionLeavesNoOldGenerationEntry) {
    scal_pass_opts opts{};
    opts.recipe_base_va = 0x10000u;
    scal_list_cache cache;
    cache.configure(true, 1024);  // exactly two 512-B list slots
    list_cache_probe probe;
    std::string      err;
    scal_pass_chunk  a = { 0x10000u, 24u, tpc_qid(0) };
    scal_pass_chunk  b = { 0x10100u, 24u, tpc_qid(0) };
    scal_pass_chunk  c = { 0x10200u, 24u, tpc_qid(0) };
    ASSERT_TRUE(run_cache_pass(cache, &a, 1, opts, opts.recipe_base_va, &probe, nullptr, &err)) << err;  // off 0
    ASSERT_TRUE(run_cache_pass(cache, &b, 1, opts, opts.recipe_base_va, &probe, nullptr, &err)) << err;  // off 512
    EXPECT_EQ(cache.entries(), 2u);
    // c does not fit: the table clears (all-or-nothing) and c stages at 0.
    ASSERT_TRUE(run_cache_pass(cache, &c, 1, opts, opts.recipe_base_va, &probe, nullptr, &err)) << err;
    EXPECT_EQ(cache.entries(), 1u);
    // a and b belong to the evicted generation: neither key is found.
    const auto ma = scal_list_cache_key_material(&a, 1, opts, opts.recipe_base_va);
    const auto mb = scal_list_cache_key_material(&b, 1, opts, opts.recipe_base_va);
    EXPECT_EQ(cache.find(ma), nullptr);
    EXPECT_EQ(cache.find(mb), nullptr);
    EXPECT_EQ(cache.hits(), 0u);  // the two lookups above did not hit
}

// h1331: with the single flat mailbox the op CB addresses no longer move with
// the pass parity (the per-parity mailbox slot is gone), so each list-home
// slot's cache sees ONE variant of an op config however many passes run. The
// two list-home slots themselves stay (pass N+1's staging must not overwrite a
// still-queued pass's lists); only the mailbox slot they were keyed on is gone.
TEST(ScalListCacheHost, FlatMailboxHoldsOneVariantPerConfig) {
    scal_pass_opts opts{};
    opts.recipe_base_va = 0x10000u;
    scal_list_cache caches[2];
    for (scal_list_cache & c : caches) {
        c.configure(true, SCAL_PASS_LIST_CACHE_DEFAULT_BUDGET);
    }
    list_cache_probe probe;
    std::string      err;
    for (uint32_t pass = 0; pass < 32; pass++) {
        const uint32_t list_slot = pass & 1u;  // the list-home slot still alternates
        // The CB address is pass-invariant: the mailbox is flat, so no pass's
        // chunk bytes (hence its arena address) differ.
        scal_pass_chunk chunk = { opts.recipe_base_va + 0x100u, 24u, tpc_qid(0) };
        opts.list_slot = list_slot;
        ASSERT_TRUE(run_cache_pass(caches[list_slot], &chunk, 1, opts, opts.recipe_base_va, &probe, nullptr,
                                   &err))
            << err;
    }
    EXPECT_EQ(probe.stage_calls, 2u);  // one per list slot; every later pass is a hit
    EXPECT_EQ(caches[0].entries(), 1u);
    EXPECT_EQ(caches[1].entries(), 1u);
    EXPECT_EQ(caches[0].hits() + caches[1].hits(), 30u);
}

// h1326 Item 1: the list cache stays ACTIVE under the vendor_init launch form.
// The prefix layout is carried per chunk (SCAL_PASS_CHUNK_PREFIXED) and folded
// into the key, so the form no longer needs to bypass the cache.
TEST(ScalListCacheHost, VendorInitKeepsTheListCacheActive) {
    using H = scal_pass_list_home;
    EXPECT_TRUE(scal_list_cache_active(true, H::scal_dram));
    EXPECT_FALSE(scal_list_cache_active(false, H::scal_dram));  // knob off
    EXPECT_FALSE(scal_list_cache_active(true, H::ecb_area));    // ECB control home
    EXPECT_FALSE(scal_list_cache_active(false, H::ecb_area));
}

// h1357: an uncached pass (e.g. one carrying an MME dispatch) must stage in a
// region the list cache never uses. The cache owns the first per-slot budget
// bytes; the plain path owns the LAST SCAL_PASS_DEFAULT_AREA bytes of each
// slot. With the cache off (the held home is exactly the plain home) the offset
// is 0, so every cache-off address is unchanged; with the cache's home held it
// is the slot's size minus one plain area, and the two regions never overlap —
// for one slot and for the depth-2 two-slot home alike.
TEST(ScalListCacheHost, PlainSlotRegionDoesNotOverlapTheCache) {
    // Cache off: the held home is exactly the plain home -> offset 0, for one
    // and two slots.
    EXPECT_EQ(scal_pass_plain_slot_off(SCAL_PASS_DEFAULT_AREA * 1, 1), 0u);
    EXPECT_EQ(scal_pass_plain_slot_off(SCAL_PASS_DEFAULT_AREA * 2, 2), 0u);

    for (uint32_t slots : { 1u, 2u }) {
        const uint32_t plain_home = SCAL_PASS_DEFAULT_AREA * slots;
        for (uint32_t budget : { SCAL_PASS_LIST_CACHE_MIN_BUDGET, 512u << 10, 1u << 20 }) {
            budget &= ~0xFFu;
            const uint32_t held            = budget + plain_home;  // the cache's home
            const uint32_t slot_home       = (held / slots) & ~0xFFu;
            const uint32_t per_slot_budget = (budget / slots) & ~0xFFu;
            const uint32_t off             = scal_pass_plain_slot_off(held, slots);
            // The plain offset is the slot size minus one plain area, and it is
            // exactly where the cache's per-slot region ends.
            EXPECT_EQ(off, slot_home - SCAL_PASS_DEFAULT_AREA) << "slots " << slots << " budget " << budget;
            EXPECT_EQ(off, per_slot_budget) << "slots " << slots << " budget " << budget;
            // The cache region [0, per_slot_budget) and the plain region
            // [off, off + 64 KiB) do not overlap and both fit the slot.
            EXPECT_LE(per_slot_budget, off) << "slots " << slots << " budget " << budget;
            EXPECT_LE(off + SCAL_PASS_DEFAULT_AREA, slot_home) << "slots " << slots << " budget " << budget;
        }
    }
}

// h1326 Item 1: two chunk arrays that differ ONLY in SCAL_PASS_CHUNK_PREFIXED
// must not alias in the list cache. The key material already folds every
// chunk's flags word in, so the bit discriminates on any chunk of the list (not
// just a round-start chunk); identical arrays still hit.
TEST(ScalListCacheHost, PrefixedFlagChangesTheListCacheKey) {
    scal_pass_opts opts{};
    opts.recipe_base_va = 0x10000u;
    scal_list_cache cache;
    cache.configure(true, SCAL_PASS_LIST_CACHE_DEFAULT_BUDGET);
    list_cache_probe probe;
    std::string      err;

    // Identical chunk array, two prefix layouts.
    scal_pass_chunk plain[3] = {
        { 0x10000u, 24u, tpc_qid(0) }, { 0x10100u, 24u, tpc_qid(0) }, { 0x10200u, 24u, tpc_qid(0) } };
    scal_pass_chunk prefixed[3] = {
        { 0x10000u, 24u, tpc_qid(0) }, { 0x10100u, 24u, tpc_qid(0) }, { 0x10200u, 24u, tpc_qid(0) } };
    // Difference is on the LAST chunk, proving every chunk's flag counts.
    prefixed[2].flags |= SCAL_PASS_CHUNK_PREFIXED;

    // Different material and key.
    const auto mp = scal_list_cache_key_material(plain, 3, opts, opts.recipe_base_va);
    const auto mf = scal_list_cache_key_material(prefixed, 3, opts, opts.recipe_base_va);
    EXPECT_NE(mp, mf);
    EXPECT_NE(scal_list_cache_key(mp), scal_list_cache_key(mf));

    // No cross-hit: the plain list is staged first, then the prefixed list
    // misses (it is not served the plain list) and stages its own entry.
    ASSERT_TRUE(run_cache_pass(cache, plain, 3, opts, opts.recipe_base_va, &probe, nullptr, &err)) << err;
    ASSERT_TRUE(run_cache_pass(cache, prefixed, 3, opts, opts.recipe_base_va, &probe, nullptr, &err)) << err;
    EXPECT_EQ(probe.stage_calls, 2u) << "the prefixed list must not be served the plain list";
    EXPECT_EQ(cache.entries(), 2u);

    // Equal layouts hit: each array again is a hit, no stage.
    ASSERT_TRUE(run_cache_pass(cache, plain, 3, opts, opts.recipe_base_va, &probe, nullptr, &err)) << err;
    ASSERT_TRUE(run_cache_pass(cache, prefixed, 3, opts, opts.recipe_base_va, &probe, nullptr, &err)) << err;
    EXPECT_EQ(probe.stage_calls, 2u);
    EXPECT_EQ(cache.hits(), 2u);
}

// h1326 Item 1: the launcher's flag assembly from its parallel index records.
// This is exactly what a replay does: the prepared-pass record stores
// batch_wait_at_ and batch_prefixed_at_, and the replay restores both before
// assembling the submit chunks. Applying the restored indices to a fresh chunk
// array must reproduce the flags -- and therefore the list-cache key material --
// of the build that stored them.
TEST(ScalListCacheHost, PrefixAndRoundIndicesComposeAndReplayIdentically) {
    // The build's chunk list (as the launcher records it).
    scal_pass_chunk built[4] = { { 0x10000u, 24u, tpc_qid(0) },
                                 { 0x10100u, 24u, tpc_qid(0) },
                                 { 0x10200u, 24u, tpc_qid(0) },
                                 { 0x10300u, 24u, tpc_qid(0) } };
    // Chunk 1 begins a round; chunks 0 and 2 were built with the prefix.
    const std::vector<uint32_t> wait_at     = { 1 };
    const std::vector<uint32_t> prefixed_at = { 0, 2 };
    scal_pass_chunk_apply_flags(built, 4, wait_at.data(), wait_at.size(), prefixed_at.data(),
                                prefixed_at.size());
    EXPECT_EQ(built[0].flags, SCAL_PASS_CHUNK_PREFIXED);
    EXPECT_EQ(built[1].flags, SCAL_PASS_CHUNK_BEGINS_ROUND);
    EXPECT_EQ(built[2].flags, SCAL_PASS_CHUNK_PREFIXED);
    EXPECT_EQ(built[3].flags, 0u);

    // The prepared-pass record: chunks + the two index lists. A replay restores
    // them into a fresh array and rebuilds the same flags.
    std::vector<scal_pass_chunk> replayed;
    for (const scal_pass_chunk & c : built) {
        replayed.push_back({ c.cb_va, c.cb_size, c.qid });  // flags NOT stored in the chunk
    }
    const std::vector<uint32_t> wait_restored     = wait_at;      // p.wait_at
    const std::vector<uint32_t> prefixed_restored = prefixed_at;  // p.prefixed_at
    scal_pass_chunk_apply_flags(replayed.data(), replayed.size(), wait_restored.data(),
                                wait_restored.size(), prefixed_restored.data(), prefixed_restored.size());
    for (size_t i = 0; i < replayed.size(); i++) {
        EXPECT_EQ(replayed[i].flags, built[i].flags) << "chunk " << i;
    }

    // Gone through the real key builder, the replayed list has the build's key.
    scal_pass_opts opts{};
    opts.recipe_base_va = 0x10000u;
    const auto m_build    = scal_list_cache_key_material(built, 4, opts, opts.recipe_base_va);
    const auto m_replayed = scal_list_cache_key_material(replayed.data(), replayed.size(), opts,
                                                         opts.recipe_base_va);
    EXPECT_EQ(m_build, m_replayed);
    EXPECT_EQ(scal_list_cache_key(m_build), scal_list_cache_key(m_replayed));
}

// ---------------------------------------------------------------------------
// h1375/h1385: GGML_GAUDI_LIST_KEY_FAST — the fast list-cache key path
// (word-wise field hash, no material build on hits, full verdict). Default ON
// since h1385; exactly "0" is the OFF arm. Host-only.
// ---------------------------------------------------------------------------
struct list_key_fast_guard {
    explicit list_key_fast_guard(bool on) {
        // h1385: the fast key path is default ON; exactly "0" opts out.
        env_writer::setenv("GGML_GAUDI_LIST_KEY_FAST", on ? "1" : "0", 1);
        scal_pass_knobs::instance().reset();  // explicit: the knob is read once per process
    }
    ~list_key_fast_guard() {
        env_writer::unsetenv("GGML_GAUDI_LIST_KEY_FAST");
        scal_pass_knobs::instance().reset();
    }
};

struct cache_pass_record {
    uint32_t             stage_calls   = 0;
    uint32_t             last_off      = 0;
    uint32_t             area_bytes    = 0;
    uint32_t             program_bytes = 0;
    uint32_t             staged_bytes  = 0;
    uint32_t             n_lists       = 0;
    std::vector<uint8_t> program;
    uint64_t             hits = 0, misses = 0, staged = 0;
    size_t               entries = 0;
};

// The same pass sequence on a fresh cache, under the requested arm: misses,
// hits, a second distinct pass, an all-or-nothing eviction and a 2-chunk pass.
// The test asserts the two arms produce identical records pass by pass.
static std::vector<cache_pass_record> run_cache_arm_sequence(bool fast) {
    list_key_fast_guard guard(fast);
    scal_pass_opts      opts{};
    opts.recipe_base_va = 0x10000u;
    scal_list_cache cache;
    cache.configure(true, 1024);  // two 512-B list slots -> eviction happens
    list_cache_probe probe;
    std::string      err;
    scal_pass_chunk  a       = { 0x10000u, 24u, tpc_qid(0) };
    scal_pass_chunk  b       = { 0x10100u, 24u, tpc_qid(0) };
    scal_pass_chunk  c       = { 0x10200u, 24u, tpc_qid(0) };
    scal_pass_chunk  two[2]  = { { 0x10000u, 24u, tpc_qid(0) }, { 0x10100u, 24u, tpc_qid(0) } };

    std::vector<cache_pass_record> out;
    auto record = [&](uint32_t before_stage, const scal_tpc_pass_plan & plan) {
        cache_pass_record r;
        r.stage_calls   = probe.stage_calls - before_stage;
        r.last_off      = probe.last_off;
        r.area_bytes    = plan.area_bytes;
        r.program_bytes = plan.program_bytes;
        r.staged_bytes  = plan.staged_bytes;
        r.n_lists       = plan.n_lists;
        r.program       = probe.last_program;
        r.hits          = cache.hits();
        r.misses        = cache.misses();
        r.staged        = cache.staged_bytes();
        r.entries       = cache.entries();
        out.push_back(std::move(r));
    };
    auto run = [&](const scal_pass_chunk * chunks, size_t n) {
        const uint32_t      before = probe.stage_calls;
        scal_tpc_pass_plan  plan;
        EXPECT_TRUE(run_cache_pass(cache, chunks, n, opts, opts.recipe_base_va, &probe, &plan, &err)) << err;
        record(before, plan);
    };

    run(&a, 1);      // miss, stage at 0
    run(&a, 1);      // hit
    run(&b, 1);      // miss, stage at 512
    run(&a, 1);      // hit
    run(&c, 1);      // miss, evicts a and b, stage at 0
    run(&a, 1);      // miss, stage at 512
    run(&a, 1);      // hit
    run(two, 2);     // 2-chunk pass: different key (n), evicts, stage at 0
    run(two, 2);     // hit
    return out;
}

TEST(ScalListCacheHost, FastAndLegacyArmsAgreePassByPass) {
    const std::vector<cache_pass_record> legacy = run_cache_arm_sequence(false);
    const std::vector<cache_pass_record> fast   = run_cache_arm_sequence(true);
    ASSERT_EQ(legacy.size(), fast.size());
    ASSERT_EQ(legacy.size(), 9u);
    for (size_t i = 0; i < legacy.size(); i++) {
        SCOPED_TRACE(i);
        EXPECT_EQ(fast[i].stage_calls, legacy[i].stage_calls);
        EXPECT_EQ(fast[i].last_off, legacy[i].last_off);
        EXPECT_EQ(fast[i].area_bytes, legacy[i].area_bytes);
        EXPECT_EQ(fast[i].program_bytes, legacy[i].program_bytes);
        EXPECT_EQ(fast[i].staged_bytes, legacy[i].staged_bytes);
        EXPECT_EQ(fast[i].n_lists, legacy[i].n_lists);
        EXPECT_EQ(fast[i].program, legacy[i].program);
        EXPECT_EQ(fast[i].hits, legacy[i].hits);
        EXPECT_EQ(fast[i].misses, legacy[i].misses);
        EXPECT_EQ(fast[i].staged, legacy[i].staged);
        EXPECT_EQ(fast[i].entries, legacy[i].entries);
    }
    // Sanity: the sequence really exercised misses, hits and eviction.
    EXPECT_GT(fast.back().hits, 0u);
    EXPECT_GT(fast.back().misses, 0u);
    EXPECT_GT(fast.back().staged, 0u);
}

TEST(ScalListCacheHost, FastHitDoesNotBuildKeyMaterial) {
    list_key_fast_guard guard(true);
    scal_pass_opts      opts{};
    opts.recipe_base_va = 0x10000u;
    scal_pass_chunk chunks[2] = { { 0x10000u, 24u, tpc_qid(0) }, { 0x10100u, 24u, tpc_qid(0) } };
    scal_list_cache cache;
    cache.configure(true, SCAL_PASS_LIST_CACHE_DEFAULT_BUDGET);
    list_cache_probe probe;
    std::string      err;

    ASSERT_TRUE(run_cache_pass(cache, chunks, 2, opts, opts.recipe_base_va, &probe, nullptr, &err)) << err;
    ASSERT_EQ(probe.stage_calls, 1u);
    // A fast hit must neither refill nor clear the key-material scratch. Plant a
    // sentinel and prove the hit leaves it untouched (no material build).
    const std::vector<uint8_t> sentinel(7, 0xAB);
    cache.key_scratch() = sentinel;
    ASSERT_TRUE(run_cache_pass(cache, chunks, 2, opts, opts.recipe_base_va, &probe, nullptr, &err)) << err;
    EXPECT_EQ(probe.stage_calls, 1u);
    EXPECT_EQ(cache.hits(), 1u);
    EXPECT_EQ(cache.key_scratch(), sentinel);
    // The legacy arm builds the material into the scratch on every pass.
    {
        list_key_fast_guard legacy(false);
        scal_list_cache      lcache;
        lcache.configure(true, SCAL_PASS_LIST_CACHE_DEFAULT_BUDGET);
        list_cache_probe lprobe;
        ASSERT_TRUE(run_cache_pass(lcache, chunks, 2, opts, opts.recipe_base_va, &lprobe, nullptr, &err))
            << err;
        lcache.key_scratch() = sentinel;
        ASSERT_TRUE(run_cache_pass(lcache, chunks, 2, opts, opts.recipe_base_va, &lprobe, nullptr, &err))
            << err;
        EXPECT_EQ(lprobe.stage_calls, 1u);
        EXPECT_EQ(lcache.hits(), 1u);
        EXPECT_NE(lcache.key_scratch(), sentinel);  // legacy rebuilt the material on the hit
        EXPECT_EQ(lcache.key_scratch(),
                  scal_list_cache_key_material(chunks, 2, opts, opts.recipe_base_va));
    }
}

TEST(ScalListCacheHost, FastKeyAndVerdictDiscriminateEveryField) {
    scal_pass_chunk base_chunks[2] = { { 0x10000u, 24u, tpc_qid(0), 0u },
                                       { 0x10100u, 24u, tpc_qid(0), 0u } };
    scal_pass_opts  opts{};
    opts.recipe_base_va = 0x10000u;
    const uint64_t base_rb  = opts.recipe_base_va;
    const auto     base_mat = scal_list_cache_key_material(base_chunks, 2, opts, base_rb);
    const uint64_t base_key = scal_list_cache_key_fast_fields(base_chunks, 2, opts, base_rb);
    EXPECT_EQ(base_key, scal_list_cache_key_fast_material(base_mat));
    EXPECT_TRUE(scal_list_cache_material_matches_fields(base_mat, base_chunks, 2, opts, base_rb));

    auto expect_distinct = [&](const std::string & what, const scal_pass_chunk * ch, size_t n,
                               const scal_pass_opts & o, uint64_t rb) {
        const auto     m = scal_list_cache_key_material(ch, n, o, rb);
        const uint64_t k = scal_list_cache_key_fast_fields(ch, n, o, rb);
        EXPECT_NE(k, base_key) << what;
        EXPECT_EQ(k, scal_list_cache_key_fast_material(m)) << what;
        EXPECT_TRUE(scal_list_cache_material_matches_fields(m, ch, n, o, rb)) << what;
        EXPECT_FALSE(scal_list_cache_material_matches_fields(base_mat, ch, n, o, rb)) << what;
    };

    // Canonicalisation: nullptr chunks is n = 0 (same as a pointer with n = 0).
    EXPECT_EQ(scal_list_cache_key_fast_fields(nullptr, 0, opts, base_rb),
              scal_list_cache_key_fast_fields(base_chunks, 0, opts, base_rb));
    const auto m_null = scal_list_cache_key_material(nullptr, 0, opts, base_rb);
    const auto m_zero = scal_list_cache_key_material(base_chunks, 0, opts, base_rb);
    EXPECT_EQ(m_null, m_zero);
    EXPECT_TRUE(scal_list_cache_material_matches_fields(m_null, nullptr, 0, opts, base_rb));
    EXPECT_TRUE(scal_list_cache_material_matches_fields(m_null, base_chunks, 0, opts, base_rb));
    EXPECT_EQ(scal_list_cache_key_fast_fields(nullptr, 0, opts, base_rb),
              scal_list_cache_key_fast_material(m_null));

    // n
    expect_distinct("n", base_chunks, 1, opts, base_rb);
    expect_distinct("n=0", base_chunks, 0, opts, base_rb);

    // recipe_base
    expect_distinct("recipe_base", base_chunks, 2, opts, base_rb + 0x1000u);

    // list_end
    {
        scal_pass_opts o = opts;
        o.list_end       = scal_pass_list_end::pad;
        expect_distinct("list_end", base_chunks, 2, o, base_rb);
    }
    // effective bracket: explicit enum and the historical alias agree; each
    // bracket value distinct from none.
    {
        scal_pass_opts o_disp = opts;
        o_disp.bracket        = scal_pass_bracket::dispatch;
        expect_distinct("bracket dispatch", base_chunks, 2, o_disp, base_rb);

        scal_pass_opts o_alias = opts;
        o_alias.barrier_bracket = true;
        EXPECT_EQ(scal_list_cache_key_fast_fields(base_chunks, 2, o_disp, base_rb),
                  scal_list_cache_key_fast_fields(base_chunks, 2, o_alias, base_rb));
        EXPECT_EQ(scal_list_cache_key_material(base_chunks, 2, o_disp, base_rb),
                  scal_list_cache_key_material(base_chunks, 2, o_alias, base_rb));

        scal_pass_opts o_launch = opts;
        o_launch.bracket        = scal_pass_bracket::launch;
        expect_distinct("bracket launch", base_chunks, 2, o_launch, base_rb);
    }
    // skip_recipe_base_update
    {
        scal_pass_opts o = opts;
        o.skip_recipe_base_update = true;
        expect_distinct("skip_recipe_base_update", base_chunks, 2, o, base_rb);
    }
    // cpu_all
    {
        scal_pass_opts o = opts;
        o.cpu_all         = true;
        expect_distinct("cpu_all", base_chunks, 2, o, base_rb);
    }
    // split
    {
        scal_pass_opts o = opts;
        o.split           = false;
        expect_distinct("split", base_chunks, 2, o, base_rb);
    }
    // rounding
    {
        scal_pass_opts o = opts;
        o.rounding        = scal_pass_rounding::merge;
        expect_distinct("rounding", base_chunks, 2, o, base_rb);
    }
    // per chunk: cb_va, cb_size, qid, flags (both positions).
    for (size_t i = 0; i < 2; i++) {
        {
            scal_pass_chunk c[2] = { base_chunks[0], base_chunks[1] };
            c[i].cb_va ^= 0x1000u;
            expect_distinct("chunk " + std::to_string(i) + " cb_va", c, 2, opts, base_rb);
        }
        {
            scal_pass_chunk c[2] = { base_chunks[0], base_chunks[1] };
            c[i].cb_size += 8u;
            expect_distinct("chunk " + std::to_string(i) + " cb_size", c, 2, opts, base_rb);
        }
        {
            scal_pass_chunk c[2] = { base_chunks[0], base_chunks[1] };
            c[i].qid             = tpc_qid(1);
            expect_distinct("chunk " + std::to_string(i) + " qid", c, 2, opts, base_rb);
        }
        {
            scal_pass_chunk c[2] = { base_chunks[0], base_chunks[1] };
            c[i].flags |= SCAL_PASS_CHUNK_PREFIXED;
            expect_distinct("chunk " + std::to_string(i) + " flags", c, 2, opts, base_rb);
        }
    }
}

TEST(ScalListCacheHost, FastKeyCollisionWithDifferentMaterialIsAMiss) {
    list_key_fast_guard guard(true);
    scal_pass_opts      opts{};
    opts.recipe_base_va = 0x10000u;
    scal_pass_chunk a   = { 0x10000u, 24u, tpc_qid(0) };
    scal_pass_chunk b   = { 0x10100u, 24u, tpc_qid(0) };
    const auto     ma   = scal_list_cache_key_material(&a, 1, opts, opts.recipe_base_va);
    const auto     mb   = scal_list_cache_key_material(&b, 1, opts, opts.recipe_base_va);
    ASSERT_NE(ma, mb);
    const uint64_t key_a = scal_list_cache_key_fast_fields(&a, 1, opts, opts.recipe_base_va);

    scal_list_cache cache;
    cache.configure(true, SCAL_PASS_LIST_CACHE_DEFAULT_BUDGET);
    uint32_t off     = 0;
    bool     evicted = false;
    ASSERT_TRUE(cache.reserve(SCAL_PASS_LIST_PAIR_BYTES, &off, &evicted));
    EXPECT_EQ(off, 0u);
    scal_tpc_pass_plan plan{};
    plan.area_bytes    = SCAL_PASS_LIST_PAIR_BYTES;
    plan.program_bytes = 3;
    const std::vector<uint8_t> program = { 1, 2, 3 };
    // Store b's material under a's key: a 64-bit key collision.
    cache.commit_fast(key_a, mb, off, plan, program);
    EXPECT_EQ(cache.entries(), 1u);

    // Key matches, material differs: rejected as a miss (no hit counted).
    EXPECT_EQ(cache.find_fast(key_a, &a, 1, opts, opts.recipe_base_va), nullptr);
    EXPECT_EQ(cache.hits(), 0u);
    // Field/material equality passes for b itself: the verdict is equality, not
    // the key alone.
    const scal_list_cache_entry * e = cache.find_fast(key_a, &b, 1, opts, opts.recipe_base_va);
    ASSERT_NE(e, nullptr);
    EXPECT_EQ(e->offset, off);
    EXPECT_EQ(e->program, program);
    EXPECT_EQ(cache.hits(), 1u);

    // Through the full select path too: a must stage (miss) at the next cursor.
    list_cache_probe probe;
    std::string      err;
    ASSERT_TRUE(run_cache_pass(cache, &a, 1, opts, opts.recipe_base_va, &probe, nullptr, &err)) << err;
    EXPECT_EQ(probe.stage_calls, 1u);
    EXPECT_EQ(probe.last_off, SCAL_PASS_LIST_PAIR_BYTES);
    EXPECT_EQ(cache.hits(), 1u);  // the select was a miss
    EXPECT_EQ(cache.misses(), 1u);
    // The colliding entry was overwritten by a's material: b no longer matches.
    EXPECT_EQ(cache.find_fast(key_a, &b, 1, opts, opts.recipe_base_va), nullptr);
}

static void expect_hit_and_eviction(bool fast) {
    list_key_fast_guard guard(fast);
    scal_pass_opts      opts{};
    opts.recipe_base_va = 0x10000u;
    scal_list_cache cache;
    cache.configure(true, 1024);  // exactly two 512-B list slots
    list_cache_probe probe;
    std::string      err;
    scal_pass_chunk  a = { 0x10000u, 24u, tpc_qid(0) };
    scal_pass_chunk  b = { 0x10100u, 24u, tpc_qid(0) };
    scal_pass_chunk  c = { 0x10200u, 24u, tpc_qid(0) };

    ASSERT_TRUE(run_cache_pass(cache, &a, 1, opts, opts.recipe_base_va, &probe, nullptr, &err)) << err;
    ASSERT_EQ(probe.stage_calls, 1u);
    EXPECT_EQ(probe.last_off, 0u);
    const std::vector<uint8_t> first_program = probe.last_program;
    EXPECT_EQ(cache.entries(), 1u);

    // Hit re-submit: no stage, same offset, identical program bytes.
    ASSERT_TRUE(run_cache_pass(cache, &a, 1, opts, opts.recipe_base_va, &probe, nullptr, &err)) << err;
    EXPECT_EQ(probe.stage_calls, 1u);
    EXPECT_EQ(probe.last_off, 0u);
    EXPECT_EQ(probe.last_program, first_program);
    EXPECT_EQ(cache.hits(), 1u);

    ASSERT_TRUE(run_cache_pass(cache, &b, 1, opts, opts.recipe_base_va, &probe, nullptr, &err)) << err;
    EXPECT_EQ(probe.stage_calls, 2u);
    EXPECT_EQ(probe.last_off, SCAL_PASS_LIST_PAIR_BYTES);
    EXPECT_EQ(cache.entries(), 2u);

    // c does not fit: the table clears and c stages at 0.
    ASSERT_TRUE(run_cache_pass(cache, &c, 1, opts, opts.recipe_base_va, &probe, nullptr, &err)) << err;
    EXPECT_EQ(probe.stage_calls, 3u);
    EXPECT_EQ(probe.last_off, 0u);
    EXPECT_EQ(cache.entries(), 1u);

    // a was evicted, so it must build + stage again at the next slot.
    ASSERT_TRUE(run_cache_pass(cache, &a, 1, opts, opts.recipe_base_va, &probe, nullptr, &err)) << err;
    EXPECT_EQ(probe.stage_calls, 4u);
    EXPECT_EQ(probe.last_off, SCAL_PASS_LIST_PAIR_BYTES);
    EXPECT_EQ(cache.hits(), 1u);
}

TEST(ScalListCacheHost, FastAndLegacyArmsShareHitAndEvictionOutcomes) {
    expect_hit_and_eviction(false);
    expect_hit_and_eviction(true);
}

TEST(ScalListCacheHost, ListKeyFastKnobDefaultOnAndOptOut) {
    // Pure parse: default ON since h1385; OFF only for exactly "0" (nullptr,
    // empty, "1", "yes", "00" and "false" are all ON).
    EXPECT_TRUE(scal_list_key_fast_value_on(nullptr));
    EXPECT_TRUE(scal_list_key_fast_value_on(""));
    EXPECT_FALSE(scal_list_key_fast_value_on("0"));
    EXPECT_TRUE(scal_list_key_fast_value_on("1"));
    EXPECT_TRUE(scal_list_key_fast_value_on("yes"));
    EXPECT_TRUE(scal_list_key_fast_value_on("00"));
    EXPECT_TRUE(scal_list_key_fast_value_on("false"));

    // Through the process knob (env_writer resets the tables; reset() is the
    // explicit re-read).
    env_writer::unsetenv("GGML_GAUDI_LIST_KEY_FAST");
    scal_pass_knobs::instance().reset();
    EXPECT_TRUE(scal_pass_knobs::instance().list_key_fast());

    env_writer::setenv("GGML_GAUDI_LIST_KEY_FAST", "", 1);
    EXPECT_TRUE(scal_pass_knobs::instance().list_key_fast());
    env_writer::setenv("GGML_GAUDI_LIST_KEY_FAST", "0", 1);
    EXPECT_FALSE(scal_pass_knobs::instance().list_key_fast());
    env_writer::setenv("GGML_GAUDI_LIST_KEY_FAST", "1", 1);
    EXPECT_TRUE(scal_pass_knobs::instance().list_key_fast());
    scal_pass_knobs::instance().reset();
    EXPECT_TRUE(scal_pass_knobs::instance().list_key_fast());
    env_writer::setenv("GGML_GAUDI_LIST_KEY_FAST", "00", 1);
    EXPECT_TRUE(scal_pass_knobs::instance().list_key_fast());

    env_writer::unsetenv("GGML_GAUDI_LIST_KEY_FAST");
    scal_pass_knobs::instance().reset();
    EXPECT_TRUE(scal_pass_knobs::instance().list_key_fast());
}

// ---------------------------------------------------------------------------
// R11: the pending-pass bookkeeping, device-free. Depth 1 is the shipped
// one-pass queue; depth 2 is the scal launch queue. These tests pin the four
// rules the launcher's depth-2 flush relies on: the depth bound (retire the
// oldest), the range test over EVERY pending pass, retire-all, and the wrap-safe
// sequence-completion rule (R5).
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// h1331: the device-advanced sequence word. Depth 2 uses ONE flat word that the
// pass's closing chunk advances on the device; the host keeps its own counter in
// lockstep and writes the word only when the device is idle. Depth 1 keeps the
// host per-pass store and emits no advancing chunk. These pin the launcher's
// rules (gaudi-pass-queue.h) without a device.
// ---------------------------------------------------------------------------

TEST(SeqWordHost, OnlyDepth2IsDeviceAdvanced) {
    EXPECT_FALSE(seq_word_device_advanced(1));
    EXPECT_TRUE(seq_word_device_advanced(2));
}

TEST(SeqWordHost, Depth1EmitsNoAdvancingChunk) {
    // The advancing chunk exists only under the device-advanced depth. Depth 1
    // stores the host counter itself (every pass), so it must never emit one.
    EXPECT_FALSE(seq_word_device_advanced(1));
    EXPECT_TRUE(seq_word_host_store(1, 0));  // the per-pass host store
    EXPECT_TRUE(seq_word_host_store(1, 1));
}

TEST(SeqWordHost, HostStoresOnlyWhenTheDeviceIsIdleAtDepth2) {
    // Depth 1 stores every pass, whatever is pending.
    EXPECT_TRUE(seq_word_host_store(1, 0));
    EXPECT_TRUE(seq_word_host_store(1, 1));
    EXPECT_TRUE(seq_word_host_store(1, 2));
    // Depth 2 stores at init (nothing pending) and at a resync after a drain;
    // never while a pass is in flight (its closing chunk will advance instead).
    EXPECT_TRUE(seq_word_host_store(2, 0));
    EXPECT_FALSE(seq_word_host_store(2, 1));
    EXPECT_FALSE(seq_word_host_store(2, 2));
}

TEST(SeqWordHost, TheNextValueIsOneMoreThanTheLastCommittedPass) {
    EXPECT_EQ(seq_word_next(0), 1);  // pass 1 reads the initialised start value
    EXPECT_EQ(seq_word_next(1), 2);
    EXPECT_EQ(seq_word_next(41), 42);
    // Wrap is the same modular 32-bit counter the device and the waits use.
    EXPECT_EQ(seq_word_next(std::numeric_limits<int32_t>::max()), std::numeric_limits<int32_t>::min());
}

TEST(SeqWordHost, HostAndDeviceCountersStayInLockstep) {
    // The device word after `runs` advances is start + runs; the host's next()
    // must equal it once every committed pass has run. Simulate a run of passes
    // with one pass in flight (depth 2) and check the invariant at every step.
    int32_t  device_word = seq_word_next(0);  // the host wrote the start value once
    uint64_t committed   = 0;                 // host: passes whose submit succeeded
    for (uint64_t pass = 1; pass <= 1000; pass++) {
        // Before the pass runs, the device word holds exactly the value it will
        // publish: advanced by the previous pass, or written at init.
        ASSERT_EQ(device_word, seq_word_next((int32_t) committed)) << "pass " << pass;
        // The pass reads it; its closing chunk advances the device word.
        device_word = seq_word_next(device_word);
        // The host commits the pass after its submit succeeds.
        committed++;
        ASSERT_EQ(device_word, seq_word_next((int32_t) committed)) << "pass " << pass;
    }
}

TEST(SeqWordHost, RefusedAndFailedPassesResyncSafely) {
    // The launcher's depth-2 rules, modelled:
    //   * init: host writes seq_word_next(0) once;
    //   * before a pass: if seq_word_host_store(depth, pending) the host rewrites
    //     the pass value (idempotent when it already holds it);
    //   * a refused submit: no host commit, no device advance;
    //   * a submitted pass: host commits; its closing chunk advances the device;
    //   * a failed/drained pass: the advance may or may not have run, so the
    //     next idle flush rewrites committed+1 and the invariant is restored.
    const uint32_t depth        = 2;
    int32_t        device_word  = seq_word_next(0);
    int32_t        committed    = 0;
    auto begin_pass = [&](size_t pending) {
        const int32_t target = seq_word_next(committed);
        if (seq_word_host_store(depth, pending)) {
            device_word = target;
        }
        return target;
    };
    auto commit         = [&]() { committed++; };
    auto device_advance = [&]() { device_word = seq_word_next(device_word); };

    // Pass 1: idle -> the host writes 1; the pass runs and advances; commit.
    EXPECT_EQ(1, begin_pass(0));
    EXPECT_EQ(1, device_word);
    device_advance();
    commit();
    EXPECT_EQ(2, device_word);

    // Pass 2: one in flight -> no host store (the advance already set 2); REFUSED
    // before submit: no advance, no commit. The word stays where the last pass
    // left it.
    EXPECT_EQ(2, begin_pass(1));
    EXPECT_EQ(2, device_word);
    EXPECT_EQ(1, committed);

    // Pass 2 retried while idle: the host rewrites 2 (idempotent resync), then
    // the pass runs and advances.
    EXPECT_EQ(2, begin_pass(0));
    device_advance();
    commit();
    EXPECT_EQ(3, device_word);

    // Pass 3 SUBMITS (commit) but its wait FAILS, so the drain leaves the device
    // having run 0 or 1 advance. Either way the next idle flush rewrites
    // committed+1 and the invariant holds.
    EXPECT_EQ(3, begin_pass(1));  // the previous advance set 3
    commit();                     // the submit succeeded
    device_word = 7;              // worst case: the word diverged out of band
    EXPECT_EQ(4, begin_pass(0));  // idle resync rewrites the pass value
    EXPECT_EQ(4, device_word);
    EXPECT_EQ(seq_word_next(committed), device_word);
}

TEST(PassQueueHost, PushThenRetireOldestKeepsTheDepthBound) {
    pending_pass_queue q(2);
    EXPECT_EQ(q.depth(), 2u);
    EXPECT_TRUE(q.empty());

    pending_pass p0;
    p0.pass_no = 10;
    EXPECT_FALSE(q.push(std::move(p0)));  // 1 <= 2: within the bound
    pending_pass p1;
    p1.pass_no = 11;
    EXPECT_FALSE(q.push(std::move(p1)));  // 2 <= 2
    pending_pass p2;
    p2.pass_no = 12;
    EXPECT_TRUE(q.push(std::move(p2)));   // 3 > 2: the caller must retire
    EXPECT_EQ(q.size(), 3u);

    EXPECT_EQ(q.oldest().pass_no, 10u);
    q.pop_oldest();
    EXPECT_EQ(q.size(), 2u);
    EXPECT_EQ(q.oldest().pass_no, 11u);
    q.pop_oldest();
    EXPECT_EQ(q.oldest().pass_no, 12u);
    q.pop_oldest();
    EXPECT_TRUE(q.empty());

    // Depth 1: one entry, then over.
    pending_pass_queue one(1);
    pending_pass       a;
    a.pass_no = 1;
    EXPECT_FALSE(one.push(std::move(a)));
    pending_pass b;
    b.pass_no = 2;
    EXPECT_TRUE(one.push(std::move(b)));
    one.clear();
    EXPECT_TRUE(one.empty());
}

TEST(PassQueueHost, RangeTouchingAnyPendingPassIsReported) {
    pending_pass_queue q(2);
    pending_pass       a;
    a.pass_no = 0;
    a.ranges.push_back({ 0x1000, 0x1100 });
    q.push(std::move(a));
    pending_pass b;
    b.pass_no = 1;
    b.ranges.push_back({ 0x5000, 0x5100 });
    q.push(std::move(b));

    // A hit in the OLDER pass, the newer pass and the overlap edges.
    EXPECT_TRUE(q.touches(0x1080, 0x10));    // inside pass 0
    EXPECT_TRUE(q.touches(0x5080, 0x10));    // inside pass 1
    EXPECT_TRUE(q.touches(0x0F00, 0x200));   // straddles pass 0's lo edge
    EXPECT_TRUE(q.touches(0x50F0, 0x20));    // straddles pass 1's hi edge
    EXPECT_TRUE(q.touches(0x4000, 0x2000));  // spans both
    // Half-open rule: hi is exclusive, an adjacent range does not touch.
    EXPECT_FALSE(q.touches(0x1100, 0x10));
    EXPECT_FALSE(q.touches(0x5100, 0x10));
    EXPECT_FALSE(q.touches(0x2000, 0x10));
    EXPECT_FALSE(q.touches(0x1000, 0));  // a zero-length access touches nothing

    q.pop_oldest();  // pass 0 retired: its range is no longer reported
    EXPECT_FALSE(q.touches(0x1080, 0x10));
    EXPECT_TRUE(q.touches(0x5080, 0x10));
}

TEST(PassQueueHost, RetireAllEmptiesEveryPendingPass) {
    pending_pass_queue q(2);
    pending_pass       a;
    a.pass_no = 7;
    q.push(std::move(a));
    pending_pass b;
    b.pass_no = 8;
    q.push(std::move(b));
    EXPECT_EQ(q.size(), 2u);

    size_t retired = 0;
    while (!q.empty()) {
        const pending_pass & p = q.oldest();
        EXPECT_EQ(p.pass_no, 7u + retired);  // oldest first
        q.pop_oldest();
        retired++;
    }
    EXPECT_EQ(retired, 2u);
    EXPECT_TRUE(q.empty());
    EXPECT_FALSE(q.touches(0, 0xFFFFFFFFull));
}

TEST(PassQueueHost, SequenceCompletionIsReachedOrPassed) {
    // Exact, ahead by one, behind by one.
    EXPECT_TRUE(pending_pass_queue::completed(5, 5));
    EXPECT_TRUE(pending_pass_queue::completed(6, 5));
    EXPECT_TRUE(pending_pass_queue::completed(100, 5));
    EXPECT_FALSE(pending_pass_queue::completed(4, 5));
    EXPECT_FALSE(pending_pass_queue::completed(0, 5));
    // The constant-flag protocol's target (1): a 0 has not reached it.
    EXPECT_FALSE(pending_pass_queue::completed(0, 1));
    EXPECT_TRUE(pending_pass_queue::completed(1, 1));
    // The host page may show a NEWER pass's sequence, which implies the older
    // target is complete.
    EXPECT_TRUE(pending_pass_queue::completed(11, 10));
}

TEST(PassQueueHost, SequenceCompletionHandlesTheWrap) {
    const int32_t max = std::numeric_limits<int32_t>::max();
    const int32_t min = std::numeric_limits<int32_t>::min();
    // target = INT32_MAX, observed = the next sequence (wrapped to INT32_MIN).
    EXPECT_TRUE(pending_pass_queue::completed(min, max));
    // target = INT32_MAX, observed one BEHIND must not complete.
    EXPECT_FALSE(pending_pass_queue::completed(max - 1, max));
    // target = INT32_MIN, observed = INT32_MIN + 1 (ahead).
    EXPECT_TRUE(pending_pass_queue::completed(min + 1, min));
    // target wrapped just past INT32_MAX: observed a few steps into the new
    // cycle is ahead, and completes.
    EXPECT_TRUE(pending_pass_queue::completed(min + 5, max));
    // ... but an observed 2^30 behind is still "behind" (the modular window).
    EXPECT_FALSE(pending_pass_queue::completed(0, (int32_t) 0x40000001));
}

// ---------------------------------------------------------------------------
// h1331: L10 under the launch queue, device-free. With the single flat mailbox
// and the device-advanced sequence word a graph's chunk list (word addresses,
// sequence-word address, CB bytes) is identical for every pass, so the table key
// is the graph key itself -- ONE entry per graph, exactly as at depth 1. (The old
// per-parity salted key stored every graph twice, which is what overflowed the
// CB arena and cleared the cache on the 27B.)
// ---------------------------------------------------------------------------

TEST(PassCacheKeyHost, TheTableKeyIsTheGraphKeyAtEveryDepth) {
    const uint64_t keys[] = { 0ull, 1ull, 0xdeadbeefull, 0x00c0ffee12345678ull, ~0ull };
    for (uint64_t k : keys) {
        EXPECT_EQ(pass_cache_table_key(k), k) << "graph key " << k;
    }
}

TEST(PassCacheKeyHost, AGraphHasExactlyOneEntry) {
    std::unordered_map<uint64_t, int> table;  // table key -> entry id
    const uint64_t graph = 0xabc0000000001234ull;
    // Every pass of the graph, whatever its number, looks up and stores the
    // same key.
    for (uint64_t pass = 0; pass < 1000; pass++) {
        table[pass_cache_table_key(graph)] = (int) pass;
    }
    EXPECT_EQ(table.size(), 1u);
    EXPECT_EQ(table.count(pass_cache_table_key(graph)), 1u);
    // A different graph never selects it (the graph fold is the base).
    EXPECT_EQ(table.count(pass_cache_table_key(graph ^ 1ull)), 0u);
}

// h1337 Item 0: ONE program carries a TPC list AND an MME list. This pins the
// emitted scheduler-program bytes for the smallest case (one TPC list, one MME
// list) -- not a field-by-field decode, the whole array -- so a change to the
// merged program shape (a packet added, a field moved, the target or a group
// byte changed) fails here. The layout for one TPC chunk on engine 0, one MME
// list at after_chunks = 1, recipe bases TPC 0x10000 / MME 0x1001600152008000,
// list core 0x90010000:
//   MME UPDATE_RECIPE_BASE_V2 {idx 0,2} group MME     24 B
//   TPC UPDATE_RECIPE_BASE_V2 {idx 0}   group TPC     16 B
//   sched NOP                                          8 B
//   ALLOC_BARRIER_V2 {MME,TPC} target 30              12 B
//   TPC dispatch                                       12 B
//   MME dispatch                                       12 B
//   DISPATCH_BARRIER {MME,TPC}                          8 B
// = 92 B.
TEST_F(ScalStreamTest, ScalTpcPassMmeInPassPinsTheMergedProgramBytes) {
    constexpr uint64_t tpc_base  = 0x10000u;
    constexpr uint64_t mme_base  = 0x1001600152008000ull;
    constexpr uint32_t list_core = 0x90010000u;
    scal_pass_chunk    chunk     = { tpc_base + 0x40u, 24u, tpc_qid(0) };
    scal_pass_opts     opts{};
    opts.recipe_base_va        = tpc_base;
    opts.list_end              = scal_pass_list_end::switch_cq;  // the pass default (h1337: one variable)
    opts.bracket               = scal_pass_bracket::launch;      // the 92-B (barriered) case
    auto & mme = opts.mmes.emplace_back();
    mme.recipe_base_va    = mme_base;
    mme.cb_va_offset      = 0x820;
    mme.cb_size           = 768;
    mme.recipe_base_index = 0;  // RECIPE_IDX_PATCHING
    mme.static_chunks     = 2;
    mme.eng_offset_chunks = 1;
    mme.after_chunks      = 1;  // the MME rides after the (one) cast chunk

    std::vector<uint8_t> area(16384, 0);
    std::vector<uint8_t> program(SCAL_PASS_PROGRAM_LIMIT, 0);
    scal_tpc_pass_plan   plan;
    std::string          err;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(&chunk, 1, opts, area.data(), (uint32_t) area.size(),
                                                 list_core, program.data(), (uint32_t) program.size(), &plan, &err))
        << err;
    ASSERT_EQ(plan.n_programs, 1u);
    ASSERT_EQ(plan.program_bytes, 92u);
    EXPECT_EQ(plan.n_lists, 2u);  // one TPC list + the MME dispatch
    EXPECT_EQ(plan.list_end, scal_pass_list_end::switch_cq);  // reported from o.list_end
    EXPECT_EQ(plan.bracket, scal_pass_bracket::launch);       // reported from o.bracket

    const uint32_t expect[23] = {
        0x00200149u, 0x00000000u, 0x52008000u, 0x10016001u, 0x52008000u, 0x10016001u,  // MME recipe base
        0x00000129u, 0x00000001u, 0x00010000u, 0x00000000u,                            // TPC recipe base
        0x00000025u, 0x00000000u,                                                      // sched NOP
        0x21803C06u, 0x00000100u, 0x00000001u,                                         // alloc {MME,TPC} target 30
        0x0000C407u, 0x00000001u, 0x90010000u,                                         // TPC dispatch
        0x0000C007u, 0x00010001u, 0x90010200u,                                         // MME dispatch
        0x02000003u, 0x00000100u,                                                      // dispatch barrier
    };
    for (uint32_t i = 0; i < 23; i++) {
        uint32_t got = 0;
        memcpy(&got, program.data() + 4u * i, sizeof(got));
        EXPECT_EQ(got, expect[i]) << "program dword " << i;
    }

    // The TPC static list's TAIL is the end o.list_end names. TPC list 0's
    // static chunk starts at area + 256; with one 8-B descriptor the tail begins
    // at +12. switch_cq end: a switch NOP (ECB_CMD_NOP=1 | switch bit 8 = 0x101)
    // then a filler NOP (pad 59 dwords = 0x7601). The merged branch must not
    // force the padding end (h1337; the padding end froze the production pass).
    uint32_t tpc_tail = 0, tpc_fill = 0;
    const uint8_t * tpc_stat = area.data() + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
    memcpy(&tpc_tail, tpc_stat + 12, sizeof(tpc_tail));
    memcpy(&tpc_fill, tpc_stat + 16, sizeof(tpc_fill));
    EXPECT_EQ(tpc_tail, ecb_nop_word(/*pad=*/0, /*switch_cq=*/true, 0, false));   // 0x101
    EXPECT_EQ(tpc_tail, 0x101u);
    EXPECT_EQ(tpc_fill, ecb_nop_word(/*pad=*/59, /*switch_cq=*/false, 0, false)); // 0x7601

    // The MME list pair is past the one TPC pair: a 256-B dynamic shell and a
    // 512-B static PAIR, i.e. TWO 256-B lists (build_static_pair_2chunk writes
    // one descriptor per 256-B chunk), so each is decoded on its own. Their
    // descriptors point at the MME CB chunks (0x820 / 0xC20).
    const uint8_t * mme_stat = area.data() + SCAL_PASS_LIST_PAIR_BYTES + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
    const auto      d0       = decode_static_list(mme_stat);
    const auto      d1       = decode_static_list(mme_stat + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE);
    ASSERT_EQ(d0.size(), 1u);
    ASSERT_EQ(d1.size(), 1u);
    EXPECT_EQ(d0[0].cb_size, 768u);
    EXPECT_EQ(d0[0].addr_index, 0u);
    EXPECT_EQ(d0[0].addr_offset, 0x820u);
    EXPECT_EQ(d0[0].cpu_index, 0u);
    EXPECT_EQ(d1[0].cb_size, 768u);
    EXPECT_EQ(d1[0].addr_offset, 0xC20u);
    EXPECT_EQ(d1[0].cpu_index, 1u);
}

// h1357: the merged program is a pure function of the chunks and `opts.mmes`.
// Building the same pass twice must be byte-identical in BOTH the scheduler
// program and the list area -- the premise a stored-and-replayed MME pass rests
// on (the replay restores the same opts and chunks the build used).
TEST_F(ScalStreamTest, ScalTpcPassMmeInPassBuildsByteIdenticalTwice) {
    constexpr uint64_t tpc_base  = 0x10000u;
    constexpr uint64_t mme_base  = 0x1001600152008000ull;
    constexpr uint32_t list_core = 0x90010000u;
    scal_pass_chunk    chunks[3] = { { tpc_base + 0x40u, 24u, tpc_qid(0) },
                                     { tpc_base + 0x80u, 24u, tpc_qid(1) },
                                     { tpc_base + 0xC0u, 24u, tpc_qid(0) } };
    scal_pass_opts     opts{};
    opts.recipe_base_va        = tpc_base;
    opts.list_end              = scal_pass_list_end::switch_cq;
    opts.bracket               = scal_pass_bracket::launch;
    auto & mme = opts.mmes.emplace_back();
    mme.recipe_base_va    = mme_base;
    mme.cb_va_offset      = 0x820;
    mme.cb_size           = 768;
    mme.recipe_base_index = 0;
    mme.static_chunks     = 2;
    mme.eng_offset_chunks = 1;
    mme.after_chunks      = 2;  // after the two cast chunks

    std::vector<uint8_t> area_a(16384, 0), area_b(16384, 0);
    std::vector<uint8_t> prog_a(SCAL_PASS_PROGRAM_LIMIT, 0), prog_b(SCAL_PASS_PROGRAM_LIMIT, 0);
    scal_tpc_pass_plan   plan_a, plan_b;
    std::string          err_a, err_b;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks, 3, opts, area_a.data(), (uint32_t) area_a.size(),
                                                 list_core, prog_a.data(), (uint32_t) prog_a.size(), &plan_a, &err_a))
        << err_a;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks, 3, opts, area_b.data(), (uint32_t) area_b.size(),
                                                 list_core, prog_b.data(), (uint32_t) prog_b.size(), &plan_b, &err_b))
        << err_b;

    EXPECT_EQ(plan_a.program_bytes, plan_b.program_bytes);
    EXPECT_EQ(plan_a.n_lists, plan_b.n_lists);
    EXPECT_EQ(plan_a.n_programs, plan_b.n_programs);
    ASSERT_EQ(prog_a, prog_b) << "the merged scheduler program must be byte-identical";
    ASSERT_EQ(area_a, area_b) << "the list area must be byte-identical";
}

// h1337: the padding-end case kept as the A/B control. The same merged pass
// built with `pad` ends the TPC static list with ONE padding NOP (pad 60 dwords,
// switch off = 0x7801) instead of the switch NOP + filler, and reports pad.
TEST_F(ScalStreamTest, ScalTpcPassMmeInPassPadEndTail) {
    constexpr uint64_t tpc_base  = 0x10000u;
    constexpr uint64_t mme_base  = 0x1001600152008000ull;
    constexpr uint32_t list_core = 0x90010000u;
    scal_pass_chunk    chunk     = { tpc_base + 0x40u, 24u, tpc_qid(0) };
    scal_pass_opts     opts{};
    opts.recipe_base_va        = tpc_base;
    opts.list_end              = scal_pass_list_end::pad;
    opts.bracket               = scal_pass_bracket::launch;  // hold the bracket: the ONE variable here is the end
    auto & mme = opts.mmes.emplace_back();
    mme.recipe_base_va    = mme_base;
    mme.cb_va_offset      = 0x820;
    mme.cb_size           = 768;
    mme.static_chunks     = 2;
    mme.eng_offset_chunks = 1;
    mme.after_chunks      = 1;

    std::vector<uint8_t> area(16384, 0);
    std::vector<uint8_t> program(SCAL_PASS_PROGRAM_LIMIT, 0);
    scal_tpc_pass_plan   plan;
    std::string          err;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(&chunk, 1, opts, area.data(), (uint32_t) area.size(),
                                                 list_core, program.data(), (uint32_t) program.size(), &plan, &err))
        << err;
    ASSERT_EQ(plan.program_bytes, 92u);  // the program is independent of the list end
    EXPECT_EQ(plan.list_end, scal_pass_list_end::pad);
    uint32_t tpc_tail = 0;
    memcpy(&tpc_tail, area.data() + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE + 12, sizeof(tpc_tail));
    EXPECT_EQ(tpc_tail, ecb_nop_word(/*pad=*/60, /*switch_cq=*/false, 0, false));  // 0x7801
    EXPECT_EQ(tpc_tail, 0x7801u);
}

// h1337 leg 4: the barrier-less (`none`, the pass default) merged program. No
// alloc barrier, no dispatch barrier: the MME recipe base (24 B), the TPC recipe
// base (16 B), the sched NOP (8 B) and one 12-B dispatch per list -> 72 B for one
// TPC list + one MME list. This pins the whole array so the `none` case cannot
// silently grow a barrier.
TEST_F(ScalStreamTest, ScalTpcPassMmeInPassNoBracketPinsTheBarrierlessProgram) {
    constexpr uint64_t tpc_base  = 0x10000u;
    constexpr uint64_t mme_base  = 0x1001600152008000ull;
    constexpr uint32_t list_core = 0x90010000u;
    scal_pass_chunk    chunk     = { tpc_base + 0x40u, 24u, tpc_qid(0) };
    scal_pass_opts     opts{};
    opts.recipe_base_va        = tpc_base;
    opts.list_end              = scal_pass_list_end::switch_cq;
    opts.bracket               = scal_pass_bracket::none;
    auto & mme = opts.mmes.emplace_back();
    mme.recipe_base_va    = mme_base;
    mme.cb_va_offset      = 0x820;
    mme.cb_size           = 768;
    mme.recipe_base_index = 0;
    mme.static_chunks     = 2;
    mme.eng_offset_chunks = 1;
    mme.after_chunks      = 1;

    std::vector<uint8_t> area(16384, 0);
    std::vector<uint8_t> program(SCAL_PASS_PROGRAM_LIMIT, 0);
    scal_tpc_pass_plan   plan;
    std::string          err;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(&chunk, 1, opts, area.data(), (uint32_t) area.size(),
                                                 list_core, program.data(), (uint32_t) program.size(), &plan, &err))
        << err;
    ASSERT_EQ(plan.n_programs, 1u);
    ASSERT_EQ(plan.program_bytes, 72u);
    EXPECT_EQ(plan.bracket, scal_pass_bracket::none);

    const uint32_t expect[18] = {
        0x00200149u, 0x00000000u, 0x52008000u, 0x10016001u, 0x52008000u, 0x10016001u,  // MME recipe base
        0x00000129u, 0x00000001u, 0x00010000u, 0x00000000u,                            // TPC recipe base
        0x00000025u, 0x00000000u,                                                      // sched NOP (no alloc barrier)
        0x0000C407u, 0x00000001u, 0x90010000u,                                         // TPC dispatch
        0x0000C007u, 0x00010001u, 0x90010200u,                                         // MME dispatch (no dispatch barrier)
    };
    for (uint32_t i = 0; i < 18; i++) {
        uint32_t got = 0;
        memcpy(&got, program.data() + 4u * i, sizeof(got));
        EXPECT_EQ(got, expect[i]) << "program dword " << i;
    }
}

// h1337 Item 0: with the MME absent the builder takes the pre-change path
// byte for byte. Pin the TPC-only program for the same one-chunk pass; it is
// the UPDATE_RECIPE_BASE_V2 + NOP + one 12-B dispatch (36 B) every existing
// pin already assumes, so the merged branch cannot have moved it.
TEST_F(ScalStreamTest, ScalTpcPassMmeAbsentKeepsTheTpcOnlyProgramBytes) {
    constexpr uint64_t base      = 0x10000u;
    constexpr uint32_t list_core = 0x90010000u;
    scal_pass_chunk    chunk     = { base + 0x40u, 24u, tpc_qid(0) };
    scal_pass_opts     opts{};
    opts.recipe_base_va = base;
    opts.list_end       = scal_pass_list_end::pad;
    // opts.mmes stays empty (the default).

    std::vector<uint8_t> area(16384, 0);
    std::vector<uint8_t> program(SCAL_PASS_PROGRAM_LIMIT, 0);
    scal_tpc_pass_plan   plan;
    std::string          err;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(&chunk, 1, opts, area.data(), (uint32_t) area.size(),
                                                 list_core, program.data(), (uint32_t) program.size(), &plan, &err))
        << err;
    ASSERT_EQ(plan.program_bytes, 36u);
    const uint32_t expect[9] = { 0x00000129u, 0x00000001u, 0x00010000u, 0x00000000u,
                                 0x00000025u, 0x00000000u,
                                 0x0000C407u, 0x00000001u, 0x90010000u };
    for (uint32_t i = 0; i < 9; i++) {
        uint32_t got = 0;
        memcpy(&got, program.data() + 4u * i, sizeof(got));
        EXPECT_EQ(got, expect[i]) << "program dword " << i;
    }
}

// h1337 Item 3: the PER-OP merged program with the dependency: header (48),
// two object-reset LBWs, three monitor re-arm LBWs, then the dispatches. The
// unit case is one cast + one widen + one trim (three TPC lists on three
// engines) + the MME => 39 dwords = 156 B. This pins the whole array (packet
// count, order, addresses and values), so a dropped reset, a skipped re-arm or
// a moved packet fails here.
TEST_F(ScalStreamTest, ScalTpcPassMmeInPassPerOpResetsAndArms) {
    constexpr uint64_t tpc_base  = 0x10000u;
    constexpr uint64_t mme_base  = 0x1001600152008000ull;
    constexpr uint32_t list_core = 0x90010000u;
    scal_pass_chunk    chunks[3] = {
        // Under parts_hint=1 the cast, the widen and the trim all run on ONE
        // engine: the split rule then starts a new list per repeated engine, so
        // three lists (three dispatches) plus the MME = four dispatches.
        { tpc_base + 0x40u, 24u, tpc_qid(0) },  // the cast (engine 0)
        { tpc_base + 0x80u, 24u, tpc_qid(0) },  // the widen (engine 0)
        { tpc_base + 0xC0u, 24u, tpc_qid(0) },  // the trim (engine 0)
    };
    scal_pass_opts opts{};
    opts.recipe_base_va        = tpc_base;
    opts.list_end              = scal_pass_list_end::switch_cq;
    opts.bracket               = scal_pass_bracket::none;  // 156-B barrier-less unit case
    auto & mme = opts.mmes.emplace_back();
    mme.recipe_base_va    = mme_base;
    mme.cb_va_offset      = 0x820;
    mme.cb_size           = 776;  // the fenced CB (768 + 8)
    mme.recipe_base_index = 0;
    mme.static_chunks     = 2;
    mme.eng_offset_chunks = 1;
    mme.after_chunks      = 1;  // the MME rides after the cast
    mme.n_reset           = 2;
    mme.reset[0]          = { 0xFC101000u, 0u };  // MME object 0x400 -> 0
    mme.reset[1]          = { 0xFC101004u, 0u };  // cast object 0x401 -> 0
    mme.n_arm             = 3;
    mme.arm[0]            = { 0xFC10F450u, 0x2FD80u };  // mon 1300: 0x401 target 1
    mme.arm[1]            = { 0xFC10F454u, 0x2FD80u };  // mon 1301
    mme.arm[2]            = { 0xFC10F458u, 0x4FE80u };  // mon 1302: 0x400 target 2

    std::vector<uint8_t> area(16384, 0);
    std::vector<uint8_t> program(SCAL_PASS_PROGRAM_LIMIT, 0);
    scal_tpc_pass_plan   plan;
    std::string          err;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks, 3, opts, area.data(), (uint32_t) area.size(),
                                                 list_core, program.data(), (uint32_t) program.size(), &plan, &err))
        << err;
    ASSERT_EQ(plan.n_programs, 1u);
    ASSERT_EQ(plan.program_bytes, 156u);
    ASSERT_EQ(plan.n_lists, 4u);  // 3 TPC lists + the MME dispatch

    const uint32_t expect[39] = {
        0x00200149u, 0x00000000u, 0x52008000u, 0x10016001u, 0x52008000u, 0x10016001u,  // MME recipe base
        0x00000129u, 0x00000001u, 0x00010000u, 0x00000000u,                            // TPC recipe base
        0x00000025u, 0x00000000u,                                                      // sched NOP
        0x00000001u, 0xFC101000u, 0x00000000u,                                         // reset MME object 0x400
        0x00000001u, 0xFC101004u, 0x00000000u,                                         // reset cast object 0x401
        0x00000001u, 0xFC10F450u, 0x0002FD80u,                                         // re-arm monitor 1300
        0x00000001u, 0xFC10F454u, 0x0002FD80u,                                         // re-arm monitor 1301
        0x00000001u, 0xFC10F458u, 0x0004FE80u,                                         // re-arm monitor 1302
        0x0000C407u, 0x00000001u, 0x90010000u,                                         // cast dispatch (list 0)
        0x0000C007u, 0x00010001u, 0x90010600u,                                         // MME dispatch (after list 0)
        0x0000C407u, 0x00000001u, 0x90010200u,                                         // widen dispatch (list 1)
        0x0000C407u, 0x00000001u, 0x90010400u,                                         // trim dispatch (list 2)
    };
    for (uint32_t i = 0; i < 39; i++) {
        uint32_t got = 0;
        memcpy(&got, program.data() + 4u * i, sizeof(got));
        EXPECT_EQ(got, expect[i]) << "program dword " << i;
    }
}

// h1337 Item 3: the ONE-TIME arming program. Three monitors, scal's configure
// order (config, payload addr lo, hi, data, arm) = 15 LBW_WRITEs = 180 B. Each
// LBW's opcode/address/value are checked so the packet count, order and
// addresses cannot drift.
TEST(ScalTpcPassArm, PinsFifteenLbwsForThreeMonitors) {
    using namespace ggml::gaudi;
    scal_pass_mme::mme_mon mons[3] = {
        { 1300u, 0x1000007ffc0ca2dcull, 0x2FD80u },
        { 1301u, 0x1000007ffc4ca2dcull, 0x2FD80u },
        { 1302u, 0x1000007ffc00a2dcull, 0x4FE80u },
    };
    uint8_t  out[256] = {};
    const uint32_t n   = scal_tpc_pass_build_arm(mons, 3, out, sizeof(out));
    ASSERT_EQ(n, 15u * SCAL_PASS_LBW_WRITE_BYTES);
    for (uint32_t mi = 0; mi < 3; mi++) {
        const uint32_t exp_addr[5] = {
            (uint32_t) (smsync::mon_addr(0, mons[mi].id, smsync::mon_reg::config) & 0xFFFFFFFFull),
            (uint32_t) (smsync::mon_addr(0, mons[mi].id, smsync::mon_reg::pay_addrl) & 0xFFFFFFFFull),
            (uint32_t) (smsync::mon_addr(0, mons[mi].id, smsync::mon_reg::pay_addrh) & 0xFFFFFFFFull),
            (uint32_t) (smsync::mon_addr(0, mons[mi].id, smsync::mon_reg::pay_data) & 0xFFFFFFFFull),
            (uint32_t) (smsync::mon_addr(0, mons[mi].id, smsync::mon_reg::arm) & 0xFFFFFFFFull),
        };
        const uint32_t exp_val[5] = { 0u, (uint32_t) (mons[mi].pay & 0xFFFFFFFFull),
                                      (uint32_t) (mons[mi].pay >> 32), 1u, mons[mi].arm_word };
        for (uint32_t r = 0; r < 5; r++) {
            const uint32_t base = (mi * 5u + r) * SCAL_PASS_LBW_WRITE_BYTES;
            uint32_t       w0 = 0, w1 = 0, w2 = 0;
            memcpy(&w0, out + base, 4);
            memcpy(&w1, out + base + 4, 4);
            memcpy(&w2, out + base + 8, 4);
            EXPECT_EQ(w0 & 0x1Fu, 1u) << "mon " << mi << " reg " << r;  // SCHED_CMD_LBW_WRITE
            EXPECT_EQ(w1, exp_addr[r]) << "mon " << mi << " reg " << r;
            EXPECT_EQ(w2, exp_val[r]) << "mon " << mi << " reg " << r;
        }
    }
}

// h1337 Item 3: the widen's head fence. A builder that carries packet_fence{id 3,
// target 1, dec 1} (8 B) as its first packet, passed to build_program, yields a
// layout whose descriptor offsets are shifted by exactly 8 and a body of the
// same size — i.e. the prepend is transparent to the per-partition patches.
TEST(ScalTpcPassWidenFence, HeadFenceShiftsTheProgramBy8) {
    using namespace ggml::gaudi;
    tpc::desc      d{};
    cb::builder    plain;
    const tpc::program_layout lp = tpc::build_program(plain, d, 0x1000, nullptr, /*pulses*/ 0, true);
    cb::builder    fenced;
    fenced.fence(3, 1, 1, cb::barrier::msg);  // the widen's head fence
    const tpc::program_layout lf = tpc::build_program(fenced, d, 0x1000, nullptr, /*pulses*/ 0, true);
    uint32_t w0 = 0, w1 = 0;
    memcpy(&w0, fenced.bytes().data(), 4);
    memcpy(&w1, fenced.bytes().data() + 4, 4);
    EXPECT_EQ(w0, 0xC0010001u);  // packet_fence cfg: dec 1 | target 1 << 16 | id 3 << 30
    EXPECT_EQ(w1, 0x88000000u);  // ctl: PACKET_FENCE(8) << 24 | msg_barrier
    EXPECT_EQ(lf.bytes, lp.bytes);        // the body is unchanged
    EXPECT_EQ(lf.t0, lp.t0 + 8);
    EXPECT_EQ(lf.bulk, lp.bulk + 8);
    EXPECT_EQ(fenced.bytes().size(), plain.bytes().size() + 8);
}

// h1337 Item 3 fix: the so.message patch decision. The S26 ordering-fence path
// writes it; the armed MME cast writes it with no fence (the fix); the default
// path (no fence, no cast) writes nothing. This is the exact decision the
// launcher applies at the per-partition CB patch.
TEST(ScalTpcPassCastSoMsg, WrittenForTheArmedCastWithoutTheFence) {
    // (order_fence, order_so_write, order_signal_qman, mme_cast)
    EXPECT_FALSE(ggml::gaudi::tpc::tpc_so_msg_written(false, true, false, false));  // default: nothing
    EXPECT_TRUE(ggml::gaudi::tpc::tpc_so_msg_written(true, true, false, false));   // order-fence: written
    EXPECT_FALSE(ggml::gaudi::tpc::tpc_so_msg_written(true, false, false, false));  // fence off: nothing
    EXPECT_TRUE(ggml::gaudi::tpc::tpc_so_msg_written(false, true, false, true));   // armed cast: written
    EXPECT_TRUE(ggml::gaudi::tpc::tpc_so_msg_written(true, true, false, true));    // both
}


// h1391: two MME records in one merged program, without per-record LBW chains
// (the diagnostic no-reset/no-arm arm), fit one 256-B program and are emitted at
// their own anchors with their own list pairs. Program = header 48 B + 8
// dispatches (6 TPC lists + 2 MME) = 144 B. Chunks 0..5 all run on engine 0 so
// the split rule makes six TPC lists; record 0 anchors after chunk 1 (list 1),
// record 1 after chunk 4 (list 4).
TEST_F(ScalStreamTest, ScalTpcPassMmeK2FitsWithoutLbwAndAnchorsBothRecords) {
    constexpr uint64_t tpc_base  = 0x10000u;
    constexpr uint64_t mme_base  = 0x1001600152008000ull;
    constexpr uint64_t mme_base2 = 0x1001600152010000ull;
    constexpr uint32_t list_core = 0x90010000u;
    scal_pass_chunk    chunks[6];
    for (uint32_t i = 0; i < 6; i++) {
        chunks[i] = { tpc_base + 0x40u * i, 24u, tpc_qid(0) };
    }
    scal_pass_opts opts{};
    opts.recipe_base_va = tpc_base;
    opts.list_end       = scal_pass_list_end::switch_cq;
    opts.bracket        = scal_pass_bracket::none;
    opts.mmes.resize(2);
    opts.mmes[0].recipe_base_va    = mme_base;
    opts.mmes[0].cb_va_offset      = 0x820;
    opts.mmes[0].cb_size           = 768;
    opts.mmes[0].recipe_base_index = 0;
    opts.mmes[0].static_chunks     = 2;
    opts.mmes[0].eng_offset_chunks = 1;
    opts.mmes[0].after_chunks      = 1;
    opts.mmes[1].recipe_base_va    = mme_base;
    opts.mmes[1].cb_va_offset      = 0x1020;
    opts.mmes[1].cb_size           = 768;
    opts.mmes[1].recipe_base_index = 0;
    opts.mmes[1].static_chunks     = 2;
    opts.mmes[1].eng_offset_chunks = 1;
    opts.mmes[1].after_chunks      = 4;

    std::vector<uint8_t> area(16384, 0);
    std::vector<uint8_t> program(SCAL_PASS_PROGRAM_LIMIT, 0);
    scal_tpc_pass_plan   plan;
    std::string          err;
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks, 6, opts, area.data(), (uint32_t) area.size(),
                                                 list_core, program.data(), (uint32_t) program.size(), &plan, &err))
        << err;
    ASSERT_EQ(plan.n_programs, 1u);
    ASSERT_EQ(plan.n_lists, 8u);  // 6 TPC lists + 2 MME records
    ASSERT_EQ(plan.program_bytes, 144u);
    EXPECT_EQ(plan.area_bytes, 6u * SCAL_PASS_LIST_PAIR_BYTES + 2u * SCAL_PASS_MME_PAIR_BYTES);

    const uint32_t expect[36] = {
        0x00200149u, 0x00000000u, 0x52008000u, 0x10016001u, 0x52008000u, 0x10016001u,  // MME base (rec 0)
        0x00000129u, 0x00000001u, 0x00010000u, 0x00000000u,                            // TPC base
        0x00000025u, 0x00000000u,                                                      // sched NOP
        0x0000C407u, 0x00000001u, 0x90010000u,                                         // TPC list 0
        0x0000C007u, 0x00010001u, 0x90010C00u,                                         // MME record 0 (anchor 1)
        0x0000C407u, 0x00000001u, 0x90010200u,                                         // TPC list 1
        0x0000C407u, 0x00000001u, 0x90010400u,                                         // TPC list 2
        0x0000C407u, 0x00000001u, 0x90010600u,                                         // TPC list 3
        0x0000C007u, 0x00010001u, 0x90010F00u,                                         // MME record 1 (anchor 4)
        0x0000C407u, 0x00000001u, 0x90010800u,                                         // TPC list 4
        0x0000C407u, 0x00000001u, 0x90010A00u,                                         // TPC list 5
    };
    for (uint32_t i = 0; i < 36; i++) {
        uint32_t got = 0;
        memcpy(&got, program.data() + 4u * i, sizeof(got));
        EXPECT_EQ(got, expect[i]) << "program dword " << i;
    }

    // Each record has its own MME list pair past the six TPC pairs; their
    // static descriptors use that record's cb_va_offset.
    const uint8_t * pair0 = area.data() + 6u * SCAL_PASS_LIST_PAIR_BYTES;
    const uint8_t * pair1 = pair0 + SCAL_PASS_MME_PAIR_BYTES;
    const auto      a0d0  = decode_static_list(pair0 + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE);
    const auto      a0d1  = decode_static_list(pair0 + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE + 256);
    const auto      a1d0  = decode_static_list(pair1 + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE);
    const auto      a1d1  = decode_static_list(pair1 + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE + 256);
    ASSERT_EQ(a0d0.size(), 1u);
    ASSERT_EQ(a0d1.size(), 1u);
    ASSERT_EQ(a1d0.size(), 1u);
    ASSERT_EQ(a1d1.size(), 1u);
    EXPECT_EQ(a0d0[0].addr_offset, 0x820u);
    EXPECT_EQ(a0d1[0].addr_offset, 0xC20u);
    EXPECT_EQ(a1d0[0].addr_offset, 0x1020u);
    EXPECT_EQ(a1d1[0].addr_offset, 0x1420u);
    EXPECT_EQ(a0d0[0].cb_size, 768u);
    EXPECT_EQ(a1d0[0].cb_size, 768u);

    // A distinct recipe base for record 1 adds its own 24-B update right
    // before its dispatch: 144 + 24 = 168 B, update at dwords 27..32.
    opts.mmes[1].recipe_base_va = mme_base2;
    std::fill(program.begin(), program.end(), 0);
    ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks, 6, opts, area.data(), (uint32_t) area.size(),
                                                 list_core, program.data(), (uint32_t) program.size(), &plan, &err))
        << err;
    ASSERT_EQ(plan.program_bytes, 168u);
    const uint32_t expect_upd[6] = { 0x00200149u, 0x00000000u, 0x52010000u, 0x10016001u,
                                     0x52010000u, 0x10016001u };
    for (uint32_t i = 0; i < 6; i++) {
        uint32_t got = 0;
        memcpy(&got, program.data() + 4u * (27u + i), sizeof(got));
        EXPECT_EQ(got, expect_upd[i]) << "extra update dword " << i;
    }
    uint32_t mme1_core = 0;
    memcpy(&mme1_core, program.data() + 4u * 35u, sizeof(mme1_core));
    EXPECT_EQ(mme1_core, 0x90010F00u);  // MME record 1 immediately follows its update
}

// h1391: the 256-B program budget arithmetic and the named refusal path.
// K=1: header 48 + per-op LBWs (2 resets + 3 arms = 60) + (n_tpc_lists + 1) * 12.
//   11 TPC lists -> 48 + 60 + 12*12 = 252 B fits.
//   12 TPC lists -> 48 + 60 + 13*12 = 264 B refuses.
// K=2 (three TPC lists per strip, the canonical strip shape):
//   48 + 2*(2 resets + 3 arms)*12 (=120) + (6 + 2)*12 (=96) = 264 B refuses;
//   with record 1 on a distinct recipe base, +24 = 288 B refuses and the name
//   says so.
TEST_F(ScalStreamTest, ScalTpcPassMmeBudgetArithmeticAndRefusal) {
    constexpr uint64_t tpc_base  = 0x10000u;
    constexpr uint64_t mme_base  = 0x1001600152008000ull;
    constexpr uint64_t mme_base2 = 0x1001600152010000ull;
    constexpr uint32_t list_core = 0x90010000u;

    auto fill_chain = [](scal_pass_mme & m, uint64_t base, uint32_t after) {
        m.recipe_base_va    = base;
        m.cb_va_offset      = 0x820;
        m.cb_size           = 776;
        m.recipe_base_index = 0;
        m.static_chunks     = 2;
        m.eng_offset_chunks = 1;
        m.after_chunks      = after;
        m.n_reset           = 2;
        m.reset[0]          = { 0xFC101000u, 0u };
        m.reset[1]          = { 0xFC101004u, 0u };
        m.n_arm             = 3;
        m.arm[0]            = { 0xFC10F450u, 0x2FD80u };
        m.arm[1]            = { 0xFC10F454u, 0x2FD80u };
        m.arm[2]            = { 0xFC10F458u, 0x4FE80u };
        m.n_mon             = 3;
    };

    // K=1 fits at 252 B with 11 same-engine TPC chunks (each repeated engine
    // opens a list: 11 TPC lists + 1 MME = 12 dispatches).
    {
        scal_pass_chunk chunks[11];
        for (uint32_t i = 0; i < 11; i++) {
            chunks[i] = { tpc_base + 0x40u * i, 24u, tpc_qid(0) };
        }
        scal_pass_opts opts{};
        opts.recipe_base_va = tpc_base;
        opts.bracket        = scal_pass_bracket::none;
        opts.mmes.resize(1);
        fill_chain(opts.mmes[0], mme_base, 1);
        std::vector<uint8_t> area(16384, 0);
        std::vector<uint8_t> program(SCAL_PASS_PROGRAM_LIMIT, 0);
        scal_tpc_pass_plan   plan;
        std::string          err;
        ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks, 11, opts, area.data(), (uint32_t) area.size(),
                                                     list_core, program.data(), (uint32_t) program.size(), &plan,
                                                     &err))
            << err;
        EXPECT_EQ(plan.program_bytes, 48u + 60u + 12u * 12u);
        EXPECT_EQ(plan.program_bytes, 252u);
        EXPECT_EQ(plan.n_lists, 12u);
        EXPECT_LE(plan.program_bytes, SCAL_PASS_PROGRAM_LIMIT);
    }

    // K=1 refuses at 264 B with 12 same-engine TPC chunks (each repeated
    // engine opens a list: 12 TPC lists + 1 MME = 13 dispatches).
    {
        scal_pass_chunk chunks[12];
        for (uint32_t i = 0; i < 12; i++) {
            chunks[i] = { tpc_base + 0x40u * i, 24u, tpc_qid(0) };
        }
        scal_pass_opts opts{};
        opts.recipe_base_va = tpc_base;
        opts.bracket        = scal_pass_bracket::none;
        opts.mmes.resize(1);
        fill_chain(opts.mmes[0], mme_base, 1);
        std::vector<uint8_t> area(16384, 0);
        std::vector<uint8_t> program(SCAL_PASS_PROGRAM_LIMIT, 0);
        scal_tpc_pass_plan   plan;
        std::string          err;
        EXPECT_FALSE(ggml::gaudi::scal_tpc_pass_build(chunks, 12, opts, area.data(), (uint32_t) area.size(),
                                                      list_core, program.data(), (uint32_t) program.size(), &plan,
                                                      &err));
        EXPECT_NE(err.find("264"), std::string::npos) << err;
        EXPECT_NE(err.find("exceeds one 256-B chunk"), std::string::npos) << err;
        EXPECT_NE(err.find("1 MME dispatch"), std::string::npos) << err;
    }

    // K=2 canonical strip shape: 6 TPC lists (3 per strip), 2 records with
    // per-record chains -> 264 B, refused by name.
    {
        scal_pass_chunk chunks[6];
        for (uint32_t i = 0; i < 6; i++) {
            chunks[i] = { tpc_base + 0x40u * i, 24u, tpc_qid(0) };
        }
        scal_pass_opts opts{};
        opts.recipe_base_va = tpc_base;
        opts.bracket        = scal_pass_bracket::none;
        opts.mmes.resize(2);
        fill_chain(opts.mmes[0], mme_base, 1);
        fill_chain(opts.mmes[1], mme_base, 4);
        opts.mmes[1].cb_va_offset = 0x1020;
        std::vector<uint8_t> area(16384, 0);
        std::vector<uint8_t> program(SCAL_PASS_PROGRAM_LIMIT, 0);
        scal_tpc_pass_plan   plan;
        std::string          err;
        EXPECT_FALSE(ggml::gaudi::scal_tpc_pass_build(chunks, 6, opts, area.data(), (uint32_t) area.size(),
                                                      list_core, program.data(), (uint32_t) program.size(), &plan,
                                                      &err));
        EXPECT_NE(err.find("264"), std::string::npos) << err;
        EXPECT_NE(err.find("exceeds one 256-B chunk"), std::string::npos) << err;
        EXPECT_NE(err.find("2 MME dispatches"), std::string::npos) << err;

        // Distinct recipe bases add one 24-B update: 288 B, named.
        opts.mmes[1].recipe_base_va = mme_base2;
        std::string err2;
        EXPECT_FALSE(ggml::gaudi::scal_tpc_pass_build(chunks, 6, opts, area.data(), (uint32_t) area.size(),
                                                      list_core, program.data(), (uint32_t) program.size(), &plan,
                                                      &err2));
        EXPECT_NE(err2.find("288"), std::string::npos) << err2;
        EXPECT_NE(err2.find("1 extra recipe-base update"), std::string::npos) << err2;
    }

    // K=2 with per-record chains but only 2 TPC lists (one strip chunk each):
    // 48 + 120 + (2 + 2)*12 = 216 B fits when each record anchors after its
    // chunk. Chunk 0's anchor opens the second TPC list; chunk 1's engine is
    // distinct, which would share the list without the anchor.
    {
        scal_pass_chunk chunks[2] = { { tpc_base + 0x40u, 24u, tpc_qid(0) },
                                      { tpc_base + 0x80u, 24u, tpc_qid(1) } };
        scal_pass_opts opts{};
        opts.recipe_base_va = tpc_base;
        opts.bracket        = scal_pass_bracket::none;
        opts.mmes.resize(2);
        fill_chain(opts.mmes[0], mme_base, 1);
        fill_chain(opts.mmes[1], mme_base, 2);
        opts.mmes[1].cb_va_offset = 0x1020;
        std::vector<uint8_t> area(16384, 0);
        std::vector<uint8_t> program(SCAL_PASS_PROGRAM_LIMIT, 0);
        scal_tpc_pass_plan   plan;
        std::string          err;
        ASSERT_TRUE(ggml::gaudi::scal_tpc_pass_build(chunks, 2, opts, area.data(), (uint32_t) area.size(),
                                                     list_core, program.data(), (uint32_t) program.size(), &plan,
                                                     &err))
            << err;
        EXPECT_EQ(plan.program_bytes, 48u + 120u + 4u * 12u);
        EXPECT_EQ(plan.program_bytes, 216u);
        EXPECT_EQ(plan.n_lists, 4u);
    }
}

// h1394: the cumulative-SOB K=2 chain on the REAL launcher pass chunk shape:
// two 24-part dequant launches (24 chunks on engines 0..23 each), two 1-part
// strip stores on engine 0, the launcher's 24 tail signal chunks (one per
// pending queue) and the fused closer on engine 0. That is 6 TPC lists; the
// program is 48 (MME+TPC recipe updates + NOP) + 96 (2 resets + 6 arms) +
// 12*(6+2) = 240 B. One more repeated-engine chunk makes 7 TPC lists = 252 B;
// two make 8 lists = 264 B, refused by name. K=1 keeps its exact bytes (168 B
// for the real 4-list strip pass).
TEST_F(ScalStreamTest, ScalTpcPassMmeK2CumulativeRealPassBudget) {
    using namespace ggml::gaudi;
    constexpr uint64_t tpc_base  = 0x10000u;
    constexpr uint64_t mme_base  = 0x1001600152008000ull;
    constexpr uint32_t list_core = 0x90010000u;

    auto make_records = [=]() {
        std::vector<prepared_pass_table::mme_record> recs(2);
        for (uint32_t ri = 0; ri < 2; ri++) {
            auto & m                 = recs[ri];
            m.present                = true;
            m.raw.present            = 1;
            m.raw.cb_bytes           = 776;
            m.raw.cb_dev_va          = mme_base + (ri == 0 ? 0x820u : 0x100u);
            m.raw.recipe_base_offset = ri == 0 ? 0x820u : 0x100u;
            m.raw.recipe_base_index  = 0;
            m.raw.target_value       = 5;
            m.raw.cmpt_group_index   = 0;
            m.raw.static_chunks      = 2;
            m.raw.static_ecb_list_eng_offset_chunks = 1;
            m.after_chunks           = 24u + 24u * ri;
            m.fenced                 = true;
            m.mme_req                = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR | GAUDI_MME_REQ_RESETS |
                        GAUDI_MME_REQ_REARM | GAUDI_MME_REQ_CUMULATIVE;
            m.cast_sod               = 24u;
        }
        return recs;
    };
    auto make_chunks = [&](uint32_t extra_repeat_chunks) {
        std::vector<scal_pass_chunk> chunks;
        auto push = [&](uint32_t qid) {
            chunks.push_back({ tpc_base + 0x100000ull + (uint64_t) chunks.size() * 0x800ull, 256u, qid, 0u });
        };
        for (uint32_t r = 0; r < 2; r++) {
            for (uint32_t t = 0; t < 24u; t++) push(tpc_qid(t));  // dq strip r
        }
        push(tpc_qid(0));  // store0
        push(tpc_qid(0));  // store1
        for (uint32_t t = 0; t < 24u; t++) push(tpc_qid(t));  // launcher tail signals
        push(tpc_qid(0));  // fused closer
        for (uint32_t e = 0; e < extra_repeat_chunks; e++) push(tpc_qid(0));  // extra lists
        return chunks;
    };

    // ---- 6 TPC lists: 240 B, exact LBWs pinned -----------------------------
    {
        const auto recs   = make_records();
        const auto chunks = make_chunks(0);
        scal_pass_opts opts{};
        opts.recipe_base_va = tpc_base + 0x100000ull;
        opts.list_end       = scal_pass_list_end::switch_cq;
        opts.bracket        = scal_pass_bracket::none;
        opts.mmes.push_back(prepared_mme_cumulative_to_scal(recs.data(), 2, 0));
        opts.mmes.push_back(prepared_mme_cumulative_to_scal(recs.data(), 2, 1));
        std::vector<uint8_t> area(16384, 0);
        std::vector<uint8_t> program(SCAL_PASS_PROGRAM_LIMIT, 0);
        scal_tpc_pass_plan   plan;
        std::string          err;
        ASSERT_TRUE(scal_tpc_pass_build(chunks.data(), chunks.size(), opts, area.data(), (uint32_t) area.size(),
                                        list_core, program.data(), (uint32_t) program.size(), &plan, &err))
            << err;
        ASSERT_EQ(plan.n_programs, 1u);
        ASSERT_EQ(plan.program_bytes, 240u);
        ASSERT_EQ(plan.n_lists, 8u);  // 6 TPC lists + 2 MME records
        EXPECT_EQ(plan.area_bytes, 6u * SCAL_PASS_LIST_PAIR_BYTES + 2u * SCAL_PASS_MME_PAIR_BYTES);

        std::vector<uint32_t> dwords(plan.program_bytes / 4u, 0);
        memcpy(dwords.data(), program.data(), plan.program_bytes);
        ASSERT_EQ(dwords.size(), 60u);
        const uint32_t header[12] = {
            0x00200149u, 0x00000000u, 0x52008000u, 0x10016001u, 0x52008000u, 0x10016001u,  // MME base
            0x00000129u, 0x00000001u, 0x00110000u, 0x00000000u,  // TPC base (header[8] = recipe_base_va 0x110000)
            0x00000025u, 0x00000000u,                                                      // sched NOP
        };
        for (uint32_t i = 0; i < 12u; i++) {
            EXPECT_EQ(dwords[i], header[i]) << "header dword " << i;
        }
        struct lbw_exp {
            uint32_t addr;
            uint32_t val;
        };
        const uint32_t arm24 = sm_objs::mon_arm_for_sob(0x401u, 24u, false);
        const uint32_t arm48 = sm_objs::mon_arm_for_sob(0x401u, 48u, false);
        const lbw_exp  lbws[8] = {
            { (uint32_t) (smsync::sob_addr(0, 0x400) & 0xFFFFFFFFull), 0u },  // reset shared MME SOB
            { (uint32_t) (smsync::sob_addr(0, 0x401) & 0xFFFFFFFFull), 0u },  // reset shared cast SOB
            { (uint32_t) (smsync::mon_addr(0, 1306u, smsync::mon_reg::arm) & 0xFFFFFFFFull), arm24 },
            { (uint32_t) (smsync::mon_addr(0, 1307u, smsync::mon_reg::arm) & 0xFFFFFFFFull), arm24 },
            { (uint32_t) (smsync::mon_addr(0, 1310u, smsync::mon_reg::arm) & 0xFFFFFFFFull),
              sm_objs::mon_arm_for_sob(0x400u, 2u, false) },
            { (uint32_t) (smsync::mon_addr(0, 1308u, smsync::mon_reg::arm) & 0xFFFFFFFFull), arm48 },
            { (uint32_t) (smsync::mon_addr(0, 1309u, smsync::mon_reg::arm) & 0xFFFFFFFFull), arm48 },
            { (uint32_t) (smsync::mon_addr(0, 1311u, smsync::mon_reg::arm) & 0xFFFFFFFFull),
              sm_objs::mon_arm_for_sob(0x400u, 4u, false) },
        };
        for (uint32_t i = 0; i < 8u; i++) {
            const uint32_t base = 12u + 3u * i;
            EXPECT_EQ(dwords[base + 0u], 1u) << "LBW " << i << " opcode";
            EXPECT_EQ(dwords[base + 1u], lbws[i].addr) << "LBW " << i << " addr";
            EXPECT_EQ(dwords[base + 2u], lbws[i].val) << "LBW " << i << " val";
        }
        // 8 dispatches: list0, MME0, list1, MME1, list2..list5. The MME pairs
        // sit past the 6 TPC pairs at list_core + 6*512 + ri*768.
        const uint32_t tpc_w0 = 0x0000C407u, tpc_w1 = 0x00000001u;
        const uint32_t mme_w0 = 0x0000C007u, mme_w1 = 0x00010001u;
        const uint32_t disp_w0[8] = { tpc_w0, mme_w0, tpc_w0, mme_w0, tpc_w0, tpc_w0, tpc_w0, tpc_w0 };
        const uint32_t disp_w1[8] = { tpc_w1, mme_w1, tpc_w1, mme_w1, tpc_w1, tpc_w1, tpc_w1, tpc_w1 };
        const uint32_t disp_core[8] = {
            list_core + 0u * 512u,
            list_core + 6u * 512u + 0u * 768u,
            list_core + 1u * 512u,
            list_core + 6u * 512u + 1u * 768u,
            list_core + 2u * 512u,
            list_core + 3u * 512u,
            list_core + 4u * 512u,
            list_core + 5u * 512u,
        };
        for (uint32_t d = 0; d < 8u; d++) {
            const uint32_t base = 36u + 3u * d;
            EXPECT_EQ(dwords[base + 0u], disp_w0[d]) << "dispatch " << d << " word0";
            EXPECT_EQ(dwords[base + 1u], disp_w1[d]) << "dispatch " << d << " word1";
            EXPECT_EQ(dwords[base + 2u], disp_core[d]) << "dispatch " << d << " core";
        }
    }

    // ---- 7 TPC lists: 48 + 96 + 12*9 = 252 B fits --------------------------
    {
        const auto recs   = make_records();
        const auto chunks = make_chunks(1);
        scal_pass_opts opts{};
        opts.recipe_base_va = tpc_base + 0x100000ull;
        opts.list_end       = scal_pass_list_end::switch_cq;
        opts.bracket        = scal_pass_bracket::none;
        opts.mmes.push_back(prepared_mme_cumulative_to_scal(recs.data(), 2, 0));
        opts.mmes.push_back(prepared_mme_cumulative_to_scal(recs.data(), 2, 1));
        std::vector<uint8_t> area(16384, 0);
        std::vector<uint8_t> program(SCAL_PASS_PROGRAM_LIMIT, 0);
        scal_tpc_pass_plan   plan;
        std::string          err;
        ASSERT_TRUE(scal_tpc_pass_build(chunks.data(), chunks.size(), opts, area.data(), (uint32_t) area.size(),
                                        list_core, program.data(), (uint32_t) program.size(), &plan, &err))
            << err;
        EXPECT_EQ(plan.program_bytes, 252u);
        EXPECT_EQ(plan.n_lists, 9u);  // 7 TPC lists + 2 MME records
    }

    // ---- 8 TPC lists: 48 + 96 + 12*10 = 264 B refused by name --------------
    {
        const auto recs   = make_records();
        const auto chunks = make_chunks(2);
        scal_pass_opts opts{};
        opts.recipe_base_va = tpc_base + 0x100000ull;
        opts.list_end       = scal_pass_list_end::switch_cq;
        opts.bracket        = scal_pass_bracket::none;
        opts.mmes.push_back(prepared_mme_cumulative_to_scal(recs.data(), 2, 0));
        opts.mmes.push_back(prepared_mme_cumulative_to_scal(recs.data(), 2, 1));
        std::vector<uint8_t> area(16384, 0);
        std::vector<uint8_t> program(SCAL_PASS_PROGRAM_LIMIT, 0);
        scal_tpc_pass_plan   plan;
        std::string          err;
        EXPECT_FALSE(scal_tpc_pass_build(chunks.data(), chunks.size(), opts, area.data(), (uint32_t) area.size(),
                                         list_core, program.data(), (uint32_t) program.size(), &plan, &err));
        EXPECT_NE(err.find("8 TPC lists"), std::string::npos) << err;
        EXPECT_NE(err.find("2 MME dispatches"), std::string::npos) << err;
        EXPECT_NE(err.find("8 LBW"), std::string::npos) << err;
        EXPECT_NE(err.find("264"), std::string::npos) << err;
        EXPECT_NE(err.find("exceeds one 256-B chunk"), std::string::npos) << err;
    }

    // ---- K=1 real strip pass unchanged: 48 + 60 + 12*5 = 168 B ------------
    {
        std::vector<prepared_pass_table::mme_record> recs(1);
        auto & m                 = recs[0];
        m.present                = true;
        m.raw.present            = 1;
        m.raw.cb_bytes           = 776;
        m.raw.cb_dev_va          = mme_base + 0x820u;
        m.raw.recipe_base_offset = 0x820u;
        m.raw.recipe_base_index  = 0;
        m.raw.target_value       = 5;
        m.raw.cmpt_group_index   = 0;
        m.raw.static_chunks      = 2;
        m.raw.static_ecb_list_eng_offset_chunks = 1;
        m.after_chunks           = 24u;
        m.fenced                 = true;
        m.mme_req                = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR | GAUDI_MME_REQ_RESETS |
                    GAUDI_MME_REQ_REARM;
        m.cast_sod               = 24u;
        std::vector<scal_pass_chunk> chunks;
        auto push = [&](uint32_t qid) {
            chunks.push_back({ tpc_base + 0x100000ull + (uint64_t) chunks.size() * 0x800ull, 256u, qid, 0u });
        };
        for (uint32_t t = 0; t < 24u; t++) push(tpc_qid(t));  // dq
        push(tpc_qid(0));                                     // store
        for (uint32_t t = 0; t < 24u; t++) push(tpc_qid(t));  // tails
        push(tpc_qid(0));                                     // closer: 4 TPC lists
        scal_pass_opts opts{};
        opts.recipe_base_va = tpc_base + 0x100000ull;
        opts.list_end       = scal_pass_list_end::switch_cq;
        opts.bracket        = scal_pass_bracket::none;
        opts.mmes.push_back(prepared_mme_to_scal(recs[0], 0));
        std::vector<uint8_t> area(16384, 0);
        std::vector<uint8_t> program(SCAL_PASS_PROGRAM_LIMIT, 0);
        scal_tpc_pass_plan   plan;
        std::string          err;
        ASSERT_TRUE(scal_tpc_pass_build(chunks.data(), chunks.size(), opts, area.data(), (uint32_t) area.size(),
                                        list_core, program.data(), (uint32_t) program.size(), &plan, &err))
            << err;
        EXPECT_EQ(plan.n_lists, 5u);  // 4 TPC lists + 1 MME
        EXPECT_EQ(plan.program_bytes, 168u);
        EXPECT_EQ(plan.program_bytes, 48u + 60u + 12u * 5u);
    }
}

}  // namespace
