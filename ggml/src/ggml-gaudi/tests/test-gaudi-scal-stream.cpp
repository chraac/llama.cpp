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

#include "../gaudi-cb.h"
#include "../gaudi-ecb-list.h"
#include "../gaudi-hlthunk-session.h"
#include "../gaudi-hlthunk-shim.h"
#include "../gaudi-scal-stream.h"
#include "../test_stubs/hlthunk_stub_journal.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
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
        setenv("GGML_GAUDI_FAKE", stub_module_path().c_str(), 1);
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

}  // namespace
