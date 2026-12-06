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

// test-gaudi-session.cpp — the per-fd hlthunk session (H3 A5) exercised
// end-to-end against the CI stub: attach + geometry-derived qids, user-CB
// allocation and submission (journaled by the stub), and the LIN_DMA copy
// path that backs device set/get_tensor. Linux-only (procfs + stub module).

#include "../gaudi-hlthunk-session.h"

#include "../gaudi-cb.h"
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

struct stub_journal_api {
    decltype(&ggml_gaudi_stub_journal_count) count;
    decltype(&ggml_gaudi_stub_journal_get)   get;
    decltype(&ggml_gaudi_stub_journal_reset) reset;
};

class SessionTest : public ::testing::Test {
  protected:
    void SetUp() override {
        setenv("GGML_GAUDI_FAKE", stub_module_path().c_str(), 1);
        ASSERT_TRUE(gaudi_hlthunk_load());

        if (fd < 0) {
            fd = hlthunk_open(HLTHUNK_DEVICE_GAUDI2, nullptr);
            ASSERT_GE(fd, 0);
        }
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

    static int              fd;
    static stub_journal_api journal;
};

int              SessionTest::fd      = -1;
stub_journal_api SessionTest::journal = {};

TEST_F(SessionTest, AttachDerivesQidsFromGeometry) {
    hlthunk_session s;
    ASSERT_TRUE(s.attach(SessionTest::fd));
    EXPECT_EQ(s.fd(), SessionTest::fd);

    // stub geometry: 25 TPCs enabled, PDMA channel 0 user-owned
    EXPECT_EQ(s.hw_ip().tpc_enabled_mask_ext, 0x1FFFFFFu);
    EXPECT_EQ(s.copy_qid(), gaudi2_pdma_qid(0));
    EXPECT_EQ(s.launch_qid(), gaudi2_tpc_qid(0));
}

TEST(QidFormula, MatchesPinnedUapiValues) {
    EXPECT_EQ(gaudi2_tpc_qid(0), 20u);   // DCORE0_TPC_0_0
    EXPECT_EQ(gaudi2_tpc_qid(1), 24u);   // DCORE0_TPC_1_0
    EXPECT_EQ(gaudi2_tpc_qid(5), 40u);   // DCORE0_TPC_5_0
    EXPECT_EQ(gaudi2_tpc_qid(6), 60u);   // linear index 6 = dcore1/tpc0
    EXPECT_EQ(gaudi2_tpc_qid(7), 64u);   // dcore1/tpc1
    EXPECT_EQ(gaudi2_tpc_qid(24), 44u);  // 25th TPC = dcore0/tpc6 (special case)
    EXPECT_EQ(gaudi2_pdma_qid(0), 0u);
    EXPECT_EQ(gaudi2_pdma_qid(1), 4u);
}

// scoped env override: the envelope (sched-ARC) transports are opt-in now —
// the production default is the direct-CS path (h3-oracle-notes §24)
struct env_guard {
    const char * name;
    std::string  old;
    bool         had = false;
    env_guard(const char * n, const char * v) : name(n) {
        const char * p = getenv(n);
        had = p != nullptr;
        if (had) {
            old = p;
        }
        setenv(n, v, 1);
    }
    ~env_guard() {
        if (had) {
            setenv(name, old.c_str(), 1);
        } else {
            unsetenv(name);
        }
    }
};

TEST_F(SessionTest, UserCbSubmitAndCopyRoundTrip) {
    env_guard       env("GAUDI_SUBMIT", "sched");
    hlthunk_session s;
    ASSERT_TRUE(s.attach(SessionTest::fd));

    // device-side buffer through the plain alloc/map API (what the backend's
    // device buffers use)
    const size_t      bytes = 1024;
    const uint64_t    handle = hlthunk_device_memory_alloc(s.fd(), bytes, 0, true, false);
    const uint64_t    dst_va = hlthunk_device_memory_map(s.fd(), handle, 0);
    ASSERT_NE(dst_va, 0u);

    std::vector<uint8_t> src(bytes);
    for (size_t i = 0; i < bytes; i++) {
        src[i] = (uint8_t) (i * 7 + 1);
    }

    // h2d through the real LIN_DMA path (Tier-2 interpreter performs it)
    ASSERT_TRUE(s.copy_h2d(dst_va, src.data(), bytes));
    EXPECT_EQ(memcmp((const void *) dst_va, src.data(), bytes), 0);

    std::vector<uint8_t> back(bytes, 0);
    ASSERT_TRUE(s.copy_d2h(back.data(), dst_va, bytes));
    EXPECT_EQ(back, src);

    // journal: the copies ride the sched-ARC envelope on the PDMA engine ARC
    // (copy qid 0 -> CPU_ID_PDMA_QMAN_ARC0=41, group PDMA_TX_CMD=8) with the
    // LIN_DMA still journaled (Tier-2 interpreter runs the envelope's ECB)
    const uint32_t n = journal.count();
    ASSERT_GE(n, 2u);
    const ggml_gaudi_stub_journal_entry * last = journal.get(n - 1);
    ASSERT_NE(last, nullptr);
    EXPECT_EQ(last->sched_arc, 1u);
    EXPECT_EQ(last->arc_cpu_id, 41u);
    EXPECT_EQ(last->arc_eng_group, 8u);
    EXPECT_EQ(last->opcodes[0], PACKET_LIN_DMA);
    EXPECT_EQ(last->lin_dma_size, bytes);
}

TEST_F(SessionTest, AllocCbSubmitsJournaledPayload) {
    env_guard       env("GAUDI_SUBMIT", "sched");
    hlthunk_session s;
    ASSERT_TRUE(s.attach(SessionTest::fd));

    // a NOP + fence payload built with the cb builder, submitted via the
    // session's user-CB path
    cb::builder b;
    b.nop();
    b.fence(0, 1, 1);

    hlthunk_session::cb_buffer cb;
    ASSERT_TRUE(s.alloc_cb(cb, b.bytes().size()));
    EXPECT_NE(cb.host, nullptr);
    EXPECT_NE(cb.device_va, 0u);
    EXPECT_GE(cb.capacity, b.bytes().size() + 4096);

    memcpy(cb.host, b.bytes().data(), b.bytes().size());
    const uint64_t seq = s.submit(cb, (uint32_t) b.bytes().size(), s.launch_qid());
    ASSERT_NE(seq, 0u);
    ASSERT_TRUE(s.wait(seq, hlthunk_session::default_timeout_us()));

    // default transport: the launch CB arrived via the envelope on the TPC
    // engine ARC (launch qid 20 -> CPU_ID_TPC_QMAN_ARC0=6, TPC group 1); the
    // session seq is the completion counter, not the journal seq — the wait
    // above proves the SOB->monitor->CQ chain completed it
    const ggml_gaudi_stub_journal_entry * e = journal.get(journal.count() - 1);
    ASSERT_NE(e, nullptr);
    EXPECT_EQ(e->sched_arc, 1u);
    EXPECT_EQ(e->arc_cpu_id, 6u);
    EXPECT_EQ(e->arc_eng_group, 1u);
    EXPECT_EQ(e->opcodes[0], PACKET_NOP);
    EXPECT_EQ(e->malformed, 0);
    // the completion tail is patched past the user payload: SOB set + arm +
    // SOB inc (msg_short opcodes) follow the NOP
    EXPECT_GE(e->num_packets, 4u);

    s.free_cb(cb);
    EXPECT_EQ(cb.host, nullptr);
    EXPECT_EQ(cb.device_va, 0u);
}

TEST_F(SessionTest, LegacyTransportSubmitsDirectChunks) {
    setenv("GAUDI_SUBMIT", "legacy", 1);
    hlthunk_session s;
    ASSERT_TRUE(s.attach(SessionTest::fd));

    cb::builder b;
    b.nop();
    b.fence(0, 1, 1);

    hlthunk_session::cb_buffer cb;
    ASSERT_TRUE(s.alloc_cb(cb, b.bytes().size()));
    memcpy(cb.host, b.bytes().data(), b.bytes().size());

    // stock-system path: plain CS chunks, no envelope, no debug mode
    const uint64_t seq = s.submit(cb, (uint32_t) b.bytes().size(), s.launch_qid());
    ASSERT_NE(seq, 0u);
    ASSERT_TRUE(s.wait(seq, hlthunk_session::default_timeout_us()));

    const ggml_gaudi_stub_journal_entry * e = journal.get(journal.count() - 1);
    ASSERT_NE(e, nullptr);
    EXPECT_EQ(e->sched_arc, 0u);
    EXPECT_EQ(e->qid, s.launch_qid());
    EXPECT_EQ(e->seq, seq);  // legacy: journal seq IS the CS seq
    EXPECT_EQ(e->cb_size, b.bytes().size());  // no completion tail appended
    s.free_cb(cb);

    unsetenv("GAUDI_SUBMIT");
}

// H4 Phase 1 (S1): one CS, N device-resident chunks on different queues —
// the HCK test core's multi-TPC form (notes §23). Every chunk journals with
// its position inside the CS; all chunks share one seq.
TEST_F(SessionTest, SubmitAtGroupOneCsMultipleQueues) {
    env_guard       env("GAUDI_SUBMIT", "legacy");
    hlthunk_session s;
    ASSERT_TRUE(s.attach(SessionTest::fd));

    // two device-resident NOP CBs (submit_at form: the payload lives in
    // device memory, the chunk carries its VA)
    std::vector<uint64_t> vas;
    uint32_t              sizes[2] = { 0, 0 };
    for (int i = 0; i < 2; i++) {
        cb::builder b;
        b.nop();
        sizes[i] = (uint32_t) b.bytes().size();
        const uint64_t h = hlthunk_device_memory_alloc(s.fd(), 4096, 0, true, false);
        const uint64_t v = h != 0 ? hlthunk_device_memory_map(s.fd(), h, 0) : 0;
        ASSERT_NE(v, 0u);
        memcpy((void *) (uintptr_t) v, b.bytes().data(), sizes[i]);
        vas.push_back(v);
    }

    const hlthunk_session::cb_at chunks[2] = { { vas[0], sizes[0], gaudi2_tpc_qid(0) },
                                               { vas[1], sizes[1], gaudi2_tpc_qid(1) } };
    const uint64_t seq = s.submit_at_group(chunks, 2);
    ASSERT_NE(seq, 0u);
    ASSERT_TRUE(s.wait(seq, hlthunk_session::default_timeout_us()));

    ASSERT_EQ(journal.count(), 2u);
    for (uint32_t i = 0; i < 2; i++) {
        const ggml_gaudi_stub_journal_entry * e = journal.get(i);
        ASSERT_NE(e, nullptr);
        EXPECT_EQ(e->seq, seq) << "every chunk of the group shares one CS seq";
        EXPECT_EQ(e->chunk_count, 2u);
        EXPECT_EQ(e->chunk_index, i);
        EXPECT_EQ(e->qid, chunks[i].qid);
        EXPECT_EQ(e->opcodes[0], PACKET_NOP);
        EXPECT_EQ(e->malformed, 0u);
    }
}

// the group form is direct-CS only: the envelope/ccb transports route a
// single engine group, so it must refuse under them
TEST_F(SessionTest, SubmitAtGroupRefusesNonLegacyTransports) {
    env_guard       env("GAUDI_SUBMIT", "sched");
    hlthunk_session s;
    ASSERT_TRUE(s.attach(SessionTest::fd));

    const hlthunk_session::cb_at chunk = { 0x1000, 8, gaudi2_tpc_qid(0) };
    EXPECT_EQ(s.submit_at_group(&chunk, 1), 0u);
    EXPECT_EQ(journal.count(), 0u) << "nothing may reach the device on refusal";
}

TEST_F(SessionTest, SchedArcEntersDebugMode) {
    env_guard       env("GAUDI_SUBMIT", "sched");
    hlthunk_session s;
    ASSERT_TRUE(s.attach(SessionTest::fd));

    // the envelope carrier is gated on device debug mode — the transport
    // enters it on first dispatch (and the session holds it until teardown)
    void * h = dlopen(gaudi_hlthunk_loaded_path(), RTLD_NOLOAD | RTLD_NOW);
    ASSERT_NE(h, nullptr);
    auto debug_mode = (uint32_t (*)(void)) dlsym(h, "ggml_gaudi_stub_debug_mode");
    ASSERT_NE(debug_mode, nullptr);

    cb::builder b;
    b.nop();
    hlthunk_session::cb_buffer cb;
    ASSERT_TRUE(s.alloc_cb(cb, b.bytes().size()));
    memcpy(cb.host, b.bytes().data(), b.bytes().size());
    const uint64_t seq = s.submit(cb, (uint32_t) b.bytes().size(), s.launch_qid());
    ASSERT_NE(seq, 0u);
    EXPECT_EQ(debug_mode(), 1u);
    ASSERT_TRUE(s.wait(seq, hlthunk_session::default_timeout_us()));
    s.free_cb(cb);
}

TEST_F(SessionTest, SessionForFdCache) {
    hlthunk_session & a = gaudi_session_for_fd(SessionTest::fd);
    hlthunk_session & b = gaudi_session_for_fd(SessionTest::fd);
    EXPECT_EQ(&a, &b);
    EXPECT_TRUE(a.ok());

    // copy through the cache entry (what buffer set/get_tensor uses)
    uint64_t   dst = hlthunk_device_memory_map(SessionTest::fd, hlthunk_device_memory_alloc(SessionTest::fd, 64, 0, true, false), 0);
    uint64_t   in[4] = { 1, 2, 3, 4 };
    uint64_t   out[4] = {};
    ASSERT_TRUE(gaudi_session_copy_h2d(SessionTest::fd, dst, in, sizeof(in)));
    ASSERT_TRUE(gaudi_session_copy_d2h(SessionTest::fd, out, dst, sizeof(out)));
    EXPECT_EQ(memcmp(in, out, sizeof(in)), 0);
}

// h1311: the scal-active predicate is OFF on a fresh session. The CI stub has
// no scal_init, no operands shim and no copy/ring transport, so all three
// facilities are absent — this pins the OFF value the launcher relies on.
// (The ON value needs a live facility; it is pinned in test-gaudi-scal-stream,
// whose harness is the one that drives stream creation on the stub.)
TEST_F(SessionTest, ScalActiveOffWithoutFacility) {
    hlthunk_session s;
    ASSERT_TRUE(s.attach(SessionTest::fd));
    EXPECT_FALSE(s.scal_active());

    // the cached per-fd session is likewise fresh (nothing here creates scal)
    EXPECT_FALSE(gaudi_session_for_fd(SessionTest::fd).scal_active());
}

} // namespace
