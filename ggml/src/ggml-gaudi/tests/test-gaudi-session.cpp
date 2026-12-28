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

#include "knob_env.h"
#include "../gaudi-hlthunk-session.h"

#include "../gaudi-cb.h"
#include "../gaudi-timing.h"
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
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <string>
#include <sys/wait.h>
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
        env_writer::setenv("GGML_GAUDI_FAKE", stub_module_path().c_str(), 1);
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
        env_writer::setenv(n, v, 1);
    }
    ~env_guard() {
        if (had) {
            env_writer::setenv(name, old.c_str(), 1);
        } else {
            env_writer::unsetenv(name);
        }
    }
};

TEST_F(SessionTest, UserCbSubmitAndCopyRoundTrip) {
    env_guard       env("GAUDI_SUBMIT", "sched");
    env_guard       arc("GGML_GAUDI_ARC_DEBUG", "1");  // h1466: sched-arc needs the opt-in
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
    env_guard       arc("GGML_GAUDI_ARC_DEBUG", "1");  // h1466: sched-arc needs the opt-in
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
    ASSERT_TRUE(s.wait(seq, hlthunk_session::default_timeout_us));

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
    env_writer::setenv("GAUDI_SUBMIT", "legacy", 1);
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
    ASSERT_TRUE(s.wait(seq, hlthunk_session::default_timeout_us));

    const ggml_gaudi_stub_journal_entry * e = journal.get(journal.count() - 1);
    ASSERT_NE(e, nullptr);
    EXPECT_EQ(e->sched_arc, 0u);
    EXPECT_EQ(e->qid, s.launch_qid());
    EXPECT_EQ(e->seq, seq);  // legacy: journal seq IS the CS seq
    EXPECT_EQ(e->cb_size, b.bytes().size());  // no completion tail appended
    s.free_cb(cb);

    env_writer::unsetenv("GAUDI_SUBMIT");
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
    ASSERT_TRUE(s.wait(seq, hlthunk_session::default_timeout_us));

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
    env_guard       arc("GGML_GAUDI_ARC_DEBUG", "1");  // h1466: the knob gates the enter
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
    ASSERT_TRUE(s.wait(seq, hlthunk_session::default_timeout_us));
    s.free_cb(cb);
}

// h1466: with GGML_GAUDI_ARC_DEBUG off (the default) the sched-arc transport
// refuses by name before any debug ioctl: no SET_MODE, nothing journaled.
TEST_F(SessionTest, SchedArcRefusesWhenArcDebugOff) {
    env_guard       env("GAUDI_SUBMIT", "sched");
    env_guard       arc("GGML_GAUDI_ARC_DEBUG", "0");
    hlthunk_session s;
    ASSERT_TRUE(s.attach(SessionTest::fd));

    // start from a known debug-off state (the stub models the SET_MODE gate)
    hl_debug_args off{};
    off.op     = GAUDI_HL_DEBUG_OP_SET_MODE;
    off.enable = 0;
    ASSERT_EQ(hlthunk_debug(SessionTest::fd, &off), 0);

    cb::builder b;
    b.nop();
    hlthunk_session::cb_buffer cb;
    ASSERT_TRUE(s.alloc_cb(cb, b.bytes().size()));
    memcpy(cb.host, b.bytes().data(), b.bytes().size());
    const uint64_t seq = s.submit(cb, (uint32_t) b.bytes().size(), s.launch_qid());
    EXPECT_EQ(seq, 0u) << "sched-arc must refuse when GGML_GAUDI_ARC_DEBUG is off";
    EXPECT_EQ(journal.count(), 0u) << "nothing may reach the device on refusal";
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

// ---------------------------------------------------------------------------
// h1311 item A3: the three remaining legacy-CS copy paths (the staging image,
// the batch mailbox upload, the diagnostic readback) gain an early scal PDMA
// route under GGML_GAUDI_SCAL_COPY. The CI stub never runs scal_init, so even
// with the knob ON the transport is null and the legacy body must run and bill
// its byte bucket exactly once -- the same behaviour as with the knob unset.
// (The live ON route itself is unverified card-free; it is the h1311 C2 ladder.)
// ---------------------------------------------------------------------------
constexpr size_t kH1311DirectBytes = 1024;
constexpr size_t kH1311StageCap    = 4096;
constexpr size_t kH1311StageOff    = 512;
constexpr size_t kH1311StageBytes  = 2048;

struct h1311_copy_census {
    size_t h2d_direct_copies = 0, h2d_direct_bytes = 0;
    size_t d2h_direct_copies = 0, d2h_direct_bytes = 0;
    size_t h2d_stage_copies  = 0, h2d_stage_bytes  = 0;
};

struct h1311_copy_result {
    bool              direct_exact = false;
    bool              stage_exact  = false;
    h1311_copy_census census{};
};

// Exercise copy_h2d_direct, copy_d2h_direct and staging_upload_at once each
// (staging from a nonzero src_off) on a fresh session and return the byte-
// bucket deltas. A fresh session keeps the census delta to exactly these three
// copies; each path is expected to bill exactly once.
h1311_copy_result run_h1311_copy_paths(int fd) {
    h1311_copy_result r;
    hlthunk_session   s;
    if (!s.attach(fd)) {
        return r;
    }
    const uint64_t da = hlthunk_device_memory_map(
        fd, hlthunk_device_memory_alloc(fd, kH1311DirectBytes, 0, true, false), 0);
    const uint64_t db = hlthunk_device_memory_map(
        fd, hlthunk_device_memory_alloc(fd, kH1311StageBytes, 0, true, false), 0);
    if (da == 0 || db == 0) {
        return r;
    }

    const timing::bytes_bucket & hd = timing::get().h2d_direct;
    const timing::bytes_bucket & rd = timing::get().d2h_direct;
    const timing::bytes_bucket & hs = timing::get().h2d_stage;
    const size_t                 hd0 = hd.copies, hb0 = hd.bytes;
    const size_t                 rd0 = rd.copies, rb0 = rd.bytes;
    const size_t                 hs0 = hs.copies, sb0 = hs.bytes;

    std::vector<uint8_t> src(kH1311DirectBytes);
    for (size_t i = 0; i < src.size(); i++) {
        src[i] = (uint8_t) (i * 13u + 5u);
    }
    std::vector<uint8_t> back(kH1311DirectBytes, 0);
    const bool           dir_up = s.copy_h2d_direct(da, src.data(), kH1311DirectBytes);
    const bool           dir_dn = s.copy_d2h_direct(back.data(), da, kH1311DirectBytes);
    r.direct_exact = dir_up && dir_dn && memcmp(back.data(), src.data(), kH1311DirectBytes) == 0;

    hlthunk_session::staging_buffer stg;
    if (!s.staging_alloc(stg, kH1311StageCap)) {
        s.staging_free(stg);
        return r;
    }
    uint8_t * host = static_cast<uint8_t *>(stg.host);
    for (size_t i = 0; i < kH1311StageCap; i++) {
        host[i] = (uint8_t) (i * 3u + 1u);
    }
    std::vector<uint8_t> sback(kH1311StageBytes, 0);
    const bool           st_up = s.staging_upload_at(stg, kH1311StageOff, db, kH1311StageBytes);
    const bool           st_dn = s.copy_d2h_direct(sback.data(), db, kH1311StageBytes);
    r.stage_exact =
        st_up && st_dn && memcmp(sback.data(), host + kH1311StageOff, kH1311StageBytes) == 0;
    s.staging_free(stg);

    r.census.h2d_direct_copies = hd.copies - hd0;
    r.census.h2d_direct_bytes  = hd.bytes - hb0;
    r.census.d2h_direct_copies = rd.copies - rd0;
    r.census.d2h_direct_bytes  = rd.bytes - rb0;
    r.census.h2d_stage_copies  = hs.copies - hs0;
    r.census.h2d_stage_bytes   = hs.bytes - sb0;
    return r;
}

// The census every arm must match: one h2d_direct (direct upload), two
// d2h_direct (direct readback + staging readback), one h2d_stage.
void expect_h1311_census(const h1311_copy_census & c) {
    EXPECT_EQ(c.h2d_direct_copies, 1u);
    EXPECT_EQ(c.h2d_direct_bytes, kH1311DirectBytes);
    EXPECT_EQ(c.d2h_direct_copies, 2u);
    EXPECT_EQ(c.d2h_direct_bytes, kH1311DirectBytes + kH1311StageBytes);
    EXPECT_EQ(c.h2d_stage_copies, 1u);
    EXPECT_EQ(c.h2d_stage_bytes, kH1311StageBytes);
}

TEST_F(SessionTest, H1311CopyPathsLegacyKnobOff) {
    // h1332/h1465: the copy transport is ON by default; the explicit
    // GGML_GAUDI_SCAL_COPY=0 opt-out turns it off. The early routes are then
    // inert and the three copies round-trip, each billing its bucket exactly
    // once.
    env_writer::setenv("GGML_GAUDI_SCAL_COPY", "0", 1);
    EXPECT_FALSE(scal_copy::enabled()) << "the copy=0 opt-out must turn the copy transport off";

    const h1311_copy_result r = run_h1311_copy_paths(SessionTest::fd);
    ASSERT_TRUE(r.direct_exact) << "copy_h2d_direct/copy_d2h_direct round trip";
    ASSERT_TRUE(r.stage_exact) << "staging_upload_at round trip";
    expect_h1311_census(r.census);

    env_writer::unsetenv("GGML_GAUDI_SCAL_COPY");
}

// The knob predicates are process-lifetime statics, so the ON arm needs a
// FRESH process. This test re-executes the binary with GGML_GAUDI_SCAL_COPY=1
// (plus the child marker) filtered to the probe below.
TEST_F(SessionTest, H1311CopyPathsKnobOnLegacyInFreshProcess) {
    char          exe_buf[4096];
    const ssize_t n = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    ASSERT_GT(n, 0);
    exe_buf[n] = '\0';

    char      log_buf[] = "/tmp/h1311-copy-on-XXXXXX";
    const int log_fd    = mkstemp(log_buf);
    ASSERT_GE(log_fd, 0);
    close(log_fd);
    const std::string log_path(log_buf);

    const pid_t pid = fork();
    ASSERT_GE(pid, 0);
    if (pid == 0) {
        // child: fresh process, the knob latch takes ON, output captured for the parent
        env_writer::setenv("GGML_GAUDI_SCAL_COPY", "1", 1);
        env_writer::setenv("H1311_COPY_CHILD", "1", 1);
        const int out = open(log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (out >= 0) {
            dup2(out, STDOUT_FILENO);
            dup2(out, STDERR_FILENO);
            if (out > STDERR_FILENO) {
                close(out);
            }
        }
        char * const argv[] = {
            exe_buf, const_cast<char *>("--gtest_filter=SessionTest.H1311CopyPathsKnobOnChildProbe"),
            const_cast<char *>("--gtest_color=no"), nullptr
        };
        execv(exe_buf, argv);
        _exit(127);  // exec failed
    }

    int status = 0;
    ASSERT_EQ(waitpid(pid, &status, 0), pid);

    std::ifstream     f(log_path, std::ios::binary);
    const std::string out((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    f.close();
    unlink(log_path.c_str());

    ASSERT_TRUE(WIFEXITED(status)) << out;
    EXPECT_EQ(WEXITSTATUS(status), 0) << out;
    // a skipped child exits 0 but never prints the marker -- that would make the
    // ON arm vacuous, so require the marker.
    EXPECT_NE(out.find("[h1311-copy-on] probe executed"), std::string::npos)
        << "the knob=1 child probe did not run:\n" << out;
}

// Runs only inside the fresh process above (marker set); skipped in the normal
// gate run so the parent process (knob off) never asserts the ON latch.
TEST_F(SessionTest, H1311CopyPathsKnobOnChildProbe) {
    if (getenv("H1311_COPY_CHILD") == nullptr) {
        GTEST_SKIP() << "child-only probe (see H1311CopyPathsKnobOnLegacyInFreshProcess)";
    }
    // The knob is ON in this process; the CI stub has no scal_init, so the
    // transport must be null and every path must fall back to the legacy body.
    ASSERT_TRUE(scal_copy::enabled()) << "the knob=1 latch did not take in the child";
    hlthunk_session s;
    ASSERT_TRUE(s.attach(SessionTest::fd));
    EXPECT_EQ(s.scal_copy_transport(), nullptr)
        << "the stub must not produce a scal_copy without scal_init";

    const h1311_copy_result r = run_h1311_copy_paths(SessionTest::fd);
    EXPECT_TRUE(r.direct_exact) << "copy_h2d_direct/copy_d2h_direct round trip (knob ON)";
    EXPECT_TRUE(r.stage_exact) << "staging_upload_at round trip (knob ON)";
    expect_h1311_census(r.census);
    printf("[h1311-copy-on] probe executed\n");
    fflush(stdout);
}

} // namespace
