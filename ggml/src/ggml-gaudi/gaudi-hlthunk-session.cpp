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

// gaudi-hlthunk-session.cpp — per-fd command-submission session (H3 A5).
// GNU/Clang only like gaudi-cb.cpp: it builds packets via the cb builder.

#include "gaudi-hlthunk-session.h"

#include "gaudi-cb.h"
// h624/D11: complete type for the session-owned kernel cache member's
// destructor (std::unique_ptr<kernel_loader>).
#include "gaudi-kernel-loader.h"
#include "gaudi-scal-stream.h"
#include "gaudi-scal-operands.h"  // h746: scal_handle() for the scal-copy transport
#include "gaudi-sched-arc.h"
#include "gaudi-prof.h"
#include "gaudi-timing.h"
#include "gaudi-ops.h"  // h1266: knob_getenv for the dispatch-teardown reads

// ggml_aligned_malloc/free: the 64 B-aligned allocator ggml itself uses (it pads
// to 64, 256 on s390x), instead of a per-platform pair in this file.
#include "ggml-impl.h"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace ggml::gaudi {

// ---------------------------------------------------------------------------
// GGML_GAUDI_CS_TRACE: the live-CS record (h838/R1). It remembers every driver
// CS this session issues -- {seq, qids, waited} -- and prints the still
// un-retired (LIVE) set at each launcher synchronize() drain and at teardown,
// i.e. exactly the set the KMD counts as "[N active CS]" when the fd closes.
// Active ONLY when the env var is set: with it unset every helper returns
// before touching the registry, so the submit/wait path performs no extra
// submit, no extra wait, issues no ioctl and returns byte-identical values.
// ---------------------------------------------------------------------------
namespace {

bool cs_trace_on() {
    static const bool on = [] {
        const char * v = knob_getenv("GGML_GAUDI_CS_TRACE");
        return v != nullptr && v[0] != '\0';
    }();
    return on;
}

}  // namespace

// h1165: the live-CS registry is a per-fd member (cs_live_ / cs_live_mu_) of
// hlthunk_session, not a file-lifetime map keyed by fd. The move keeps the
// record lifetime (one session per fd, process lifetime) while dropping the
// fd_globals debt. Every helper returns early unless tracing is on.

// record one driver CS (one ioctl) with the qids it carries (deduped, capped)
void hlthunk_session::cs_live_note(uint64_t seq, uint64_t cb, uint32_t ncb, const uint32_t * qids, uint32_t n) {
    if (!cs_trace_on() || seq == 0) {
        return;
    }
    cs_live_rec rec;
    rec.seq = seq;
    rec.cb  = cb;
    rec.ncb = ncb;
    for (uint32_t i = 0; qids != nullptr && i < n; i++) {
        bool dup = false;
        for (uint32_t j = 0; j < rec.nqid && j < 8; j++) {
            if (rec.qids[j] == qids[i]) {
                dup = true;
                break;
            }
        }
        if (dup) {
            continue;
        }
        if (rec.nqid < 8) {
            rec.qids[rec.nqid] = qids[i];
        }
        rec.nqid++;
    }
    std::lock_guard<std::mutex> lk(cs_live_mu_);
    cs_live_.push_back(rec);
}

void hlthunk_session::cs_live_waited(uint64_t seq) {
    if (!cs_trace_on() || seq == 0) {
        return;
    }
    std::lock_guard<std::mutex> lk(cs_live_mu_);
    for (auto & r : cs_live_) {
        if (r.seq == seq) {
            r.waited = true;
            break;
        }
    }
}

// h1165: the live-CS report is a member so it reads THIS session's own
// registry; the fd-keyed free function below only looks the session up.
// Silent unless GGML_GAUDI_CS_TRACE.
void hlthunk_session::cs_live_report(const char * tag) {
    if (!cs_trace_on()) {
        return;
    }
    // h838/R1: the driver's dcore-0 CQ floor. scal allocates its completion
    // queues at first_available_cq+n, so a floor >= 2 means scal could not have
    // taken CQ0/CQ1. One ioctl; hlthunk_get_sync_manager_info is already linked
    // in this library (gaudi-hlthunk-shim.cpp) and declared via the shim header.
    struct hlthunk_sync_manager_info smq{};
    const int                          smq_rc = hlthunk_get_sync_manager_info(fd_, 0, &smq);
    std::lock_guard<std::mutex>        lk(cs_live_mu_);
    size_t                             live = 0;
    for (const auto & r : cs_live_) {
        if (!r.waited) {
            live++;
        }
    }
    fprintf(stderr,
            "[cs-live] fd %d %s: %zu recorded, %zu LIVE; first_available_cq(dcore0)=%u (smq rc=%d)\n", fd_,
            tag, cs_live_.size(), live,
            smq_rc == 0 ? smq.first_available_cq : 0u, smq_rc);
    for (const auto & r : cs_live_) {
        if (r.waited) {
            continue;
        }
        char   qb[64] = { 0 };
        size_t off    = 0;
        for (uint32_t j = 0; j < r.nqid && j < 8; j++) {
            off += (size_t) snprintf(qb + off, sizeof(qb) - off, j == 0 ? "%u" : ",%u", r.qids[j]);
        }
        if (r.nqid > 8) {
            snprintf(qb + off, sizeof(qb) - off, ",...(%u tot)", r.nqid);
        }
        fprintf(stderr, "[cs-live]   seq %llu cb 0x%llx ncb %u qids [%s]\n",
                (unsigned long long) r.seq, (unsigned long long) r.cb, r.ncb, qb);
    }
}

// The fd-keyed entry point, called from the launcher's synchronize() (the
// session is alive there). No-op if no session exists for fd.
void gaudi_cs_live_report(int fd, const char * tag) {
    if (!cs_trace_on()) {
        return;
    }
    if (hlthunk_session * s = gaudi_session_peek(fd)) {
        s->cs_live_report(tag);
    }
}

// CS wait timeout (see the header): read once — a pass either fits or it does
// not, and expiring is already the anomalous path.
static uint64_t timeout_from_env(const char * name, uint64_t fallback_us) {
    if (const char * s = knob_getenv(name); s != nullptr && s[0] != '\0') {
        const unsigned long long us = strtoull(s, nullptr, 0);
        if (us != 0) {
            return (uint64_t) us;
        }
    }
    return fallback_us;
}

uint64_t hlthunk_session::default_timeout_us() {
    static const uint64_t v = timeout_from_env("GGML_GAUDI_CS_TIMEOUT_US", (uint64_t) 5 * 1000 * 1000);
    return v;
}

uint64_t hlthunk_session::batch_timeout_us() {
    // a max-size batch pass is a chain of up to 256 chunks; 60 s is three
    // orders of magnitude over a decode pass and still 7x the 8 s pass that
    // tripped the generic timeout on 2026-10-30.
    static const uint64_t v = timeout_from_env("GGML_GAUDI_BATCH_TIMEOUT_US", (uint64_t) 60 * 1000 * 1000);
    return v;
}

// h829/R1: the KMD's per-CS submission timeout, in SECONDS. The driver default
// is 30 s; when the engine CQ is scal-owned (scal_init reprograms it,
// gaudi-scal-init.cpp) a batch pass can outlive its host reference and the
// default watchdog resets the card. GGML_GAUDI_CS_TIMEOUT_S (integer seconds;
// unset/0 keeps the driver default) is a per-submission argument
// (hlthunk_command_submission_timeout sets HL_CS_FLAGS_CUSTOM_TIMEOUT + the
// per-CS `timeout`), so submit_at/submit_at_group survive the pass. This is the
// SUBMISSION budget, NOT the wait budget (_CS_TIMEOUT_US/_BATCH_TIMEOUT_US).
// h849: with GGML_GAUDI_GROUP_SKIP_RESET on, OR HL_CS_FLAGS_SKIP_RESET_ON_TIMEOUT
// (0x400) into every CS this session submits so the KMD's per-CS watchdog (the
// "not finished in N seconds" reset) logs the timeout WITHOUT resetting the card
// (command_submission.c cs_timedout). It rides cs_submit rather than only the
// group submit because the copy CS on the same run is ALSO un-retired and would
// otherwise trip its own 30 s TDR and reset the card mid-run, masking the group
// read. The success path is unchanged (the flag is read only on timeout).
// Unset/empty/exactly "0" = OFF: no flag, no print, byte-identical submit.
static bool group_skip_reset_enabled() {
    static const bool on = [] {
        const char * v = knob_getenv("GGML_GAUDI_GROUP_SKIP_RESET");
        return v != nullptr && v[0] != '\0' && strcmp(v, "0") != 0;
    }();
    return on;
}

static int cs_submit(int fd, hlthunk_cs_in * in, hlthunk_cs_out * out) {
    static const uint32_t secs = [] {
        const char * s = knob_getenv("GGML_GAUDI_CS_TIMEOUT_S");
        return (s != nullptr && s[0] != '\0') ? (uint32_t) strtoul(s, nullptr, 0) : 0u;
    }();
    // h849: cs_submit maps in->flags to the KMD cs_flags verbatim (the timeout
    // path ORs CUSTOM_TIMEOUT on top), so the two flags compose.
    if (group_skip_reset_enabled()) {
        in->flags |= 0x400u;  // HL_CS_FLAGS_SKIP_RESET_ON_TIMEOUT
        static bool logged = false;
        if (!logged) {
            logged = true;
            fprintf(stderr, "[gaudi-h849-skipreset] TDR suppression ON (flags 0x%x)\n", in->flags);
        }
    }
    if (secs != 0) {
        return hlthunk_command_submission_timeout(fd, in, out, secs);
    }
    return hlthunk_command_submission(fd, in, out);
}

// read per call so tests/scripts can flip it without restarting the process
submit_transport gaudi_submit_transport_from_env() {
    const char * t = getenv("GAUDI_SUBMIT");
    if (t != nullptr && strcmp(t, "legacy") == 0) {
        return submit_transport::legacy;
    }
    if (t != nullptr && strcmp(t, "stream") == 0) {
        return submit_transport::stream;  // rung-1 v3: scal ccb ring
    }
    if (t != nullptr && strcmp(t, "sched") == 0) {
        return submit_transport::sched_arc;  // rung-1 v2 envelope
    }
    // Default: the direct-CS path. Both envelope transports need scal/ZMQ
    // firmware on the device; the production card runs without it, and on a
    // fresh device the completion DB's init CB never completes (h3-oracle-notes
    // §24). GAUDI_SUBMIT=sched|stream still selects the envelope explicitly.
    return submit_transport::legacy;
}

// h624/D11: the session-owned kernel cache's deleter, defined here where
// kernel_loader is complete (the header only forward-declares it).
void kernel_loader_deleter::operator()(kernel_loader * p) const {
    delete p;
}

// h756: forward declarations — the destructor below releases the staging-CG
// value buffer via cb_free_host, whose definition sits further down.
static void * cb_alloc_host(size_t bytes);
static void   cb_free_host(void * p, size_t bytes);

hlthunk_session::~hlthunk_session() {
    // h838/R1: teardown runs after the device has hlthunk_close()d the fd; the
    // un-retired set is the "[N active CS]" the KMD counted. Env-gated.
    if (fd_ >= 0) {
        cs_live_report("session-dtor");
    }
    // the persistent copy CB is ours to release (one unmap, at teardown)
    free_cb(copy_cb_);
    // h782: the GGML_GAUDI_STAGING_CG completion word is now a host page mapped
    // into the device MMU (the in-band signal's DMA destination). Release the
    // mapping and the page; no scal shim is needed for it any more.
    if (staging_cg_word_ != nullptr) {
        if (staging_cg_word_va_ != 0 && ok()) {
            hlthunk_memory_unmap(fd_, staging_cg_word_va_);
        }
        cb_free_host(staging_cg_word_, 64);
        staging_cg_word_    = nullptr;
        staging_cg_word_va_ = 0;
    }
    if (staging_cg_val_host_ != nullptr) {
        if (staging_cg_val_va_ != 0 && ok()) {
            hlthunk_memory_unmap(fd_, staging_cg_val_va_);
        }
        cb_free_host(staging_cg_val_host_, 64);
        staging_cg_val_host_ = nullptr;
    }
    // h612: no fd lookup here. The scal ring (`stream_`) is destroyed after
    // this body and releases its own SET_MODE hold into `debug_`, which is
    // declared before it and therefore still alive; `debug_`'s destructor
    // clears any residual hold. Looking the session up by fd would be unsafe
    // while the session cache is itself being destroyed.
}

// h1311: the three lazily-owned scal facilities (see the header). Const and
// allocation-free: it only reads the borrowed pointer and two unique_ptrs.
bool hlthunk_session::scal_active() const {
    return scal_ops_ != nullptr || stream_ != nullptr || scal_copy_ != nullptr;
}

bool hlthunk_session::attach(int fd) {
    if (fd < 0) {
        return false;
    }
    if (hlthunk_get_hw_ip_info(fd, &hw_ip_) != 0) {
        return false;
    }

    if (!gaudi_hlthunk_version_check() && knob_getenv("GGML_GAUDI_STRICT_VERSION") != nullptr) {
        return false;
    }

    // copy channel: first user-owned PDMA channel, stream 0
    const uint64_t pdma_mask = hw_ip_.pdma_user_owned_ch_mask;
    uint32_t       pdma_ch   = 0;
    if (pdma_mask != 0) {
        for (uint32_t ch = 0; ch < 32; ch++) {
            if (pdma_mask & (1ull << ch)) {
                pdma_ch = ch;
                break;
            }
        }
    }
    copy_qid_ = gaudi2_pdma_qid(pdma_ch);

    // launch queue: first enabled TPC, stream 0 (GGML_GAUDI_TPC overrides —
    // the FW bring-up path runs on a dcore whose SM is reachable, dcore3)
    uint32_t tpc = 0;
    if (hw_ip_.tpc_enabled_mask_ext != 0) {
        for (uint32_t i = 0; i < GAUDI2_NUM_TPCS; i++) {
            if (hw_ip_.tpc_enabled_mask_ext & (1ull << i)) {
                tpc = i;
                break;
            }
        }
    }
    if (const char * v = knob_getenv("GGML_GAUDI_TPC"); v != nullptr && v[0] != '\0') {
        const unsigned long n = strtoul(v, nullptr, 0);
        if (n < GAUDI2_NUM_TPCS) {
            tpc = (uint32_t) n;
        }
    }
    launch_qid_ = gaudi2_tpc_qid(tpc);

    // staging DMA packet size. The 64 KiB default comes from a 2026-10-27
    // observation that a 192 KiB single LinDma did not retire (§7); the packet
    // size field is 32-bit, so the cap may be conservative, and the host-mapped
    // staging image is PCIe-bound — fewer, larger packets may pay. The probe
    // knob is GGML_GAUDI_STAGE_CHUNK (bytes, 4 KiB..4 MiB).
    if (const char * v = knob_getenv("GGML_GAUDI_STAGE_CHUNK"); v != nullptr && v[0] != '\0') {
        const unsigned long n = strtoul(v, nullptr, 0);
        if (n >= 0x1000 && n <= 0x400000) {
            stage_chunk_ = n;
        }
    }

    fd_ = fd;
    return true;
}

// 64 B alignment is what the oracle-notes CB model requires, and that is exactly
// what ggml's allocator guarantees on every platform -- one allocator for the
// process instead of a _WIN32 / aligned_alloc pair here.
static void * cb_alloc_host(size_t bytes) {
    return ggml_aligned_malloc((bytes + 63) & ~(size_t) 63);
}

static void cb_free_host(void * p, size_t bytes) {
    ggml_aligned_free(p, (bytes + 63) & ~(size_t) 63);
}

bool hlthunk_session::alloc_cb(cb_buffer & cb, size_t payload_bytes) {
    if (!ok()) {
        return false;
    }

    cb.capacity = ((payload_bytes + 4096) + 63) & ~(size_t) 63;  // + ARC-suffix headroom
    cb.host     = cb_alloc_host(cb.capacity);
    if (cb.host == nullptr) {
        return false;
    }
    memset(cb.host, 0, cb.capacity);

    cb.device_va = 0;
    {
        scoped_timing t(timing::get().host_map);
        cb.device_va = hlthunk_host_memory_map(fd_, cb.host, /*hint*/ 0, cb.capacity);
    }
    if (cb.device_va == 0) {
        cb_free_host(cb.host, cb.capacity);
        cb.host = nullptr;
        return false;
    }
    return true;
}

void hlthunk_session::free_cb(cb_buffer & cb) {
    if (cb.device_va != 0 && ok()) {
        scoped_timing t(timing::get().unmap_cb);
        hlthunk_memory_unmap(fd_, cb.device_va);
    }
    if (cb.host != nullptr) {
        cb_free_host(cb.host, cb.capacity);
    }
    cb = cb_buffer{};
}

uint64_t hlthunk_session::submit_legacy(const cb_buffer & cb, uint32_t payload_bytes, uint32_t qid) {
    hl_cs_chunk chunk{};
    chunk.cb_handle      = cb.device_va;  // user CB: the mapped device VA
    chunk.queue_index    = qid;
    chunk.cb_size        = payload_bytes;
    chunk.cs_chunk_flags = GAUDI_HL_CS_CHUNK_FLAGS_USER_ALLOC_CB;

    hlthunk_cs_in  in{};
    hlthunk_cs_out out{};
    in.chunks_execute     = &chunk;
    in.num_chunks_execute = 1;

    {
        scoped_timing t(timing::get().submit);
        if (hlthunk_command_submission(fd_, &in, &out) != 0) {
            return 0;
        }
    }
    cs_live_note(out.seq, cb.device_va, 1, &qid, 1);
    return out.seq;
}

// ---------------------------------------------------------------------------
// h855 — GGML_GAUDI_QMAN_RESTORE: the QMAN-restore experiment.
//
// scal's Scal_Gaudi2::resetQMANs() (scal_init_gaudi2.cpp:455-509) writes three
// QMAN registers once, after the KMD's gaudi2_init_qman_cp (gaudi2.c:5747) set
// them, and the KMD never re-applies them (gaudi2_restore_user_qm_registers
// only clears fence counters + arb_cfg_0):
//     cp_ext_switch = 0, arc_cq_cfg0 = 1, cq_cfg0[4] = 1
// h854's candidate cause: if those gate the PQE completion write, an hlthunk CS
// never reaches the SOB/monitor/CQ0 path (h848/h849: BUSY raw=1). After
// scal_init and before the first driver CS, this seam replays the KMD's values.
// h858: CORE-ONLY. h855 proved the CP *accepts* cq_cfg0[*]=0, arc_cq_cfg0=0 and
// cp_ext_switch=0 and *refuses* cp_cfg (0x890) with a write sec violation, so
// the three core writes are the only ones the CP will take from userspace; the
// cp_cfg.switch_en and CP_MSG_BASE0/1 re-asserts are deferred (h855 aborted at
// cp_cfg, which is written before CP_MSG, so they were never reached anyway).
// It does NOT touch arb_cfg_0 — scal's 0x110 is the live arbiter enable; the
// KMD zeroes it on a *reset*, so writing 0 here would disable submission.
//
// Default OFF: unset / empty / "0" issues no submit, reads no register, and the
// submit path is byte-identical.
namespace {

constexpr uint32_t QMAN_W = 0xA000;  // c_dccm_to_qm_offset: the WReg32-local base

// QMAN register block offsets (verified against gaudi2 mmPDMA0_QM_*: cq_cfg0[4]
// at 0x4C8A0F0, arc_cq_cfg0 at 0x4C8A800, cp_ext_switch at 0x4C8A894, etc.).
constexpr uint32_t R_CQ_CFG0       = QMAN_W + 0x0E0;  // cq_cfg0[0], +4*i (i<5)
// h858: the cp_cfg / CP_MSG constants are the deferred writes — kept so the
// full h855 program can be restored by name, not compiled in.
[[maybe_unused]] constexpr uint32_t R_CP_MSG0_LO    = QMAN_W + 0x1F0;  // +4*cp
[[maybe_unused]] constexpr uint32_t R_CP_MSG0_HI    = QMAN_W + 0x204;
[[maybe_unused]] constexpr uint32_t R_CP_MSG1_LO    = QMAN_W + 0x218;
[[maybe_unused]] constexpr uint32_t R_CP_MSG1_HI    = QMAN_W + 0x22C;
constexpr uint32_t R_ARC_CQ_CFG0   = QMAN_W + 0x800;
[[maybe_unused]] constexpr uint32_t R_CP_CFG        = QMAN_W + 0x890;
constexpr uint32_t R_CP_EXT_SWITCH = QMAN_W + 0x894;
[[maybe_unused]] constexpr uint32_t NUM_CP_PER_QMAN = 5;  // gaudi2.h NUM_OF_CP_PER_QMAN

// gaudi2_init_qman_cp values: CFG_BASE(0x1000007FF8000000) +
// mmDCORE0_SYNC_MNGR_OBJS_MON_PAY_ADDRL_0 (0x4108000) / _SOB_OBJ_0 (0x4100000).
[[maybe_unused]] constexpr uint32_t KMD_MSG0_LO = 0xFC108000u;
[[maybe_unused]] constexpr uint32_t KMD_MSG0_HI = 0x1000007Fu;
[[maybe_unused]] constexpr uint32_t KMD_MSG1_LO = 0xFC100000u;
[[maybe_unused]] constexpr uint32_t KMD_MSG1_HI = 0x1000007Fu;

// h943: the CFG-space VA the witness must read. h915 proved the old base
// (PDMA0_QM_BASE = 0x4C8A000) is a *DCCM offset*, not CFG space: it dropped
// the cfg_base prefix and READBLOCK failed with -EINVAL seven times. The
// working form is exactly tests/gaudi-bringup.cpp:5794,5805,5820's
//   cfg_base + dccm_base[b] + off
// with PDMA0's DCCM row (ARC41, gaudi-scal-init.cpp:296) and the QMAN window:
//   CFG_BASE (0x1000007FF8000000) + 0x4C80000 + QMAN_W (0xA000) + off
//                        = 0x1000007FFCC8A000 + off.  (old base + CFG_BASE)
// The offsets below are in-block (pdma0_qm_regs.h), added to PDMA0_QM_CFG.
// The copy arm (STAGING_QID unset) rides PDMA0 (qid 0..3).
constexpr uint64_t PDMA0_QM_DCCM = 0x4C80000ull;           // ARC41 DCCM, gaudi-scal-init.cpp:296
constexpr uint64_t PDMA0_QM_CFG  = 0x1000007FF8000000ull +  // cfg_base, gaudi-bringup.cpp:5794
                                   PDMA0_QM_DCCM + QMAN_W;  // 0x1000007FFCC8A000
static_assert((PDMA0_QM_CFG >> 32) == 0x1000007Full, "h943: PDMA0 QMAN base must be in cfg space");
static_assert(QMAN_W + 0x894 < 0x10000u, "h943: every QMAN offset must stay inside the 16-bit DCCM block");
constexpr uint32_t W_PQ_CFG1_0 = 0x0B0, W_PQ_STS0_0 = 0x0C0, W_CQ_STS0_0 = 0x0F4,
                   W_CQ_CFG0_4 = 0x0F0, W_ARC_CQ_CFG0 = 0x800, W_CP_CFG = 0x890,
                   W_CP_EXT_SWITCH = 0x894;

bool qman_restore_enabled() {
    static const bool on = [] {
        const char * v = knob_getenv("GGML_GAUDI_QMAN_RESTORE");
        return v != nullptr && v[0] != '\0' && strcmp(v, "0") != 0;
    }();
    return on;
}

// h944: the sacrificial submission qid. The shipped restore rides the copy qid,
// so a restore CB that never retires heads the copy CS (h943: copy CS seq 35 is
// BUSY behind restore seq 34 on qid 0). GGML_GAUDI_QMAN_RESTORE_QID moves the
// PDMA copy restore to a *different stream of the same QMAN*: the QMAN register
// file is shared by its 4 PQs, so the WReg32s still land on the copy's QMAN, but
// the restore can never sit in front of the copy's PQ. Knob:
//   unset / "" / "copy" -> the copy qid (h943 behaviour, byte-identical)
//   "auto"              -> the next stream of the SAME QMAN: (q & ~3) | ((q+1)&3)
//   "<n>"               -> exactly qid n
// Only PDMA qids (the copy path, qid < GAUDI2_QID_DCORE0_EDMA_0_0) are
// redirected; launch/TCB restores keep their qid.
static uint32_t qman_restore_submit_qid(uint32_t copy_qid) {
    if (copy_qid >= GAUDI2_QID_DCORE0_EDMA_0_0) {
        return copy_qid;
    }
    const char * v = knob_getenv("GGML_GAUDI_QMAN_RESTORE_QID");
    if (v == nullptr || v[0] == '\0' || strcmp(v, "copy") == 0) {
        return copy_qid;
    }
    if (strcmp(v, "auto") == 0) {
        constexpr uint32_t m = GAUDI2_PQ_PER_QMAN - 1;  // 3
        return (copy_qid & ~m) | ((copy_qid + 1u) & m);
    }
    const unsigned long n = strtoul(v, nullptr, 0);
    return n < 512 ? (uint32_t) n : copy_qid;
}

std::vector<uint8_t> build_qman_restore_program() {
    cb::builder b;
    b.reserve(320);
    // h858: core-only — the writes h855's CP accepted. No cp_cfg (0x890, the
    // register that faulted) and no CP_MSG re-assert (never reached).
    for (uint32_t i = 0; i < 5; i++) {
        b.wreg32(R_CQ_CFG0 + 4 * i, 0, cb::barrier::none);  // scal wrote [4]=1
    }
    b.wreg32(R_ARC_CQ_CFG0, 0, cb::barrier::none);          // scal wrote 1
    b.wreg32(R_CP_EXT_SWITCH, 0, cb::barrier::none);       // scal wrote 0; re-assert
    return b.bytes();
}

}  // namespace

void hlthunk_session::log_pdma_qman_witness(const char * tag) {
    if (!qman_restore_enabled() || !ok() || gaudi_hlthunk_is_stub()) {
        return;
    }
    if (!qman_debug_mode_set_) {
        hl_debug_args mode{};
        mode.op     = GAUDI_HL_DEBUG_OP_SET_MODE;
        mode.enable = 1;
        if (hlthunk_debug(fd_, &mode) != 0) {
            fprintf(stderr, "[h855-qman] %s witness: SET_MODE failed\n", tag);
            return;
        }
        qman_debug_mode_set_ = true;
    }
    auto rd = [&](uint32_t off, uint32_t * v) -> bool {
        const uint64_t addr = PDMA0_QM_CFG + off;
        // h943 fail-safe: a READBLOCK to a malformed address can reset the
        // card, so refuse before the ioctl. The working form keeps every
        // address in cfg space (0x1000007F........) and 4-byte aligned; if
        // either check fails, skip the read and report rc=0.
        if ((addr & 3ull) != 0 || (addr >> 32) != 0x1000007Full) {
            return false;
        }
        hl_debug_params_read_block rb{};
        rb.cfg_address  = addr;
        rb.user_address = (uint64_t) (uintptr_t) v;
        rb.size         = sizeof(*v);
        rb.flags        = 0;
        hl_debug_args d{};
        d.op         = GAUDI_HL_DEBUG_OP_READBLOCK;
        d.input_ptr  = (uint64_t) (uintptr_t) &rb;
        d.input_size = sizeof(rb);
        return hlthunk_debug(fd_, &d) == 0;
    };
    // The four target registers, then the two status words. cp_cfg is read in
    // the same batch as its neighbours: it is the KMD-set SWITCH_EN sentinel
    // and MUST read 1 -- a value without its sentinel at the same point and
    // the same read is not evidence.
    uint32_t cq4 = 0, arc = 0, ext = 0, cpcfg = 0, pqcfg1 = 0, pqsts = 0, cqsts = 0;
    const int r_cq4 = rd(W_CQ_CFG0_4, &cq4), r_arc = rd(W_ARC_CQ_CFG0, &arc),
              r_ext = rd(W_CP_EXT_SWITCH, &ext), r_cp = rd(W_CP_CFG, &cpcfg),
              r_pqc = rd(W_PQ_CFG1_0, &pqcfg1), r_pq = rd(W_PQ_STS0_0, &pqsts),
              r_cq = rd(W_CQ_STS0_0, &cqsts);
    const bool reads_ok  = r_cq4 && r_arc && r_ext && r_cp && r_pqc && r_pq && r_cq;
    const bool sent_ok   = r_cp && cpcfg == 1;          // SWITCH_EN == 1
    const bool nonzero   = (cq4 | arc | ext | cpcfg) != 0;  // any target non-zero
    // LIVE == the CFG aperture reads live QMAN state here (all reads succeed,
    // the sentinel is 1, and at least one target is non-zero). DEAD == the
    // aperture is closed at this point: the raw values are not evidence.
    const char * verdict = (reads_ok && sent_ok && nonzero) ? "LIVE" : "DEAD";
    fprintf(stderr,
            "[h943-cfg] %s %s PDMA0: cq_cfg0[4]=0x%08x arc_cq_cfg0=0x%08x cp_ext_switch=0x%08x "
            "cp_cfg=0x%08x (sentinel=%s) pq_cfg1=0x%08x pq_sts0=0x%08x cq_sts0=0x%08x "
            "rc=%d%d%d%d%d%d%d\n",
            tag, verdict, cq4, arc, ext, cpcfg, sent_ok ? "OK" : "CLOSED", pqcfg1, pqsts, cqsts,
            r_cq4, r_arc, r_ext, r_cp, r_pqc, r_pq, r_cq);
}

void hlthunk_session::maybe_restore_qman(uint32_t qid) {
    if (!qman_restore_enabled() || !ok() || qid >= 512 || qman_restored_[qid]) {
        return;
    }
    qman_restored_[qid] = true;
    if (const char * t = knob_getenv("GGML_GAUDI_CS_TRACE"); t != nullptr && t[0] != '\0') {
        fprintf(stderr, "[cs-trace] qman-restore qid=%u\n", qid);
    }
    // before-value (for the copy qid's PDMA0 QMAN): proves whether scal's writes
    // are still in place when we start. PDMA0 = channels 0..3.
    if (qid <= 3) {
        log_pdma_qman_witness("pre-restore");
    }
    const std::vector<uint8_t> prog = build_qman_restore_program();
    cb_buffer cb;
    if (!alloc_cb(cb, prog.size())) {
        fprintf(stderr, "[h855-qman] qid %u restore: cb alloc failed\n", qid);
        return;
    }
    memcpy(cb.host, prog.data(), prog.size());
    // h944: submit on the sacrificial qid (same QMAN, next stream by default
    // knob); the copy qid only names which QMAN's registers are restored.
    const uint32_t submit_qid = qman_restore_submit_qid(qid);
    const uint64_t seq = submit_legacy(cb, (uint32_t) prog.size(), submit_qid);
    // h943: after-value -- read the same registers once the restore CB has been
    // submitted, before the copy CS. The three points (pre-restore /
    // post-restore / at-copycs) show whether scal's writes survive, whether the
    // restore CB is taken, and the state at a blocked copy CS. Guarded read;
    // each point carries its own cp_cfg sentinel. PDMA0 = channels 0..3.
    if (qid <= 3) {
        log_pdma_qman_witness("post-restore");
    }
    // keep the CB mapped: the QMAN fetches it async and the CS never retires.
    qman_restore_keep_.push_back(cb);
    fprintf(stderr, "[h855-qman] restore copy_qid=%u submit_qid=%u %zu B seq=%llu\n", qid,
            submit_qid, prog.size(), (unsigned long long) seq);
}

uint64_t hlthunk_session::submit_at(uint64_t cb_va, uint32_t cb_size, uint32_t qid) {
    if (!ok() || cb_va == 0 || cb_size == 0) {
        fprintf(stderr, "ggml-gaudi: submit_at refused before the ioctl: ok=%d fd=%d cb=0x%llx "
                        "size=%u qid=%u\n",
                (int) ok(), fd_, (unsigned long long) cb_va, cb_size, qid);
        return 0;
    }
    maybe_restore_qman(qid);  // h855: env-off returns immediately, byte-identical
    if (const char * t = knob_getenv("GGML_GAUDI_CS_TRACE"); t != nullptr && t[0] != '\0') {
        fprintf(stderr, "[cs-trace] submit_at cb=0x%llx size=%u qid=%u\n",
                (unsigned long long) cb_va, cb_size, qid);
    }
    last_was_sched_ = false;  // wait() must use hlthunk_wait_for_cs for this CS
    hl_cs_chunk chunk{};
    chunk.cb_handle      = cb_va;  // a device VA (SRAM/DRAM CB), not a kernel handle
    chunk.queue_index    = qid;
    chunk.cb_size        = cb_size;
    // the working reference (HCK test core, notes §23) sets USER_ALLOC_CB on
    // SRAM chunks too: the flag means "cb_handle is a user-supplied device VA",
    // not "host-mapped"
    chunk.cs_chunk_flags = GAUDI_HL_CS_CHUNK_FLAGS_USER_ALLOC_CB;

    hlthunk_cs_in  in{};
    hlthunk_cs_out out{};
    in.chunks_execute     = &chunk;
    in.num_chunks_execute = 1;

    {
        scoped_timing t(timing::get().submit);
        if (cs_submit(fd_, &in, &out) != 0) {
            fprintf(stderr, "ggml-gaudi: submit_at: ioctl failed (cb 0x%llx size %u qid %u): %s\n",
                    (unsigned long long) cb_va, cb_size, qid, strerror(errno));
            return 0;
        }
    }
    if (out.seq == 0) {
        fprintf(stderr, "ggml-gaudi: submit_at: ioctl ok but seq 0 (cb 0x%llx size %u qid %u)\n",
                (unsigned long long) cb_va, cb_size, qid);
    }
    cs_live_note(out.seq, cb_va, 1, &qid, 1);
    return out.seq;
}

uint64_t hlthunk_session::submit_at_group(const cb_at * cbs, uint32_t n) {
    if (!ok() || cbs == nullptr || n == 0 || n > max_cs_chunks) {
        return 0;
    }
    // direct-CS only: the sched-ARC envelope and the scal ccb ring each
    // dispatch a single engine group, so a multi-qid group cannot ride them
    if (gaudi_submit_transport_from_env() != submit_transport::legacy) {
        return 0;
    }
    for (uint32_t i = 0; i < n; i++) {
        if (cbs[i].cb_va == 0 || cbs[i].cb_size == 0) {
            return 0;
        }
    }
    // h855: restore each distinct qid in the group once, before the group CS.
    for (uint32_t i = 0; i < n; i++) {
        maybe_restore_qman(cbs[i].qid);
    }
    last_was_sched_ = false;  // wait() must use hlthunk_wait_for_cs for this CS

    if (const char * t = knob_getenv("GGML_GAUDI_CS_TRACE"); t != nullptr && t[0] != '\0') {
        for (uint32_t i = 0; i < n; i++) {
            fprintf(stderr, "[cs-trace] submit_group[%u/%u] cb=0x%llx size=%u qid=%u\n", i, n,
                    (unsigned long long) cbs[i].cb_va, cbs[i].cb_size, cbs[i].qid);
        }
    }

    std::vector<hl_cs_chunk> chunks(n);
    for (uint32_t i = 0; i < n; i++) {
        chunks[i].cb_handle      = cbs[i].cb_va;  // device VA, like submit_at
        chunks[i].queue_index    = cbs[i].qid;
        chunks[i].cb_size        = cbs[i].cb_size;
        chunks[i].cs_chunk_flags = GAUDI_HL_CS_CHUNK_FLAGS_USER_ALLOC_CB;
    }

    hlthunk_cs_in  in{};
    hlthunk_cs_out out{};
    in.chunks_execute     = chunks.data();
    in.num_chunks_execute = n;
    {
        scoped_timing t(timing::get().submit);
        if (cs_submit(fd_, &in, &out) != 0) {
            fprintf(stderr, "ggml-gaudi: submit_at_group: ioctl failed for %u chunks: %s\n", n,
                    strerror(errno));
            return 0;
        }
    }
    if (cs_trace_on()) {  // env-off: no allocation, byte-identical submit path
        std::vector<uint32_t> qids(n);
        for (uint32_t i = 0; i < n; i++) {
            qids[i] = cbs[i].qid;
        }
        cs_live_note(out.seq, cbs[0].cb_va, n, qids.data(), n);
    }
    return out.seq;
}

uint32_t hlthunk_session::completion_dcore(uint32_t qid) {
    if (const char * v = getenv("GAUDI_SM_DCORE"); v != nullptr && v[0] != '\0') {
        const unsigned long n = strtoul(v, nullptr, 0);
        if (n < 4) {
            return (uint32_t) n;
        }
    }
    const uint32_t dcore = gaudi2_qid_dcore(qid);
    return dcore < 4 ? dcore : 0;  // global QMAN: the historic dcore0
}

uint64_t hlthunk_session::submit(cb_buffer & cb, uint32_t payload_bytes, uint32_t qid) {
    if (!ok() || cb.device_va == 0 || payload_bytes == 0 || payload_bytes > cb.capacity) {
        return 0;
    }

    const submit_transport transport = gaudi_submit_transport_from_env();
    if (const char * t = knob_getenv("GGML_GAUDI_CS_TRACE"); t != nullptr && t[0] != '\0') {
        fprintf(stderr, "[cs-trace] submit cb=0x%llx size=%u qid=%u transport=%d\n",
                (unsigned long long) cb.device_va, payload_bytes, qid, (int) transport);
    }
    if (transport != submit_transport::legacy) {
        // completion DB lazily brings up CQ + sync objects on first use (its
        // init CB rides the selected transport too — gaudi_dispatch_ecb routes
        // the debug envelope or the scal ccb ring). The ccb transport only
        // dispatches to TPC groups, so its init CB goes to the launch queue
        // (the copy queue is a PDMA group there).
        const uint32_t init_qid = transport == submit_transport::stream ? launch_qid_ : copy_qid();
        if (!comp_.ensure_init(fd_, hw_ip_, init_qid, completion_dcore(init_qid))) {
            return 0;
        }
        payload_bytes = comp_.patch_group_tail((uint8_t *) cb.host, cb.capacity, payload_bytes,
                                               /*first_in_group*/ true, /*group_chunks*/ 1);
        if (payload_bytes == 0 || !gaudi_dispatch_ecb(fd_, cb.device_va, payload_bytes, qid)) {
            return 0;
        }
        last_was_sched_ = true;
        return comp_.next_seq();
    }

    last_was_sched_ = false;
    return submit_legacy(cb, payload_bytes, qid);
}

uint64_t hlthunk_session::submit_group(cb_buffer * cbs, const uint32_t * payloads, uint32_t n, uint32_t qid) {
    if (!ok() || cbs == nullptr || payloads == nullptr || n == 0) {
        return 0;
    }
    const submit_transport transport = gaudi_submit_transport_from_env();
    if (transport == submit_transport::legacy) {
        // legacy transport: fall back to one CS with n chunks
        std::vector<hl_cs_chunk> chunks(n);
        for (uint32_t i = 0; i < n; i++) {
            chunks[i].cb_handle      = cbs[i].device_va;
            chunks[i].queue_index    = qid;
            chunks[i].cb_size        = payloads[i];
            chunks[i].cs_chunk_flags = GAUDI_HL_CS_CHUNK_FLAGS_USER_ALLOC_CB;
        }
        hlthunk_cs_in  in{};
        hlthunk_cs_out out{};
        in.chunks_execute     = chunks.data();
        in.num_chunks_execute = n;
        last_was_sched_       = false;
        if (hlthunk_command_submission(fd_, &in, &out) != 0) {
            return 0;
        }
        cs_live_note(out.seq, cbs[0].device_va, n, &qid, 1);  // all n chunks share this qid
        return out.seq;
    }

    // see submit(): the ccb transport brings the completion DB up on the
    // launch queue, the envelope path keeps using the copy queue
    const uint32_t init_qid = transport == submit_transport::stream ? launch_qid_ : copy_qid();
    if (!comp_.ensure_init(fd_, hw_ip_, init_qid, completion_dcore(init_qid))) {
        return 0;
    }
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t grown = comp_.patch_group_tail((uint8_t *) cbs[i].host, cbs[i].capacity, payloads[i],
                                                      /*first_in_group*/ i == 0, n);
        if (grown == 0 || !gaudi_dispatch_ecb(fd_, cbs[i].device_va, grown, qid)) {
            return 0;
        }
    }
    last_was_sched_ = true;
    return comp_.next_seq();
}

bool hlthunk_session::wait(uint64_t seq, uint64_t timeout_us, uint32_t * status) {
    if (!ok() || seq == 0) {
        return false;
    }

    if (last_was_sched_) {
        // no CS seq exists on the sched-ARC path — seq is the completion
        // counter handed out at submit time
        return comp_.wait(seq, timeout_us, status);
    }

    uint32_t st = 0;
    {
        scoped_timing t(timing::get().wait);
        if (hlthunk_wait_for_cs(fd_, seq, timeout_us, &st) != 0) {
            return false;
        }
    }
    if (status != nullptr) {
        *status = st;
    }
    const bool done = st == GAUDI_HL_WAIT_CS_STATUS_COMPLETED;
    if (done) {
        cs_live_waited(seq);
    }
    return done;
}

// ---- h858: GGML_GAUDI_CB_MSG_BARRIER --------------------------------------
// The vendor's own working hlthunk test (hl-thunk-open/tests/common/dma.c:115-155)
// sets mb=MB_TRUE on every CB packet and waits HL_WAIT_CS_STATUS_COMPLETED; the
// packet emitter maps it straight to packet.msg_barrier
// (tests/gaudi2/hlthunk_tests_gaudi2.c:1011). Every copy CB we emit has
// msg_barrier=0 (barrier::none / barrier::eng), and its CS never retires
// (h656/h848: BUSY raw=1). This knob puts the message barrier on the copy CB's
// FINAL packet and changes nothing else, so one variable is tested: does a
// message-barrier packet make the copy CS report COMPLETED?
// Default OFF: unset / empty / "0" emit the byte-identical legacy packet stream.
static bool cb_msg_barrier_enabled() {
    static const bool on = [] {
        const char * v = knob_getenv("GGML_GAUDI_CB_MSG_BARRIER");
        return v != nullptr && v[0] != '\0' && strcmp(v, "0") != 0;
    }();
    return on;
}

hlthunk_session::cb_buffer & hlthunk_session::copy_cb_for(size_t bytes) {
    if (!copy_cb_ready_ || copy_cb_.capacity < bytes) {
        free_cb(copy_cb_);
        copy_cb_ready_ = alloc_cb(copy_cb_, bytes);
        if (!copy_cb_ready_) {
            copy_cb_ = cb_buffer{};
        }
    }
    return copy_cb_;
}

bool hlthunk_session::lin_dma_copy(uint64_t src_va, uint64_t dst_va, uint32_t size) {
    if (!ok() || size == 0) {
        return false;
    }

    // One CS of <= stage_chunk_ LIN_DMA packets on the copy qid, submitted from
    // a persistent user CB. Splitting is not about speed (a 16 KiB..4 MiB packet
    // sweep is flat): a single very large LinDma has failed outright before, and
    // this path now also carries the multi-MiB bounce copies.
    // No fence and no barriers: on a device whose QMAN fence counters were never
    // initialised (no scal/FW init) the fence never retires, the CS aborts with
    // status 1, and every later device_memory_alloc fails. The bring-up copies
    // (§24) have always used this bare form; the copy path now matches.
    cb::builder b;
    for (uint32_t off = 0; off < size; off += (uint32_t) stage_chunk_) {
        const uint32_t n = (uint32_t) std::min<size_t>(stage_chunk_, size - off);
        b.lin_dma(src_va + off, dst_va + off, n, cb::barrier::none);
    }

    // one CB for every copy: a per-copy lifetime costs a ~194 us MMU teardown
    // on the free, and the tensor paths make tens of copies per decode pass
    cb_buffer & cb = copy_cb_for(b.bytes().size());
    if (cb.device_va == 0) {
        return false;
    }
    memcpy(cb.host, b.bytes().data(), b.bytes().size());

    const uint64_t seq = submit(cb, (uint32_t) b.bytes().size(), copy_qid_);
    uint32_t       cst = 0;
    const bool     okw = wait(seq, default_timeout_us(), &cst);
    if (!okw || cst != GAUDI_HL_WAIT_CS_STATUS_COMPLETED) {
        fprintf(stderr, "ggml-gaudi: LIN_DMA copy failed (seq %llu, status %u)%c",
                (unsigned long long) seq, cst, 10);
    }
    return seq != 0 && okw;
}

// Copies small enough to bounce through the copy staging buffer do: a
// host-mapped copy costs a `hlthunk_host_memory_map` (~35 us) plus a
// `hlthunk_memory_unmap` (~200 us on this driver -- a device-MMU teardown),
// and a decode step makes one set_tensor and one get_tensor, i.e. ~470 us per
// token in map/unmap alone. The staging buffer is mapped once for the
// session's lifetime, so the copy becomes memcpy -> d2d DMA (+ the reverse)
// and no ioctl. Larger copies (model weights at load) keep the map path.
static constexpr size_t copy_stage_max = 32u << 20;   // h552: 4 -> 32 MiB; the 12/20/24 MiB prefill copies leave the map path (pp512 -4.09 %)

// A/B kill switch for the bounce path (GGML_GAUDI_BOUNCE=0 restores the
// per-copy host map/unmap), so the effect can be attributed in one build.
static bool bounce_enabled() {
    static const bool on = [] {
        const char * v = knob_getenv("GGML_GAUDI_BOUNCE");
        return v == nullptr || v[0] == '\0' || strcmp(v, "0") != 0;
    }();
    return on;
}

bool hlthunk_session::copy_h2d(uint64_t dst_va, const void * src, size_t size) {
    if (!ok() || size == 0) {
        return false;
    }
    GGML_GAUDI_PROF_SPAN(prof_copy, "copy", "h2d", (long) size, 0, bounce_enabled() ? 1 : 0);
    // h955: the byte census. One add per LOGICAL copy, at the entry point of the
    // variant, so the bounce (memcpy + d2d), the host-map and the scal route all
    // bill exactly once.
    timing::get().h2d_copy.add(size);
    // h746: GGML_GAUDI_SCAL_COPY routes the copy onto scal's own PDMA stream +
    // completion group. OFF (the default) returns nullptr here and the body
    // below runs byte-identically; the seam never reaches lin_dma_copy.
    if (scal_copy * sc = scal_copy_transport()) {
        return sc->h2d(dst_va, src, size);
    }
    if (bounce_enabled() && size <= copy_stage_max) {
        if (copy_stage_.host == nullptr && !copy_stage_failed_) {
            if (!staging_alloc(copy_stage_, copy_stage_max)) {
                copy_stage_failed_ = true;  // no bounce buffer: fall back below
            }
        }
        if (copy_stage_.host != nullptr) {
            memcpy(copy_stage_.host, src, size);
            return lin_dma_copy(copy_stage_.host_va, dst_va, (uint32_t) size);
        }
    }
    const uint64_t src_va = hlthunk_host_memory_map(fd_, const_cast<void *>(src), 0, size);
    if (src_va == 0) {
        return false;
    }
    const bool ok = lin_dma_copy(src_va, dst_va, (uint32_t) size);
    hlthunk_memory_unmap(fd_, src_va);
    return ok;
}

bool hlthunk_session::copy_d2h(void * dst, uint64_t src_va, size_t size) {
    if (!ok() || size == 0) {
        return false;
    }
    // h955: c = the device source VA, so the profile csv carries (VA, size) and
    // the re-read fraction within one token is a pure read (h589's fresh
    // per-step tensors show up as distinct VAs, a settled tensor as a repeat).
    GGML_GAUDI_PROF_SPAN(prof_copy, "copy", "d2h", (long) size, 1, (long) src_va);
    timing::get().d2h_copy.add(size);
    // h746: see copy_h2d — OFF returns nullptr and the body below is unchanged.
    if (scal_copy * sc = scal_copy_transport()) {
        return sc->d2h(dst, src_va, size);
    }
    if (bounce_enabled() && size <= copy_stage_max) {
        if (copy_stage_.host == nullptr && !copy_stage_failed_) {
            if (!staging_alloc(copy_stage_, copy_stage_max)) {
                copy_stage_failed_ = true;
            }
        }
        if (copy_stage_.host != nullptr) {
            if (!lin_dma_copy(src_va, copy_stage_.host_va, (uint32_t) size)) {
                return false;
            }
            memcpy(dst, copy_stage_.host, size);
            return true;
        }
    }
    const uint64_t dst_map = hlthunk_host_memory_map(fd_, dst, 0, size);
    if (dst_map == 0) {
        return false;
    }
    const bool ok = lin_dma_copy(src_va, dst_map, (uint32_t) size);
    hlthunk_memory_unmap(fd_, dst_map);
    return ok;
}

// one LIN_DMA on the copy qid, submitted as a host-mapped user CB and waited
// with the raw CS (no completion DB, no transport selection)
static bool lin_dma_once(int fd, hlthunk_session & s, uint64_t src_va, uint64_t dst_va, uint32_t size) {
    cb::builder b;
    b.lin_dma(src_va, dst_va, size,
              cb_msg_barrier_enabled() ? cb::barrier::eng_msg : cb::barrier::none);
    b.align_to(64);

    // the persistent copy CB: a per-call lifetime costs a ~200 us unmap on the
    // free, and these run once per chunk of every set_tensor/get_tensor
    hlthunk_session::cb_buffer & scratch = s.copy_cb_for(b.bytes().size());
    if (scratch.device_va == 0) {
        return false;
    }
    memcpy(scratch.host, b.bytes().data(), b.bytes().size());

    hl_cs_chunk chunk{};
    chunk.cb_handle      = scratch.device_va;
    chunk.queue_index    = s.copy_qid();
    chunk.cb_size        = (uint32_t) b.bytes().size();
    chunk.cs_chunk_flags = GAUDI_HL_CS_CHUNK_FLAGS_USER_ALLOC_CB;
    hlthunk_cs_in  in{};
    hlthunk_cs_out out{};
    in.chunks_execute     = &chunk;
    in.num_chunks_execute = 1;
    bool ok;
    {
        scoped_timing t(timing::get().submit);
        ok = hlthunk_command_submission(fd, &in, &out) == 0 && out.seq != 0;
    }
    if (ok) {
        s.cs_live_note(out.seq, chunk.cb_handle, 1, &chunk.queue_index, 1);
        uint32_t st = 0;
        scoped_timing t(timing::get().wait);
        ok = hlthunk_wait_for_cs(fd, out.seq, hlthunk_session::default_timeout_us(), &st) == 0 &&
             st == GAUDI_HL_WAIT_CS_STATUS_COMPLETED;
        if (ok) {
            s.cs_live_waited(out.seq);
        }
    }
    return ok;   // the CB stays mapped for the next copy
}

// large userptr mappings are not reliable in one shot (the 24-partition
// launch staging is 192 KB and failed outright — "CB staging failed" — then
// took the device down). Split above 64 KB only: this one-shot form pays a CS
// submit+wait per chunk, so it stays coarse. staging_upload() splits the same
// way but packs every packet into ONE CB, so it pays a single round trip.
constexpr size_t kCopyChunk = 64 * 1024;

bool hlthunk_session::staging_alloc(staging_buffer & s, size_t bytes) {
    if (!ok() || bytes == 0 || s.host != nullptr) {
        return false;
    }
    s.host = cb_alloc_host(bytes);
    if (s.host == nullptr) {
        return false;
    }
    memset(s.host, 0, bytes);
    {
        scoped_timing t(timing::get().host_map);
        s.host_va = hlthunk_host_memory_map(fd_, s.host, /*hint*/ 0, bytes);
    }
    if (s.host_va == 0) {
        cb_free_host(s.host, s.capacity);
        s.host = nullptr;
        return false;
    }
    s.capacity = bytes;

    // worst case program: one 24 B LinDma packet per staging_chunk
    const size_t packets = (bytes + stage_chunk_ - 1) / stage_chunk_;
    if (!alloc_cb(s.cb, packets * 32 + 256)) {
        staging_free(s);
        return false;
    }
    return true;
}

void hlthunk_session::staging_free(staging_buffer & s) {
    if (s.cb.host != nullptr) {
        free_cb(s.cb);
    }
    if (s.host_va != 0 && ok()) {
        scoped_timing t(timing::get().unmap_stage);
        hlthunk_memory_unmap(fd_, s.host_va);
    }
    if (s.host != nullptr) {
        cb_free_host(s.host, s.capacity);
    }
    s = staging_buffer{};
}

// ---- h756: GGML_GAUDI_STAGING_CG ------------------------------------------
// See gaudi-hlthunk-session.h. The data path is unchanged (legacy LIN_DMA on
// the copy qid); only the completion moves, from a never-retiring CS (h656) to
// an in-band signal LIN_DMA polled over scal's PDMA (the h667 word shape).
bool hlthunk_session::staging_cg_enabled() {
    // a real default: unset, empty, or exactly "0" are OFF. NOT env_on (which
    // treats "0" as ON).
    static const bool on = [] {
        const char * v = knob_getenv("GGML_GAUDI_STAGING_CG");
        return v != nullptr && v[0] != '\0' && strcmp(v, "0") != 0;
    }();
    return on;
}

bool hlthunk_session::staging_cg_init() {
    if (staging_cg_tried_) {
        return staging_cg_ready_;
    }
    staging_cg_tried_ = true;
    if (!ok()) {
        return false;
    }
    // h782: the completion word MOVED to host memory. The in-band signal is a
    // QMAN LIN_DMA whose destination is now a host page mapped into the device
    // MMU — the same destination class the legacy copy_d2h bounce already uses
    // (`hlthunk_host_memory_map` -> LIN_DMA dst). The wait is then a plain CPU
    // read of `staging_cg_word_`: ZERO submissions, ZERO CS, and STAGING_CG no
    // longer needs SCAL_COPY (the word is no longer read back over scal's PDMA).
    staging_cg_word_ = cb_alloc_host(64);
    if (staging_cg_word_ != nullptr) {
        memset(staging_cg_word_, 0, 64);
        staging_cg_word_va_ = hlthunk_host_memory_map(fd_, staging_cg_word_, 0, 64);
    }
    if (staging_cg_word_ == nullptr || staging_cg_word_va_ == 0) {
        fprintf(stderr, "ggml-gaudi: GGML_GAUDI_STAGING_CG: completion word map failed\n");
        cb_free_host(staging_cg_word_, 64);
        staging_cg_word_    = nullptr;
        staging_cg_word_va_ = 0;
        return false;
    }
    // the dword the signal copies: a mapped host buffer (the staging_upload_at
    // src class — a mapped host VA read by a QMAN LIN_DMA). UNCHANGED; it stays
    // the DMA's SOURCE.
    staging_cg_val_host_ = cb_alloc_host(64);
    if (staging_cg_val_host_ != nullptr) {
        memset(staging_cg_val_host_, 0, 64);
        staging_cg_val_va_ = hlthunk_host_memory_map(fd_, staging_cg_val_host_, 0, 64);
    }
    if (staging_cg_val_host_ == nullptr || staging_cg_val_va_ == 0) {
        fprintf(stderr, "ggml-gaudi: GGML_GAUDI_STAGING_CG: value buffer map failed\n");
        cb_free_host(staging_cg_val_host_, 64);
        staging_cg_val_host_ = nullptr;
        return false;
    }
    // seed the monotone target from the word's CURRENT content with a plain CPU
    // read (no submission), so the first armed value (seed+1) cannot already be
    // present — no false completion.
    int32_t seed = 0;
    memcpy(&seed, staging_cg_word_, sizeof(seed));
    staging_cg_next_ = seed;
    staging_cg_ready_ = true;
    fprintf(stderr, "ggml-gaudi: GGML_GAUDI_STAGING_CG: completion word 0x%llx (host %p, seed %d)\n",
            (unsigned long long) staging_cg_word_va_, staging_cg_word_, seed);
    return true;
}

bool hlthunk_session::staging_cg_arm(uint64_t * src_va, uint64_t * dst_va, int32_t * value) {
    if (!staging_cg_init()) {
        return false;
    }
    const int32_t v = ++staging_cg_next_;
    memcpy(staging_cg_val_host_, &v, sizeof(v));  // host write the DMA reads
    *src_va = staging_cg_val_va_;
    *dst_va = staging_cg_word_va_;
    *value  = v;
    return true;
}

bool hlthunk_session::staging_cg_wait(int32_t value) {
    if (staging_cg_word_ == nullptr) {
        fprintf(stderr, "ggml-gaudi: GGML_GAUDI_STAGING_CG: completion word not initialised\n");
        return false;
    }
    // h782: the word is a host page mapped into the device MMU; the DMA write is
    // visible to a plain CPU read (no submission, no CS). `volatile` stops the
    // compiler caching the dword across polls.
    volatile const int32_t * word = (volatile const int32_t *) staging_cg_word_;
    using cg_clock = std::chrono::steady_clock;
    const cg_clock::time_point t0 = cg_clock::now();
    const double bud = (double) default_timeout_us();
    size_t  polls = 0;
    for (;;) {
        const int32_t got = *word;
        polls++;
        if (got == value) {
            fprintf(stderr, "[gaudi-h756-word] completion word 0x%llx = %d after %zu polls\n",
                    (unsigned long long) staging_cg_word_va_, got, polls);
            return true;
        }
        const double us = std::chrono::duration<double, std::micro>(cg_clock::now() - t0).count();
        if (us > bud) {
            fprintf(stderr, "ggml-gaudi: GGML_GAUDI_STAGING_CG: word not reached (%d != %d) after "
                            "%zu polls, %llu us\n", got, value, polls, (unsigned long long) us);
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
}

// h801: GGML_GAUDI_STAGING_QID moves the per-shape staging submission off the
// copy qid. qid 0's CQ holds 8 un-retired submissions (the per-shape CS is
// never waited under scal_init); a separate PDMA qid carries its own CQ, so the
// batch pass no longer stalls on the 9th staged shape. Unset, empty, or a
// non-positive/non-numeric value returns 0 -> staging_upload keeps copy_qid(),
// byte-identical to the shipped path. Not env_on (which treats "0" as ON).
//
// h822: the token "rr" (round-robin) instead alternates the staging submission
// across TWO qids -- copy_qid() on even N, qid 4 on odd N -- so, if the 8-deep
// floor is a PER-STREAM CQ depth (h810: SM CQ 256-deep), 16 staged shapes
// should fit (8+8) and the 9th completes. A fixed integer qid (h801) relocated
// the 8 instead of lifting it, so this is the falsifier for "the 8 is global".
struct staging_qid_sel {
    uint32_t qid = 0;   // fixed PDMA qid; 0 means "use copy_qid()"
    bool     rr  = false;  // true for the "rr" sentinel
};

static staging_qid_sel staging_qid_from_env() {
    static const staging_qid_sel v = [] {
        staging_qid_sel sel;
        const char * s = knob_getenv("GGML_GAUDI_STAGING_QID");
        if (s != nullptr && s[0] != '\0') {
            if (strcmp(s, "rr") == 0) {
                sel.rr = true;
            } else {
                const long long q = strtoll(s, nullptr, 0);
                if (q > 0) {
                    sel.qid = (uint32_t) q;
                }
            }
        }
        return sel;
    }();
    return v;
}

bool hlthunk_session::staging_upload(staging_buffer & s, uint64_t dst_va, size_t size) {
    return staging_upload_at(s, 0, dst_va, size);
}

// h848: Route W -- with STAGING_CG on, ALSO wait the copy CS itself (the seq
// submit_at returned) and print the driver's wait status. h822/h843 measured
// the 8-word floor on the *word* path only: the seq is computed and discarded
// under STAGING_CG, so "the CS never retires" was our choice, not a
// measurement. A real default: unset/empty/exactly "0" are OFF (NOT env_on).
// OFF issues no ioctl, prints nothing, and touches no returned value --
// byte-identical to the shipped path.
static bool staging_cg_wait_cs_enabled() {
    static const bool on = [] {
        const char * v = knob_getenv("GGML_GAUDI_STAGING_CG_WAIT");
        return v != nullptr && v[0] != '\0' && strcmp(v, "0") != 0;
    }();
    return on;
}

bool hlthunk_session::staging_upload_at(staging_buffer & s, size_t src_off, uint64_t dst_va,
                                        size_t size) {
    if (!ok() || s.host == nullptr || s.host_va == 0 || dst_va == 0 || size == 0 ||
        src_off + size > s.capacity) {
        // Name the failing precondition: a bare "staging failed" at the launch
        // site sent the 2026-10-30 hunt down three wrong paths.
        fprintf(stderr, "ggml-gaudi: staging_upload refused: ok=%d host=%p host_va=0x%llx dst=0x%llx "
                       "src_off=%zu size=%zu capacity=%zu\n",
                       (int) ok(), s.host, (unsigned long long) s.host_va,
                       (unsigned long long) dst_va, src_off, size, s.capacity);
        return false;
    }

    // h955: the batch program image (CB pointers / mailbox words) is a real
    // host->device DMA but its bytes are NOT tensor data, so it goes in its own
    // bucket and never inflates `h2d_bytes`.
    timing::get().h2d_stage.add(size);

    // h1311 A3: route the staging image through the SAME scal PDMA transport
    // copy_h2d uses (GGML_GAUDI_SCAL_COPY). OFF returns nullptr and the body
    // below runs byte-identically; the census above already billed this copy
    // exactly once. There is NO fallback after a scal attempt -- a half-done
    // scal copy followed by a legacy CS is the two-transport mix B1 forbids,
    // so the transport's bool is the answer. `s.host + src_off` is plain host
    // memory; scal h2d bounces it through host_shared itself.
    if (scal_copy * sc = scal_copy_transport()) {
        return sc->h2d(dst_va, static_cast<const uint8_t *>(s.host) + src_off, size);
    }

    cb::builder b;
    // h858: with the knob on, the CB's FINAL packet carries the message
    // barrier — the vendor's every-packet mb=MB_TRUE shape. When the CG signal
    // packet follows, it is the tail, so the data loop stays barrier::none.
    const bool mb_tail = cb_msg_barrier_enabled();
    const bool cg_tail = staging_cg_enabled();
    for (size_t off = 0; off < size; off += stage_chunk_) {
        const size_t n = std::min(stage_chunk_, size - off);
        const bool last = (off + n == size) && !cg_tail;
        b.lin_dma(s.host_va + src_off + off, dst_va + off, (uint32_t) n,
                  (last && mb_tail) ? cb::barrier::eng_msg : cb::barrier::none);
    }
    // h756: seam-ON appends the in-band completion witness after the data
    // packets. It is a LIN_DMA the same copy engine runs, so it witnesses the
    // engine passing the writes; barrier::eng forces it past the preceding
    // packets (the ordering the plan's strongest objection targets). OFF adds
    // nothing — the packet stream stays byte-for-byte the legacy one.
    uint64_t sig_src = 0;
    uint64_t sig_dst = 0;
    int32_t  sig_val = 0;
    bool     cg      = false;
    if (staging_cg_enabled()) {
        cg = staging_cg_arm(&sig_src, &sig_dst, &sig_val);
        if (!cg) {
            fprintf(stderr, "ggml-gaudi: staging_upload: GGML_GAUDI_STAGING_CG is on but the "
                            "completion word is unavailable\n");
            return false;
        }
        b.lin_dma(sig_src, sig_dst, sizeof(sig_val),
                  mb_tail ? cb::barrier::eng_msg : cb::barrier::eng);
    }
    b.align_to(64);
    const uint32_t cb_size = (uint32_t) b.bytes().size();
    if (cb_size > s.cb.capacity) {
        fprintf(stderr, "ggml-gaudi: staging_upload CB too small: %u > %zu\n", cb_size, s.cb.capacity);
        return false;
    }
    memcpy(s.cb.host, b.bytes().data(), cb_size);

    // h801: an env-selected PDMA qid separates this submission's CQ from the
    // copy qid's. The signal and the CB are unchanged; 0 keeps copy_qid().
    // h822: "rr" alternates copy_qid() (even N) and qid 4 (odd N) per session.
    const staging_qid_sel sel = staging_qid_from_env();
    uint32_t staging_qid;
    if (sel.rr) {
        staging_qid = (staging_rr_n_++ % 2 == 0) ? copy_qid() : 4u;
    } else {
        staging_qid = sel.qid != 0 ? sel.qid : copy_qid();
    }
    const uint64_t seq = submit_at(s.cb.device_va, cb_size, staging_qid);
    if (seq == 0) {
        fprintf(stderr, "ggml-gaudi: staging_upload submit rejected (%zu B, cb %u B, cb_va=0x%llx)\n",
                size, cb_size, (unsigned long long) s.cb.device_va);
        return false;
    }
    if (cg) {
        // the CS is deliberately not waited (it never retires under scal_init);
        // the appended signal is the completion.
        if (!staging_cg_wait(sig_val)) {
            fprintf(stderr, "ggml-gaudi: staging_upload word wait failed (%zu B, cb %u B, value %d)\n",
                           size, cb_size, sig_val);
            return false;
        }
        // h848: the measured wait. Reached only after the word above fired, so
        // the falsifier (word advances while the CS times out) is observable in
        // one run. A timeout does NOT fail the upload -- the print is the datum,
        // not the rc; the word stays the correctness witness.
        if (staging_cg_wait_cs_enabled()) {
            uint32_t   st = 0xffffffffu;
            const int  rc = hlthunk_wait_for_cs(fd_, seq, default_timeout_us(), &st);
            const bool completed = rc == 0 && st == GAUDI_HL_WAIT_CS_STATUS_COMPLETED;
            if (completed) {
                cs_live_waited(seq);
            }
            // h855: the in-process PDMA0 witness, read at this CS's saturation
            // point (the copy burst has filled the qid). Env-off: no-op.
            log_pdma_qman_witness("at-copycs");
            fprintf(stderr, "[gaudi-h848-copycs] copycs seq=%llu status=%s raw=%u qid=%u rc=%d\n",
                    (unsigned long long) seq,
                    rc != 0 ? "IOCTL_ERR" : (completed ? "COMPLETED" :
                             (st == GAUDI_HL_WAIT_CS_STATUS_BUSY ? "BUSY" : "OTHER")),
                    st, staging_qid, rc);
        }
    } else if (!wait(seq, default_timeout_us())) {
        fprintf(stderr, "ggml-gaudi: staging_upload wait failed (seq %llu, %zu B, cb %u B)\n",
                       (unsigned long long) seq, size, cb_size);
        return false;
    }
    return true;
}

bool hlthunk_session::copy_h2d_direct(uint64_t dst_va, const void * src, size_t size) {
    if (!ok() || size == 0) {
        return false;
    }
    // h955: entry-point profiler span (the whole copy, including a delegate);
    // the BYTE add lives in each leaf below so the one direct caller of
    // copy_h2d_direct_chunked (a bringup rung) is counted exactly once too.
    GGML_GAUDI_PROF_SPAN(prof_copy_direct, "copy", "h2d_direct", (long) size, 0, (long) dst_va);
    // h1311 A3: route through the scal PDMA transport when it exists -- the same
    // seam and transport copy_h2d uses. The byte census lives in each non-scal
    // leaf (the add below the host map is not reached by this early return), so
    // bill it HERE exactly once. OFF returns nullptr and the body below runs
    // byte-identically. No fallback after a scal attempt (the B1 two-transport
    // mix); this route takes precedence over the STAGING_CG seam when scal is up.
    if (scal_copy * sc = scal_copy_transport()) {
        timing::get().h2d_direct.add(size);
        return sc->h2d(dst_va, src, size);
    }
    // h756: seam-ON moves the completion of this copy (the batch mailbox init
    // is its launch-site caller) to the in-band signal word; OFF returns no
    // scal symbol and runs the body below byte-for-byte.
    if (staging_cg_enabled()) {
        return copy_h2d_direct_cg(dst_va, src, size);
    }
    // Map the whole range ONCE and split only the DMA: a single large LIN_DMA
    // does not retire (h4-notes §9), but the mapping has no such limit -- the
    // persistent staging image maps 192 KiB the same way. Mapping per 64 KiB
    // chunk instead cost a ~190 us unmap per chunk, and a decode pass makes ~78
    // of them (§25.6). If a large map is refused, fall back to per-chunk.
    uint64_t sva = 0;
    {
        scoped_timing t(timing::get().host_map);
        sva = hlthunk_host_memory_map(fd_, const_cast<void *>(src), 0, size);
    }
    if (sva == 0) {
        return copy_h2d_direct_chunked(dst_va, src, size);
    }
    timing::get().h2d_direct.add(size);  // h955: the map path (delegates count themselves)
    bool ok = true;
    for (size_t off = 0; off < size && ok; off += kCopyChunk) {
        const size_t n = std::min(kCopyChunk, size - off);
        ok             = lin_dma_once(fd_, *this, sva + off, dst_va + off, (uint32_t) n);
        if (!ok) {
            fprintf(stderr, "ggml-gaudi: copy_h2d_direct: LIN_DMA failed (%zu B at +%zu -> 0x%llx)\n", n,
                    off, (unsigned long long) (dst_va + off));
        }
    }
    {
        scoped_timing t(timing::get().unmap_copy);
        hlthunk_memory_unmap(fd_, sva);
    }
    return ok;
}

// Fallback for a host range the driver refuses to map in one shot: the old
// per-chunk map/DMA/unmap (one ~190 us unmap per chunk -- avoid in steady state).
bool hlthunk_session::copy_h2d_direct_chunked(uint64_t dst_va, const void * src, size_t size) {
    timing::get().h2d_direct.add(size);  // h955: also reached directly (a bringup rung)
    bool ok = true;
    for (size_t off = 0; off < size && ok; off += kCopyChunk) {
        const size_t n     = std::min(kCopyChunk, size - off);
        uint64_t     chunk = 0;
        {
            scoped_timing t(timing::get().host_map);
            chunk = hlthunk_host_memory_map(fd_, const_cast<char *>((const char *) src + off), 0, n);
        }
        if (chunk == 0) {
            fprintf(stderr, "ggml-gaudi: copy_h2d_direct: host map failed (%zu B at +%zu, ptr %p)\n", n,
                    off, src);
            return false;
        }
        ok = lin_dma_once(fd_, *this, chunk, dst_va + off, (uint32_t) n);
        if (!ok) {
            fprintf(stderr, "ggml-gaudi: copy_h2d_direct: LIN_DMA failed (%zu B at +%zu -> 0x%llx)\n", n,
                    off, (unsigned long long) (dst_va + off));
        }
        {
            scoped_timing t(timing::get().unmap_copy);
            hlthunk_memory_unmap(fd_, chunk);
        }
    }
    return ok;
}

// h756: the seam-ON body of copy_h2d_direct. Same data path (one mapped source,
// <=64 KiB LIN_DMA packets on the copy qid), but ONE CB carrying all packets
// plus the in-band signal, ONE submit, and the completion is the word poll —
// the legacy CS wait (dead under scal_init) is never issued. Used for the batch
// mailbox (hbm_shared dst, one <=64 KiB packet) and the one-word init.
bool hlthunk_session::copy_h2d_direct_cg(uint64_t dst_va, const void * src, size_t size) {
    timing::get().h2d_direct.add(size);  // h955: the seam-ON body of copy_h2d_direct
    uint64_t sva = 0;
    {
        scoped_timing t(timing::get().host_map);
        sva = hlthunk_host_memory_map(fd_, const_cast<void *>(src), 0, size);
    }
    if (sva == 0) {
        // the seam-ON path must not fall back to the per-chunk CS waits
        // (lin_dma_once waits a CS that never retires under scal_init).
        fprintf(stderr, "ggml-gaudi: copy_h2d_direct_cg: host map failed (%zu B, ptr %p)\n", size, src);
        return false;
    }
    uint64_t sig_src = 0;
    uint64_t sig_dst = 0;
    int32_t  sig_val = 0;
    if (!staging_cg_arm(&sig_src, &sig_dst, &sig_val)) {
        hlthunk_memory_unmap(fd_, sva);
        return false;
    }
    cb::builder b;
    for (size_t off = 0; off < size; off += kCopyChunk) {
        const size_t n = std::min(kCopyChunk, size - off);
        b.lin_dma(sva + off, dst_va + off, (uint32_t) n, cb::barrier::none);
    }
    b.lin_dma(sig_src, sig_dst, sizeof(sig_val), cb::barrier::eng);  // the completion
    b.align_to(64);

    cb_buffer & cb   = copy_cb_for(b.bytes().size());
    bool        ok   = false;
    if (cb.device_va == 0) {
        fprintf(stderr, "ggml-gaudi: copy_h2d_direct_cg: CB alloc failed (%zu B)\n", b.bytes().size());
    } else {
        memcpy(cb.host, b.bytes().data(), b.bytes().size());
        const uint64_t seq = submit_at(cb.device_va, (uint32_t) b.bytes().size(), copy_qid());
        if (seq == 0) {
            fprintf(stderr, "ggml-gaudi: copy_h2d_direct_cg: submit rejected (%zu B -> 0x%llx)\n", size,
                    (unsigned long long) dst_va);
        } else if (!staging_cg_wait(sig_val)) {
            fprintf(stderr, "ggml-gaudi: copy_h2d_direct_cg: word wait failed (%zu B -> 0x%llx, value %d)\n",
                    size, (unsigned long long) dst_va, sig_val);
        } else {
            ok = true;
        }
    }
    {
        scoped_timing t(timing::get().unmap_copy);
        hlthunk_memory_unmap(fd_, sva);
    }
    return ok;
}

bool hlthunk_session::copy_d2h_direct(void * dst, uint64_t src_va, size_t size) {
    if (!ok() || size == 0) {
        return false;
    }
    // h955: c = the device source VA — the (VA, size) the re-read census needs.
    GGML_GAUDI_PROF_SPAN(prof_copy_direct, "copy", "d2h_direct", (long) size, 1, (long) src_va);
    timing::get().d2h_direct.add(size);
    // h1311 A3: route through the scal PDMA transport when it exists (the same
    // seam copy_d2h uses); the census above already billed this copy exactly
    // once. OFF returns nullptr and the body below runs byte-identically. No
    // fallback after a scal attempt (the B1 two-transport mix).
    if (scal_copy * sc = scal_copy_transport()) {
        return sc->d2h(dst, src_va, size);
    }
    const uint64_t dst_map = hlthunk_host_memory_map(fd_, dst, 0, size);
    if (dst_map == 0) {
        return false;
    }
    const bool ok = lin_dma_once(fd_, *this, src_va, dst_map, (uint32_t) size);
    { scoped_timing t(timing::get().unmap_d2h); hlthunk_memory_unmap(fd_, dst_map); }
    return ok;
}

// per-fd session cache: one process-wide lookup, never closes the fds (the
// device impl owns them); a null entry keeps a default (ok()==false) session.
// (Tracked as the D10/D11 "state keyed by fd" debt: moving it behind the
// device object is a registry-API change, not a teardown fix.)
//
// TEARDOWN ORDER (h1311). Function-local statics are destroyed in reverse of
// the completion of their construction. This cache is normally constructed on
// the first launch/copy, i.e. AFTER ggml_backend_gaudi_reg() built the device
// registry, so it is destroyed FIRST and every session (and its scal ring /
// scal copy buffers) dies while scal and the fd are still alive.
//
// The one exception is GGML_GAUDI_SCAL_OPERANDS: scal_operands::open() enters
// debug mode and binds the operands shim through gaudi_session_for_fd() from
// the device CONSTRUCTOR (gaudi-scal-operands.cpp:105,156), i.e. while the
// device registry is still being constructed. This cache then COMPLETES first
// and the device registry completes last, so the registry (and its
// ~ggml_backend_gaudi_device_impl, which runs scal_destroy and hlthunk_close)
// is destroyed BEFORE this cache — the sessions would otherwise be destroyed
// after scal_destroy and after the fd closes. gaudi_session_release() is what
// keeps that path safe: the device dtor destroys its session explicitly,
// before scal_destroy, while both are alive.
namespace {

std::unordered_map<int, std::unique_ptr<hlthunk_session>> & session_cache() {
    static std::unordered_map<int, std::unique_ptr<hlthunk_session>> sessions;
    return sessions;
}

std::mutex & session_cache_mutex() {
    static std::mutex mu;
    return mu;
}

}  // namespace

hlthunk_session & gaudi_session_for_fd(int fd) {
    std::lock_guard<std::mutex> lock(session_cache_mutex());
    auto &                      entry = session_cache()[fd];
    if (entry == nullptr) {
        entry = std::make_unique<hlthunk_session>();
        entry->attach(fd);
    }
    return *entry;
}

// h612: non-creating lookup for teardown paths (scal_stream::release/find must
// not attach a session just to drop one).
hlthunk_session * gaudi_session_peek(int fd) {
    std::lock_guard<std::mutex> lock(session_cache_mutex());
    auto it = session_cache().find(fd);
    return it == session_cache().end() ? nullptr : it->second.get();
}

// h1311: destroy the cached session for `fd` now (see the TEARDOWN ORDER note
// above the cache). The entry is pulled out and erased under the lock, then
// destroyed AFTER the lock is released: scal_stream::teardown() calls the
// non-creating gaudi_session_peek(fd) to free its host_shared ECB buffer, and
// this mutex is not recursive. Once erased, that peek returns nullptr, so the
// ECB buffer is left for scal_destroy to reclaim instead of being freed —
// harmless, the whole pool is about to be torn down by the caller.
void gaudi_session_release(int fd) {
    std::unique_ptr<hlthunk_session> doomed;
    {
        std::lock_guard<std::mutex> lock(session_cache_mutex());
        auto it = session_cache().find(fd);
        if (it == session_cache().end()) {
            return;
        }
        doomed = std::move(it->second);
        session_cache().erase(it);
    }
    // `doomed` is destroyed here, outside the lock.
}

// h612: the per-fd scal ring, owned by this long-standing object. Created on
// first use and destroyed by ~hlthunk_session (member order: ring before the
// debug holder it releases into).
scal_stream * hlthunk_session::stream(bool create, std::string * err) {
    if (!create) {
        return stream_.get();
    }
    if (stream_) {
        return stream_.get();
    }
    if (!ok()) {
        if (err != nullptr) {
            *err = "scal stream: session has no device fd";
        }
        return nullptr;
    }
    std::unique_ptr<scal_stream> owned = scal_stream::create(fd_, &debug_, err);
    if (!owned) {
        return nullptr;
    }
    stream_ = std::move(owned);
    return stream_.get();
}

void hlthunk_session::release_stream() {
    stream_.reset();
}

// h746: the GGML_GAUDI_SCAL_COPY transport. Lazily resolved from the session's
// existing scal handle (the operands shim's scal_init); nullptr when the seam is
// off, scal_init has not run, or the streams cannot be resolved — in every one
// of those cases copy_h2d/copy_d2h keep today's exact body.
scal_copy * hlthunk_session::scal_copy_transport() {
    if (!scal_copy::enabled() || !ok()) {
        return nullptr;
    }
    if (scal_copy_) {
        return scal_copy_.get();
    }
    scal_operands * ops = scal();  // borrowed; set by the device when the operands seam is on
    void *          sh  = ops != nullptr ? ops->scal_handle() : nullptr;
    if (sh == nullptr) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            fprintf(stderr, "ggml-gaudi: GGML_GAUDI_SCAL_COPY=1 but scal_init has not run "
                            "(set GGML_GAUDI_SCAL_OPERANDS=1); copies keep the legacy CS\n");
        }
        return nullptr;
    }
    std::string err;
    scal_copy_ = scal_copy::open(sh, &err);
    if (!scal_copy_) {
        fprintf(stderr, "ggml-gaudi: GGML_GAUDI_SCAL_COPY: transport open failed: %s\n", err.c_str());
        return nullptr;
    }
    return scal_copy_.get();
}

bool gaudi_session_copy_h2d(int fd, uint64_t dst_va, const void * src, size_t size) {
    return gaudi_session_for_fd(fd).copy_h2d(dst_va, src, size);
}

bool gaudi_session_copy_d2h(int fd, void * dst, uint64_t src_va, size_t size) {
    return gaudi_session_for_fd(fd).copy_d2h(dst, src_va, size);
}

} // namespace ggml::gaudi
