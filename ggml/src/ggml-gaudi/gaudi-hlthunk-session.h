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

// gaudi-hlthunk-session.h — one RAII command-submission session per device fd
// (H3 A5): CB allocation on the G2 user-CB path (host memory mapped into the
// device MMU, USER_ALLOC_CB chunks — h3-oracle-notes.md §2), submission
// + wait, and the synchronous LIN_DMA copies that back device set/get_tensor
// (design-notes §6.3). The CI stub runs the same paths (its device VAs are
// identity-mapped host memory, and its submission interpreter performs the
// LIN_DMA) — see test_gaudi-session.cpp.

#pragma once

#include "gaudi-completion.h"
#include "gaudi-hlthunk-shim.h"
#include "gaudi-qids.h"
#include "gaudi-scal-stream.h"  // h612: the ring is a member (complete type)
#include "gaudi-sched-arc.h"    // h612: sched_arc_debug, owned per session

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace ggml::gaudi {

// submission transport:
//  - sched_arc (rung-1 v2, default): the debug-ioctl ECB envelope
//  - stream (rung-1 v3): the production scal ccb ring + ACP PI doorbell
//  - legacy: v1 direct user-CB CS chunks for stock systems
// GAUDI_SUBMIT=legacy|stream selects the alternatives.
enum class submit_transport {
    sched_arc,
    legacy,
    stream,
};

submit_transport gaudi_submit_transport_from_env();

class kernel_loader;

// h700: the per-fd scal operand shim (owned by the device impl; borrowed here).
class scal_operands;

// h624/D11: out-of-line deleter so this header does not need kernel_loader's
// complete type (TUs that instantiate a hlthunk_session, like the session
// test, must not be forced to include the loader).
struct kernel_loader_deleter {
    void operator()(kernel_loader * p) const;
};

// h1165: the per-fd MME stream + completion-group caches (h766/h772). Their
// member types own scal handles and live in gaudi-scal-stream.cpp; this
// out-of-line deleter keeps them opaque here (the same pattern as
// kernel_loader_deleter). The caches used to be file-lifetime fd-keyed maps;
// they are now owned by the per-fd session, so their lifetime is the fd's.
struct scal_mme_caches;
struct scal_mme_caches_deleter {
    void operator()(scal_mme_caches * p) const;
};

class hlthunk_session {
  public:
    // Builds the per-process knob table (gaudi-session-knobs.h) up front, so
    // every submit/wait/staging path reads a member, never the environment.
    hlthunk_session();
    hlthunk_session(const hlthunk_session &)             = delete;
    hlthunk_session & operator=(const hlthunk_session &) = delete;
    ~hlthunk_session();  // never closes an attached fd

    // attach to an already-open device fd: probe hw_ip + library version.
    // logs a warning on version-train mismatch; fatal under
    // GGML_GAUDI_STRICT_VERSION=1 (returns false)
    bool attach(int fd);
    bool ok() const { return fd_ >= 0; }
    int  fd() const { return fd_; }

    // h612: the per-fd scal ccb ring and the debug-mode refcount are members
    // of this long-standing object. `stream(true, err)` creates the ring on
    // first use; the ring is torn down by `release_stream()` / this object's
    // destructor, in member order (stream before debug), never by an exit
    // handler. `debug()` is the per-fd SET_MODE refcount.
    scal_stream *     stream(bool create, std::string * err);
    void              release_stream();
    // h746: the lazily created GGML_GAUDI_SCAL_COPY transport (nullptr when the
    // seam is off or scal has not been initialised). Owned here, one per fd.
    scal_copy *       scal_copy_transport();
    sched_arc_debug & debug() { return debug_; }

    // h1165: the per-fd MME stream + completion-group caches (h766/h772),
    // created lazily on first use, owned by this object (defined in
    // gaudi-scal-stream.cpp). Previously file-lifetime maps keyed by this fd.
    scal_mme_caches & scal_caches();

    // h1165: the live-CS trace registry (GGML_GAUDI_CS_TRACE, h838/R1). It was
    // a file-lifetime map<int, ...> keyed by fd; it is now this per-fd object's
    // member. Every helper returns early unless the env var is set, so the
    // submit/wait path is byte-identical when tracing is off.
    void cs_live_note(uint64_t seq, uint64_t cb, uint32_t ncb, const uint32_t * qids, uint32_t n);
    void cs_live_waited(uint64_t seq);
    void cs_live_report(const char * tag);

    // h624/D11: the per-fd kernel-ELF + LUT-arena cache (gaudi-kernel-loader).
    // It used to be a file-scope map<int, unique_ptr<kernel_loader>> keyed by
    // this session's fd; it is now owned here, created lazily on first use and
    // released by this object's destructor (same lifetime as the session).
    kernel_loader & kernels();
    std::mutex &      submit_mutex() { return submit_mutex_; }

    // h700: the per-fd scal operand shim, borrowed from the device impl. It is
    // null unless GGML_GAUDI_SCAL_OPERANDS brought scal up; set once by the
    // device ctor and cleared by the device dtor before scal_destroy. Never
    // owned here (no dtor action).
    scal_operands * scal() const { return scal_ops_; }
    void            set_scal_operands(scal_operands * ops) { scal_ops_ = ops; }

    // h1311: is any scal facility up on this session's fd? True iff the device
    // ctor bound the borrowed operands shim (scal_init ran under
    // GGML_GAUDI_SCAL_OPERANDS), or this session lazily created its scal ccb
    // ring, or its scal copy transport. Cheap and side-effect-free: it never
    // creates anything. NOTE: only the operands shim and the copy transport
    // imply scal_init has run; a ccb ring alone does not (the ring's init
    // never calls scal_init), and it is scal_init that stops a legacy hlthunk
    // CS from ever completing (B1). A caller that needs "a legacy wait can
    // never retire" must test scal() != nullptr, not this predicate. No caller
    // yet; a later h1311 unit wires it.
    bool scal_active() const;

    const hlthunk_hw_ip_info & hw_ip() const { return hw_ip_; }

    // copy qid: first user-owned PDMA channel (pdma_user_owned_ch_mask),
    // stream 0; launch default: first enabled TPC, stream 0
    uint32_t copy_qid() const { return copy_qid_; }
    uint32_t launch_qid() const { return launch_qid_; }

    // Which dcore's sync manager the completion DB programs. The SM-global
    // writes must come from a QMAN of the same dcore (§17.2). Derived from
    // the submitting qid when it is an engine queue; global queues (PDMA)
    // have no dcore of their own, so the historic dcore0 default applies and
    // GGML_GAUDI_SM_DCORE overrides either choice.
    static uint32_t completion_dcore(uint32_t qid);

    // a user CB: 64B-aligned host memory with the 4K ARC-suffix headroom
    // (oracle §2), mapped into the device MMU. The headroom is where the
    // sched-ARC completion tail lands at submit time
    struct cb_buffer {
        void *   host       = nullptr;
        uint64_t device_va  = 0;
        size_t   capacity   = 0;  // payload + 4096 headroom, 64B-rounded
    };
    bool alloc_cb(cb_buffer & cb, size_t payload_bytes);
    void free_cb(cb_buffer & cb);

    // submit `payload_bytes` of the CB on a qid; returns the CS seq (0 on
    // failure). H3 stays per-op synchronous: pair with wait(). On the
    // sched-ARC path the completion tail is patched into the CB first (the
    // buffer is modified within its allocation headroom)
    uint64_t submit(cb_buffer & cb, uint32_t payload_bytes, uint32_t qid);
    bool     wait(uint64_t seq, uint64_t timeout_us, uint32_t * status = nullptr);

    // multi-chunk group (rung-5 shape): one monitor arm across all chunks,
    // every chunk's tail carries the SOB increment; a single wait() on the
    // returned seq covers the whole group. Chunks must land on one queue
    uint64_t submit_group(cb_buffer * cbs, const uint32_t * payloads, uint32_t n, uint32_t qid);

    // submit a CB that already lives in *device* memory (SRAM/DRAM): the chunk
    // carries its device VA and no USER_ALLOC_CB flag. This is the form the
    // HCK test core uses for TPC launches on this card (oracle notes §23) and
    // the one that completes where host-mapped user CBs do not.
    uint64_t submit_at(uint64_t cb_va, uint32_t cb_size, uint32_t qid);

    // one CS with n execute chunks, each a device-resident CB on its own
    // queue (H4 Phase 1 / S1): the HCK test core's multi-TPC form — the §23
    // capture is one CS with 16 chunks on dcore0/1/2 TPC qids. One seq
    // covers the whole group; pair with wait(). Direct-CS only: refuses
    // unless the transport is legacy (the envelope/ccb routes serve a single
    // engine group).
    struct cb_at {
        uint64_t cb_va;
        uint32_t cb_size;
        uint32_t qid;
    };
    uint64_t submit_at_group(const cb_at * cbs, uint32_t n);

    // completion DB diagnostics (sched-ARC path)
    const completion_db & completion() const { return comp_; }

    // synchronous host<->device copies via LIN_DMA on the copy qid; the host
    // pointer is mapped into the device MMU for the duration of the copy
    bool copy_h2d(uint64_t dst_va, const void * src, size_t size);
    bool copy_d2h(void * dst, uint64_t src_va, size_t size);

    // A host staging buffer that stays mapped into the device MMU for the
    // session's lifetime, plus its own LIN_DMA command buffer.
    //
    // Why it exists: `hlthunk_memory_unmap` costs ~190 us on this driver (a
    // device-MMU teardown / TLB drain — h4-oracle-notes §9), and the launch
    // path used to pay it twice per launch: map the source, map a scratch CB
    // for the copy, then unmap both. At N=K=4096 that was 384 us of a 700 us
    // launch. Mappings are per-address, so one long-lived mapping removes the
    // ioctls from the steady state entirely.
    struct staging_buffer {
        void *    host     = nullptr;  // 64B-aligned, CPU-writable
        uint64_t  host_va  = 0;        // its device VA (mapped once)
        size_t    capacity = 0;
        cb_buffer cb;                  // persistent LIN_DMA program
    };
    // A command buffer for the small host<->device copies (set_tensor /
    // get_tensor / buffer clears). Allocating one per copy cost a
    // hlthunk_memory_unmap (~194 us on the card) per call, and a decode pass
    // makes ~39 of them (h4-notes §25.6) -- the copy path gets the same
    // treatment S4/S5 gave the launch staging image: allocate once, reuse.
    cb_buffer copy_cb_;  // persistent LIN_DMA CB for the copy paths
    bool      copy_cb_ready_ = false;

    bool staging_alloc(staging_buffer & s, size_t bytes);
    void staging_free(staging_buffer & s);
    // copy the buffer's first `size` bytes to dst_va: one CS of <=64 KB LinDma
    // packets, one submit + one wait (no map/unmap in the timed path)
    bool staging_upload(staging_buffer & s, uint64_t dst_va, size_t size);
    // same, but starting `src_off` bytes into the buffer. S13-B's CB arena
    // grows monotonically, so a pass uploads only the bytes appended since the
    // last flush — a suffix of the host mirror, not its first `size` bytes.
    bool staging_upload_at(staging_buffer & s, size_t src_off, uint64_t dst_va, size_t size);

    // bounce buffer for the small host<->device copies (see copy_h2d/copy_d2h):
    // mapped once, so a per-token set/get costs a memcpy and a d2d DMA instead
    // of a ~35 us map plus a ~200 us unmap.
    staging_buffer copy_stage_{};
    bool           copy_stage_failed_ = false;

    // the per-LinDma packet cap: larger one-shot copies have failed outright
    // (h4-oracle-notes §7), but consecutive packets in one CS cost nothing extra
    static constexpr size_t staging_chunk = 64 * 1024;
    // GGML_GAUDI_STAGE_CHUNK (probe): the packet size staging_upload emits.
    // The staging image is PCIe-bound, so the cap is worth re-measuring.
    size_t stage_chunk_ = staging_chunk;

    // direct-CS variants: always the legacy user-CB + hlthunk_wait_for_cs path,
    // independent of GAUDI_SUBMIT. The TPC launch path stages its CB with these
    // (device-memory CBs are the only form that works on this driver).
    bool copy_h2d_direct(uint64_t dst_va, const void * src, size_t size);
    bool copy_h2d_direct_chunked(uint64_t dst_va, const void * src, size_t size);
    // the one persistent CB every small copy shares; grows on demand, returns a
    // buffer with device_va == 0 on failure
    cb_buffer & copy_cb_for(size_t bytes);
    bool copy_d2h_direct(void * dst, uint64_t src_va, size_t size);

    // ---- h756: the STAGING completion port (GGML_GAUDI_STAGING_CG) --------
    // The two launch-path copies that still waited a legacy CS — the SRAM
    // launch image in staging_upload_at and the direct copy path the batch
    // mailbox uses — hold their completion on a CS that never retires under
    // scal_init (h656); the data itself executes (§11.153: bytes MATCH under
    // a BUSY CS). This seam keeps the data path (legacy LIN_DMA on the copy
    // qid) and moves ONLY the completion: each copy appends ONE in-band signal
    // LIN_DMA (a known dword -> the completion word) after its data packets and
    // polls that word instead of hlthunk_wait_for_cs. h782: the word is a
    // host page mapped into the device MMU, so the poll is a plain CPU read
    // (zero submissions, zero CS) and the seam needs neither SCAL_COPY nor
    // SCAL_OPERANDS.
    //
    // Default OFF: staging_cg_enabled() is a real default (unset/empty/"0" are
    // OFF — NOT env_on). OFF emits the identical packets and calls the same
    // hlthunk_wait_for_cs and touches NO scal symbol.
    static bool staging_cg_enabled();
    // lazily allocate the completion word (a host page mapped into the device
    // MMU) + a mapped host buffer holding the dword the signal copies; false
    // when the allocations/mappings fail.
    bool staging_cg_init();
    // bump the target, stage the dword in the host value buffer, report the
    // signal's src/dst VAs and the value the poll must observe. Call before
    // building the CB and append `lin_dma(src, dst, 4, barrier::eng)` when it
    // returns true.
    bool staging_cg_arm(uint64_t * src_va, uint64_t * dst_va, int32_t * value);
    // poll the host word with a plain CPU read until it equals `value` (bounded
    // by the default CS watchdog).
    bool staging_cg_wait(int32_t value);
    // the seam-ON body of copy_h2d_direct: one CB (all chunks + the signal),
    // one submit, the word poll.
    bool copy_h2d_direct_cg(uint64_t dst_va, const void * src, size_t size);

    // CS wait timeout: a hung-device watchdog, not a latency bound. 5 s is
    // ample for one launch (a decode op is milliseconds). A compile-time
    // constant: the wait path reads no environment.
    static constexpr uint64_t default_timeout_us = 5ull * 1000 * 1000;

    // ... but a *batch pass* is a chain of up to GGML_GAUDI_BATCH_CHUNKS chunks
    // and can legitimately occupy the device for seconds: the perf suite's FA
    // loop packs ~129 63-ms kernels into one pass, i.e. 8 s of device time.
    // 2026-10-30 (h11 item 0): the pass outlived the generic 5 s, the caller
    // gave up and tore the context down under a CS that was still running, and
    // the driver reset the card (HMMU write-permission faults on the tensors
    // the live kernel was reading + a TPC read error). The pass gets its own,
    // much larger budget. A compile-time constant: the wait path reads no
    // environment.
    static constexpr uint64_t batch_timeout_us = 60ull * 1000 * 1000;

    // per-CS execute-chunk cap. The KMD's command_submission.c only rejects
    // num_chunks_execute == 0 (it copy_from_user's the array), so this is a
    // sanity bound for our own bookkeeping, not a hardware limit: S11 batching
    // puts one chunk per op partition (plus a wait chunk) in a single CS, and
    // a decode pass is many times the old 32-chunk assumption.
    static constexpr uint32_t max_cs_chunks = 4096;

  private:
    // h1165: the live-CS trace record (GGML_GAUDI_CS_TRACE, h838/R1). Declared
    // here so the vector member below has a complete type; it moved out of the
    // .cpp's file-lifetime fd-keyed map to this per-fd owner.
    struct cs_live_rec {
        uint64_t seq     = 0;
        // h904: the first chunk's CB device VA, so a line carries both the
        // submit (seq) and the work (cb) that was supposed to retire it.
        uint64_t cb      = 0;
        uint32_t ncb     = 0;                            // chunks in this CS
        uint32_t qids[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };  // distinct qids (capped at 8)
        uint32_t nqid    = 0;                            // distinct count (may exceed 8)
        bool     waited  = false;
    };

    uint64_t submit_legacy(const cb_buffer & cb, uint32_t payload_bytes, uint32_t qid);
    bool     lin_dma_copy(uint64_t src_va, uint64_t dst_va, uint32_t size);

    // h855 — GGML_GAUDI_QMAN_RESTORE (default off). Once per qid, at the first
    // submit on it, submit a WReg32 program that replays the KMD's QMAN
    // completion-routing registers (cq_cfg0[*]=0, arc_cq_cfg0=0,
    // cp_ext_switch=0, cp_cfg.switch_en=1, the CP_MSG_BASE0/1 bases) after
    // scal's resetQMANs overwrote them. Env-off: no submit, byte-identical.
    void maybe_restore_qman(uint32_t qid);
    // best-effort in-process read of the PDMA0 QMAN witness (h853's registers),
    // logged only when the restore is enabled. A refused read is logged, not
    // fatal.
    void log_pdma_qman_witness(const char * tag);

    int                fd_        = -1;
    hlthunk_hw_ip_info hw_ip_     = {};
    uint32_t           copy_qid_  = gaudi2_pdma_qid(0);
    uint32_t           launch_qid_ = gaudi2_tpc_qid(0);
    // h822: per-session round-robin counter for GGML_GAUDI_STAGING_QID=rr. Lives
    // on the session (NOT a function-static, which several sessions in one
    // process would share) and advances once per staging submission.
    uint64_t           staging_rr_n_ = 0;
    completion_db      comp_;               // sched-ARC path only
    bool               last_was_sched_ = false;

    // h612: declared BEFORE stream_ so the ring is destroyed while the debug
    // holder its teardown releases into is still alive. h624's kernels_ (after
    // stream_) is destroyed first and touches neither.
    sched_arc_debug              debug_;
    std::mutex                   submit_mutex_;  // one FIFO producer slot
    std::unique_ptr<scal_stream> stream_;        // per-fd scal ccb ring, lazy
    // h746: the scal PDMA copy transport (GGML_GAUDI_SCAL_COPY), lazy. Its
    // destructor frees only its own host_shared buffers, so it is safe to
    // destroy before scal_destroy (which the device owns).
    std::unique_ptr<scal_copy>   scal_copy_;
    // h756: GGML_GAUDI_STAGING_CG completion word (lazily created, seam-ON
    // only). `staging_cg_word_` is a host page mapped into the device MMU; the
    // in-band signal LIN_DMA writes `staging_cg_next_` (via the mapped host
    // value buffer) into `staging_cg_word_va_`, and the wait polls that host
    // page with a plain CPU read (h782: no submission, no CS). `staging_cg_next_`
    // is seeded from the word's current content at init so the first observed
    // value is provably fresh.
    bool     staging_cg_tried_    = false;
    bool     staging_cg_ready_    = false;
    void *   staging_cg_word_     = nullptr;  // host page backing the completion word
    uint64_t staging_cg_word_va_  = 0;        // its device VA (QMAN LIN_DMA dst)
    void *   staging_cg_val_host_ = nullptr;  // mapped host buffer holding the dword
    uint64_t staging_cg_val_va_   = 0;        // its device VA (QMAN LIN_DMA src)
    int32_t  staging_cg_next_     = 0;        // last target (monotone)
    // h1165: the live-CS trace registry, owned per fd (GGML_GAUDI_CS_TRACE).
    std::mutex               cs_live_mu_;
    std::vector<cs_live_rec> cs_live_;
    // h1165: the per-fd MME stream + completion caches (h766/h772), lazily
    // created by scal_caches(); one session per fd, so one entry each.
    std::once_flag                                            scal_caches_once_;
    std::unique_ptr<scal_mme_caches, scal_mme_caches_deleter> scal_mme_caches_;
    // h624/D11: the per-fd kernel cache (see kernels()). Declared after the
    // ring so it is destroyed before it; its destructor only frees its own
    // maps — the ELF/LUT device pages are intentionally leaked (h455).
    std::unique_ptr<kernel_loader, kernel_loader_deleter> kernels_;
    // h700: borrowed scal operand shim (see scal()). Raw pointer: not owned.
    scal_operands * scal_ops_ = nullptr;

    // h855: QMAN-restore experiment state. `qman_restored_` is indexed by qid
    // (engine/PDMA qids run to 260); `qman_restore_keep_` holds each restore CB
    // host-mapped for the process lifetime — the QMAN fetches it async and the
    // CS never completes, so the map must outlive the submit.
    bool                   qman_restored_[512] = {};
    std::vector<cb_buffer> qman_restore_keep_;
    bool                   qman_debug_mode_set_ = false;
};

// process-wide per-fd session cache — buffer impls reach the session by the
// fd they already carry; sessions never close the fds
hlthunk_session & gaudi_session_for_fd(int fd);

// non-creating lookup: nullptr when no session has been made for `fd` yet.
// Used by teardown paths (scal_stream::release/find) that must not attach a
// new session just to drop one.
hlthunk_session * gaudi_session_peek(int fd);

// h838/R1: print the live (un-retired) driver-CS list at a drain; environment-
// gated inside (GGML_GAUDI_CS_TRACE), a no-op unless that variable is set.
void gaudi_cs_live_report(int fd, const char * tag);

// h1311: destroy the cached session for `fd` now (non-creating; no-op when
// none). The device dtor calls this before scal_destroy and hlthunk_close so
// the session-owned scal ring / scal copy buffers are freed while scal and the
// fd are both still alive. See the teardown-order note at the session cache.
void gaudi_session_release(int fd);

#if defined(__GNUC__) || defined(__clang__)
// real session copies (gaudi-hlthunk-session.cpp, GNU/Clang: shares gaudi-cb)
bool gaudi_session_copy_h2d(int fd, uint64_t dst_va, const void * src, size_t size);
bool gaudi_session_copy_d2h(int fd, void * dst, uint64_t src_va, size_t size);
#else
// non-GNU hosts: the CI stub's device VAs are host pointers, so the
// stub-only memcpy helpers carry the contract (real-lib runs are Linux)
inline bool gaudi_session_copy_h2d(int fd, uint64_t dst_va, const void * src, size_t size) {
    (void) fd;
    return gaudi_hlthunk_copy_h2d(dst_va, src, size);
}
inline bool gaudi_session_copy_d2h(int fd, void * dst, uint64_t src_va, size_t size) {
    (void) fd;
    return gaudi_hlthunk_copy_d2h(dst, src_va, size);
}
#endif

} // namespace ggml::gaudi
