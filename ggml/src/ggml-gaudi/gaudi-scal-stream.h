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

// gaudi-scal-stream.h — the scal-ccb stream transport (plan §H3c, rung-1 v3).
// The production scheduler firmware does not serve the debug DCCM queue; it
// polls per-stream cyclic command buffers that the host registers in the
// scheduler ARC's DCCM and rings through ACP PI doorbell registers.
//
// One instance per fd (the session and the launcher each own an fd, and
// hlthunk memory mappings are per-fd), holding:
//
//   * mmap'd scheduler DCCM0  — ccb_t[32], canary, heartbeat, checkpoint[]
//   * mmap'd ACP block        — the per-stream PI doorbell registers
//   * 128 KB of host memory mapped into the ARC's PCI region 9 window:
//       + 0x00000 .. 0x0FFFF   the 64 KB command ring (`ccb_addr`)
//       + 0x10000 .. 0x1FFFF   the ECB-list area (static/dynamic lists)
//
// The transport is bring-up gated: acquire() maps and snapshots, then
// register_ring()/submit_packet() light up the FW. See tests/gaudi-bringup.cpp
// rung `scal_stream` for the ladder that walks those steps on a card.
//
// Single producer: one ring, one PI, one ECB-list area per fd — the H3 session
// submits synchronously, so packets are never interleaved. A concurrent
// producer would need its own stream id + ECB area.

#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "vendor/scal/gaudi2_stream_pkts.h"

namespace ggml::gaudi {

class sched_arc_debug;  // gaudi-sched-arc.h: the per-fd SET_MODE refcount
class scal_iface;       // gaudi-scal-iface.h: the one libscal.so symbol table
class hlthunk_session;  // h1464 A6: the owning session (avoids peek per vendor submit)

// h1317: the vendor compute0 submit route's state (gaudi-scal-stream.cpp). Held
// opaquely by scal_stream so the header need not expose the scal ABI structs.
struct scal_vendor_route;

// Production sched_registers_t snapshot (vendor/scal/gaudi2_stream_pkts.h for
// the offsets). Values are whatever the ARC has in DCCM right now.
struct scal_fw_state {
    bool     mapped                    = false;
    uint32_t canary                    = 0;
    uint32_t heartbeat                 = 0;
    uint32_t sched_type                = 0;
    uint32_t last_so_set_alloc_start_id = 0;
    uint32_t assert_code               = 0;
    uint32_t exception_code            = 0;
    uint32_t checkpoint_index          = 0;
    uint32_t ccb_addr[SCHED_ARC_MAX_STREAMS] = {};
    uint32_t ccb_size[SCHED_ARC_MAX_STREAMS] = {};

    // SCAL_INIT_COMPLETED written by the host after bring-up (scal
    // activateEngines); firmware runs Post Init once it sees it
    bool init_complete() const { return canary == SCAL_INIT_COMPLETED; }
    bool faulted() const { return assert_code != 0 || exception_code != 0; }
};

class scal_stream {
  public:
    // Per-fd registry. acquire() maps the ARC blocks + the host ring on first
    // use; returns nullptr and fills `err` when the device refuses (no debug
    // mode, unmappable ACP block, hint VA unavailable, ...).
    static scal_stream * acquire(int fd, std::string * err = nullptr);
    static void           release(int fd);
    static scal_stream *  find(int fd);

    // h612: the owning long-standing object (hlthunk_session) creates the ring
    // through this factory and holds it; `dbg` is that object's per-fd debug
    // holder, which outlives the ring (member order), so teardown is safe at
    // any point — no process-exit handler is involved.
    static std::unique_ptr<scal_stream> create(int fd, sched_arc_debug * dbg, std::string * err,
                                               hlthunk_session * owner = nullptr);

    ~scal_stream();
    scal_stream(const scal_stream &) = delete;
    scal_stream & operator=(const scal_stream &) = delete;

    // ---- state ------------------------------------------------------------
    bool refresh_fw();                       // re-read sched_registers_t
    const scal_fw_state & fw() const { return fw_; }

    // heartbeat is a free-running FW counter: two reads a few ms apart
    bool fw_alive(uint32_t wait_ms = 20);

    uint32_t ring_size() const { return ring_size_; }
    uint32_t ecb_area_size() const { return ecb_area_size_; }
    uint64_t ring_dev_va() const { return ring_dev_va_; }
    uint32_t ring_core_addr() const { return ring_core_addr_; }        // e.g. 0x90000000
    uint32_t ecb_area_core_addr() const { return ecb_area_core_addr_; } // ring + 0x10000
    uint8_t * ring() { return ring_; }
    uint8_t * ecb_area() { return ecb_area_; }
    uint32_t pi() const { return pi_; }
    uint32_t stream_id() const { return stream_id_; }

    // ---- bring-up steps ---------------------------------------------------
    // Write one ccb_t entry: the ring the FW should poll for `stream_id`.
    // Idempotent; first success flips registered(). `ring_core`/`ring_bytes`
    // override the class's own (driver-placed) ring — pass the address of a
    // region-9 `host_shared` buffer when the FW cannot read the KMD placement
    // (h308: one registration with the reachable address, no post-hoc
    // re-write). The ctxt dword is left untouched: the FW owns it and scal
    // never writes it.
    bool register_ring(uint32_t stream_id, std::string * err = nullptr, uint32_t ring_core = 0,
                       uint32_t ring_bytes = 0);
    bool registered() const { return registered_; }

    // ---- h1317 Item 2: the scal-DRAM home for TPC static lists -----------
    // Allocate ONCE per fd a `bytes`-byte (256-byte aligned) list buffer from
    // the session's scal operand shim (`hbm_shared`, region 5 — the pool the
    // card proved core-addressable; `global_hbm` is not addressable by the
    // cores, so its "core address" is only a pool offset) and report the device
    // VA a staging copy writes plus the 32-bit core address the scheduler
    // program dispatches. The buffer is owned by THIS object: teardown()
    // releases it while scal is still alive (the device dtor destroys the
    // session before scal_destroy; a free after scal_destroy is UB). A second
    // call returns the same buffer (refusing when it is smaller than asked).
    // Returns false with a named reason when the operand shim is absent
    // (GGML_GAUDI_SCAL_OPERANDS), the allocation fails, or the addresses are
    // not 256-byte aligned. This is the list home the card proved fetchable;
    // the stream's ECB area is NOT a TPC static-list home (h1317 U1).
    bool list_home(uint32_t bytes, uint64_t * va, uint32_t * core, std::string * err);
    uint64_t list_home_va() const { return list_home_va_; }
    uint32_t list_home_core() const { return list_home_core_; }
    uint32_t list_home_bytes() const { return list_home_bytes_; }

    // Host-side activation of the production firmware: writes
    // SCAL_INIT_COMPLETED into the sched canary (scal activateEngines). Only
    // valid once the FW config scratchpads are set up — see plan §H3c.4.
    bool activate_fw(std::string * err = nullptr);

    // ---- submission -------------------------------------------------------
    // Copy one sched packet into the ring (padding to the next 256-byte FW
    // window when it would straddle, as the FW consumes in 256-byte chunks)
    // and ring the PI doorbell. `size` must be a dword multiple, <= 256.
    bool submit_packet(const void * pkt, uint32_t size, std::string * err = nullptr);

    // ---- h1317: the vendor's own compute0 submit route ---------------------
    // Submit ONE scheduler program through the vendor's SCAL_STREAM API instead
    // of the raw ccb ring: lazily get scal's `compute0` stream, allocate ONE
    // 64 KiB `host_shared` command buffer, bind it with
    // scal_stream_set_commands_buffer ONCE (a second binding strands the FW's
    // consumer index — trap 63), read scal_stream_get_info for the command /
    // submission alignment, then lay `program` at the cumulative pi (NOP-padding
    // across a command window or the ring end) and call scal_stream_submit. The
    // buffer and stream handle belong to THIS object and are released by
    // teardown() while scal is alive; teardown() skips the free when the
    // session has already been erased (never free after scal_destroy). Returns
    // false with a named reason when scal_init has not run, libscal lacks the
    // stream symbols, or host_shared / compute0 is unavailable.
    bool submit_vendor_program(const void * program, uint32_t program_bytes, std::string * err = nullptr);

    // zero the ccb entry and doorbell back to 0 (best effort; a stuck CS or a
    // driver reload is the only hard reset)
    void unregister_ring();

    // ---- raw access (bring-up / triage) ------------------------------------
    bool read_dccm(uint32_t offset, void * dst, uint32_t size) const;
    bool write_dccm32(uint32_t offset, uint32_t value);
    // h320: read the ACP block (the per-stream PI doorbells at +4*id and the
    // FW's CI at +0x100). The per-submit progress signal is ACP_PI/ACP_CI, not
    // any ccb[] field (scal_rt_gaudi2.cpp:137 writes PI; the FW writes CI).
    bool read_acp(uint32_t offset, uint32_t * value) const;
    bool doorbell(uint32_t pi_bytes, std::string * err = nullptr);

  private:
    scal_stream(int fd, uint8_t * host, uint32_t map_size);

    bool init(std::string * err);
    void teardown();
    void vendor_teardown();  // h1317: reclaim the vendor compute0 route state
    void ring_write(uint32_t ring_offset, const void * src, uint32_t size);

    int      fd_;
    hlthunk_session * session_ = nullptr;  // h1464 A6: owning session (set by create)
    bool     pass_trace_ = false;          // h1464 A8: resolved GGML_GAUDI_SCAL_PASS_TRACE at create
    sched_arc_debug * dbg_ = nullptr;   // owner's per-fd SET_MODE refcount
    bool     ready_     = false;
    bool     debug_held_ = false;   // SET_MODE acquired (must be released)
    bool     registered_ = false;
    uint32_t stream_id_ = CCB_DEFAULT_STREAM_ID;

    uint8_t * dccm_     = nullptr;  // scheduler ARC0 DCCM0
    uint32_t  dccm_size_ = 0;
    uint8_t * acp_      = nullptr;  // ACP block (PI doorbells)
    uint32_t  acp_size_ = 0;

    uint8_t * host_     = nullptr;  // 128 KB host buffer
    uint32_t  map_size_ = 0;
    uint64_t  ring_dev_va_ = 0;
    uint32_t  ring_core_addr_ = CORE_REGION_PCI;
    uint8_t * ring_     = nullptr;  // host_ + 0
    uint32_t  ring_size_ = CCB_MIN_SIZE;
    uint8_t * ecb_area_ = nullptr;  // host_ + ring size, or the h798 host_shared buffer
    uint32_t  ecb_area_size_ = 0;
    uint32_t  ecb_area_core_addr_ = 0;

    // h798 — GGML_GAUDI_LIST_AREA=host_shared. When the seam is ON the ECB-list
    // area lives in this scal `host_shared` buffer (region 9, the aperture h788
    // A4 proved fetchable) instead of the hlthunk host map; the ring is
    // untouched. `ecb_list_free_` is the scal_free_buffer resolved at init, so
    // teardown() can reclaim the buffer while scal is still alive.
    void * ecb_list_buf_         = nullptr;             // scal host_shared buffer handle
    int  (*ecb_list_free_)(void *) = nullptr;           // scal_free_buffer
    bool   ecb_list_host_shared_ = false;               // true when ecb_area_ is the scal buffer

    // h1317 Item 2: the scal-DRAM list home (hbm_shared, region 5), owned here
    // so it is freed from teardown() before the device's scal_destroy.
    void *   list_home_buf_   = nullptr;  // scal buffer handle
    uint64_t list_home_va_    = 0;        // device VA the staging copy writes
    uint32_t list_home_core_  = 0;        // 32-bit core address the dispatch carries
    uint32_t list_home_bytes_ = 0;        // its size (a repeated ask must fit)

    // h1317: the vendor compute0 route state. nullptr until the first vendor
    // submit; deleted by vendor_teardown(), which frees its 64 KiB buffer while
    // scal is alive (same rule as list_home_buf_).
    scal_vendor_route * vendor_ = nullptr;

    uint32_t pi_ = 0;  // cumulative ring byte position (mod ring_size)
    scal_fw_state fw_;
};

// ---------------------------------------------------------------------------
// GGML_GAUDI_SCAL_COPY — a host<->device COPY carried by scal's own PDMA
// stream + completion group (the vendor's own route: scal_test_pdma.cpp:134-386,
// reproduced by our h628/h666 rungs — one batch-transfer chain + one
// signal_to_cg packet, ONE scal_stream_submit and ONE scal_completion_group_wait
// credit per copy). One lazily created instance per fd, owned by the
// hlthunk_session; the command buffers are allocated once from scal's
// host_shared pool (not per copy).
//
// The seam FOLLOWS GGML_GAUDI_SCAL_PASS when GGML_GAUDI_SCAL_COPY is unset or
// empty (ON unless the pass knob is exactly "0"); exactly "0" is OFF; any other
// value is ON (explicit wins). When off, open() is never called and no scal
// symbol is touched, so the shipped copy path runs byte-identically. It needs
// scal_init to have run (GGML_GAUDI_SCAL_OPERANDS), whose live handle it
// borrows; without it enabled() is still true but the transport resolves to
// nullptr and the legacy body runs.
// ---------------------------------------------------------------------------
class scal_copy {
  public:
    static bool enabled();

    // Resolve scal's pdma_tx0 (h2d) and pdma_rx0 (d2h) streams + completion
    // groups + host command buffers from `scal_handle` through the caller's
    // already-resolved libscal symbol table (`iface`, owned by the scal operand
    // shim). nullptr on any failure or when the seam is off (the caller then
    // keeps the seam-off path).
    static std::unique_ptr<scal_copy> open(const scal_iface & iface, void * scal_handle, std::string * err);
    ~scal_copy();
    scal_copy(const scal_copy &)             = delete;
    scal_copy & operator=(const scal_copy &) = delete;

    // dst_va <- src (size bytes)   |   dest <- src_va. Bounced through a
    // host_shared buffer (both operands are scal VAs — the proven h628 shape),
    // one submit + one completion credit per <=4 MiB chunk.
    bool h2d(uint64_t dst_va, const void * src, size_t size);
    bool d2h(void * dest, uint64_t src_va, size_t size);

  private:
    scal_copy();
    struct impl;
    std::unique_ptr<impl> p_;
};

// ---------------------------------------------------------------------------
// transport-routing dispatch (session + completion DB entry point)
// ---------------------------------------------------------------------------

// Dispatch one ECB payload — `cb_dev_va`/`cb_size` is the QMAN command buffer
// the engine should execute — to the engine group that owns `qid`, honouring
// GAUDI_SUBMIT: the debug envelope (default/legacy) or the scal ccb ring
// (stream). Returns false when the selected transport rejects the payload.
bool gaudi_dispatch_ecb(int fd, uint64_t cb_dev_va, uint32_t cb_size, uint32_t qid);

// ---------------------------------------------------------------------------
// h766 — GGML_GAUDI_MME_CG: the MME claim's completion on scal's own group.
//
// The claim's 48-B launch already publishes into a scal completion group (the
// ALLOC_BARRIER_V2's comp_group_index, 0 = `compute_completion_queue0` on this
// fd, h295), but the descriptor's own sync object (`sob=0xfc101000`) never
// moves under scal_init (h756). These two calls read that group's live counter
// and block until it reaches `target`, the same object h627's carrier waits on.
//
// Two calls, deliberately: the seed MUST be read BEFORE the dispatch. A credit
// that lands before the seed read is already counted by the seed, so a later
// `seed + 1` would wait for a credit that can never arrive. The caller takes
// the seed, dispatches, then waits for `seed + 1` (one alloc+release barrier
// per launch = one credit, scal_completion_group_base.cpp:75-99).
//
// Neither function touches a scal symbol until it is called; the MME claim's
// default (SOB poll) path never calls them. They return false with `err` set
// when scal_init has not run (GGML_GAUDI_SCAL_OPERANDS), libscal is not
// loadable, or the group does not exist. `timeout_us` is scal's unit; 0 is
// "already past?". Resolution is cached per fd on first success.
// ---------------------------------------------------------------------------
bool scal_cg_seed_compute(int fd, uint64_t * seed, std::string * err);
bool scal_cg_wait_compute(int fd, uint64_t target, uint64_t timeout_us, std::string * err);

// ---------------------------------------------------------------------------
// h772 — GGML_GAUDI_MME_STREAM_SUBMIT: the MME claim's launch transport.
//
// The SAME launch program gaudi_dispatch_ecb_raw builds, carried on scal's own
// compute0 stream through scal_stream_submit (the h627 carrier route, §11.122)
// instead of our registered ccb ring — the one path that credits this group from
// a scal ring. The completion is unchanged: the program's ALLOC_BARRIER still
// publishes into compute_completion_queue0 (comp_group_index 0), which
// gaudi-ops seeds and waits (scal_cg_seed_compute/scal_cg_wait_compute above).
//
// gaudi_mme_stream_enabled() reads only the env: false unless
// GGML_GAUDI_MME_STREAM_SUBMIT is set non-empty and != "0" (a string compare,
// NOT env_on whose "0" is ON). When false, the descriptor's submit keeps calling
// gaudi_dispatch_ecb_raw and touches no compute0 symbol, byte for byte.
//
// NB the knob is NOT GGML_GAUDI_MME_STREAM: that name is already the ccb-ring
// stream-id selector (ring_stream_id, h626 arm S), so setting it to "1" would
// move the TPC cast's ring to stream 1. This transport therefore has its own.
// ---------------------------------------------------------------------------
struct gaudi_raw_dispatch;  // gaudi-launch.h
bool gaudi_mme_stream_enabled();
bool gaudi_dispatch_ecb_raw_stream(int fd, const gaudi_raw_dispatch & raw);

}  // namespace ggml::gaudi
