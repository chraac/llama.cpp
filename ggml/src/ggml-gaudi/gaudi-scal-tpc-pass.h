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

// gaudi-scal-tpc-pass.h — h1311 item A4: submit ONE pass's TPC command
// buffers through scal's compute0 stream as a sequence of per-launch static
// lists, dispatched in program order, and wait for their completion.
//
// Deliberately beside gaudi-scal-stream.cpp and NOT in the launcher: h1310
// owns the launcher split, so this unit adds no hook there. There is no caller
// yet; a later unit wires it under a default-off knob and C2 runs a real pass.
//
// The shape is the C1 round-2 result (mme-code-research.md §11.206), not a
// design choice:
//
//   * a pass is a SEQUENCE of per-launch lists dispatched in program order,
//     each list with at most ONE descriptor per engine (24 descriptors aimed
//     at cpu 0 ran only the first). The chunks' array order is the legacy
//     per-queue FIFO, so the grouping below reproduces it exactly.
//   * `cpu_index` is GROUP-LOCAL: the linear TPC index 0..23, never the global
//     ARC id gaudi2_queue_to_arc_cpu(qid) returns (6..29).
//   * the lists live in a scal DRAM list home by default (allocated once per fd
//     from the operand shim's hbm_shared pool, region 5 — the core-addressable
//     pool the card proved; global_hbm is not addressable by the cores —
//     staged with a scal PDMA copy BEFORE the program is submitted); the
//     command buffers stay in the launcher's hlthunk SRAM and `recipe_base_va`
//     is the SRAM base their `cb_va` values are offsets from (§11.206 R3). The
//     pre-h1317 form kept the lists in the stream's ECB area; the card proved a
//     TPC static list there is never fetched (§11.209 U1), so that is an
//     explicit control only (`scal_pass_opts::list_home == ecb_area`,
//     GGML_GAUDI_SCAL_PASS_LIST_HOME).
//   * the scheduler program must fit ONE 256-byte chunk: a two-chunk program
//     faulted the card in round 1. The proven barrier-less form is a recipe
//     update + the 8-byte sched NOP + one 12-byte dispatch per list; with one
//     registered base that allows at most 19 dispatches.
//   * completion is the descriptor's sync object (a TPC-only launch takes no
//     completion-group credit). The seed is read BEFORE the submit, exactly
//     like scal_cg_seed_compute.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gaudi-launch.h"  // h1391: GAUDI_MME_REQ_* / per-record handshake geometry
#include "gaudi-scal-sync.h"   // h1391: smsync::mon_addr / sob_addr + sm_objs::mon_arm_for_sob
#include "vendor/scal/gaudi2_stream_pkts.h"  // CCB_DEFAULT_STREAM_ID (the raw ring's id)

namespace ggml::gaudi {

class hlthunk_session;  // h1464 A6: session-pointer submit overload
class scal_list_cache;  // h1464 A6: caller-cached per-slot list cache pointer
class scal_pass_knobs;  // h1464 A8: caller-resolved scal-pass knob table

// One chunk flag: this chunk BEGINS a round. The launcher sets it on the wait
// chunks that lead an op round (a standalone wait_idx chunk, not the pass's
// closer, which ENDS a round and rides after the publish chunks). The default
// `split` rounding ignores it, so every chunk array built before h1331 keeps
// its lists byte for byte; the `merge` rounding uses it to open a segment: the
// wait (and any consecutive waits) gets its own list, and the chunks after it
// up to the next round-start wait merge into one list.
constexpr uint32_t SCAL_PASS_CHUNK_BEGINS_ROUND = 1u << 0;

// h1326 Item 1: this chunk's command buffer was built with the vendor
// icache-prefetch prefix. Under the vendor_init launch form only the first
// program on each TPC engine in a pass carries that prefix (see
// tpc::build_program in gaudi-tpc-desc.h), so two otherwise identical chunk
// arrays can name CBs with different prefix layouts. The launcher sets this bit
// from the per-chunk record it keeps while building the pass; the list cache
// folds the whole flag word into its key, so a cached list is only served when
// every CB it references has the same prefix layout. It is set ONLY under form
// 5, so every other form's chunk flags, keys and bytes are unchanged.
constexpr uint32_t SCAL_PASS_CHUNK_PREFIXED = 1u << 1;

// One launcher chunk, the same triple submit_at_group takes: the command
// buffer's device VA, its byte length, and the TPC launch queue it belongs to.
// `flags` is a bit set of SCAL_PASS_CHUNK_*; every pre-h1331 brace initialiser
// `{cb_va, cb_size, qid}` still compiles and means flags = 0.
struct scal_pass_chunk {
    uint64_t cb_va;    // >= opts.recipe_base_va; the descriptor offset is cb_va - base
    uint32_t cb_size;  // 1..0x1FFF (the STATIC_DESC_V2 13-bit size field)
    uint32_t qid;      // a stream-0 TPC launch queue (gaudi2_tpc_qid(t, 0), t in 0..23)
    uint32_t flags = 0;  // SCAL_PASS_CHUNK_BEGINS_ROUND | SCAL_PASS_CHUNK_PREFIXED
};

// h1331/h1326: assemble a submit chunk array's flags from the launcher's
// parallel index records. `wait_at` lists the indices of chunks that BEGIN a
// round; `prefixed_at` lists the indices of chunks whose command buffer was
// built with the vendor prefix. Both are indices into `chunks[0..n)`, exactly
// like the launcher's batch_wait_at_ / batch_prefixed_at_. Pure and
// device-free: the launcher calls it on the live arrays and the host test calls
// it to prove a stored-and-restored record produces the same flags (and hence
// the same list-cache key) as the build that stored it. The caller passes a
// null/empty `prefixed_at` for every launch form except vendor_init, so those
// forms never get the bit.
inline void scal_pass_chunk_apply_flags(scal_pass_chunk * chunks, size_t n,
                                        const uint32_t * wait_at, size_t n_wait,
                                        const uint32_t * prefixed_at, size_t n_prefixed) {
    if (chunks == nullptr) {
        return;
    }
    if (wait_at != nullptr) {
        for (size_t i = 0; i < n_wait; i++) {
            if (wait_at[i] < n) {
                chunks[wait_at[i]].flags |= SCAL_PASS_CHUNK_BEGINS_ROUND;
            }
        }
    }
    if (prefixed_at != nullptr) {
        for (size_t i = 0; i < n_prefixed; i++) {
            if (prefixed_at[i] < n) {
                chunks[prefixed_at[i]].flags |= SCAL_PASS_CHUNK_PREFIXED;
            }
        }
    }
}

// h1331: how a pass's chunks are grouped into static lists.
//   split  today's rule (default, byte for byte): a new list whenever an engine
//          already appears in the current one. The chunk flags are IGNORED.
//   merge  segment-wise: a chunk flagged BEGINS_ROUND opens a new segment (a new
//          list); consecutive round-start chunks share that list under the split
//          rule among themselves. Every non-wait chunk up to the next round-start
//          chunk goes into ONE list for the segment, in array order, engine
//          repeats allowed, cut only when a list holds its 30-descriptor budget.
//          No chunk is moved, so the lists concatenated in order are 0..n-1 and
//          per-engine order is still the array order — a wait keeps its place
//          between the chunks it gates (on the product carrier the waits sit
//          between ops, not at the front).
// GGML_GAUDI_SCAL_PASS_ROUNDING selects it (unset/empty/split/0 = split,
// merge = merge, anything else = a named warning and split).
enum class scal_pass_rounding { split, merge };

inline const char * scal_pass_rounding_name(scal_pass_rounding r) {
    return r == scal_pass_rounding::merge ? "merge" : "split";
}

// Where a pass's static lists live. h1317: the card proved a TPC static list
// in the stream's ECB area is never executed (U1), while the same bytes in a
// scal DRAM image retire (U0), so scal_dram is the default. `ecb_area` keeps
// the pre-h1317 behaviour as the same-binary A/B control
// (GGML_GAUDI_SCAL_PASS_LIST_HOME=ecb).
enum class scal_pass_list_home { scal_dram, ecb_area };

inline const char * scal_pass_list_home_name(scal_pass_list_home h) {
    return h == scal_pass_list_home::ecb_area ? "ecb_area" : "scal_dram";
}

// h1317 Item 29/30: which NOP ends each static list. `switch_cq` is Synapse's
// end (ecb::build_static_ecb_list_2chunk: a switch_cq=1 NOP after the last
// descriptor, then a filler NOP — "to ensure the workload ends while the Arc is
// on the dynamic CQ fetcher", recipe_ecb.cpp:139-145) and is the DEFAULT: with
// it the pass COMPLETES (Item 29; Item 30 showed the production polling closer
// also completes without the witness knobs under it). `pad` is the pre-Item-29
// padding-only end (ecb::build_static_ecb_list_2chunk_padend); it STALLS at
// pass 4 and is retained by name as the A/B control.
// GGML_GAUDI_SCAL_PASS_LIST_END: unset / empty / `switch` = the switch end;
// `pad` = the control; any other value = one named warning + the switch end.
enum class scal_pass_list_end { pad, switch_cq };

inline const char * scal_pass_list_end_name(scal_pass_list_end e) {
    return e == scal_pass_list_end::switch_cq ? "switch" : "pad";
}

// h1317: which transport delivers the scheduler program. `raw_ring` is the
// shipped route (register_ring + submit_packet: our ccb ring and the ACP PI
// doorbell); the card proved it does not deliver this barrier-less TPC program
// (§11.213 U7), while the vendor's own scal_stream_submit on compute0 retires
// the identical program (U0–U3, U6). `vendor` keeps the same lists, program
// bytes, list home and SO wait, and only changes the route.
// GGML_GAUDI_SCAL_PASS_ROUTE=vendor selects it; unset/empty/exactly "0" is
// raw_ring (the default), and any other value is a named warning + raw_ring.
enum class scal_pass_route { raw_ring, vendor };

inline const char * scal_pass_route_name(scal_pass_route r) {
    return r == scal_pass_route::vendor ? "vendor" : "raw_ring";
}

// h1331: how the scheduler program brackets its dispatches.
//   none     today's byte-identical barrier-less program (one 12-B dispatch per
//            list; the default).
//   dispatch the h1317 Item 26 form: an ALLOC_BARRIER_V2 before and a
//            DISPATCH_BARRIER after EVERY dispatch (32 B per list), i.e.
//            GGML_GAUDI_SCAL_PASS_BARRIERS as it has meant since h1317.
//   launch   the shape Synapse's RecipeLauncher itself emits per launch
//            (recipe_launcher.cpp addEcbListWithBarrierAndSend): ONE
//            ALLOC_BARRIER_V2 before all dispatches and ONE DISPATCH_BARRIER
//            after them. The field values are the same ones the dispatch form
//            already carries (see the builder's comment for the file:line
//            provenance).
enum class scal_pass_bracket { none, dispatch, launch };

inline const char * scal_pass_bracket_name(scal_pass_bracket b) {
    return b == scal_pass_bracket::dispatch ? "dispatch" : b == scal_pass_bracket::launch ? "launch" : "none";
}

// h1337 Item 0/1 — an MME dispatch that rides the SAME scheduler program as the
// pass's TPC lists. The claim (mme_mul_mat_claim) queues this instead of
// submitting the MME program on its own transport; the launcher folds it into
// the pass being built. The two engine groups keep separate recipe-base tables
// (the card-proven mixed form, mme-code-research.md §11.206 `c1_sram`): the
// builder emits one UPDATE_RECIPE_BASE_V2 for the MME group and one for the TPC
// group, and the launch bracket names both groups.
//
// h1391: a pass carries ZERO OR MORE of these (`scal_pass_opts::mmes`). Each
// record has its own QMAN CB pair, recipe base/index, CB size, target/completion
// group, TPC-chunk anchor and monitor/reset requirement mask. The builder emits
// one MME list pair per record and one dispatch per record at its own anchor;
// the handshake per record is the proven h1337/h1364 chain, replicated with the
// disjoint objects of gaudi-launch.h (record i: gaudi_mme_sob_mme(i),
// gaudi_mme_sob_cast(i), monitors from gaudi_mme_mon_base(i)). One record is the
// shipped K=1 path, byte for byte. K>1 must fit ONE 256-B scheduler program or
// the builder refuses by name; the canonical two-strip program with per-record
// resets/arms is 264 B and refuses (fallback:
// gaudi_launcher_strip_per_pass_flush in gaudi-launch.h).
struct scal_pass_mme {
    uint64_t recipe_base_va = 0;    // the engine fetches CBs at base + offset (global_hbm)
    uint32_t cb_va_offset = 0;      // CB chunk 0's offset within the base (0x820); chunk 1 = +0x400
    uint32_t cb_size = 0;           // the QMAN CB size (768 or 776 B)
    uint32_t recipe_base_index = 0; // RECIPE_IDX_PATCHING
    uint32_t target_value = 5;      // MME engine total (2 engines x 2 signals + force_order)
    uint32_t cmpt_group_index = 0;
    uint32_t static_chunks = 2;     // the MME's two-engine static pair
    uint32_t eng_offset_chunks = 1; // static_ecb_list_eng_offset in 256-B chunks
    // Emit the MME dispatch after this many TPC chunks (the claim's anchor: the
    // chunks it queued before the MME are the cast; the widen/trim follow). A
    // list boundary is forced at this chunk so the MME dispatch sits between
    // the cast's lists and the widen's.
    uint32_t after_chunks = 0;

    // h1391: per-record CB fence state and monitor/reset requirements, the same
    // bits the L10 pass record stores (GAUDI_MME_REQ_*). The launcher fills them
    // from the queued record so a replay rebuilds the identical program.
    bool     fenced  = true;  // CBs carry the 8-B head fence packet (776 B)
    uint32_t mme_req = 0;     // GAUDI_MME_REQ_CAST_MONITORS | _MME_MONITOR | _RESETS | _REARM

    // h1337 Item 3 — the device-side dependency (the monitor-and-fence form).
    // The producer objects are reset at the head of every per-op program and
    // every monitor's arm word is re-written after the resets (an armed monitor
    // must not be assumed to stay armed after it fires). Each skip is a 12-B
    // scheduler LBW_WRITE; the addresses are dcore0 OBJS-block 32-bit LBUs.
    struct mme_lbw { uint32_t addr; uint32_t val; };
    static constexpr uint32_t mme_max_lbw = 8;
    // h1403 (W8): the one-time arming program can also configure fan-out
    // monitor payload banks: 2 cast monitors + up to 24 TPC destination banks.
    static constexpr uint32_t mme_max_mon = 32;
    mme_lbw  reset[mme_max_lbw] = {};  // e.g. 0x400 (MME) and 0x401 (cast) -> 0
    uint32_t n_reset            = 0;
    // h1412: the cast-chain monitor (appended to mon[] when present) watches
    // the previous record's cast SOB; the one-time arming program resets that
    // SOB before arming it so the level-triggered arm cannot fire on a stale
    // value. The per-op program must NOT reset it again (the previous record's
    // own program reset it before its cast ran).
    mme_lbw  arm_reset          = {};
    bool     has_arm_reset      = false;
    uint32_t arm_reset_sob      = 0;  // watched SOB id (diagnostic / host test)
    mme_lbw  arm[mme_max_lbw]   = {};  // one arm word per ARMED monitor, per op
    uint32_t n_arm              = 0;
    // The one-time arming (config + payload address lo/hi + data + arm, once):
    // a dcore0 monitor id, the consumer QMAN fence register it credits, and its
    // arm word (also re-written per op above). `config` is the mon_config word
    // (0 for a single-write monitor; (count-1)<<5 for a multi-write fan-out
    // group's armed monitor). An entry with arm_word == 0 is a payload bank only
    // (configured once, never armed, no per-op re-arm).
    struct mme_mon { uint32_t id; uint64_t pay; uint32_t arm_word; uint32_t config = 0; };
    mme_mon  mon[mme_max_mon] = {};
    uint32_t n_mon            = 0;
    bool     arm_due          = false;  // submit the one-time arming program before this pass
    // h1403 (W8): bitmask of mon[] entries the one-time arming program must
    // (re)write; 0 = every entry (the pre-change behaviour, byte for byte).
    // A fan-out record re-arms on a geometry change with only the changed
    // groups (plus the reset writes), so a shape switch costs one small
    // program instead of the whole monitor set.
    uint32_t mon_arm_mask     = 0;
    // h1410: grouped multi-program pass support. The record owns the pass's
    // TPC chunk slice [prog_first, prog_last); after_chunks above is still the
    // GLOBAL chunk index and the builder converts it to a per-program anchor.
    // Both 0 for every pre-h1410 pass.
    uint32_t prog_first       = 0;
    uint32_t prog_last        = 0;
    // h1410: true when this pass has more than one MME record and each record
    // uses its own monitor id bank (base = 1300 + 28*ri + slot*...): cast
    // monitors at bank+0/+1, the MME/fan-out monitor entries at bank+2+d.
    // false keeps the shipped K=1 / K=2 id layout byte for byte.
    bool     multi_bank       = false;
    uint32_t mon_bank_base    = 0;
};

// h1391 gap B: build one record's scal_pass_mme from its queued L10 record
// (record `ri` of the pass). Factored out of scal_pass_submit_chunks so the
// host test drives the real monitor/arm-word construction. Record ri owns the
// disjoint pair of SOB objects and monitor triple (ri == 0 reproduces the
// shipped K=1 chain: 0x400/0x401 and monitors 1300/1301/1302). The cast
// monitors (and their per-op re-arm words) target `rec.cast_sod` -- the actual
// partition count of the producer launch that armed this record -- instead of
// a fixed 1; the MME monitor still targets 2. `arm_due` is the launcher's
// per-monitor armed-state question and is left false here. Templated on the
// record type so this header stays free of the L10 pass-table include.
template <typename Rec>
inline scal_pass_mme prepared_mme_to_scal(const Rec & rec, uint32_t ri, bool multi_bank = false,
                                          uint32_t mon_bank_base = 0, uint32_t chain_mon_id = 0,
                                          uint32_t chain_sob = 0, uint32_t chain_sod = 0,
                                          uint64_t chain_pay = 0) {
    const gaudi_raw_dispatch & mme_raw = rec.raw;
    scal_pass_mme              m{};
    m.recipe_base_va    = mme_raw.cb_dev_va - mme_raw.recipe_base_offset;
    m.cb_va_offset      = mme_raw.recipe_base_offset;
    m.cb_size           = mme_raw.cb_bytes;
    m.recipe_base_index = mme_raw.recipe_base_index;
    m.target_value      = mme_raw.target_value;
    m.cmpt_group_index  = mme_raw.cmpt_group_index;
    m.static_chunks     = mme_raw.static_chunks;
    m.eng_offset_chunks = mme_raw.static_ecb_list_eng_offset_chunks;
    m.after_chunks      = rec.after_chunks;
    m.fenced            = rec.fenced;
    m.mme_req           = rec.mme_req;
    m.prog_first        = rec.prog_first;
    m.prog_last         = rec.prog_last;
    m.multi_bank        = multi_bank;
    m.mon_bank_base     = mon_bank_base;
    const uint32_t mme_sob  = gaudi_mme_sob_mme(ri);
    // h1417 (FP8 #1): a shared-cast record watches the one shared cast SOB
    // 0x401 (record 0's), never its own 0x401+2ri; only record 0 resets 0x401
    // in the per-op program (its slice carries the single quant launch). The
    // later records' one-time arming program still resets 0x401 before arming
    // them (monitors are level-triggered at arm, h1394).
    const bool     shared_cast = (rec.mme_req & GAUDI_MME_REQ_CAST_SHARED) != 0u;
    const uint32_t cast_sob    = shared_cast ? gaudi_mme_sob_cast(0) : gaudi_mme_sob_cast(ri);
    if ((rec.mme_req & GAUDI_MME_REQ_RESETS) != 0u) {
        m.reset[m.n_reset++] = { (uint32_t) (smsync::sob_addr(0, mme_sob) & 0xFFFFFFFFull), 0 };
        if (!shared_cast || ri == 0u) {
            m.reset[m.n_reset++] = { (uint32_t) (smsync::sob_addr(0, cast_sob) & 0xFFFFFFFFull), 0 };
        }
    }
    uint32_t       nm       = 0;
    const uint32_t mon_base = gaudi_mme_mon_base(ri);
    const uint32_t cast_id0 = multi_bank ? mon_bank_base + 0u : mon_base + 0u;
    const uint32_t cast_id1 = multi_bank ? mon_bank_base + 1u : mon_base + 1u;
    const uint32_t mme_id   = multi_bank ? mon_bank_base + 2u : mon_base + 2u;
    const uint16_t cast_sod = (uint16_t) rec.cast_sod;
    if ((rec.mme_req & GAUDI_MME_REQ_CAST_MONITORS) != 0u) {
        m.mon[nm++] = { cast_id0, 0x1000007ffc0ca2dcull,
                        sm_objs::mon_arm_for_sob(cast_sob, cast_sod, false) };
        m.mon[nm++] = { cast_id1, 0x1000007ffc4ca2dcull,
                        sm_objs::mon_arm_for_sob(cast_sob, cast_sod, false) };
    }
    if ((rec.mme_req & GAUDI_MME_REQ_MME_MONITOR) != 0u) {
        if ((rec.mme_req & GAUDI_MME_REQ_TPC_FANOUT) != 0u) {
            // h1403 (W8): one payload write per TPC fence register; a monitor
            // performs up to 4 consecutive payload-bank writes (config wr_num),
            // so destination d uses bank id fanout_base + d and every d % 4 == 0
            // is its group's armed monitor. The tail group has count = n - d.
            // h1410: multi_bank gives each record its own bank (mon_bank_base),
            // disjoint from the K=1 1312..1335 range.
            const uint32_t n_dst = (uint32_t) rec.fence_tpc.size();
            for (uint32_t d = 0; d < n_dst && nm < scal_pass_mme::mme_max_mon; d++) {
                const bool     armed = (d % gaudi_mme_fanout_group) == 0u;
                const uint32_t cnt   = armed ? (n_dst - d < gaudi_mme_fanout_group ? n_dst - d : gaudi_mme_fanout_group) : 0u;
                scal_pass_mme::mme_mon e{};
                e.id       = (multi_bank ? mon_bank_base + 2u : gaudi_mme_fanout_mon_base(0u)) + d;
                e.pay      = gaudi_mme_tpc_fence3_addr(rec.fence_tpc[d]);
                e.arm_word = armed ? sm_objs::mon_arm_for_sob(mme_sob, 2u, false) : 0u;
                e.config   = armed ? ((cnt - 1u) << 5) : 0u;  // mon_config wr_num at [6:5]
                m.mon[nm++] = e;
            }
        } else {
            m.mon[nm++] = { mme_id, 0x1000007ffc00a2dcull,
                            sm_objs::mon_arm_for_sob(mme_sob, 2u, false) };
        }
    }
    if (shared_cast && ri > 0u && (rec.mme_req & GAUDI_MME_REQ_CAST_MONITORS) != 0u) {
        // h1417: record ri > 0 watches record 0's shared cast SOB but no
        // longer resets it in the per-op program; its one-time arming program
        // must still clear 0x401 before arming (level-triggered at arm).
        m.has_arm_reset = true;
        m.arm_reset_sob = cast_sob;
        m.arm_reset     = { (uint32_t) (smsync::sob_addr(0, cast_sob) & 0xFFFFFFFFull), 0 };
    }
    if (chain_mon_id != 0u && nm < scal_pass_mme::mme_max_mon) {
        // h1412: the cast-chain monitor (GAUDI_MME_REQ_CAST_CHAIN) watches the
        // previous record's cast SOB and credits this record's TPC fence 2,
        // which the record's cast-launch CB head fence waits on.
        m.mon[nm++]    = { chain_mon_id, chain_pay,
                           sm_objs::mon_arm_for_sob(chain_sob, (uint16_t) chain_sod, false), 0 };
        m.has_arm_reset = true;
        m.arm_reset_sob = chain_sob;
        m.arm_reset     = { (uint32_t) (smsync::sob_addr(0, chain_sob) & 0xFFFFFFFFull), 0 };
    }
    m.n_mon = nm;
    if ((rec.mme_req & GAUDI_MME_REQ_REARM) != 0u) {
        // only the ARMED monitors are re-armed per op (payload banks are not)
        for (uint32_t mi = 0; mi < nm; mi++) {
            if (m.mon[mi].arm_word == 0u) {
                continue;
            }
            m.arm[m.n_arm].addr =
                (uint32_t) (smsync::mon_addr(0, m.mon[mi].id, smsync::mon_reg::arm) & 0xFFFFFFFFull);
            m.arm[m.n_arm].val = m.mon[mi].arm_word;
            m.n_arm++;
        }
    }
    m.arm_due = false;
    return m;
}

// h1394: build one record's scal_pass_mme for the cumulative-SOB chain (K=2).
// Records `recs[0..k)` are the pass's MME records in emission order; the chain
// shares the K=1 objects (cast SOB 0x401, MME SOB 0x400, see gaudi-launch.h):
//   * cast monitor targets are the inclusive prefix sums of the records'
//     cast_sod (each partition of each dequant adds +1 into 0x401: 24 then 48);
//   * MME monitor targets are 2, 4 (each MME CB pair adds +2 into 0x400);
//   * record 0 owns the shared two resets (0x400, 0x401); record 0 and record 1
//     each own their three monitors (ids 1306..1311) and their three per-op
//     arm words, so every one-time arming program holds three monitors (180 B,
//     inside the 256-B arm buffer) and the program's LBW total is 2 + 6 = 8.
// `plant` is TEST ONLY: a nonzero value forces record 1's cast monitor target
// to 1 (the first partition of record 0's dequant), a wrong target that makes
// record 1's MME fire before its dequant ran. Pure and device-free.
template <typename Rec>
inline scal_pass_mme prepared_mme_cumulative_to_scal(const Rec * recs, uint32_t k, uint32_t ri, bool plant = false) {
    const gaudi_raw_dispatch & mme_raw = recs[ri].raw;
    scal_pass_mme              m{};
    m.recipe_base_va    = mme_raw.cb_dev_va - mme_raw.recipe_base_offset;
    m.cb_va_offset      = mme_raw.recipe_base_offset;
    m.cb_size           = mme_raw.cb_bytes;
    m.recipe_base_index = mme_raw.recipe_base_index;
    m.target_value      = mme_raw.target_value;
    m.cmpt_group_index  = mme_raw.cmpt_group_index;
    m.static_chunks     = mme_raw.static_chunks;
    m.eng_offset_chunks = mme_raw.static_ecb_list_eng_offset_chunks;
    m.after_chunks      = recs[ri].after_chunks;
    m.fenced            = recs[ri].fenced;
    m.mme_req           = recs[ri].mme_req;
    const uint32_t mme_sob  = gaudi_mme_sob_mme(0);   // 0x400 shared
    const uint32_t cast_sob = gaudi_mme_sob_cast(0);  // 0x401 shared
    uint32_t       cast_target = 0;
    for (uint32_t j = 0; j <= ri && j < k; j++) {
        cast_target += recs[j].cast_sod;
    }
    if (plant && ri == 1u) {
        cast_target = 1u;
    }
    if (ri == 0u && (recs[ri].mme_req & GAUDI_MME_REQ_RESETS) != 0u) {
        m.n_reset  = 2;
        m.reset[0] = { (uint32_t) (smsync::sob_addr(0, mme_sob) & 0xFFFFFFFFull), 0 };
        m.reset[1] = { (uint32_t) (smsync::sob_addr(0, cast_sob) & 0xFFFFFFFFull), 0 };
    }
    uint32_t nm = 0;
    if ((recs[ri].mme_req & GAUDI_MME_REQ_CAST_MONITORS) != 0u) {
        const uint32_t id  = gaudi_mme_cumulative_mon_cast(ri);
        const uint32_t arm = sm_objs::mon_arm_for_sob(cast_sob, (uint16_t) cast_target, false);
        m.mon[nm++]        = { id + 0u, 0x1000007ffc0ca2dcull, arm };
        m.mon[nm++]        = { id + 1u, 0x1000007ffc4ca2dcull, arm };
    }
    if ((recs[ri].mme_req & GAUDI_MME_REQ_MME_MONITOR) != 0u) {
        const uint32_t target = gaudi_mme_cumulative_mme_target(ri);
        m.mon[nm++]           = { gaudi_mme_cumulative_mon_mme(ri), 0x1000007ffc00a2dcull,
                                  sm_objs::mon_arm_for_sob(mme_sob, (uint16_t) target, false) };
    }
    m.n_mon = nm;
    if ((recs[ri].mme_req & GAUDI_MME_REQ_REARM) != 0u) {
        m.n_arm = nm;
        for (uint32_t mi = 0; mi < m.n_arm; mi++) {
            m.arm[mi].addr =
                (uint32_t) (smsync::mon_addr(0, m.mon[mi].id, smsync::mon_reg::arm) & 0xFFFFFFFFull);
            m.arm[mi].val = m.mon[mi].arm_word;
        }
    }
    m.arm_due = false;
    return m;
}

// h1337 Item 3: build the ONE-TIME monitor-arming program (LBW_WRITEs only, in
// scal's configure order: config, payload address lo, hi, data, arm — 5 per
// monitor). `out` is dword aligned; returns the byte count or 0 on overflow. The
// per-op reset/re-arm writes live in scal_pass_mme and are emitted by
// scal_tpc_pass_build inline. Pure: no device access.
uint32_t scal_tpc_pass_build_arm(const scal_pass_mme::mme_mon * mon, uint32_t n, uint8_t * out,
                                 uint32_t capacity);
constexpr uint32_t SCAL_PASS_LBW_WRITE_BYTES = 12;

struct scal_pass_opts {
    uint64_t            recipe_base_va;  // the SRAM arena base cb_va values are offsets from
    uint32_t            sob_addr;        // 32-bit sync-object address the completion poll reads
    uint32_t            expected_delta;  // how many increments that object must gain (0 = don't wait)
    uint32_t            timeout_us;      // the wait's bound, in scal's unit (microseconds)
    scal_pass_list_home list_home = scal_pass_list_home::scal_dram;  // h1317: list placement
    // h1317 Item 26: bracket EVERY dispatch with the vendor's per-launch
    // ALLOC_BARRIER_V2 + DISPATCH_BARRIER pair (GGML_GAUDI_SCAL_PASS_BARRIERS,
    // read per submit). false = today's byte-identical barrier-less program.
    // h1331: kept as the dispatch-bracket convenience alias for the existing
    // callers/tests; `bracket` (below) is the explicit control and wins when it
    // is not `none`.
    bool                barrier_bracket = false;
    // h1331: the explicit bracket shape. `none` (the default) plus
    // barrier_bracket == false is today's program byte for byte. `dispatch` is
    // the same bytes as barrier_bracket == true. `launch` is the per-launch
    // single pair the vendor runtime emits (see scal_pass_bracket).
    // GGML_GAUDI_SCAL_PASS_BARRIERS values: unset/empty/"0" -> none, "launch"
    // -> launch, anything else -> dispatch (the historical ON value, "1").
    scal_pass_bracket   bracket = scal_pass_bracket::none;
    // h1331: when the caller says the recipe base is unchanged since the
    // previous program on this stream, omit the 16-byte
    // UPDATE_RECIPE_BASE_V2 from every program (the 8-byte sched NOP stays).
    // OFF by default, so a program's bytes are unchanged.
    bool                skip_recipe_base_update = false;
    // h1317 Item 29/30: the NOP that ends each static list
    // (GGML_GAUDI_SCAL_PASS_LIST_END). switch_cq is the DEFAULT; pad is the
    // A/B control.
    scal_pass_list_end  list_end = scal_pass_list_end::switch_cq;
    // h1317 Item 29: name every static descriptor's engine CPU_INDEX_ALL (0xFE)
    // instead of its group-local index (GGML_GAUDI_SCAL_PASS_CPU_ALL). Applied
    // ONLY when the pass names exactly ONE distinct engine (a one-partition
    // pass); a pass that names more than one engine is left unchanged and says
    // so — 24 engines must never each run a partition-specific command buffer.
    bool                cpu_all = false;
    // h1317 Item 38: schedule the pass as SEVERAL one-window programs when its
    // list count does not fit one 256-B scheduler window. The lists themselves
    // are unchanged (all laid out in the list area, list l at
    // l * SCAL_PASS_LIST_PAIR_BYTES); the list indices are cut into consecutive
    // groups whose program fits one window and the submit queues one program per
    // group on the same stream with no wait between them.
    // GGML_GAUDI_SCAL_PASS_SPLIT is read per submit (like BARRIERS): unset /
    // empty / anything except exactly "0" -> on (the default); exactly "0" ->
    // off, which keeps the pre-Item-38 single program and its refusal byte for
    // byte (the A/B control). The struct default governs a pure build; the
    // submit overrides it from the env.
    bool                split = true;
    // h1331: how the chunks are grouped into lists. `split` (the default) is
    // today's engine-repeat rule, byte for byte, and ignores every chunk flag;
    // `merge` is segment-wise: each round-start wait opens a list and the
    // non-wait chunks after it up to the next round-start merge into one list
    // (engine repeats allowed, array order, cut at the 30-descriptor budget).
    // GGML_GAUDI_SCAL_PASS_ROUNDING; the struct default governs a pure build,
    // the submit overrides it from the knob class.
    scal_pass_rounding   rounding = scal_pass_rounding::split;
    // R8: list-slot selection. When more than one pass may be in flight the
    // launcher splits the list home into `list_slots` equal regions and points
    // pass P at region `list_slot` (a function of P's parity), so the staging
    // (or a cache eviction) of pass P+1 can never overwrite lists pass P still
    // references. Depth 1 uses list_slots = 1, list_slot = 0, i.e. today's
    // whole-home staging byte for byte.
    uint32_t             list_slot  = 0;
    uint32_t             list_slots = 1;
    // h1464 A6: a caller-cached scal_list_cache pointer for (fd, list_slot).
    // Non-null skips the registry map lookup per pass; null keeps the lookup.
    scal_list_cache *    list_cache = nullptr;
    // h1464 A8: caller-cached pointer to the registry's process-wide "cache
    // engaged line printed" flag; non-null skips the cache_registry() call.
    bool *               list_cache_engaged = nullptr;
    // h1464 A8: a caller-resolved scal-pass knob table. Non-null avoids the
    // function-local-static instance() access on every getter per pass; null
    // keeps the process instance.
    scal_pass_knobs *    knobs = nullptr;
    // h1337 Item 0/1 / h1391: MME dispatches that ride this pass's one scheduler
    // program, in emission order. Empty keeps every byte and every program
    // grouping exactly as before; one element is the shipped K=1 program byte
    // for byte; K>1 refuses by name when the one 256-B program cannot hold it.
    std::vector<scal_pass_mme> mmes;
    // h1457: set by the launcher when any MME record of this pass had its CB
    // pair stashed and published later (a cb_deferred batched-MoE record). Such
    // a pass is never list-cached, even with the MME list cache knob on.
    bool mme_cb_deferred = false;
};

// h1464 A12: a non-owning build view of scal_pass_opts with the per-pass
// scalar overrides the submit applies. It binds the caller's mmes vector by
// reference, so the submit no longer deep-copies the MME records when it
// overrides the program-shape fields.
// h1464 A13: reusable scratch vectors for the builder's per-pass index arrays
// (capacity retained across cache misses; null uses locals).
struct scal_build_scratch {
    std::vector<uint32_t> tpc;
    std::vector<uint32_t> off;
    std::vector<uint32_t> list_of_a;
    std::vector<uint32_t> list_of_b;
    std::vector<uint32_t> list_of_c;
};

struct scal_pass_build_opts {
    const std::vector<scal_pass_mme> & mmes;
    uint64_t                           recipe_base_va;
    scal_pass_list_home                list_home;
    scal_pass_list_end                 list_end;
    scal_pass_bracket                  bracket;
    bool                               barrier_bracket;
    bool                               skip_recipe_base_update;
    bool                               cpu_all;
    bool                               split;
    scal_pass_rounding                 rounding;
    bool                               mme_cb_deferred;
    uint32_t                           list_slots;
    scal_build_scratch *               scratch = nullptr;

    scal_pass_build_opts(const scal_pass_opts & o) :
        mmes(o.mmes),
        recipe_base_va(o.recipe_base_va),
        list_home(o.list_home),
        list_end(o.list_end),
        bracket(o.bracket),
        barrier_bracket(o.barrier_bracket),
        skip_recipe_base_update(o.skip_recipe_base_update),
        cpu_all(o.cpu_all),
        split(o.split),
        rounding(o.rounding),
        mme_cb_deferred(o.mme_cb_deferred),
        list_slots(o.list_slots) {}
};

// The one-chunk scheduler-program contract. 256 B is the firmware's window; a
// program that spans two faults the card (record §11.205). The proven program
// is UPDATE_RECIPE_BASE_V2 (one base, 16 B) + sched NOP (8 B) + 12 B/list.
constexpr uint32_t SCAL_PASS_PROGRAM_LIMIT  = 256;
constexpr uint32_t SCAL_PASS_UPDATE_BYTES   = 16;
constexpr uint32_t SCAL_PASS_NOP_BYTES      = 8;
constexpr uint32_t SCAL_PASS_DISPATCH_BYTES = 12;
constexpr uint32_t SCAL_PASS_MAX_DISPATCHES =
    (SCAL_PASS_PROGRAM_LIMIT - SCAL_PASS_UPDATE_BYTES - SCAL_PASS_NOP_BYTES) / SCAL_PASS_DISPATCH_BYTES;  // 19

// h1317 Item 26: the vendor's per-launch barrier pair. ALLOC_BARRIER_V2 is 12 B
// (3 dwords: bit-field word + engine_group_type[4] + mcid counts) and
// DISPATCH_BARRIER 8 B (2 dwords). Bracketing one dispatch therefore costs
// 12 (alloc) + 12 (dispatch) + 8 (dispatch barrier) = 32 B, so a bracketed
// program holds at most 7 dispatches in the one 256-B chunk ((256-24)/32 = 7).
constexpr uint32_t SCAL_PASS_ALLOC_BARRIER_BYTES    = 12;
constexpr uint32_t SCAL_PASS_DISPATCH_BARRIER_BYTES = 8;
constexpr uint32_t SCAL_PASS_BRACKET_BYTES =
    SCAL_PASS_ALLOC_BARRIER_BYTES + SCAL_PASS_DISPATCH_BYTES + SCAL_PASS_DISPATCH_BARRIER_BYTES;  // 32
constexpr uint32_t SCAL_PASS_MAX_DISPATCHES_BRACKETED =
    (SCAL_PASS_PROGRAM_LIMIT - SCAL_PASS_UPDATE_BYTES - SCAL_PASS_NOP_BYTES) / SCAL_PASS_BRACKET_BYTES;  // 7
// The alloc barrier's completion target for a TPC-group dispatch is the STREAM's
// TPC engine total, 24 engines + force_order = 25 (gaudi-launch.h:103,
// tools/check_ecb_bytes.py:8, record §11.77 and §11.188's t24 TARGET=25). It is
// a group property, not the count of descriptors in one list.
constexpr uint32_t SCAL_PASS_TPC_BARRIER_TARGET = 25;

// h1337 Item 0/1: the merged (TPC + MME) program. One MME list pair is a 256-B
// dynamic shell plus a 512-B static pair (two 256-B chunks, one descriptor per
// MME engine), 768 B. The program is UPDATE_RECIPE_BASE_V2 {MME,2 bases} 24 B +
// UPDATE_RECIPE_BASE_V2 {TPC,1 base} 16 B + sched NOP 8 B + ALLOC_BARRIER_V2
// {MME,TPC} 12 B + one 12-B dispatch per list + DISPATCH_BARRIER {MME,TPC} 8 B.
// It must fit ONE 256-B scheduler chunk (a program spanning two chunks faulted
// and reset the card, §11.205); the builder refuses above it by name.
constexpr uint32_t SCAL_PASS_MME_PAIR_BYTES          = 3u * STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;  // 768
constexpr uint32_t SCAL_PASS_MME_UPDATE_BYTES        = 24;
constexpr uint32_t SCAL_PASS_MME_DISPATCH_BARRIER_BYTES = 8;
// The mixed launch's target: MME 5 (2 engines x 2 signals + force_order) + TPC
// 25 (24 engines + force_order) = 30, the vendor formula force_order +
// mme.nc + tpc.nc (record §11.185, mix24: 5 + 24 = 29 for 24 TPC engines).
constexpr uint32_t SCAL_PASS_MME_BARRIER_TARGET      = 5 + SCAL_PASS_TPC_BARRIER_TARGET;  // 30

// One list pair = a 256-B dynamic shell + a 256-B static list, 0x100 apart.
// The stream's ECB area is 64 KiB (CCB_MIN_SIZE), i.e. 128 pairs; a decode
// pass is about 14, so the program ceiling binds long before the area does.
constexpr uint32_t SCAL_PASS_LIST_PAIR_BYTES  = 512;
constexpr uint32_t SCAL_PASS_DEFAULT_AREA     = 0x10000;  // 64 KiB -> 128 pairs

// h1357: where an UNCACHED pass stages its lists inside one list slot. When the
// list cache is active it owns the first `per_slot_budget` bytes of each slot
// (its entries start at the slot's base); an uncached pass staged there would
// overwrite the cache's earliest entries without clearing them, so a later hit
// would be served lists that now hold another pass's bytes. The plain path
// therefore takes the LAST SCAL_PASS_DEFAULT_AREA bytes of the slot — one plain
// area per slot, which scal_tpc_pass_build already caps a pass at. The held home
// is split into `list_slots` slots and rounded down to a 256-byte list slot,
// exactly the geometry the submit computes. A home fixed at the plain home (the
// cache off) yields 0, so every cache-off address is unchanged. Pure and
// device-free so the host test pins it.
inline uint32_t scal_pass_plain_slot_off(uint32_t held_bytes, uint32_t list_slots) {
    list_slots = list_slots == 0 ? 1u : list_slots;
    const uint32_t slot_home = (held_bytes / list_slots) & ~0xFFu;
    return slot_home > SCAL_PASS_DEFAULT_AREA ? slot_home - SCAL_PASS_DEFAULT_AREA : 0u;
}

// h1317 Item 38: once a pass may be split across several one-window programs,
// the LIST AREA is the ceiling, not the single program. Both homes are 64 KiB
// (SCAL_PASS_DEFAULT_AREA for scal-DRAM, scal_stream::ecb_area_size() for the
// ECB area), so a pass holds at most 128 lists. The smallest group a split
// program may carry is the bracketed window's 7 dispatches, so a full 128-list
// pass needs at most ceil(128 / 7) = 19 programs.
constexpr uint32_t SCAL_PASS_MAX_LISTS =
    SCAL_PASS_DEFAULT_AREA / SCAL_PASS_LIST_PAIR_BYTES;  // 128
constexpr uint32_t SCAL_PASS_MAX_PROGRAMS =
    (SCAL_PASS_MAX_LISTS + SCAL_PASS_MAX_DISPATCHES_BRACKETED - 1) /
    SCAL_PASS_MAX_DISPATCHES_BRACKETED;  // 19
// Every program carries its own 24-B header (recipe update + sched NOP) and each
// list contributes at most the 32 B bracketed dispatch (12 barrier-less). With
// one list per program as the worst case, the total is bounded by
// SCAL_PASS_MAX_LISTS * (header + bracket); this is the submit's staging size.
constexpr uint32_t SCAL_PASS_MAX_PROGRAM_STAGE =
    SCAL_PASS_MAX_LISTS * (SCAL_PASS_UPDATE_BYTES + SCAL_PASS_NOP_BYTES + SCAL_PASS_BRACKET_BYTES);  // 7168 B

struct scal_tpc_pass_plan {
    uint32_t n_lists       = 0;  // per-launch lists == dispatches across all programs
    uint32_t n_descriptors = 0;  // total chunks carried (== n on success)
    // h1319 Item 0: the number of DISTINCT TPC engines the pass names (popcount
    // of the builder's engine mask). The per-pass trace line prints it; no model
    // run had ever reported the engine fan-out of a real pass.
    uint32_t n_engines     = 0;
    // h1317 Item 38: the SUM of every scheduled program's bytes. It is identical
    // to the single program's size when n_programs == 1, i.e. every pre-Item-38
    // shape is unchanged. n_lists is still the total list/dispatch count.
    uint32_t program_bytes = 0;
    uint32_t area_bytes    = 0;  // n_lists * SCAL_PASS_LIST_PAIR_BYTES
    // h1317: the home the submit actually used, and how many bytes it staged
    // into it (area_bytes for scal_dram, 0 for the pre-existing ECB area). The
    // hook prints both; a pure build reports the home opts asked for.
    scal_pass_list_home list_home    = scal_pass_list_home::scal_dram;
    uint32_t            staged_bytes = 0;
    // h1317 Item 3: the stream id the ring was registered at. The submit fills
    // it from GGML_GAUDI_SCAL_PASS_STREAM (unset/empty -> CCB_DEFAULT_STREAM_ID);
    // the hook prints it. A pure build reports the default.
    uint32_t stream_id = CCB_DEFAULT_STREAM_ID;
    // h1317: the route the submit used (raw_ring / vendor) and the scal stream
    // name the vendor route submits on ("compute0"; empty for the raw ring,
    // which has no named scal stream). The pure build reports raw_ring / "".
    scal_pass_route route       = scal_pass_route::raw_ring;
    const char *    stream_name = "";
    // h1317 Item 31: the end the build used (switch_cq by default, pad under the
    // A/B control), so the per-pass trace line can name it on every path.
    scal_pass_list_end list_end = scal_pass_list_end::switch_cq;
    // h1331: the bracket the build actually emitted and whether the programs
    // carry the 16-byte recipe-base update, so a caller can print exactly what
    // it submitted.
    scal_pass_bracket   bracket                 = scal_pass_bracket::none;
    bool                skip_recipe_base_update = false;
    // h1317 Item 38: the program split. n_programs == 1 is every pre-Item-38
    // shape (and every pass whose lists fit one 256-B window). program_offset[p]
    // is program p's byte offset in the builder's `program` buffer (each program
    // starts at its OWN internal offset 0), program_size[p] its bytes (<= 256),
    // program_dispatches[p] the consecutive lists it dispatches (the sum is
    // n_lists), and max_program_bytes the largest single program (== program_bytes
    // when n_programs == 1).
    uint32_t n_programs       = 1;
    uint32_t max_program_bytes = 0;
    uint32_t program_offset[SCAL_PASS_MAX_PROGRAMS]     = {};
    uint32_t program_size[SCAL_PASS_MAX_PROGRAMS]       = {};
    uint32_t program_dispatches[SCAL_PASS_MAX_PROGRAMS] = {};
};

// Validate, group, build every list pair into `list_area` and the scheduler
// program(s) into `program` (one program when the lists fit one 256-B window, or
// `o.split` cuts them into consecutive one-window programs). Pure: no device
// access, no submission — the host test drives this directly.
// `list_area_core_addr` is the 32-bit core address of list_area[0]. Returns
// false and a named reason (err) when anything is out of contract; on false
// nothing is submitted and no list is written.
bool scal_tpc_pass_build(const scal_pass_chunk * chunks, size_t n, const scal_pass_build_opts & o,
                         uint8_t * list_area, uint32_t list_area_bytes, uint32_t list_area_core_addr,
                         uint8_t * program, uint32_t program_capacity, scal_tpc_pass_plan * plan,
                         std::string * err);

// Submit one pass on scal's compute0 stream and wait for completion. Chooses
// the list home from `o.list_home` (overridden to ecb_area by
// GGML_GAUDI_SCAL_PASS_LIST_HOME=ecb), builds through scal_tpc_pass_build,
// stages the lists into the scal-DRAM home when that home is selected, submits
// the program(s) (`raw_ring`: one submit_packet per program on our ccb ring;
// `vendor`: one scal_stream_submit per program on compute0, selected by
// GGML_GAUDI_SCAL_PASS_ROUTE=vendor). Item 38: GGML_GAUDI_SCAL_PASS_SPLIT
// (default on) may cut the lists into several one-window programs, queued back
// to back on the same stream with no wait between them; with split off there is
// exactly one program, as before. h1331: GGML_GAUDI_SCAL_PASS_ROUNDING picks the
// grouping rule (split, the default, or merge) and is applied to the build the
// way the other knob-backed options are. Then polls `sob_addr` until it has gained
// `expected_delta` (or `timeout_us` elapses; `expected_delta == 0` submits and
// returns without waiting). Returns false with a named reason on any refusal or
// timeout — including an unavailable operand shim or scal copy transport, which
// are refusals, never a fallback to the ECB area. Needs scal_init to have run
// (the live scal handle is borrowed).
//
// `plan_out`, when non-null, receives the plan the build produced (the dispatch
// count and program/area sizes) plus the home and staged byte count, so a caller
// can log what it dispatched. It is an optional report of the same build, not a
// change to the submit semantics.
// h1464 A6: the process-wide registry entry for (fd, list_slot). A caller that
// submits more than once on one launcher can resolve it once and set
// scal_pass_opts::list_cache, avoiding the pair-keyed map lookup per pass.
scal_list_cache & scal_list_cache_for(int fd, uint32_t list_slot);
bool &            scal_list_cache_engaged();

bool scal_tpc_pass_submit(int fd, const scal_pass_chunk * chunks, size_t n, const scal_pass_opts & o,
                          std::string * err = nullptr, scal_tpc_pass_plan * plan_out = nullptr);
bool scal_tpc_pass_submit(hlthunk_session & sess, const scal_pass_chunk * chunks, size_t n,
                          const scal_pass_opts & o, std::string * err = nullptr,
                          scal_tpc_pass_plan * plan_out = nullptr);

// h1320 Item 3: the pass's own host cost, under GGML_GAUDI_SCAL_PASS_TIMING.
// Unset / empty / exactly "0" = OFF (a string compare, not env_on); any other
// value = ON. Read once (a function-local static) — the run services forward it
// as a per-process constant. OFF costs one cached flag check per pass and per
// pipelined wait; nothing is timed and nothing is printed, so every submitted
// object's bytes are unchanged.
//
// When ON, the unit accumulates three steady-clock buckets per pass under the
// scal route — the list build (scal_tpc_pass_build), the list staging
// (scal_copy::h2d including its completion wait) and the submit loop (all
// programs) — and the launcher adds the previous pass's retirement
// (batch_wait_inflight in the pipelined branch, i.e. the host wait for the
// previous pass). scal_pass_timing_dump() prints ONE summary line at exit,
// beside the [gaudi-timing] census lines.
bool scal_pass_timing_enabled();
void scal_pass_timing_add_build(double us);
void scal_pass_timing_add_stage(double us);
void scal_pass_timing_add_submit(double us, uint32_t programs);
void scal_pass_timing_add_wait_prev(double us);
// h1331: the host time around the unit (see scal_pass_timing_state).
void scal_pass_timing_add_prep(double us);
void scal_pass_timing_add_unit(double us);
void scal_pass_timing_add_tail(double us);
void scal_pass_timing_dump();

// h1322 lever A: GGML_GAUDI_SCAL_PASS_TRACE gates the launcher's per-pass
// `[gaudi-scal-pass] pass=…` line (11 integers per pass, which the shipped
// route never prints and which, under -v, is a fputs + fflush). Unset / empty /
// exactly "0" = OFF (a string compare, not env_on, whose "0" arm is ON); any
// other value = print exactly as today. Read ONCE per process (a cached
// static) — the run services forward it as a per-process constant. OFF costs
// one cached flag check and evaluates none of the line's arguments.
bool scal_pass_trace_enabled();

// The pure parse scal_pass_trace_enabled() uses, exposed for the host test:
// OFF for nullptr / empty / exactly "0", ON for any other value.
inline bool scal_pass_trace_value_on(const char * v) {
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

// ---------------------------------------------------------------------------
// h1322 lever E2 — GGML_GAUDI_SCAL_PASS_LIST_CACHE: a bounded, content-addressed
// cache of one pass's built static lists, kept in the scal-DRAM list home so a
// replayed pass does not rebuild, clear or re-stage the list layer. The design
// is card-free below; the device-side question (does a list staged once
// re-launch when it is dispatched again?) is measured by the ladder, not here.
//
// The list bytes are a pure function of the chunk (cb_va, cb_size, qid)
// sequence and the pass options; the scheduler program additionally names the
// slot's core address, so each entry stores ITS OWN program. A pass whose key
// matches an entry hits: it skips the build and the staging copy with its
// completion wait, and re-submits the stored program. A miss builds and stages
// exactly as today, then records the entry.
//
// Eviction is all-or-nothing: when a new pass does not fit the bounded home the
// whole table is cleared and the cursor restarts at 0, so no surviving entry
// ever points at a rewritten slot. A pass whose worst case does not fit an
// empty home is staged at 0 and NOT cached (correctness over hit rate).
//
// ON BY DEFAULT under the scal pass (h1324): unset or empty turns it on with
// SCAL_PASS_LIST_CACHE_DEFAULT_BUDGET (32 MiB, sized for the 27B). Exactly "0"
// is OFF and keeps the pre-cache path byte for byte (the A/B control). Any
// other value is ON and read as the device byte budget; a value that does not
// parse, or is below one 64 KiB area, selects the default. A refused home falls
// back to the 64 KiB home with the cache off, and one warning is then the only
// sign the cache is not active.
constexpr uint32_t SCAL_PASS_LIST_CACHE_DEFAULT_BUDGET = 32u * 1024u * 1024u;  // 32 MiB
constexpr uint32_t SCAL_PASS_LIST_CACHE_MIN_BUDGET     = SCAL_PASS_DEFAULT_AREA;  // 64 KiB

// The knob's parse, pure so the host test can exercise every arm without the
// process environment. `nullptr` (unset) or "" is ON with the default budget;
// exactly "0" is OFF; any other value is ON and read as the byte budget, with an
// unparsable value or one below one 64 KiB area selecting the default.
// `budget_is_default` lets the engagement line say where the budget came from.
struct scal_list_cache_cfg {
    bool     on                = true;
    bool     budget_is_default = true;
    uint32_t budget            = SCAL_PASS_LIST_CACHE_DEFAULT_BUDGET;
};
scal_list_cache_cfg scal_list_cache_parse(const char * v);

// h1326 Item 1: whether the list-layer cache may serve this pass.
//   * the knob must be on (the caller already resolved `cfg_on`);
//   * the ECB-area home is a fixed control, never cached.
// It is ACTIVE under the vendor_init launch form too. The prefix layout is no
// longer an implicit property of the cached bytes: the launcher records it per
// chunk (SCAL_PASS_CHUNK_PREFIXED, from tpc::program_layout::prefixed) and the
// key material folds every chunk's whole flag word in, so a list built for one
// prefix layout can never be served for another. Pure and device-free so the
// host test pins the rule.
inline bool scal_list_cache_active(bool cfg_on, scal_pass_list_home home) {
    return cfg_on && home == scal_pass_list_home::scal_dram;
}

// h1457: GGML_GAUDI_MME_LIST_CACHE — allow dense single-record MME passes into
// the scal list cache. Default ON (the backend's not-zero convention, as
// GGML_GAUDI_MME_CB_RESIDENT): unset, empty and any value other than exactly
// "0" are ON; exactly "0" is the opt-out (the pre-h1457 path byte for byte).
// Pure so the host test can exercise every arm without the process
// environment.
inline bool scal_mme_list_cache_value_on(const char * v) {
    return v == nullptr || v[0] == '\0' || std::strcmp(v, "0") != 0;
}

// h1457: may this pass use the list cache when the MME list cache knob is on?
// Dense single-record passes only: exactly one MME record, non-grouped
// (prog_first == prog_last), no deferred CB publish, one list slot, and every
// record field the builder requires. Grouped, multi-record, deferred and
// depth-2 passes return false and keep the uncached path. Pure and
// device-free so the host test pins the boundary.
inline bool scal_list_cache_mme_eligible(const scal_pass_build_opts & o, size_t n) {
    if (o.mme_cb_deferred || o.mmes.size() != 1) {
        return false;
    }
    const uint32_t slots = o.list_slots == 0 ? 1u : o.list_slots;
    if (slots != 1) {
        return false;
    }
    const scal_pass_mme & m = o.mmes[0];
    if (m.prog_last != m.prog_first) {
        return false;  // grouped multi-program pass
    }
    if (m.static_chunks != 2 || m.cb_size == 0 || m.recipe_base_va == 0 || m.recipe_base_index > 7) {
        return false;  // incomplete dispatch: the builder refuses it
    }
    if (m.after_chunks > n) {
        return false;
    }
    if (m.n_reset > scal_pass_mme::mme_max_lbw || m.n_arm > scal_pass_mme::mme_max_lbw ||
        m.n_mon > scal_pass_mme::mme_max_mon) {
        return false;
    }
    if ((m.mme_req & ~GAUDI_MME_REQ_KNOWN_MASK) != 0) {
        return false;
    }
    if ((m.mme_req & GAUDI_MME_REQ_CUMULATIVE) != 0) {
        return false;  // the cumulative-SOB chain needs exactly two records; K=1 is refused
    }
    return true;
}

// h1457: whether the second-sighting admission rule applies to this pass on a
// cache miss. Only an MME-bearing pass the cache is eligible to hold is gated;
// with the MME list cache knob off such a pass never reaches the cache select
// at all (the submit's cache_active is false), so the rule cannot change the
// knob-unset path. Pure and device-free.
inline bool scal_list_cache_mme_second_sighting_rule(const scal_pass_build_opts & o, size_t n) {
    return !o.mmes.empty() && scal_list_cache_mme_eligible(o, n);
}

// h1457: the list-cache worst case for one pass's list area: one TPC list pair
// per chunk plus one 768-B MME pair per MME record. Both terms are 256-byte
// multiples, so every entry offset stays 256-byte aligned.
inline uint32_t scal_list_cache_worst_bytes(size_t n, size_t k_mme) {
    return (uint32_t) (n * SCAL_PASS_LIST_PAIR_BYTES + k_mme * SCAL_PASS_MME_PAIR_BYTES);
}

// h1457: whether the list home should be sized for the cache on a pass. This
// is the process-level decision: the cache is active on this home and either
// the pass carries no MME or the MME list cache knob is on. It must NOT consult
// scal_list_cache_mme_eligible: an ineligible MME pass asked first must still
// reserve the cache's budget, because list_home() refuses a later larger ask.
inline bool scal_list_cache_home_wanted(bool cfg_on, scal_pass_list_home home, bool has_mme,
                                        bool mme_list_cache_on) {
    return scal_list_cache_active(cfg_on, home) && (!has_mme || mme_list_cache_on);
}

// h1457: the list home's size for one submit. Decided from the process-level
// cache decision `cache_home` (scal_list_cache_home_wanted), never from one
// pass's eligibility: an ineligible MME pass asked first must still reserve the
// cache's budget, because list_home() refuses a later larger ask and a small
// first ask would silently disable the cache for the process. `*degraded` is
// set when the budget would overflow the 32-bit home.
inline uint32_t scal_list_cache_home_bytes(bool cache_home, uint32_t budget, uint32_t list_slots,
                                           bool * degraded = nullptr) {
    if (degraded != nullptr) {
        *degraded = false;
    }
    list_slots = list_slots == 0 ? 1u : list_slots;
    const uint32_t plain_home = (uint32_t) SCAL_PASS_DEFAULT_AREA * list_slots;
    if (!cache_home) {
        return plain_home;
    }
    if (budget > 0xFFFFFFFFu - plain_home) {
        if (degraded != nullptr) {
            *degraded = true;
        }
        return plain_home;
    }
    return budget + plain_home;
}

// One cached pass: the slot it was staged into, the list bytes it used, and the
// scheduler program built for that slot's core address.
struct scal_list_cache_entry {
    uint32_t             offset     = 0;  // byte offset in the list home
    uint32_t             area_bytes = 0;  // plan.area_bytes staged there
    scal_tpc_pass_plan   plan;
    std::vector<uint8_t> program;   // plan.program_bytes, concatenated programs
    std::vector<uint8_t> material;  // the exact key material (the verdict)
};

// h1457: second-sighting admission for MME-bearing passes. The defect: on a
// workload whose MME keys never repeat (the Q4 MoE fixture's ~1,588 dense MME
// passes), each first-time MME key was committed and its ~2.8 KB of list bytes
// tipped the bump allocator into an extra whole-table wipe, costing 794 hits on
// hot TPC entries. An eligible MME pass is therefore admitted only on the
// SECOND time its key is seen: the first sighting stages through the plain
// (uncached) region and commits nothing; the second admits it (reserve +
// commit); any later sighting hits. A key that never repeats never commits.
//
// The seen-once set is a bounded `std::unordered_set<uint64_t>` of fast keys
// held by the cache instance itself (no file-scope mutable global, no
// environment read). It costs one hash lookup on a MISS of an MME-bearing pass
// and nothing on a hit or a TPC-only pass.
//
// Cap: 4,096 entries. That is larger than the 1,588 never-repeating keys the
// Q4 fixture produces (so it never fills on that workload) and comfortably
// above the few dozen to few hundred distinct repeating MME keys of a model's
// decode/prefill layers, while staying tiny beside the 32 MiB default cache
// budget (about 170 KB of set nodes + buckets in libstdc++).
//
// When the set is FULL and a new key arrives, the set is cleared and restarts
// with that key (a generation wipe, like the cache's own all-or-nothing
// eviction). Keys from the old generation must be seen twice again before
// admission; committed cache entries are untouched. Clear-on-full rather than
// refuse-new matters for long runs: a long prefill of unique MME keys must not
// freeze the set full of keys that never repeat and lock out the repeating
// decode keys that follow.
constexpr size_t SCAL_LIST_CACHE_MME_SEEN_CAP = 4096u;

// The bounded host cache. One instance per fd (the submit owns it); the host
// test constructs one directly. Device-free: it only decides hit/miss and where
// a miss stages; the caller does the build and the copy.
class scal_list_cache {
  public:
    void     configure(bool on, uint32_t budget_bytes);
    bool     enabled() const { return on_; }
    uint32_t budget() const { return budget_; }
    // The caller hashes the canonical fields directly and looks the entry up by
    // that key. The verdict is still a full field-vs-material equality check, so
    // a key collision with differing material is a miss. Counts a hit on success.
    const scal_list_cache_entry * find_fast(uint64_t key, const scal_pass_chunk * chunks, size_t n,
                                            const scal_pass_build_opts & build_opts, uint64_t recipe_base);
    // The entry stored under `key`, without a verdict or a hit count (for
    // diagnostics/tests that need the entry's stored offset).
    const scal_list_cache_entry * peek(uint64_t key) const {
        const auto it = entries_.find(key);
        return it == entries_.end() ? nullptr : &it->second;
    }
    // Reserve `worst_bytes` at the bump cursor. On a full home the table is
    // cleared and the cursor restarts at 0. Returns false when `worst_bytes`
    // cannot fit an empty home (the caller stages at 0 and does not cache).
    bool reserve(uint32_t worst_bytes, uint32_t * off, bool * evicted);
    // Advance the cursor past an uncached (too-big) pass staged at 0.
    void skip(uint32_t area_bytes);
    // Record a built+staged entry at `off`; advances the cursor by area_bytes.
    // The key was computed from the fields (no material build on a hit); the
    // material is still stored as the verdict.
    void commit_fast(uint64_t key, const std::vector<uint8_t> & material, uint32_t off,
                     const scal_tpc_pass_plan & plan, const std::vector<uint8_t> & program);
    void note_miss() { misses_++; }
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    uint64_t staged_bytes() const { return staged_bytes_; }
    size_t   entries() const { return entries_.size(); }
    // h1457: the second-sighting admission decision for an eligible MME pass.
    // Called on a cache MISS with the pass's fast key. Returns true when the
    // key was already seen once (the caller may now reserve and commit). Returns
    // false on the first sighting after recording the key, so the caller stages
    // the pass through the plain region and commits nothing. Bounded by
    // SCAL_LIST_CACHE_MME_SEEN_CAP; when full a new key clears the set first.
    bool   mme_second_sighting(uint64_t key);
    size_t mme_seen_once() const { return mme_seen_.size(); }
    static constexpr size_t mme_seen_cap() { return SCAL_LIST_CACHE_MME_SEEN_CAP; }
    // h1327: the buffer the per-pass key material is built into. Reused, so a
    // pass allocates nothing; its contents are valid until the next call.
    std::vector<uint8_t> & key_scratch() { return key_scratch_; }
    // h1464 A13: reusable per-miss staging/program and builder scratch.
    std::vector<uint8_t> & stage_scratch() { return stage_scratch_; }
    std::vector<uint8_t> & program_scratch() { return program_scratch_; }
    scal_build_scratch &    build_scratch() { return build_scratch_; }

  private:
    void commit_keyed(uint64_t key, const std::vector<uint8_t> & material, uint32_t off,
                      const scal_tpc_pass_plan & plan, const std::vector<uint8_t> & program);
    bool                                   on_     = false;
    uint32_t                               budget_ = SCAL_PASS_LIST_CACHE_DEFAULT_BUDGET;
    uint32_t                               cursor_ = 0;
    uint64_t                               hits_ = 0, misses_ = 0, staged_bytes_ = 0;
    std::unordered_map<uint64_t, scal_list_cache_entry> entries_;  // 64-bit key -> entry
    // h1457: MME fast keys seen exactly once (second sighting admits). Empty
    // until the first eligible MME miss, so it costs nothing on TPC-only runs.
    std::unordered_set<uint64_t>            mme_seen_;
    std::vector<uint8_t>                     key_scratch_;
    std::vector<uint8_t>                     stage_scratch_;
    std::vector<uint8_t>                     program_scratch_;
    scal_build_scratch                       build_scratch_;
};

// The exact bytes the key is derived from: (n, recipe_base, every option that
// changes the built bytes — list_end, the effective bracket,
// skip_recipe_base_update, cpu_all, split and the h1331 rounding — then each
// chunk's cb_va/cb_size/qid and its flags). The rounding and the flags are in
// the material because a merged and a split build of the SAME chunk array
// produce different lists, and (h1326) because SCAL_PASS_CHUNK_PREFIXED records
// a per-chunk prefix layout the cached list must match. h1457: when the pass
// carries MME records, the record count and every record field that can change
// the built list or program bytes are appended (never arm_due / mon_arm_mask,
// which drive the separate uncached arming program); with no MME record nothing
// is appended, so the material is byte-identical to the pre-h1457 encoding.
// Pure.
std::vector<uint8_t> scal_list_cache_key_material(const scal_pass_chunk * chunks, size_t n,
                                                  const scal_pass_build_opts & build_opts, uint64_t recipe_base);

// h1327: the same bytes, appended to a caller-owned buffer (the submit builds
// them into the cache's scratch, so a pass no longer allocates a vector).
void scal_list_cache_key_material_into(std::vector<uint8_t> & m, const scal_pass_chunk * chunks, size_t n,
                                       const scal_pass_build_opts & build_opts, uint64_t recipe_base);

// A word-wise 64-bit hash over the SAME canonical fields as
// scal_list_cache_key_material_into (n, recipe_base, list_end, effective
// bracket, skip_recipe_base_update, cpu_all, split, rounding, then per chunk
// cb_va/cb_size/qid/flags, and h1457 the MME records when present), computed
// without materialising the byte vector. The mapping from fields to 64-bit
// words is injective (two u32 fields per word, one u64); only the final hash
// can collide, and every lookup still verifies a full equality verdict against
// the stored entry material.
uint64_t scal_list_cache_key_fast_fields(const scal_pass_chunk * chunks, size_t n,
                                         const scal_pass_build_opts & build_opts, uint64_t recipe_base);

// Full equality verdict for the fast path without building the material bytes:
// does `material` equal exactly the canonical encoding of these fields? Pure.
bool scal_list_cache_material_matches_fields(const std::vector<uint8_t> & material,
                                             const scal_pass_chunk * chunks, size_t n,
                                             const scal_pass_build_opts & build_opts, uint64_t recipe_base);

// The device-free cache core: selects the plan and program for this pass. On a
// miss (or with the cache disabled) it calls `build_stage` (which builds the
// lists into a host buffer and copies them to the slot at `off`) and, on a miss
// that fits the home, records the entry; on a hit it builds and stages nothing.
// `*program_ptr` points into `*built_program` on a miss and into the cache entry
// on a hit (valid until the next commit/eviction; the caller submits at once).
// h1457: `plain_off` is the byte offset of the slot's plain (uncached) staging
// region, past the cache region, exactly what scal_pass_plain_slot_off computes
// for an ineligible pass. A first-sighting eligible MME pass (second-sighting
// admission) is built and staged at `plain_off` and records nothing.
// The real submit wires `build_stage` to the builder + scal copy; the host test
// wires it to counters. Returns false on a build/stage failure.
using scal_cache_build_stage_fn =
    std::function<bool(uint32_t off, scal_tpc_pass_plan * plan, std::vector<uint8_t> * program, std::string * err)>;

bool scal_tpc_pass_cache_select(scal_list_cache & cache, const scal_pass_chunk * chunks, size_t n,
                                const scal_pass_build_opts & build_opts, uint64_t recipe_base, uint32_t plain_off,
                                scal_tpc_pass_plan * plan_out, const uint8_t ** program_ptr,
                                std::vector<uint8_t> * built_program, const scal_cache_build_stage_fn & build_stage,
                                std::string * err);

}  // namespace ggml::gaudi
