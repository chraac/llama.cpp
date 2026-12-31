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

// gaudi-launch.h — the launcher interface (design-notes §1). Deliberately
// free of vendor headers: the backend builds launch descriptors, launchers
// execute them. H1 ships the mock (records + optional CPU compute against
// the CI stub's mmap pool); the hlthunk loader (CB packets, kernel ELF
// upload, SOB chains) is the H3 milestone.

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <vector>

#include "gaudi-mme-resident.h"  // h1455: device-free MME CB residency core + bridge types

struct ggml_tensor;  // global forward decl; keep this header ggml-header-free

// ---------------------------------------------------------------------------
// h1363 — the MME one-activation predicate.
//
// The MME claim plans a GEMM as ONE activation. The rule, pinned on the host by
// GaudiMmeDesc.ActivationSplitLadder (tests/test-gaudi-mme-desc.cpp) and the
// vendored generator's activation loop:
//
//   activations = ceil(rows / (W * 256)) * ceil(tokens / (H * 256))
//
// with desc_shape{m = tokens, n = rows, k}; K does not split and fp16/bf16
// agree. The emitter refuses any count != 1 (gaudi-mme-desc.cpp:186). This
// predicate is the exact, cheap form of that question for supports_op and the
// claim: same emitter path on a cache miss, one map lookup on a hit.
//
// The shape/dtype types and the declaration live here (header-only std
// includes) because gaudi-launch.h is the lightest header both ggml-gaudi.cpp
// and gaudi-ops.cpp already include, without dragging the vendored MME headers
// in via gaudi-mme-desc.h.
// ---------------------------------------------------------------------------
namespace ggml {
namespace gaudi {
namespace mme {

// h737 — the operand element type the generator presents to its views. Kept a
// narrow enum (not the vendored MmeCommon::EMmeDataType) so the vendored
// headers stay out of this header.
//
// h1401 — fp8_143 is the Gaudi2 fp8 format (E4M3, bias 7, exponent field 15
// reserved as inf/NaN, max finite code 0x77 = 240). Both inputs A and B are
// fp8_143; the output C arm is part of the name so the fp16 default stays the
// pre-h1401 byte-identical shape:
//   fp8_143         -> A/B fp8_143, C fp16  (dataTypeOut 0x8)
//   fp8_143_c_bf16  -> A/B fp8_143, C bf16  (dataTypeOut 0x9; test-only arm)
//   fp8_143_c_fp32  -> A/B fp8_143, C fp32  (dataTypeOut 0xa; test-only arm)
//   bf16_c_bf16     -> A/B bf16,    C bf16  (h1407: MUL_MAT_ID's BF16 chunk arm,
//                     so a large-magnitude result keeps the bf16 range instead
//                     of overflowing the shipped seam's fp16 C store)
enum class desc_dtype { fp16, bf16, fp8_143, fp8_143_c_bf16, fp8_143_c_fp32, bf16_c_bf16 };

struct desc_shape {
    uint32_t m = 0;  // tokens
    uint32_t n = 0;  // rows
    uint32_t k = 0;  // contraction dim
};

// True iff `shape`/`dtype` is ONE MME activation (the plan carries exactly
// one). Cached per (m, n, k, dtype, w_transposed): a miss runs the SAME
// emitter path the caller's plan uses (`abt` for w_transposed=true, `ab` for
// false) and stores the answer; a hit is a lookup and nothing else. A shape
// the vendored MME_ASSERT rejects is caught and stored as false, never
// propagated. Reads no environment. Pinned by GaudiMmeDesc.FitsOneActivation*
// and GaudiMmeDesc.ActivationSplitLadder in tests/test-gaudi-mme-desc.cpp.
bool fits_one_activation(const desc_shape & shape, desc_dtype dtype, bool w_transposed = true);

// TEST HOOK ONLY: the number of cached (m, n, k, dtype) entries. Pinned by
// GaudiMmeDesc.ActivationCacheHoldsOneEntryPerShape.
std::size_t activation_cache_entries();

}  // namespace mme
}  // namespace gaudi
}  // namespace ggml

// h32: 8 -> 12. A fused delta block (q,k,v, conv state in/out, conv kernel,
// gate/beta raw, recurrent state in/out, output) needs 11 operands, and an
// affine Q4_K gate/up pair needs 11. The hardware descriptor has 16 tensor
// slots (3 are the sync words) and gaudi-cb.cpp emits one TCL write per
// ACTUAL operand, so a larger array changes no existing kernel's image.
#define GAUDI_MAX_TENSORS 12
#define GAUDI_MAX_DIMS    5

namespace ggml::gaudi {

// gaudi-ops.cpp: the typed env reader (records the knob for the one
// `[gaudi-knobs]` census line). Declared here so this header reads
// GGML_GAUDI_RAW_DISPATCH through the registry without dragging gaudi-ops.h in.
const char * knob_getenv(const char * name);

// h1414: the GGML_GAUDI_BUILD_CACHE parse, shared by the hlthunk launcher's
// inline static (read ONCE per process) and the host test. The build-skip CB
// cache is still OPT-IN (absent, empty or exactly "0" = OFF), the h162 parse:
// the default flip is its own commit after the card gate. Pure: the caller
// supplies the knob value.
inline bool build_cache_knob_on(const char * v) {
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

// h1459: the GGML_GAUDI_PASS_CACHE parse, shared by the hlthunk launcher's
// inline static (read ONCE per process) and the host test. Default ON, the
// not_zero form the sibling PASS_CACHE_WORDS / _MULTI / _FILL knobs already
// use: unset (nullptr), empty and any value but exactly "0" are ON; exactly
// "0" is the same-binary opt-out. Pure: the caller supplies the knob value.
inline bool pass_cache_knob_on(const char * v) {
    return v == nullptr || v[0] == '\0' || std::strcmp(v, "0") != 0;
}

// h1455: GGML_GAUDI_MME_CB_RESIDENT, the dense MME claim command-block
// residency knob. Default ON (the same not-zero convention as
// GGML_GAUDI_MME_MUL_MAT): unset, empty and any value other than exactly "0"
// are ON; "0" is the opt-out. Pure parse: the hlthunk launcher calls it once in
// its constructor and the per-claim path reads the member.
inline bool mme_cb_resident_knob_on(const char * v) {
    return v == nullptr || v[0] == '\0' || std::strcmp(v, "0") != 0;
}

// tensor operand view. dims are logical, FCD (fastest-varying) first — the
// Synapse/TPC convention; trailing dims are 0.
struct gaudi_tensor_view {
    uint64_t device_addr;  // device VA (host pointer under the stub)
    uint32_t dims[GAUDI_MAX_DIMS];
    uint32_t element_size;
    // element strides; all-zero = FCD-derived (dim0 fastest). A non-zero
    // entry overrides that axis — the K5 lanes=rows probe declares the
    // weight as a transposed view {N, K} with strides {K, 1}.
    uint32_t strides[GAUDI_MAX_DIMS];
    // K20: the value the tensor unit returns for lanes past `dims[0]`. 0 is
    // what every shipped descriptor uses (and what the quant kernels' padded
    // weight planes rely on); a probe sets a distinctive pattern to prove the
    // behaviour, and a nonzero value would let a kernel skip its tail stores.
    uint32_t padding_value = 0;  // K20; the default keeps { addr, dims, size, {} } sites clean
};

// h1394: the byte span a tensor view actually touches. With explicit element
// strides (any entry non-zero) the span is the bounding extent the strides
// reach, not the dense product of the dims: a zero stride entry falls back to
// the FCD-derived stride (dim0 fastest), matching the descriptor convention in
// gaudi-ops.cpp's strided views and the 64-lane strip store. All-zero strides
// give exactly the old dense product, so every pre-h1394 operand keeps its
// range byte for byte. Used by the launcher's dependency/range tracking.
inline uint64_t gaudi_view_span_bytes(const gaudi_tensor_view & v) {
    uint32_t stride[GAUDI_MAX_DIMS] = {};
    uint64_t dense                  = 1;
    int      last                   = -1;
    for (uint32_t i = 0; i < GAUDI_MAX_DIMS; i++) {
        if (v.dims[i] == 0) {
            break;
        }
        last     = (int) i;
        stride[i] = v.strides[i] != 0 ? v.strides[i] : (uint32_t) dense;
        dense *= (uint64_t) v.dims[i];
    }
    if (last < 0) {
        return 0;
    }
    uint64_t max_idx = 0;
    for (int i = 0; i <= last; i++) {
        max_idx += (uint64_t) (v.dims[i] - 1u) * (uint64_t) stride[i];
    }
    const uint64_t es = v.element_size != 0 ? v.element_size : 1u;
    return (max_idx + 1u) * es;
}

// h234: the three sync records a launcher appends past n_tensors (mailbox,
// wait/dep-index, publish/carry). A call site can set them explicitly with the
// slotless sync() tag; the all-zero default reproduces the launcher's own
// policy byte-for-byte.
struct gaudi_sync_rec { uint64_t va = 0; uint32_t elems = 0; uint32_t es = 4; };
struct gaudi_sync_cfg {
    uint32_t mode = 0;         // 0 = launcher default (today); 1 = explicit
    uint32_t n_records = 0;    // 0..3
    uint32_t patch_carry = 0;  // 0 = keep the pub_behalf_ carry patch
    gaudi_sync_rec rec[3];
};

// ---------------------------------------------------------------------------
// h292 — raw command-buffer dispatch: the engine-group transport form
//
// The TPC path carries a kernel name + tensor views and the launcher builds the
// QMAN CB. A non-TPC engine group (the MME today) needs the opposite: the
// caller supplies the finished CB bytes and names the carrier — engine group,
// QMAN qid, completion target and the recipe-base slot the engine's static
// descriptor reads through.
//
// All-zero (present == 0) is OFF, and every existing descriptor is
// zero-initialised (`gaudi_launch_desc d = {};` / `= {}` call sites), so the
// default descriptor and both launchers' TPC output are byte-identical.
//
// The seam is opt-in at launch time via $GGML_GAUDI_RAW_DISPATCH (unset or
// empty = OFF, the shipped default). With the seam off the device launcher
// refuses a raw descriptor before any device access, and the mock neither
// dumps it nor executes it — the TPC control is unchanged.
//
// Field meanings, measured on the card (mme-code-research §11.75-§11.81):
//   cb_dev_va / cb_bytes   the QMAN command buffer the engine executes; the
//                          static descriptor's transfer target and size
//   engine_group           SCHED_GROUP_* numbering (0 = MME compute, 1 = TPC);
//                          must agree with the group the qid maps to
//   qid                    engine QMAN queue id (16 = dcore0 MME)
//   target_value           ALLOC_BARRIER_V2 completion count (5 for the MME
//                          group, 25 for the TPC group); 0 = no barrier
//   cmpt_group_index       completion group the barrier publishes into
//                          (scal compute_completion_queue0 = 0)
//   recipe_base_index      recipe base register 0..7 (0 = PATCHING)
//   recipe_base_offset     CB byte offset from recipe_base[index]; the recipe
//                          base itself is cb_dev_va - recipe_base_offset
//   cpu_index              the static descriptor's cpu_index — a GROUP-RELATIVE
//                          virtual engine index (eng_arc_cmd_static_desc_v2_t:
//                          0..N-1, 0xFE = every engine of the dispatched group,
//                          0xFF = ignored). It is NOT the engine ARC cpu id the
//                          qid maps to; 0xFE is what h289's measured carrier
//                          used, so one CB runs on the group's engines.
// ---------------------------------------------------------------------------
struct gaudi_raw_dispatch {
    uint32_t present = 0;
    uint32_t cb_bytes = 0;
    uint64_t cb_dev_va = 0;
    uint32_t engine_group = 0;
    uint32_t qid = 0;
    uint32_t target_value = 0;
    uint32_t cmpt_group_index = 0;
    uint32_t recipe_base_index = 0;
    uint32_t recipe_base_offset = 0;
    uint32_t cpu_index = 0xFE;  // CPU_INDEX_ALL: every engine of the group
    // h586 — the MME's two-chunk carrier (§11.108 / §11.117.4). `static_chunks
    // = 2` publishes TWO 256-B static chunks, each one STATIC_DESC_V2: chunk 0
    // tagged cpu_index 0 pointing at cb_dev_va (recipe_base + recipe_base_offset),
    // chunk 1 tagged cpu_index 1 pointing at cb_dev_va + 0x400 (the second
    // engine's descriptor blob, §11.108 "the target moved by 0x400"). 0 keeps
    // today's one-chunk form, byte for byte. `static_ecb_list_eng_offset_chunks`
    // is DISPATCH_COMPUTE_ECB_LIST's static_ecb_list_eng_offset in 256-B units
    // (the MME pair uses 1); `single_static_chunk` overrides the size-derived
    // bit — 0xFFFFFFFF derives it as today, 0/1 force it (a 512-B two-chunk
    // list derives 0 but the vendor pair needs 1, §11.104.1).
    uint32_t static_chunks = 0;
    uint32_t static_ecb_list_eng_offset_chunks = 0;
    uint32_t single_static_chunk = 0xFFFFFFFFu;  // derive from the list size
};

// h292: the opt-in gate. Unset or empty = OFF (env_on's off arms are
// documented as empty assignments; the literal "0" is ON for env_on, so this
// check deliberately matches only "absent/empty" as OFF).
inline bool gaudi_raw_dispatch_enabled() {
    const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_RAW_DISPATCH");
    return v != nullptr && v[0] != '\0';
}

struct gaudi_launch_desc {
    const char *      kernel_name;                  // e.g. "ggml_add_f32"; resolved by the launcher
    uint32_t          index_space[GAUDI_MAX_DIMS];  // dim0 = instances, 0 = unused
    gaudi_tensor_view tensors[GAUDI_MAX_TENSORS];   // inputs then outputs
    uint32_t          n_inputs;
    uint32_t          n_outputs;
    // K22: a launch may need more partitions than the phase policy would give
    // it -- split-K multiplies the work-item count, so the decode cap (S7b)
    // would leave TPCs idle. 0 = use the policy.
    uint32_t          parts_hint;
    // h1410: rotate partition p onto enabled TPC (tpc_offset + p) % n_tpc.
    // Used by batched MUL_MAT_ID expert chunks so disjoint chunks of one pass
    // occupy disjoint TPC subsets instead of all serializing on TPC 0..parts-1.
    // 0 (the default) keeps every pre-h1410 launch byte-identical.
    uint32_t          tpc_offset = 0;
    // h1312 Round 2: the number of tokens (columns) this launch processes.
    // The launcher folds a partition's wait launch into its op launch only
    // when this is exactly 1, so a prefill launch keeps the product chunk
    // list. 0 means unknown and must never fold. It is set explicitly by the
    // dispatch because `index_space[1]` is NOT a decode test: the Q4
    // column-split prefill body folds the column tile into dim0 and leaves
    // dim1 = 1 (gaudi-ops.cpp:4852-4858). Zero-initialised at every `= {}`
    // site, so an unset descriptor keeps today's behaviour.
    uint32_t          n_tok = 0;
    // h1365: this launch's work items are independent long streams (the FA
    // body's one item per (q head, q token), each with its own K/V walk and
    // direct store), so the S13 decode chunk diet's `items / 8` floor must not
    // cut its fan-out. Kept as a descriptor flag rather than a kernel-name
    // check in the launcher. Zero-initialised at every `= {}` site.
    bool              items_are_streams = false;
    // h1394: the caller declares this launch's ordering explicitly (the KxN
    // strip chain orders dequant -> MME -> store through the MME handshake, and
    // the strip views make the dense range scan over-report overlaps). The
    // launcher still records this op's operand ranges as a producer, but it
    // feeds this launch no automatic range dependency and applies no
    // previous-op fallback. Zero at every `= {}` site, so every existing
    // launch is unchanged.
    bool              deps_declared = false;
    gaudi_sync_cfg    sync;  // h234: all-zero (mode 0) = the launcher's records
    // h292: all-zero (present 0) = the TPC path, byte-identical. The raw form
    // replaces the kernel/CB build with a prebuilt CB carried to an engine
    // group; see gaudi_raw_dispatch.
    gaudi_raw_dispatch raw;
};


// N1/S9: completion sync-object address for one partition of a launch.
//
// The TPC adds 1 to the addressed SOB when its descriptor retires. Every
// partition must target a *distinct* SOB: six partitions incrementing one
// shared address is what trips the SM's "calculated SO value
// overflow/underflow" check under sustained load and resets the device
// (h4-oracle-notes §7/§8). The SM is per dcore (a QMAN may only message its
// own dcore's SM), objs_base steps by 0x200000 per dcore and the SO sits at
// +0x6D8; `slot` is the partition's index within its dcore group. The
// message and object strides are both >= 8 B, so slot*8 is a distinct entry
// under either layout.
inline uint32_t gaudi_so_addr(uint32_t dcore, uint32_t slot) {
    return 0xFC1006D8u + (dcore < 4 ? dcore : 0u) * 0x200000u + slot * 8u;
}

// L10 instrumentation: why a prepared-pass store was refused. The launcher
// counts these so the exit census can say which gate is actually stopping the
// cache from filling, rather than lumping every refusal together. `holds` is
// reported by the caller (graph_compute) because the hold guard lives there;
// the other three are decided inside the launcher.
enum pass_cache_refusal {
    pass_cache_refused_holds    = 0,  // a held launch would ship an incomplete pass
    pass_cache_refused_repack   = 1,  // the build created/freed a repack plane
    pass_cache_refused_midgraph = 2,  // the graph flushed mid-build (several passes)
    pass_cache_refused_caps     = 3,  // the word record exceeds the table's caps
    pass_cache_refused_fill     = 4,  // h1191: FILL=0 bypass — a fill-bearing graph
    pass_cache_refused_moe_ids  = 5,  // h1406: graph contains a content-dependent MUL_MAT_ID
    pass_cache_refused_token_cache = 6,  // h1446: the build read the per-token cast cache
};

// h1452: the decision behind route C's lazy arena reservation
// (ensure_batch_arena_lazy). Pure and device-free so the host test can pin the
// three cases without a nearly-full real arena:
//   - the reservation fits (used + need <= cap)          -> none (no-op)
//   - it does not fit and a pass is open (pass_open)     -> flush_reset
//   - it does not fit and no pass is open                -> reset
// Overflow-safe: a need past the remaining room is simply a miss.
enum class arena_reserve_action : uint8_t {
    none,        // fits: nothing to do
    reset,       // short, no open pass: reset the arena
    flush_reset, // short, open pass: flush the pass, then reset the arena
};

inline arena_reserve_action arena_reserve_plan(uint64_t used, uint64_t cap, uint64_t need, bool pass_open) {
    if (used <= cap && need <= cap - used) {
        return arena_reserve_action::none;
    }
    return pass_open ? arena_reserve_action::flush_reset : arena_reserve_action::reset;
}

// h1452: the decode op-count cut read the graph's shape from graph_begin(); a
// graph above this node count is never cut. Kept here so the graph loop's
// tail-merge lookahead and the launcher's cut guard share one constant.
inline constexpr uint32_t kOpCutSmallGraphMax = 64;

// h1452: tail-merge lookahead. The launcher decides the op-count cut per
// launch and cannot see how many launches remain in the burst (the launches
// between forced pass boundaries); the graph loop supplies the count from the
// node list. Classification of one node, pure and testable:
//   skip      - an empty/view node the graph loop does not dispatch
//   plain_one - exactly one launch, no forced flush, no hold
//   boundary  - certainly flushes the open pass before its own launches
//   unknown   - anything the classifier cannot count exactly
enum class burst_node_kind : uint8_t {
    skip,
    plain_one,
    boundary,
    unknown,
};

struct burst_lookahead {
    uint32_t launches_left = 0;  // launches from node i through the burst end (inclusive)
    bool     certain       = false;
};

// Pure lookahead over a node-kind array. The current node must be a plain
// one-launch node; the scan counts the following plain nodes until the first
// boundary (whose launches start the next burst) or the graph end. A skipped
// node costs nothing; any unknown node makes the count uncertain. Conservative:
// an uncertain count never merges. The F8-shaped tail `plain, plain, boundary`
// yields {2, true}.
inline burst_lookahead burst_launch_lookahead(const burst_node_kind * kinds, int n, int i) {
    if (kinds == nullptr || i < 0 || i >= n) {
        return {};
    }
    int j = i;
    while (j < n && kinds[j] == burst_node_kind::skip) {
        ++j;
    }
    if (j >= n || kinds[j] != burst_node_kind::plain_one) {
        return {};  // a boundary flushes first; anything else cannot be counted
    }
    uint32_t count = 1;
    for (int k = j + 1; k < n; ++k) {
        switch (kinds[k]) {
            case burst_node_kind::skip:
                continue;
            case burst_node_kind::plain_one:
                ++count;
                break;
            case burst_node_kind::boundary:
                return { count, true };
            case burst_node_kind::unknown:
                return { 0, false };
        }
    }
    return { count, true };
}

// h1452: the tail-merge decision (pure). Skip the cut only when the knob is on,
// no skip was already taken in this burst, the count is certain, and at most
// two launches remain including the arriving one. Otherwise keep the cut.
inline bool cut_tail_merge_skip(bool knob_on, bool tail_already_merged, uint32_t launches_left, bool certain) {
    if (!knob_on || tail_already_merged || !certain) {
        return false;
    }
    return launches_left >= 1u && launches_left <= 2u;
}

// h1452: the op-count cut condition (pure). The old clause plus two gates:
// a graph carrying a merged route-C MoE op is exempt, and once a burst's tail
// merge was decided the cut stays off until the pass closes (the decision is
// taken at most once per burst).
inline bool op_cut_fires(bool batch, bool cut_enabled, bool moe_batch, uint32_t n_tok, uint32_t batch_ops,
                         uint32_t cut_ops, bool decode_small, bool graph_exempt, bool tail_merged) {
    return batch && cut_enabled && !moe_batch && n_tok == 1 && batch_ops >= cut_ops && decode_small &&
           !graph_exempt && !tail_merged;
}

class launcher {
  public:
    virtual ~launcher() = default;

    // enqueue; stream-order asynchronous from the caller's perspective
    virtual int launch(const gaudi_launch_desc & d) = 0;

    // block until everything launched so far has drained
    virtual int synchronize() = 0;

    // h840 — drain only the activation cast the MME claim appended. In batch
    // mode the claim launches exactly one op (its f32->bf16/f16 cast) into the
    // ambient pass and must see it retire before the engine reads A. The full
    // synchronize() waits every op of the pass, so a neighbour op's unreached
    // word fails the claim. The hlthunk launcher's scoped arm
    // (GGML_GAUDI_CLAIM_SCOPED_DRAIN=1) instead flushes the pass (the cast's CB
    // must reach the device) and waits ONLY the words that op appended, leaving
    // the graph's batch_inflight_expected_/words intact for the normal drain.
    // Default: the full synchronize() (the shipped path, byte-identical).
    virtual int drain_claim_cast() { return synchronize(); }

    // h1410: how many passes this launcher has submitted since creation (the
    // MoE host breakdown divides the delta over one op by the op count). The
    // mock/stubs never submit a pass and keep 0.
    virtual uint64_t pass_count() const { return 0; }

    // h1357: close the pass being built and submit it. The MME claim calls this
    // before its cast and again after its trim so the claimed op rides a pass of
    // its own: a real decode pass (26 TPC lists) plus the MME would exceed the
    // one-256-B-chunk scheduler-program limit, and the merged path refuses such
    // a pass rather than spanning chunks. A launcher with no pending pass (the
    // mock) returns 0, so every non-batch path is unchanged.
    virtual int flush_pass() { return 0; }

    // h1400: the K=2 cumulative ping-pong pair (mme_mul_mat_kxn_claim's "half"
    // strip branch) queues two dequant and two store launches into ONE pass.
    // The launcher's per-launch image-arena guard would otherwise flush a pass
    // mid-pair when the append-only arena fills, submitting one pending MME
    // record under an armed cumulative chain (refused by the scal pass). The
    // pair asks for its whole reservation before it arms anything:
    // batch_arena_op_bytes(parts) is the worst-case arena append of one TPC
    // launch with `parts` partitions (0 when the launcher has no batch arena:
    // the mock, stubs), and ensure_batch_arena(bytes) guarantees that much
    // room, resetting the arena at a clean pass boundary when it is short.
    // Defaults are inert so every non-pair path stays unchanged.
    virtual uint64_t batch_arena_op_bytes(uint32_t parts) const {
        (void) parts;
        return 0;
    }
    virtual int ensure_batch_arena(uint64_t bytes) {
        (void) bytes;
        return 0;
    }
    // h1452: route C's lazy arena reservation (GGML_GAUDI_MOE_SLOT_MERGE). The
    // same guarantee as ensure_batch_arena() when the reservation fits or the
    // arena is at a clean pass boundary, but an open pass is flushed before the
    // reset instead of refusing: a reservation that fits is a no-op and the
    // open pass survives. arena_reserve_plan() above is the pure decision.
    // Defaults are inert so a launcher with no batch arena (the mock, stubs)
    // is unchanged.
    virtual int ensure_batch_arena_lazy(uint64_t bytes) {
        (void) bytes;
        return 0;
    }

    // device fd backing this launcher, or -1 when it has none (the mock).
    // gaudi-ops uses it for one-time weight repacks that need the shim's
    // alloc/copy path (the K5 lanes=rows kernel needs N-fastest weights).
    virtual int device_fd() const { return -1; }

    // true only for a real TPC device: the mock CPU-computes the claimed ops
    // and knows a fixed kernel set, so a dispatch that introduces a new kernel
    // (the K3/K15 cast + wide GEMV) must stay off it. device_fd() is not the
    // discriminator -- the mock returns the fake device's fd.
    virtual bool real_device() const { return false; }

    // launcher-owned device scratch, cached by byte size: intermediate
    // buffers an op needs for one launch (the Q8_1 activation quantizer's
    // x_q/x_d). Launches are synchronous, so reuse across ops is safe, and
    // the launcher owns the fd the allocation must live on — allocating on
    // the ggml allocator instead would make every dispatch grow the graph.
    // Returns the device VA, or 0 when no device is available.
    virtual uint64_t scratch(size_t bytes) {
        (void) bytes;
        return 0;
    }

    // h31 item 0: a buffer that outlives one op, keyed by a caller-chosen slot
    // tag instead of its size. Only the probe uses it (GGML_GAUDI_D6_SLOT=1
    // restores h30's hanging form); the default keeps the plain contract.
    virtual uint64_t scratch_slot(uint32_t slot, size_t bytes) {
        (void) slot;
        return scratch(bytes);
    }

    // h1493 (Phase 3 Item 2): the launcher-owned stage slots of a host-buffer
    // activation cast (GGML_GAUDI_HOST_ACT_STAGE). A ring of four tags, one per
    // in-flight staged cast; the index advances per staged cast so consecutive
    // passes rotate and never share an in-flight slot. Tags 32..35 are unused
    // by every other scratch_slot caller (kxn strip 20..24, FP8 25..31, MoE
    // 0x41..0x72, D6 0xD6/0xD7, MME slot 3, the seam slots 1/2/4).
    static constexpr uint32_t kHostActStageSlotBase = 32u;
    static constexpr uint32_t kHostActStageRing     = 4u;

    // h1493: one ring slot of host-activation stage scratch for `bytes`.
    // Returns 0 when no device scratch is available or the open pass has
    // already taken the whole ring (the caller keeps the direct mapped-host
    // path). Default 0: the mock and every test launcher never stage.
    virtual uint64_t host_act_stage_slot(size_t bytes) {
        (void) bytes;
        return 0;
    }

    // D6 scratch-range tracking. Every scratch()/scratch_slot() implementation
    // calls note_scratch_handout(va, bytes) for the range it returns (including
    // the cached-hit path). scratch_range_generation() folds the per-range
    // handout counters of every tracked range overlapping [va, va + bytes); a
    // cached quantizer plane records this at store time and re-checks it on
    // every lookup, so a later non-D6 scratch user that reuses the same range
    // invalidates the record instead of silently overwriting its plane.
    void note_scratch_handout(uint64_t va, size_t bytes) {
        if (va == 0 || bytes == 0) {
            return;
        }
        std::lock_guard<std::mutex> lock(scratch_track_mu_);
        for (auto & t : scratch_track_) {
            if (t.va == va) {
                t.generation++;
                if (bytes > t.bytes) {
                    t.bytes = bytes;
                }
                return;
            }
        }
        scratch_track_.push_back(scratch_track{ va, (uint64_t) bytes, 1 });
    }

    uint64_t scratch_range_generation(uint64_t va, size_t bytes) const {
        if (va == 0 || bytes == 0) {
            return 0;
        }
        const uint64_t end = va + (uint64_t) bytes;
        if (end <= va) {
            return 0;
        }
        std::lock_guard<std::mutex> lock(scratch_track_mu_);
        uint64_t                    sig = 0;
        for (const auto & t : scratch_track_) {
            if (t.va < end && va < t.va + t.bytes) {
                // Sum of per-range generations: any increment changes the sum.
                sig += t.generation * 0x9E3779B97F4A7C15ull;
            }
        }
        return sig;
    }

    // h31 item 0 probe: allocate ONE extra launcher buffer of `bytes` and never
    // use it, at the point named by GGML_GAUDI_ALLOC_PROBE. Prices the -nkvo 1
    // trap: is any extra device allocation fatal, or only one made while a pass
    // is in flight? The default does nothing (the mock has no device buffers).
    virtual void probe_alloc(const char * op_name) { (void) op_name; }

    // Pipeline mode (S8/S11-lite): when on, launch() submits without waiting
    // and synchronize() drains everything submitted so far. The backend's
    // graph_compute enables this per graph and synchronizes at the end, so a
    // decode graph pays one wait instead of one per op. Implementations must
    // keep the launched CBs alive until they retire (the hlthunk launcher
    // cycles a ring of SRAM slots). The default is the synchronous contract.
    virtual void set_pipeline(bool on) { (void) on; }

    // True when launch() only *queues* the op (S11 batch mode): the launcher
    // orders dependent ops itself with wait chunks, so a dispatch-time drain
    // between two launches of the same op (K16's quantize -> GEMV) is
    // unnecessary — and would split every MUL_MAT into two passes.
    virtual bool batches() const { return false; }

    // S20 — cross-graph pass overlap. graph_compute() drains at its end in the
    // synchronous contract, so a graph whose work is one pass is
    // build -> stage -> submit -> wait with nothing to overlap. The 27B's
    // decode is exactly that (median 1 pass per graph_compute, ~430 graphs a
    // token, 24 % of the token outside graph_compute), so every microsecond of
    // host work is exposed twice over: the pass's own build/stage/submit, and
    // the host-side splits and copies that run between two graphs.
    //
    // end_graph() closes the graph's last pass *without* draining it, so the
    // host runs the next graph's splits (CPU ops included) while the device
    // executes this one. `synchronize()` keeps its contract — the scheduler
    // calls it exactly when it is about to touch a buffer on the host.
    virtual int end_graph() { return synchronize(); }

    // -----------------------------------------------------------------------
    // L10 — a prepared pass (GGML_GAUDI_PASS_CACHE, default ON; exactly "0" OFF).
    //
    // In batch mode a graph is (on the shipped decode path) exactly one pass,
    // and the pass a graph produces is a pure function of the graph's node
    // list: the node list decides the kernels, the operands, the partition
    // plan and the ordering chunks, while the one thing that changes between
    // tokens — the pass SEQUENCE — lives in the host-mapped args page the
    // chunks read, not in the CBs. So a launcher can keep the finished chunk
    // list and submit it again instead of rebuilding it.
    //
    // The contract, in the order graph_compute uses it:
    //
    //   pass_cache_on()          can this launcher replay at all? (cheap)
    //   pass_cache_graph_begin() drop any half-built store from the last graph
    //   pass_cache_replay(...)   0 = a prepared pass was submitted; 1 = no
    //                            verified entry, build the graph; -1 = the
    //                            submission failed (the graph fails)
    //   pass_cache_store(...)    after a successful build, keep the flush that
    //                            end_graph() is about to make under this key.
    //                            A graph that flushed mid-build (several
    //                            passes) is kept too: every pass is staged at
    //                            its own flush and replayed in order, one
    //                            batch_flush() per pass with end_graph() closing
    //                            the last. A graph whose passes span an arena
    //                            reset, or an armed hold, is still refused; and
    //                            it clears every entry on an arena reset.
    //
    // `words` is the exact ordered node-list fingerprint the key was folded
    // from. A hit requires word-for-word equality — the key only selects a
    // candidate. That is the same rule as cb_key_rec: a colliding key costs a
    // comparison, never a wrong plan.
    //
    // The default (and the mock) never replay and never store, so the shipped
    // path is bit-identical.
    virtual bool pass_cache_on() const { return false; }
    virtual void pass_cache_graph_begin() {}
    // h935: the graph's op count, delivered once per backend graph_compute so a
    // launcher can size its decode partition count from the graph's SHAPE rather
    // than a per-model constant. Called unconditionally (unlike
    // pass_cache_graph_begin, which is gated on the replay cache), so the
    // default body is a no-op and the shipped path is bit-identical.
    virtual void graph_begin(int32_t n_nodes) { (void) n_nodes; }

    // h1452: the graph loop supplies the op-count cut's tail-merge lookahead
    // per node (see burst_launch_lookahead above). `launches_left` counts the
    // launches from the current node through the end of the burst, inclusive;
    // `certain` is false when the count is not exact. The launcher consumes the
    // hint at the next launch(); the defaults are inert so a launcher without
    // the cut (the mock, stubs, the recording test launcher) is unchanged.
    virtual void set_cut_tail_lookahead(uint32_t launches_left, bool certain) {
        (void) launches_left;
        (void) certain;
    }
    // True when the launcher wants the lookahead computed (its cut and tail
    // merge are both on). Default false.
    virtual bool cut_tail_lookahead_wanted() const { return false; }

    // h1452: a merged route-C MoE op reports that this graph must not take the
    // decode op-count cut (the merged 26-launch MoE pass would otherwise be
    // split 7+7+...). Reset at graph_begin(). Default inert.
    virtual void exempt_graph_from_op_cut() {}
    // Test hook: the current graph's exemption flag (false by default).
    virtual bool cut_exempt_graph() const { return false; }

    virtual int  pass_cache_replay(uint64_t key, const std::vector<uint64_t> & words) {
        (void) key;
        (void) words;
        return 1;
    }
    virtual void pass_cache_store(uint64_t key, std::vector<uint64_t> && words) {
        (void) key;
        (void) words;
    }
    // L10 instrumentation: the caller refused to store before the launcher's
    // own checks ran (pass_cache_refusal above). Counted only; the shipped
    // path never calls it and the default is a no-op.
    virtual void pass_cache_note_refused(int reason) { (void) reason; }

    // h1446: the two cache layers. The prepared-pass cache is persistent (it
    // lives until the backend is freed) and a stored pass must be a pure
    // function of its node list. The BF16 cast-plane cache is per-token state
    // (cleared at every token boundary). A build that READ a per-token cast
    // plane has no cast chunk in its pass, so replaying that pass on a later
    // token would multiply the weights with the old token's activation. The
    // dispatch reports every such read here; the store decision then refuses
    // the graph (pass_cache_refused_token_cache). Defaults: never read, so the
    // shipped path is unchanged.
    virtual void pass_cache_note_token_cache_read() {}
    virtual bool pass_cache_read_token_cache() const { return false; }

    // L10 + FILL (h1188): a `GGML_OP_FILL` the build just executed as a host
    // buffer write. It is not a launcher descriptor, so a prepared pass cannot
    // carry it in its chunk list; the launcher stages the write (destination
    // VA, byte length, the constant's float bits and dtype) against the pass
    // being built and re-issues it at the same point on a replay. Called after
    // the build dispatched the fill, so the recorded pass ordinal already
    // covers any flush the fill's own range-drain triggered. The default (and
    // the mock) never replay, so the shipped path is bit-identical.
    virtual void pass_cache_note_fill(uint64_t va, uint64_t nbytes, uint32_t value_bits, uint8_t dtype) {
        (void) va; (void) nbytes; (void) value_bits; (void) dtype;
    }

    // L10 + staged host activation (h1493, GGML_GAUDI_HOST_ACT_STAGE): the
    // build just copied `nbytes` from the host pointer `src_host` into device
    // scratch `dst_va` (the cast's descriptor read) before the pass being
    // built. The copy is host work outside the pass's chunk list, so the
    // launcher stages it against the pass ordinal and a replay re-issues the
    // exact copy before that pass. Called after the blocking copy succeeded, so
    // the pass ordinal already covers any flush a drain before the copy
    // triggered. The default (and the mock) never replay, so the shipped path
    // is byte-identical.
    virtual void pass_cache_note_h2d(uint64_t dst_va, uint64_t src_host, uint64_t nbytes) {
        (void) dst_va; (void) src_host; (void) nbytes;
    }

    // Does a pass that has been submitted but not yet drained still read or
    // write any byte of [addr, addr + bytes)? A host-mediated access to that
    // range must drain first (launcher_drain_for_range below); anything else
    // may proceed while the pass is in flight.
    virtual bool inflight_touches(uint64_t addr, uint64_t bytes) const {
        (void) addr;
        (void) bytes;
        return false;
    }

    // h34 item 0: read a raw device VA back to the host (the D4 self-check
    // compares the fused launch against the two single-op launches on the
    // same operands, and the scratch outputs have no ggml_tensor to read).
    virtual bool read_bytes(uint64_t va, void * host, size_t n) {
        (void) va; (void) host; (void) n;
        return false;
    }

    // mock: dump recorded launches for debugging
    virtual void debug_dump() {}

    // h1414: the build-skip CB cache's test hooks. The hlthunk launcher owns the
    // cache; the base launcher has none, so these are no-ops. set enables it for
    // THIS launcher and sets the entry bound; stats reports the monotonic
    // counters and the current distinct-key count; corrupt flips one stored
    // field of the first stored record so the next identical launch must miss
    // (the record compare is the verdict): what 0 = a descriptor byte,
    // 1 = prefix state, 2 = fence target (slot 0), 3 = fence id (slot 0).
    virtual void set_build_cache_for_test(bool enabled, uint32_t max_entries) {
        (void) enabled;
        (void) max_entries;
    }
    virtual void build_cache_stats_for_test(uint64_t * hits, uint64_t * misses, uint32_t * entries,
                                            uint64_t * clears) const {
        if (hits != nullptr) {
            *hits = 0;
        }
        if (misses != nullptr) {
            *misses = 0;
        }
        if (entries != nullptr) {
            *entries = 0;
        }
        if (clears != nullptr) {
            *clears = 0;
        }
    }
    virtual bool build_cache_corrupt_for_test(uint32_t what) {
        (void) what;
        return false;
    }
    // h1414 TEST ONLY: arm the next launch's CB head fence(s) with explicit
    // parameters. slot 0 is the cast-chain head (production id 2), slot 1 the
    // widen head (production id 3); id 0 clears that slot, dec/target default
    // to 1 in production.
    virtual void set_next_fence_head_for_test(uint32_t slot, uint8_t id, uint8_t dec, uint8_t target) {
        (void) slot; (void) id; (void) dec; (void) target;
    }
    // h1414 TEST ONLY: run the vendor_init per-engine prefix tracking without a
    // batch pass. The CI stub's 1 MiB SRAM refuses a batch pass image, so this
    // lets the host test alternate the prefix state launch by launch on the
    // real launcher path. Production never sets it (batch_ only).
    virtual void set_per_engine_prefix_for_test(bool on) { (void) on; }
    // h1464 A2 TEST ONLY: clear the launcher-owned per-pass prefetched-engine
    // set so a test can start a new pass on the same launcher.
    virtual void reset_prefetch_pass_for_test() {}

  private:
    struct scratch_track {
        uint64_t va         = 0;
        uint64_t bytes      = 0;
        uint64_t generation = 0;
    };
    mutable std::mutex         scratch_track_mu_;
    std::vector<scratch_track> scratch_track_;
};

// ---------------------------------------------------------------------------
// h1455 — dense MME claim command-block residency bridges.
//
// The hlthunk launcher owns one immutable 4 KiB device page per distinct dense
// claim and a per-launcher token table (gaudi-mme-resident.h). Eligible dense
// calls only (`!fast_moe`, no pinned base, scal-backed merged in-pass path,
// GGML_GAUDI_MME_CB_RESIDENT ON, default ON, "0" opts out). A launcher that is not the
// scal-backed hlthunk one (mock, CI stub, scal seam off) answers false / token
// 0, so every caller keeps the shared slot-3 path byte for byte.
// ---------------------------------------------------------------------------
bool gaudi_launcher_mme_cb_resident_enabled(launcher & l);
mme::mme_cb_resident_result gaudi_launcher_mme_cb_resident_acquire(launcher & l,
                                                                   const mme::mme_cb_resident_key & key,
                                                                   mme::mme_cb_resident_builder & builder);
bool gaudi_launcher_mme_cb_resident_validate(launcher & l, uint64_t token, uint64_t cb_dev_va,
                                             uint32_t recipe_base_offset, uint64_t digest);
// Stash a resident record's token + digest for the next queued MME record.
// A resident record carries no host image copy; any stashed legacy images are
// cleared so the record can never mix the two forms.
bool gaudi_launcher_mme_resident_pending(launcher & l, uint64_t token, uint64_t digest);

// ---------------------------------------------------------------------------
// h1391 — multiple MME records in one merged pass (the KxN strip apparatus).
//
// A pass may carry K MME dispatches, each with its own QMAN CB pair, its own
// TPC-chunk anchor and its own producer/consumer chain. The chain is the proven
// h1337/h1364 one (cast adds 1 into the cast SOB -> cast monitors credit the two
// MME QMAN fence registers -> the fenced MME CB waits; the MME adds 2 into the
// MME SOB -> the MME monitor credits the widen engine's fence register),
// replicated per record with DISJOINT objects so two records never share a
// producer/consumer counter or race:
//   record i: cast SOB = gaudi_mme_sob_cast(i), MME SOB = gaudi_mme_sob_mme(i),
//             monitor triple starting at gaudi_mme_mon_base(i): +0/+1 watch the
//             cast SOB (target 1), +2 watches the MME SOB (target 2).
// i = 0 reproduces the shipped K=1 objects exactly (cast SOB 0x401, MME SOB
// 0x400, monitors 1300/1301/1302). The per-record requirement bitmask records
// which LBWs a record's program carries; the L10 pass record stores the mask so
// a replay rebuilds the same program.
//
// K>1 ids (SOB 0x402/0x403, monitors 1303+) and the reuse of the same QMAN
// fence registers across records are card-free choices: the h1391 card run
// must prove them free and that each record's fence credit is consumed by its
// own dispatch. The canonical two-strip program (3 TPC lists + per-record
// resets/arms per strip) is 264 B and is REFUSED by name at build; see
// gaudi_launcher_strip_per_pass_flush below for the fallback.
// ---------------------------------------------------------------------------
constexpr uint32_t gaudi_mme_sob_mme(uint32_t i) { return 0x400u + 2u * i; }
constexpr uint32_t gaudi_mme_sob_cast(uint32_t i) { return 0x401u + 2u * i; }
constexpr uint32_t gaudi_mme_mon_base(uint32_t i) { return 1300u + 3u * i; }

// h1394 — the cumulative-SOB chain for a K=2 merged pass. Instead of disjoint
// objects per record, both records share the shipped K=1 pair:
//   * both 24-part dequants add +1 into cast SOB 0x401 -> 24 then 48; cast
//     monitors at the cumulative cast targets credit the two MME engines
//     (payloads 0x1000007ffc0ca2dc / 0x1000007ffc4ca2dc per record);
//   * both MME CB pairs add +2 into MME SOB 0x400 -> 2 then 4; MME monitors
//     at targets 2 and 4 credit the TPC0 widen fence (payload
//     0x1000007ffc00a2dc) for store0 and store1.
// Monitor ids are kept disjoint from the K=1 / disjoint-chain ids 1300..1305
// (id 1302 carries a different payload in the two chains, and the launcher arms
// a monitor id once per process): record i's cast pair is 1306+2i / 1307+2i and
// its MME monitor is 1310+i (1306..1311 for K=2). Per-op LBWs are the two
// shared resets (0x400, 0x401) plus six re-arm words = 8 LBW = 96 B, so the
// program budget is 48 + 96 + 12*(n_tpc_lists + 2) <= 256: n_tpc_lists <= 7
// (6 lists 240 B, 7 lists 252 B, 8 lists 264 B refused by name).
constexpr uint32_t gaudi_mme_cumulative_mon_cast(uint32_t i) { return 1306u + 2u * i; }
constexpr uint32_t gaudi_mme_cumulative_mon_mme(uint32_t i) { return 1310u + i; }
constexpr uint32_t gaudi_mme_cumulative_mme_target(uint32_t i) { return 2u * (i + 1u); }

// h1391 gap B: the cast SOB target (cast_sod) is the number of partition CBs
// the armed producer launch actually runs -- every partition adds +1 into the
// cast SOB, so an N-partition launch fires a `>=` monitor armed at N only once
// the last partition has retired (armed at the old fixed 1 it fired on the
// first). At least 1 so a cast never arms a monitor at 0; the K=1 casts keep 1
// and their arm words byte-identical.
constexpr uint32_t gaudi_mme_cast_sod_for_parts(uint32_t launched_parts) {
    return launched_parts == 0u ? 1u : launched_parts;
}

constexpr uint32_t GAUDI_MME_REQ_CAST_MONITORS = 1u << 0;  // monitors +0/+1 on cast SOB
constexpr uint32_t GAUDI_MME_REQ_MME_MONITOR   = 1u << 1;  // monitor +2 on MME SOB
constexpr uint32_t GAUDI_MME_REQ_RESETS        = 1u << 2;  // reset the record's MME/cast SOBs
constexpr uint32_t GAUDI_MME_REQ_REARM         = 1u << 3;  // re-write every monitor arm word per op
// h1394: every record of a K=2 pass uses the shared cumulative-SOB chain above
// (all-or-none across the pass; K=1 never sets it and keeps the disjoint bytes).
constexpr uint32_t GAUDI_MME_REQ_CUMULATIVE    = 1u << 4;
// h1403 (W8): per-TPC MME -> TPC fence fan-out for the merged FP8 claim.
// A TPC descriptor's packet_fence{id 3} compares the CB's OWN QMAN's
// CP_FENCE3_RDATA[4] (the lower-CP context, offset 0x2dc; the shipped MME
// monitor credits only TPC0's register 0x1000007ffc00a2dc). To release an
// N-partition epilogue spanning N TPCs, the record's MME monitor set fans out:
// each armed monitor watches the same MME SOB (gaudi_mme_sob_mme(ri), target 2)
// and performs up to 4 payload writes (mon config wr_num = count-1) from
// consecutive monitor payload banks, one per TPC's fence register. Monitor ids
// 1312..1335 are reserved for this chain (disjoint from 1300..1311 used by
// K=1/K>1/cumulative): destination d (0-based) uses bank id
// gaudi_mme_fanout_mon_base(0) + d, and every d % 4 == 0 is the group's armed
// monitor (its payload banks are d .. d+3 or the tail of the list).
constexpr uint32_t GAUDI_MME_REQ_TPC_FANOUT    = 1u << 5;
// h1412: the record's cast launch is head-fenced on its own TPC's fence 2,
// credited by a monitor watching the previous record's cast SOB (the cast
// chain). Only grouped rotated-TPC MoE records ri > 0 carry it; it keeps the
// records' casts in completion order so the shared MME fence credit can
// never release a record's MME before its own cast finished.
constexpr uint32_t GAUDI_MME_REQ_CAST_CHAIN    = 1u << 6;
// h1417 (FP8 #1): every record of the pass watches the ONE shared cast SOB
// (gaudi_mme_sob_cast(0) = 0x401) at its own cast_sod; only record 0 resets
// that SOB in the per-op program (the shared quant launch runs in record 0's
// slice), and every record's cast monitors credit the MME QMAN fence only
// after the shared cast reached its target. Used by the hoisted F8 MoE
// MUL_MAT_ID pass (all records share the activation plane), which needs no
// cast chain: every credit is post-cast regardless of which record's MME
// consumes it. Only valid in a grouped multi-program pass; all-or-none.
constexpr uint32_t GAUDI_MME_REQ_CAST_SHARED   = 1u << 7;
constexpr uint32_t GAUDI_MME_REQ_KNOWN_MASK    = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR |
                                                 GAUDI_MME_REQ_RESETS | GAUDI_MME_REQ_REARM |
                                                 GAUDI_MME_REQ_CUMULATIVE | GAUDI_MME_REQ_TPC_FANOUT |
                                                 GAUDI_MME_REQ_CAST_CHAIN | GAUDI_MME_REQ_CAST_SHARED;
// h1419 fix: the record flags that change the set or target of the armed
// monitor entries (the h1412 chain monitor +3, the h1417 shared-cast target,
// the cast/MME monitors and the fan-out destination banks). A grouped pass's
// cached monitor bank is reusable only when this topology and the TPC
// destination list both match; a mismatch must re-run the one-time arming
// program (config / payload address / data / initial arm for every entry).
constexpr uint32_t GAUDI_MME_REQ_MONITOR_TOPOLOGY_MASK =
    GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR | GAUDI_MME_REQ_TPC_FANOUT |
    GAUDI_MME_REQ_CAST_CHAIN | GAUDI_MME_REQ_CAST_SHARED;

constexpr uint32_t gaudi_mme_mon_sig(uint32_t mme_req) {
    return mme_req & GAUDI_MME_REQ_MONITOR_TOPOLOGY_MASK;
}

constexpr uint32_t gaudi_mme_fanout_mon_base(uint32_t g) { return 1312u + 4u * g; }
constexpr uint32_t gaudi_mme_fanout_max_tpc    = 24u;  // enabled TPC indices 0..23
constexpr uint32_t gaudi_mme_fanout_group      = 4u;   // max writes per monitor (wr_num 2 bits)
constexpr uint32_t gaudi_mme_fanout_max_groups = gaudi_mme_fanout_max_tpc / gaudi_mme_fanout_group;  // 6

// h1410/h1464 H2: a grouped multi-program pass gives each record two 28-id
// monitor banks (key = ri * 2 + slot) starting at 1344. The per-dcore monitor
// id space holds 2048 ids (sm_objs::MONITORS_PER_SM); 12 records use keys
// 0..23 (highest id 2015), and a 13th record reaches key 25 (id 2071 > 2047).
constexpr uint32_t GAUDI_MME_MONITORS_PER_DCORE    = 2048u;
constexpr uint32_t GAUDI_MME_GROUPED_MON_BANK_BASE = 1344u;
constexpr uint32_t GAUDI_MME_GROUPED_MON_BANK_IDS  = 28u;
constexpr uint32_t gaudi_mme_grouped_mon_base(uint32_t key) {
    return GAUDI_MME_GROUPED_MON_BANK_BASE + key * GAUDI_MME_GROUPED_MON_BANK_IDS;
}
constexpr uint32_t gaudi_mme_grouped_max_mon_id(uint32_t records) {
    return records == 0u ? 0u :
                              gaudi_mme_grouped_mon_base((records - 1u) * 2u + 1u) +
                                  (GAUDI_MME_GROUPED_MON_BANK_IDS - 1u);
}

// h1463 P7: the TPC destination list a monitor bank was armed for, in the order the
// monitor builder walks it (bank id base + d <-> destination d). Fixed size: the record
// validation refuses more than gaudi_mme_fanout_max_tpc destinations. The compare is the
// ordered one the vector form gave: a reordered list is a different bank.
struct gaudi_mme_tpc_list {
    std::array<uint8_t, gaudi_mme_fanout_max_tpc> tpcs{};
    uint8_t                                      n = 0;
};

inline gaudi_mme_tpc_list gaudi_mme_tpc_list_of(const std::vector<uint8_t> & tpcs) {
    gaudi_mme_tpc_list l;
    for (uint8_t t : tpcs) {
        if (l.n < gaudi_mme_fanout_max_tpc) {
            l.tpcs[l.n++] = t;
        }
    }
    return l;
}

// The bank a record reuses is the one armed for the same destination list, in the same
// order, and the same monitor topology.
inline bool gaudi_mme_bank_matches(bool armed, const gaudi_mme_tpc_list & bank_tpcs, uint32_t bank_sig,
                                   const gaudi_mme_tpc_list & tpcs, uint32_t sig) {
    return armed && bank_tpcs.n == tpcs.n && bank_sig == sig &&
           std::memcmp(bank_tpcs.tpcs.data(), tpcs.tpcs.data(), tpcs.n) == 0;
}
// CP_FENCE3_RDATA[4] of TPC tpc_index's QMAN: the register a TPC descriptor's
// packet_fence{id 3} compares and the monitor payload writes. TPC0 is
// 0x1000007ffc00a2dc (the shipped single-part widen's payload); each dcore is
// 0x200000 apart and each TPC within a dcore 0x10000.
constexpr uint64_t gaudi_mme_tpc_fence3_addr(uint32_t tpc_index) {
    return 0x1000007ffc00a2dcull + (uint64_t) (tpc_index / 6u) * 0x200000ull +
           (uint64_t) (tpc_index % 6u) * 0x10000ull;
}
// h1412: the same TPC queue's fence-2 register (CP_FENCE2_RDATA_4); the
// packet_fence id and RDATA register stride is 0x14 (fence 0..3, 5 RDATA
// slots each). The cast chain uses fence 2 while the MME -> epilogue widen
// keeps fence 3, so their credits never share a counter.
constexpr uint64_t gaudi_mme_tpc_fence2_addr(uint32_t tpc_index) {
    return gaudi_mme_tpc_fence3_addr(tpc_index) - 0x14ull;
}
// h1412: does fan-out group `g` (destinations 4g .. 4g+cnt-1) match the
// destination geometry the monitors were last configured with? Each
// destination's payload address is that TPC's fence register, so both the
// count and the destination TPC identity matter: a rotated single-record MoE
// chunk has count 1 on every pass but a different TPC each time, and a
// count-only check left the monitor writing a stale TPC's fence register.
inline bool mme_fanout_group_matches(const std::vector<uint8_t> & armed_tpcs,
                                     const std::vector<uint8_t> & tpcs, uint32_t g) {
    const uint32_t d = g * gaudi_mme_fanout_group;
    if (d >= tpcs.size()) {
        return false;
    }
    const uint32_t cnt =
        (uint32_t) tpcs.size() - d < gaudi_mme_fanout_group ? (uint32_t) tpcs.size() - d : gaudi_mme_fanout_group;
    if (armed_tpcs.size() < (size_t) d + cnt) {
        return false;
    }
    for (uint32_t p = 0; p < cnt; p++) {
        if (armed_tpcs[d + p] != tpcs[d + p]) {
            return false;
        }
    }
    return true;
}

// h1391 Item 1 fallback: a strip-per-pass route. One MME strip per pass: after
// each strip's (cast -> MME -> widen -> trim) the claim flushes the pass, so
// every pass carries K=1 (the proven chain) and the next strip starts a fresh
// program. Boundary cost plan (h1342 measured a pass boundary at 1.4-4.9 us,
// NOT one merged-dispatch H ~ 9.95 us): a 17408-row weight is 4 x 4096 + 1024
// = 5 strips = 4 boundaries between strips, i.e. 5.6-19.6 us per op. Against
// the serial strip cost (dequant 219.0 us + MME pass 168.5 us @16 tokens =
// 387.5 us; 2302.1 us @512) that is +1.4..5.1 % at n=16 and < 1 % at n=512.
// The strip cap sits with the caller; this helper is the named flush between
// strips so the fallback cannot silently reuse K>1.
inline int gaudi_launcher_strip_per_pass_flush(launcher & l) { return l.flush_pass(); }

// ---------------------------------------------------------------------------
// h224 / D12 — the variadic launch core
//
// A descriptor is a fixed array whose positions are known at compile time, so
// an operand pack expands to the same straight-line stores the hand-written
// dispatch emits. The direction lives in the tag *type*, which makes the
// n_inputs/n_outputs split a compile-time constant; escape hatches are operand
// types (bcast / raw / raw_va / hint), so a call site never forks on layout.
//
// The helper declarations below are implemented by the backend dispatcher
// (gaudi-ops.cpp, Section B) so this header stays free of ggml headers:
//   gaudi_desc_view(t, fd) == gaudi_tensor_view(t, fd)   (rank-trimmed, typed)
//   gaudi_desc_view_flat(t, fd) == gaudi_tensor_view_flat(t, fd)
//   gaudi_desc_addr(t, fd) == gaudi_tensor_addr(t, fd)   (raw device address)
//
// NOTE: this insertion point is already inside `namespace ggml::gaudi {`
// (opened at line 44, closed at 253), so the block opens no namespace.
// ---------------------------------------------------------------------------

gaudi_tensor_view gaudi_desc_view(const ggml_tensor * t, int fd);
gaudi_tensor_view gaudi_desc_view_flat(const ggml_tensor * t, int fd);
uint64_t          gaudi_desc_addr(const ggml_tensor * t, int fd);

// aggregate argument carriers: `{ rows, n_tok }`, `{ k, rows, 0, 0, 0 }`
struct dims_vec     { uint32_t d[GAUDI_MAX_DIMS] = {}; };
struct launch_space { uint32_t d[GAUDI_MAX_DIMS] = {}; };

// operand sources (what to write into one tensor slot). `trim_src` is named
// away from ggml_tensor::view_src on purpose (no shadowing confusion).
struct trim_src  { const ggml_tensor * t; };                        // trimmed, typed
struct flat_src  { const ggml_tensor * t; };                        // gaudi_tensor_view_flat
struct bcast_src { const ggml_tensor * t; uint32_t k; };            // { k, 0, 0, 0, 0 }
struct raw_src   { const ggml_tensor * t; dims_vec dims; dims_vec strides; };
struct va_src    { uint64_t va; dims_vec dims; uint32_t es; };      // launcher scratch

// direction tags. bcast()/raw() are input-only shorthands; raw_va() is a
// payload whose direction comes from the in()/out() wrapper around it.
template <typename V> struct in_operand  { V v; };
template <typename V> struct out_operand { V v; };
struct hint_operand { uint32_t parts; };
struct sync_operand { gaudi_sync_cfg cfg; };  // h234: slotless launcher records

// source -> gaudi_tensor_view. These are the ONLY places a descriptor record
// is formed, so in()/raw() byte-behaviour is auditable in one screen.
inline gaudi_tensor_view desc_emit(const trim_src & s, int fd) {
    return gaudi_desc_view(s.t, fd);  // gaudi_tensor_view(): trims trailing 1s
}
inline gaudi_tensor_view desc_emit(const flat_src & s, int fd) {
    return gaudi_desc_view_flat(s.t, fd);  // dims[0]=nelements, rest zeroed
}
inline gaudi_tensor_view desc_emit(const bcast_src & s, int fd) {
    gaudi_tensor_view v = {};
    v.device_addr  = gaudi_desc_addr(s.t, fd);
    v.dims[0]      = s.k;
    v.element_size = 4;
    return v;  // the hand-built { addr, { k, 0, 0, 0, 0 }, 4, {} } record
}
inline gaudi_tensor_view desc_emit(const raw_src & s, int fd) {
    gaudi_tensor_view v = {};
    v.device_addr  = gaudi_desc_addr(s.t, fd);
    v.element_size = 4;
    for (int i = 0; i < GAUDI_MAX_DIMS; i++) {
        v.dims[i]    = s.dims.d[i];
        v.strides[i] = s.strides.d[i];
    }
    return v;  // the hand-built { gaudi_tensor_addr(...), {dims}, 4, {} } record
}
inline gaudi_tensor_view desc_emit(const va_src & s, int fd) {
    (void) fd;
    gaudi_tensor_view v = {};
    v.device_addr  = s.va;
    v.element_size = s.es;
    for (int i = 0; i < GAUDI_MAX_DIMS; i++) {
        v.dims[i] = s.dims.d[i];
    }
    return v;  // the hand-built { va, {dims}, es, {} } scratch record
}

// tag factories
inline in_operand<trim_src>  in (const ggml_tensor * t) { return { { t } }; }
inline out_operand<trim_src> out(const ggml_tensor * t) { return { { t } }; }
inline flat_src              flat(const ggml_tensor * t) { return { t }; }
inline in_operand<flat_src>  in (flat_src v) { return { v }; }
inline out_operand<flat_src> out(flat_src v) { return { v }; }
inline in_operand<raw_src>   in (const ggml_tensor * t, dims_vec d) {
    return { { t, d, {} } };
}
inline in_operand<raw_src>   in (const ggml_tensor * t, dims_vec d, dims_vec s) {
    return { { t, d, s } };
}
inline out_operand<raw_src>  out(const ggml_tensor * t, dims_vec d) {
    return { { t, d, {} } };
}
inline out_operand<raw_src>  out(const ggml_tensor * t, dims_vec d, dims_vec s) {
    return { { t, d, s } };
}
inline in_operand<bcast_src> bcast(const ggml_tensor * t, uint32_t k) {
    return { { t, k } };
}
inline in_operand<raw_src>   raw(const ggml_tensor * t, dims_vec d) {
    return { { t, d, {} } };
}
inline in_operand<raw_src>   raw(const ggml_tensor * t, dims_vec d, dims_vec s) {
    return { { t, d, s } };
}
inline va_src raw_va(uint64_t va, dims_vec d, uint32_t es) { return { va, d, es }; }
inline in_operand<va_src>    in (va_src v) { return { v }; }
inline out_operand<va_src>   out(va_src v) { return { v }; }
inline hint_operand hint(uint32_t parts) { return { parts }; }
inline sync_operand sync(gaudi_sync_cfg c) { return { c }; }

// direction traits: the exact split the hand-written n_inputs/n_outputs uses
template <typename T> struct desc_is_in  : std::false_type {};
template <typename T> struct desc_is_out : std::false_type {};
template <typename T> struct desc_is_sync : std::false_type {};
template <typename V> struct desc_is_in <in_operand<V>>  : std::true_type {};
template <typename V> struct desc_is_out<out_operand<V>> : std::true_type {};
template <> struct desc_is_sync<sync_operand> : std::true_type {};

// one slot store per operand type; hint consumes no tensor slot
template <typename V>
inline void desc_store(gaudi_launch_desc & d, uint32_t & slot, const in_operand<V> & o, int fd) {
    d.tensors[slot++] = desc_emit(o.v, fd);
}
template <typename V>
inline void desc_store(gaudi_launch_desc & d, uint32_t & slot, const out_operand<V> & o, int fd) {
    d.tensors[slot++] = desc_emit(o.v, fd);
}
inline void desc_store(gaudi_launch_desc &, uint32_t &, const hint_operand &, int) {}
// h234: consumes no slot; n_inputs/n_outputs/desc_hint ignore it by tag type
inline void desc_store(gaudi_launch_desc & d, uint32_t &, const sync_operand & s, int) { d.sync = s.cfg; }

inline uint32_t desc_hint(const hint_operand & h) { return h.parts; }
template <typename T> inline uint32_t desc_hint(const T &) { return 0; }

// gaudi_build(): the primitive. Slot i is assigned in pack order (comma-fold
// is left-to-right); n_inputs/n_outputs are constant folds over the tag types.
template <typename... Ts>
gaudi_launch_desc gaudi_build(launcher & l, const char * kernel, launch_space space,
                              const Ts & ... ops) {
    // pack bound. A hint consumes no tensor slot, so a 12-tensor + hint pack
    // is the one case this strict assert rejects; no site has it today.
    static_assert(sizeof...(Ts) <= GAUDI_MAX_TENSORS,
                  "gaudi_build: operand pack exceeds GAUDI_MAX_TENSORS");
    static_assert((((desc_is_in<Ts>::value || desc_is_out<Ts>::value) ? 1 : 0) + ... + 0)
                      <= GAUDI_MAX_TENSORS,
                  "gaudi_build: tensor operand count exceeds GAUDI_MAX_TENSORS");
    static_assert(((desc_is_sync<Ts>::value ? 1 : 0) + ... + 0) <= 1,
                  "gaudi_build: at most one sync tag");

    const uint32_t n_inputs  = (uint32_t) ((desc_is_in<Ts>::value  ? 1u : 0u) + ... + 0u);
    const uint32_t n_outputs = (uint32_t) ((desc_is_out<Ts>::value ? 1u : 0u) + ... + 0u);

    gaudi_launch_desc d = {};
    d.kernel_name = kernel;
    for (int i = 0; i < GAUDI_MAX_DIMS; i++) {
        d.index_space[i] = space.d[i];
    }
    const int fd = l.device_fd();          // the call site no longer reads it
    uint32_t  slot = 0;
    (desc_store(d, slot, ops, fd), ...);   // straight-line stores, pack order
    d.n_inputs   = n_inputs;
    d.n_outputs  = n_outputs;
    d.parts_hint = (desc_hint(ops) + ... + 0u);
    return d;
}

// the convenience the per-op wrappers use when nothing holds the descriptor
template <typename... Ts>
bool gaudi_launch(launcher & l, const char * kernel, launch_space space, const Ts & ... ops) {
    return l.launch(gaudi_build(l, kernel, space, ops...)) == 0;
}

// S20: the buffer vtable carries no backend pointer (set_tensor/get_tensor are
// static methods over an opaque buffer context), so a host access to a device
// or host-buft range asks the registry which launchers have work in flight.
// Copies between splits are the one host operation that can race a deferred
// pass; everything else the host does between graphs is CPU-only.
//
// Single-threaded by construction: launches, drains and the copies between them
// all come from the calling thread (the ggml scheduler's), and the backend opens
// one device per process.
inline std::vector<launcher *> & launcher_registry() {
    static std::vector<launcher *> registry;
    return registry;
}

inline void launcher_register(launcher * l) {
    if (l == nullptr) {
        return;
    }
    auto & r = launcher_registry();
    if (std::find(r.begin(), r.end(), l) == r.end()) {
        r.push_back(l);
    }
}

inline void launcher_unregister(launcher * l) {
    auto & r = launcher_registry();
    r.erase(std::remove(r.begin(), r.end(), l), r.end());
}

// Drain every registered launcher whose in-flight pass touches the range.
// Returns the number of drains performed (0 = nothing was at risk).
inline size_t launcher_drain_for_range(uint64_t addr, uint64_t bytes) {
    size_t drained = 0;
    for (launcher * l : launcher_registry()) {
        if (l->inflight_touches(addr, bytes)) {
            l->synchronize();
            drained++;
        }
    }
    return drained;
}

enum class launch_mode {
    MOCK,
    IMPERATIVE,
    GRAPH,
    HLTHUNK,
    BRIDGE,
    AUTO,
};

// Create the launcher selected by $GGML_GAUDI_LAUNCH (design-notes §8).
// AUTO resolves the env var ("mock" | "hlthunk"); HLTHUNK builds the real
// loader (H3 A6) and falls back to the mock when no usable device exists.
// The caller owns the returned launcher.
// `fd` (optional): the device fd the backend already owns. The driver allows a
// single hlthunk_open per device per process, so the launcher must share it
// via gaudi_session_for_fd instead of opening its own (two-opens test: fd1 ok,
// fd2 = -1 on this driver). -1 keeps the standalone behaviour (tests, rungs).
launcher * create_launcher(launch_mode mode = launch_mode::AUTO, int fd = -1);

// real hlthunk loader impl (gaudi-launch-hlthunk.cpp, GNU/Clang only) —
// opens its own device fd + session, uploads kernel ELFs, submits the §6.4
// launch CB per op. Returns nullptr when no usable device: callers fall back
// to the mock launcher.
launcher * create_hlthunk_launcher(int fd = -1);

// h292: carry one prebuilt CB to the engine group that owns `qid` through the
// scal ccb-ring transport (implemented in gaudi-scal-stream.cpp, next to
// gaudi_dispatch_ecb). The qid is mapped to its engine ARC and group, which
// must agree with raw.engine_group; recipe_base = cb_dev_va - offset. Returns
// false — before any submission — when the qid is not a TPC/MME launch queue,
// the group disagrees, or the transport is not available. This is the same
// entry the launcher's launch() takes for a descriptor carrying `raw`.
bool gaudi_dispatch_ecb_raw(int fd, const gaudi_raw_dispatch & raw);

}  // namespace ggml::gaudi
