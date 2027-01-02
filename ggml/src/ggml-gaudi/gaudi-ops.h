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

// gaudi-ops.h — ggml op → launcher descriptor dispatch. H1: ADD (f32), the
// first rung of the ladder; MUL_MAT GEMV and friends follow with real kernels.

#pragma once

#include "gaudi-launch.h"
#include "gaudi-quant-cache.h"
#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ggml::gaudi {

// h1256: the GGML_GAUDI_* knob registry. Every knob getter in gaudi-ops.cpp,
// gaudi-launch-hlthunk.cpp and ggml-gaudi.cpp resolves through knob_getenv(),
// which records (name, value) the first time it is read; knob_emit() prints
// them as ONE `[gaudi-knobs] …` line and is idempotent. Unlike a GGML_LOG_INFO
// line the fprintf survives a run without `-v`, and it is emitted once, off the
// per-token path, so it cannot interleave with generated text.
const char * knob_getenv(const char * name);
void         knob_emit();

// The follow rule for GGML_GAUDI_SCAL_OPERANDS and GGML_GAUDI_SCAL_COPY: unset
// or empty is ON (the scal path is the default); exactly "0" is OFF; any other
// value is ON. A string compare, not env_on, whose "0" arm is ON.
//
// INIT TIME ONLY: the readers call it while their own knob table or object is
// constructed (scal_operands::open, session_knobs' load). No per-pass or
// per-launch path may reach the environment through it.
inline bool scal_knob_follows_pass(const char * name) {
    const char * v = knob_getenv(name);
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return !(v[0] == '0' && v[1] == '\0');
}

// h1357: GGML_GAUDI_MME_DT is a three-state seam selector, not an on/off knob.
//   auto_ — unset or empty: follow the weight's type (BF16 -> bf16 seam,
//           F16 -> fp16 seam). This is the DEFAULT.
//   bf16  — the literal "bf16": the bf16 seam only.
//   fp16  — any other non-empty value: the fp16 seam only (the pre-flip
//           meaning, so an explicitly-set knob parses exactly as before).
// Both knob classes (ops_knobs for the claim, backend_knobs for supports_op)
// read this selector once in their constructor.
enum class mme_dt_t : uint8_t { auto_, fp16, bf16 };

// The claim's seam choice from the selector and the weight's type: an explicit
// selector pins the dtype; auto_ follows the weight. (The claim separately
// refuses a weight whose type does not match the resulting seam, which is what
// makes an explicit bf16 refuse an F16 weight and vice versa.)
inline bool mme_seam_is_bf16(mme_dt_t dt, ggml_type weight_type) {
    return dt == mme_dt_t::bf16 || (dt == mme_dt_t::auto_ && weight_type == GGML_TYPE_BF16);
}

// D10/D17: the weight-repack planes.
//
// A repack is one or more device sub-allocations for a single weight tensor
// (Q8_0 needs w_q and w_d). `src` is the tensor's device VA at copy time, so a
// rewritten tensor is detected and its stale planes dropped. Entries that came
// from the bump arena (`arena == true`) are never unmapped individually — the
// arena owns them until the arena is released.
struct repack_alloc {
    uint64_t handle = 0;
    uint64_t va     = 0;
    uint64_t size   = 0;      // chunk size (arena chunks only)
    bool     arena  = false;  // sub-allocated; never unmapped individually
    // h738: when an arena *chunk* came from scal's global_hbm pool, this is the
    // opaque scal buffer handle (handle stays 0); the sub-allocations carved
    // from it copy it into nothing — only the chunk carries it, and
    // release_fd_arena frees it through scal. Null on the shipped (seam-off)
    // path, which unmaps/frees by handle exactly as before.
    void *   scal_buff = nullptr;
};

struct repack_entry {
    int                       fd = -1;
    uint64_t                  src = 0;  // the tensor's device VA when copied
    std::vector<repack_alloc> allocs;
};

// D17: the two repack planes for ONE weight tensor. One instance per tensor,
// created by the buffer's init_tensor and owned by the buffer impl's extras
// vector; tensor->extra points at it (ggml never frees or reads extra). The
// natural plane serves the >= 4-column prefill tile and the D4 gate/up pair;
// the block-128 plane serves the decode Q4_0 MUL_MAT (h266). `src` inside each
// entry is the stale check; `has_*` says which planes exist.
// h1458: the contiguous per-tensor natural-plane arena for the Q4_0 / Q8_0
// device-routed MoE decode path. `entry.allocs` = {w_q arena, w_d arena}, each
// n_as planes; slice e sits at e * plane bytes/elements. `src` is the whole
// tensor's device VA (the stale check, like the dense planes); the geometry is
// stored so a shape change invalidates the arena, and `type` so an arena built
// for one weight type can never serve the other. Built eagerly for every
// expert on the first expert repack of a slot-eligible tensor under the
// type's slot knob (gaudi_moe_expert_repack: GGML_GAUDI_MOE_SLOT_QUANT for
// Q4_0, GGML_GAUDI_MOE_SLOT_QUANT_Q8 for Q8_0; both default ON, exactly "0"
// off). The state lives beside the per-expert lazy entries and shares their
// release/invalidation path (gaudi_gemv_repack_forget /
// gaudi_repack_extra_clear).
struct moe_slot_quant_arena_state {
    repack_entry entry;
    bool         has  = false;
    ggml_type    type = GGML_TYPE_Q4_0;  // inert default once `has` is false
    uint32_t     k    = 0;
    uint32_t     n    = 0;
    uint32_t     n_as = 0;
    void         clear() {
        entry = repack_entry{};
        has   = false;
        type  = GGML_TYPE_Q4_0;
        k     = 0;
        n     = 0;
        n_as  = 0;
    }
};

struct gaudi_tensor_extra {
    repack_entry natural;
    repack_entry blk128;
    // h1363: the resident f16 copy of a Q4_0 weight (GGML_GAUDI_Q4_F16_COPY),
    // built at set_tensor from the host bytes that arrived. Same lifetime and
    // stale check as natural/blk128; `src` is the tensor's device VA.
    repack_entry f16copy;
    bool         has_natural = false;
    bool         has_blk128  = false;
    bool         has_f16copy = false;
    // h1364b: true when the resident copy is in the MME `ab` B sense
    // ([K][N] N-fastest, written by the TPC blk128 dequant kernel); false for
    // the host-built `abt` image ([N][K] K-contiguous). The claim picks the
    // descriptor sense from this flag, so the two builders cannot disagree.
    bool         f16copy_ab  = false;
    // h1403: the F8_E4M3 weight's OCP -> Gaudi2 fp8_143 plane (same byte size
    // as the weight, `abt` B sense) and its per-row scale factor vector. Built
    // at set_tensor under GGML_GAUDI_FP8; allocs[0] = plane, allocs[1] = the
    // f32 [N] row_mult vector (1.0 or 2.0 per rule A). h1409: allocs[2] = the
    // h1404 N-fastest 4-way row-interleaved TPC decode GEMV plane exists only
    // with the opt-in GGML_GAUDI_FP8_TPC_PLANE=1 (default: two allocations,
    // 1× weight bytes). Same lifetime/stale check as the other planes.
    repack_entry fp8plane;
    bool         has_fp8plane      = false;
    uint32_t     fp8_remapped_rows = 0;
    // h1407: geometry of the cached fp8 plane (n rows per expert slice, k
    // contraction, n_as expert slices). A 3-D plane built for an m_v view
    // stores the op view's geometry (not plane_spec_of's), so the cache
    // accessor reads it from here; 0 means a dense 2-D entry derived from the
    // tensor metadata.
    uint32_t     fp8_plane_n    = 0;
    uint32_t     fp8_plane_k    = 0;
    uint32_t     fp8_plane_n_as = 0;
    // h1408: per-expert natural-plane repacks of a 3-D quantized expert weight
    // [K, N, n_expert] (one entry per active expert, stale-checked against the
    // slice VA as->data + e*as->nb[2]). Same lifetime/release rules as the
    // dense planes; resized lazily on first dispatch of an expert.
    struct moe_expert_entry {
        repack_entry natural;
        bool         has_natural = false;
    };
    std::vector<moe_expert_entry> moe_experts;
    // h1458: the Q4_0 / Q8_0 slot lane's contiguous per-tensor plane arena.
    moe_slot_quant_arena_state moe_slot_arena;
};

// Gaudi2 rounds EVERY hlthunk_device_memory_alloc up to the DRAM page size
// (768 MiB). Repacks sub-allocate from a bump arena instead: one 768 MiB chunk
// at a time, entries never individually unmapped, and the arena lives until the
// device is done with it (released when no context and no entry survives).
//
// D17: ONE arena per device object (the fd is opened once per device and is
// process-lifetime), replacing the old file-scope map<int, repack_arena>.
// live_contexts counts contexts bound to the device; live_entries counts
// surviving weight repack entries (natural + blk128) that point into it.
// h1335 Item 3: the placement cycle for a blk128 Q4_0 weight plane's start in
// scal's global_hbm pool (48 MiB period, 16 MiB phase). The pool's first free
// address on this card is 0 in the cycle, so the rule is also pool offset
// 16 MiB (mod 48 MiB).
inline constexpr uint64_t kRepackPlacePeriod = 48ull << 20;
inline constexpr uint64_t kRepackPlacePhase  = 16ull << 20;

struct repack_arena {
    std::vector<repack_alloc> chunks;
    uint64_t                  used          = 0;  // bytes used in the last chunk
    int                       live_contexts = 0;
    int                       live_entries  = 0;
    // h1335 Item 3: weight-plane placement (GGML_GAUDI_REPACK_PLACE). The flag
    // is read once in the device constructor; false on every other construction
    // path. placed_chunks / place_fallbacks are the evidence counters.
    bool                      place_weights   = false;
    uint64_t                  placed_chunks   = 0;
    uint64_t                  place_fallbacks = 0;
};

// D17: the device object owns the arena and the single lock that guards it
// (and the per-tensor entries, whose release mutates live_entries).
struct gaudi_arena {
    std::mutex   mu;
    repack_arena arena;
};

// D10: per-backend dispatch state. The backend context owns one instance and
// it dies with the context (`ggml_backend_gaudi_context` in ggml-gaudi.cpp);
// the descriptor builders take a reference instead of reaching a file-scope
// singleton. This is the first extraction of the §"Process-global state"
// inventory — the fd-keyed caches move here one at a time.
//
// Every device VA these caches hand out comes from the per-fd repack arena,
// whose chunks live until the fd closes, so destroying this struct only
// forgets the keys — it must not free device memory.
// h1355: the fused route's scratch slots. Two, alternating per fused launch
// in a graph, so the two same-size launches of one pass (the ffn gate and up,
// Kcur and Vcur) write different planes. A constant, not a knob.
static constexpr uint32_t kQ4FuseScratchSlots = 2;
// The slot tags start above every other scratch_slot user (1, 2, 4 and D6's
// tag), so a fused plane can never share a key with one of them.
static constexpr uint32_t kQ4FuseScratchSlotBase = 0x51;

// D6 / h1359 Item 0(b): the quantized-activation cache state machine lives in
// gaudi-quant-cache.h (quant_cache_entry, quant_cache_state, fuse_seen_t). A
// record is sound only while the activation snapshot, the buffer/range write
// history and the launcher scratch handout generations all still match; the
// owning context's gaudi_dispatch_state holds the state below.

// Hash functors for the pair/tuple keys of gaudi_dispatch_state: std::hash has
// no std::pair / std::tuple specialization, so mix the element hashes.
struct gaudi_pair_hash {
    template <typename A, typename B>
    size_t operator()(const std::pair<A, B> & p) const noexcept {
        uint64_t h = (uint64_t) std::hash<A>{}(p.first) * 0x9e3779b97f4a7c15ull;
        h ^= (uint64_t) std::hash<B>{}(p.second) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        return (size_t) h;
    }
};

struct gaudi_tuple_hash {
    template <typename... Ts>
    size_t operator()(const std::tuple<Ts...> & t) const noexcept {
        size_t h   = 0;
        auto   mix = [&h](const auto & v) {
            h = (size_t) (h ^ ((uint64_t) std::hash<std::decay_t<decltype(v)>>{}(v) + 0x9e3779b97f4a7c15ull +
                               ((uint64_t) h << 6) + ((uint64_t) h >> 2)));
        };
        std::apply([&mix](const auto &... xs) { (mix(xs), ...); }, t);
        return h;
    }
};

struct gaudi_dispatch_state {
    // scalar-f32 broadcast cache (inventory row: "scalar-f32 broadcast
    // cache"): RMS_NORM's eps, SCALE's factor and the attention scale are
    // 4-byte immutable operands; TPC kernels only see tensors, so each
    // distinct bit pattern is uploaded once per fd and reused. Still guarded
    // by g_repack_mu: the upload sub-allocates from the shared arena.
    std::unordered_map<int, std::unordered_map<uint32_t, uint64_t>> scalar_f32;

    // h272: the blk128 packed activation-plane cache, moved off file scope.
    // Key = (fd, plane bytes, activation tensor); value = the plane's arena
    // VA. The key is the graph-arena ggml_tensor pointer, which outlives any
    // context, so a file-scope map accumulated to its 4096-entry cap and an fd
    // could hand a new context a dead plane. Owning the map here ties both to
    // the context. The value is an arena sub-allocation: like scalar_f32, this
    // struct must NOT free device memory on destruction (see above); the
    // context teardown drops the keys and release_fd_arena frees the chunks.
    std::unordered_map<std::tuple<int, size_t, const struct ggml_tensor *>, uint64_t, gaudi_tuple_hash> blk128_act;

    // h272/D17: the four immutable-table caches (256-byte LUTs and RoPE
    // direction/table planes). They were function-local fd-keyed statics, i.e.
    // file-scope mutable state for device resources — the pattern D17 bars and
    // the fd-globals checker rejects. Each is a tiny 256-B (or few-K) upload,
    // so re-uploading per context is negligible; owning them here means they
    // die with the context and a released fd arena can never leave a stale VA
    // behind for a re-created context. All are arena VAs, so this struct still
    // must not free device memory.
    std::unordered_map<int, uint64_t>                              mxfp4_lut;
    std::unordered_map<int, uint64_t>                              iq4_xs_lut;
    std::unordered_map<int, uint64_t>                              rope_dirs;
    std::unordered_map<std::pair<int, uint64_t>, uint64_t, gaudi_pair_hash> rope_tabs;

    // h1479 L3: the decode conv-update weight plane. The loader's 512-token
    // SSM_CONV placement probe refuses the decode-only claim, so
    // blk.N.ssm_conv1d.weight is a CPU_Mapped host buffer; one device copy
    // (ggml {4, ch} layout, flat) is uploaded into the arena on first decode
    // use so the update kernel reads it from device memory instead of over
    // PCIe. Keyed by (fd, byte size, tensor data pointer) -> arena VA, like
    // the repack planes; an arena sub-allocation, so this struct must not
    // free device memory on destruction.
    std::unordered_map<std::tuple<int, size_t, uint64_t>, uint64_t, gaudi_tuple_hash> conv_weights;

    // h1479 L3: the decode conv-update f32 shuffle direction table (1536 B:
    // r1, r2, cA, cB, snA, snB; gaudi-conv-update-dirs.h). Content-constant,
    // uploaded once per fd into the arena; an arena sub-allocation, so this
    // struct must not free device memory on destruction.
    std::unordered_map<int, uint64_t> conv_dirs;
    std::unordered_map<int, uint64_t> conv_silu_dirs;

    // h1201: the scalar-fold constant plane. The l2-norm SCALE folds into the
    // RMS_NORM by handing the fused body a {K} all-equal-s weight; the content
    // is (K, bits(s)), so one value per distinct (K, s) is uploaded once per fd
    // (K=128, s=1/sqrt(128) in practice -> one 512-B slot, not per node). Keyed
    // by (fd, K, s_bits) -> arena VA. An arena sub-allocation like scalar_f32,
    // so this struct must not free device memory on destruction.
    std::unordered_map<std::tuple<int, uint32_t, uint32_t>, uint64_t, gaudi_tuple_hash> rms_scale_consts;

    // D17: the owning device's arena (arena + lock + per-device counters). The
    // context sets this once in its constructor from the device object; it is
    // a borrowed pointer — the device object outlives every context, and this
    // struct must not free device memory. Null in tests that build a bare
    // state (the repack paths then fall back).
    gaudi_arena * arena = nullptr;

    // h1353: the next node the graph loop will dispatch after the one in
    // flight (nullptr at the end of the graph). The fused quantizer + GEMV
    // route reads it to ask whether the bias hold would really pair this GEMV
    // with a following ADD before it takes the launch; nothing else reads it.
    const struct ggml_tensor * next_node = nullptr;

    // h1451 Stage B: the fused router chain context. graph_compute sets these
    // from its per-graph router_chain_plan (gaudi-router-chain.h) just before
    // dispatching the DIV node that absorbed SUM_ROWS -> CLAMP, and clears
    // them for every other node. Non-null only on a fused chain head: the DIV
    // dispatch then launches ggml_router_norm_f32_exact reading `weights` (the
    // SUM_ROWS source) with the CLAMP node's bounds in `clamp`'s op_params.
    // Both null on isolated DIV nodes and when the fused knob is off.
    const struct ggml_tensor * router_chain_weights = nullptr;
    const struct ggml_tensor * router_chain_clamp   = nullptr;

    // h1355: fused launches this graph has taken so far. It picks the fused
    // route's scratch slot, so two same-size fused launches of one pass (the
    // ffn gate and up, Kcur and Vcur) write different planes and the launcher
    // orders neither through the other. Reset at graph entry beside the D6 key.
    uint32_t fused_in_graph = 0;
    // h1458: the Q4_0 slot lane's two alternating activation scratch slots
    // (quantize -> slot GEMV pair). Per-graph like fused_in_graph, reset at
    // graph entry; the chosen slot is a function of node order only.
    uint32_t moe_slot_quant_in_graph = 0;

    // h1410: per-chunk TPC placement for a batched MUL_MAT_ID op's TPC routes.
    // moe_tpc_offset rotates the chunk's partitions onto a disjoint TPC subset;
    // moe_parts_cap caps its launches' partition count to that subset size.
    // Both 0 outside a rotated MoE chunk.
    uint32_t moe_tpc_offset     = 0;
    uint32_t moe_parts_cap      = 0;
    bool     moe_batch_scratch  = false;
    bool     moe_rotate_gemv_only = false;

    // D17/h1359: the D6 cache, moved off file scope to the owning context.
    // quant_cache_state owns the activation-snapshot entries, the epoch counter
    // and the fused-route trace record. The planes are borrowed from the
    // launcher's scratch() low half / the per-activation blk128 plane arena, so
    // this struct must not free device memory.
    quant_cache_state quant_cache;
};

// D6 invalidation hub (one per device, owned by the device impl). Backend
// contexts attach their dispatch state here; the Gaudi buffer vtables report
// writes/frees (set_tensor, memset_tensor, clear, free_buffer) to every
// attached context on that device. The lock guards only the state vector and
// the fan-out; each quant_cache_state has its own lock. This keeps the D6
// records invalidated by host/CPU split writes the backend never dispatches,
// including the test-backend-ops case that reuses tensor addresses.
class gaudi_dispatch_hub {
  public:
    void attach(gaudi_dispatch_state & state);
    void detach(gaudi_dispatch_state & state);
    // A tensor/range was written (set_tensor, memset_tensor, clear's range).
    void notify_write(const quant_write_event & ev);
    // A whole-buffer clear: erase records in/overlapping the buffer range.
    void notify_clear(const struct ggml_backend_buffer * buffer, uint64_t raw_begin, uint64_t raw_end,
                      uint64_t dev_begin, uint64_t dev_end);
    // A whole-buffer free: erase intersecting records, then clear every record
    // and bump the epoch (the freed range may be reused by a new allocation).
    void notify_free(const struct ggml_backend_buffer * buffer, uint64_t raw_begin, uint64_t raw_end,
                     uint64_t dev_begin, uint64_t dev_end);

  private:
    mutable std::mutex                 mu;
    std::vector<gaudi_dispatch_state *> states;
};

}  // namespace ggml::gaudi

// Build a launch descriptor for dst's op and enqueue it on the launcher.
// Returns false when the op is not implemented. `state` is the owning
// backend's dispatch state (see gaudi_dispatch_state above).
bool ggml_gaudi_compute_forward(ggml::gaudi::launcher & l, struct ggml_tensor * dst,
                                ggml::gaudi::gaudi_dispatch_state & state);

// K5 weight repack cache (gaudi-ops.cpp): the lanes=rows GEMV needs the
// weights N-fastest, so the first GEMV on a tensor allocates a transposed
// device copy. These drop it when the tensor is rewritten or its buffer dies.
// The Q8_0 repack shares the same cache and hooks. D17: the entries live on
// the tensor's `extra` (gaudi_tensor_extra); these take the owning device's
// arena so the entry count and the non-arena allocations are released under its
// lock.
void gaudi_gemv_repack_forget(ggml::gaudi::gaudi_arena & ar, const struct ggml_tensor * t);
// D17: free_buffer releases everything its buffer's extras own, then retries
// the arena release (the last model buffer is often freed after the context).
void gaudi_repack_extra_clear(ggml::gaudi::gaudi_arena & ar, ggml::gaudi::gaudi_tensor_extra & ex);

// h272/D17: release the per-device repack arena once the device is done with
// it. Under `ar.mu` this unmaps and frees every chunk and clears the arena, but
// only when no context is bound to the device (its state VAs are live but
// invisible to the arena) and no live weight repack entry survives. Returns
// true when the arena was released (or was already empty), false when a live
// context/entry deferred it — both are normal and silent; free_buffer retries
// after the last entry is dropped. The fd-keyed table caches (LUTs, rope
// tables) are context-scoped on gaudi_dispatch_state and die with the context,
// so they need no clearing here. The per-fd copy session in gaudi_session_for_fd
// is deliberately NOT dropped: the device fd is opened by the process-lifetime
// device impl and never closed, so it is not recycled, and the session holds
// only the copy CB / scheduler state — never an arena VA.
bool release_fd_arena(ggml::gaudi::gaudi_arena & ar, int fd);

// h272: bind/unbind a backend context to the device arena. Every context on a
// device shares the arena, so release_fd_arena refuses while live_contexts != 0.
// acquire runs at the end of the context constructor; release runs in free()
// before release_fd_arena.
void gaudi_context_acquire(ggml::gaudi::gaudi_arena & ar);
void gaudi_context_release(ggml::gaudi::gaudi_arena & ar);

// D6: the quantized-activation cache lifecycle (all on the owning context's
// dispatch state; D17 moved the cache off file scope).
//   gaudi_quant_cache_graph_entry: called at every backend graph_compute
//     entry. With GGML_GAUDI_D6_ACROSS_SPLITS off it drops every record and
//     bumps the epoch (the shipped per-graph reset). With the knob on it keeps
//     same-epoch records across the Gaudi splits of one decode token and drops
//     stale-epoch records; fuse_seen is reset per graph in both modes.
//   gaudi_quant_cache_clear: drop every record and bump the epoch (pass-cache
//     replay hit, token boundary, context teardown).
//   gaudi_quant_cache_invalidate: an op dispatched with `dst` as its output;
//     erase records anchored on that tensor's root or whose activation/plane
//     ranges overlap the written range (no-op when the cache is empty).
void gaudi_quant_cache_graph_entry(ggml::gaudi::gaudi_dispatch_state & state);
void gaudi_quant_cache_clear(ggml::gaudi::gaudi_dispatch_state & state);
void gaudi_quant_cache_invalidate(ggml::gaudi::gaudi_dispatch_state & state, const struct ggml_tensor * x);

// D4: gate and up as one GEMV launch. The up projection is held for exactly one
// dispatch; if the next node is the gate on the same activation, one launch
// writes both outputs. This launches any still-held op (a graph must never end
// with one held) and is a no-op when GGML_GAUDI_D4 is off.
bool gaudi_d4_flush(ggml::gaudi::launcher & l);

// h89: V+K as one GEMV launch. Same one-node hold as D4, reusing the shipped
// pair kernel; a no-op when GGML_GAUDI_D4_VK is off or nothing is held.
bool gaudi_vk_flush(ggml::gaudi::launcher & l);

// h36 item 1: the qwen3.5 delta-net block holds the tower's ops between the
// beta sigmoid and the state CPY, then fires one kernel. Flush ships any
// still-held tower at a graph boundary; enabled() is the claim gate (the block
// needs the unary/scale ops claimed, and the mock has neither).
bool gaudi_gdn_block_flush(ggml::gaudi::launcher & l);
bool gaudi_gdn_block_enabled();

// L10: is ANY one-node hold armed (D4, V+K, bias, GDN block)? The prepared-pass
// replay must refuse when one is: D4/VK/GDN have graph-end backstops, the h481
// bias hold does not -- it is only released lazily by the next non-pairing op --
// so a graph that ends with a held bias launch would have it pushed into a later
// pass than the replay skips past.
bool gaudi_holds_armed();

// h115/D16: the tail-predicated ADD body (own ELF, partial store on the last
// 64-lane group). Shipped as the default for a non-multiple-of-64 same-shape
// ADD; "GGML_GAUDI_ADD_TAIL=0" restores the dense body's `% 64` predicate.
bool gaudi_add_tail_enabled();

// h198: claim the prefill strict rank-1 broadcast ADD (alpha + ssm_dt.bias).
// "GGML_GAUDI_ADD_BCAST" is a STRICT A/B seam: unset and empty are ON, only the
// literal "0" selects the CPU A/B arm; any other value = claim. Default ON.
bool add_bcast_enabled();

// h1201: the scalar l2-norm SCALE fold lives inside gaudi-ops.cpp (the fold) and
// ggml-gaudi.cpp (the narrow supports_op claim, which reads the two knobs as
// local statics). gaudi-ops.cpp keeps rms_norm_scale_on / rms_norm_scale_s_on
// file-local (anonymous namespace), so they are deliberately NOT exported here —
// a global redeclaration would collide with the anonymous-namespace definitions.

namespace ggml::gaudi {
// create-or-get the N-fastest device copy of a GEMV weight (0 on failure).
// `ar` is the owning device's arena (the repack sub-allocates from it and the
// entry lives on the tensor's `extra` under its lock).
uint64_t gaudi_gemv_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w);

// create-or-get the Q8_0 pair the int8 GEMV reads: w_q (N*K int8, rows
// interleaved inside each 256-row block) and w_d (N*(K/32) fp16, natural row
// order). False on failure; the caller must not launch.
bool gaudi_q8_0_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                       uint64_t & w_d);

// host-side permutation, no device involved — the executable statement of the
// kernel's layout contract (q8_0-plan.md §3), unit-testable without a card.
// `src` is a row-contiguous Q8_0 tensor: n rows of K/32 34-byte blocks. The
// destination planes are n_pad rows wide (n_pad = ceil(n/256)*256, the row
// block the kernel processes); rows [n, n_pad) must be zero-filled by the
// caller and hold no weights.
void q8_0_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, int8_t * dst_q,
                      uint16_t * dst_d);

// create-or-get the Q4_0 pair the int8 GEMV reads. Same cache and row
// interleave as Q8_0; the weight plane is the packed nibble bytes, one byte
// per (row, 2 weights), copied verbatim from ggml's block (h4-next-plan N2).
bool gaudi_q4_0_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                       uint64_t & w_d);
// host-side Q4_0 permutation: `src` is row-contiguous Q4_0 (n rows of K/32
// 18-byte blocks {fp16 d; uint8_t qs[16]}). dst_q byte (b*16 + j)*n_pad +
// blk*256 + pos is a verbatim copy of that row's qs[j], which carries element
// k0+j in the LOW nibble and k0+j+16 in the HIGH nibble (ggml's
// dequantize_row_q4_0 order — not adjacent elements). dst_d is the usual
// N_pad x K/32 fp16 scale plane in natural row order.
void q4_0_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, uint8_t * dst_q,
                      uint16_t * dst_d);

// host-side Q4_0 permutation for the 128-row-block body (h223): 4 CONSECUTIVE
// k per chunk, [bi 0..3][cc 0..7][256 B] per (512-row item, 32-k block),
// position 2r = row (128*bi + r) byte 2cc, position 2r+1 = byte 2cc+1. Same
// byte volume as q4_0_repack_host. n_pad must be a 512-row multiple; rows
// [n, n_pad) are the caller's zero fill.
void q4_0_blk128_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, uint8_t * dst_q,
                             uint16_t * dst_d);

// h1408: host-side per-expert repack (no device). `src_base` is the 3-D
// expert weight's host bytes; expert e's [K, N] slice starts at
// src_base + e*expert_stride. Fills w_q/w_d(/w_m) with the same packed planes
// the dense 2-D repackers produce for that slice (the plane sizes come from
// ggml::gaudi::moe::expert_repack_spec_of); n_pad is the 256-row padded N.
// Returns false for a refused type/geometry.
bool moe_expert_repack_host(ggml_type type, const void * src_base, size_t expert_stride, uint32_t expert,
                            uint32_t k, uint32_t n, std::vector<uint8_t> & w_q,
                            std::vector<uint8_t> & w_d, std::vector<uint8_t> & w_m,
                            uint32_t & n_pad);

// h1408: create-or-get the natural-plane repack of expert `expert` of a 3-D
// quantized expert weight `as` [K, N, n_expert]. The entry lives on as->extra's
// per-expert vector, stale-checked against the slice VA (as->data +
// expert*as->nb[2]; honours m_v padding), and is copied into `out` (with
// `out->natural.src` = the slice VA) so a synthetic 2-D slice tensor carrying
// `extra = out` hits the dense quantized route's repack cache (natural_hit).
// Returns false on refusal or allocation/upload failure.
bool gaudi_moe_expert_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * as, uint32_t expert,
                             gaudi_tensor_extra * out);

// h1458: create-or-get the complete Q4_0 slot arena for a shape-qualified,
// device-resident expert weight `as` on the slot dispatch's first pass (no
// prefill required). Reuses the same arena cache/stale check as the host-grouped
// route's eager fill; returns false on refusal or any allocation/repack/upload
// failure so the caller falls back to the host-grouped route. Never reads ids.
bool gaudi_moe_slot_quant_arena_ensure(gaudi_arena & ar, int fd, const struct ggml_tensor * as);

// h275: the seam half of the decode blk128 predicate — real device, not a
// D4-held ffn half, and GGML_GAUDI_Q4_KERNEL naming gemv_q4_0_blk128shuf. The
// lazy dispatch adds its `n_tok == 1` term (q4_blk128_selected in
// gaudi-ops.cpp); graph entry uses this form because it has no token count.
bool q4_blk128_eligible(const struct ggml_tensor * dst, bool real_device);

// h275: build the blk128 weight planes at graph entry for every Q4_0 MUL_MAT
// with src[1]->ne[1] > 1 (llama-cli's warmup / prompt-eval graphs), so the
// one-time repack is not charged to the first decode token. Called on EVERY
// graph_compute — a once-per-process latch would miss the weights later splits
// carry — and the repack cache makes repeated walks free. The lazy path still
// decides dispatch; under the mock/stub real_device() is false and no plane is
// built.
void gaudi_q4_0_blk128_prewarm(ggml::gaudi::gaudi_arena & ar, launcher & l,
                               const struct ggml_cgraph * cgraph);

// create-or-get the Q6_K pair the int8 GEMV reads (D1). Same cache and row
// interleave as Q8_0; the packed plane is one byte per element holding the raw
// 6-bit code (the -32 zero point rides in the kernel's MAC) and the scale plane
// is fp16 per (row, 16-element sub-block), holding d * scales[s] (the
// super-block half times the int8 sub-scale). K must be a 256 multiple (QK_K).
bool gaudi_q6_k_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                       uint64_t & w_d);

// host-side Q6_K decode + permutation: `src` is row-contiguous Q6_K (n rows of
// K/256 210-byte super-blocks); dst_q byte (b*256 + kk)*n_pad + blk*256 + pos
// holds the 6-bit code, dst_d element (b*16 + s)*n_pad + row the sub-block's
// d * scale.
void q6_k_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, int8_t * dst_q,
                      uint16_t * dst_d);

// create-or-get the MXFP4 pair the int8 GEMV reads. Same cache and row
// interleave as Q4_0 (the packed nibbles copy verbatim: low = element k0+j,
// high = k0+j+16), but the per-block scale plane is f32 and holds
// 2^(e-128) = ggml's E8M0-to-f32-half (catalogue K19: E2M1 values doubled are
// the small integers {-12..12}, so the int8 MAC serves the whole 32-block).
bool gaudi_mxfp4_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                        uint64_t & w_d);

// create-or-get the Q4_K triple the int8 GEMV reads (D1). Three planes: the
// packed nibble bytes (Q4_0's layout, re-paired to (j, j+16) inside a 32-element
// sub-block), fp16 `d * sc6` per (row, sub-block) and fp16 `dmin * m6` per
// (row, sub-block). Q4_K is affine with a per-sub-block minimum, so the kernel
// needs both scales and a per-block activation sum. K must be a 256 multiple.
bool gaudi_q4_k_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                       uint64_t & w_d, uint64_t & w_m);

// host-side Q4_K decode + permutation: `src` is row-contiguous Q4_K (n rows of
// K/256 144-byte super-blocks {fp16 d; fp16 dmin; uint8_t scales[12];
// uint8_t qs[128]}). dst_q byte (s*16 + j)*n_pad + blk*256 + pos holds elements
// 32s+j (low nibble) and 32s+j+16 (high); dst_d / dst_m element
// (b*8 + s)*n_pad + row hold d*sc6 and dmin*m6 for that sub-block.
void q4_k_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, uint8_t * dst_q,
                      uint16_t * dst_d, uint16_t * dst_m);

// the 256-byte E2M1 decode table (16 entries replicated 16x) the kernel gathers
// through v_i8_shuffle_b; uploaded once per context/fd, 0 on failure
uint64_t gaudi_mxfp4_lut(ggml::gaudi::gaudi_dispatch_state & state, int fd);

// host-side MXFP4 permutation: `src` is row-contiguous MXFP4 (n rows of K/32
// 17-byte blocks {uint8_t e; uint8_t qs[16]}); dst_q is byte-for-byte the Q4_0
// plane, dst_d is the usual N_pad x K/32 plane but f32.
void mxfp4_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, uint8_t * dst_q,
                       float * dst_d);

// create-or-get the Q5_K triple the int8 GEMV reads (K37). Q4_K's affine split
// (`d*sc*q - dmin*m`, same 12-byte 6-bit scale/min packing) with 5-bit codes in
// a one-byte-per-element plane: the 5th bit is folded into the byte, so the
// kernel does no unpack. Planes: w_q (N_pad*K bytes, x2-interleaved), fp16
// `d*sc6` and fp16 `dmin*m6` per (row, 32-element sub-block). K must be a 256
// multiple.
bool gaudi_q5_k_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                       uint64_t & w_d, uint64_t & w_m);

// host-side Q5_K decode + permutation: `src` is row-contiguous Q5_K (n rows of
// K/256 176-byte super-blocks {fp16 d; fp16 dmin; uint8_t scales[12];
// uint8_t qh[32]; uint8_t qs[128]}). dst_q byte (b*256 + 32s + m)*n_pad +
// blk*256 + pos holds the 5-bit code (nibble | qh bit << 4); dst_d / dst_m are
// the Q4_K planes.
void q5_k_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, uint8_t * dst_q,
                      uint16_t * dst_d, uint16_t * dst_m);

// create-or-get the IQ4_XS pair (K38): the Q4_0 nibble plane verbatim plus a
// f32 scale plane holding the *signed* d*(ls-32) per (row, 32-element block).
// The values come from kvalues_iq4nl, gathered through the shared LUT path.
bool gaudi_iq4_xs_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                         uint64_t & w_d);

// host-side IQ4_XS decode + permutation: `src` is row-contiguous IQ4_XS (n rows
// of K/256 136-byte super-blocks {fp16 d; uint16_t scales_h; uint8_t
// scales_l[4]; uint8_t qs[128]}); dst_q is byte-for-byte the Q4_0 plane, dst_d
// is the N_pad x K/32 plane but f32 and signed.
void iq4_xs_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, uint8_t * dst_q,
                        float * dst_d);

// the 256-byte kvalues_iq4nl table (16 signed entries replicated 16x) the IQ4_XS
// kernel gathers; uploaded once per context/fd, 0 on failure
uint64_t gaudi_iq4_xs_lut(ggml::gaudi::gaudi_dispatch_state & state, int fd);

// a 4-byte immutable scalar on the device (RMS_NORM's eps): uploaded once per
// distinct bit pattern and cached in the fd's arena, because TPC kernels only
// see tensors and the launcher has no scalar-parameter form. `state` is the
// owning backend's dispatch state (gaudi_dispatch_state above).
uint64_t gaudi_scalar_f32(ggml::gaudi::gaudi_dispatch_state & state, int fd, float v);

// h272/D17: arena diagnostics for the recreate driver. Registered by the
// backend registry as proc addresses ("ggml_backend_gaudi_arena_stats",
// "ggml_backend_gaudi_arena_chunks", "ggml_backend_gaudi_arena_contexts").
// The implementations live in ggml-gaudi.cpp next to the device registry (they
// walk the device objects, each of which owns its arena).
//
// test-only: allocate one 256-B table in the device's arena through a throwaway
// dispatch state, so the recreate driver can exercise release_fd_arena without a
// model.
uint64_t gaudi_arena_touch(ggml::gaudi::gaudi_arena & ar, int fd);

// h1452: the graph loop's skip predicate, shared by ggml-gaudi.cpp and the
// op-count cut's tail-merge lookahead so both agree on which nodes launch.
inline bool gaudi_graph_node_skipped(const struct ggml_tensor * t) {
    return t == nullptr || ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE ||
           (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0;
}

// h1452: what the tail-merge node classifier needs to know about the current
// dispatch state. Filled from the launcher/state by gaudi_burst_lookahead_env
// in production; burst_lookahead tests construct it directly.
struct burst_lookahead_env {
    bool holds_armed        = false;  // any one-node / delta-tower hold armed
    bool real_device        = false;  // launcher is a real device
    bool fd_ok              = false;  // launcher has a device fd
    bool mme_in_pass_ready  = false;  // the MME claim will flush before its launches
    bool moe_batch_active   = false;  // a host-grouped MoE op owns the pass
};

// h1452: the production environment for the tail-merge lookahead.
burst_lookahead_env gaudi_burst_lookahead_env(ggml::gaudi::launcher & l);

// h1452: classify one graph node for the op-count cut's tail-merge lookahead.
// Conservative: a node is plain_one only when its dispatch certainly issues
// exactly one launch and arms no hold; it is boundary only when it certainly
// flushes the open pass before its own launches (the merged MME seam claim).
burst_node_kind gaudi_burst_node_kind(const struct ggml_tensor * node, const burst_lookahead_env & env);

// h1452: the lookahead from node i over the graph's node list (no allocation;
// returns an uncertain count for graphs above kOpCutSmallGraphMax, where the
// decode op-count cut never fires).
burst_lookahead gaudi_cut_tail_lookahead(const struct ggml_tensor * const * nodes, int n_nodes, int i,
                                         const burst_lookahead_env & env);
}  // namespace ggml::gaudi

// h1392: the Q4_0 multi-token KxN on-the-fly strip claim (GGML_GAUDI_Q4_KXN,
// default AUTO: strips from n_tok >= 128; GGML_GAUDI_Q4_KXN_STRIP_ROWS picks
// the width, default one full-M strip; "half" selects the h1400 two-equal
// strip K=2 cumulative-SOB pair pass). A sibling of the static
// mme_mul_mat_claim, tried before it in gaudi_compute_mul_mat when the knob is
// on. Every guard refuses before any side effect, leaving the op to fall
// through to the copy or TPC path.
// Defined in gaudi-ops.cpp; declared here so the host guard/ordering test
// (tests/test-gaudi-kxn-strip.cpp) drives the production seam.
bool mme_mul_mat_kxn_claim(ggml::gaudi::launcher & l,
                           const struct ggml_tensor * w,
                           struct ggml_tensor * dst,
                           uint32_t n,
                           uint32_t k,
                           uint32_t n_tok);

// h1472: the Q8_0 KxN strip sibling (GGML_GAUDI_Q8_KXN, default AUTO: strips
// only when n_tok >= 8; exact "0" is off; any other value forces all
// n_tok > 1). Reads the same natural plane as the Q8 GEMV through
// gaudi_q8_0_repack, so it needs the dispatch state's arena. Every guard
// refuses before any side effect; a refusal falls through to the TPC Q8 path.
bool mme_mul_mat_q8_kxn_claim(ggml::gaudi::launcher & l,
                              ggml::gaudi::gaudi_dispatch_state & state,
                              const struct ggml_tensor * w,
                              struct ggml_tensor * dst,
                              uint32_t n,
                              uint32_t k,
                              uint32_t n_tok);

// h1403: the native FP8 E4M3 MUL_MAT claim (GGML_GAUDI_FP8, default ON since
// h1411; GGML_GAUDI_FP8=0 opts out):
// activation quant (static input scale or dynamic amax/240) -> MME fp8_143
// with C bf16 -> scaled epilogue store. Declared here so the host test drives
// the production seam's refusals without a card.
bool mme_mul_mat_fp8_claim(ggml::gaudi::launcher & l,
                           const struct ggml_tensor * w,
                           struct ggml_tensor * dst,
                           uint32_t n,
                           uint32_t k,
                           uint32_t n_tok);
