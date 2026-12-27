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

// gaudi-moe-slot-gate.h — h1450 route C: the ONE predicate that decides whether
// a MUL_MAT_ID node takes the static-slot device-routed TPC path (the fused
// moe_f8_slot_gemv_kc launch at n_tok == 1, no host read of the ids).
//
// Two callers share it, so the dispatch and the prepared-pass cache fold can
// never disagree on which nodes are content-independent:
//   - gaudi_compute_mul_mat_id (gaudi-ops.cpp) dispatches the slot path;
//   - gaudi_pass_node_content_dependent (gaudi-pass-fold.h) keeps a graph of
//     qualifying nodes storable/replayable and refuses every other MUL_MAT_ID
//     with pass_cache_refused_moe_ids.
//
// It reads no environment: the knob is a backend_knobs member (read once in
// its constructor). Header-only, C++ standard library only.
//
// The slot path admits:
//   - GGML_GAUDI_MOE_SLOT_TPC on (backend_knobs, not_zero: default ON, "0" off);
//   - weight F8_E4M3, 3-D [K, N, n_as] with n_as > 1, dense rows,
//     N % 256 == 0 (the kernel's 256-row blocks are the padded TPC rows);
//   - n_tok == 1 (b->ne[2] == 1), b dense F32 [K, b_rows, 1];
//   - the weight scale in a form the kernel addresses without host staging
//     (per-channel-expert with nb0 == 4, per-expert or scalar; sa_stage false),
//     and the input scale absent (dynamic per-column scale) or scalar (the
//     kernel's x_scale ABI has no per-expert lookup);
//   - an F32 dense dst [N, n_used, 1], I32 ids [n_used, 1] on whole-int32
//     strides, F32/DST shapes matching and no F32/BF16 src precision hint
//     (the h1403 F8 rule);
//   - the existing MME expert plane and its row_mult vector present for the
//     weight tensor (what every F8 tensor already carries). The K-contiguous
//     fused kernel reads the MME plane directly; no second N-fastest TPC
//     plane is required (or built for this knob).
// Prefill and every other shape fall off the predicate and keep the shipped
// host-grouped route.

#pragma once

#include "gaudi-backend-knobs.h"
#include "gaudi-fp8.h"
#include "gaudi-moe-id.h"
#include "gaudi-moe-slot-quant.h"
#include "gaudi-ops.h"

#include "../ggml-impl.h"  // ggml_get_src_scale, ggml_prec_get_src

#include <cstdint>

struct ggml_tensor;

namespace ggml::gaudi {

// The weight-tensor form the slot path can read: F8_E4M3 expert weights
// [K, N, n_as] with n_as > 1 (a 2-D dense weight has ne[2] == 1 and stays on
// the shipped route), dense rows, N a 256 multiple (the kernel's row tiling).
// Placement (device buffer, extra entry) is checked separately.
inline bool moe_slot_tpc_weight_form(const ggml_tensor * w) {
    if (w == nullptr || w->type != GGML_TYPE_F8_E4M3 || w->ne[3] != 1) {
        return false;
    }
    if (w->ne[0] <= 0 || w->ne[1] <= 0 || w->ne[2] <= 1) {
        return false;
    }
    if ((w->ne[1] % 256) != 0) {
        return false;
    }
    if (w->nb[0] != 1 || w->nb[1] != static_cast<size_t>(w->ne[0])) {
        return false;
    }
    return w->nb[2] >= static_cast<size_t>(w->ne[1]) * static_cast<size_t>(w->ne[0]);
}

// The MME expert plane and its row_mult vector present on w, with the geometry
// the op reads. Mirrors fp8_plane_cached's stale check (entry src == w->data)
// and checks the two allocations every F8 tensor carries: allocs[0] the MME
// [n_as][N][K] plane (K contiguous per row) and allocs[1] the f32 row_mult.
// The optional third allocation (the h1404 N-fastest TPC image) is not read.
inline bool moe_slot_mme_plane_present(const ggml_tensor * w) {
    if (w == nullptr || w->data == nullptr) {
        return false;
    }
    const gaudi_tensor_extra * ex = static_cast<const gaudi_tensor_extra *>(w->extra);
    if (ex == nullptr || !ex->has_fp8plane ||
        ex->fp8plane.src != static_cast<uint64_t>(reinterpret_cast<uintptr_t>(w->data))) {
        return false;
    }
    if (ex->fp8plane.allocs.size() < 2 || ex->fp8plane.allocs[0].va == 0 ||
        ex->fp8plane.allocs[1].va == 0) {
        return false;
    }
    const uint32_t n  = ex->fp8_plane_n != 0 ? ex->fp8_plane_n : static_cast<uint32_t>(w->ne[1]);
    const uint32_t k  = ex->fp8_plane_k != 0 ? ex->fp8_plane_k : static_cast<uint32_t>(w->ne[0]);
    const uint32_t na = ex->fp8_plane_n_as != 0 ? ex->fp8_plane_n_as : static_cast<uint32_t>(w->ne[2]);
    return n == static_cast<uint32_t>(w->ne[1]) && k == static_cast<uint32_t>(w->ne[0]) &&
           na == static_cast<uint32_t>(w->ne[2]);
}

// The shared MUL_MAT_ID slot-path predicate. True iff `node` (a MUL_MAT_ID node)
// takes the fused static-slot TPC path. Called by the dispatch (gaudi-ops.cpp)
// and by the pass-cache content-dependence rule (gaudi-pass-fold.h); pure, no
// device access and no environment read.
inline bool moe_slot_tpc_node(const ggml_tensor * node) {
    if (node == nullptr || node->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    if (!backend_knobs::instance().moe_slot_tpc()) {
        return false;
    }
    const ggml_tensor * as  = node->src[0];
    const ggml_tensor * b   = node->src[1];
    const ggml_tensor * ids = node->src[2];
    if (as == nullptr || b == nullptr || ids == nullptr) {
        return false;
    }
    if (!moe_slot_tpc_weight_form(as)) {
        return false;
    }
    const int64_t K      = as->ne[0];
    const int64_t N      = as->ne[1];
    const int64_t n_as   = as->ne[2];
    const int64_t n_used = ids->ne[0];
    if (b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b) || b->ne[3] != 1 || b->ne[0] != K ||
        b->ne[1] <= 0 || b->ne[2] != 1) {
        return false;
    }
    if (ids->type != GGML_TYPE_I32 || ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        n_used <= 0 || ids->nb[0] == 0 || ids->nb[1] == 0 || (ids->nb[0] % 4) != 0 ||
        (ids->nb[1] % 4) != 0 || (n_used % b->ne[1]) != 0) {
        return false;
    }
    if (node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) || node->ne[0] != N ||
        node->ne[1] != n_used || node->ne[2] != 1 || node->ne[3] != 1) {
        return false;
    }
    for (int i = 0; i < 2; ++i) {
        const enum ggml_prec p = ggml_prec_get_src(node, i);
        if (p == GGML_PREC_F32 || p == GGML_PREC_BF16) {
            return false;  // the F8 path does not honour the hint (mul_mat_id_refusal)
        }
    }
    // Weight scale: present, a form the kernel addresses, never the host-staged
    // strided per-channel-expert form (sa_stage).
    moe::scale_desc d_sa{};
    if (moe::scale_as_desc(ggml_get_src_scale(node, 0), /*required=*/true, N, n_as, &d_sa) != nullptr) {
        return false;
    }
    if (d_sa.form == moe::scale_form::per_channel_expert && d_sa.nb0 != sizeof(float)) {
        return false;
    }
    // Input scale: absent (dynamic, per-column at b_rows > 1) or scalar. A
    // per-expert scale_b cannot be expressed by the kernel's x_scale ABI.
    moe::scale_desc d_sb{};
    if (moe::scale_b_desc(ggml_get_src_scale(node, 1), n_as, &d_sb) != nullptr) {
        return false;
    }
    if (d_sb.form == moe::scale_form::per_expert) {
        return false;
    }
    return moe_slot_mme_plane_present(as);
}

// ---------------------------------------------------------------------------
// h1458: the Q4_0 / Q8_0 device-routed slot path's form/predicate. Same two
// callers as route C: the dispatch (moe_slot_quant_dispatch in gaudi-ops.cpp)
// and the pass-cache fold (gaudi-pass-node-content-dependent in
// gaudi-pass-fold.h). Pure, no env read, no device access.
//
// The type-specific knob is resolved ONCE through the backend_knobs table:
//   - GGML_GAUDI_MOE_SLOT_QUANT    : Q4_0, default ON (not_zero form);
//   - GGML_GAUDI_MOE_SLOT_QUANT_Q8 : Q8_0, default ON (not_zero form).
// The two knobs are independent: one never admits the other's type.
// ---------------------------------------------------------------------------
inline bool moe_slot_quant_enabled(ggml_type t) {
    if (t == GGML_TYPE_Q4_0) {
        return backend_knobs::instance().moe_slot_quant();
    }
    if (t == GGML_TYPE_Q8_0) {
        return backend_knobs::instance().moe_slot_quant_q8();
    }
    return false;
}

inline bool moe_slot_quant_weight_form(const ggml_tensor * w) {
    if (w == nullptr || (w->type != GGML_TYPE_Q4_0 && w->type != GGML_TYPE_Q8_0) || w->ne[3] != 1) {
        return false;
    }
    if (w->ne[0] <= 0 || w->ne[1] <= 0 || w->ne[2] <= 1) {
        return false;
    }
    if ((w->ne[1] % 256) != 0) {
        return false;
    }
    if (!moe::quant_weight_k_ok(w->type, w->ne[0])) {
        return false;
    }
    if (w->nb[0] != ggml_type_size(w->type) ||
        w->nb[1] != ggml_row_size(w->type, w->ne[0])) {
        return false;
    }
    if (w->nb[2] < static_cast<size_t>(w->ne[1]) * static_cast<size_t>(w->nb[1])) {
        return false;
    }
    return true;
}

// The tensor-level plane arena present and complete for w (Q4_0 or Q8_0). It
// is built for all experts either eagerly by the host-grouped route's first
// expert repack or on demand by the slot dispatch
// (gaudi_moe_slot_quant_arena_ensure), so a valid arena is all the kernel
// needs; completeness is a tensor property, never dependent on the token's
// ids.
inline bool moe_slot_quant_arena_present(const ggml_tensor * w) {
    if (w == nullptr || w->data == nullptr) {
        return false;
    }
    const gaudi_tensor_extra * ex = static_cast<const gaudi_tensor_extra *>(w->extra);
    if (ex == nullptr || !ex->moe_slot_arena.has) {
        return false;
    }
    const moe_slot_quant_arena_state & st = ex->moe_slot_arena;
    if (st.entry.src != static_cast<uint64_t>(reinterpret_cast<uintptr_t>(w->data)) ||
        st.entry.allocs.size() < 2 || st.entry.allocs[0].va == 0 || st.entry.allocs[1].va == 0) {
        return false;
    }
    moe_slot_quant_arena_spec spec;
    if (!moe_slot_quant_arena_spec_of(w->type, static_cast<uint32_t>(w->ne[0]),
                                      static_cast<uint32_t>(w->ne[1]),
                                      static_cast<uint32_t>(w->ne[2]), &spec)) {
        return false;
    }
    return st.type == w->type && st.k == spec.k && st.n == spec.n && st.n_as == spec.n_as;
}

// The shape half of the Q4_0 / Q8_0 slot-path predicate. True iff `node` has
// the geometry, types and knob state the quantized slot kernel can serve,
// ignoring whether the tensor-level arena exists yet. The dispatch uses this
// first and fills the arena on demand (gaudi_moe_slot_quant_arena_ensure) when
// the weight is device-resident; the full predicate below still requires the
// completed arena. Pure, no device access and no environment read.
// Conditions: the weight type's own knob on (moe_slot_quant_enabled); Q4_0 or
// Q8_0 [K, N, n_as] with the quantized dense-row form and N % 256 == 0;
// n_tok == 1; b dense F32 [K, b_rows, 1]; ids I32 [n_used, 1] whole-int32
// strides, n_used % b_rows == 0; dst dense F32 [N, n_used, 1]; no scale side
// tensors.
inline bool moe_slot_quant_shape_ok(const ggml_tensor * node) {
    if (node == nullptr || node->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const ggml_tensor * as = node->src[0];
    if (as == nullptr || !moe_slot_quant_enabled(as->type)) {
        return false;
    }
    const ggml_tensor * b   = node->src[1];
    const ggml_tensor * ids = node->src[2];
    if (b == nullptr || ids == nullptr) {
        return false;
    }
    if (!moe_slot_quant_weight_form(as)) {
        return false;
    }
    const int64_t K      = as->ne[0];
    const int64_t N      = as->ne[1];
    const int64_t n_as   = as->ne[2];
    const int64_t n_used = ids->ne[0];
    if (b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b) || b->ne[3] != 1 ||
        b->ne[0] != K || b->ne[1] <= 0 || b->ne[2] != 1) {
        return false;
    }
    if (ids->type != GGML_TYPE_I32 || ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        n_used <= 0 || ids->nb[0] == 0 || ids->nb[1] == 0 || (ids->nb[0] % 4) != 0 ||
        (ids->nb[1] % 4) != 0 || (n_used % b->ne[1]) != 0) {
        return false;
    }
    if (node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) || node->ne[0] != N ||
        node->ne[1] != n_used || node->ne[2] != 1 || node->ne[3] != 1) {
        return false;
    }
    if (ggml_get_src_scale(node, 0) != nullptr || ggml_get_src_scale(node, 1) != nullptr) {
        return false;
    }
    if (n_as > 0xFFFFFFFFll || n_used > 0xFFFFFFFFll || K > 0xFFFFFFFFll || N > 0xFFFFFFFFll) {
        return false;
    }
    moe_slot_quant_arena_spec spec;
    return moe_slot_quant_arena_spec_of(as->type, static_cast<uint32_t>(K),
                                        static_cast<uint32_t>(N), static_cast<uint32_t>(n_as), &spec);
}

// The shared MUL_MAT_ID quantized slot-path predicate. True iff `node` takes
// the quantized device-routed slot path (Q4_0 or Q8_0 under its own knob):
// the shape conditions above plus the completed tensor-level plane arena.
// Called by the pass-cache content-dependence rule and re-checked by the
// dispatch after the on-demand arena fill; pure, no device access and no
// environment read.
inline bool moe_slot_quant_node(const ggml_tensor * node) {
    if (!moe_slot_quant_shape_ok(node)) {
        return false;
    }
    return moe_slot_quant_arena_present(node->src[0]);
}

// The dispatch attempt's on-demand arena gate. Shape conditions and
// device-residency must already have passed (the caller checks the weight is in
// a device buffer and the launcher is a real device). An existing arena takes
// the slot path; an absent arena invokes ensure_arena() once, and the slot path
// is taken only if the arena is present afterwards. Every refusal or failure
// returns false so the caller runs the shipped host-grouped route; this helper
// performs no device access itself and leaves no state behind. Header-only and
// host-testable.
template <typename EnsureArena>
inline bool moe_slot_quant_dispatch_ready(const ggml_tensor * node, bool real_device, bool device_resident,
                                          EnsureArena && ensure_arena) {
    if (!real_device || !device_resident || !moe_slot_quant_shape_ok(node)) {
        return false;
    }
    if (moe_slot_quant_arena_present(node->src[0])) {
        return true;
    }
    if (!ensure_arena()) {
        return false;
    }
    return moe_slot_quant_arena_present(node->src[0]);
}

}  // namespace ggml::gaudi
