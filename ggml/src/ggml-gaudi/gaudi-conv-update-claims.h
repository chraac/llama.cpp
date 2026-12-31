#pragma once

// gaudi-conv-update-claims.h — h1479 L3: the decode conv-update claim
// (GGML_GAUDI_CONV_UPDATE, default OFF: strict opt-in).
//
// The knob moves the delta-net conv cluster off the host at decode:
//
//   * the conv-state prepend CONCAT is claimed on the device and its normal
//     body (kernels/concat_f32_gaudi2.c) always runs: its two device sources
//     stay off the host (no d2h) and the concatenated window is materialised
//     for whoever consumes it;
//   * the conv-state store CPY is claimed on the device and its normal body
//     (the packed / strided f32 copy) always runs: the state cache is always
//     shifted to [h1, h2, x], whatever the conv weight or consumer is;
//   * the SSM_CONV op is claimed and dispatched as the update kernel
//     (kernels/ssm_conv_update_f32_gaudi2.c, derived from GaudiRT's
//     causal_conv1d_update) only when conv_update_ssm_conv_form holds: the
//     kernel reads the concatenated window that the CONCAT wrote and rewrites
//     the state row with the same bytes the store wrote (slot 0 = the
//     addressed row, one sequence).
//
// NOTHING IS ELIDED: no dispatch folds the CONCAT or the state store away, so
// a graph whose weight is not dense f32 {4, ch}, whose CONCAT has no
// qualifying SSM_CONV consumer, or whose store is a rollback-split SET_ROWS
// (`cparams.n_rs_seq > 0`) takes the ordinary path with the claimed ops
// running their normal bodies (h1479 D1 fix).
//
// Forms (all f32, decode, one sequence):
//
//   state view : {3, ch, 1, 1} dense (nb0 = 4, nb1 = 12), a view of the
//                device-resident recurrent conv-state cache LEAF tensor
//                (root op == GGML_OP_NONE; a GET_ROWS gather temp from
//                snapshot mode is refused); slot 0 is the row itself
//                (constant slot index for one sequence).
//   token row  : transpose(x) {1, ch, 1, 1} with nb1 = 4, x {ch, 1, 1} dense
//                dim0 (qkv_mixed).
//   CONCAT     : concat(state, transpose(x), dim 0) -> {4, ch, 1, 1} dense.
//   weight     : {4, ch, 1, 1} dense (ggml conv weight layout).
//   SSM_CONV   : dst {ch, 1, 1} dense (one token). The decode token-axis gate
//                is op->ne[1] == 1 (and the CONCAT shape already refuses
//                prefill: its token row would have ne0 > 1).
//   store CPY  : source the last three rows of the CONCAT output (view
//                starting at row 1: {3, ch, 1}, nb1 = 16, view_offs = 4),
//                destination the dense {3*ch, 1} cache row.
//
// Reads layout and buffer residency only (never tensor data), so the
// scheduler's unallocated and allocated passes agree. A host-resident state
// root (the -nkvo 1 host-state path) is refused: the update kernel writes the
// device-resident cache row.

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <cstring>

namespace ggml::gaudi {

inline const ggml_tensor * conv_update_root(const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

// A host root is the -nkvo 1 style host-mapped state; an unallocated root
// (buffer == nullptr, the scheduler's planning pass) is not host.
inline bool conv_update_host_root(const ggml_tensor * t) {
    const ggml_tensor * r = conv_update_root(t);
    return r != nullptr && r->buffer != nullptr && ggml_backend_buffer_is_host(r->buffer);
}

// the conv-state prepend: concat(state {3, ch, 1}, transpose(x) {1, ch, 1}, 0)
inline bool conv_update_concat_form(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_CONCAT) {
        return false;
    }
    if (op->type != GGML_TYPE_F32) {
        return false;
    }
    int32_t dim = -1;
    memcpy(&dim, op->op_params, sizeof(dim));
    if (dim != 0) {
        return false;
    }
    const ggml_tensor * st = op->src[0];
    const ggml_tensor * tr = op->src[1];
    if (st == nullptr || tr == nullptr) {
        return false;
    }
    if (st->type != GGML_TYPE_F32 || tr->type != GGML_TYPE_F32) {
        return false;
    }
    // state row {3, ch, 1, 1}, dense along dim0/dim1, one sequence
    if (st->ne[0] != 3 || st->ne[1] <= 0 || st->ne[2] != 1 || st->ne[3] != 1) {
        return false;
    }
    if (st->nb[0] != sizeof(float) || st->nb[1] != 3 * sizeof(float) ||
        st->nb[2] != (size_t) st->ne[1] * 3 * sizeof(float)) {
        return false;
    }
    // transposed token row {1, ch, 1, 1}, row-contiguous along dim1
    if (tr->op != GGML_OP_TRANSPOSE) {
        return false;
    }
    if (tr->ne[0] != 1 || tr->ne[1] != st->ne[1] || tr->ne[2] != 1 || tr->ne[3] != 1) {
        return false;
    }
    if (tr->nb[1] != sizeof(float)) {
        return false;
    }
    const ggml_tensor * x = tr->src[0];
    if (x == nullptr || x->type != GGML_TYPE_F32) {
        return false;
    }
    if (x->ne[0] != st->ne[1] || x->ne[1] != 1 || x->ne[2] != 1 || x->ne[3] != 1) {
        return false;
    }
    if (x->nb[0] != sizeof(float)) {
        return false;
    }
    // the concatenated window {4, ch, 1, 1} dense
    if (op->ne[0] != 4 || op->ne[1] != st->ne[1] || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(op)) {
        return false;
    }
    // one sequence, device-resident state row and token row
    if (conv_update_host_root(st) || conv_update_host_root(x)) {
        return false;
    }
    // the state view must be a view of the persistent leaf cache tensor, not a
    // per-token gather temp: in snapshot mode (cparams.n_rs_seq > 0 on a
    // non-rs_replay architecture, e.g. NEMOTRON_H/H_MOE or LFM2/LFM3 with
    // d_conv 4) build_rs returns a view of the GET_ROWS gather output
    // (llama-graph.cpp:4284-4286, :4382). That temp is dense and device-resident
    // but is dead after the CONCAT node and reused by the allocator for later
    // tensors (the SSM_CONV dst among them); the update kernel's state write
    // must never land there. The cache tensor is a leaf (GGML_OP_NONE); a
    // GET_ROWS temp or any other producer is refused.
    const ggml_tensor * sroot = conv_update_root(st);
    if (sroot == nullptr || sroot->op != GGML_OP_NONE) {
        return false;
    }
    return true;
}

// the decode conv over that concat: SSM_CONV(concat_out, weight {4, ch})
inline bool conv_update_ssm_conv_form(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_SSM_CONV || op->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * sx = op->src[0];
    const ggml_tensor * w  = op->src[1];
    if (sx == nullptr || w == nullptr) {
        return false;
    }
    if (!conv_update_concat_form(sx)) {
        return false;
    }
    if (w->type != GGML_TYPE_F32) {
        return false;
    }
    if (w->ne[0] != 4 || w->ne[1] != sx->ne[1] || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    if (w->nb[0] != sizeof(float) || !ggml_is_contiguous(w)) {
        return false;
    }
    // one token, one sequence, channel-major dense output
    if (op->ne[0] != sx->ne[1] || op->ne[1] != 1 || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    return ggml_is_contiguous(op);
}

// the simple conv-state store CPY form (claimed on the device; its normal body
// still runs — nothing is folded): a view of the last three rows of the
// concatenated window copied into the dense cache row
inline bool conv_update_state_cpy_form(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_CPY || op->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * a = op->src[0];
    if (a == nullptr || a->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * concat = a->view_src;
    if (concat == nullptr || !conv_update_concat_form(concat)) {
        return false;
    }
    const int64_t ch = concat->ne[1];
    // the source is rows 1..3 of the {4, ch} window: {3, ch, 1} at row offset 1
    if (a->ne[0] != 3 || a->ne[1] != ch || a->ne[2] != 1 || a->ne[3] != 1) {
        return false;
    }
    if (a->nb[0] != sizeof(float) || a->nb[1] != 4 * sizeof(float)) {
        return false;
    }
    if (a->view_offs != sizeof(float)) {
        return false;
    }
    // destination: the dense {3*ch, 1} cache row
    if (op->ne[0] != 3 * ch || op->ne[1] != 1 || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    if (op->nb[0] != sizeof(float) || !ggml_is_contiguous(op)) {
        return false;
    }
    return !conv_update_host_root(op);
}

// h1485: the device SiLU on the decode conv output. The delta tower runs
// ggml_silu(conv_output_proper) where conv_output_proper is the SSM_CONV
// output (src/models/qwen35.cpp: conv_output_proper = ggml_ssm_conv(...);
// conv_output_silu = ggml_silu(ctx0, conv_output_proper)); at decode it is
// the dense {ch, 1, 1, 1} f32 row the conv produces (ch = 10240 = 6144 +
// 2*16*128 on the 27B). Claiming this SILU keeps its input on the device
// (no 40,960-B d2h read-back) and lets the device GDN recurrence consume the
// SILU output in the same pass.
//
// The predicate is deliberately narrow — NEVER a blanket SILU:
//   * op is GGML_OP_UNARY, GGML_UNARY_OP_SILU, f32, dense {N, 1, 1, 1};
//   * src[0] is the conv output: its op is GGML_OP_SSM_CONV and it satisfies
//     conv_update_ssm_conv_form (the decode conv over the conv-state window
//     CONCAT with a dense {4, ch} f32 weight; one token, one sequence — the
//     CONCAT form already refuses prefill);
//   * the 27B conv-output width ch == 10240 is pinned;
//   * the destination is dense with the same shape and the same element
//     count; source and destination roots are device-resident (the -nkvo 1
//     host-state path is refused; an unallocated planning-pass tensor is
//     not host).
// The SILU claim does not depend on GGML_GAUDI_CONV_UPDATE: the conv output
// is "the claimed-or-unclaimed conv output tensor". With CONV_UPDATE=0 the
// SSM_CONV stays on the CPU (its output is copied h2d to the claimed SILU);
// with CONV_UPDATE=1 the conv runs on the device and no copy is needed.
// Reads layout and buffer residency only (never tensor data), so the
// scheduler's unallocated and allocated passes agree.
inline bool conv_update_silu_form(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_UNARY || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (ggml_get_unary_op(op) != GGML_UNARY_OP_SILU) {
        return false;
    }
    const ggml_tensor * a = op->src[0];
    if (a == nullptr || a->type != GGML_TYPE_F32) {
        return false;
    }
    // the conv output: the SSM_CONV decode form, at the 27B width
    if (a->op != GGML_OP_SSM_CONV) {
        return false;
    }
    if (a->ne[0] != 10240 || a->ne[1] != 1 || a->ne[2] != 1 || a->ne[3] != 1) {
        return false;
    }
    if (!conv_update_ssm_conv_form(a)) {
        return false;
    }
    // destination: dense f32 of the same shape
    if (op->ne[0] != a->ne[0] || op->ne[1] != 1 || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(op)) {
        return false;
    }
    if (conv_update_host_root(op) || conv_update_host_root(a)) {
        return false;
    }
    return true;
}

}  // namespace ggml::gaudi
