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

// gaudi-router-claim.h — h1451: the Qwen4-35B-A3B MoE router chain's form
// predicates (src/llama-graph.cpp:2460-2600, arch qwen4exp, norm_w = true,
// gating SOFTMAX, no biases).
//
// Stage A (claimed behind GGML_GAUDI_ROUTER_NORM_EXACT, default ON parsed
// once in gaudi-backend-knobs.h):
//   SUM_ROWS : [8,1] -> [1,1]              (the k=8 weights row sum)
//   CLAMP    : [1,1], min = 2^-14, max = +inf  (the router's F16 floor)
//   DIV      : [8,1] / [1,1] broadcast     (weights / clamped sum)
// Every admitted form is the exact decode graph form: f32, contiguous, the
// model's exact extents and op_params.  Prefill (token axis > 1), other shapes,
// other clamp bounds and non-f32 stay on the CPU.
//
// Stage B/C forms are carried here too so the shared header describes the whole
// router chain; their claims are not wired yet:
//   SOFT_MAX : plain [256,1] softmax (no mask, no sinks, scale 1.0, max_bias 0)
//   ARGSORT  : DESC [256,1] f32 -> i32 full 256-entry permutation
//
// The predicates look at op type, operands' type/ne/nb and op_params only;
// they never read a buffer, so the scheduler's unallocated and allocated passes
// agree.  Tests: tests/test-gaudi-knobs.cpp.

#ifndef GAUDI_ROUTER_CLAIM_H_INCLUDED
#define GAUDI_ROUTER_CLAIM_H_INCLUDED

#include "ggml.h"

#include <cstdint>
#include <cstring>

namespace ggml::gaudi {

// Qwen4-35B-A3B router constants (dump + src/models/qwen4exp.cpp:1539-1551):
// n_expert = 256, n_expert_used = k = 8, clamp floor = 2^-14 (F16 min normal
// 6.103515625e-5f), max = +inf.
inline constexpr int64_t k_router_n_expert = 256;
inline constexpr int64_t k_router_k        = 8;
inline constexpr uint32_t k_router_clamp_min_bits = 0x38800000u;  // 6.103515625e-5f
inline constexpr uint32_t k_router_clamp_max_bits = 0x7f800000u;  // +inf

namespace router_detail {
inline uint32_t f32_bits(const void * p) {
    uint32_t u = 0;
    std::memcpy(&u, p, sizeof(u));
    return u;
}
inline bool decode_axes(const ggml_tensor * t) {
    return t != nullptr && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
}
inline bool f32_dense(const ggml_tensor * t) {
    return t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->nb[0] == 4;
}
}  // namespace router_detail

// SUM_ROWS: the router weights reshape {8,1} -> row sum {1,1}.
inline const char * router_sum_rows_refusal(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_SUM_ROWS) {
        return "not SUM_ROWS";
    }
    const ggml_tensor * a = op->src[0];
    if (a == nullptr) {
        return "missing src";
    }
    if (op->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32) {
        return "not F32";
    }
    if (!router_detail::decode_axes(op) || !router_detail::decode_axes(a)) {
        return "prefill refused: token axis > 1";
    }
    if (a->ne[0] != k_router_k) {
        return "not the router weights shape {8,1}";
    }
    if (op->ne[0] != 1) {
        return "dst not {1,1}";
    }
    if (!router_detail::f32_dense(a) || !router_detail::f32_dense(op)) {
        return "not contiguous";
    }
    return nullptr;
}

// CLAMP: [1,1] with the router's exact min 2^-14 and max +inf.
inline const char * router_clamp_refusal(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_CLAMP) {
        return "not CLAMP";
    }
    const ggml_tensor * a = op->src[0];
    if (a == nullptr) {
        return "missing src";
    }
    if (op->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32) {
        return "not F32";
    }
    if (!router_detail::decode_axes(op) || !router_detail::decode_axes(a)) {
        return "prefill refused: token axis > 1";
    }
    if (a->ne[0] != 1 || op->ne[0] != 1) {
        return "not the router sum shape {1,1}";
    }
    if (!router_detail::f32_dense(a) || !router_detail::f32_dense(op)) {
        return "not contiguous";
    }
    const uint32_t min_bits = router_detail::f32_bits(op->op_params);      // op_params + 0
    const uint32_t max_bits = router_detail::f32_bits(op->op_params + 1);  // op_params + 1
    if (min_bits != k_router_clamp_min_bits) {
        return "clamp min != 2^-14";
    }
    if (max_bits != k_router_clamp_max_bits) {
        return "clamp max != +inf";
    }
    return nullptr;
}

// DIV: [8,1] / [1,1] f32 broadcast.
inline const char * router_div_refusal(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_DIV) {
        return "not DIV";
    }
    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];
    if (a == nullptr || b == nullptr) {
        return "missing src";
    }
    if (op->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
        return "not F32";
    }
    if (!router_detail::decode_axes(op) || !router_detail::decode_axes(a) ||
        !router_detail::decode_axes(b)) {
        return "prefill refused: token axis > 1";
    }
    if (a->ne[0] != k_router_k || op->ne[0] != k_router_k) {
        return "not the router weights shape {8,1}";
    }
    if (b->ne[0] != 1) {
        return "divisor not the {1,1} clamped sum";
    }
    if (!router_detail::f32_dense(a) || !router_detail::f32_dense(b) ||
        !router_detail::f32_dense(op)) {
        return "not contiguous";
    }
    return nullptr;
}

// The Stage A router-norm claim predicate used by supports_op and the dispatch.
inline const char * router_norm_claim_refusal(const ggml_tensor * op) {
    if (op == nullptr) {
        return "null";
    }
    switch (op->op) {
        case GGML_OP_SUM_ROWS:
            return router_sum_rows_refusal(op);
        case GGML_OP_CLAMP:
            return router_clamp_refusal(op);
        case GGML_OP_DIV:
            return router_div_refusal(op);
        default:
            return "not a Stage A router-norm op";
    }
}

// ---------------------------------------------------------------------------
// Stage B/C form predicates (shared with the future ARGSORT / SOFT_MAX claims;
// not wired into supports_op or the dispatch yet).
// ---------------------------------------------------------------------------

// SOFT_MAX: the router's plain [256,1] decode softmax — no mask, no sinks,
// scale 1.0f and max_bias 0.0f (ggml_soft_max, ggml.c:4271-4278).
inline const char * router_soft_max_refusal(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_SOFT_MAX) {
        return "not SOFT_MAX";
    }
    const ggml_tensor * a = op->src[0];
    if (a == nullptr) {
        return "missing src";
    }
    if (op->src[1] != nullptr) {
        return "mask not supported";
    }
    if (op->src[2] != nullptr) {
        return "sinks not supported";
    }
    if (op->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32) {
        return "not F32";
    }
    if (!router_detail::decode_axes(op) || !router_detail::decode_axes(a)) {
        return "prefill refused: token axis > 1";
    }
    if (a->ne[0] != k_router_n_expert || op->ne[0] != k_router_n_expert) {
        return "not the router logits shape {256,1}";
    }
    if (!router_detail::f32_dense(a) || !router_detail::f32_dense(op)) {
        return "not contiguous";
    }
    const uint32_t scale_bits    = router_detail::f32_bits(op->op_params);
    const uint32_t max_bias_bits = router_detail::f32_bits(op->op_params + 1);
    if (scale_bits != 0x3f800000u) {  // 1.0f
        return "scale != 1.0";
    }
    if (max_bias_bits != 0x00000000u) {
        return "max_bias != 0";
    }
    return nullptr;
}

// ARGSORT: DESC over the full [256,1] f32 logits row -> [256,1] i32 permutation
// (ggml_argsort_top_k builds the DESC argsort and views its first k entries;
// the op's own dst is the full permutation).
inline const char * router_argsort_refusal(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_ARGSORT) {
        return "not ARGSORT";
    }
    const ggml_tensor * a = op->src[0];
    if (a == nullptr) {
        return "missing src";
    }
    if (op->type != GGML_TYPE_I32 || a->type != GGML_TYPE_F32) {
        return "not I32/F32";
    }
    if (!router_detail::decode_axes(op) || !router_detail::decode_axes(a)) {
        return "prefill refused: token axis > 1";
    }
    if (a->ne[0] != k_router_n_expert || op->ne[0] != k_router_n_expert) {
        return "not the router logits shape {256,1}";
    }
    if (!router_detail::f32_dense(a) || !ggml_is_contiguous(op)) {
        return "not contiguous";
    }
    int32_t order = -1;
    std::memcpy(&order, op->op_params, sizeof(order));
    if (order != GGML_SORT_ORDER_DESC) {
        return "not DESC";
    }
    return nullptr;
}

}  // namespace ggml::gaudi

#endif  // GAUDI_ROUTER_CLAIM_H_INCLUDED
