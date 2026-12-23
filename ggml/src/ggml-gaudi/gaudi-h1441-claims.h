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

// gaudi-h1441-claims.h — h1441: the form predicates of the three compound
// sigmoid islands' claims (the hyper-connection combine, the shared-expert
// gate's scalar-broadcast multiply, the attention gate's strided CONT).
//
// Header-only, no environment reads, no backend state. supports_op consults
// each predicate after its knob; tests/test-gaudi-knobs.cpp pins them against
// the model's graph forms and the refusals. Every admitted shape is the exact
// one the model builds (src/models/qwen4exp.cpp); anything else stays on the
// CPU. All knobs are default ON, `=0` off (GGML_GAUDI_HC_POST,
// GGML_GAUDI_CLAIM_MUL_SCALAR, GGML_GAUDI_CLAIM_CONT_ATTN), parsed once in
// gaudi-backend-knobs.h.

#ifndef GAUDI_H1441_CLAIMS_H_INCLUDED
#define GAUDI_H1441_CLAIMS_H_INCLUDED

#include "ggml.h"

#include <cstdint>
#include <cstring>

namespace ggml::gaudi {

// ---------------------------------------------------------------------------
// A. GGML_OP_DSV4_HC_POST — the fused hyper-connection combine
//    (src/models/qwen4exp.cpp:451-479, ggml_dsv4_hc_post ggml.c:6827-6870).
//
// ggml_dsv4_hc_post(ctx, x, residual, post, comb=nullptr):
//   x        {n_embd, n_tokens}       f32, dense
//   residual {n_embd, hc, n_tokens}   f32, dense
//   post     {hc, n_tokens}           f32, dense (w = scale(sigmoid(inject), 2.0))
//   dst      {n_embd, hc, n_tokens}   f32, dense
// Every n_tokens is admitted (decode and prefill): the framework's resolve
// probe builds the graph at n_tokens_per_seq * n_seqs, so a decode-only claim
// could pass the probe and still leave prefill on the CPU.
// ---------------------------------------------------------------------------
inline const char * hc_post_claim_refusal(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_DSV4_HC_POST) {
        return "not DSV4_HC_POST";
    }
    const ggml_tensor * x        = op->src[0];
    const ggml_tensor * residual = op->src[1];
    const ggml_tensor * post     = op->src[2];
    const ggml_tensor * comb     = op->src[3];
    if (x == nullptr || residual == nullptr || post == nullptr) {
        return "missing src";
    }
    if (comb != nullptr) {
        return "comb != nullptr";
    }
    if (op->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 ||
        post->type != GGML_TYPE_F32) {
        return "not F32";
    }
    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];
    if (n_embd <= 0 || n_tokens <= 0 || hc <= 0) {
        return "empty";
    }
    if (x->ne[2] != 1 || x->ne[3] != 1) {
        return "x rank > 2";
    }
    if (residual->ne[0] != n_embd || residual->ne[2] != n_tokens || residual->ne[3] != 1) {
        return "residual shape";
    }
    if (post->ne[0] != hc || post->ne[1] != n_tokens || post->ne[2] != 1 || post->ne[3] != 1) {
        return "post shape";
    }
    if (op->ne[0] != n_embd || op->ne[1] != hc || op->ne[2] != n_tokens || op->ne[3] != 1) {
        return "dst shape";
    }
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(residual) || !ggml_is_contiguous(post) ||
        !ggml_is_contiguous(op)) {
        return "not contiguous";
    }
    if ((uint64_t) n_embd > UINT32_MAX || (uint64_t) hc > UINT32_MAX || (uint64_t) n_tokens > UINT32_MAX) {
        return "extent too large";
    }
    return nullptr;
}

// The constant SCALE that produces the fused op's `post` operand:
//   w = ggml_scale(ggml_sigmoid(inject), 2.0f)   (qwen4exp.cpp:460-461)
// inject is the {hc, n_tokens} view of the hc_down/inject MUL_MAT output; at
// decode (n_tokens == 1) w is the tiny {4, 1} f32 tensor (the dump's 0K
// hc_inject-N). The exact body is kernels/scale_f32_gaudi2.c, which computes
// x * s with one f32 multiply — the CPU's ggml_vec_scale_f32. Admitted ONLY
// for this form, decode only; the other CPU SCALE nodes stay on the CPU.
// ---------------------------------------------------------------------------
inline const char * hc_post_scale_claim_refusal(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_SCALE) {
        return "not SCALE";
    }
    const ggml_tensor * a = op->src[0];
    if (a == nullptr) {
        return "missing src";
    }
    if (op->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32) {
        return "not F32";
    }
    if (op->ne[0] != 4 || op->ne[1] != 1 || op->ne[2] != 1 || op->ne[3] != 1) {
        return "not the HC post weight shape {4,1}";
    }
    if (a->ne[0] != op->ne[0] || a->ne[1] != op->ne[1] || a->ne[2] != op->ne[2] || a->ne[3] != op->ne[3]) {
        return "shape mismatch";
    }
    if (!ggml_is_contiguous(op) || !ggml_is_contiguous(a)) {
        return "not contiguous";
    }
    float s    = 0.0f;
    float bias = 0.0f;
    memcpy(&s, op->op_params, sizeof(s));
    memcpy(&bias, op->op_params + 1, sizeof(bias));  // op_params is int32[]: index, not bytes
    if (s != 2.0f) {
        return "scale != 2.0";
    }
    if (bias != 0.0f) {
        return "bias != 0";
    }
    if (a->op != GGML_OP_UNARY || ggml_get_unary_op(a) != GGML_UNARY_OP_SIGMOID) {
        return "src not SIGMOID";
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// B. GGML_OP_MUL with a scalar right operand — the shared-expert gate's
//    multiply: y[i] = a[i] * b[0] (src/models/qwen4exp.cpp:1565-1571, and the
//    PLE gate on {2048, hc, 1}). ggml-cpu binary-ops.cpp:17/26-48 maps a
//    {1,1,1,1} src1 to z[i] = a[i] * b[0] over the flattened a.
// Admitted only for f32, contiguous, dense a/dst of the same shape, b a
// {1,1,1,1} scalar and a->ne[0] != 1 (the existing same-shape / {K}
// row-broadcast claim owns those forms). No fusing with the SIGMOID: the
// exact sigmoid body is h1440's claim.
// ---------------------------------------------------------------------------
inline const char * mul_scalar_claim_refusal(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_MUL) {
        return "not MUL";
    }
    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];
    if (a == nullptr || b == nullptr) {
        return "missing src";
    }
    if (op->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
        return "not F32";
    }
    if (b->ne[0] != 1 || b->ne[1] != 1 || b->ne[2] != 1 || b->ne[3] != 1) {
        return "b not scalar {1,1}";
    }
    if (a->ne[0] == 1) {
        return "a dim0 == 1 (same-shape/broadcast form owns it)";
    }
    if (op->ne[0] != a->ne[0] || op->ne[1] != a->ne[1] || op->ne[2] != a->ne[2] || op->ne[3] != a->ne[3]) {
        return "dst shape != a shape";
    }
    if (ggml_nelements(a) <= 0 || (uint64_t) ggml_nelements(a) > UINT32_MAX) {
        return "bad element count";
    }
    if (!ggml_is_contiguous(op) || !ggml_is_contiguous(a) || !ggml_is_contiguous(b)) {
        return "not contiguous";
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// C. GGML_OP_CONT — the attention gate's dense 2-D result
//    (src/models/qwen4exp.cpp:1336-1340):
//
//      gate = ggml_view_3d(Qcur_full, n_embd_head, n_head, n_tokens,
//                          es*n_embd_head*2, es*n_embd_head*2*n_head,
//                          es*n_embd_head);
//      gate = ggml_cont_2d(gate, n_embd_head*n_head, n_tokens);
//
// Qcur_full is the dense {2*n_embd_head*n_head, n_tokens} Q+gate projection;
// the view takes the gate half of every packed head (offset n_embd_head
// elements, row stride 2*n_embd_head elements). The result densifies the
// {n_embd_head, n_head} block per token into one 2-D row. The form is a pure
// element copy: the shipped strided body (kernels/copy_f32_gaudi2.c) walks an
// explicit-stride descriptor, bit-exact to the CPU cont.
// Decode only (n_tokens == 1): the 10 CONT+SIGMOID islands are decode islands;
// prefill stays on the CPU. The h1431 candidate predicate
// (gaudi-cont-claim.h) refuses this 3-D->2-D form by design; this predicate is
// written for it and admits nothing else.
// ---------------------------------------------------------------------------
inline const char * cont_attn_claim_refusal(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_CONT) {
        return "not CONT";
    }
    const ggml_tensor * a = op->src[0];
    if (a == nullptr) {
        return "missing src";
    }
    if (op->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32) {
        return "not F32";
    }
    if (op->ne[1] != 1 || op->ne[2] != 1 || op->ne[3] != 1) {
        return "not decode 2-D dst";
    }
    if (a->ne[2] != 1 || a->ne[3] != 1) {
        return "not decode view (ne2 != 1)";
    }
    if (a->ne[0] <= 0 || a->ne[1] <= 0 || op->ne[0] != a->ne[0] * a->ne[1]) {
        return "shape mismatch";
    }
    if ((uint64_t) a->ne[0] > UINT32_MAX || (uint64_t) a->ne[1] > UINT32_MAX ||
        (uint64_t) op->ne[0] > UINT32_MAX) {
        return "extent too large";
    }
    if (!ggml_is_contiguous(op) || op->nb[0] != 4 || op->nb[1] != (size_t) op->ne[0] * 4) {
        return "dst not dense";
    }
    if (a->nb[0] != 4) {
        return "src dim0 not dense";
    }
    if (a->nb[1] != 2 * (size_t) a->ne[0] * 4) {
        return "not the packed Q+gate row stride";
    }
    if (a->nb[2] != a->nb[1] * (size_t) a->ne[1]) {
        return "view token stride mismatch";
    }
    if (a->nb[1] / 4 > UINT32_MAX) {
        return "stride too large";
    }
    if (a->op != GGML_OP_VIEW) {
        return "src not a VIEW";
    }
    if (a->view_src == nullptr || a->view_src->type != GGML_TYPE_F32 || !ggml_is_contiguous(a->view_src)) {
        return "view base not dense f32";
    }
    if (a->view_src->ne[0] != 2 * a->ne[0] * a->ne[1] || a->view_src->ne[1] != 1 ||
        a->view_src->ne[2] != 1 || a->view_src->ne[3] != 1) {
        return "view base not the packed Q+gate projection";
    }
    size_t off = 0;
    memcpy(&off, a->op_params, sizeof(off));  // ggml_view_impl stores the byte offset here
    if (off != (size_t) a->ne[0] * 4) {
        return "not the gate half offset";
    }
    return nullptr;
}

}  // namespace ggml::gaudi

#endif  // GAUDI_H1441_CLAIMS_H_INCLUDED
