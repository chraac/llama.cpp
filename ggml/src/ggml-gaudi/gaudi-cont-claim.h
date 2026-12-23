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
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

// gaudi-cont-claim.h — h1443 (port of the h1431 candidate): the host half of
// the GGML_GAUDI_CLAIM_CONT claim (card-free gate). Header-only, no
// environment reads, std containers only.
//
// THE GRAPH FORM (Qwen4-35B-A3B, src/models/qwen4exp.cpp build_hc_mix):
//
//   gated = ggml_mul(xn, sigmoid(gate))          {2048, hc=4, nt} contiguous
//   gated = ggml_reshape_3d(gated, 2048, hc, nt) {2048, hc, nt} VIEW base
//   mixed = ggml_view_2d(gated, 2048, nt,
//                        row_size(F32, 2048) * hc, 0)   // stream 0 only
//   mixed = ggml_cont(mixed)                     {2048, nt} contiguous
//
// i.e. the stream-0 2-D view of a wider-row 3-D f32 tensor (dim0 dense, row
// stride nb[1] = hc * ne0 * 4) densified into a contiguous 2-D f32 tensor. It
// is a pure element copy: no arithmetic, so the existing flat/strided f32 copy
// body (kernels/copy_f32_gaudi2.c, dispatched as ggml_copy_f32) reproduces the
// CPU reference bit for bit. The dispatch runs it as a {N0, N1, 1} tensor walk
// with explicit element strides (desc_copy_2d in gaudi-ops.cpp).
//
// On the aligned decode graph this admits EXACTLY the 81 stream-mean islands
// (40 layers x {attn_mix, ffn_mix} + head_mix; 2048 f32 = 8K, followed by the
// GAUDI ADD chain). Two neighbouring CONT shapes are deliberately refused:
//
//   - the QSA indexer's pooled-key slice (qwen4exp.cpp:1038-1039,
//     `ggml_cont(ggml_view_2d(rows, 128, n_new=1, rows->nb[2], 0))`): the same
//     structural form (a 2-D view of a wider-row f32 tensor at decode) but
//     width 128, not 2048. The h1431 predicate admitted it by form alone
//     (81 + 10 = 91 islands); the exact-width gate below refuses it.
//   - the PLE conv's `ggml_cont(ggml_permute(y, 2, 1, 0, 3))` (32K): width
//     8192 and a size-1 dim1 stride that is not a row stride.
//
// Admitted subset:
//   - op and src both F32, both 2-D (ne[2] == ne[3] == 1), same ne[0..1];
//   - single column (ne[1] == 1): decode-only. At n_tok > 1 the following ADD
//     chain's stream views have nb[1] = hc*row and the ADD claim does not
//     admit a non-contiguous operand, so CONT stays on the CPU with it;
//   - width exactly n_embd = 2048 (the Qwen4-35B-A3B stream width);
//   - destination dense: contiguous, nb[0] == 4, nb[1] == ne[0] * 4;
//   - source dim0 dense (nb[0] == 4), row stride a whole f32 element count
//     (nb[1] % 4 == 0), strictly wider than a row (strided densify, no
//     overlap) and within the descriptor's uint32 element-stride field;
    //   - source is a VIEW of a dense f32 {2048 * hc, 1} base (ggml resolves
    //     the reshape chain to the base tensor) at offset 0, with row stride
    //     equal to that base's row stride and hc >= 2: the stream-0 slice and
    //     nothing else. This also disjoints the predicate from h1441's packed
    //     Q+gate attention-gate form (which starts at the gate-half offset).
// Anything else (the attention gate's 3-D -> 2-D ggml_cont_2d of the packed
// Q+gate view, indexer_sel's F16 mask CONT, the indexer slice, the PLE conv
// CONT, a transpose's non-dense dim0, prefill) stays on the CPU.
//
// KNOB: GGML_GAUDI_CLAIM_CONT, parsed once per process in backend_knobs
// (supports_op) with the not_zero form: default ON, `=0` off; unset, empty
// and any value but exactly "0" are ON, the literal "0" is the opt-out.

#ifndef GAUDI_CONT_CLAIM_H_INCLUDED
#define GAUDI_CONT_CLAIM_H_INCLUDED

#include "ggml.h"

#include <cstdint>
#include <cstring>

namespace ggml::gaudi {

// The Qwen4-35B-A3B stream width (src/models/qwen4exp.cpp: n_embd = 2048).
static constexpr int64_t cont_claim_stream_width = 2048;

// Form-only predicate for GGML_OP_CONT. Returns nullptr when admitted, else a
// short static refusal reason. Never asserts and never reads tensor contents.
inline const char * cont_claim_refusal(const ggml_tensor * op) {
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
    if (op->ne[2] != 1 || op->ne[3] != 1 || a->ne[2] != 1 || a->ne[3] != 1) {
        return "not 2-D";
    }
    if (op->ne[0] != a->ne[0] || op->ne[1] != a->ne[1]) {
        return "shape mismatch";
    }
    if (op->ne[0] <= 0 || op->ne[1] <= 0) {
        return "empty";
    }
    if (op->ne[1] != 1) {
        return "not decode (ne1 != 1)";
    }
    if (op->ne[0] != cont_claim_stream_width) {
        return "not the stream-mean width (n_embd != 2048)";
    }
    if ((uint64_t) op->ne[0] > UINT32_MAX || (uint64_t) op->ne[1] > UINT32_MAX) {
        return "extent too large";
    }
    if (!ggml_is_contiguous(op) || op->nb[0] != 4 || op->nb[1] != (size_t) op->ne[0] * 4) {
        return "dst not dense";
    }
    if (a->nb[0] != 4) {
        return "src dim0 not dense";
    }
    if (a->nb[1] % 4 != 0) {
        return "src row stride not f32-aligned";
    }
    if (a->nb[1] < (size_t) op->ne[0] * 4) {
        return "src rows overlap";
    }
    if (a->nb[1] == (size_t) op->ne[0] * 4) {
        return "src not strided";
    }
    if (a->nb[1] / 4 > UINT32_MAX) {
        return "src row stride too large";
    }
    if (a->op != GGML_OP_VIEW) {
        return "src not a VIEW";
    }
    const ggml_tensor * base = a->view_src;
    if (base == nullptr || base->type != GGML_TYPE_F32 || !ggml_is_contiguous(base)) {
        return "view base not dense f32";
    }
    if (base->ne[0] % op->ne[0] != 0 || base->ne[0] / op->ne[0] < 2) {
        return "view base not a wider stream tensor";
    }
    if (base->ne[1] != op->ne[1] || base->ne[2] != 1 || base->ne[3] != 1) {
        return "view base shape";
    }
    if (a->nb[1] != base->nb[1]) {
        return "view stride != base row stride";
    }
    size_t offset = 0;
    memcpy(&offset, a->op_params, sizeof(offset));  // ggml_view_impl stores the byte offset here
    if (offset != 0) {
        return "view offset != 0";
    }
    return nullptr;
}

}  // namespace ggml::gaudi

#endif  // GAUDI_CONT_CLAIM_H_INCLUDED
