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

// gaudi-sigmoid-exact-gate.h — h1440 Item 2: the pure shape gate for the
// GGML_GAUDI_SIGMOID_EXACT claim (default OFF, strict opt-in).
//
// The exact body (kernels/sigmoid_exact_f32_gaudi2.c, bit-identical to the
// CPU's 1.f / (1.f + expf(-x)) over all 2^32 inputs) is claimed ONLY for the
// three LARGE decode forms of the SIGMOID nodes of Qwen4-35B-A3B
// (src/models/qwen4exp.cpp, aligned fused fixture):
//
//   class    | count | graph node                  | ne              | nb
//   hc_gate  | 81    | build_hc_mix :416 (`hc_gate`) | (8192, 1, 1, 1) | (4, 32768, 32768, 32768)
//   z        | 30    | z_2d in build_layer_attn_linear | (128, 32, 1, 1) | (4, 512, 49152, 49152)
//   attn gate| 10    | build_layer_attn (`gate_reshaped`) | (4096, 1, 1, 1) | (4, 16384, 16384, 16384)
//
// The three TINY forms are refused, each with its own stable refusal string:
//
//   class    | count | graph node                       | ne              | nb
//   hc_inject| 80    | build_hc_combine (`w = sigmoid(inject)`) | (4, 1, 1, 1) | (4, 1040, 1040, 1040)
//   scalar   | 41    | shared-expert gate (40) + PLE gate (1)  | (1, 1, 1, 1) | (4, 4, 4, 4)
//   beta     | 30    | build_layer_attn_linear :1428    | (1, 32, 1, 1)   | (4, 4, 256, 256)
//
// Why the tiny forms are refused: the card A/B of 2026-12-23 on tree
// 63c8a2f64a measured 272 claimed sigmoid ops per token costing 9.4 ms/token
// against the same tree without the sigmoid. The 151 tiny shapes (80 inject,
// 41 scalar, 30 beta) pay the kernel's 50,144-byte program image per launch
// for a single 64-lane vector, and in the everything-but-sigmoid state they
// are already single-node CPU islands, so refusing them adds no splits.
//
// Derivations of the three compound forms (only the attention gate is still
// admitted; the other two are documented so the refusal shapes stay checked):
//   hc_inject: `lo_inject` is the {hc_lr + hc = 260, nt} scale output of the
//              fused hc_down_inject MUL_MAT and `inject = view_2d(lo_inject,
//              hc, nt, lo_inject->nb[1], n_lo * 4)` with n_lo = 256, so
//              nb[1] = 4 * 260 = 1040 and nb[2] = nb[3] = 1040.
//   scalar:    `shared_gate = build_lora_mm(ffn_gate_inp_shexp, cur)` is a
//              dense {1, nt} tensor (the PLE gate is the same shape).
//   attn gate: `gate = ggml_cont_2d(view_3d(Qcur_full, ...), n_embd_head *
//              n_head, n_tokens)` is dense {256 * 16 = 4096, nt}.
//
// Derivations (re-checked against the model source at this worktree):
//   hc_gate: `gate = build_lora_mm(w_up, lo)` with w_up {hc_lr=256, hc_dim=8192};
//            the MUL_MAT output is dense {8192, nt}, so decode nb[1..3] = 4*8192.
//   beta:    the aligned fixture fuses ssm_beta + ssm_alpha into
//            ssm_beta_alpha_cat {2048, 64}; `ba = build_lora_mm(...)` is
//            {64, nt} (nb[1] = 256) and
//            `ggml_view_4d(ba, 1, 32, 1, 1, 4, ba->nb[1], ba->nb[1], 0)`
//            gives ne (1,32,1,1), nb (4, 4, 256, 256).
//   z:       the aligned fixture fuses attn_qkv + attn_gate into wqkv_z
//            {2048, n_qkv + n_z = 8192 + 4096}; `z = view_2d(qkvz, 4096, 1,
//            qkvz->nb[1]=49152, ...)` then
//            `z_2d = view_4d(z, 128, 32, 1, 1, 512, z->nb[1], z->nb[1], 0)`
//            gives ne (128,32,1,1), nb (4, 512, 49152, 49152).
// (On the unaligned fixture the beta gate is the reshape of a separate
// ssm_beta MUL_MAT: ne (1,32,1,1), nb (4, 4, 128, 128) — NOT admitted here,
// and the aligned form is refused too.)
//
// The gate is a function of the op's and its source's type / ne / nb only:
// no op_params, no graph walk, no environment read. The generic checks run
// first: non-f32, empty, destination shape/density, a non-contiguous source
// in the ggml sense, and prefill on the 4-D views' token/sequence axes
// (dims 2/3). After them, each tiny shape is refused before the branch's
// token/stride checks, so every layout reaching the branch (dense, alternate
// stride, or prefill along dim1) gets the tiny refusal. The three large forms
// are then admitted with their exact stride checks; anything else is "not a
// decode model form". The trailing nb[2]/nb[3] of the views are pinned
// exactly because the device reads the view through flat() over its
// 32/4096 contiguous elements.
//
// Tests: tests/test-gaudi-knobs.cpp pins every admit and refusal shape;
// tests/test-gaudi-sigmoid-exact.cpp drives the card.

#ifndef GAUDI_SIGMOID_EXACT_GATE_H_INCLUDED
#define GAUDI_SIGMOID_EXACT_GATE_H_INCLUDED

#include "ggml.h"

#include <cstddef>
#include <cstdint>

namespace ggml::gaudi {

// Pure form check (no ggml calls): f32, dense destination of the same extents,
// contiguous source, and source ne/nb exactly one of the three decode forms.
// Returns nullptr on admission, otherwise a stable refusal reason.
inline const char * sigmoid_exact_form_refusal(const bool    src_f32,
                                               const bool    dst_f32,
                                               const int64_t src_ne[4],
                                               const size_t  src_nb[4],
                                               const int64_t dst_ne[4],
                                               const size_t  dst_nb[4]) {
    if (!src_f32 || !dst_f32) {
        return "not F32";
    }
    if (src_ne[0] <= 0 || src_ne[1] <= 0 || src_ne[2] <= 0 || src_ne[3] <= 0) {
        return "empty";
    }
    if (dst_ne[0] != src_ne[0] || dst_ne[1] != src_ne[1] || dst_ne[2] != src_ne[2] ||
        dst_ne[3] != src_ne[3]) {
        return "dst shape != src shape";
    }
    // the destination must be the dense f32 tensor ggml_unary allocates
    if (dst_nb[0] != 4 || dst_nb[1] != (size_t) dst_ne[0] * 4 ||
        dst_nb[2] != dst_nb[1] * (size_t) dst_ne[1] ||
        dst_nb[3] != dst_nb[2] * (size_t) dst_ne[2]) {
        return "dst not dense";
    }
    // decode only: the two trailing axes are the token / sequence axes of the
    // 4-D views (and must be 1 for the 2-D hc_gate too)
    if (src_ne[2] != 1 || src_ne[3] != 1) {
        return "token dimension > 1";
    }
    // source contiguous in the ggml sense: only the non-1 extents step
    if (src_nb[0] != 4) {
        return "source dim0 not dense";
    }
    for (int i = 1; i < 4; i++) {
        if (src_ne[i] != 1 && src_nb[i] != src_nb[i - 1] * (size_t) src_ne[i - 1]) {
            return "source not contiguous";
        }
    }

    // The three tiny forms are refused before any branch-local stride or
    // token check, so every layout that reaches them (dense, alternate
    // stride, prefill along dim1) gets the same stable refusal.
    // beta gate (30 islands): {1, 32}, the view of the 64-column
    // ssm_beta_alpha_cat row: nb[1] = 4 (heads contiguous), nb[2] = nb[3] = 256.
    if (src_ne[0] == 1 && src_ne[1] == 32) {
        return "tiny form refused: beta {1,32}";
    }
    // hc_inject (80 combines, h1441): {4, 1}, the view of the 260-column
    // hc_down_inject row. dim1 is the token axis.
    if (src_ne[0] == 4) {
        return "tiny form refused: hc_inject {4,1}";
    }
    // shared-expert gate scalar (40) and the PLE gate (1): {1, 1} dense, plus
    // its prefill {1, nt} along dim1.
    if (src_ne[0] == 1) {
        return "tiny form refused: scalar {1,1}";
    }
    // hc_gate (81 islands): {8192, 1} dense. dim1 is the token axis.
    if (src_ne[0] == 8192) {
        if (src_ne[1] != 1) {
            return "token dimension > 1";
        }
        if (src_nb[0] == 4 && src_nb[1] == 32768 && src_nb[2] == 32768 && src_nb[3] == 32768) {
            return nullptr;
        }
        return "hc_gate stride mismatch";
    }
    // z gate (30 islands): {128, 32}, the view of the qkvz row: nb[1] = 512
    // (128 f32), nb[2] = nb[3] = 49152 (the 12288-wide qkvz row).
    if (src_ne[0] == 128 && src_ne[1] == 32) {
        if (src_nb[0] == 4 && src_nb[1] == 512 && src_nb[2] == 49152 && src_nb[3] == 49152) {
            return nullptr;
        }
        return "z gate stride mismatch";
    }
    // attention gate (10): {4096, 1} dense, the cont_2d output. dim1 is the token axis.
    if (src_ne[0] == 4096) {
        if (src_ne[1] != 1) {
            return "token dimension > 1";
        }
        if (src_nb[0] == 4 && src_nb[1] == 16384 && src_nb[2] == 16384 && src_nb[3] == 16384) {
            return nullptr;
        }
        return "attention gate stride mismatch";
    }
    return "not a decode model form";
}

// Tensor adapter, the gaudi-h1441-claims.h style. Looks at the op's and its
// source's op / unary kind / type / ne / nb and nothing else.
inline const char * sigmoid_exact_claim_refusal(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_UNARY) {
        return "not UNARY";
    }
    if (ggml_get_unary_op(op) != GGML_UNARY_OP_SIGMOID) {
        return "not SIGMOID";
    }
    const ggml_tensor * a = op->src[0];
    if (a == nullptr) {
        return "missing src";
    }
    int64_t src_ne[4];
    int64_t dst_ne[4];
    size_t  src_nb[4];
    size_t  dst_nb[4];
    for (int i = 0; i < 4; i++) {
        src_ne[i] = a->ne[i];
        src_nb[i] = a->nb[i];
        dst_ne[i] = op->ne[i];
        dst_nb[i] = op->nb[i];
    }
    return sigmoid_exact_form_refusal(a->type == GGML_TYPE_F32, op->type == GGML_TYPE_F32, src_ne, src_nb,
                                     dst_ne, dst_nb);
}

}  // namespace ggml::gaudi

#endif  // GAUDI_SIGMOID_EXACT_GATE_H_INCLUDED
