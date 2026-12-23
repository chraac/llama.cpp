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

// gaudi-h1443-claims.h — h1443: the narrow, decode-only CONCAT claim
// (GGML_GAUDI_CLAIM_CONCAT_DECODE, default ON, `=0` off).
//
// The broad GGML_GAUDI_CONCAT_DECODE knob opens the SSM_CONV claim as well
// (ggml-gaudi.cpp: the SSM_CONV branch reads concat_decode_on()), and that
// breaks a `-lm mmap` load: the loader's 512-token SSM_CONV placement probe
// is refused once SSM_CONV is decode-only, so blk.N.ssm_conv1d.weight falls
// back to a CPU_Mapped buffer, and gaudi_tensor_addr() cannot host-map a
// file-backed mmap range at the first decode step ("host map failed
// (131072 B ...)"). This knob claims CONCAT only; the SSM_CONV branch is not
// touched. The existing exact body kernels/concat_f32_gaudi2.c is reused
// unchanged.
//
// ADMITTED: exactly the 10 indexer packed-row islands of the Qwen4 decode
// graph (census row 6, sub-class ii, qwen4exp.cpp build_qsa_sel:1025):
//
//     packed = ggml_concat(ctx0, k_raw, pzero, 0)   // then reshape {256,1,1}
//     k_raw {indexer_head_size=128, 1} dense (MUL_MAT), pzero {128, 1} dense
//     (FILL 0); dst {256, 1} f32; the h1440 dump's 0K + 0K -> 1K.
//
// REFUSED: the 31 conv-state / PLE prepends (form (A): dense state
// {3|9, 8192, 1} + ggml_transpose(x) {1, 8192, 1}, qwen4exp.cpp
// build_conv_state_at:1729 / :1812). The card run of 2026-12-23
// (test-gaudi-concat-decode, tree 2e7eaaf407) showed the device body cannot
// copy that form: it wrote past the destination (8181 of 8192 guard elements
// after dst overwritten), because the transposed operand has ne[0] == 1 with
// nb[0] = the packed row stride (a non-unit dim0 stride). That is the
// limitation documented since h54 in the CONCAT dispatch (gaudi-ops.cpp
// `case GGML_OP_CONCAT`: "the tensor unit does not walk a non-unit dim0
// stride ... not claimable and stays on the CPU") — the existing claims only
// admit nb[0] == 4 on both sources. The host twin did not model it. The
// conv-state branch therefore refuses outright before any other form check,
// with one stable reason string.
//
// Also refused: prefill (ne[1] > 1), any dim other than 0, non-f32 (the I32
// sel_idx concat of build_qsa_mask:1166), the F32 `live` concat
// (build_qsa_mask:1198), other widths, non-contiguous indexer sources, and
// any non-CONCAT node. Reads layout only (never a buffer), so the
// scheduler's unallocated and allocated passes agree.

#ifndef GAUDI_H1443_CLAIMS_H_INCLUDED
#define GAUDI_H1443_CLAIMS_H_INCLUDED

#include "ggml.h"

#include <cstdint>
#include <cstring>

namespace ggml::gaudi {

// ---------------------------------------------------------------------------
// MUL dim0-broadcast claim (the Mixture-of-Experts weighted combine), h1443-mul
// lane, commit ae402b6a1e. Verbatim from that lane; its full derivation is in
// the lane commit and in the tests (tests/test-gaudi-knobs.cpp,
// tests/test-gaudi-mul-dim0.cpp). Knob GGML_GAUDI_CLAIM_MUL_DIM0, default ON,
// `=0` off.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// GGML_OP_MUL with a dim1 per-column right operand:
//   dst[i, j] = a[i, j] * b[0, j]
// (src/llama-graph.cpp:2820-2822, the experts' router-weight multiply).
// Admitted only for f32, contiguous, dense a/dst of the same {2048,8,1,1}
// shape, b a contiguous {1,8,1,1}, and decode only (a->ne[2] == 1).
// ---------------------------------------------------------------------------
inline const char * mul_dim0_claim_refusal(const ggml_tensor * op) {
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
    if (a->ne[2] != 1 || a->ne[3] != 1 || op->ne[2] != 1 || op->ne[3] != 1) {
        return "not decode (token axis != 1)";
    }
    if (a->ne[0] != 2048 || a->ne[1] != 8) {
        return "not the MoE weighted shape {2048,8,1}";
    }
    if (b->ne[0] != 1 || b->ne[1] != 8 || b->ne[2] != 1 || b->ne[3] != 1) {
        return "b not {1,8,1,1}";
    }
    if (op->ne[0] != a->ne[0] || op->ne[1] != a->ne[1] || op->ne[2] != a->ne[2] || op->ne[3] != a->ne[3]) {
        return "dst shape != a shape";
    }
    if (!ggml_is_contiguous(op) || !ggml_is_contiguous(a) || !ggml_is_contiguous(b)) {
        return "not contiguous";
    }
    return nullptr;
}


// The Qwen4 (h1409 aligned fixture) dimensions the admitted form is pinned
// to: ssm_d_state 128 * ssm_n_group 16 * 2 + ssm_d_state 128 * ssm_dt_rank 32
// = 8192 conv_channels (qwen4exp.cpp:1459; metadata kv 30/31/32), and
// indexer_head_size 128 (metadata kv 40).
inline constexpr int64_t k_concat_decode_channels = 8192;
inline constexpr int64_t k_concat_decode_index_dim = 128;

// the one stable refusal for the refused conv-state / PLE form (A)
inline constexpr const char * k_concat_decode_conv_state_refusal =
    "conv-state form: transposed source not walkable on the device";

inline const char * concat_decode_claim_refusal(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_CONCAT) {
        return "not CONCAT";
    }
    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];
    if (a == nullptr || b == nullptr) {
        return "missing src";
    }
    if (op->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
        return "not F32";
    }
    int32_t dim = -1;
    memcpy(&dim, op->op_params, sizeof(dim));
    if (dim != 0) {
        return "not dim0 concat";
    }
    if (!ggml_is_contiguous(op)) {
        return "dst not contiguous";
    }

    // (B) the indexer packed row: {128,1} | {128,1} -> {256,1} dense f32.
    if (a->ne[0] == k_concat_decode_index_dim && b->ne[0] == k_concat_decode_index_dim) {
        if (a->ne[1] != 1 || a->ne[2] != 1 || a->ne[3] != 1 || b->ne[1] != 1 || b->ne[2] != 1 ||
            b->ne[3] != 1 || op->ne[1] != 1 || op->ne[2] != 1 || op->ne[3] != 1) {
            return "token dimension > 1";
        }
        if (op->ne[0] != 2 * k_concat_decode_index_dim) {
            return "indexer dst width";
        }
        if (!ggml_is_contiguous(a) || !ggml_is_contiguous(b) || a->nb[0] != 4 || b->nb[0] != 4 ||
            op->nb[0] != 4) {
            return "indexer src not contiguous";
        }
        return nullptr;
    }

    // (A) the conv-state / PLE prepend (state {3|9, 8192, 1} + transposed
    // single-token row {1, 8192, 1}). REFUSED outright: the transposed source
    // has a non-unit dim0 stride, which the TPC tensor unit does not walk
    // (h54; card run 2026-12-23 wrote 8181 of 8192 guard elements past dst).
    if (a->ne[1] == k_concat_decode_channels && b->ne[1] == k_concat_decode_channels) {
        return k_concat_decode_conv_state_refusal;
    }

    return "not a decode model concat form";
}

}  // namespace ggml::gaudi

#endif  // GAUDI_H1443_CLAIMS_H_INCLUDED
