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

// gaudi-scale-decode-gate.h — h1443: the shape gate for the
// GGML_GAUDI_CLAIM_SCALE_DECODE claim (default ON, `=0` off).
//
// The exact body (kernels/scale_f32_exact_gaudi2.c, bit-identical to the
// CPU's y[i] *= s one f32 multiply) is claimed ONLY for the two decode forms
// of the standalone SCALE islands of Qwen4-35B-A3B
// (src/models/qwen4exp.cpp, aligned fixture, decode n_tokens == 1):
//
//   class  | count | graph node                          | ne              | scale
//   mixed  | 81    | build_hc_mix hc_mixed (80) + head   | (2048, 1, 1, 1) | 1/hc   = 0.25
//          |       | result_norm (1), qwen4exp.cpp:439   |                 | (hc=4)
//   pool   | 10    | pooled_new, qwen4exp.cpp:1041       | (128, 1, 1, 1)  | 1/kpool = 0.25
//          |       | (full-attention layers 3,7,...,39)  |                 | (kpool=4)
//
// The model constants are the metadata of the Qwen4-35B-A3B GGUF:
//   qwen4exp.hyper_connection.count = 4  -> hc = 4, scale = 1.0f / 4 = 0.25f
//     (ggml_scale(mixed, 1.0f / (float) hc) at qwen4exp.cpp:439; the final
//     mixer head_mix at qwen4exp.cpp:605-610 reuses the same mix and renames
//     its output "result_norm", so the head island is the same form)
//   qwen4exp.attention.compress_ratios[3,7,...,39] = 4 -> kpool = 4,
//     scale = 1.0f / 4 = 0.25f for the 10 indexer pooled-key means
//     (qwen4exp.cpp:1041; build_qsa_sel, the memory path; the no-memory path
//     at :1084 builds the same op but with ne[1] = n_pool > 1)
//
// The gate refuses: prefill / multi-token (the token axis of both forms is
// dim1; dims 2 and 3 must be 1), biased scales (ggml_scale_bias), non-finite
// scale factors, non-f32, non-contiguous source or destination, mismatched
// extents, every other ne (including the {4,1} x2.0 hyper-connection combine
// weight, which the h1441 claim owns under its own knob), and anything that
// is not a SCALE. It looks only at the op's and its source's type / ne / nb
// and op_params: no graph walk, no backend state, no environment read.

#ifndef GAUDI_SCALE_DECODE_GATE_H_INCLUDED
#define GAUDI_SCALE_DECODE_GATE_H_INCLUDED

#include "ggml.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ggml::gaudi {

// Pure form check (no ggml calls): returns nullptr on admission, otherwise a
// stable refusal reason.
inline const char * scale_decode_form_refusal(const bool    src_f32,
                                              const bool    dst_f32,
                                              const int64_t src_ne[4],
                                              const size_t  src_nb[4],
                                              const int64_t dst_ne[4],
                                              const size_t  dst_nb[4],
                                              const float   scale,
                                              const float   bias) {
    if (!src_f32 || !dst_f32) {
        return "not F32";
    }
    if (bias != 0.0f) {
        return "bias != 0";
    }
    if (!std::isfinite(scale)) {
        return "scale not finite";
    }
    if (src_ne[0] <= 0 || src_ne[1] <= 0 || src_ne[2] <= 0 || src_ne[3] <= 0) {
        return "empty";
    }
    if (dst_ne[0] != src_ne[0] || dst_ne[1] != src_ne[1] || dst_ne[2] != src_ne[2] ||
        dst_ne[3] != src_ne[3]) {
        return "dst shape != src shape";
    }
    // decode only: dim1 is the token / new-pool axis of both model forms
    if (src_ne[1] != 1) {
        return "token dimension > 1";
    }
    if (src_ne[2] != 1 || src_ne[3] != 1) {
        return "rank > 2";
    }
    // contiguous source and destination in the ggml sense: dim0 dense, and
    // every non-1 extent step is packed
    size_t next_src = 4 * (size_t) src_ne[0];
    size_t next_dst = 4 * (size_t) dst_ne[0];
    if (src_nb[0] != 4) {
        return "source not contiguous";
    }
    if (dst_nb[0] != 4) {
        return "destination not contiguous";
    }
    for (int i = 1; i < 4; i++) {
        if (src_ne[i] != 1 && src_nb[i] != next_src) {
            return "source not contiguous";
        }
        if (dst_ne[i] != 1 && dst_nb[i] != next_dst) {
            return "destination not contiguous";
        }
        next_src *= (size_t) src_ne[i];
        next_dst *= (size_t) dst_ne[i];
    }

    // mixed form (81 islands): dense {2048, 1}
    if (src_ne[0] == 2048) {
        return nullptr;
    }
    // indexer pooled-key mean (10 islands): dense {128, 1}
    if (src_ne[0] == 128) {
        return nullptr;
    }
    return "not a decode model form";
}

// Tensor adapter: looks at the op's and its source's op / type / ne / nb and
// op_params and nothing else.
inline const char * scale_decode_claim_refusal(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_SCALE) {
        return "not SCALE";
    }
    const ggml_tensor * a = op->src[0];
    if (a == nullptr) {
        return "missing src";
    }
    float scale = 0.0f;
    float bias  = 0.0f;
    std::memcpy(&scale, op->op_params, sizeof(scale));
    std::memcpy(&bias, op->op_params + 1, sizeof(bias));  // op_params is int32[]: index, not bytes
    return scale_decode_form_refusal(a->type == GGML_TYPE_F32, op->type == GGML_TYPE_F32, a->ne, a->nb, op->ne,
                                     op->nb, scale, bias);
}

}  // namespace ggml::gaudi

#endif  // GAUDI_SCALE_DECODE_GATE_H_INCLUDED
