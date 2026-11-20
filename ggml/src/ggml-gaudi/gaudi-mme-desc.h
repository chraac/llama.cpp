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

// gaudi-mme-desc.h — the backend-facing face of the vendored SynapseAI MME
// descriptor generator (h576).
//
// The generator itself lives verbatim under vendor/mme/ (Intel_Gaudi3_Software,
// MIT): the Gaudi2 recipe/AGU machine plus the Gaudi1/Gaudi3 halves its factories
// pull in. Nothing here talks to a card and nothing carries per-chip runtime
// state: the brain's geometry model and the HAL constants are compile-time
// source, so a descriptor is a pure function of (M, N, K, engine).
//
// Emission is the same call sequence the h556 goldens oracle uses
// (docker-gaudi/h556_mme_goldens/goldens.cpp): default Gaudi2 params, fp16
// x/w/y views, the brain's recommended geometry, then the generator's
// activation 0 and its per-engine descriptor, copied as 182 dwords.
//
// The vendored closure is compiled WITHOUT SWTOOLS_DEP — the tree's own
// logging-free configuration (mme/include/defs.h then makes LOG_* no-ops).
// That is not a behaviour change on the emit path; test-gaudi-mme-desc pins
// all 24 h556 goldens byte for byte against it.

#pragma once

#include <cstdint>
#include <string>

namespace ggml {
namespace gaudi {
namespace mme {

// Gaudi2 MME descriptor: 182 dwords = 728 B, as the h565/h571 records carry it.
constexpr uint32_t desc_dwords = 182;
constexpr uint32_t desc_bytes  = desc_dwords * 4;

// The descriptor pair the MME's two engines (dcore0/dcore1) each consume.
constexpr uint32_t engine_nr = 2;

struct desc_shape {
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;
};

// Emit the descriptor for an fp16 A[m x k] * fp16 B[n x k]^T -> fp16 C[m x n]
// GEMM (op `ab`, B in "nk" layout) on `engine` (0 or 1), at the geometry the
// vendor brain recommends. Writes exactly desc_dwords words into out_words.
//
// Returns false if the generator rejects the shape; `error`, when non-null,
// receives the vendor diagnostic. No per-chip state is read or cached.
bool generate_fp16_ab(const desc_shape & shape, uint32_t engine, uint32_t * out_words,
                      std::string * error = nullptr);

} // namespace mme
} // namespace gaudi
} // namespace ggml
