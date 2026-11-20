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

// h596 — the `abt` sense: the same A[m x k] fp16 and C[m x n] fp16 operands, but
// B presented as {K, N} (fcd = K) instead of `ab`'s {N, K}. This is the form the
// Gaudi2 MME needs for a ggml MUL_MAT's {K, N} weight (h571): header byte0 bit1
// (transB) sets, tensorB.validElements[0] becomes K, every A and C dword is
// unchanged from `ab` at the same shape. `ab` above stays the byte-exact golden
// control; this is a separate function on purpose.
bool generate_fp16_abt(const desc_shape & shape, uint32_t engine, uint32_t * out_words,
                       std::string * error = nullptr);

// Dword (4-byte) offsets into the 182-word Gaudi2::Mme::Desc layout, derived from
// offsetof so the card-free precheck never re-declares the vendored struct. All
// values are word indices; ranges are half-open [start, start + dwords).
struct desc_layout {
    uint32_t len;             // == desc_dwords (sanity)
    uint32_t header0;         // MmeHeader.dw[0] (transA bit0 / transB bit1)
    uint32_t baseCOut1_0;     // baseAddrCOut1 (64-bit; +0,+1)
    uint32_t baseA0;          // baseAddrA (64-bit; +0,+1)
    uint32_t tensorA0;        // MmeTensorDesc tensorA
    uint32_t tensorB0;        // MmeTensorDesc tensorB (validElements[0] at +0)
    uint32_t tensorCOut0;     // MmeTensorDesc tensorCOut
    uint32_t tensor_dwords;   // dwords per MmeTensorDesc
    uint32_t sp_sizeA;        // spatialSizeMinus1A
    uint32_t sp_sizeB;        // spatialSizeMinus1B
    uint32_t sp_sizeCout;     // spatialSizeMinus1Cout
    uint32_t agu_in0;         // aguIn[c_mme_sb_nr][MME_CORE_PAIR_SIZE]
    uint32_t agu_in_dwords;
    uint32_t agu_out0;        // aguOut[c_mme_wb_nr][MME_CORE_PAIR_SIZE]
    uint32_t agu_out_dwords;
    uint32_t conv_assoc0;     // MmeConvDesc.associatedDims[0] (dimA/dimB/dimOut per loop)
};
desc_layout get_desc_layout();

// h596 — the claim seam's card-free plan. One fp16 MUL_MAT -> the two engine
// descriptors in the `abt` sense, published as two CBs (chunk 0 at
// cb_base_va + recipe_base_offset, chunk 1 exactly 0x400 later), plus the
// carrier fields the raw dispatch takes (static_chunks = 2, engine offset 1,
// single_static_chunk = 1) and an engagement trace line naming the seam, both
// CB VAs and both descriptor md5s. The submit (gaudi_dispatch_ecb_raw) is the
// caller's; this is the whole device-free half.
constexpr uint32_t seam_engine_stride = 0x400;  // the vendor pair's chunk spacing

struct seam_plan {
    desc_shape shape;
    uint32_t   desc[engine_nr][desc_dwords];  // engine 0/1 descriptor blobs
    uint64_t   cb_va[engine_nr];              // chunk0 / chunk1 CB VAs
    char       md5[engine_nr][33];            // md5 over each blob
    uint32_t   cb_bytes;                      // descriptor blob size (= desc_bytes)
    uint32_t   recipe_base_offset;            // chunk0's offset within the CB
    uint32_t   static_chunks;                 // == engine_nr (2)
    uint32_t   static_ecb_list_eng_offset_chunks;  // 1
    uint32_t   single_static_chunk;           // 1
    char       trace[512];
};

// Build the plan. When cb_buffer is non-null it also "publishes": writes desc[e]
// to cb_buffer + recipe_base_offset + e*seam_engine_stride, requiring
// cb_buffer_bytes to cover recipe_base_offset + seam_engine_stride + desc_bytes.
// Pass cb_buffer == nullptr for a pure plan (no writes). Returns false on a
// generator rejection or a too-small buffer; `error` receives the diagnostic.
bool plan_fp16_abt_pair(const desc_shape & shape, uint64_t cb_base_va, uint32_t recipe_base_offset,
                        uint8_t * cb_buffer, size_t cb_buffer_bytes, seam_plan * out,
                        std::string * error = nullptr);

} // namespace mme
} // namespace gaudi
} // namespace ggml
