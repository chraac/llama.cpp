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

// gaudi-ops.h — ggml op → launcher descriptor dispatch. H1: ADD (f32), the
// first rung of the ladder; MUL_MAT GEMV and friends follow with real kernels.

#pragma once

#include "gaudi-launch.h"
#include "ggml.h"

#include <cstdint>
#include <map>

namespace ggml::gaudi {

// D10: per-backend dispatch state. The backend context owns one instance and
// it dies with the context (`ggml_backend_gaudi_context` in ggml-gaudi.cpp);
// the descriptor builders take a reference instead of reaching a file-scope
// singleton. This is the first extraction of the §"Process-global state"
// inventory — the fd-keyed caches move here one at a time.
//
// Every device VA these caches hand out comes from the per-fd repack arena,
// whose chunks live until the fd closes, so destroying this struct only
// forgets the keys — it must not free device memory.
struct gaudi_dispatch_state {
    // scalar-f32 broadcast cache (inventory row: "scalar-f32 broadcast
    // cache"): RMS_NORM's eps, SCALE's factor and the attention scale are
    // 4-byte immutable operands; TPC kernels only see tensors, so each
    // distinct bit pattern is uploaded once per fd and reused. Still guarded
    // by g_repack_mu: the upload sub-allocates from the shared arena.
    std::map<int, std::map<uint32_t, uint64_t>> scalar_f32;
};

}  // namespace ggml::gaudi

// Build a launch descriptor for dst's op and enqueue it on the launcher.
// Returns false when the op is not implemented. `state` is the owning
// backend's dispatch state (see gaudi_dispatch_state above).
bool ggml_gaudi_compute_forward(ggml::gaudi::launcher & l, struct ggml_tensor * dst,
                                ggml::gaudi::gaudi_dispatch_state & state);

// K5 weight repack cache (gaudi-ops.cpp): the lanes=rows GEMV needs the
// weights N-fastest, so the first GEMV on a tensor allocates a transposed
// device copy. These drop it when the tensor is rewritten or its buffer dies.
// The Q8_0 repack shares the same cache and hooks.
void gaudi_gemv_repack_forget(const struct ggml_tensor * t);
void gaudi_gemv_repack_drop_range(uint64_t lo, uint64_t hi);

// D6: drop the cross-op quantized-activation cache. Must be called at
// graph_compute entry — a tensor's *pointer* identifies its value only inside
// one graph (the graph allocator and the llama.cpp context reuse tensor objects
// across tokens), and the backend keys the cache on nothing else.
void gaudi_quant_cache_reset();

// D4: gate and up as one GEMV launch. The up projection is held for exactly one
// dispatch; if the next node is the gate on the same activation, one launch
// writes both outputs. This launches any still-held op (a graph must never end
// with one held) and is a no-op when GGML_GAUDI_D4 is off.
bool gaudi_d4_flush(ggml::gaudi::launcher & l);

// h89: V+K as one GEMV launch. Same one-node hold as D4, reusing the shipped
// pair kernel; a no-op when GGML_GAUDI_D4_VK is off or nothing is held.
bool gaudi_vk_flush(ggml::gaudi::launcher & l);

// h36 item 1: the qwen3.5 delta-net block holds the tower's ops between the
// beta sigmoid and the state CPY, then fires one kernel. Flush ships any
// still-held tower at a graph boundary; enabled() is the claim gate (the block
// needs the unary/scale ops claimed, and the mock has neither).
bool gaudi_gdn_block_flush(ggml::gaudi::launcher & l);
bool gaudi_gdn_block_enabled();

// h115/D16: the tail-predicated ADD body (own ELF, partial store on the last
// 64-lane group). Shipped as the default for a non-multiple-of-64 same-shape
// ADD; "GGML_GAUDI_ADD_TAIL=0" restores the dense body's `% 64` predicate.
bool gaudi_add_tail_enabled();

// h198: claim the prefill strict rank-1 broadcast ADD (alpha + ssm_dt.bias).
// "GGML_GAUDI_ADD_BCAST" is a STRICT A/B seam: unset and empty are ON, only the
// literal "0" selects the CPU A/B arm; any other value = claim. Default ON.
bool add_bcast_enabled();

namespace ggml::gaudi {
// create-or-get the N-fastest device copy of a GEMV weight (0 on failure)
uint64_t gaudi_gemv_repack(int fd, const struct ggml_tensor * w);

// create-or-get the Q8_0 pair the int8 GEMV reads: w_q (N*K int8, rows
// interleaved inside each 256-row block) and w_d (N*(K/32) fp16, natural row
// order). False on failure; the caller must not launch.
bool gaudi_q8_0_repack(int fd, const struct ggml_tensor * w, uint64_t & w_q, uint64_t & w_d);

// host-side permutation, no device involved — the executable statement of the
// kernel's layout contract (q8_0-plan.md §3), unit-testable without a card.
// `src` is a row-contiguous Q8_0 tensor: n rows of K/32 34-byte blocks. The
// destination planes are n_pad rows wide (n_pad = ceil(n/256)*256, the row
// block the kernel processes); rows [n, n_pad) must be zero-filled by the
// caller and hold no weights.
void q8_0_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, int8_t * dst_q,
                      uint16_t * dst_d);

// create-or-get the Q4_0 pair the int8 GEMV reads. Same cache and row
// interleave as Q8_0; the weight plane is the packed nibble bytes, one byte
// per (row, 2 weights), copied verbatim from ggml's block (h4-next-plan N2).
bool gaudi_q4_0_repack(int fd, const struct ggml_tensor * w, uint64_t & w_q, uint64_t & w_d);
// host-side Q4_0 permutation: `src` is row-contiguous Q4_0 (n rows of K/32
// 18-byte blocks {fp16 d; uint8_t qs[16]}). dst_q byte (b*16 + j)*n_pad +
// blk*256 + pos is a verbatim copy of that row's qs[j], which carries element
// k0+j in the LOW nibble and k0+j+16 in the HIGH nibble (ggml's
// dequantize_row_q4_0 order — not adjacent elements). dst_d is the usual
// N_pad x K/32 fp16 scale plane in natural row order.
void q4_0_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, uint8_t * dst_q,
                      uint16_t * dst_d);

// host-side Q4_0 permutation for the 128-row-block body (h223): 4 CONSECUTIVE
// k per chunk, [bi 0..3][cc 0..7][256 B] per (512-row item, 32-k block),
// position 2r = row (128*bi + r) byte 2cc, position 2r+1 = byte 2cc+1. Same
// byte volume as q4_0_repack_host. n_pad must be a 512-row multiple; rows
// [n, n_pad) are the caller's zero fill.
void q4_0_blk128_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, uint8_t * dst_q,
                             uint16_t * dst_d);

// create-or-get the Q6_K pair the int8 GEMV reads (D1). Same cache and row
// interleave as Q8_0; the packed plane is one byte per element holding the raw
// 6-bit code (the -32 zero point rides in the kernel's MAC) and the scale plane
// is fp16 per (row, 16-element sub-block), holding d * scales[s] (the
// super-block half times the int8 sub-scale). K must be a 256 multiple (QK_K).
bool gaudi_q6_k_repack(int fd, const struct ggml_tensor * w, uint64_t & w_q, uint64_t & w_d);

// host-side Q6_K decode + permutation: `src` is row-contiguous Q6_K (n rows of
// K/256 210-byte super-blocks); dst_q byte (b*256 + kk)*n_pad + blk*256 + pos
// holds the 6-bit code, dst_d element (b*16 + s)*n_pad + row the sub-block's
// d * scale.
void q6_k_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, int8_t * dst_q,
                      uint16_t * dst_d);

// create-or-get the MXFP4 pair the int8 GEMV reads. Same cache and row
// interleave as Q4_0 (the packed nibbles copy verbatim: low = element k0+j,
// high = k0+j+16), but the per-block scale plane is f32 and holds
// 2^(e-128) = ggml's E8M0-to-f32-half (catalogue K19: E2M1 values doubled are
// the small integers {-12..12}, so the int8 MAC serves the whole 32-block).
bool gaudi_mxfp4_repack(int fd, const struct ggml_tensor * w, uint64_t & w_q, uint64_t & w_d);

// create-or-get the Q4_K triple the int8 GEMV reads (D1). Three planes: the
// packed nibble bytes (Q4_0's layout, re-paired to (j, j+16) inside a 32-element
// sub-block), fp16 `d * sc6` per (row, sub-block) and fp16 `dmin * m6` per
// (row, sub-block). Q4_K is affine with a per-sub-block minimum, so the kernel
// needs both scales and a per-block activation sum. K must be a 256 multiple.
bool gaudi_q4_k_repack(int fd, const struct ggml_tensor * w, uint64_t & w_q, uint64_t & w_d,
                       uint64_t & w_m);

// host-side Q4_K decode + permutation: `src` is row-contiguous Q4_K (n rows of
// K/256 144-byte super-blocks {fp16 d; fp16 dmin; uint8_t scales[12];
// uint8_t qs[128]}). dst_q byte (s*16 + j)*n_pad + blk*256 + pos holds elements
// 32s+j (low nibble) and 32s+j+16 (high); dst_d / dst_m element
// (b*8 + s)*n_pad + row hold d*sc6 and dmin*m6 for that sub-block.
void q4_k_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, uint8_t * dst_q,
                      uint16_t * dst_d, uint16_t * dst_m);

// the 256-byte E2M1 decode table (16 entries replicated 16x) the kernel gathers
// through v_i8_shuffle_b; uploaded once per fd, 0 on failure
uint64_t gaudi_mxfp4_lut(int fd);

// host-side MXFP4 permutation: `src` is row-contiguous MXFP4 (n rows of K/32
// 17-byte blocks {uint8_t e; uint8_t qs[16]}); dst_q is byte-for-byte the Q4_0
// plane, dst_d is the usual N_pad x K/32 plane but f32.
void mxfp4_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, uint8_t * dst_q,
                       float * dst_d);

// create-or-get the Q5_K triple the int8 GEMV reads (K37). Q4_K's affine split
// (`d*sc*q - dmin*m`, same 12-byte 6-bit scale/min packing) with 5-bit codes in
// a one-byte-per-element plane: the 5th bit is folded into the byte, so the
// kernel does no unpack. Planes: w_q (N_pad*K bytes, x2-interleaved), fp16
// `d*sc6` and fp16 `dmin*m6` per (row, 32-element sub-block). K must be a 256
// multiple.
bool gaudi_q5_k_repack(int fd, const struct ggml_tensor * w, uint64_t & w_q, uint64_t & w_d,
                       uint64_t & w_m);

// host-side Q5_K decode + permutation: `src` is row-contiguous Q5_K (n rows of
// K/256 176-byte super-blocks {fp16 d; fp16 dmin; uint8_t scales[12];
// uint8_t qh[32]; uint8_t qs[128]}). dst_q byte (b*256 + 32s + m)*n_pad +
// blk*256 + pos holds the 5-bit code (nibble | qh bit << 4); dst_d / dst_m are
// the Q4_K planes.
void q5_k_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, uint8_t * dst_q,
                      uint16_t * dst_d, uint16_t * dst_m);

// create-or-get the IQ4_XS pair (K38): the Q4_0 nibble plane verbatim plus a
// f32 scale plane holding the *signed* d*(ls-32) per (row, 32-element block).
// The values come from kvalues_iq4nl, gathered through the shared LUT path.
bool gaudi_iq4_xs_repack(int fd, const struct ggml_tensor * w, uint64_t & w_q, uint64_t & w_d);

// host-side IQ4_XS decode + permutation: `src` is row-contiguous IQ4_XS (n rows
// of K/256 136-byte super-blocks {fp16 d; uint16_t scales_h; uint8_t
// scales_l[4]; uint8_t qs[128]}); dst_q is byte-for-byte the Q4_0 plane, dst_d
// is the N_pad x K/32 plane but f32 and signed.
void iq4_xs_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, uint8_t * dst_q,
                        float * dst_d);

// the 256-byte kvalues_iq4nl table (16 signed entries replicated 16x) the IQ4_XS
// kernel gathers; uploaded once per fd, 0 on failure
uint64_t gaudi_iq4_xs_lut(int fd);

// a 4-byte immutable scalar on the device (RMS_NORM's eps): uploaded once per
// distinct bit pattern and cached in the fd's arena, because TPC kernels only
// see tensors and the launcher has no scalar-parameter form. `state` is the
// owning backend's dispatch state (gaudi_dispatch_state above).
uint64_t gaudi_scalar_f32(ggml::gaudi::gaudi_dispatch_state & state, int fd, float v);
}  // namespace ggml::gaudi
