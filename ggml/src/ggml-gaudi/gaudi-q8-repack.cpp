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

// gaudi-q8-repack.cpp — the host-side Q8_0 weight permutation (q8_0-plan.md
// §3). Deliberately device-free: no hlthunk, no session, no ggml — just the
// byte layout — so the unit test links this file alone and pins the contract
// the TPC kernel reads.
//
// Contract:
//   src   row-contiguous ggml Q8_0: row r, block b -> { fp16 d; int8 qs[32] }
//         at byte (r*nb + b)*34, nb = K/32
//   dst_q byte k*N + blk*256 + p holds q_w of row blk*256 + (p>>2) + 64*((p>>1)&1) + 128*(p&1)
//   dst_d element b*N + row        holds that row's block-b fp16 scale
//
// The interleave is the inverse of the measured `v_i8_mac_x2_b` operand-to-lane
// map (lane L <- position p = 4*(L&63) + 2*((L>>7)&1) + ((L>>6)&1), pinned by
// kernels/tests/x2_probe_test.cpp): the x2 MAC deinterleaves its four operand
// windows, so storing row r at position 4*(r&63) + 2*((r>>7)&1) + ((r>>6)&1)
// puts the accumulator back in natural row order and one contiguous 256-lane
// store writes it. **All three quantized repacks (Q8_0, Q4_0, MXFP4) now use
// this formula** — they replaced the single-operand `mac.i8` map
// (2r / 2(r-128)+1) when their kernels moved to the x2 MAC. w_d is NOT
// interleaved — the kernel loads the scales at natural row indices and
// multiplies lanes directly. Getting that backwards produces plausible-but-wrong
// results everywhere.
//
// The weights stay at the full 8 bits: the x2 kernel accumulates a whole
// 32-element block in int32 (32 * 127 * 63 = 256032), so there is no wrap
// budget to trade away.

#include "gaudi-ops.h"

#include <cstring>

namespace ggml::gaudi {

void q8_0_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, int8_t * dst_q,
                      uint16_t * dst_d) {
    const uint32_t  nb = k / 32;
    const uint8_t * s  = (const uint8_t *) src;

    for (uint32_t row = 0; row < n; ++row) {
        const uint32_t blk = row / 256;
        const uint32_t loc = row % 256;
        // position inside the 256-byte weight window that the x2 MAC
        // deinterleaves back to lane `row`: lane L <- byte
        // 4*(L&63) + 2*((L>>7)&1) + ((L>>6)&1)
        const uint32_t  pos     = 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
        const uint8_t * blk_src = s + (size_t) row * nb * 34;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t * blk_data = blk_src + (size_t) b * 34;
            memcpy(&dst_d[(size_t) b * n_pad + row], blk_data, 2);  // fp16 scale, verbatim
            // blk_data[2 + kk] is the int8 of element b*32 + kk
            for (uint32_t kk = 0; kk < 32; ++kk) {
                dst_q[(size_t) (b * 32 + kk) * n_pad + blk * 256 + pos] = (int8_t) blk_data[2 + kk];
            }
        }
    }
}

// Q4_0 (N2): same 4-way row interleave as Q8_0, one packed byte per (row, 2
// weights) per 32-element block. ggml's block_q4_0 is {fp16 d; uint8_t
// qs[16]}, and dequantize_row_q4_0 reads qs[j] as element j (low nibble) and
// element j+16 (high nibble) — the two weights in one byte are 16 apart, NOT
// adjacent. The kernel therefore pairs x_q[k0+j] with the low nibble and
// x_q[k0+j+16] with the high one; this function only copies bytes.
void q4_0_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, uint8_t * dst_q,
                      uint16_t * dst_d) {
    const uint32_t  nb = k / 32;
    const uint8_t * s  = (const uint8_t *) src;

    for (uint32_t row = 0; row < n; ++row) {
        const uint32_t blk = row / 256;
        const uint32_t loc = row % 256;
        // same x2 inverse as Q8_0: accumulator lane L <- byte
        // 4*(L&63) + 2*((L>>7)&1) + ((L>>6)&1)
        const uint32_t pos = 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
        const uint8_t * blk_src = s + (size_t) row * nb * 18;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t * blk_data = blk_src + (size_t) b * 18;
            memcpy(&dst_d[(size_t) b * n_pad + row], blk_data, 2);  // fp16 scale, verbatim
            for (uint32_t j = 0; j < 16; ++j) {
                dst_q[(size_t) (b * 16 + j) * n_pad + blk * 256 + pos] = blk_data[2 + j];
            }
        }
    }
}

// MXFP4 (K19): ggml's block is {uint8_t e; uint8_t qs[16]} (17 B, QK=32) and
// dequantize_row_mxfp4 reads qs[j] as element j (low nibble) and element j+16
// (high nibble) with value = kvalues_fp4[nibble] * 2^(e-128). kvalues_fp4 is
// E2M1 *doubled*, i.e. the small integers {0,±1,±2,±3,±4,±6,±8,±12}: the whole
// 32-element block therefore chains in the x2 MAC's int32 accumulator
// (32*12*63 = 24192) and the int8 MAC serves MXFP4 with a 16-entry gather
// instead of a multiply.
//
// The packed plane is byte-identical to Q4_0's (same 4-way interleave), so only
// the scale plane and the value decode differ; the scale is f32 because
// 2^(e-128) can exceed fp16's range and the kernel then needs no f16->f32
// convert either.
void mxfp4_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, uint8_t * dst_q,
                       float * dst_d) {
    const uint32_t  nb = k / 32;
    const uint8_t * s  = (const uint8_t *) src;

    for (uint32_t row = 0; row < n; ++row) {
        const uint32_t  blk     = row / 256;
        const uint32_t  loc     = row % 256;
        // same x2 inverse as Q8_0/Q4_0
        const uint32_t  pos     = 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
        const uint8_t * blk_src = s + (size_t) row * nb * 17;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t * blk_data = blk_src + (size_t) b * 17;
            // ggml_e8m0_to_fp32_half, spelled out (ggml-impl.h): 0.5 * 2^(e-127)
            uint32_t bits;
            if (blk_data[0] < 2) {
                bits = 0x00200000u << blk_data[0];
            } else {
                bits = (uint32_t) (blk_data[0] - 1) << 23;
            }
            memcpy(&dst_d[(size_t) b * n_pad + row], &bits, 4);
            for (uint32_t j = 0; j < 16; ++j) {
                dst_q[(size_t) (b * 16 + j) * n_pad + blk * 256 + pos] = blk_data[1 + j];
            }
        }
    }
}

}  // namespace ggml::gaudi
