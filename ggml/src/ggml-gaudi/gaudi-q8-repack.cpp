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
namespace {
// f16 <-> f32 without ggml-impl.h: this file is the byte-layout contract and
// the unit test links it alone (only ggml.h is visible).
float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t       man  = h & 0x03FFu;
    uint32_t       bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            uint32_t e = 127 - 15 + 1;
            while ((man & 0x0400u) == 0) {
                man <<= 1;
                --e;
            }
            man &= 0x03FFu;
            bits = sign | (e << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

uint16_t f32_to_f16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    const uint16_t sign = (uint16_t) ((bits >> 16) & 0x8000u);
    int32_t        exp  = (int32_t) ((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t       man  = bits & 0x7FFFFFu;

    if (exp <= 0) {
        if (exp < -10) {
            return sign;
        }
        man |= 0x800000u;
        const uint32_t shift = (uint32_t) (14 - exp);
        uint32_t       half  = man >> shift;
        const uint32_t rem   = man & ((1u << shift) - 1u);
        const uint32_t mid   = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1u) != 0)) {
            half++;
        }
        return (uint16_t) (sign | half);
    }
    if (exp >= 31) {
        return (uint16_t) (sign | 0x7C00u);  // Q6_K scales are finite; saturate
    }
    man += 0x1000u + ((man >> 13) & 1u);  // round to nearest even
    if ((man & 0x800000u) != 0) {
        man = 0;
        if (++exp >= 31) {
            return (uint16_t) (sign | 0x7C00u);
        }
    }
    return (uint16_t) (sign | ((uint16_t) exp << 10) | (uint16_t) (man >> 13));
}
}  // namespace

// Q6_K (D1): the packed plane is one byte per element, the same 4-way row
// interleave as Q8_0 -- ggml's 256-element super-block is decoded here, not by
// the kernel. dequantize_row_q6_K's order: within each 128-element half, byte l
// of ql carries element l (low nibble) and l+64 (high nibble), ql[l+32] carries
// l+32 / l+96, and qh[l]'s four 2-bit fields are the high bits of those four.
// The byte written is the RAW 6-bit code (0..63): the -32 zero point rides in
// the kernel's `v_i8_mac_x2_zp_b`, exactly as Q4_0's -8 does. The int8 sub-scale
// is one per 16 *consecutive* elements, so this function folds the super-block
// half d into the scale plane and the kernel multiplies each 16-element int32
// dot by one fp16. That f16 round of d * sc is the one numeric cost (2^-11
// relative per sub-block, ~1e-7 NMSE against the f32 reference), paid once per
// weight load.
void q6_k_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, int8_t * dst_q,
                      uint16_t * dst_d) {
    const uint32_t  nb = k / 256;  // 256-element super-blocks
    const uint8_t * s  = (const uint8_t *) src;

    for (uint32_t row = 0; row < n; ++row) {
        const uint32_t blk = row / 256;
        const uint32_t loc = row % 256;
        const uint32_t pos = 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
        const uint8_t * blk_src = s + (size_t) row * nb * 210;  // sizeof(block_q6_K)
        for (uint32_t b = 0; b < nb; ++b) {
            // block_q6_K is {ql[128]; qh[64]; scales[16]; d} -- d is LAST,
            // unlike Q4_0/Q8_0 where it leads the block.
            const uint8_t * blk_data = blk_src + (size_t) b * 210;
            const uint8_t * ql       = blk_data;
            const uint8_t * qh       = ql + 128;
            const int8_t  * sc       = (const int8_t *) (qh + 64);

            uint16_t d_bits;
            memcpy(&d_bits, blk_data + 208, 2);
            const float d = f16_to_f32(d_bits);

            for (uint32_t half = 0; half < 2; ++half) {
                for (uint32_t l = 0; l < 32; ++l) {
                    const uint8_t high = qh[half * 32 + l];
                    for (uint32_t q = 0; q < 4; ++q) {
                        const uint32_t ql_idx = half * 64 + l + ((q & 1) ? 32u : 0u);
                        const uint32_t nib    = (q >= 2) ? (ql[ql_idx] >> 4) : (ql[ql_idx] & 0x0F);
                        const uint32_t hi2    = (high >> (2 * q)) & 3;
                        const uint32_t kk     = half * 128 + q * 32 + l;
                        dst_q[(size_t) (b * 256 + kk) * n_pad + blk * 256 + pos] =
                            (int8_t) (nib | (hi2 << 4));
                    }
                }
            }

            for (uint32_t sb = 0; sb < 16; ++sb) {
                dst_d[(size_t) (b * 16 + sb) * n_pad + row] = f32_to_f16(d * (float) sc[sb]);
            }
        }
    }
}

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
