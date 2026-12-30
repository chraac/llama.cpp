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

// gaudi-repack.cpp — the one home for the weight-repack plane: the host-side
// byte permutations AND the device-side repack plane cache.
//
// The host half is deliberately device-free (no hlthunk, no session, no ggml
// internals — just the byte layout), so `test-gaudi-q8-repack` links this file
// with GAUDI_REPACK_HOST_ONLY and pins the contract the TPC kernels read.
// Everything below the host routines — the device cache, the public wrappers
// and the non-GNU stubs — is compiled out of that host-only test.
// The host-side Q8_0 weight permutation (q8_0-plan.md §3). Deliberately
// device-free: no hlthunk, no session, no ggml — just the byte layout — so the
// unit test links the host half alone and pins the contract the TPC kernel
// reads.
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
#include "gaudi-moe-id.h"
#include "gaudi-repack.h"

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

// Q4_0 blk128 (h223): the plane for the 128-row-block / 512-row-item body
// (gemv_q4_0_blk128shuf). Same byte volume as q4_0_repack_host, a
// different permutation. The k layout changes to 4 CONSECUTIVE k per chunk
// (h222 §"Plan corrections" 1), so the two nibbles of a byte are adjacent k,
// not k / k+16 — that is what lets one packed activation vector feed four
// row blocks through v_i8_shuffle_b.
//
// Per (512-row item, 32-k block) the chunk is 8192 B = [bi 0..3][cc 0..7][256 B];
// each 256-B chunk holds 128 rows x 2 packed bytes:
//   position 2r      = row (128*bi + r) byte 2cc      (k 4cc,   4cc+1)
//   position 2r + 1  = row (128*bi + r) byte 2cc + 1  (k 4cc+2, 4cc+3)
// The acc16 operand map is lane = 128*(p&1) + (p>>1), so position 2r folds to
// accumulator lane r and position 2r+1 to lane 128+r; the body's fold
// (ia.v1 + ia.v2 = lane r + lane 128+r) then sums all four consecutive k of
// row r. So byte 2cc = code(4cc) | code(4cc+1) << 4 and
// byte 2cc+1 = code(4cc+2) | code(4cc+3) << 4, where code(e) is ggml's raw
// q4_0 code (dequant = (code - 8) * d; the -8 is the kernel's zp immediate).
// Flat q index: item*(nb*8192) + b*8192 + bi*2048 + cc*256 + 2r (+1).
// n_pad must be a 512-row multiple (RB=4); rows [n, n_pad) stay zero.
void q4_0_blk128_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, uint8_t * dst_q,
                             uint16_t * dst_d) {
    const uint32_t  nb = k / 32;
    const uint8_t * s  = (const uint8_t *) src;

    for (uint32_t row = 0; row < n; ++row) {
        const uint32_t item = row / 512;  // 512-row item (kernel rb)
        const uint32_t loc  = row % 512;
        const uint32_t bi   = loc / 128;  // row block within the item
        const uint32_t r    = loc % 128;  // row within the block
        const uint8_t * blk_src = s + (size_t) row * nb * 18;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t * blk_data = blk_src + (size_t) b * 18;
            memcpy(&dst_d[(size_t) b * n_pad + row], blk_data, 2);  // fp16 scale, verbatim
            const uint8_t * qs = blk_data + 2;
            const size_t base = (size_t) item * (nb * 8192) + (size_t) b * 8192 + (size_t) bi * 2048;
            for (uint32_t cc = 0; cc < 8; ++cc) {
                // element e = 4cc..4cc+3; ggml keeps e<16 in the low nibble of
                // qs[e] and e>=16 in the high nibble of qs[e-16].
                const uint8_t * q = (cc < 4) ? (qs + 4 * cc) : (qs + 4 * cc - 16);
                const int       sh = (cc < 4) ? 0 : 4;
                const uint8_t c0 = (uint8_t) ((q[0] >> sh) & 0x0F);  // element 4cc
                const uint8_t c1 = (uint8_t) ((q[1] >> sh) & 0x0F);  // element 4cc+1
                const uint8_t c2 = (uint8_t) ((q[2] >> sh) & 0x0F);  // element 4cc+2
                const uint8_t c3 = (uint8_t) ((q[3] >> sh) & 0x0F);  // element 4cc+3
                const size_t  off = base + (size_t) cc * 256 + 2 * r;
                dst_q[off]     = (uint8_t) (c0 | (c1 << 4));
                dst_q[off + 1] = (uint8_t) (c2 | (c3 << 4));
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

// Q4_K (D1): the first *affine* type the backend carries. ggml's block is
// {ggml_half d; ggml_half dmin; uint8_t scales[12]; uint8_t qs[128]} = 144 B
// for QK_K = 256 — d and dmin LEAD the block (Q6_K's d is last). Each of the 8
// 32-element sub-blocks owns a 6-bit scale and a 6-bit min, packed
// interleaved across the 12 bytes (get_scale_min_k4's layout, spelled out
// below because the reference is a static inline in ggml-quants.c), and the
// dequant is `d*sc*q - dmin*m` with q unsigned in [0,15].
//
// Two planes come out of the host decode: `d * sc6` and `dmin * m6`, both fp16
// per (row, 32-element sub-block). The kernel multiplies the int8 dot by the
// first and **subtracts the second times the activation's own block sum** —
// the min is per row and per block, so it cannot ride in the MAC's immediate
// bias (the Q4_0/Q6_K form), and the sum is why Q4_K has a quantizer variant
// that emits one f32 per block.
//
// The nibble plane is Q4_0's byte layout: byte `s*16 + j` carries element
// `32s + j` in the low nibble and `32s + j + 16` in the high one, so the x2
// MAC's two products are two elements of the SAME sub-block and one int32
// accumulator covers it. ggml stores the pair (j, j+32) — two *different*
// sub-blocks — so this function re-pairs them; copying the byte verbatim
// would put two sub-blocks under one scale.
namespace {
// get_scale_min_k4 (ggml-quants.c): 12 bytes hold 8 scales then 8 mins, with
// the high 4 bits of scales[4..7] living in the high 2 bits of scales[0..3].
void q4_k_scale_min(uint32_t j, const uint8_t * q, uint8_t & sc, uint8_t & m) {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = (uint8_t) ((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m  = (uint8_t) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}
}  // namespace

void q4_k_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, uint8_t * dst_q,
                      uint16_t * dst_d, uint16_t * dst_m) {
    const uint32_t  nsuper = k / 256;  // QK_K super-blocks
    const uint8_t * s      = (const uint8_t *) src;

    for (uint32_t row = 0; row < n; ++row) {
        const uint32_t  blk     = row / 256;
        const uint32_t  loc     = row % 256;
        const uint32_t  pos     = 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
        const uint8_t * blk_src = s + (size_t) row * nsuper * 144;
        for (uint32_t b = 0; b < nsuper; ++b) {
            const uint8_t * blk_data = blk_src + (size_t) b * 144;
            uint16_t        d_bits, dmin_bits;
            memcpy(&d_bits, blk_data, 2);
            memcpy(&dmin_bits, blk_data + 2, 2);
            const float     d      = f16_to_f32(d_bits);
            const float     dmin   = f16_to_f32(dmin_bits);
            const uint8_t * scales = blk_data + 4;
            const uint8_t * qs     = blk_data + 16;

            for (uint32_t sb = 0; sb < 8; ++sb) {
                uint8_t sc6, m6;
                q4_k_scale_min(sb, scales, sc6, m6);
                const uint32_t s_abs = b * 8 + sb;
                dst_d[(size_t) s_abs * n_pad + row] = f32_to_f16(d * (float) sc6);
                dst_m[(size_t) s_abs * n_pad + row] = f32_to_f16(dmin * (float) m6);

                // sub-block pair t owns qs bytes [32t, 32t+32); the even
                // sub-block is the LOW nibble of each byte, the odd one the
                // HIGH nibble, and byte l is element 32*sb + l
                const uint32_t t     = sb / 2;
                const uint32_t shift = (sb & 1) ? 4u : 0u;
                for (uint32_t j = 0; j < 16; ++j) {
                    const uint8_t lo = (uint8_t) ((qs[32 * t + j] >> shift) & 0x0F);
                    const uint8_t hi = (uint8_t) ((qs[32 * t + j + 16] >> shift) & 0x0F);
                    dst_q[(size_t) (s_abs * 16 + j) * n_pad + blk * 256 + pos] =
                        (uint8_t) (lo | (hi << 4));
                }
            }
        }
    }
}

// Q5_K (K37): Q4_K's affine split with 5-bit codes. ggml's block is
// {ggml_half d; ggml_half dmin; uint8_t scales[12]; uint8_t qh[32];
//  uint8_t qs[128]} = 176 B for QK_K = 256, i.e. the same 6-bit scale/min
// packing (get_scale_min_k4) and the same 32-element sub-blocks; the code is
// `nibble | (qh bit << 4)` with q unsigned in [0,31], so the device arithmetic
// is Q4_K's `d*sc*q - dmin*m` unchanged.
//
// Where the fifth bit lives: qh has one bit per element, but not in element
// order. For the 64-element group g (g = 0..3 per super-block), dequant reads
//   element 64g + l      (l < 32)  = qs[32g + l] low  nibble | qh[l] bit 2g
//   element 64g + 32 + l          = qs[32g + l] high nibble | qh[l] bit 2g+1
// so sub-block s = 2g + p reads nibble plane p of qs bytes [32g, 32g+32) and
// qh bit (2g+p). ggml pairs (element, element+32) in one qs byte -- two
// *different* sub-blocks -- so this function re-pairs to (j, j+16) exactly as
// Q4_K does, through a one-byte-per-element plane: the codes are 5 bits and a
// packed plane (nibbles + a bit plane) would need the bit folded in the kernel.
// The byte plane is 1 B/elt = 1.45x the GGUF (the Q6_K precedent), paid for by
// one load and zero unpack ALU per element.
void q5_k_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, uint8_t * dst_q,
                      uint16_t * dst_d, uint16_t * dst_m) {
    const uint32_t  nsuper = k / 256;  // QK_K super-blocks
    const uint8_t * s      = (const uint8_t *) src;

    for (uint32_t row = 0; row < n; ++row) {
        const uint32_t  blk     = row / 256;
        const uint32_t  loc     = row % 256;
        const uint32_t  pos     = 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
        const uint8_t * blk_src = s + (size_t) row * nsuper * 176;
        for (uint32_t b = 0; b < nsuper; ++b) {
            const uint8_t * blk_data = blk_src + (size_t) b * 176;
            uint16_t        d_bits, dmin_bits;
            memcpy(&d_bits, blk_data, 2);
            memcpy(&dmin_bits, blk_data + 2, 2);
            const float     d      = f16_to_f32(d_bits);
            const float     dmin   = f16_to_f32(dmin_bits);
            const uint8_t * scales = blk_data + 4;
            const uint8_t * qh     = blk_data + 16;
            const uint8_t * qs     = blk_data + 48;

            for (uint32_t sb = 0; sb < 8; ++sb) {
                uint8_t sc6, m6;
                q4_k_scale_min(sb, scales, sc6, m6);
                const uint32_t s_abs = b * 8 + sb;
                dst_d[(size_t) s_abs * n_pad + row] = f32_to_f16(d * (float) sc6);
                dst_m[(size_t) s_abs * n_pad + row] = f32_to_f16(dmin * (float) m6);

                // sub-block 2g reads the low nibble plane, 2g+1 the high one;
                // both read qh bit 2g+p, one bit per element
                const uint32_t g     = sb / 2;
                const uint32_t shift = (sb & 1) ? 4u : 0u;
                const uint32_t bit   = 2 * g + (sb & 1);
                for (uint32_t m = 0; m < 32; ++m) {
                    const uint8_t nib = (uint8_t) ((qs[32 * g + m] >> shift) & 0x0F);
                    const uint8_t hi  = (uint8_t) ((qh[m] >> bit) & 1);
                    // element 32*sb + m, one byte per element, x2-interleaved
                    dst_q[(size_t) (s_abs * 32 + m) * n_pad + blk * 256 + pos] =
                        (uint8_t) (nib | (hi << 4));
                }
            }
        }
    }
}

// IQ4_XS (K38): a *non-affine* 4-bit code book. ggml's block is
// {ggml_half d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]} =
// 136 B per 256 elements; per 32-element sub-block ib the 6-bit scale is
//   ls = (scales_l[ib/2] >> 4*(ib%2) & 0xf) | ((scales_h >> 2*ib) & 3) << 4
// and the weight scale is `d * (ls - 32)` -- SIGNED, a negative dl is legal and
// must not be clamped.
//
// The nibble pairing is already the kernel's: qs byte 16*ib + j holds element
// 32*ib + j in the low nibble and 32*ib + j + 16 in the high one, verbatim
// Q4_0. So the packed plane is byte-for-byte Q4_0's repack layout and only the
// scale plane differs (f32, because dl is an arbitrary signed product and the
// kernel wants f32 anyway -- the MXFP4 form). The values themselves come from
// the 16-entry kvalues_iq4nl table, uploaded once per fd as a 256-byte
// replicated LUT and gathered by the i8 SHUFFLE, exactly like MXFP4's E2M1.
void iq4_xs_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, uint8_t * dst_q,
                        float * dst_d) {
    const uint32_t  nsuper = k / 256;
    const uint8_t * s      = (const uint8_t *) src;

    for (uint32_t row = 0; row < n; ++row) {
        const uint32_t  blk     = row / 256;
        const uint32_t  loc     = row % 256;
        const uint32_t  pos     = 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
        const uint8_t * blk_src = s + (size_t) row * nsuper * 136;
        for (uint32_t b = 0; b < nsuper; ++b) {
            const uint8_t * blk_data = blk_src + (size_t) b * 136;
            uint16_t        d_bits, sh;
            memcpy(&d_bits, blk_data, 2);
            memcpy(&sh, blk_data + 2, 2);
            const float     d  = f16_to_f32(d_bits);
            const uint8_t * sl = blk_data + 4;
            const uint8_t * qs = blk_data + 8;

            for (uint32_t ib = 0; ib < 8; ++ib) {
                const uint32_t ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                                    (((sh >> (2 * ib)) & 0x3) << 4);
                dst_d[(size_t) (b * 8 + ib) * n_pad + row] = d * (float) ((int) ls - 32);
                for (uint32_t j = 0; j < 16; ++j) {
                    dst_q[(size_t) ((b * 8 + ib) * 16 + j) * n_pad + blk * 256 + pos] =
                        qs[16 * ib + j];
                }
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

// h1408: per-expert repack of one [K, N] slice of a 3-D quantized expert
// weight. Same host permutations as the dense 2-D repackers; the slice's byte
// offset is the tensor's own nb[2] stride (m_v padding between experts is the
// stride), so the builder honours the op view's geometry. Pure host code
// (device-free, unit-testable with GAUDI_REPACK_HOST_ONLY).
bool moe_expert_repack_host(ggml_type type, const void * src_base, size_t expert_stride, uint32_t expert,
                            uint32_t k, uint32_t n, std::vector<uint8_t> & w_q,
                            std::vector<uint8_t> & w_d, std::vector<uint8_t> & w_m,
                            uint32_t & n_pad) {
    ggml::gaudi::moe::expert_repack_spec spec;
    if (src_base == nullptr || !ggml::gaudi::moe::expert_repack_spec_of(type, k, n, &spec)) {
        return false;
    }
    const uint8_t * slice =
        static_cast<const uint8_t *>(src_base) + static_cast<size_t>(expert) * expert_stride;
    n_pad = spec.n_pad;
    try {
        w_q.assign(spec.wq_bytes, 0);
        w_d.assign(spec.wd_bytes, 0);
        w_m.assign(spec.wm_bytes, 0);
    } catch (const std::exception &) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_Q8_0:
            q8_0_repack_host(slice, k, n, spec.n_pad, reinterpret_cast<int8_t *>(w_q.data()),
                             reinterpret_cast<uint16_t *>(w_d.data()));
            break;
        case GGML_TYPE_Q4_0:
            q4_0_repack_host(slice, k, n, spec.n_pad, w_q.data(), reinterpret_cast<uint16_t *>(w_d.data()));
            break;
        case GGML_TYPE_Q6_K:
            q6_k_repack_host(slice, k, n, spec.n_pad, reinterpret_cast<int8_t *>(w_q.data()),
                             reinterpret_cast<uint16_t *>(w_d.data()));
            break;
        case GGML_TYPE_Q4_K:
            q4_k_repack_host(slice, k, n, spec.n_pad, w_q.data(), reinterpret_cast<uint16_t *>(w_d.data()),
                             reinterpret_cast<uint16_t *>(w_m.data()));
            break;
        case GGML_TYPE_Q5_K:
            q5_k_repack_host(slice, k, n, spec.n_pad, w_q.data(), reinterpret_cast<uint16_t *>(w_d.data()),
                             reinterpret_cast<uint16_t *>(w_m.data()));
            break;
        case GGML_TYPE_IQ4_XS:
            iq4_xs_repack_host(slice, k, n, spec.n_pad, w_q.data(), reinterpret_cast<float *>(w_d.data()));
            break;
        case GGML_TYPE_MXFP4:
            mxfp4_repack_host(slice, k, n, spec.n_pad, w_q.data(), reinterpret_cast<float *>(w_d.data()));
            break;
        default:
            return false;
    }
    return true;
}

}  // namespace ggml::gaudi

// ---------------------------------------------------------------------------
// The device-side repack plane cache.
//
// Everything below needs the launcher stack (hlthunk + the copy session), so
// it is absent from the host-only unit test and from non-GNU library builds.
// ---------------------------------------------------------------------------
#if !defined(GAUDI_REPACK_HOST_ONLY)

#include "ggml-impl.h"

#if defined(__GNUC__) || defined(__clang__)

#include "gaudi-backend-knobs.h"
#include "gaudi-hlthunk-session.h"
#include "gaudi-hlthunk-shim.h"
#include "gaudi-moe-slot-quant.h"
#include "gaudi-prof.h"
#include "gaudi-scal-operands.h"  // h738: seam-on repack chunks from global_hbm

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

// Debug knobs arrive through docker compose, which forwards unset variables as
// EMPTY STRINGS — a presence check is not an "is enabled" check. Every
// GGML_GAUDI_* flag read in this file must go through this.
static bool env_on(const char * name) {
    const char * v = ggml::gaudi::knob_getenv(name);  // h1266: registry (device half)
    return v != nullptr && v[0] != '\0';
}

namespace {

// D17: the plane/arena types are public (gaudi-ops.h) — the buffer impl owns
// the per-tensor extras and the device object owns the arena.
using ggml::gaudi::gaudi_arena;
using ggml::gaudi::gaudi_tensor_extra;
using ggml::gaudi::repack_alloc;
using ggml::gaudi::repack_arena;
using ggml::gaudi::repack_entry;

// Gaudi2 rounds EVERY hlthunk_device_memory_alloc up to the DRAM page size
// (768 MiB: `supports_user_set_page_size` is Gaudi3-only, so passing a page
// size is ignored). One device buffer per repacked weight therefore costs
// 768 MiB each — the first e2e run exhausted the 96 GiB card after 58 weights
// (h4-notes §15). Repacks sub-allocate from a bump arena instead (repack_arena,
// gaudi-ops.h): one 768 MiB chunk at a time, entries never individually
// unmapped. D17: the arena lives on the per-device object, not in a file-scope
// map.

// D17: the repack planes live on the tensor itself (gaudi_tensor_extra on
// tensor->extra), created by the buffer's init_tensor and owned by the buffer
// impl. No file-scope map keys on the tensor pointer any more — the pointer is
// the identity, so the entry rides with it. h266: the Q4_0 block-128 plane is a
// SECOND plane for the SAME weight tensor (the natural plane serves the >= 4
// column prefill tile and the D4 gate/up pair; decode reads blk128), so one
// extra carries both, and every stale check / forget touches both.
// h271: the packed activation-plane cache is NOT here — it is context-scoped on
// gaudi_dispatch_state (below), because its key is (fd, bytes, activation).
// h271: persistent device buffers for the packed activation plane, keyed by
// (fd, byte size, activation tensor). The plane is 32x the int8 codes (one
// 256-B vector per 8 k, each byte replicated 32x), so a decode shape asks for
// 32*k bytes. They ride the repack arena; the arena owns the lifetime (until
// the fd closes).
//
// The key MUST identify the activation, not just its size. h270 keyed on
// (fd, bytes) so every same-k activation shared one plane and overwrote it per
// dispatch. That is harmless when the dispatches are serialized, but the
// launcher's address-range dependencies operate on the union of all operand
// ranges: a GEMV reading the shared plane was ordered behind every quantizer
// that had written it, and every quantizer behind every GEMV that had read it,
// chaining unrelated activations (quant -> gemv -> quant -> gemv).
//
// h271 measured that chain on the card: per-activation keys removed 36 of
// ~3.5k edges, left the submission census at 759/990, and did not move the
// llama-cli rate. The chain was already carried by the D6 x_q/x_d scratch
// (shared by size by design), and the extra submissions turned out to be a
// one-time cost, not per-token ordering. The key is kept because two live
// activations must never alias one plane.
//
// The activation tensor pointer is the D6 identity and is stable: h272's card
// census shows the map settling at 48 entries and staying there from 2 to 64
// generated tokens (0 shape / cap / alloc failures, 0 call-site fallbacks).
// The cap is a safety net against a pathological allocator: at the cap this
// returns 0, the existing "natural plane + shipped body" fallback.
//
// h272/D17: the map itself lives on gaudi_dispatch_state (gaudi-ops.h), so its
// keys and the arena VAs die with the owning context instead of accumulating
// process-wide to the cap. The alias and cap stay here.
using blk128_act_key = std::tuple<int, size_t, const ggml_tensor *>;
constexpr size_t kBlk128ActPlaneMax = 4096;
// the driver's device-allocation granularity, or 0 when it does not round
// (the CI stub and older drivers report no default page size)
uint64_t device_alloc_granule(int fd) {
    struct hlthunk_hw_ip_info hw_ip;
    if (hlthunk_get_hw_ip_info(fd, &hw_ip) == 0 && hw_ip.device_mem_alloc_default_page_size != 0) {
        return hw_ip.device_mem_alloc_default_page_size;
    }
    return 0;
}

void repack_release_allocs(int fd, std::vector<repack_alloc> allocs) {
    for (auto & a : allocs) {
        if (a.arena) {
            continue;  // part of an arena chunk; freed when the fd closes
        }
        if (a.va != 0) {
            hlthunk_memory_unmap(fd, a.va);
        }
        if (a.handle != 0) {
            hlthunk_device_memory_free(fd, a.handle);
        }
    }
}

// L10: how many times any plane has been created or released. A prepared pass may
// only be stored when its build created none (a build that creates one has a side
// effect a replay would skip -- the gate's quantized-weight failures), and every
// stored pass is invalidated when this moves (a freed plane's VA can be re-used).
// Declared here, before its first use in repack_release(); gaudi_repack_generation()
// below reads it through the enclosing namespace.
uint64_t repack_generation_v = 0;

void repack_release(int fd, repack_entry & e) {
    repack_release_allocs(fd, e.allocs);
    e = repack_entry{};
    repack_generation_v++;  // L10: a plane VA may now be re-used
}
// D17: the per-tensor repack planes. `extra` is a raw ggml slot the buffer's
// init_tensor fills for every tensor it owns (device buffers only); a null here
// means the tensor is not in a device buffer this backend manages (a host
// weight, a CPU-buffer test tensor), and the caller takes its fallback path.
gaudi_tensor_extra * tensor_extra(const ggml_tensor * t) {
    return static_cast<gaudi_tensor_extra *>(t->extra);
}

// A hit needs the entry AND the same source VA: a rewritten tensor is stale.
bool natural_hit(const gaudi_tensor_extra * ex, const ggml_tensor * w) {
    return ex != nullptr && ex->has_natural && ex->natural.src == (uint64_t) w->data;
}

bool blk128_hit(const gaudi_tensor_extra * ex, const ggml_tensor * w) {
    return ex != nullptr && ex->has_blk128 && ex->blk128.src == (uint64_t) w->data;
}

// release and clear one plane (caller holds ar.mu). A null extra / absent plane
// is a no-op. The arena's live_entries is the release guard: every weight
// plane that points into the arena is counted while it exists.
void entry_clear(gaudi_arena & ar, repack_entry & e, bool & has, int fallback_fd) {
    if (!has) {
        return;
    }
    repack_release(e.fd >= 0 ? e.fd : fallback_fd, e);
    e   = repack_entry{};
    has = false;
    if (ar.arena.live_entries > 0) {
        --ar.arena.live_entries;
    }
}

// install a freshly built plane (caller holds ar.mu and has cleared the old one)
void entry_set(gaudi_arena & ar, repack_entry & e, bool & has, repack_entry ne) {
    e   = std::move(ne);
    has = true;
    ++ar.arena.live_entries;
}

// one warning per process when a weight arrives without a repack slot: the
// caller falls back, so this is informational, not fatal.
void no_repack_slot(const ggml_tensor * w) {
    static bool warned = false;
    if (!warned) {
        warned = true;
        GGML_LOG_WARN("ggml-gaudi: weight %s has no repack slot (not in a device buffer) — "
                      "using the fallback path\n",
                      w != nullptr ? w->name : "(null)");
    }
}

// drop (and free) the natural plane for w — a stale entry if the tensor was
// rewritten, or the entry being replaced (caller holds ar.mu)
void repack_drop(gaudi_arena & ar, int fd, const ggml_tensor * w) {
    gaudi_tensor_extra * ex = tensor_extra(w);
    if (ex == nullptr) {
        return;
    }
    entry_clear(ar, ex->natural, ex->has_natural, fd);
}
}  // namespace

namespace ggml::gaudi {
// Exposed to gaudi-ops.cpp (declared in gaudi-repack.h): the arena sub-allocator
// the non-repack immutable-plane helpers (scalar_f32 / rope tables) still use,
// and the f16 prefill-GEMM transpose the dispatch calls directly.
// device allocation + mapping for a repack copy, sub-allocated from the
// device's bump arena; empty on failure. Caller holds ar.mu.
uint64_t gaudi_repack_generation() {
    return repack_generation_v;
}

// h1479 L3: a plane created outside the weight repack helpers (the decode
// conv-update weight copy in gaudi-ops.cpp) still stamps the generation.
void gaudi_repack_note_plane() {
    repack_generation_v++;
}

repack_alloc repack_alloc_device(gaudi_arena & ar, int fd, size_t bytes, size_t reserve, bool place) {
    // 256 B alignment keeps the tensor-unit address math and the bulk-store
    // offsets happy for every plane the kernels read
    bytes = (bytes + 255) & ~(size_t) 255;
    if (bytes == 0) {
        bytes = 256;
    }

    const uint64_t granule = device_alloc_granule(fd);
    repack_arena & arena   = ar.arena;

    // h738: seam-on the chunk comes from scal's global_hbm pool on a fixed
    // 1 MiB granule (the driver's page rounding is the hlthunk path's concern);
    // seam-off both the granule and the two hlthunk calls are unchanged. The
    // non-creating peek keeps the seam-off path free of any session side effect
    // (a live shim implies a live session, so peek finds it when it matters).
    hlthunk_session *            sess = gaudi_session_peek(fd);
    ggml::gaudi::scal_operands * scal = sess != nullptr ? sess->scal() : nullptr;

    // a chunk is one driver allocation: a whole page when the device rounds,
    // otherwise just enough to amortize the ioctl
    const uint64_t chunk =
        scal != nullptr    ? std::max<uint64_t>(bytes, 1u << 20)
        : granule != 0     ? (bytes + granule - 1) / granule * granule
                           : std::max<uint64_t>(bytes, 1u << 20);

    // h1335 Item 3: placement is engaged only on the seam-on route (the
    // global_hbm pool), with the arena flag on (read once in the device
    // constructor), for a request that fits one placement cycle. Everything
    // else keeps the bump-allocation path byte for byte.
    const bool placed = place && scal != nullptr && arena.place_weights &&
                        bytes + reserve <= ggml::gaudi::kRepackPlacePeriod;

    if (placed || arena.chunks.empty() || arena.used + bytes > arena.chunks.back().size) {
        repack_alloc c;
        if (placed) {
            // a placed chunk always starts fresh: allocate the usable size plus
            // one full period of slack, then move the start to the next phase
            // address inside that allocation. The unused prefix/suffix stays
            // owned by the chunk's scal handle and is freed with it.
            const uint64_t chunk_total = std::max<uint64_t>(bytes, 1u << 20) + reserve;
            const uint64_t alloc_bytes = chunk_total + ggml::gaudi::kRepackPlacePeriod;
            c.scal_buff = scal->alloc(ggml::gaudi::scal_operands::pool::global_hbm, alloc_bytes, &c.va,
                                      "repack");
            if (c.scal_buff == nullptr || c.va == 0) {
                // fall back once to the unpadded chunk size; the model must
                // still load
                arena.place_fallbacks++;
                fprintf(stderr,
                        "ggml-gaudi: repack placement: padded allocation of %llu B failed -- retrying "
                        "unpadded\n",
                        (unsigned long long) alloc_bytes);
                c = repack_alloc{};
                c.scal_buff = scal->alloc(ggml::gaudi::scal_operands::pool::global_hbm, chunk_total, &c.va,
                                          "repack");
                if (c.scal_buff == nullptr || c.va == 0) {
                    return repack_alloc{};
                }
                c.size = chunk_total;
            } else {
                const uint64_t period = ggml::gaudi::kRepackPlacePeriod;
                const uint64_t move   = (ggml::gaudi::kRepackPlacePhase + period - c.va % period) % period;
                c.va += move;
                c.size = chunk_total;
                arena.placed_chunks++;
                if (arena.placed_chunks == 1) {
                    fprintf(stderr, "repack placement: first chunk %llu B at 0x%llx, pad %llu\n",
                            (unsigned long long) chunk_total, (unsigned long long) c.va,
                            (unsigned long long) period);
                }
            }
            arena.chunks.push_back(c);
            arena.used = 0;
        } else {
            c.size = chunk;
            if (scal != nullptr) {
                c.scal_buff = scal->alloc(ggml::gaudi::scal_operands::pool::global_hbm, chunk, &c.va, "repack");
                if (c.scal_buff == nullptr || c.va == 0) {
                    return repack_alloc{};
                }
            } else {
                c.handle = hlthunk_device_memory_alloc(fd, chunk, 0, /*contiguous*/ true, false);
                if (c.handle != 0) {
                    c.va = hlthunk_device_memory_map(fd, c.handle, 0);
                }
                if (c.va == 0) {
                    if (c.handle != 0) {
                        hlthunk_device_memory_free(fd, c.handle);
                    }
                    return repack_alloc{};
                }
            }
            arena.chunks.push_back(c);
            arena.used = 0;
        }
    }

    repack_alloc out;
    out.va    = arena.chunks.back().va + arena.used;
    out.arena = true;
    arena.used += bytes;
    repack_generation_v++;  // L10: a new plane VA exists
    return out;
}
// h133: f16 N-fastest repack for the token-tile prefill GEMM. The kernel's
// 128-lane weight load walks dim0, so the ggml {K, N} f16 tensor is transposed
// to {N, K} exactly as the f32 K5 repack does (same one-time cache entry, same
// bump arena). Two bytes per element, so a 1B model's largest plane is ~1 GiB
// of host traffic once per process.
//
// The 16-bit tensor load is the LD_TNSR "unpack" form (gemv_f16's comment):
// the two 64-lane halves of a half128 are the element's EVEN and ODD dim0
// offsets, not its two contiguous halves -- low lane j = element 2j, high lane
// j = element 2j+1 (measured by the sim's LaneMap case: 0 2 4 ... / 1 3 5 ...).
// The GEMM wants low lane j = row j and high lane j = row 64+j of each 128-row
// block so its two 64-lane stores land on contiguous output rows, so the
// repack writes row j at element 2j and row 64+j at element 2j+1.
uint64_t f16_repack_ensure(gaudi_arena & ar, int fd, const ggml_tensor * w) {
    std::lock_guard<std::mutex> lock(ar.mu);

    gaudi_tensor_extra * ex = tensor_extra(w);
    if (ex == nullptr) {
        no_repack_slot(w);
        return 0;
    }
    if (natural_hit(ex, w)) {
        return ex->natural.allocs[0].va;
    }
    repack_drop(ar, fd, w);  // stale copy of a rewritten tensor, if any

    const uint32_t k     = (uint32_t) w->ne[0];
    const uint32_t n     = (uint32_t) w->ne[1];
    const size_t   count = (size_t) k * n;
    const size_t   bytes = count * sizeof(uint16_t);
    if (ggml_nbytes(w) != bytes || (n % 128) != 0) {
        GGML_LOG_ERROR("ggml-gaudi: f16 repack: unexpected tensor size (%zu vs %zu) or N %% 128 != 0 (%u)\n",
                       ggml_nbytes(w), bytes, n);
        return 0;
    }

    ggml::gaudi::hlthunk_session & s = ggml::gaudi::gaudi_session_for_fd(fd);

    std::vector<uint16_t> src(count);
    if (!s.copy_d2h(src.data(), (uint64_t) w->data, bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: f16 repack: reading the weight back failed\n");
        return 0;
    }
    std::vector<uint16_t> dst(count);
    for (uint32_t rb = 0; rb < n; rb += 128) {
        for (uint32_t j = 0; j < 64; j++) {
            const uint32_t lo_row = rb + j;        // low lane j  -> output row rb+j
            const uint32_t hi_row = rb + 64 + j;   // high lane j -> output row rb+64+j
            const uint32_t lo_dst = rb + 2 * j;    // element the low lane reads
            const uint32_t hi_dst = rb + 2 * j + 1;  // element the high lane reads
            for (uint32_t kk = 0; kk < k; kk++) {
                dst[(size_t) lo_dst + (size_t) kk * n] = src[(size_t) lo_row * k + kk];
                dst[(size_t) hi_dst + (size_t) kk * n] = src[(size_t) hi_row * k + kk];
            }
        }
    }
    std::vector<uint16_t>().swap(src);

    repack_alloc a = repack_alloc_device(ar, fd, bytes);
    if (a.va == 0) {
        GGML_LOG_WARN("ggml-gaudi: f16 repack: %.1f MiB allocation failed — using the CPU path\n",
                      bytes / 1024.0 / 1024.0);
        return 0;
    }
    if (!s.copy_h2d(a.va, dst.data(), bytes)) {
        GGML_LOG_WARN("ggml-gaudi: f16 repack: upload failed — using the CPU path\n");
        repack_release_allocs(fd, { a });
        return 0;
    }
    entry_set(ar, ex->natural, ex->has_natural, repack_entry{ fd, (uint64_t) w->data, { a } });
    GGML_LOG_INFO("ggml-gaudi: f16 weight %u x %u repacked N-fastest (%.1f MiB)\n", k, n,
                  bytes / 1024.0 / 1024.0);
    return a.va;
}
}  // namespace ggml::gaudi

namespace {

using ggml::gaudi::repack_alloc_device;

// returns the N-fastest device VA for w, materialising it on first use (0 on
// any failure — the caller falls back to the row-per-item kernel)
uint64_t repack_ensure(gaudi_arena & ar, int fd, const ggml_tensor * w) {
    std::lock_guard<std::mutex> lock(ar.mu);

    gaudi_tensor_extra * ex = tensor_extra(w);
    if (ex == nullptr) {
        no_repack_slot(w);
        return 0;
    }
    if (natural_hit(ex, w)) {
        return ex->natural.allocs[0].va;
    }
    repack_drop(ar, fd, w);  // stale copy of a rewritten tensor, if any

    const uint32_t k     = (uint32_t) w->ne[0];
    const uint32_t n     = (uint32_t) w->ne[1];
    const size_t   count = (size_t) k * n;
    const size_t   bytes = count * sizeof(float);

    ggml::gaudi::hlthunk_session & s = ggml::gaudi::gaudi_session_for_fd(fd);

    std::vector<float> src(count);
    if (!s.copy_d2h(src.data(), (uint64_t) w->data, bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: K5 repack: reading the weight back failed\n");
        return 0;
    }
    std::vector<float> dst(count);
    for (uint32_t row = 0; row < n; row++) {
        for (uint32_t kk = 0; kk < k; kk++) {
            dst[(size_t) kk * n + row] = src[(size_t) row * k + kk];
        }
    }
    std::vector<float>().swap(src);

    repack_alloc a = repack_alloc_device(ar, fd, bytes);
    if (a.va == 0) {
        GGML_LOG_WARN("ggml-gaudi: K5 repack: %.1f MiB allocation failed — using the row kernel\n",
                      bytes / 1024.0 / 1024.0);
        return 0;
    }
    if (!s.copy_h2d(a.va, dst.data(), bytes)) {
        GGML_LOG_WARN("ggml-gaudi: K5 repack: upload failed — using the row kernel\n");
        repack_release_allocs(fd, { a });
        return 0;
    }
    entry_set(ar, ex->natural, ex->has_natural, repack_entry{ fd, (uint64_t) w->data, { a } });
    if (env_on("GGML_GAUDI_REPACK_DEBUG")) {
        float want[4] = { 0, 0, 0, 0 };  // w[0,0], w[0,1], w[0,2], w[0,3]
        float got[4]  = { 0, 0, 0, 0 };
        s.copy_d2h(want, (uint64_t) w->data, 4 * sizeof(float));
        s.copy_d2h(got, a.va, 4 * sizeof(float));
        GGML_LOG_INFO("ggml-gaudi: repack dbg row0 of w = %.4f %.4f %.4f %.4f | repacked[0..3] = %.4f %.4f %.4f %.4f\n",
                      want[0], want[1], want[2], want[3], got[0], got[1], got[2], got[3]);
    }
    GGML_LOG_INFO("ggml-gaudi: weight %u x %u repacked N-fastest (%.1f MiB)\n", k, n,
                  bytes / 1024.0 / 1024.0);
    return a.va;
}
// Q8_0: read the row-contiguous ggml blocks back, permute on the host, upload
// the two device planes the int8 GEMV reads (q8_0-plan.md §3).
bool q8_repack_ensure(gaudi_arena & ar, int fd, const ggml_tensor * w, uint64_t & w_q, uint64_t & w_d) {
    std::lock_guard<std::mutex> lock(ar.mu);

    gaudi_tensor_extra * ex = tensor_extra(w);
    if (ex == nullptr) {
        no_repack_slot(w);
        return false;
    }
    if (natural_hit(ex, w)) {
        w_q = ex->natural.allocs[0].va;
        w_d = ex->natural.allocs[1].va;
        return true;
    }
    repack_drop(ar, fd, w);  // stale copy of a rewritten tensor, if any

    const uint32_t k  = (uint32_t) w->ne[0];
    const uint32_t n  = (uint32_t) w->ne[1];
    const uint32_t nb = k / 32;
    if (k == 0 || n == 0 || nb == 0) {
        return false;
    }
    // rows pad to the 256-row block the int8 kernel processes; the padded rows
    // carry zero weights and zero scales, and the kernel predicates the tail
    // store on the real N (q8_0-plan.md Q5)
    const uint32_t n_pad = (n + 255) / 256 * 256;
    // block_q8_0 = fp16 d + 32 int8 = 34 bytes, row-contiguous
    const size_t src_bytes = (size_t) n * nb * 34;
    if (ggml_nbytes(w) != src_bytes) {
        GGML_LOG_ERROR("ggml-gaudi: Q8_0 repack: unexpected tensor size (%zu vs %zu)\n", ggml_nbytes(w),
                       src_bytes);
        return false;
    }

    ggml::gaudi::hlthunk_session & s = ggml::gaudi::gaudi_session_for_fd(fd);

    std::vector<uint8_t> host(src_bytes);
    if (!s.copy_d2h(host.data(), (uint64_t) w->data, src_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: Q8_0 repack: reading the weight back failed\n");
        return false;
    }

    // w_q: N_pad*K int8, row-permuted within 256-row blocks; w_d: N_pad*(K/32)
    // fp16 scales in natural row order. ~1.06x the original tensor (the padding
    // costs at most 255 rows).
    const size_t wq_bytes = (size_t) n_pad * k;
    const size_t wd_bytes = (size_t) n_pad * nb * 2;
    std::vector<int8_t>   dst_q(wq_bytes, 0);
    std::vector<uint16_t> dst_d((size_t) n_pad * nb, 0);
    ggml::gaudi::q8_0_repack_host(host.data(), k, n, n_pad, dst_q.data(), dst_d.data());
    std::vector<uint8_t>().swap(host);

    repack_alloc aq = repack_alloc_device(ar, fd, wq_bytes);
    repack_alloc ad = repack_alloc_device(ar, fd, wd_bytes);
    if (aq.va == 0 || ad.va == 0) {
        GGML_LOG_WARN("ggml-gaudi: Q8_0 repack: %.1f MiB allocation failed — Q8_0 weights unavailable\n",
                      (wq_bytes + wd_bytes) / 1024.0 / 1024.0);
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    if (!s.copy_h2d(aq.va, dst_q.data(), wq_bytes) || !s.copy_h2d(ad.va, dst_d.data(), wd_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: Q8_0 repack: upload failed\n");
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    entry_set(ar, ex->natural, ex->has_natural, repack_entry{ fd, (uint64_t) w->data, { aq, ad } });
    GGML_LOG_INFO("ggml-gaudi: Q8_0 weight %u x %u repacked (%.1f + %.1f MiB)\n", k, n,
                  wq_bytes / 1024.0 / 1024.0, wd_bytes / 1024.0 / 1024.0);
    w_q = aq.va;
    w_d = ad.va;
    return true;
}

// Q4_0: the same cache and row interleave, half the weight bytes.
// block_q4_0 = { fp16 d; uint8_t qs[16] } = 18 B per 32 values, and the
// packed plane is one byte per (row, 2 weights) — (K/2) x N_pad. The byte is
// copied verbatim; the kernel knows that its low nibble is element j and its
// high nibble element j+16 (ggml's q4_0 block order).
bool q4_repack_ensure(gaudi_arena & ar, int fd, const ggml_tensor * w, uint64_t & w_q, uint64_t & w_d) {
    std::lock_guard<std::mutex> lock(ar.mu);

    gaudi_tensor_extra * ex = tensor_extra(w);
    if (ex == nullptr) {
        no_repack_slot(w);
        return false;
    }
    if (natural_hit(ex, w)) {
        w_q = ex->natural.allocs[0].va;
        w_d = ex->natural.allocs[1].va;
        return true;
    }
    repack_drop(ar, fd, w);  // stale copy of a rewritten tensor, if any

    const uint32_t k  = (uint32_t) w->ne[0];
    const uint32_t n  = (uint32_t) w->ne[1];
    const uint32_t nb = k / 32;
    if (k == 0 || n == 0 || nb == 0) {
        return false;
    }
    const uint32_t n_pad     = (n + 255) / 256 * 256;
    const size_t   src_bytes = (size_t) n * nb * 18;
    if (ggml_nbytes(w) != src_bytes) {
        GGML_LOG_ERROR("ggml-gaudi: Q4_0 repack: unexpected tensor size (%zu vs %zu)\n", ggml_nbytes(w),
                       src_bytes);
        return false;
    }

    ggml::gaudi::hlthunk_session & s = ggml::gaudi::gaudi_session_for_fd(fd);

    std::vector<uint8_t> host(src_bytes);
    if (!s.copy_d2h(host.data(), (uint64_t) w->data, src_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: Q4_0 repack: reading the weight back failed\n");
        return false;
    }

    const size_t         wq_bytes = (size_t) n_pad * (k / 2);
    const size_t         wd_bytes = (size_t) n_pad * nb * 2;
    std::vector<uint8_t> dst_q(wq_bytes, 0);
    std::vector<uint16_t> dst_d((size_t) n_pad * nb, 0);
    ggml::gaudi::q4_0_repack_host(host.data(), k, n, n_pad, dst_q.data(), dst_d.data());
    std::vector<uint8_t>().swap(host);

    repack_alloc aq = repack_alloc_device(ar, fd, wq_bytes);
    repack_alloc ad = repack_alloc_device(ar, fd, wd_bytes);
    if (aq.va == 0 || ad.va == 0) {
        GGML_LOG_WARN("ggml-gaudi: Q4_0 repack: %.1f MiB allocation failed — Q4_0 weights unavailable\n",
                      (wq_bytes + wd_bytes) / 1024.0 / 1024.0);
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    if (!s.copy_h2d(aq.va, dst_q.data(), wq_bytes) || !s.copy_h2d(ad.va, dst_d.data(), wd_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: Q4_0 repack: upload failed\n");
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    entry_set(ar, ex->natural, ex->has_natural, repack_entry{ fd, (uint64_t) w->data, { aq, ad } });
    GGML_LOG_INFO("ggml-gaudi: Q4_0 weight %u x %u repacked (%.1f + %.1f MiB)\n", k, n,
                  wq_bytes / 1024.0 / 1024.0, wd_bytes / 1024.0 / 1024.0);
    w_q = aq.va;
    w_d = ad.va;
    return true;
}

// h266: the Q4_0 block-128 weight plane for the 51-cw decode body
// (gemv_q4_0_blk128shuf): 512-row items, 4 CONSECUTIVE k per chunk. Same byte
// volume as q4_repack_ensure (wq = n_pad*(k/2), wd = n_pad*nb*2), a different
// permutation; n_pad must be a 512-row multiple and is returned so the caller
// puts it in the descriptors and the index space. It lives in its OWN map so
// the natural plane (the reader the prefill tile and the D4 pair share) keeps
// its lifetime and drop sites untouched.
bool q4_0_blk128_repack_ensure(gaudi_arena & ar, int fd, const ggml_tensor * w, uint64_t & w_q,
                               uint64_t & w_d, uint32_t & n_pad) {
    std::lock_guard<std::mutex> lock(ar.mu);

    const uint32_t n = (uint32_t) w->ne[1];
    n_pad            = (n + 511) / 512 * 512;
    gaudi_tensor_extra * ex = tensor_extra(w);
    if (ex == nullptr) {
        no_repack_slot(w);
        return false;
    }
    if (blk128_hit(ex, w)) {
        w_q = ex->blk128.allocs[0].va;
        w_d = ex->blk128.allocs[1].va;
        return true;
    }
    // stale copy of a rewritten tensor, if any (the natural plane's twin)
    entry_clear(ar, ex->blk128, ex->has_blk128, fd);

    const uint32_t k  = (uint32_t) w->ne[0];
    const uint32_t nb = k / 32;
    if (k == 0 || n == 0 || nb == 0 || (k % 32) != 0) {
        return false;
    }
    const size_t src_bytes = (size_t) n * nb * 18;
    if (ggml_nbytes(w) != src_bytes) {
        GGML_LOG_ERROR("ggml-gaudi: Q4_0 blk128 repack: unexpected tensor size (%zu vs %zu)\n",
                       ggml_nbytes(w), src_bytes);
        return false;
    }

    ggml::gaudi::hlthunk_session & s = ggml::gaudi::gaudi_session_for_fd(fd);

    std::vector<uint8_t> host(src_bytes);
    if (!s.copy_d2h(host.data(), (uint64_t) w->data, src_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: Q4_0 blk128 repack: reading the weight back failed\n");
        return false;
    }

    const size_t          wq_bytes = (size_t) n_pad * (k / 2);
    const size_t          wd_bytes = (size_t) n_pad * nb * 2;
    std::vector<uint8_t>  dst_q(wq_bytes, 0);
    std::vector<uint16_t> dst_d((size_t) n_pad * nb, 0);
    ggml::gaudi::q4_0_blk128_repack_host(host.data(), k, n, n_pad, dst_q.data(), dst_d.data());
    std::vector<uint8_t>().swap(host);

    // h1335 Item 3: the wq plane asks for placement with the wd plane's bytes
    // reserved in the same chunk; wd is then bump-allocated right after it.
    repack_alloc aq = repack_alloc_device(ar, fd, wq_bytes, wd_bytes, true);
    repack_alloc ad = repack_alloc_device(ar, fd, wd_bytes);
    if (aq.va == 0 || ad.va == 0) {
        GGML_LOG_WARN("ggml-gaudi: Q4_0 blk128 repack: %.1f MiB allocation failed — blk128 "
                      "weights unavailable\n", (wq_bytes + wd_bytes) / 1024.0 / 1024.0);
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    if (!s.copy_h2d(aq.va, dst_q.data(), wq_bytes) || !s.copy_h2d(ad.va, dst_d.data(), wd_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: Q4_0 blk128 repack: upload failed\n");
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    entry_set(ar, ex->blk128, ex->has_blk128, repack_entry{ fd, (uint64_t) w->data, { aq, ad } });
    GGML_LOG_INFO("ggml-gaudi: Q4_0 blk128 weight %u x %u repacked (%.1f + %.1f MiB, pad %u)\n", k, n,
                  wq_bytes / 1024.0 / 1024.0, wd_bytes / 1024.0 / 1024.0, n_pad);
    w_q = aq.va;
    w_d = ad.va;
    return true;
}

// h270: the packed activation plane the blk128 body reads is now the
// quantizer's third output (the PACK=1 body), so the activation carrier is ONE
// launch instead of two. The plane is a per-32-k-block permutation plus a 32x
// replication (byte l of vector j holds code[8j + (l & 7)]); the quantizer
// writes it where it already holds those codes.
//
// This function only hands out the plane's persistent per-activation arena.
// The consuming GEMV is ordered behind the quantize by the launcher's
// address-range dependencies (the plane is an output), and only this same
// activation's other GEMVs (the q/k/v trio) read it. No synchronize here: the
// old host path's drain was the cost this removes.
// Returns the plane's device VA, or 0 (the caller then keeps the shipped
// quantizer, the natural plane and the shipped body).
uint64_t q4_0_blk128_plane_ensure(ggml::gaudi::gaudi_dispatch_state & state, int fd, uint32_t k,
                                  uint32_t n_tok, const ggml_tensor * act) {
    if (k == 0 || (k % 32) != 0 || n_tok != 1 || act == nullptr) {
        return 0;
    }
    const uint32_t nb    = k / 32;
    const size_t   bytes = (size_t) nb * 1024;

    if (state.arena == nullptr) {
        return 0;  // bare dispatch state (no device); fall back
    }
    std::lock_guard<std::mutex> lock(state.arena->mu);
    gaudi_arena &               ar = *state.arena;
    const blk128_act_key        key = std::make_tuple(fd, bytes, act);
    auto                        it  = state.blk128_act.find(key);
    if (it == state.blk128_act.end()) {
        if (state.blk128_act.size() >= kBlk128ActPlaneMax) {
            // pathological activation-identity churn: keep the arena bounded
            // and take the shipped fallback rather than growing it forever
            static bool warned = false;
            if (!warned) {
                warned = true;
                GGML_LOG_WARN("ggml-gaudi: Q4_0 blk128 activation planes hit the %zu-entry "
                              "cap — falling back to the natural plane from here\n",
                              kBlk128ActPlaneMax);
            }
            return 0;
        }
        repack_alloc a = repack_alloc_device(ar, fd, bytes);
        if (a.va == 0) {
            GGML_LOG_WARN("ggml-gaudi: Q4_0 blk128 activation plane: %zu B allocation failed\n",
                          bytes);
            return 0;
        }
        it = state.blk128_act.emplace(key, a.va).first;
    }
    return it->second;
}

// Q6_K (D1): the packed plane is Q8_0's (one byte per element, same row
// interleave) after the host decodes the 6-bit super-block; the scale plane's
// block is 16 elements instead of 32, because that is ggml's Q6_K sub-scale
// granularity. Both planes are made once per weight, like the other three.
bool q6_k_repack_ensure(gaudi_arena & ar, int fd, const ggml_tensor * w, uint64_t & w_q, uint64_t & w_d) {
    std::lock_guard<std::mutex> lock(ar.mu);

    gaudi_tensor_extra * ex = tensor_extra(w);
    if (ex == nullptr) {
        no_repack_slot(w);
        return false;
    }
    if (natural_hit(ex, w)) {
        w_q = ex->natural.allocs[0].va;
        w_d = ex->natural.allocs[1].va;
        return true;
    }
    repack_drop(ar, fd, w);  // stale copy of a rewritten tensor, if any

    const uint32_t k  = (uint32_t) w->ne[0];
    const uint32_t n  = (uint32_t) w->ne[1];
    const uint32_t nb = k / 256;  // QK_K super-blocks
    if (k == 0 || n == 0 || nb == 0 || k % 256 != 0) {
        return false;
    }
    const uint32_t n_pad     = (n + 255) / 256 * 256;
    const size_t   src_bytes = (size_t) n * nb * 210;  // sizeof(block_q6_K)
    if (ggml_nbytes(w) != src_bytes) {
        GGML_LOG_ERROR("ggml-gaudi: Q6_K repack: unexpected tensor size (%zu vs %zu)\n", ggml_nbytes(w),
                       src_bytes);
        return false;
    }

    ggml::gaudi::hlthunk_session & s = ggml::gaudi::gaudi_session_for_fd(fd);

    std::vector<uint8_t> host(src_bytes);
    if (!s.copy_d2h(host.data(), (uint64_t) w->data, src_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: Q6_K repack: reading the weight back failed\n");
        return false;
    }

    // w_q: N_pad*K int8 (raw 6-bit codes), row-permuted inside 256-row blocks;
    // w_d: N_pad*(K/16) fp16 sub-block scales in natural row order. 1.125x the
    // original tensor's bytes (0.82 -> 1.0 + 0.125 per element).
    const size_t         wq_bytes = (size_t) n_pad * k;
    const size_t         wd_bytes = (size_t) n_pad * (k / 16) * 2;
    std::vector<int8_t>  dst_q(wq_bytes, 0);
    std::vector<uint16_t> dst_d((size_t) n_pad * (k / 16), 0);
    ggml::gaudi::q6_k_repack_host(host.data(), k, n, n_pad, dst_q.data(), dst_d.data());
    std::vector<uint8_t>().swap(host);

    repack_alloc aq = repack_alloc_device(ar, fd, wq_bytes);
    repack_alloc ad = repack_alloc_device(ar, fd, wd_bytes);
    if (aq.va == 0 || ad.va == 0) {
        GGML_LOG_WARN("ggml-gaudi: Q6_K repack: %.1f MiB allocation failed — Q6_K weights unavailable\n",
                      (wq_bytes + wd_bytes) / 1024.0 / 1024.0);
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    if (!s.copy_h2d(aq.va, dst_q.data(), wq_bytes) || !s.copy_h2d(ad.va, dst_d.data(), wd_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: Q6_K repack: upload failed\n");
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    entry_set(ar, ex->natural, ex->has_natural, repack_entry{ fd, (uint64_t) w->data, { aq, ad } });
    GGML_LOG_INFO("ggml-gaudi: Q6_K weight %u x %u repacked (%.1f + %.1f MiB)\n", k, n,
                  wq_bytes / 1024.0 / 1024.0, wd_bytes / 1024.0 / 1024.0);
    w_q = aq.va;
    w_d = ad.va;
    return true;
}

// Q4_K (D1): the first affine type. Same cache and row interleave as the other
// four; the host decode produces three planes — packed nibbles (Q4_0's byte
// order, re-paired so both nibbles of a byte are one 32-element sub-block),
// fp16 `d * sc6` and fp16 `dmin * m6`, both per (row, sub-block). The kernel
// multiplies the int8 dot by the first and subtracts the second times the
// activation's block sum, which is why Q4_K has its own quantizer variant.
// 0.625 B/elt in device memory against the GGUF's 0.5 (1.25x, the Q4_0 ratio).
bool q4_k_repack_ensure(gaudi_arena & ar, int fd, const ggml_tensor * w, uint64_t & w_q,
                        uint64_t & w_d, uint64_t & w_m) {
    std::lock_guard<std::mutex> lock(ar.mu);

    gaudi_tensor_extra * ex = tensor_extra(w);
    if (ex == nullptr) {
        no_repack_slot(w);
        return false;
    }
    if (natural_hit(ex, w)) {
        w_q = ex->natural.allocs[0].va;
        w_d = ex->natural.allocs[1].va;
        w_m = ex->natural.allocs[2].va;
        return true;
    }
    repack_drop(ar, fd, w);  // stale copy of a rewritten tensor, if any

    const uint32_t k      = (uint32_t) w->ne[0];
    const uint32_t n      = (uint32_t) w->ne[1];
    const uint32_t nsuper = k / 256;  // QK_K super-blocks
    const uint32_t nsb    = k / 32;   // sub-blocks = activation quantizer blocks
    if (k == 0 || n == 0 || nsuper == 0 || k % 256 != 0) {
        return false;
    }
    const uint32_t n_pad     = (n + 255) / 256 * 256;
    const size_t   src_bytes = (size_t) n * nsuper * 144;  // sizeof(block_q4_K)
    if (ggml_nbytes(w) != src_bytes) {
        GGML_LOG_ERROR("ggml-gaudi: Q4_K repack: unexpected tensor size (%zu vs %zu)\n", ggml_nbytes(w),
                       src_bytes);
        return false;
    }

    ggml::gaudi::hlthunk_session & s = ggml::gaudi::gaudi_session_for_fd(fd);

    std::vector<uint8_t> host(src_bytes);
    if (!s.copy_d2h(host.data(), (uint64_t) w->data, src_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: Q4_K repack: reading the weight back failed\n");
        return false;
    }

    const size_t          wq_bytes = (size_t) n_pad * (k / 2);
    const size_t          wd_bytes = (size_t) n_pad * nsb * 2;
    std::vector<uint8_t>  dst_q(wq_bytes, 0);
    std::vector<uint16_t> dst_d((size_t) n_pad * nsb, 0);
    std::vector<uint16_t> dst_m((size_t) n_pad * nsb, 0);
    ggml::gaudi::q4_k_repack_host(host.data(), k, n, n_pad, dst_q.data(), dst_d.data(),
                                  dst_m.data());
    std::vector<uint8_t>().swap(host);

    repack_alloc aq = repack_alloc_device(ar, fd, wq_bytes);
    repack_alloc ad = repack_alloc_device(ar, fd, wd_bytes);
    repack_alloc am = repack_alloc_device(ar, fd, wd_bytes);
    if (aq.va == 0 || ad.va == 0 || am.va == 0) {
        GGML_LOG_WARN("ggml-gaudi: Q4_K repack: %.1f MiB allocation failed — Q4_K weights unavailable\n",
                      (wq_bytes + 2 * wd_bytes) / 1024.0 / 1024.0);
        repack_release_allocs(fd, { aq, ad, am });
        return false;
    }
    if (!s.copy_h2d(aq.va, dst_q.data(), wq_bytes) || !s.copy_h2d(ad.va, dst_d.data(), wd_bytes) ||
        !s.copy_h2d(am.va, dst_m.data(), wd_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: Q4_K repack: upload failed\n");
        repack_release_allocs(fd, { aq, ad, am });
        return false;
    }
    entry_set(ar, ex->natural, ex->has_natural, repack_entry{ fd, (uint64_t) w->data, { aq, ad, am } });
    GGML_LOG_INFO("ggml-gaudi: Q4_K weight %u x %u repacked (%.1f + %.1f + %.1f MiB)\n", k, n,
                  wq_bytes / 1024.0 / 1024.0, wd_bytes / 1024.0 / 1024.0, wd_bytes / 1024.0 / 1024.0);
    w_q = aq.va;
    w_d = ad.va;
    w_m = am.va;
    return true;
}

// Q5_K (K37): Q4_K's affine arithmetic and three planes, with the 5-bit code
// folded into a one-byte-per-element plane — the kernel loads one code per lane
// and does no unpack at all. 1.45x the GGUF's bytes in device memory (the Q6_K
// precedent); a packed nibble + bit-plane form would be 0.625 B/elt if the
// arena ever becomes the constraint, at the cost of the unpack the byte plane
// removes. Cache, row interleave and the two fp16 scale/min planes are Q4_K's.
bool q5_k_repack_ensure(gaudi_arena & ar, int fd, const ggml_tensor * w, uint64_t & w_q,
                        uint64_t & w_d, uint64_t & w_m) {
    std::lock_guard<std::mutex> lock(ar.mu);

    gaudi_tensor_extra * ex = tensor_extra(w);
    if (ex == nullptr) {
        no_repack_slot(w);
        return false;
    }
    if (natural_hit(ex, w)) {
        w_q = ex->natural.allocs[0].va;
        w_d = ex->natural.allocs[1].va;
        w_m = ex->natural.allocs[2].va;
        return true;
    }
    repack_drop(ar, fd, w);  // stale copy of a rewritten tensor, if any

    const uint32_t k      = (uint32_t) w->ne[0];
    const uint32_t n      = (uint32_t) w->ne[1];
    const uint32_t nsuper = k / 256;  // QK_K super-blocks
    const uint32_t nsb    = k / 32;   // sub-blocks = activation quantizer blocks
    if (k == 0 || n == 0 || nsuper == 0 || k % 256 != 0) {
        return false;
    }
    const uint32_t n_pad     = (n + 255) / 256 * 256;
    const size_t   src_bytes = (size_t) n * nsuper * 176;  // sizeof(block_q5_K)
    if (ggml_nbytes(w) != src_bytes) {
        GGML_LOG_ERROR("ggml-gaudi: Q5_K repack: unexpected tensor size (%zu vs %zu)\n", ggml_nbytes(w),
                       src_bytes);
        return false;
    }

    ggml::gaudi::hlthunk_session & s = ggml::gaudi::gaudi_session_for_fd(fd);

    std::vector<uint8_t> host(src_bytes);
    if (!s.copy_d2h(host.data(), (uint64_t) w->data, src_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: Q5_K repack: reading the weight back failed\n");
        return false;
    }

    const size_t          wq_bytes = (size_t) n_pad * k;  // one byte per element
    const size_t          wd_bytes = (size_t) n_pad * nsb * 2;
    std::vector<uint8_t>  dst_q(wq_bytes, 0);
    std::vector<uint16_t> dst_d((size_t) n_pad * nsb, 0);
    std::vector<uint16_t> dst_m((size_t) n_pad * nsb, 0);
    ggml::gaudi::q5_k_repack_host(host.data(), k, n, n_pad, dst_q.data(), dst_d.data(),
                                  dst_m.data());
    std::vector<uint8_t>().swap(host);

    repack_alloc aq = repack_alloc_device(ar, fd, wq_bytes);
    repack_alloc ad = repack_alloc_device(ar, fd, wd_bytes);
    repack_alloc am = repack_alloc_device(ar, fd, wd_bytes);
    if (aq.va == 0 || ad.va == 0 || am.va == 0) {
        GGML_LOG_WARN("ggml-gaudi: Q5_K repack: %.1f MiB allocation failed — Q5_K weights unavailable\n",
                      (wq_bytes + 2 * wd_bytes) / 1024.0 / 1024.0);
        repack_release_allocs(fd, { aq, ad, am });
        return false;
    }
    if (!s.copy_h2d(aq.va, dst_q.data(), wq_bytes) || !s.copy_h2d(ad.va, dst_d.data(), wd_bytes) ||
        !s.copy_h2d(am.va, dst_m.data(), wd_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: Q5_K repack: upload failed\n");
        repack_release_allocs(fd, { aq, ad, am });
        return false;
    }
    entry_set(ar, ex->natural, ex->has_natural, repack_entry{ fd, (uint64_t) w->data, { aq, ad, am } });
    GGML_LOG_INFO("ggml-gaudi: Q5_K weight %u x %u repacked (%.1f + %.1f + %.1f MiB)\n", k, n,
                  wq_bytes / 1024.0 / 1024.0, wd_bytes / 1024.0 / 1024.0, wd_bytes / 1024.0 / 1024.0);
    w_q = aq.va;
    w_d = ad.va;
    w_m = am.va;
    return true;
}

// IQ4_XS (K38): the MXFP4 pair — Q4_0's packed nibble plane verbatim plus a
// f32 scale plane — with the signed f32 scale `d * (ls - 32)` already folded in
// by the host. The values come from kvalues_iq4nl, which is uploaded once per
// fd like the E2M1 table, so no per-weight decode plane is needed.
bool iq4_xs_repack_ensure(gaudi_arena & ar, int fd, const ggml_tensor * w, uint64_t & w_q, uint64_t & w_d) {
    std::lock_guard<std::mutex> lock(ar.mu);

    gaudi_tensor_extra * ex = tensor_extra(w);
    if (ex == nullptr) {
        no_repack_slot(w);
        return false;
    }
    if (natural_hit(ex, w)) {
        w_q = ex->natural.allocs[0].va;
        w_d = ex->natural.allocs[1].va;
        return true;
    }
    repack_drop(ar, fd, w);  // stale copy of a rewritten tensor, if any

    const uint32_t k      = (uint32_t) w->ne[0];
    const uint32_t n      = (uint32_t) w->ne[1];
    const uint32_t nsuper = k / 256;
    const uint32_t nb     = k / 32;
    if (k == 0 || n == 0 || nsuper == 0 || k % 256 != 0) {
        return false;
    }
    const uint32_t n_pad     = (n + 255) / 256 * 256;
    const size_t   src_bytes = (size_t) n * nsuper * 136;  // sizeof(block_iq4_xs)
    if (ggml_nbytes(w) != src_bytes) {
        GGML_LOG_ERROR("ggml-gaudi: IQ4_XS repack: unexpected tensor size (%zu vs %zu)\n",
                       ggml_nbytes(w), src_bytes);
        return false;
    }

    ggml::gaudi::hlthunk_session & s = ggml::gaudi::gaudi_session_for_fd(fd);

    std::vector<uint8_t> host(src_bytes);
    if (!s.copy_d2h(host.data(), (uint64_t) w->data, src_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: IQ4_XS repack: reading the weight back failed\n");
        return false;
    }

    const size_t         wq_bytes = (size_t) n_pad * (k / 2);
    const size_t         wd_bytes = (size_t) n_pad * nb * sizeof(float);
    std::vector<uint8_t> dst_q(wq_bytes, 0);
    std::vector<float>   dst_d((size_t) n_pad * nb, 0.0f);
    ggml::gaudi::iq4_xs_repack_host(host.data(), k, n, n_pad, dst_q.data(), dst_d.data());
    std::vector<uint8_t>().swap(host);

    repack_alloc aq = repack_alloc_device(ar, fd, wq_bytes);
    repack_alloc ad = repack_alloc_device(ar, fd, wd_bytes);
    if (aq.va == 0 || ad.va == 0) {
        GGML_LOG_WARN("ggml-gaudi: IQ4_XS repack: %.1f MiB allocation failed — IQ4_XS weights unavailable\n",
                      (wq_bytes + wd_bytes) / 1024.0 / 1024.0);
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    if (!s.copy_h2d(aq.va, dst_q.data(), wq_bytes) || !s.copy_h2d(ad.va, dst_d.data(), wd_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: IQ4_XS repack: upload failed\n");
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    entry_set(ar, ex->natural, ex->has_natural, repack_entry{ fd, (uint64_t) w->data, { aq, ad } });
    GGML_LOG_INFO("ggml-gaudi: IQ4_XS weight %u x %u repacked (%.1f + %.1f MiB)\n", k, n,
                  wq_bytes / 1024.0 / 1024.0, wd_bytes / 1024.0 / 1024.0);
    w_q = aq.va;
    w_d = ad.va;
    return true;
}

// MXFP4 (K19): same cache, row interleave and packed plane as Q4_0. The block
// scale is E8M0 (2^(e-128), ggml's "half" form because kvalues_fp4 is E2M1
// doubled), which can leave fp16's range at the top end — and the kernel wants
// f32 anyway, so w_d is a f32 plane here. 17 B per block: {e; qs[16]}.
bool mxfp4_repack_ensure(gaudi_arena & ar, int fd, const ggml_tensor * w, uint64_t & w_q, uint64_t & w_d) {
    std::lock_guard<std::mutex> lock(ar.mu);

    gaudi_tensor_extra * ex = tensor_extra(w);
    if (ex == nullptr) {
        no_repack_slot(w);
        return false;
    }
    if (natural_hit(ex, w)) {
        w_q = ex->natural.allocs[0].va;
        w_d = ex->natural.allocs[1].va;
        return true;
    }
    repack_drop(ar, fd, w);  // stale copy of a rewritten tensor, if any

    const uint32_t k  = (uint32_t) w->ne[0];
    const uint32_t n  = (uint32_t) w->ne[1];
    const uint32_t nb = k / 32;
    if (k == 0 || n == 0 || nb == 0) {
        return false;
    }
    const uint32_t n_pad     = (n + 255) / 256 * 256;
    const size_t   src_bytes = (size_t) n * nb * 17;
    if (ggml_nbytes(w) != src_bytes) {
        GGML_LOG_ERROR("ggml-gaudi: MXFP4 repack: unexpected tensor size (%zu vs %zu)\n", ggml_nbytes(w),
                       src_bytes);
        return false;
    }

    ggml::gaudi::hlthunk_session & s = ggml::gaudi::gaudi_session_for_fd(fd);

    std::vector<uint8_t> host(src_bytes);
    if (!s.copy_d2h(host.data(), (uint64_t) w->data, src_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: MXFP4 repack: reading the weight back failed\n");
        return false;
    }

    const size_t         wq_bytes = (size_t) n_pad * (k / 2);
    const size_t         wd_bytes = (size_t) n_pad * nb * sizeof(float);
    std::vector<uint8_t> dst_q(wq_bytes, 0);
    std::vector<float>   dst_d((size_t) n_pad * nb, 0.0f);
    ggml::gaudi::mxfp4_repack_host(host.data(), k, n, n_pad, dst_q.data(), dst_d.data());
    std::vector<uint8_t>().swap(host);

    repack_alloc aq = repack_alloc_device(ar, fd, wq_bytes);
    repack_alloc ad = repack_alloc_device(ar, fd, wd_bytes);
    if (aq.va == 0 || ad.va == 0) {
        GGML_LOG_WARN("ggml-gaudi: MXFP4 repack: %.1f MiB allocation failed — MXFP4 weights unavailable\n",
                      (wq_bytes + wd_bytes) / 1024.0 / 1024.0);
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    if (!s.copy_h2d(aq.va, dst_q.data(), wq_bytes) || !s.copy_h2d(ad.va, dst_d.data(), wd_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: MXFP4 repack: upload failed\n");
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    entry_set(ar, ex->natural, ex->has_natural, repack_entry{ fd, (uint64_t) w->data, { aq, ad } });
    GGML_LOG_INFO("ggml-gaudi: MXFP4 weight %u x %u repacked (%.1f + %.1f MiB)\n", k, n,
                  wq_bytes / 1024.0 / 1024.0, wd_bytes / 1024.0 / 1024.0);
    w_q = aq.va;
    w_d = ad.va;
    return true;
}

// E2M1 doubled (ggml kvalues_fp4), 16 entries; replicated 16x over 256 bytes so
// v_i8_shuffle_b's byte direction (masked to 0..15) hits the right entry from
// any lane. Uploaded once per fd (shared by every MXFP4 weight).
uint64_t mxfp4_lut_ensure(ggml::gaudi::gaudi_dispatch_state & state, int fd) {
    static const int8_t k_e2m1[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

    if (state.arena == nullptr) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(state.arena->mu);
    gaudi_arena &               ar = *state.arena;

    if (auto it = state.mxfp4_lut.find(fd); it != state.mxfp4_lut.end()) {
        return it->second;
    }
    uint8_t lut[256];
    for (int i = 0; i < 256; i++) {
        lut[i] = (uint8_t) k_e2m1[i & 15];
    }
    repack_alloc a = repack_alloc_device(ar, fd, sizeof(lut));
    if (a.va == 0) {
        return 0;
    }
    if (!ggml::gaudi::gaudi_session_for_fd(fd).copy_h2d(a.va, lut, sizeof(lut))) {
        GGML_LOG_ERROR("ggml-gaudi: MXFP4 LUT upload failed\n");
        return 0;
    }
    state.mxfp4_lut[fd] = a.va;
    return a.va;
}

// kvalues_iq4nl (ggml-common.h), 16 signed entries; replicated 16x over 256
// bytes for the same reason as E2M1: the i8 SHUFFLE is group-relative, so the
// table has to repeat inside every 64-lane group window (h18). Uploaded once per
// fd and shared by every IQ4_XS weight.
uint64_t iq4_xs_lut_ensure(ggml::gaudi::gaudi_dispatch_state & state, int fd) {
    static const int8_t k_iq4nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10,
                                        1,    13,   25,   38,  53,  69,  89,  113 };

    if (state.arena == nullptr) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(state.arena->mu);
    gaudi_arena &               ar = *state.arena;

    if (auto it = state.iq4_xs_lut.find(fd); it != state.iq4_xs_lut.end()) {
        return it->second;
    }
    uint8_t lut[256];
    for (int i = 0; i < 256; i++) {
        lut[i] = (uint8_t) k_iq4nl[i & 15];
    }
    repack_alloc a = repack_alloc_device(ar, fd, sizeof(lut));
    if (a.va == 0) {
        return 0;
    }
    if (!ggml::gaudi::gaudi_session_for_fd(fd).copy_h2d(a.va, lut, sizeof(lut))) {
        GGML_LOG_ERROR("ggml-gaudi: IQ4_XS LUT upload failed\n");
        return 0;
    }
    state.iq4_xs_lut[fd] = a.va;
    return a.va;
}
}  // namespace

namespace ggml::gaudi {
uint64_t gaudi_gemv_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w) {
    return repack_ensure(ar, fd, w);
}

bool gaudi_q8_0_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                       uint64_t & w_d) {
    w_q = w_d = 0;
    return q8_repack_ensure(ar, fd, w, w_q, w_d);
}

bool gaudi_q4_0_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                       uint64_t & w_d) {
    w_q = w_d = 0;
    return q4_repack_ensure(ar, fd, w, w_q, w_d);
}

// h266: the decode MUL_MAT's block-128 weight plane (a second plane for the
// same tensor; the natural one above is kept for the prefill tile and the D4
// pair). n_pad is a 512-row multiple.
bool gaudi_q4_0_blk128_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                              uint64_t & w_d, uint32_t & n_pad) {
    w_q = w_d = 0;
    n_pad      = 0;
    return q4_0_blk128_repack_ensure(ar, fd, w, w_q, w_d, n_pad);
}

// h275: build the block-128 weight planes at graph entry instead of lazily on
// the first n_tok == 1 decode MUL_MAT. The lazy build charges its one-time
// d2h+h2d repack to llama-cli's Generation window (~171 ms at the 1B, ~2.8 s
// at the 27B). This walker is called on EVERY graph_compute, never once per
// process: llama-cli's first split carries only 3 of the 112 Q4_0 weights and
// the rest arrive in the later splits. The repack itself is cached by tensor,
// so repeated walks (and the later lazy dispatch) cost a map lookup.
//
// It mirrors the dispatch's own guards and builds no dispatch state: the lazy
// path still decides whether the blk128 body launches. `dst` is the MUL_MAT
// node because the D4-half gate reads the output tensor's name.
void gaudi_q4_0_blk128_prewarm(ggml::gaudi::gaudi_arena & ar, ggml::gaudi::launcher & l,
                               const struct ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node == nullptr || node->op != GGML_OP_MUL_MAT || node->src[0] == nullptr ||
            node->src[1] == nullptr || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        const ggml_tensor * w = node->src[0];
        const ggml_tensor * x = node->src[1];
        // the plane is decode-only; >= 2 columns is the prompt-eval/warmup ball
        if (w->type != GGML_TYPE_Q4_0 || x->type != GGML_TYPE_F32 || x->ne[1] <= 1) {
            continue;
        }
        if (!q4_blk128_eligible(node, l.real_device())) {
            continue;
        }
        // the dispatch's numeric guards (the MUL_MAT branch below)
        const uint32_t k     = (uint32_t) w->ne[0];
        const uint32_t n     = (uint32_t) w->ne[1];
        const uint32_t n_pad = (n + 255) / 256 * 256;
        if (k == 0 || (k % 32) != 0 || (uint64_t) n_pad * k > 0x7FFFFFFFu || l.device_fd() < 0) {
            continue;
        }
        uint64_t w_q   = 0;
        uint64_t w_d   = 0;
        uint32_t w_pad = 0;
        // the lazy path still decides dispatch: a failed prewarm just leaves it
        // to repack (and log) there
        (void) gaudi_q4_0_blk128_repack(ar, l.device_fd(), w, w_q, w_d, w_pad);
    }
}

// h266/h269/h270/h271: the packed activation plane the blk128 body reads. The
// PACK=1 quantizer writes it; this only hands out the per-activation arena.
// 0 = fall back to the natural plane and the shipped body.
uint64_t gaudi_q4_0_blk128_plane(ggml::gaudi::gaudi_dispatch_state & state, int fd, uint32_t k,
                                 uint32_t n_tok, const struct ggml_tensor * act) {
    return q4_0_blk128_plane_ensure(state, fd, k, n_tok, act);
}

bool gaudi_mxfp4_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                        uint64_t & w_d) {
    w_q = w_d = 0;
    return mxfp4_repack_ensure(ar, fd, w, w_q, w_d);
}

bool gaudi_q6_k_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                       uint64_t & w_d) {
    w_q = w_d = 0;
    return q6_k_repack_ensure(ar, fd, w, w_q, w_d);
}

bool gaudi_q4_k_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                       uint64_t & w_d, uint64_t & w_m) {
    w_q = w_d = w_m = 0;
    return q4_k_repack_ensure(ar, fd, w, w_q, w_d, w_m);
}

bool gaudi_q5_k_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                       uint64_t & w_d, uint64_t & w_m) {
    w_q = w_d = w_m = 0;
    return q5_k_repack_ensure(ar, fd, w, w_q, w_d, w_m);
}

bool gaudi_iq4_xs_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                         uint64_t & w_d) {
    w_q = w_d = 0;
    return iq4_xs_repack_ensure(ar, fd, w, w_q, w_d);
}

uint64_t gaudi_iq4_xs_lut(ggml::gaudi::gaudi_dispatch_state & state, int fd) {
    return iq4_xs_lut_ensure(state, fd);
}

uint64_t gaudi_mxfp4_lut(ggml::gaudi::gaudi_dispatch_state & state, int fd) {
    return mxfp4_lut_ensure(state, fd);
}

// h1458: eager per-tensor fill of the Q4_0 / Q8_0 slot lane's contiguous
// natural-plane arena. Caller holds ar.mu and has checked the knob/type/
// geometry. Two allocations hold ALL n_as expert slices (w_q, w_d); every slice
// is built from the device weight in one pass, so once the arena exists every
// expert a later token can route to is present and the pass-cache fold may
// replay the node with new ids. Installs the arena on the tensor's extra and
// returns expert `expert`'s slice through `out` (natural_hit for the dense
// host-grouped route still works: out->natural.src is the slice's device VA
// and its two allocs point at this expert's slices inside the arena).
static bool moe_slot_arena_ensure_locked(gaudi_arena & ar, int fd, const struct ggml_tensor * as, uint32_t expert,
                                         const moe_slot_quant_arena_spec & spec, gaudi_tensor_extra * ex,
                                         gaudi_tensor_extra * out) {
    moe_slot_quant_arena_state & st = ex->moe_slot_arena;
    if (st.has) {
        const bool match = st.entry.src == static_cast<uint64_t>(reinterpret_cast<uintptr_t>(as->data)) &&
                           st.type == as->type && st.k == spec.k && st.n == spec.n && st.n_as == spec.n_as &&
                           st.entry.allocs.size() >= 2 && st.entry.allocs[0].va != 0 &&
                           st.entry.allocs[1].va != 0;
        if (match) {
            const uint64_t slice_va = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(as->data)) +
                                      static_cast<uint64_t>(expert) * as->nb[2];
            out->natural     = repack_entry{};
            out->natural.fd  = fd;
            out->natural.src = slice_va;
            repack_alloc sq = st.entry.allocs[0];
            repack_alloc sd = st.entry.allocs[1];
            sq.va = sq.va + moe_slot_quant_wq_slice_offset(spec, expert);
            sd.va = sd.va + moe_slot_quant_wd_slice_offset(spec, expert) * 2ull;
            out->natural.allocs = { sq, sd };
            out->has_natural    = true;
            return true;
        }
        entry_clear(ar, st.entry, st.has, fd);
        st.clear();
    }
    ggml::gaudi::hlthunk_session & s = ggml::gaudi::gaudi_session_for_fd(fd);
    std::vector<uint8_t> host_wq;
    std::vector<uint8_t> host_wd;
    std::vector<uint8_t> raw;
    std::vector<uint8_t> w_q;
    std::vector<uint8_t> w_d;
    std::vector<uint8_t> w_m;
    try {
        host_wq.assign(static_cast<size_t>(spec.wq_total_bytes), 0);
        host_wd.assign(static_cast<size_t>(spec.wd_total_bytes), 0);
        raw.resize(spec.src_bytes);
    } catch (const std::exception &) {
        GGML_LOG_WARN("ggml-gaudi: %s slot arena: host buffer allocation failed (%llu B)\n",
                      ggml_type_name(as->type),
                      (unsigned long long) (spec.wq_total_bytes + spec.wd_total_bytes));
        return false;
    }
    for (uint32_t e = 0; e < spec.n_as; ++e) {
        const uint64_t slice_va = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(as->data)) +
                                  static_cast<uint64_t>(e) * as->nb[2];
        if (!s.copy_d2h(raw.data(), slice_va, spec.src_bytes)) {
            GGML_LOG_ERROR("ggml-gaudi: %s slot arena: reading %s[%u] failed\n", ggml_type_name(as->type),
                           as->name[0] != '\0' ? as->name : "(unnamed)", e);
            return false;
        }
        uint32_t n_pad = 0;
        if (!moe_expert_repack_host(as->type, raw.data(), 0, 0, spec.k, spec.n, w_q, w_d, w_m, n_pad) ||
            n_pad != spec.n_pad || w_q.size() != spec.wq_plane_bytes ||
            w_d.size() != static_cast<size_t>(spec.wd_plane_elems) * 2u || !w_m.empty()) {
            GGML_LOG_ERROR("ggml-gaudi: %s slot arena: host repack failed at expert %u\n",
                           ggml_type_name(as->type), e);
            return false;
        }
        std::memcpy(host_wq.data() + static_cast<size_t>(e) * spec.wq_plane_bytes, w_q.data(),
                    spec.wq_plane_bytes);
        std::memcpy(host_wd.data() + static_cast<size_t>(e) * spec.wd_plane_elems * 2u, w_d.data(),
                    static_cast<size_t>(spec.wd_plane_elems) * 2u);
    }
    repack_alloc aq = repack_alloc_device(ar, fd, static_cast<size_t>(spec.wq_total_bytes));
    repack_alloc ad = repack_alloc_device(ar, fd, static_cast<size_t>(spec.wd_total_bytes));
    if (aq.va == 0 || ad.va == 0) {
        GGML_LOG_WARN("ggml-gaudi: %s slot arena: %.1f MiB allocation failed — arena unavailable\n",
                      ggml_type_name(as->type), (spec.wq_total_bytes + spec.wd_total_bytes) / 1024.0 / 1024.0);
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    if (!s.copy_h2d(aq.va, host_wq.data(), static_cast<size_t>(spec.wq_total_bytes)) ||
        !s.copy_h2d(ad.va, host_wd.data(), static_cast<size_t>(spec.wd_total_bytes))) {
        GGML_LOG_ERROR("ggml-gaudi: %s slot arena: upload failed\n", ggml_type_name(as->type));
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    repack_entry re;
    re.fd   = fd;
    re.src  = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(as->data));
    re.allocs.push_back(aq);
    re.allocs.push_back(ad);
    st.type = as->type;
    st.k    = spec.k;
    st.n    = spec.n;
    st.n_as = spec.n_as;
    entry_set(ar, st.entry, st.has, std::move(re));
    GGML_LOG_INFO("ggml-gaudi: %s slot arena %s: %u experts, %.1f + %.1f MiB\n", ggml_type_name(as->type),
                  as->name[0] != '\0' ? as->name : "(unnamed)", spec.n_as, spec.wq_total_bytes / 1024.0 / 1024.0,
                  spec.wd_total_bytes / 1024.0 / 1024.0);
    const uint64_t slice_va = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(as->data)) +
                              static_cast<uint64_t>(expert) * as->nb[2];
    out->natural         = repack_entry{};
    out->natural.fd      = fd;
    out->natural.src     = slice_va;
    repack_alloc sq      = aq;
    repack_alloc sd      = ad;
    sq.va = aq.va + moe_slot_quant_wq_slice_offset(spec, expert);
    sd.va = ad.va + moe_slot_quant_wd_slice_offset(spec, expert) * 2ull;
    out->natural.allocs = { sq, sd };
    out->has_natural    = true;
    return true;
}

// h1458: on-demand entry for the slot dispatch's first pass (Q4_0 or Q8_0).
// Same fill and stale-check path as the host-grouped route's eager first-
// expert fill; the caller has already checked the shape predicate (including
// the type's slot knob) and device residency. Returns true iff the complete
// arena is presented after the call.
bool gaudi_moe_slot_quant_arena_ensure(gaudi_arena & ar, int fd, const struct ggml_tensor * as) {
    if (as == nullptr || fd < 0 || as->data == nullptr || as->ne[0] <= 0 || as->ne[1] <= 0 ||
        as->ne[2] <= 0) {
        return false;
    }
    const int64_t K = as->ne[0], N = as->ne[1], n_as = as->ne[2];
    if (as->nb[0] != ggml_type_size(as->type) || as->nb[1] != ggml_row_size(as->type, K) ||
        as->nb[2] < static_cast<size_t>(N) * static_cast<size_t>(as->nb[1])) {
        return false;
    }
    moe_slot_quant_arena_spec spec;
    if (!moe_slot_quant_arena_spec_of(as->type, static_cast<uint32_t>(K), static_cast<uint32_t>(N),
                                      static_cast<uint32_t>(n_as), &spec)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(ar.mu);
    gaudi_tensor_extra * ex = tensor_extra(as);
    if (ex == nullptr) {
        return false;
    }
    gaudi_tensor_extra out{};
    return moe_slot_arena_ensure_locked(ar, fd, as, /*expert=*/0u, spec, ex, &out);
}

// h1408: per-expert natural-plane repack of a 3-D quantized expert weight.
// Keyed on the whole tensor's extra (one moe_experts entry per expert, stale
// check = the slice VA as->data + e*nb[2]) and copied into `out` so a
// synthetic 2-D slice tensor with extra = out hits the dense route's repack
// cache. Slice bytes are read from the device because the dense quantized
// repacks use w->data as a device VA (the P1a residency rule).
bool gaudi_moe_expert_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * as, uint32_t expert,
                             gaudi_tensor_extra * out) {
    if (out == nullptr) {
        return false;
    }
    *out = gaudi_tensor_extra{};
    if (as == nullptr || fd < 0 || as->data == nullptr || as->ne[0] <= 0 || as->ne[1] <= 0 ||
        as->ne[2] <= 0 || expert >= static_cast<uint32_t>(as->ne[2])) {
        return false;
    }
    const uint32_t k = static_cast<uint32_t>(as->ne[0]);
    const uint32_t n = static_cast<uint32_t>(as->ne[1]);
    moe::expert_repack_spec spec;
    if (!moe::expert_repack_spec_of(as->type, k, n, &spec)) {
        return false;
    }
    const uint64_t slice_va =
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(as->data)) + static_cast<uint64_t>(expert) * as->nb[2];
    std::lock_guard<std::mutex> lock(ar.mu);
    gaudi_tensor_extra * ex = tensor_extra(as);
    if (ex == nullptr) {
        no_repack_slot(as);
        return false;
    }
    // h1458: under the type's slot knob, a slot-eligible Q4_0 / Q8_0 expert
    // tensor gets its full contiguous arena on the first expert repack; the
    // dense host-grouped route still executes on the returned slice until the
    // predicate sees the complete arena. The slot dispatch also calls the same
    // fill on demand when it runs before any host-grouped repack. The two
    // knobs are independent: GGML_GAUDI_MOE_SLOT_QUANT for Q4_0,
    // GGML_GAUDI_MOE_SLOT_QUANT_Q8 for Q8_0 (both default ON, exactly "0"
    // off).
    const bool slot_type = as->type == GGML_TYPE_Q4_0 || as->type == GGML_TYPE_Q8_0;
    const bool slot_knob = as->type == GGML_TYPE_Q8_0 ? backend_knobs::instance().moe_slot_quant_q8()
                                                      : backend_knobs::instance().moe_slot_quant();
    if (slot_type && slot_knob) {
        moe_slot_quant_arena_spec aspec;
        if (moe_slot_quant_arena_spec_of(as->type, k, n, static_cast<uint32_t>(as->ne[2]), &aspec)) {
            if (moe_slot_arena_ensure_locked(ar, fd, as, expert, aspec, ex, out)) {
                return true;
            }
            GGML_LOG_WARN("ggml-gaudi: moe expert repack: %s slot arena failed for %s; falling back to "
                          "per-expert planes\n", ggml_type_name(as->type),
                          as->name[0] != '\0' ? as->name : "(unnamed)");
        }
    }
    try {
        if (ex->moe_experts.size() < static_cast<size_t>(as->ne[2])) {
            ex->moe_experts.resize(static_cast<size_t>(as->ne[2]));
        }
    } catch (const std::exception &) {
        return false;
    }
    gaudi_tensor_extra::moe_expert_entry & slot = ex->moe_experts[expert];
    if (slot.has_natural && slot.natural.src == slice_va) {
        out->natural     = slot.natural;
        out->has_natural = true;
        return true;
    }
    if (slot.has_natural) {
        entry_clear(ar, slot.natural, slot.has_natural, fd);
    }
    ggml::gaudi::hlthunk_session & s = ggml::gaudi::gaudi_session_for_fd(fd);
    std::vector<uint8_t> host(spec.src_bytes);
    if (!s.copy_d2h(host.data(), slice_va, spec.src_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: moe expert repack: reading %s[%u] failed\n",
                       as->name[0] != '\0' ? as->name : "(unnamed)", expert);
        return false;
    }
    std::vector<uint8_t> w_q;
    std::vector<uint8_t> w_d;
    std::vector<uint8_t> w_m;
    uint32_t             n_pad = 0;
    if (!moe_expert_repack_host(as->type, host.data(), 0, 0, k, n, w_q, w_d, w_m, n_pad) ||
        n_pad != spec.n_pad || w_q.size() != spec.wq_bytes || w_d.size() != spec.wd_bytes ||
        w_m.size() != spec.wm_bytes) {
        return false;
    }
    repack_alloc aq = repack_alloc_device(ar, fd, spec.wq_bytes);
    repack_alloc ad = repack_alloc_device(ar, fd, spec.wd_bytes);
    repack_alloc am = spec.wm_bytes != 0 ? repack_alloc_device(ar, fd, spec.wm_bytes) : repack_alloc{};
    if (aq.va == 0 || ad.va == 0 || (spec.wm_bytes != 0 && am.va == 0)) {
        GGML_LOG_WARN("ggml-gaudi: moe expert repack: %.1f MiB allocation failed — expert unavailable\n",
                      (spec.wq_bytes + spec.wd_bytes + spec.wm_bytes) / 1024.0 / 1024.0);
        repack_release_allocs(fd, { aq, ad, am });
        return false;
    }
    if (!s.copy_h2d(aq.va, w_q.data(), spec.wq_bytes) || !s.copy_h2d(ad.va, w_d.data(), spec.wd_bytes) ||
        (spec.wm_bytes != 0 && !s.copy_h2d(am.va, w_m.data(), spec.wm_bytes))) {
        GGML_LOG_ERROR("ggml-gaudi: moe expert repack: upload failed\n");
        repack_release_allocs(fd, { aq, ad, am });
        return false;
    }
    repack_entry e;
    e.fd = fd;
    e.src = slice_va;
    e.allocs.push_back(aq);
    e.allocs.push_back(ad);
    if (spec.wm_bytes != 0) {
        e.allocs.push_back(am);
    }
    entry_set(ar, slot.natural, slot.has_natural, std::move(e));
    out->natural     = slot.natural;
    out->has_natural = true;
    return true;
}
}  // namespace ggml::gaudi

void gaudi_gemv_repack_forget(ggml::gaudi::gaudi_arena & ar, const struct ggml_tensor * t) {
    std::lock_guard<std::mutex> lock(ar.mu);
    gaudi_tensor_extra * ex = tensor_extra(t);
    if (ex == nullptr) {
        return;
    }
    entry_clear(ar, ex->natural, ex->has_natural, -1);
    // h266: the block-128 plane is a second plane for the same tensor; both
    // must go (a rewritten tensor invalidates both).
    entry_clear(ar, ex->blk128, ex->has_blk128, -1);
    // h1363: the resident f16 copy shares the same lifetime/stale check.
    entry_clear(ar, ex->f16copy, ex->has_f16copy, -1);
    ex->f16copy_ab = false;
    // h1403: the F8_E4M3 weight's fp8_143 plane (+ row_mult vector).
    entry_clear(ar, ex->fp8plane, ex->has_fp8plane, -1);
    ex->fp8_remapped_rows = 0;
    // h1408: per-expert quantized repacks share the same lifetime.
    for (auto & me : ex->moe_experts) {
        entry_clear(ar, me.natural, me.has_natural, -1);
    }
    ex->moe_experts.clear();
    // h1458: the Q4_0 slot arena shares the same lifetime/stale check.
    entry_clear(ar, ex->moe_slot_arena.entry, ex->moe_slot_arena.has, -1);
    ex->moe_slot_arena.clear();
}

// D17: free_buffer releases everything its tensors' extras own (the buffer's
// free point), then release_fd_arena decides whether the arena can go.
void gaudi_repack_extra_clear(ggml::gaudi::gaudi_arena & ar, ggml::gaudi::gaudi_tensor_extra & ex) {
    std::lock_guard<std::mutex> lock(ar.mu);
    entry_clear(ar, ex.natural, ex.has_natural, -1);
    entry_clear(ar, ex.blk128, ex.has_blk128, -1);
    entry_clear(ar, ex.f16copy, ex.has_f16copy, -1);
    ex.f16copy_ab = false;
    entry_clear(ar, ex.fp8plane, ex.has_fp8plane, -1);
    ex.fp8_remapped_rows = 0;
    for (auto & me : ex.moe_experts) {
        entry_clear(ar, me.natural, me.has_natural, -1);
    }
    ex.moe_experts.clear();
    // h1458: the Q4_0 slot arena shares the same lifetime/stale check.
    entry_clear(ar, ex.moe_slot_arena.entry, ex.moe_slot_arena.has, -1);
    ex.moe_slot_arena.clear();
}

#else
// non-GNU toolchains never reach the hlthunk launcher, so nothing to drop
void gaudi_gemv_repack_forget(ggml::gaudi::gaudi_arena & ar, const struct ggml_tensor * t) {
    GGML_UNUSED(ar);
    GGML_UNUSED(t);
}
void gaudi_repack_extra_clear(ggml::gaudi::gaudi_arena & ar, ggml::gaudi::gaudi_tensor_extra & ex) {
    GGML_UNUSED(ar);
    GGML_UNUSED(ex);
}
namespace ggml::gaudi {
uint64_t gaudi_gemv_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w) {
    GGML_UNUSED(ar);
    GGML_UNUSED(fd);
    GGML_UNUSED(w);
    return 0;
}

bool gaudi_q8_0_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                       uint64_t & w_d) {
    GGML_UNUSED(ar);
    GGML_UNUSED(fd);
    GGML_UNUSED(w);
    w_q = w_d = 0;
    return false;
}

bool gaudi_q4_0_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                       uint64_t & w_d) {
    GGML_UNUSED(ar);
    GGML_UNUSED(fd);
    GGML_UNUSED(w);
    w_q = w_d = 0;
    return false;
}

bool gaudi_moe_expert_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * as, uint32_t expert,
                             gaudi_tensor_extra * out) {
    GGML_UNUSED(ar);
    GGML_UNUSED(fd);
    GGML_UNUSED(as);
    GGML_UNUSED(expert);
    GGML_UNUSED(out);
    return false;
}

bool gaudi_moe_slot_quant_arena_ensure(gaudi_arena & ar, int fd, const struct ggml_tensor * as) {
    GGML_UNUSED(ar);
    GGML_UNUSED(fd);
    GGML_UNUSED(as);
    return false;
}

bool gaudi_q4_0_blk128_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                              uint64_t & w_d, uint32_t & n_pad) {
    GGML_UNUSED(ar);
    GGML_UNUSED(fd);
    GGML_UNUSED(w);
    w_q = w_d = 0;
    n_pad      = 0;
    return false;
}

// h275: the graph-entry walk is a no-op without the launcher stack (the stub
// q4_blk128 repack above cannot allocate a plane anyway).
void gaudi_q4_0_blk128_prewarm(ggml::gaudi::gaudi_arena & ar, ggml::gaudi::launcher & l,
                               const struct ggml_cgraph * cgraph) {
    GGML_UNUSED(ar);
    GGML_UNUSED(l);
    GGML_UNUSED(cgraph);
}

uint64_t gaudi_q4_0_blk128_plane(ggml::gaudi::gaudi_dispatch_state & state, int fd, uint32_t k,
                                 uint32_t n_tok, const struct ggml_tensor * act) {
    GGML_UNUSED(state);
    GGML_UNUSED(fd);
    GGML_UNUSED(k);
    GGML_UNUSED(n_tok);
    GGML_UNUSED(act);
    return 0;
}

uint64_t gaudi_iq4_xs_lut(ggml::gaudi::gaudi_dispatch_state & state, int fd) {
    GGML_UNUSED(state);
    GGML_UNUSED(fd);
    return 0;
}

uint64_t gaudi_mxfp4_lut(ggml::gaudi::gaudi_dispatch_state & state, int fd) {
    GGML_UNUSED(state);
    GGML_UNUSED(fd);
    return 0;
}
}  // namespace ggml::gaudi
#endif
#endif
