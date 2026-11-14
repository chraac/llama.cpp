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

// Q4_0 blk128 (h223): the plane for the 128-row-block / 512-row-item body
// (gemv_q4_0_blk128shufprobe). Same byte volume as q4_0_repack_host, a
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
// Flat q index: item*(nb*8192) + b*8192 + bi*2048 + cc*256 + 2*perm(r) (+1).
// n_pad must be a 512-row multiple (RB=4); rows [n, n_pad) stay zero.
//
// perm(r) = 2*(r&63) + (r>>6) is the EPILOGUE's row order. The body folds
// ia.v1 + ia.v2 into one int16 per row and converts with the DEFAULT (swizzled)
// convert_short128_to_float128 option, which de-interleaves: fold lane 2j ->
// f.v1[j], fold lane 2j+1 -> f.v2[j]. The stores take f.v1 to the low 64 rows of
// a 128-row block and f.v2 to the high 64, so the plane must put row r at fold
// lane perm(r) -- i.e. at position 2*perm(r). Writing 2r instead is the h223
// card failure, fitted exactly by h235 (q4_blk128_stagefit.py, epi=perm4, both
// captured runs). h238 fixed the same defect from the body side (SW_LINEAR),
// which costs 8 unpack.i16 + 8 mov_dg per 32-k block; the plane carries it here
// for zero bytes. perm() is a bijection on each 128-row block, so the 2048-B bi
// region and the rows [n, n_pad) zero-fill are unaffected.
void q4_0_blk128_repack_host(const void * src, uint32_t k, uint32_t n, uint32_t n_pad, uint8_t * dst_q,
                             uint16_t * dst_d) {
    const uint32_t  nb = k / 32;
    const uint8_t * s  = (const uint8_t *) src;

    for (uint32_t row = 0; row < n; ++row) {
        const uint32_t item = row / 512;  // 512-row item (kernel rb)
        const uint32_t loc  = row % 512;
        const uint32_t bi   = loc / 128;  // row block within the item
        const uint32_t r    = loc % 128;  // row within the block
        const uint32_t perm = 2 * (r & 63) + (r >> 6);  // epilogue row order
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
                const size_t  off = base + (size_t) cc * 256 + 2 * perm;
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

}  // namespace ggml::gaudi
