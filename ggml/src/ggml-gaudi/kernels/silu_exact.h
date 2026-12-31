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

// silu_exact.h — h1485: bit-exact f32 SiLU for Gaudi2 TPC.
//
// Lane-wise:
//     y = x / (1.f + exp(-x))
// bit-identical to the ggml-cpu SIMD reference that actually runs on a
// contiguous 10240-float tensor on x86-64 with GGML_AVX2 + GGML_FMA (the card
// build: GGML_NATIVE=OFF -> INS_ENB=ON -> -mavx2 -mfma, GGML_AVX512 default
// OFF):
//
//   ggml/src/ggml-cpu/ops.cpp:2598-2634  ggml_compute_forward_silu_f32
//     -> ggml/src/ggml-cpu/vec.cpp:495-534  ggml_vec_silu_f32
//        -> vec.cpp:501-505  _mm256_storeu_ps(y+i, ggml_v_silu(_mm256_loadu_ps(x+i)))
//           (n = 10240 is a multiple of 8, so the scalar ggml_silu_f32 tail
//            never runs)
//        -> vec.h:1316-1324  ggml_v_silu(__m256 x)
//             neg_x = subps(0, x); e = ggml_v_expf(neg_x); y = divps(x, addps(1, e))
//        -> vec.h:1300-1344  ggml_v_expf(__m256 x): the Arm optimized-routines
//             f32 expf: a magic-constant rounding FMA, a two-FMA reduced
//             argument, a degree-5 Horner polynomial and a bit-built 2^n scale,
//             plus the |n| > 126 overflow/underflow slow path.
//
// Note this is NOT the libm expf of ggml-cpu/unary-ops.cpp op_sigmoid: the
// vector kernel in vec.h is an ~1.5-ulp polynomial approximation, and it is
// what the CPU backend executes for a dense f32 SILU on this host.
//
// TPC mapping.  The TPC f32 vector unit flushes subnormal operands/results to
// +0 and canonicalises NaN results (kernels/tests/sigmoid_exact_f32_test.cpp
// control), while its u32 lanes and bitcasts are exact.  The body therefore
// runs the same operation sequence with v_f32_mac_b (single-rounded FMA),
// v_f32_mul_b/sub_b/add_b, does the exponent/index arithmetic (bits(z) << 23,
// k = e + 0x3f800000, g/s1/s2, the ordered masks on n) in u32 bit arithmetic,
// and finishes with fx_div_bits (f32_exact_ops.h), the correctly rounded IEEE
// quotient.  Every input where a subnormal intermediate can appear lies in a
// region whose final s = RN(1 + exp) is 1.0 or 2.0 regardless of the flushed
// bits (verified exhaustively over a flush-model sweep: scratch h1485
// run_logs/gaudi/device/h1485_silu/flush_check.cpp, 0 mismatches in
// 114,287,042 inputs against the AVX2 intrinsics), and every input whose
// result depends on the exp bits (|exp| > 2^-24) has all operands and results
// normal, where the TPC f32 ops are IEEE.  NaN input x ends at
// fx_div_bits(x, NaN) = quiet(x), the CPU's divps(src1 = x) payload.
//
// Exact-store note: the result is returned as a u32 BIT PATTERN (the exact
// normal/subnormal/NaN bits) and stored through v_u32_st_tnsr, like
// sigmoid_exact.h.
//
// Interface: ggml_silu_exact_bits_f32(float64 x) -> uint64 (64-lane bit
// pattern), branch-free.  For host-twin tests the same source compiles with
// tests/h1441-host-twin-shim.h, whose float ops are plain IEEE with no flush
// (the twin checks the formula == AVX2 vec.h replica; the simulator test
// kernels/tests/silu_exact_f32_test.cpp checks the flush model).

#ifndef GAUDI_SILU_EXACT_H_INCLUDED
#define GAUDI_SILU_EXACT_H_INCLUDED

#include "f32_exact_ops.h"

// The ggml-cpu vec.h AVX2+FMA constants, verbatim.
//   r      0x1.8p23f       magic rounding constant (ulp 1, even)
//   L      0x1.715476p+0f  log2(e) rounded to f32
//   c1     0x1.62e4p-1f    ln(2) high
//   c2     0x1.7f7d1cp-20f ln(2) low
//   K1..K5 degree-5 exp(b) - 1 polynomial (Horner, FMA)
#define SILU_R     0x1.8p23f
#define SILU_L     0x1.715476p+0f
#define SILU_C1    0x1.62e4p-1f
#define SILU_C2    0x1.7f7d1cp-20f
#define SILU_K1    0x1.0e4020p-7f
#define SILU_K2    0x1.573e2ep-5f
#define SILU_K3    0x1.555e66p-3f
#define SILU_K4    0x1.fffdb6p-2f
#define SILU_K5    0x1.ffffecp-1f

static inline uint64 ggml_silu_exact_bits_f32(float64 x)
{
    const uint64 xb = as_uint64(x);

    // neg_x = subps(0, x)  (NOT -x: 0 - +0 = +0 and 0 - NaN keeps the sign;
    // the TPC sub flushes subnormal x, which lands in the s = 2 region)
    const float64 neg_x = v_f32_sub_b((float64) 0.0f, x);

    // ---- ggml-cpu vec.h ggml_v_expf(neg_x), AVX2+FMA ----
    const float64 r     = (float64) SILU_R;
    const float64 z     = v_f32_mac_b(neg_x, (float64) SILU_L, r);   // fmadd(neg_x, L, r)
    const float64 n     = v_f32_sub_b(z, r);                         // z - r (integer-valued)
    const float64 inner = v_f32_mac_b(n, (float64) SILU_C1, neg_x, SW_NEG);  // fnmadd(n, c1, neg_x)
    const float64 b     = v_f32_mac_b(n, (float64) SILU_C2, inner, SW_NEG);  // fnmadd(n, c2, inner)

    // e = bits(z) << 23 ; k = e + bits(1.0f)   (pure u32, mod 2^32)
    const uint64  e_bits = v_u32_shl_b(as_uint64(z), (int64) 23);
    const uint64  k_bits = v_u32_add_b(e_bits, 0x3f800000u);
    const float64 k      = as_float64(k_bits);

    const float64 u  = v_f32_mul_b(b, b);
    const float64 p2 = v_f32_mac_b((float64) SILU_K1, b, (float64) SILU_K2);
    const float64 p1 = v_f32_mac_b((float64) SILU_K3, b, (float64) SILU_K4);
    const float64 p3 = v_f32_mac_b(p2, u, p1);
    const float64 p4 = v_f32_mul_b((float64) SILU_K5, b);
    const float64 j  = v_f32_mac_b(p3, u, p4);

    // per-lane fast path: fmadd(j, k, k)
    const float64 fast = v_f32_mac_b(j, k, k);

    // ---- ordered compare masks on the n bits (NaN compares false) ----
    const uint64 nb       = as_uint64(n);
    const uint64 abn      = v_u32_and_b(nb, 0x7fffffffu);
    // abn <= inf (1/0; false for NaN) — written with grt (0 or 1) so only
    // the already-shipped u32 select forms are used
    const uint64 not_nan  = v_u32_sel_grt_u32_b(abn, 0x7f800000u, 0u, 1u);
    const uint64 c_gt     = v_u32_sel_grt_u32_b(abn, 0x42fc0000u, 1u, 0u);  // |n| > 126.0f
    const uint64 d_gt     = v_u32_sel_grt_u32_b(abn, 0x43400000u, 1u, 0u);  // |n| > 192.0f
    const uint64 c_sel    = v_u32_and_b(c_gt, not_nan);
    const uint64 d_sel    = v_u32_and_b(d_gt, not_nan);
    // ordered n <= 0: +-0 (0x00000000 / 0x80000000) or negative finite/inf
    // (0x80000001..0xff800000); NaN and positive values are false.
    const uint64 le0_a    = v_u32_sel_geq_u32_b(nb, 0x80000000u, 1u, 0u);
    const uint64 le0_b    = v_u32_sel_grt_u32_b(nb, 0xff800000u, 0u, 1u);  // nb <= -inf
    const uint64 le0_0    = v_u32_sel_eq_u32_b(nb, 0x00000000u, 1u, 0u);
    const uint64 le0      = v_u32_or_b(le0_0, v_u32_and_b(le0_a, le0_b));

    // cmple_ps(n, 0) ? 0x82000000 : 0
    const uint64  g      = v_u32_sel_neq_u32_b(le0, 0u, 0x82000000u, 0u);
    const uint64  s1_b   = v_u32_add_b(g, 0x7f000000u);
    const uint64  s2_b   = v_u32_sub_b(e_bits, g);
    const float64 s1     = as_float64(s1_b);
    const float64 s2     = as_float64(s2_b);
    const float64 slow_c = v_f32_mul_b(v_f32_mac_b(s2, j, s2), s1);  // fmadd(s2,j,s2) * s1
    const float64 slow_d = v_f32_mul_b(s1, s1);                       // s1 * s1

    // expf = d ? s1*s1 : (c ? slow_c : fast)
    const uint64  exp_c_bits = v_u32_sel_neq_u32_b(c_sel, 0u, as_uint64(slow_c), as_uint64(fast));
    const uint64  exp_bits   = v_u32_sel_neq_u32_b(d_sel, 0u, as_uint64(slow_d), exp_c_bits);
    const float64 expv       = as_float64(exp_bits);

    // s = addps(1.0f, exp) ; y = divps(x, s)  (fx_div_bits: exact IEEE quotient,
    // SSE dest = a = x, so a NaN x returns quiet(x))
    const float64 s = v_f32_add_b((float64) 1.0f, expv);
    return fx_div_bits(xb, as_uint64(s));
}

#endif  // GAUDI_SILU_EXACT_H_INCLUDED
