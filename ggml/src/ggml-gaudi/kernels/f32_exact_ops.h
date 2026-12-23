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

// f32_exact_ops.h — bit-exact f32 multiply and add for Gaudi2 TPC.
//
// The TPC f32 vector unit (as modelled by simulator 1.24.2 and measured on the
// shipped mul_f32 control, see kernels/tests/sigmoid_exact_f32_test.cpp) flushes
// subnormal operands and results to zero and canonicalises NaN results
// (0x7fffffff).  The tensor unit's load/store pipes do NOT: a v_u32 load/store
// preserves every 32-bit pattern, and a f32 load/store preserves subnormals and
// NaN payloads bitwise.  These helpers therefore work on raw u32 bit patterns
// (uint64, 64 lanes) and only ever feed *normal* f32 values to v_f32_*
// arithmetic; subnormal results are rounded on the 2^-149 grid in integer/
// scaled-normal arithmetic and NaN/inf/zero classes are assembled in bits.
//
// Interface:
//   fx_mul_bits(a, b)   -> bit pattern of RN_even(a * b), a then b (SSE mulss
//                          with a as destination: if a is NaN its quieted
//                          payload wins, else b's; 0*inf -> 0xffc00000).
//   fx_add_bits(a, b)   -> bit pattern of RN_even(a + b), a then b (SSE addss
//                          with a as destination: a's quieted NaN wins; inf-inf
//                          -> 0xffc00000).
// The caller stores the result through v_u32_st_tnsr / v_u32_st_tnsr_partial
// (the descriptor's element size is 4 B; there is no f32 dtype field in the TPC
// tensor descriptor, so the same flat descriptor serves both).
//
// Both helpers are exact for every f32 bit pattern pair (finite incl.
// subnormal, +-0, +-inf, quiet/signaling NaN).  The host twin
// (tests/test-gaudi-h1441-twin.cpp + tests/h1441-host-twin-shim.h) compiles
// this header with the scalar host shims and checks it bitwise against C
// a*b / a+b.

#pragma once

// ---------------------------------------------------------------------------
// scalar helpers on 64-lane vectors
// ---------------------------------------------------------------------------

typedef struct {
    float64 s;
    float64 e;
} fx_se_t;

// Knuth TwoSum: s + e == a + b exactly (operands in the normal range).
static inline fx_se_t fx_two_sum(float64 a, float64 b)
{
    const float64 s  = v_f32_add_b(a, b);
    const float64 v  = v_f32_sub_b(s, a);
    const float64 e1 = v_f32_sub_b(a, v_f32_sub_b(s, v));
    const float64 e2 = v_f32_sub_b(b, v);
    fx_se_t r;
    r.s = s;
    r.e = v_f32_add_b(e1, e2);
    return r;
}

// floor(log2(m)) for m in [1, 2^23-1] (returns 0 for m == 0).
static inline uint64 fx_msb23(uint64 m)
{
    uint64 v   = m;
    uint64 msb = 0u;

    uint64 g = v_u32_sel_geq_u32_b(v, 0x10000u, 1u, 0u);
    v = v_u32_sel_neq_u32_b(g, 0u, v_u32_shr_b(v, (int64) 16), v);
    msb = v_u32_sel_neq_u32_b(g, 0u, v_u32_add_b(msb, 16u), msb);

    g = v_u32_sel_geq_u32_b(v, 0x100u, 1u, 0u);
    v = v_u32_sel_neq_u32_b(g, 0u, v_u32_shr_b(v, (int64) 8), v);
    msb = v_u32_sel_neq_u32_b(g, 0u, v_u32_add_b(msb, 8u), msb);

    g = v_u32_sel_geq_u32_b(v, 0x10u, 1u, 0u);
    v = v_u32_sel_neq_u32_b(g, 0u, v_u32_shr_b(v, (int64) 4), v);
    msb = v_u32_sel_neq_u32_b(g, 0u, v_u32_add_b(msb, 4u), msb);

    g = v_u32_sel_geq_u32_b(v, 0x4u, 1u, 0u);
    v = v_u32_sel_neq_u32_b(g, 0u, v_u32_shr_b(v, (int64) 2), v);
    msb = v_u32_sel_neq_u32_b(g, 0u, v_u32_add_b(msb, 2u), msb);

    g = v_u32_sel_geq_u32_b(v, 0x2u, 1u, 0u);
    msb = v_u32_sel_neq_u32_b(g, 0u, v_u32_add_b(msb, 1u), msb);
    return msb;
}

// Normalize a finite f32 magnitude (exp field e, mantissa m) into
// value = M * 2^q with M in [2^23, 2^24).  Subnormals (e == 0, m != 0) shift
// left so bit 23 is set and carry q = msb - 172; normals carry q = e - 150.
// Special lanes (e == 255 or m == 0) produce harmless finite values that the
// caller selects away.
typedef struct {
    uint64 M;
    uint64 q;
} fx_norm_t;

static inline fx_norm_t fx_normalize(uint64 e, uint64 m)
{
    const uint64 msb       = fx_msb23(m);
    const uint64 shift_sub = v_u32_sub_b(23u, msb);
    const uint64 is_sub    = v_u32_sel_eq_u32_b(e, 0u, 1u, 0u);
    const uint64 M_norm    = v_u32_or_b(m, 0x800000u);
    const uint64 M_sub     = v_u32_shl_b(m, as_int64(shift_sub));
    fx_norm_t r;
    r.M = v_u32_sel_neq_u32_b(is_sub, 0u, M_sub, M_norm);
    const uint64 q_norm = v_u32_sub_b(e, 150u);
    const uint64 q_sub  = v_u32_sub_b(msb, 172u);
    r.q = v_u32_sel_neq_u32_b(is_sub, 0u, q_sub, q_norm);
    return r;
}

// Parity (0/1) of an integer-valued non-negative f32 in [0, 2^24].
static inline uint64 fx_int_parity(float64 v)
{
    const uint64 vb = as_uint64(v);
    const uint64 ep = v_u32_and_b(v_u32_shr_b(vb, 23), 0xffu);
    const uint64 h24 = v_u32_or_b(v_u32_and_b(vb, 0x007fffffu), 0x800000u);
    uint64       sh  = v_u32_sub_b(150u, ep);
    sh               = v_u32_sel_grt_u32_b(sh, 31u, 31u, sh);
    uint64 p         = v_u32_and_b(v_u32_shr_b(h24, as_int64(sh)), 1u);
    p                = v_u32_sel_eq_u32_b(vb, 0u, 0u, p);
    return p;
}

// Round the exact value (h + l) * 2^S to f32 bits with sign31 already placed
// in bit 31.  h > 0 is a normal f32 that is already the correctly rounded
// 24-bit value of (h + l) at h's own exponent; l is the exact residual
// (|l| <= 0.5 ulp(h)) and S is a signed integer (int64 lanes).
static inline uint64 fx_round_from_df(float64 h, float64 l, int64 S, uint64 sign31)
{
    const uint64 hb = as_uint64(h);
    const uint64 ep = v_u32_and_b(v_u32_shr_b(hb, 23), 0xffu);
    const int64  eres = v_i32_add_b(as_int64(ep), S);

    // normal path: h's mantissa with the exponent field moved to eres
    const uint64 mant    = v_u32_and_b(hb, 0x007fffffu);
    const uint64 norm_b = v_u32_or_b(v_u32_or_b(sign31, v_u32_shl_b(as_uint64(eres), 23)), mant);
    const uint64 inf_b  = v_u32_or_b(sign31, 0x7f800000u);
    const uint64 rest   = v_u32_sel_grt_i32_b(eres, (int64) 254, inf_b, norm_b);

    // subnormal path (eres <= 0): round (h + l) * 2^S to the 2^-149 grid.
    // J = RN_even((h + l) * 2^(S + 149)); when k = S + 149 < -2 then
    // |h + l| < 4 and J < 0.5, so the result is +-0.
    const int64  k    = v_i32_add_b(S, (int64) 149);
    int64        kc   = v_i32_sel_less_i32_b(k, (int64) -3, (int64) -3, k);
    kc                = v_i32_sel_grt_i32_b(kc, (int64) 69, (int64) 69, kc);
    const uint64 p2b  = v_u32_shl_b(as_uint64(v_i32_add_b(kc, (int64) 127)), 23);
    const float64 pow2k = as_float64(p2b);
    const float64 h2 = v_f32_mul_b(h, pow2k);  // normal in the active band
    const float64 l2 = v_f32_mul_b(l, pow2k);  // residual, normal or 0

    const float64 iA = v_f32_nearbyint_b(h2, SW_RHNE);
    const float64 r1 = v_f32_sub_b(h2, iA);    // exact, in [-0.5, 0.5]
    const fx_se_t ts = fx_two_sum(r1, l2);     // F = ts.s + ts.e exact

    // Compare F with +0.5 and -0.5 using the exact high/low pair.
    const uint64 s_gt_half = v_u32_sel_grt_f32_b(ts.s, 0.5f, 1u, 0u);
    const uint64 s_eq_half = v_u32_sel_eq_f32_b(ts.s, 0.5f, 1u, 0u);
    const uint64 e_pos     = v_u32_sel_grt_f32_b(ts.e, 0.0f, 1u, 0u);
    const uint64 e_neg     = v_u32_sel_less_f32_b(ts.e, 0.0f, 1u, 0u);
    const uint64 e_zero    = v_u32_sel_eq_f32_b(ts.e, 0.0f, 1u, 0u);
    const uint64 s_lt_nhg  = v_u32_sel_less_f32_b(ts.s, -0.5f, 1u, 0u);
    const uint64 s_eq_nhg  = v_u32_sel_eq_f32_b(ts.s, -0.5f, 1u, 0u);

    const uint64 above    = v_u32_or_b(s_gt_half, v_u32_and_b(s_eq_half, e_pos));
    const uint64 below    = v_u32_or_b(s_lt_nhg, v_u32_and_b(s_eq_nhg, e_neg));
    const uint64 tie_up   = v_u32_and_b(s_eq_half, e_zero);
    const uint64 tie_dn   = v_u32_and_b(s_eq_nhg, e_zero);

    const uint64 odd = fx_int_parity(iA);
    const uint64 up  = v_u32_or_b(above, v_u32_and_b(tie_up, odd));
    const uint64 dn  = v_u32_or_b(below, v_u32_and_b(tie_dn, odd));

    uint64 iF_bits = v_u32_sel_neq_u32_b(up, 0u, 0x3f800000u, 0u);  // +1.0f
    iF_bits = v_u32_sel_neq_u32_b(dn, 0u, 0xbf800000u, iF_bits);     // -1.0f
    const float64 Jf = v_f32_add_b(iA, as_float64(iF_bits));

    // Only lanes in the active subnormal band (eres <= 0 and k >= -2) may
    // convert J to u32; other lanes hold large/invalid values here (selected
    // away below) and an out-of-range f32->u32 convert is not well defined.
    const uint64 active = v_u32_and_b(v_u32_sel_leq_i32_b(eres, 0, 1u, 0u),
                                      v_u32_sel_geq_i32_b(k, (int64) -2, 1u, 0u));
    const uint64 Jf_bits = v_u32_sel_neq_u32_b(active, 0u, as_uint64(Jf), 0u);
    uint64       Jbits   = v_convert_f32_to_u32_b(as_float64(Jf_bits), SW_RHNE);
    const uint64 sub_b   = v_u32_or_b(sign31, Jbits);
    return v_u32_sel_leq_i32_b(eres, 0, sub_b, rest);
}

// ---------------------------------------------------------------------------
// exact f32 multiply: RN_even(a * b), a is the SSE destination operand
// ---------------------------------------------------------------------------
static inline uint64 fx_mul_bits(uint64 a, uint64 b)
{
    const uint64 absa = v_u32_and_b(a, 0x7fffffffu);
    const uint64 absb = v_u32_and_b(b, 0x7fffffffu);
    const uint64 sa   = v_u32_shr_b(a, 31);
    const uint64 sb   = v_u32_shr_b(b, 31);
    const uint64 sgn  = v_u32_shl_b(v_u32_xor_b(sa, sb), 31);
    const uint64 ea   = v_u32_shr_b(absa, 23);
    const uint64 eb   = v_u32_shr_b(absb, 23);
    const uint64 ma   = v_u32_and_b(absa, 0x007fffffu);
    const uint64 mb   = v_u32_and_b(absb, 0x007fffffu);

    const uint64 a_nan  = v_u32_sel_grt_u32_b(absa, 0x7f800000u, 1u, 0u);
    const uint64 b_nan  = v_u32_sel_grt_u32_b(absb, 0x7f800000u, 1u, 0u);
    const uint64 a_inf  = v_u32_sel_eq_u32_b(absa, 0x7f800000u, 1u, 0u);
    const uint64 b_inf  = v_u32_sel_eq_u32_b(absb, 0x7f800000u, 1u, 0u);
    const uint64 a_zero = v_u32_sel_eq_u32_b(absa, 0u, 1u, 0u);
    const uint64 b_zero = v_u32_sel_eq_u32_b(absb, 0u, 1u, 0u);

    const fx_norm_t na = fx_normalize(ea, ma);
    const fx_norm_t nb = fx_normalize(eb, mb);
    const uint64    MA = na.M;
    const uint64    qa = na.q;
    const uint64    MB = nb.M;
    const uint64    qb = nb.q;

    const float64 two_m23 = as_float64((uint64) 0x34000000u);  // 2^-23
    const float64 maf = v_f32_mul_b(v_convert_u32_to_f32_b(MA, SW_RHNE), two_m23);
    const float64 mbf = v_f32_mul_b(v_convert_u32_to_f32_b(MB, SW_RHNE), two_m23);

    // p = RN(maf*mbf), e = exact residual (single-rounded FMA, SW_NEG)
    const float64 p  = v_f32_mul_b(maf, mbf);
    const float64 mm = v_f32_mac_b(maf, mbf, p, SW_NEG);  // p - maf*mbf
    const float64 e  = v_f32_sub_b((float64) 0.0f, mm);

    const int64 S  = v_i32_add_b(v_i32_add_b(as_int64(qa), as_int64(qb)), (int64) 46);
    uint64      res = fx_round_from_df(p, e, S, sgn);

    const uint64 inf_bits  = v_u32_or_b(sgn, 0x7f800000u);
    const uint64 zero_bits = sgn;
    res = v_u32_sel_neq_u32_b(v_u32_or_b(a_zero, b_zero), 0u, zero_bits, res);
    res = v_u32_sel_neq_u32_b(v_u32_or_b(a_inf, b_inf), 0u, inf_bits, res);
    const uint64 invalid = v_u32_or_b(v_u32_and_b(a_inf, b_zero), v_u32_and_b(a_zero, b_inf));
    res = v_u32_sel_neq_u32_b(invalid, 0u, 0xffc00000u, res);
    // NaN: SSE dest operand (a) wins when both are NaN
    res = v_u32_sel_neq_u32_b(b_nan, 0u, v_u32_or_b(b, 0x00400000u), res);
    res = v_u32_sel_neq_u32_b(a_nan, 0u, v_u32_or_b(a, 0x00400000u), res);
    return res;
}

// ---------------------------------------------------------------------------
// exact f32 add: RN_even(a + b), a is the SSE destination operand
// ---------------------------------------------------------------------------
static inline uint64 fx_add_bits(uint64 a, uint64 b)
{
    const uint64 absa = v_u32_and_b(a, 0x7fffffffu);
    const uint64 absb = v_u32_and_b(b, 0x7fffffffu);
    const uint64 sa   = v_u32_shr_b(a, 31);
    const uint64 sb   = v_u32_shr_b(b, 31);
    const uint64 ea   = v_u32_shr_b(absa, 23);
    const uint64 eb   = v_u32_shr_b(absb, 23);
    const uint64 ma   = v_u32_and_b(absa, 0x007fffffu);
    const uint64 mb   = v_u32_and_b(absb, 0x007fffffu);

    const uint64 a_nan  = v_u32_sel_grt_u32_b(absa, 0x7f800000u, 1u, 0u);
    const uint64 b_nan  = v_u32_sel_grt_u32_b(absb, 0x7f800000u, 1u, 0u);
    const uint64 a_inf  = v_u32_sel_eq_u32_b(absa, 0x7f800000u, 1u, 0u);
    const uint64 b_inf  = v_u32_sel_eq_u32_b(absb, 0x7f800000u, 1u, 0u);
    const uint64 a_zero = v_u32_sel_eq_u32_b(absa, 0u, 1u, 0u);
    const uint64 b_zero = v_u32_sel_eq_u32_b(absb, 0u, 1u, 0u);

    const fx_norm_t na = fx_normalize(ea, ma);
    const fx_norm_t nb = fx_normalize(eb, mb);
    const uint64    MA = na.M;
    const uint64    qa = na.q;
    const uint64    MB = nb.M;
    const uint64    qb = nb.q;

    // magnitude order (q, M) lexicographic; q values are signed 32-bit
    const uint64 qgt    = v_u32_sel_grt_i32_b(as_int64(qa), as_int64(qb), 1u, 0u);
    const uint64 qeq    = v_u32_sel_eq_i32_b(as_int64(qa), as_int64(qb), 1u, 0u);
    const uint64 mgrt   = v_u32_sel_grt_u32_b(MA, MB, 1u, 0u);
    const uint64 meq    = v_u32_sel_eq_u32_b(MA, MB, 1u, 0u);
    const uint64 a_ge   = v_u32_or_b(qgt, v_u32_and_b(qeq, v_u32_or_b(mgrt, meq)));
    const uint64 eq_mag = v_u32_and_b(qeq, meq);

    const uint64 bigM   = v_u32_sel_neq_u32_b(a_ge, 0u, MA, MB);
    const uint64 smallM = v_u32_sel_neq_u32_b(a_ge, 0u, MB, MA);
    const uint64 bigq   = v_u32_sel_neq_u32_b(a_ge, 0u, qa, qb);
    const uint64 smallq = v_u32_sel_neq_u32_b(a_ge, 0u, qb, qa);
    const uint64 sgn_b  = v_u32_sel_neq_u32_b(a_ge, 0u, sa, sb);
    const uint64 eqsign = v_u32_sel_eq_u32_b(sa, sb, 1u, 0u);
    const uint64 d      = v_u32_sub_b(bigq, smallq);  // >= 0

    const float64 two_m23 = as_float64((uint64) 0x34000000u);  // 2^-23
    const float64 bigf   = v_f32_mul_b(v_convert_u32_to_f32_b(bigM, SW_RHNE), two_m23);
    const float64 smallf = v_f32_mul_b(v_convert_u32_to_f32_b(smallM, SW_RHNE), two_m23);

    // smallf * 2^-d (clamped to d <= 25: d > 25 selects the exact big input)
    uint64 dc = v_u32_sel_grt_u32_b(d, 25u, 25u, d);
    const uint64 p2b = v_u32_shl_b(v_u32_sub_b(127u, dc), 23);
    const float64 small_scaled = v_f32_mul_b(smallf, as_float64(p2b));
    const float64 neg_small    = v_f32_sub_b((float64) 0.0f, small_scaled);

    const fx_se_t ts_add = fx_two_sum(bigf, small_scaled);
    const fx_se_t ts_sub = fx_two_sum(bigf, neg_small);
    const uint64  s_bits = v_u32_sel_neq_u32_b(eqsign, 0u, as_uint64(ts_add.s), as_uint64(ts_sub.s));
    const uint64  e_bits = v_u32_sel_neq_u32_b(eqsign, 0u, as_uint64(ts_add.e), as_uint64(ts_sub.e));

    const int64 E = v_i32_add_b(as_int64(bigq), (int64) 23);
    uint64 rounded = fx_round_from_df(as_float64(s_bits), as_float64(e_bits), E,
                                      v_u32_shl_b(sgn_b, 31));
    // exact cancellation of equal magnitudes -> +0
    const uint64 cancel = v_u32_and_b(eq_mag, v_u32_sel_eq_u32_b(eqsign, 0u, 1u, 0u));
    rounded = v_u32_sel_neq_u32_b(cancel, 0u, 0u, rounded);
    // exponent gap > 25: the sum rounds to the larger input exactly
    const uint64 big_in_bits = v_u32_sel_neq_u32_b(a_ge, 0u, a, b);
    const uint64 dbig = v_u32_sel_grt_u32_b(d, 25u, 1u, 0u);
    uint64 res = v_u32_sel_neq_u32_b(dbig, 0u, big_in_bits, rounded);

    // zero / inf / NaN classes
    const uint64 both_zero = v_u32_and_b(a_zero, b_zero);
    res = v_u32_sel_neq_u32_b(a_zero, 0u, b, res);
    res = v_u32_sel_neq_u32_b(b_zero, 0u, a, res);
    res = v_u32_sel_neq_u32_b(both_zero, 0u,
                              v_u32_shl_b(v_u32_and_b(sa, sb), 31), res);

    const uint64 both_inf  = v_u32_and_b(a_inf, b_inf);
    const uint64 sign_diff = v_u32_sel_eq_u32_b(sa, sb, 0u, 1u);
    const uint64 inf_bad   = v_u32_and_b(both_inf, sign_diff);
    res = v_u32_sel_neq_u32_b(a_inf, 0u, a, res);
    res = v_u32_sel_neq_u32_b(b_inf, 0u, b, res);
    res = v_u32_sel_neq_u32_b(inf_bad, 0u, 0xffc00000u, res);
    // NaN: SSE dest operand (a) wins when both are NaN
    res = v_u32_sel_neq_u32_b(b_nan, 0u, v_u32_or_b(b, 0x00400000u), res);
    res = v_u32_sel_neq_u32_b(a_nan, 0u, v_u32_or_b(a, 0x00400000u), res);
    return res;
}
