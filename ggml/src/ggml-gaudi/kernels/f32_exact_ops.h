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

// ---------------------------------------------------------------------------
// h1451 Stage A: helpers shared by the exact quotient and the binary64 sum
// emulation.  Everything here is raw u32 bit arithmetic: the TPC vector f32
// pipes flush subnormals and canonicalise NaN results, while u32 loads/stores
// and integer compares/selects are bit-preserving on every lane.
// ---------------------------------------------------------------------------

static inline uint64 fx_sel(uint64 cond, uint64 a, uint64 b)
{
    return v_u32_sel_neq_u32_b(cond, 0u, a, b);
}

static inline int64 fx_clamp_i32_v(int64 v, int lo, int hi)
{
    const int64 r = v_i32_sel_less_i32_b(v, (int64) lo, (int64) lo, v);
    return v_i32_sel_grt_i32_b(r, (int64) hi, (int64) hi, r);
}

// Ordered IEEE less-than (a < b) on raw f32 bit patterns.  False when either
// operand is NaN; +-0 compare equal (both return false).  No f32 operation is
// used, so subnormals and NaN payloads never pass through the TPC f32 pipes.
static inline uint64 fx_lt_bits(uint64 a, uint64 b)
{
    const uint64 aa = v_u32_and_b(a, 0x7fffffffu);
    const uint64 ab = v_u32_and_b(b, 0x7fffffffu);
    const uint64 a_nan = v_u32_sel_grt_u32_b(aa, 0x7f800000u, 1u, 0u);
    const uint64 b_nan = v_u32_sel_grt_u32_b(ab, 0x7f800000u, 1u, 0u);
    const uint64 sa = v_u32_shr_b(a, 31);
    const uint64 sb = v_u32_shr_b(b, 31);
    const uint64 a_zero = v_u32_sel_eq_u32_b(aa, 0u, 1u, 0u);
    const uint64 b_zero = v_u32_sel_eq_u32_b(ab, 0u, 1u, 0u);
    const uint64 both_zero = v_u32_and_b(a_zero, b_zero);
    const uint64 same_sign = v_u32_sel_eq_u32_b(sa, sb, 1u, 0u);
    const uint64 neg_a = v_u32_sel_neq_u32_b(sa, 0u, 1u, 0u);
    const uint64 mag_lt = v_u32_sel_less_u32_b(aa, ab, 1u, 0u);
    const uint64 mag_gt = v_u32_sel_grt_u32_b(aa, ab, 1u, 0u);
    const uint64 same_lt = fx_sel(neg_a, mag_gt, mag_lt);
    uint64 lt = fx_sel(same_sign, same_lt, neg_a);
    lt = fx_sel(both_zero, 0u, lt);
    return fx_sel(v_u32_or_b(a_nan, b_nan), 0u, lt);
}

// MAX(MIN(x, max), min) with the ggml-impl.h macros' semantics:
//   MIN(a,b) = (a < b) ? a : b ; MAX(a,b) = (a > b) ? a : b
// (ties and NaNs pick the second argument; ordered compares, false on NaN).
static inline uint64 fx_clamp_bits(uint64 x, uint64 mn, uint64 mx)
{
    const uint64 y = fx_sel(fx_lt_bits(x, mx), x, mx);
    return fx_sel(fx_lt_bits(mn, y), y, mn);
}

// ---------------------------------------------------------------------------
// Correctly rounded f32 quotient: bit pattern of RN_even(a / b), a is the
// x86 SSE destination operand (its quieted NaN wins when both are NaN).
// Pure integer: normalize both significands to 24-bit integers in [2^23,2^24),
// generate 25 exact quotient bits plus a sticky flag by restoring division,
// round the significand to 24 bits (and to the 2^-149 grid when the result is
// subnormal), assemble the exponent/mantissa bits.  Every shift amount is
// clamped to 0..31 so no lane can shift out of range.
// ---------------------------------------------------------------------------
static inline uint64 fx_div_bits(uint64 a, uint64 b)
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
    const uint64    MB = nb.M;
    const int64     qa = as_int64(na.q);
    const int64     qb = as_int64(nb.q);
    // P = qa - qb, signed 32-bit lanes
    const int64 P = as_int64(v_u32_sub_b(as_uint64(qa), as_uint64(qb)));

    // restoring division: R = MA / MB in (0.5, 2).  ge0 = (MA >= MB).
    const uint64 ge0 = v_u32_sel_geq_u32_b(MA, MB, 1u, 0u);
    uint64       rem = fx_sel(ge0, v_u32_sub_b(MA, MB), MA);
    uint64       bits = 0u;
    for (int i = 0; i < 25; ++i)
    {
        rem = v_u32_shl_b(rem, (int64) 1);
        const uint64 ge = v_u32_sel_geq_u32_b(rem, MB, 1u, 0u);
        rem = v_u32_sub_b(rem, fx_sel(ge, MB, 0u));
        bits = v_u32_or_b(v_u32_shl_b(bits, (int64) 1), ge);
    }
    const uint64 rem_nz = v_u32_sel_neq_u32_b(rem, 0u, 1u, 0u);

    // R in [1,2) (ge0): sig = 1.b1..b23, guard b24, sticky b25|rem.
    const uint64 qfA = v_u32_or_b(0x800000u, v_u32_shr_b(bits, 2));
    const uint64 rA  = v_u32_and_b(v_u32_shr_b(bits, 1), 1u);
    const uint64 sA  = v_u32_or_b(v_u32_and_b(bits, 1u), rem_nz);
    // R in (0.5,1): sig = b1..b24, guard b25, sticky rem.
    const uint64 qfB = v_u32_shr_b(bits, 1);
    const uint64 rB  = v_u32_and_b(bits, 1u);
    const uint64 qf  = fx_sel(ge0, qfA, qfB);
    const uint64 rb  = fx_sel(ge0, rA, rB);
    const uint64 st  = fx_sel(ge0, sA, rem_nz);
    const uint64 inc = v_u32_and_b(rb, v_u32_or_b(st, v_u32_and_b(qf, 1u)));
    uint64       Q   = v_u32_add_b(qf, inc);
    const uint64 carry = v_u32_sel_eq_u32_b(Q, 0x1000000u, 1u, 0u);
    Q                  = fx_sel(carry, 0x800000u, Q);

    // unbiased exponent of the normalized result before the carry:
    // ge0 (R in [1,2)): P ; else (R in (0.5,1)): P - 1
    const uint64 ebase = v_u32_sub_b(as_uint64(P), v_u32_sel_eq_u32_b(ge0, 0u, 1u, 0u));
    const int64  eun   = v_i32_add_b(as_int64(ebase), as_int64(carry));
    const int64  ef    = v_i32_add_b(eun, (int64) 127);

    const uint64 norm_bits = v_u32_or_b(
        v_u32_or_b(sgn, v_u32_shl_b(as_uint64(ef), 23)), v_u32_and_b(Q, 0x007fffffu));

    // ---- subnormal grid (ef <= 0): J = RN_even(R * 2^(P+149)) ----
    // case B (ge0 == 0): value = (0.b1b2...) * 2^P, K = P + 149 in [0, 23].
    const int64  KB      = v_i32_add_b(P, (int64) 149);
    const int64  KBc     = fx_clamp_i32_v(KB, 0, 23);
    const int64  shB     = as_int64(v_u32_sub_b(25u, as_uint64(KBc)));
    const int64  rbpB    = as_int64(v_u32_sub_b(24u, as_uint64(KBc)));
    const uint64 jfB_raw = v_u32_shr_b(bits, shB);
    const uint64 rbB_raw = v_u32_and_b(v_u32_shr_b(bits, rbpB), 1u);
    const uint64 maskB   = v_u32_sub_b(v_u32_shl_b(1u, rbpB), 1u);
    const uint64 stB_raw = v_u32_sel_neq_u32_b(v_u32_or_b(v_u32_and_b(bits, maskB), rem_nz), 0u, 1u, 0u);
    const uint64 validB  = v_u32_sel_geq_i32_b(KB, (int64) 0, 1u, 0u);
    const uint64 jfB     = fx_sel(validB, jfB_raw, 0u);
    const uint64 rbB     = fx_sel(validB, rbB_raw, 0u);
    const uint64 stB     = fx_sel(validB, stB_raw, 0u);
    const uint64 incB    = v_u32_and_b(rbB, v_u32_or_b(stB, v_u32_and_b(jfB, 1u)));
    const uint64 jB      = v_u32_add_b(jfB, incB);

    // case A (ge0 == 1): value = (1.b1b2...) * 2^P, K = P + 149 in [-1, 22].
    const int64  KA      = v_i32_add_b(P, (int64) 149);
    const int64  KAc     = fx_clamp_i32_v(KA, 0, 23);
    const int64  shA     = as_int64(v_u32_sub_b(25u, as_uint64(KAc)));
    const int64  rbpA    = as_int64(v_u32_sub_b(24u, as_uint64(KAc)));
    const uint64 jfA_std = v_u32_add_b(v_u32_shl_b(1u, as_int64(as_uint64(KAc))), v_u32_shr_b(bits, shA));
    const uint64 rbA_std = v_u32_and_b(v_u32_shr_b(bits, rbpA), 1u);
    const uint64 maskA   = v_u32_sub_b(v_u32_shl_b(1u, rbpA), 1u);
    const uint64 stA_std = v_u32_sel_neq_u32_b(v_u32_or_b(v_u32_and_b(bits, maskA), rem_nz), 0u, 1u, 0u);
    const uint64 ka_m1   = v_u32_sel_eq_i32_b(KA, (int64) -1, 1u, 0u);
    const uint64 stA_m1  = v_u32_sel_neq_u32_b(v_u32_or_b(bits, rem_nz), 0u, 1u, 0u);
    const uint64 jfA     = fx_sel(ka_m1, 0u, jfA_std);
    const uint64 rbA     = fx_sel(ka_m1, 1u, rbA_std);
    const uint64 stA     = fx_sel(ka_m1, stA_m1, stA_std);
    const uint64 validA  = v_u32_sel_geq_i32_b(KA, (int64) -1, 1u, 0u);
    const uint64 incA    = v_u32_and_b(rbA, v_u32_or_b(stA, v_u32_and_b(jfA, 1u)));
    const uint64 jA      = fx_sel(validA, v_u32_add_b(jfA, incA), 0u);

    const uint64 sub_bits = fx_sel(ge0, v_u32_or_b(sgn, jA), v_u32_or_b(sgn, jB));

    uint64 res = fx_sel(v_u32_sel_grt_i32_b(ef, (int64) 0, 1u, 0u), norm_bits, sub_bits);
    res = fx_sel(v_u32_sel_grt_i32_b(ef, (int64) 254, 1u, 0u), v_u32_or_b(sgn, 0x7f800000u), res);

    // special classes
    const uint64 zero_bits = sgn;
    const uint64 inf_bits  = v_u32_or_b(sgn, 0x7f800000u);
    res = fx_sel(a_zero, zero_bits, res);
    res = fx_sel(b_inf, zero_bits, res);
    res = fx_sel(v_u32_or_b(a_inf, b_zero), inf_bits, res);
    const uint64 invalid = v_u32_or_b(v_u32_and_b(a_inf, b_inf), v_u32_and_b(a_zero, b_zero));
    res = fx_sel(invalid, 0xffc00000u, res);
    // NaN: SSE dest operand (a) wins when both are NaN
    res = fx_sel(b_nan, v_u32_or_b(b, 0x00400000u), res);
    res = fx_sel(a_nan, v_u32_or_b(a, 0x00400000u), res);
    return res;
}

// ---------------------------------------------------------------------------
// h1451 Stage A: exact binary64 sum emulation for SUM_ROWS.
//
// The CPU path (ggml-cpu/vec.h ggml_vec_sum_f32) accumulates the f32 row in a
// C double sequentially and casts to f32 at the end.  The TPC has no fp64, so
// the accumulator is kept as a binary64 value in SCALAR integer registers
// (sign, unbiased exponent, 53-bit significand split 21+32, class) and each
// sum += (double)x is an exact binary64 addition (RNE) implemented on raw u32
// bits:
//   - d = 0 exact 53-bit integer add/sub, rounded once;
//   - d = 1 exact 54/55-bit integer (2*A +- B) * 2^(E-53), rounded once;
//   - d >= 2 big +- small aligned to a 56-bit window with guard/sticky, then
//     rounded to 53 bits.
// The final cast rounds the exact 53-bit significand to f32 RNE, including
// the 2^-149 subnormal grid.  Inf/zero signs and NaN payload propagation
// follow x86 SSE addsd/cvtsd2ss as built in libggml-cpu.so (vaddsd dest=acc,
// the accumulator's quiet NaN wins; the first NaN operand is quieted; inf +
// -inf is the invalid 0xffc00000).
//
// SUM_ROWS reduces one 8-element row, so the body is scalar C on the TPC
// scalar unit (SRF) instead of 64-lane vector code: the vector branchless
// emulation kept ~20 live vectors and spilled 5,376 B VLM even with the
// machine scheduler off; the scalar code has no vector register pressure and
// stays at 0 VLM / 0 spill.
// ---------------------------------------------------------------------------
typedef struct {
    unsigned int hi;
    unsigned int lo;
} fx_u64_s;

typedef struct {
    unsigned int cls;      // 0 normal, 1 zero, 2 inf, 3 nan
    unsigned int sign;
    int          e;        // unbiased binary64 exponent (normal)
    unsigned int hi;       // significand bits 52..32
    unsigned int lo;       // significand bits 31..0
    unsigned int nanbits;  // f32 NaN bit pattern carried through the cast
} fx_b64_s;

typedef struct {
    unsigned int M;
    int          q;
} fx_norm_s;

static inline int fx_msb32_s(unsigned int v)
{
    int m = 0;
    if (v >= 0x10000u) { v >>= 16; m += 16; }
    if (v >= 0x100u)   { v >>= 8;  m += 8;  }
    if (v >= 0x10u)    { v >>= 4;  m += 4;  }
    if (v >= 4u)       { v >>= 2;  m += 2;  }
    if (v >= 2u)       { m += 1; }
    return m;
}

static inline fx_u64_s fx_add64_s(fx_u64_s a, fx_u64_s b)
{
    fx_u64_s r;
    r.lo = a.lo + b.lo;
    r.hi = a.hi + b.hi + (r.lo < a.lo ? 1u : 0u);
    return r;
}

static inline fx_u64_s fx_sub64_s(fx_u64_s a, fx_u64_s b)
{
    fx_u64_s r;
    r.lo = a.lo - b.lo;
    r.hi = a.hi - b.hi - (a.lo < b.lo ? 1u : 0u);
    return r;
}

static inline fx_u64_s fx_shl64_s(fx_u64_s a, int k)
{
    fx_u64_s r;
    if (k <= 0) {
        return a;
    }
    if (k < 32) {
        r.lo = a.lo << k;
        r.hi = (a.hi << k) | (a.lo >> (32 - k));
        return r;
    }
    if (k < 64) {
        r.hi = a.lo << (k - 32);
        r.lo = 0u;
        return r;
    }
    r.hi = 0u;
    r.lo = 0u;
    return r;
}

static inline fx_u64_s fx_shr64_s(fx_u64_s a, int k)
{
    fx_u64_s r;
    if (k <= 0) {
        return a;
    }
    if (k < 32) {
        r.lo = (a.lo >> k) | (a.hi << (32 - k));
        r.hi = a.hi >> k;
        return r;
    }
    if (k < 64) {
        r.lo = a.hi >> (k - 32);
        r.hi = 0u;
        return r;
    }
    r.hi = 0u;
    r.lo = 0u;
    return r;
}

static inline int fx_msb64_s(fx_u64_s a)
{
    return a.hi != 0u ? 32 + fx_msb32_s(a.hi) : fx_msb32_s(a.lo);
}

static inline fx_norm_s fx_norm_f32_s(unsigned int e, unsigned int m)
{
    fx_norm_s r;
    if (e == 0u) {
        if (m == 0u) {
            r.M = 0u;
            r.q = -172;
        } else {
            const int ms = fx_msb32_s(m);
            r.M = m << (23 - ms);
            r.q = ms - 172;
        }
    } else {
        r.M = m | 0x800000u;
        r.q = (int) e - 150;
    }
    return r;
}

static inline fx_b64_s fx_b64_zero_s(void)
{
    fx_b64_s s;
    s.cls = 1u;
    s.sign = 0u;
    s.e = 0;
    s.hi = 0u;
    s.lo = 0u;
    s.nanbits = 0u;
    return s;
}

// Round an exact unsigned integer M * 2^Escale (M has <= 55 bits) to a
// normalized binary64 significand (RNE, sticky from discarded low bits).
static inline fx_b64_s fx_norm_round_m_s(fx_u64_s M, int Escale, unsigned int sign)
{
    const int p = fx_msb64_s(M);
    fx_u64_s sig;
    int peff = p;
    if (p <= 52) {
        sig = fx_shl64_s(M, 52 - p);
    } else {
        const int k = p - 52;  // 1 or 2
        fx_u64_s sh = fx_shr64_s(M, k);
        const unsigned int guard  = (k == 1) ? (M.lo & 1u) : ((M.lo >> 1) & 1u);
        const unsigned int sticky = (k == 1) ? 0u : (M.lo & 1u);
        const unsigned int inc    = guard && (sticky || (sh.lo & 1u));
        fx_u64_s one;
        one.hi = 0u;
        one.lo = inc;
        sh = fx_add64_s(sh, one);
        if (sh.hi & 0x200000u) {
            sh.hi = 0x100000u;
            sh.lo = 0u;
            peff = p + 1;
        }
        sig = sh;
    }
    sig.hi &= 0x1fffffu;
    fx_b64_s out;
    out.cls = 0u;
    out.sign = sign;
    out.e = Escale + peff;
    out.hi = sig.hi;
    out.lo = sig.lo;
    out.nanbits = 0u;
    return out;
}

// Round a T = X*8 scaled window (p = msb(T) - 3, guard at p-50, sticky in the
// bits below it) to binary64 with value X * 2^(Ebig - 52), p in {51,52,53}.
static inline fx_b64_s fx_norm_round_t_s(fx_u64_s T, int Ebig, unsigned int sign)
{
    const int p = fx_msb64_s(T) - 3;
    fx_u64_s sig = fx_shr64_s(T, p - 49);
    int gpos = p - 50;
    if (gpos < 0) {
        gpos = 0;
    }
    if (gpos > 31) {
        gpos = 31;
    }
    unsigned int guard;
    unsigned int sticky;
    if (gpos >= 32) {
        guard = (T.hi >> (gpos - 32)) & 1u;
        sticky = (T.lo != 0u) || ((T.hi & ((1u << (gpos - 32)) - 1u)) != 0u);
    } else {
        guard = (T.lo >> gpos) & 1u;
        sticky = (T.lo & ((1u << gpos) - 1u)) != 0u;
    }
    const unsigned int inc = guard && (sticky || (sig.lo & 1u));
    fx_u64_s one;
    one.hi = 0u;
    one.lo = inc;
    sig = fx_add64_s(sig, one);
    int peff = p;
    if (sig.hi & 0x200000u) {
        sig.hi = 0x100000u;
        sig.lo = 0u;
        peff = p + 1;
    }
    sig.hi &= 0x1fffffu;
    fx_b64_s out;
    out.cls = 0u;
    out.sign = sign;
    out.e = Ebig + peff - 52;
    out.hi = sig.hi;
    out.lo = sig.lo;
    out.nanbits = 0u;
    return out;
}

// Exact binary64 addition of a normal accumulator s and a finite nonzero f32 x.
static inline fx_b64_s fx_b64_add_norm_s(fx_b64_s s, int Ex, fx_u64_s B, unsigned int sx)
{
    fx_u64_s A;
    A.hi = s.hi;
    A.lo = s.lo;
    const int same_sign = (s.sign == sx);
    if (s.e == Ex) {
        if (same_sign) {
            const fx_u64_s M = fx_add64_s(A, B);
            return fx_norm_round_m_s(M, s.e - 52, s.sign);
        }
        const int a_ge = (A.hi > B.hi) || (A.hi == B.hi && A.lo >= B.lo);
        if (a_ge && A.hi == B.hi && A.lo == B.lo) {
            fx_b64_s r = s;
            r.cls = 1u;
            r.sign = 0u;
            r.e = 0;
            r.hi = 0u;
            r.lo = 0u;
            r.nanbits = 0u;
            return r;
        }
        const fx_u64_s M = a_ge ? fx_sub64_s(A, B) : fx_sub64_s(B, A);
        return fx_norm_round_m_s(M, s.e - 52, a_ge ? s.sign : sx);
    }
    const int s_big = s.e > Ex;
    const fx_u64_s big   = s_big ? A : B;
    const fx_u64_s small = s_big ? B : A;
    const int Ebig  = s_big ? s.e : Ex;
    const int Esmal = s_big ? Ex : s.e;
    const unsigned int sbig  = s_big ? s.sign : sx;
    const unsigned int ssm   = s_big ? sx : s.sign;
    const int d = Ebig - Esmal;
    const int same = (sbig == ssm);
    if (d == 1) {
        const fx_u64_s twoA = fx_shl64_s(big, 1);
        const fx_u64_s M = same ? fx_add64_s(twoA, small) : fx_sub64_s(twoA, small);
        return fx_norm_round_m_s(M, Ebig - 53, sbig);
    }
    // d >= 2: T = (big << 3) +- small_aligned, bit0 = sticky below X*2^-2
    fx_u64_s bw;
    bw.lo = big.lo << 3;
    bw.hi = (big.hi << 3) | (big.lo >> 29);
    fx_u64_s smallT;
    unsigned int frac = 0u;
    if (d == 2) {
        smallT = fx_shl64_s(small, 1);
    } else {
        const int sh = d - 3;
        if (sh >= 53) {
            smallT.hi = 0u;
            smallT.lo = 0u;
            frac = (small.hi != 0u || small.lo != 0u) ? 1u : 0u;
        } else {
            smallT = fx_shr64_s(small, sh);
            if (sh < 32) {
                const unsigned int mask = (1u << sh) - 1u;
                frac = (small.lo & mask) != 0u ? 1u : 0u;
            } else {
                const unsigned int mask = (1u << (sh - 32)) - 1u;
                frac = (small.lo != 0u) || ((small.hi & mask) != 0u);
            }
        }
    }
    fx_u64_s T;
    if (same) {
        T = fx_add64_s(bw, smallT);
        if (frac) {
            T.lo |= 1u;
        }
    } else if (frac) {
        fx_u64_s one;
        one.hi = 0u;
        one.lo = 1u;
        T = fx_sub64_s(bw, smallT);
        T = fx_sub64_s(T, one);
        T.lo |= 1u;
    } else {
        T = fx_sub64_s(bw, smallT);
    }
    return fx_norm_round_t_s(T, Ebig, sbig);
}

static inline fx_b64_s fx_b64_add_f32_s(fx_b64_s s, unsigned int x)
{
    const unsigned int ax = x & 0x7fffffffu;
    const unsigned int sx = x >> 31;
    const int x_nan  = ax > 0x7f800000u;
    const int x_inf  = ax == 0x7f800000u;
    const int x_zero = ax == 0u;
    if (x_nan) {
        if (s.cls == 3u) {
            return s;  // accumulator quiet NaN wins
        }
        fx_b64_s r = s;
        r.cls = 3u;
        r.nanbits = x | 0x00400000u;
        return r;
    }
    if (s.cls == 3u) {
        return s;
    }
    if (s.cls == 2u) {
        if (x_inf && sx != s.sign) {
            fx_b64_s r = s;
            r.cls = 3u;
            r.nanbits = 0xffc00000u;
            return r;
        }
        return s;
    }
    if (x_inf) {
        fx_b64_s r = s;
        r.cls = 2u;
        r.sign = sx;
        r.e = 0;
        r.hi = 0u;
        r.lo = 0u;
        r.nanbits = 0u;
        return r;
    }
    if (x_zero) {
        if (s.cls == 1u) {
            s.sign &= sx;
        }
        return s;
    }
    const unsigned int ex = ax >> 23;
    const unsigned int mx = ax & 0x007fffffu;
    const fx_norm_s nx = fx_norm_f32_s(ex, mx);
    const int Ex = nx.q + 23;
    fx_u64_s B;
    B.hi = nx.M >> 3;
    B.lo = (nx.M & 7u) << 29;
    if (s.cls == 1u) {
        fx_b64_s r;
        r.cls = 0u;
        r.sign = sx;
        r.e = Ex;
        r.hi = B.hi;
        r.lo = B.lo;
        r.nanbits = 0u;
        return r;
    }
    return fx_b64_add_norm_s(s, Ex, B, sx);
}

static inline unsigned int fx_b64_to_f32_bits_s(fx_b64_s s)
{
    if (s.cls == 1u) {
        return s.sign << 31;
    }
    if (s.cls == 2u) {
        return (s.sign << 31) | 0x7f800000u;
    }
    if (s.cls == 3u) {
        return s.nanbits;
    }
    int E = s.e;
    if (E >= -126) {
        unsigned int top24 = (s.hi << 3) | (s.lo >> 29);
        const unsigned int guard  = (s.lo >> 28) & 1u;
        const unsigned int sticky = (s.lo & 0x0fffffffu) != 0u;
        const unsigned int inc    = guard && (sticky || (top24 & 1u));
        top24 += inc;
        if (top24 & 0x1000000u) {
            top24 >>= 1;
            E += 1;
        }
        const int ef = E + 127;
        if (ef >= 255) {
            return (s.sign << 31) | 0x7f800000u;
        }
        return (s.sign << 31) | ((unsigned int) ef << 23) | (top24 & 0x7fffffu);
    }
    if (E < -150) {
        return s.sign << 31;
    }
    const int sh = -E - 97;  // 53 down to 30
    fx_u64_s sig;
    sig.hi = s.hi;
    sig.lo = s.lo;
    fx_u64_s Jf = fx_shr64_s(sig, sh);
    const int gpos = sh - 1;
    unsigned int guard;
    unsigned int sticky;
    if (gpos >= 32) {
        guard = (sig.hi >> (gpos - 32)) & 1u;
        const unsigned int m = (gpos - 32 == 0) ? 0u : ((1u << (gpos - 32)) - 1u);
        sticky = (sig.lo != 0u) || ((sig.hi & m) != 0u);
    } else {
        guard = (sig.lo >> gpos) & 1u;
        sticky = (sig.lo & ((1u << gpos) - 1u)) != 0u;
    }
    unsigned int J = Jf.lo;
    const unsigned int inc = guard && (sticky || (J & 1u));
    J += inc;
    return (s.sign << 31) | J;
}
