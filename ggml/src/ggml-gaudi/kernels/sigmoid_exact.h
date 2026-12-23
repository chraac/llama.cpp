// sigmoid_exact.h — h1440: bit-exact f32 sigmoid for Gaudi2 TPC.
//
// Lane-wise:
//     y = 1.f / (1.f + expf(-x))
// bit-identical to the ggml CPU reference (ggml-cpu/unary-ops.cpp op_sigmoid)
// compiled with glibc 2.39 on x86-64, whose expf is the Arm optimized-routines
// table algorithm (sysdeps/ieee754/flt-32/e_expf.c) IFUNC-resolved to the
// AVX2+FMA variant (the second variant in libm.so.6; it is what an FMA-capable
// CPU executes and what this header replays).
//
// The TPC has no fp64.  Every binary64 operation of that expf chain is
// replayed here on 64-lane f32 vectors as a 3-limb ("triple-f32", ~72-bit)
// error-free-transform expansion with a single-rounded FMA (v_f32_mac_b for
// TwoProd).  The binary64 results that decide the final f32 bits (r, q, y, w)
// are rounded back to 53 bits at the same points glibc rounds them
// (round53_*), so the replayed chain has the same intermediate roundings and
// not merely the same mathematical value.  The p, r^2 and p*r^2 terms are
// kept in 2-limb double-f32 (~48 bits): their rounding errors reach y with
// < 2^-60 absolute, below y's 53-bit boundary (checked by the sweep).
//
// Host-twin proof (h1440 Item 1): the same source compiled with the intrinsics
// replaced by host functions (std::fmaf for v_f32_mac_b, IEEE add/sub/mul,
// nearbyint) gives 0 bit mismatches over all 2^32 float inputs against
// 1.f/(1.f+expf(-x)) with glibc 2.39 expf (x86-64 AVX2+FMA variant) in the
// builder container.  The 1/s divide is not delegated to v_div_f32: Newton
// steps in f32 plus an exact TwoProd residual refinement and a triple-f32
// tie-to-even round (exhaustively checked over all 2^30 f32 s in [1, FLT_MAX],
// including subnormal results).
//
// Device note (Item 3): v_f32_extract_exp_b (signed unbiased exponent),
// v_convert_i32_to_f32_b and v_f32_nearbyint_b(SW_RD) are documented single
// instructions; v_f32_mac_b is a single-rounded FMA (TwoProd/TF arithmetic
// depends on it; sim-pinned by kernels/tests/dsv4_hc_post_f32_test.cpp and
// mul_f32_scalar_bcast_test.cpp, whose exact-mul/add use the same primitive).
//
// Exact-store note: the TPC f32 vector unit flushes subnormal arithmetic results
// to zero (2^-127 built by the reciprocal's F chain flushes, so E = 127 uses
// 2^-126 and halves sn) and canonicalises NaN results (0x7fffffff).  This
// header therefore returns the result as a u32 BIT PATTERN: normal results are
// the recomputed bits, subnormal results are their integer mantissa J in
// [0, 2^23] (whose u32 bit pattern IS the subnormal f32, J = 2^23 being
// 0x00800000), and NaN inputs produce quiet(-x) (the CPU's x86 SSE payload,
// sign-flipped with the quiet bit 0x00400000 set).  The caller stores the
// pattern with v_u32_st_tnsr; a TPC tensor descriptor carries only the 4-byte
// element size, so the same flat descriptor serves it.
//
// Interface: ggml_sigmoid_exact_bits_f32(float64 x) returns the 64-lane u32
// bit pattern of 1.f / (1.f + expf(-x)) and is branch-free.

#ifndef GAUDI_SIGMOID_EXACT_H_INCLUDED
#define GAUDI_SIGMOID_EXACT_H_INCLUDED

// ---------------------------------------------------------------------------
// glibc 2.39 x86-64 expf (AVX2+FMA IFUNC variant) constants, exact:
//   InvLn2N = 0x1.71547652b82fep+5   (N/ln2, N = 32)
//   poly_scaled C0 = 0x1.c6af84b912394p-20
//               C1 = 0x1.ebfce50fac4f3p-13
//               C3 = 0x1.62e42ff0c52d6p-6
// Each double is split exactly into three f32 limbs (h + m + l == double).
// ---------------------------------------------------------------------------
#define InvLn2N_H 0x1.715476p+5f
#define InvLn2N_M 0x1.4ae0c0p-21f
#define InvLn2N_L -0x1.000000p-46f
#define C0_H 0x1.c6af84p-20f
#define C0_M 0x1.722472p-45f
#define C0_L 0x1.000000p-70f
#define C1_H 0x1.ebfce6p-13f
#define C1_M -0x1.e0a762p-38f
#define C1_L 0x1.800000p-64f
#define C3_H 0x1.62e430p-6f
#define C3_M -0x1.e75a54p-35f
#define C3_L 0.0f
// glibc exp2f table factors at 72-bit accuracy (2-way split):
//   2^(i/32) = A[i>>2] * B[i&3];  A[a] = 2^(a/8), B[b] = 2^(b/32)
#define TAB_A0_H 0x1.000000p+0f
#define TAB_A0_M 0.0f
#define TAB_A0_L 0.0f
#define TAB_A1_H 0x1.172b84p+0f
#define TAB_A1_M -0x1.c15742p-27f
#define TAB_A1_L -0x1.232084p-52f
#define TAB_A2_H 0x1.306fe0p+0f
#define TAB_A2_M 0x1.4636e2p-25f
#define TAB_A2_L 0x1.4b7a36p-50f
#define TAB_A3_H 0x1.4bfdaep+0f
#define TAB_A3_M -0x1.593abcp-25f
#define TAB_A3_L 0x1.c750e6p-50f
#define TAB_A4_H 0x1.6a09e6p+0f
#define TAB_A4_M 0x1.9fcef4p-26f
#define TAB_A4_L -0x1.b7ba68p-51f
#define TAB_A5_H 0x1.8ace54p+0f
#define TAB_A5_M 0x1.15506ep-27f
#define TAB_A5_L -0x1.48b076p-53f
#define TAB_A6_H 0x1.ae89fap+0f
#define TAB_A6_M -0x1.a94b14p-26f
#define TAB_A6_L -0x1.50bc66p-51f
#define TAB_A7_H 0x1.d5818ep+0f
#define TAB_A7_M -0x1.822dbcp-27f
#define TAB_A7_L -0x1.b44bf4p-53f
#define TAB_B0_H 0x1.000000p+0f
#define TAB_B0_M 0.0f
#define TAB_B0_L 0.0f
#define TAB_B1_H 0x1.059b0ep+0f
#define TAB_B1_M -0x1.9d4f52p-25f
#define TAB_B1_L 0x1.0eb9f2p-50f
#define TAB_B2_H 0x1.0b5586p+0f
#define TAB_B2_M 0x1.9f3122p-25f
#define TAB_B2_L -0x1.3ace8ep-53f
#define TAB_B3_H 0x1.11301ep+0f
#define TAB_B3_M -0x1.fdb496p-25f
#define TAB_B3_L 0x1.49d77ep-53f

// ---------------------------------------------------------------------------
// 3-limb f32 expansion (value ~= h + m + l, ~72 bits)
// ---------------------------------------------------------------------------
typedef struct {
    float64 h;
    float64 m;
    float64 l;
} sig_tf_t;

typedef struct {
    float64 s;
    float64 e;
} sig_se_t;

static inline sig_se_t sig_two_sum(float64 a, float64 b)
{
    const float64 ss = v_f32_add_b(a, b);
    const float64 v  = v_f32_sub_b(ss, a);
    const float64 e1 = v_f32_sub_b(a, v_f32_sub_b(ss, v));
    const float64 e2 = v_f32_sub_b(b, v);
    sig_se_t r;
    r.s = ss;
    r.e = v_f32_add_b(e1, e2);
    return r;
}

// Single-rounded FMA: e = a*b - p exactly (SW_NEG gives acc - a*b = p - a*b).
static inline sig_se_t sig_two_prod(float64 a, float64 b)
{
    const float64 pp = v_f32_mul_b(a, b);
    const float64 m  = v_f32_mac_b(a, b, pp, SW_NEG);   // pp - a*b
    sig_se_t r;
    r.s = pp;
    r.e = v_f32_sub_b((float64) 0.0f, m);                // a*b - pp
    return r;
}

// Product of two 3-limb expansions to ~72 bits.
static inline sig_tf_t sig_tf_mul(sig_tf_t A, sig_tf_t B)
{
    const sig_se_t q00 = sig_two_prod(A.h, B.h);
    const sig_se_t q01 = sig_two_prod(A.h, B.m);
    const sig_se_t q10 = sig_two_prod(A.m, B.h);
    const sig_se_t q02 = sig_two_prod(A.h, B.l);
    const sig_se_t q11 = sig_two_prod(A.m, B.m);
    const sig_se_t q20 = sig_two_prod(A.l, B.h);

    const sig_se_t t1a = sig_two_sum(q01.s, q10.s);
    const sig_se_t t1b = sig_two_sum(t1a.s, q00.e);
    const float64 l1 = v_f32_add_b(t1a.e, t1b.e);

    float64 s2 = v_f32_add_b(q01.e, q10.e);
    s2 = v_f32_add_b(s2, q02.s);
    s2 = v_f32_add_b(s2, q11.s);
    s2 = v_f32_add_b(s2, q20.s);
    s2 = v_f32_add_b(s2, q02.e);
    s2 = v_f32_add_b(s2, q11.e);
    s2 = v_f32_add_b(s2, q20.e);

    const sig_se_t t0 = sig_two_sum(q00.s, t1b.s);
    const sig_se_t tm = sig_two_sum(t0.e, l1);
    const sig_se_t tn = sig_two_sum(tm.s, s2);
    sig_tf_t out;
    out.h = t0.s;
    out.m = tn.s;
    out.l = v_f32_add_b(tm.e, tn.e);
    return out;
}

// Sum of two 3-limb expansions to ~72 bits.
static inline sig_tf_t sig_tf_add(sig_tf_t A, sig_tf_t B)
{
    const sig_se_t a0 = sig_two_sum(A.h, B.h);
    const sig_se_t a1 = sig_two_sum(a0.e, A.m);
    const sig_se_t a2 = sig_two_sum(a1.s, B.m);
    const sig_se_t a3 = sig_two_sum(a2.s, A.l);
    const sig_se_t a4 = sig_two_sum(a3.s, B.l);
    const float64 l1 = v_f32_add_b(v_f32_add_b(a1.e, a2.e), v_f32_add_b(a3.e, a4.e));

    const sig_se_t t0 = sig_two_sum(a0.s, a4.s);
    const sig_se_t tm = sig_two_sum(t0.e, l1);

    sig_tf_t out;
    out.h = t0.s;
    out.m = tm.s;
    out.l = tm.e;
    return out;
}

static inline sig_tf_t sig_tf_scale(sig_tf_t A, float64 s)
{
    sig_tf_t out;
    out.h = v_f32_mul_b(A.h, s);
    out.m = v_f32_mul_b(A.m, s);
    out.l = v_f32_mul_b(A.l, s);
    return out;
}

// Exact InvLn2N * t to ~72 bits (t single f32; InvLn2N_L = -2^-46 is a
// power of two, so its product is exact).
static inline sig_tf_t sig_tf_mul_invln2(float64 t)
{
    const sig_se_t q0 = sig_two_prod(InvLn2N_H, t);
    const sig_se_t q1 = sig_two_prod(InvLn2N_M, t);
    const float64 p2 = v_f32_mul_b(InvLn2N_L, t);      // exact
    const sig_se_t s1 = sig_two_sum(q0.s, q1.s);       // h1, r1
    const sig_se_t s2 = sig_two_sum(s1.s, q0.e);       // h2, r2
    const sig_se_t s3 = sig_two_sum(s2.e, s1.e);       // Ra, Rb
    const sig_se_t s4 = sig_two_sum(s2.s, s3.s);       // h3, r3
    const sig_se_t s5 = sig_two_sum(s4.e, s3.e);       // M, eM
    const float64 L = v_f32_add_b(v_f32_add_b(s5.e, q1.e), p2);
    sig_tf_t out;
    out.h = s4.s;
    out.m = s5.s;
    out.l = L;
    return out;
}

// ---------------------------------------------------------------------------
// 2-limb f32 expansion ("double-f32", ~48 bits) — used where the glibc
// binary64 rounding error at that step cannot reach the final f32 result
// (the p, r*r and p*r*r terms feed y with an error < 2^-60 absolute).
// ---------------------------------------------------------------------------
typedef struct {
    float64 h;
    float64 l;
} sig_df_t;

static inline sig_df_t sig_df_mul(sig_df_t A, sig_df_t B)
{
    const sig_se_t q0 = sig_two_prod(A.h, B.h);
    const sig_se_t q1 = sig_two_prod(A.h, B.l);
    const sig_se_t q2 = sig_two_prod(A.l, B.h);
    const sig_se_t s1 = sig_two_sum(q1.s, q2.s);
    const sig_se_t s2 = sig_two_sum(q0.s, s1.s);
    const float64 lo = v_f32_add_b(v_f32_add_b(v_f32_add_b(s2.e, s1.e), q0.e),
                                   v_f32_add_b(q1.e, q2.e));
    sig_df_t out;
    out.h = s2.s;
    out.l = lo;
    return out;
}

static inline sig_df_t sig_df_add(sig_df_t A, sig_df_t B)
{
    const sig_se_t s = sig_two_sum(A.h, B.h);
    sig_df_t out;
    out.h = s.s;
    out.l = v_f32_add_b(v_f32_add_b(s.e, A.l), B.l);
    return out;
}

// ---------------------------------------------------------------------------
// Round a 3-limb expansion to a binary64 (53-bit) value in canonical 3-limb
// form (H: top 24 bits, M: next 24 bits, L: exact tail <= 5 bits).
// The value's top limb must already satisfy 0.5 <= |h| < 4; the caller pushes
// the exponent into `q_out` (the value is returned scaled by 2^-(e+1), with e
// the floor-log2 of |h|, unless `unscale` is applied by the caller).
//
// `norm_bits` is the number of binary-search steps (powers 2^32 .. 2^1) for
// the exponent of |h|; 0 means the value is known to lie in [0.5, 4).
// Returns the rounded canonical triple in the SAME scale as the input.
// ---------------------------------------------------------------------------
static inline sig_tf_t sig_round53_core(sig_tf_t v, float64 P)
{
    const float64 hs = v_f32_mul_b(v.h, P);
    const float64 ms = v_f32_mul_b(v.m, P);
    const float64 ls = v_f32_mul_b(v.l, P);

    const float64 A = v_f32_mul_b(ms, (float64) 0x1p52f);
    const float64 B = v_f32_mul_b(ls, (float64) 0x1p52f);
    const float64 iA = v_f32_nearbyint_b(A, SW_RHNE);
    const float64 fracA = v_f32_sub_b(A, iA);
    const sig_se_t ts = sig_two_sum(fracA, B);
    const float64 iFr = v_f32_nearbyint_b(ts.s, SW_RHNE);
    const float64 resid1 = v_f32_sub_b(ts.s, iFr);
    const float64 resid  = v_f32_add_b(resid1, ts.e);
    float64 iF = v_f32_sel_grt_f32_b(resid, (float64) 0.5f,
                                     v_f32_add_b(iFr, (float64) 1.0f), iFr);
    iF = v_f32_sel_less_f32_b(resid, (float64) -0.5f,
                              v_f32_sub_b(iFr, (float64) 1.0f), iF);

    const float64 m_term = v_f32_mul_b(iA, (float64) 0x1p-52f);
    const float64 l_term = v_f32_mul_b(iF, (float64) 0x1p-52f);
    const sig_se_t tm = sig_two_sum(m_term, l_term);

    sig_tf_t out;
    out.h = hs;
    out.m = tm.s;
    out.l = tm.e;
    return out;
}

// Near-1 values (q, y, w): |value| in [0.5, 4).
static inline sig_tf_t sig_round53_near1(sig_tf_t v)
{
    const float64 ah = v_f32_abs_b(v.h);
    float64 P = 1.0f;
    float64 Q = 1.0f;
    {
        const float64 c1 = v_f32_mul_b(P, (float64) 0.5f);
        P = v_f32_sel_less_f32_b(ah, (float64) 1.0f, P, c1);
        const float64 c2 = v_f32_mul_b(Q, (float64) 2.0f);
        Q = v_f32_sel_less_f32_b(ah, (float64) 1.0f, Q, c2);
    }
    {
        const float64 c1 = v_f32_mul_b(P, (float64) 0.5f);
        P = v_f32_sel_less_f32_b(ah, (float64) 2.0f, P, c1);
        const float64 c2 = v_f32_mul_b(Q, (float64) 2.0f);
        Q = v_f32_sel_less_f32_b(ah, (float64) 2.0f, Q, c2);
    }
    return sig_tf_scale(sig_round53_core(v, P), Q);
}

// r-magnitudes: caller passes v already pre-scaled by 2^49, with |value| in
// [~1, 2^48] (|r| >= 2^-49); result is returned pre-scaled by 2^49 as well.
static inline sig_tf_t sig_round53_prescaled(sig_tf_t v)
{
    const float64 ah = v_f32_abs_b(v.h);
    float64 P = 1.0f;
    float64 Q = 1.0f;
    const float64 pw[6] = { (float64) 0x1p32f, (float64) 0x1p16f, (float64) 0x1p8f,
                            (float64) 0x1p4f,  (float64) 0x1p2f,  (float64) 0x1p1f };
    const float64 ip[6] = { (float64) 0x1p-32f, (float64) 0x1p-16f, (float64) 0x1p-8f,
                            (float64) 0x1p-4f,  (float64) 0x1p-2f,  (float64) 0x1p-1f };
    float64 av = ah;
    for (int k = 0; k < 6; ++k) {
        const float64 ge = v_f32_sel_less_f32_b(av, pw[k], (float64) 0.0f, (float64) 1.0f);
        const float64 pn = v_f32_mul_b(P, ip[k]);
        const float64 qn = v_f32_mul_b(Q, pw[k]);
        P = v_f32_sel_grt_f32_b(ge, (float64) 0.5f, pn, P);
        Q = v_f32_sel_grt_f32_b(ge, (float64) 0.5f, qn, Q);
        const float64 avn = v_f32_mul_b(av, ip[k]);
        av = v_f32_sel_grt_f32_b(ge, (float64) 0.5f, avn, av);
    }
    // P = 2^-e, Q = 2^e for e = floor(log2 |h|); normalise to [0.5, 1)
    P = v_f32_mul_b(P, (float64) 0.5f);
    Q = v_f32_mul_b(Q, (float64) 2.0f);
    return sig_tf_scale(sig_round53_core(v, P), Q);
}

// ---------------------------------------------------------------------------
// Table lookup: 2^(i/32) = A[i>>2] * B[i&3] to ~72 bits.
// Select trees over the 8 / 4 constant triples.
// ---------------------------------------------------------------------------
static inline sig_tf_t sig_table_a(float64 a)
{
    sig_tf_t r;
    r.h = TAB_A0_H; r.m = TAB_A0_M; r.l = TAB_A0_L;
    r.h = v_f32_sel_eq_f32_b(a, (float64) 1.0f, TAB_A1_H, r.h);
    r.m = v_f32_sel_eq_f32_b(a, (float64) 1.0f, TAB_A1_M, r.m);
    r.l = v_f32_sel_eq_f32_b(a, (float64) 1.0f, TAB_A1_L, r.l);
    r.h = v_f32_sel_eq_f32_b(a, (float64) 2.0f, TAB_A2_H, r.h);
    r.m = v_f32_sel_eq_f32_b(a, (float64) 2.0f, TAB_A2_M, r.m);
    r.l = v_f32_sel_eq_f32_b(a, (float64) 2.0f, TAB_A2_L, r.l);
    r.h = v_f32_sel_eq_f32_b(a, (float64) 3.0f, TAB_A3_H, r.h);
    r.m = v_f32_sel_eq_f32_b(a, (float64) 3.0f, TAB_A3_M, r.m);
    r.l = v_f32_sel_eq_f32_b(a, (float64) 3.0f, TAB_A3_L, r.l);
    r.h = v_f32_sel_eq_f32_b(a, (float64) 4.0f, TAB_A4_H, r.h);
    r.m = v_f32_sel_eq_f32_b(a, (float64) 4.0f, TAB_A4_M, r.m);
    r.l = v_f32_sel_eq_f32_b(a, (float64) 4.0f, TAB_A4_L, r.l);
    r.h = v_f32_sel_eq_f32_b(a, (float64) 5.0f, TAB_A5_H, r.h);
    r.m = v_f32_sel_eq_f32_b(a, (float64) 5.0f, TAB_A5_M, r.m);
    r.l = v_f32_sel_eq_f32_b(a, (float64) 5.0f, TAB_A5_L, r.l);
    r.h = v_f32_sel_eq_f32_b(a, (float64) 6.0f, TAB_A6_H, r.h);
    r.m = v_f32_sel_eq_f32_b(a, (float64) 6.0f, TAB_A6_M, r.m);
    r.l = v_f32_sel_eq_f32_b(a, (float64) 6.0f, TAB_A6_L, r.l);
    r.h = v_f32_sel_eq_f32_b(a, (float64) 7.0f, TAB_A7_H, r.h);
    r.m = v_f32_sel_eq_f32_b(a, (float64) 7.0f, TAB_A7_M, r.m);
    r.l = v_f32_sel_eq_f32_b(a, (float64) 7.0f, TAB_A7_L, r.l);
    return r;
}

static inline sig_tf_t sig_table_b(float64 b)
{
    sig_tf_t r;
    r.h = TAB_B0_H; r.m = TAB_B0_M; r.l = TAB_B0_L;
    r.h = v_f32_sel_eq_f32_b(b, (float64) 1.0f, TAB_B1_H, r.h);
    r.m = v_f32_sel_eq_f32_b(b, (float64) 1.0f, TAB_B1_M, r.m);
    r.l = v_f32_sel_eq_f32_b(b, (float64) 1.0f, TAB_B1_L, r.l);
    r.h = v_f32_sel_eq_f32_b(b, (float64) 2.0f, TAB_B2_H, r.h);
    r.m = v_f32_sel_eq_f32_b(b, (float64) 2.0f, TAB_B2_M, r.m);
    r.l = v_f32_sel_eq_f32_b(b, (float64) 2.0f, TAB_B2_L, r.l);
    r.h = v_f32_sel_eq_f32_b(b, (float64) 3.0f, TAB_B3_H, r.h);
    r.m = v_f32_sel_eq_f32_b(b, (float64) 3.0f, TAB_B3_M, r.m);
    r.l = v_f32_sel_eq_f32_b(b, (float64) 3.0f, TAB_B3_L, r.l);
    return r;
}

// ---------------------------------------------------------------------------
// Final double -> float conversion: RN32(w * 2^q), w a canonical 53-bit
// triple in [~0.5, 4), q the integer table exponent.  Overflow => +inf.
// ---------------------------------------------------------------------------
static inline float64 sig_parity(float64 v)
{
    // parity of an integer-valued f32 in [0, 2^24): 0 or 1
    const float64 hv = v_f32_mul_b(v, (float64) 0.5f);
    const float64 fl = v_f32_nearbyint_b(hv, SW_RD);
    return v_f32_sub_b(v, v_f32_mul_b(fl, (float64) 2.0f));
}

static inline sig_se_t sig_bit0_of_int(float64 v)
{
    // v integer >= 0; returns bit0 = v mod 2 as f32, e = floor(v/2)
    const float64 fl = v_f32_nearbyint_b(v_f32_mul_b(v, (float64) 0.5f), SW_RD);
    sig_se_t r;
    r.s = v_f32_sub_b(v, v_f32_mul_b(fl, (float64) 2.0f));
    r.e = fl;
    return r;
}

static inline float64 sig_sel_bit(float64 bit, float64 one_val)
{
    // bit in {0,1} -> one_val if 1 else 1
    return v_f32_sel_less_f32_b(bit, (float64) 0.5f, (float64) 1.0f, one_val);
}

static inline float64 sig_rn24_norm(float64 H, float64 Hm, float64 Hl)
{
    // RN32 of the canonical 53-bit triple (H, Hm, Hl), H in [0.5, 4).
    const float64 aH = v_f32_abs_b(H);
    const float64 ge1 = v_f32_sel_less_f32_b(aH, (float64) 1.0f, (float64) 0.0f, (float64) 1.0f);
    const float64 ge2 = v_f32_sel_less_f32_b(aH, (float64) 2.0f, (float64) 0.0f, (float64) 1.0f);
    const sig_se_t tR = sig_two_sum(Hm, Hl);
    const float64 mr = tR.s;
    const float64 lr = tR.e;

    // upward half-ulp: 2^-25 in [0.5,1), 2^-24 in [1,2), 2^-23 in [2,4)
    float64 up_t = v_f32_sel_grt_f32_b(ge1, (float64) 0.5f, (float64) 0x1p-24f, (float64) 0x1p-25f);
    up_t = v_f32_sel_grt_f32_b(ge2, (float64) 0.5f, (float64) 0x1p-23f, up_t);
    const float64 is_one = v_f32_sel_eq_f32_b(H, (float64) 1.0f, (float64) 1.0f, (float64) 0.0f);
    const float64 is_two = v_f32_sel_eq_f32_b(H, (float64) 2.0f, (float64) 1.0f, (float64) 0.0f);
    const float64 dn_lo = v_f32_sel_grt_f32_b(is_one, (float64) 0.5f, (float64) -0x1p-25f, (float64) -0x1p-24f);
    const float64 dn_ge1 = v_f32_sel_less_f32_b(ge1, (float64) 0.5f, (float64) -0x1p-25f, dn_lo);
    const float64 dn_ge2 = v_f32_sel_grt_f32_b(is_two, (float64) 0.5f, (float64) -0x1p-24f, (float64) -0x1p-23f);
    const float64 dn_t = v_f32_sel_less_f32_b(ge2, (float64) 0.5f, dn_ge1, dn_ge2);

    const float64 pscale = v_f32_sel_grt_f32_b(ge2, (float64) 0.5f, (float64) 0x1p22f,
                           v_f32_sel_grt_f32_b(ge1, (float64) 0.5f, (float64) 0x1p23f, (float64) 0x1p24f));
    const float64 odd = sig_parity(v_f32_mul_b(H, pscale));

    const float64 fe_g = v_f32_sel_grt_f32_b(lr, (float64) 0.0f, (float64) 1.0f, (float64) 0.0f);
    const float64 fe_l = v_f32_sel_less_f32_b(lr, (float64) 0.0f, (float64) 1.0f, (float64) 0.0f);
    const float64 fg_gt = v_f32_sel_grt_f32_b(mr, up_t, (float64) 1.0f, (float64) 0.0f);
    float64 tie_u = v_f32_sel_grt_f32_b(fe_g, (float64) 0.5f, (float64) 1.0f, odd);
    tie_u = v_f32_sel_grt_f32_b(fe_l, (float64) 0.5f, (float64) 0.0f, tie_u);
    const float64 up = v_f32_sel_eq_f32_b(mr, up_t, tie_u, fg_gt);
    const float64 fl_lt = v_f32_sel_less_f32_b(mr, dn_t, (float64) 1.0f, (float64) 0.0f);
    float64 tie_d = v_f32_sel_grt_f32_b(fe_l, (float64) 0.5f, (float64) 1.0f, odd);
    tie_d = v_f32_sel_grt_f32_b(fe_g, (float64) 0.5f, (float64) 0.0f, tie_d);
    const float64 dn = v_f32_sel_eq_f32_b(mr, dn_t, tie_d, fl_lt);

    float64 up_step = v_f32_sel_grt_f32_b(ge1, (float64) 0.5f, (float64) 0x1p-23f, (float64) 0x1p-24f);
    up_step = v_f32_sel_grt_f32_b(ge2, (float64) 0.5f, (float64) 0x1p-22f, up_step);
    const float64 dn_step_a = v_f32_sel_grt_f32_b(ge1, (float64) 0.5f, (float64) 0x1p-23f, (float64) 0x1p-24f);
    const float64 dn_step_b = v_f32_sel_grt_f32_b(is_two, (float64) 0.5f, (float64) 0x1p-23f, (float64) 0x1p-22f);
    const float64 dn_step = v_f32_sel_less_f32_b(ge2, (float64) 0.5f, dn_step_a, dn_step_b);

    float64 R24 = v_f32_sel_grt_f32_b(up, (float64) 0.5f, v_f32_add_b(H, up_step), H);
    R24 = v_f32_sel_grt_f32_b(dn, (float64) 0.5f, v_f32_sub_b(H, dn_step), R24);
    return R24;
}

static inline float64 sig_rn32_scaled(sig_tf_t w, float64 q)
{
    // w = H + M + L canonical binary64, in [~0.5, ~2.03]; result RN32(w*2^q)
    // for q in [-25, 128] (expf output range).
    const float64 R24 = sig_rn24_norm(w.h, w.m, w.l);

    const float64 qu = v_f32_sel_grt_f32_b(q, (float64) 127.5f, (float64) 127.0f, q);
    const float64 a16 = v_f32_nearbyint_b(v_f32_mul_b(qu, (float64) 0.0625f), SW_RD); // floor(q/16), [-2,7]
    const float64 b16 = v_f32_sub_b(qu, v_f32_mul_b(a16, (float64) 16.0f));           // [0,15]
    const float64 a2  = v_f32_add_b(a16, (float64) 2.0f);
    const sig_se_t b0 = sig_bit0_of_int(a2);
    const sig_se_t b1 = sig_bit0_of_int(b0.e);
    const sig_se_t b2 = sig_bit0_of_int(b1.e);
    float64 pa = (float64) 0.25f;
    pa = v_f32_mul_b(pa, sig_sel_bit(b0.s, (float64) 2.0f));
    pa = v_f32_mul_b(pa, sig_sel_bit(b1.s, (float64) 4.0f));
    pa = v_f32_mul_b(pa, sig_sel_bit(b2.s, (float64) 16.0f));
    pa = v_f32_mul_b(pa, sig_sel_bit(b2.e, (float64) 256.0f));
    pa = v_f32_mul_b(pa, pa);
    pa = v_f32_mul_b(pa, pa);
    pa = v_f32_mul_b(pa, pa);
    pa = v_f32_mul_b(pa, pa);
    const sig_se_t c0 = sig_bit0_of_int(b16);
    const sig_se_t c1 = sig_bit0_of_int(c0.e);
    const sig_se_t c2 = sig_bit0_of_int(c1.e);
    float64 pb = 1.0f;
    pb = v_f32_mul_b(pb, sig_sel_bit(c0.s, (float64) 2.0f));
    pb = v_f32_mul_b(pb, sig_sel_bit(c1.s, (float64) 4.0f));
    pb = v_f32_mul_b(pb, sig_sel_bit(c2.s, (float64) 16.0f));
    pb = v_f32_mul_b(pb, sig_sel_bit(c2.e, (float64) 256.0f));
    const float64 fac = v_f32_mul_b(pa, pb);
    float64 scaled = v_f32_mul_b(R24, fac);
    const float64 is128 = v_f32_sel_grt_f32_b(q, (float64) 127.5f,
                         v_f32_sel_less_f32_b(q, (float64) 128.5f, (float64) 1.0f, (float64) 0.0f),
                         (float64) 0.0f);
    scaled = v_f32_sel_grt_f32_b(is128, (float64) 0.5f, v_f32_mul_b(scaled, (float64) 2.0f), scaled);
    return v_f32_sel_grt_f32_b(q, (float64) 128.5f, v_f32_mul_b((float64) 0x1p127f, (float64) 2.0f), scaled);
}

// Correctly rounded 1/s for finite s >= 1 (s = +inf NOT handled here).
// Returns the f32 bit pattern (uint64, 64 lanes).
//
// 1. E = floor(log2 s); F = 2^-E built by squaring; sn = s*F in [1,2).
// 2. 6 Newton steps on 1/sn in f32 reach <= 0.5 ulp.
// 3. Exact refinement: 1/sn = q + q*r + q*r^2 (+ < 2^-73) with
//    r = 1 - sn*q = d - ep (exact via a single-rounded TwoProd), assembled
//    into the canonical triple (H, M, L) ~ 72 bits.
// 4. Round to f32 in the near-1 binade (exact tie-to-even from the triple).
// 5. Scale by F: exact for normal results (E <= 125).  For E = 126, 127 the
//    result is subnormal: round the triple directly to the 2^-149 grid
//    (ties-to-even) and keep the integer J as the subnormal bit pattern
//    directly (f32 bits = J; J == 2^23 is 0x00800000, the min normal).  The
//    TPC flushes subnormal f32 arithmetic results, so J is never multiplied by
//    2^-149 here; the caller stores the selected bit pattern through an integer
//    tensor store.
static inline uint64 sig_exact_recip_bits(float64 s)
{
    const int64  ei = v_f32_extract_exp_b(s, 0);
    const float64 ef = v_convert_i32_to_f32_b(ei);
    // E == 127: 2^-127 is subnormal and the TPC flushes subnormal f32 results,
    // so F's product chain (2^-63 * 2^-64) would flush to 0. Build F = 2^-126
    // (normal) and halve sn instead; only the subnormal grid needs sn.
    const float64 is127f = v_f32_sel_grt_f32_b(ef, (float64) 126.5f, (float64) 1.0f, (float64) 0.0f);
    const uint64  is127u = v_u32_sel_grt_f32_b(ef, (float64) 126.5f, 1u, 0u);
    const sig_se_t b0 = sig_bit0_of_int(ef);
    const sig_se_t b1 = sig_bit0_of_int(b0.e);
    const sig_se_t b2 = sig_bit0_of_int(b1.e);
    const sig_se_t b3 = sig_bit0_of_int(b2.e);
    const sig_se_t b4 = sig_bit0_of_int(b3.e);
    const sig_se_t b5 = sig_bit0_of_int(b4.e);
    const sig_se_t b6 = sig_bit0_of_int(b5.e);
    const sig_se_t b7 = sig_bit0_of_int(b6.e);
    float64 F = 1.0f;
    float64 base = 0.5f;
    F = v_f32_mul_b(F, sig_sel_bit(b0.s, base));
    base = v_f32_mul_b(base, base);
    F = v_f32_mul_b(F, sig_sel_bit(b1.s, base));
    base = v_f32_mul_b(base, base);
    F = v_f32_mul_b(F, sig_sel_bit(b2.s, base));
    base = v_f32_mul_b(base, base);
    F = v_f32_mul_b(F, sig_sel_bit(b3.s, base));
    base = v_f32_mul_b(base, base);
    F = v_f32_mul_b(F, sig_sel_bit(b4.s, base));
    base = v_f32_mul_b(base, base);
    F = v_f32_mul_b(F, sig_sel_bit(b5.s, base));
    base = v_f32_mul_b(base, base);
    F = v_f32_mul_b(F, sig_sel_bit(b6.s, base));
    base = v_f32_mul_b(base, base);
    F = v_f32_mul_b(F, sig_sel_bit(b7.s, base));

    F = as_float64(v_u32_sel_neq_u32_b(is127u, 0u, 0x00800000u, as_uint64(F)));  // 2^-126
    float64 sn = v_f32_mul_b(s, F);   // [1,2) (halved below for is127)
    sn = v_f32_sel_grt_f32_b(is127f, (float64) 0.5f, v_f32_mul_b(sn, (float64) 0.5f), sn);

    float64 q = 0.5f;
    q = v_f32_mac_b(q, v_f32_mac_b(sn, q, (float64) 1.0f, SW_NEG), q);
    q = v_f32_mac_b(q, v_f32_mac_b(sn, q, (float64) 1.0f, SW_NEG), q);
    q = v_f32_mac_b(q, v_f32_mac_b(sn, q, (float64) 1.0f, SW_NEG), q);
    q = v_f32_mac_b(q, v_f32_mac_b(sn, q, (float64) 1.0f, SW_NEG), q);
    q = v_f32_mac_b(q, v_f32_mac_b(sn, q, (float64) 1.0f, SW_NEG), q);
    q = v_f32_mac_b(q, v_f32_mac_b(sn, q, (float64) 1.0f, SW_NEG), q);

    // exact r = 1 - sn*q = d - ep  (d = 1 - RN(sn*q) is exact by Sterbenz)
    const sig_se_t sq = sig_two_prod(sn, q);
    const float64 d  = v_f32_sub_b((float64) 1.0f, sq.s);
    const sig_se_t rr = sig_two_sum(d, v_f32_sub_b((float64) 0.0f, sq.e));
    const float64 rh = rr.s;
    const float64 rl = rr.e;
    // Q = q + q*rh + q*rl + q*rh^2  (exact pieces)
    const sig_se_t qa = sig_two_prod(q, rh);
    const sig_se_t qb = sig_two_prod(q, rl);
    const float64 qc = v_f32_mul_b(q, v_f32_mul_b(rh, rh));
    const float64 S  = v_f32_add_b(v_f32_add_b(qa.e, qb.s), qc);
    const sig_se_t tq  = sig_two_sum(q, qa.s);
    const sig_se_t tq2 = sig_two_sum(tq.e, S);
    // triple (tq.s, tq2.s, tq2.e) = 1/sn to ~72 bits (H in [0.5, 1])
    const float64 R24 = sig_rn24_norm(tq.s, tq2.s, tq2.e);
    const float64 normal_res = v_f32_mul_b(R24, F);
    const uint64  normal_bits = as_uint64(normal_res);

    // subnormal-result grid (E = 126 or 127): round the triple to 2^(E-149)
    // in normalized units (2^23 for E=126, 2^22 for E=127), tie to even.
    const float64 Sg = v_f32_sel_grt_f32_b(is127f, (float64) 0.5f, (float64) 0x1p22f, (float64) 0x1p23f);
    const float64 Xh = v_f32_mul_b(tq.s, Sg);
    const float64 Xm = v_f32_mul_b(tq2.s, Sg);
    const float64 Xl = v_f32_mul_b(tq2.e, Sg);
    const float64 iA = v_f32_nearbyint_b(Xh, SW_RHNE);
    const float64 fracA = v_f32_sub_b(Xh, iA);
    const sig_se_t tF = sig_two_sum(fracA, Xm);
    const float64 iFr = v_f32_nearbyint_b(tF.s, SW_RHNE);
    const float64 resid1 = v_f32_sub_b(tF.s, iFr);
    const float64 resid = v_f32_add_b(v_f32_add_b(resid1, tF.e), Xl);
    float64 iF = v_f32_sel_grt_f32_b(resid, (float64) 0.5f,
                                     v_f32_add_b(iFr, (float64) 1.0f), iFr);
    iF = v_f32_sel_less_f32_b(resid, (float64) -0.5f,
                              v_f32_sub_b(iFr, (float64) 1.0f), iF);
    const float64 J = v_f32_add_b(iA, iF);
    // subnormal bit pattern: J is an exact integer in [0, 2^23]; as u32 bits
    // it IS the subnormal f32 (exp 0, mantissa J), with J = 2^23 = 0x00800000
    // the minimum normal (the round-up at the top of the band). Guard the
    // conversion to lanes that are actually finite in the subnormal band
    // (other lanes may hold NaN/inf from s = +inf / NaN).
    const uint64 ok_lo  = v_u32_sel_grt_f32_b(ef, (float64) 125.5f, 1u, 0u);
    const uint64 ok_hi  = v_u32_sel_less_f32_b(ef, (float64) 127.5f, 1u, 0u);
    const uint64 j_ok   = v_u32_sel_eq_f32_b(J, J, 1u, 0u);
    const uint64 ok_sub = v_u32_and_b(v_u32_and_b(ok_lo, ok_hi), j_ok);
    const uint64 Jb     = v_u32_sel_neq_u32_b(ok_sub, 0u, as_uint64(J), 0u);
    const uint64 sub_bits = v_convert_f32_to_u32_b(as_float64(Jb), SW_RHNE);

    return v_u32_sel_grt_f32_b(ef, (float64) 125.5f, sub_bits, normal_bits);
}

// ---------------------------------------------------------------------------
// The exact sigmoid: returns the f32 result bit pattern (uint64, 64 lanes).
// ---------------------------------------------------------------------------
static inline uint64 ggml_sigmoid_exact_bits_f32(float64 x)
{
    const uint64  xb = as_uint64(x);
    const float64 t = v_f32_mul_b(x, (float64) -1.0f);   // -x (sign flip, NaN sign preserved)

    // ---- glibc expf(t), AVX2+FMA variant, for the domain t in (-16.7, 88.72283] ----
    // z = fma(InvLn2N, t, shift);  kd = z - shift  (RN integer of InvLn2N*t)
    // Product InvLn2N * t: exact split of InvLn2N into 3 f32 limbs times t.
    const sig_tf_t prod = sig_tf_mul_invln2(t);

    // kd = round-to-nearest-even(InvLn2N * t), no ties in this domain.
    const float64 kd0 = v_f32_nearbyint_b(prod.h, SW_RHNE);
    const sig_se_t trem = sig_two_sum(prod.h, v_f32_sub_b((float64) 0.0f, kd0));
    const float64 rem = v_f32_add_b(v_f32_add_b(trem.s, trem.e), v_f32_add_b(prod.m, prod.l));
    float64 kd = v_f32_sel_grt_f32_b(rem, (float64) 0.5f,
                                     v_f32_add_b(kd0, (float64) 1.0f), kd0);
    kd = v_f32_sel_less_f32_b(rem, (float64) -0.5f,
                              v_f32_sub_b(kd0, (float64) 1.0f), kd);

    // r = RN53(InvLn2N * t - kd), computed at 2^49 scale (|r| >= 2^-49 branch)
    sig_tf_t negkd;
    negkd.h = v_f32_sub_b((float64) 0.0f, kd); negkd.m = (float64) 0.0f; negkd.l = (float64) 0.0f;
    const sig_tf_t r_exact = sig_tf_add(prod, negkd);
    sig_tf_t r_s = sig_tf_scale(r_exact, (float64) 0x1p49f);
    sig_tf_t r53_s = sig_round53_prescaled(r_s);
    sig_tf_t r53 = sig_tf_scale(r53_s, (float64) 0x1p-49f);

    // ---- polynomial ----
    // r2 = r*r and p = C0*r + C1 in double-f32 (~48 bits): their rounding
    // errors reach y with < 2^-60 absolute, below y's 53-bit boundary.
    sig_df_t rdf;
    rdf.h = r53.h; rdf.l = r53.m;
    const sig_df_t r2 = sig_df_mul(rdf, rdf);
    sig_df_t c0df, c1df;
    c0df.h = C0_H; c0df.l = C0_M;
    c1df.h = C1_H; c1df.l = C1_M;
    const sig_df_t p = sig_df_add(sig_df_mul(c0df, rdf), c1df);

    // q = RN53(1 + C3*r)
    sig_tf_t c3;
    c3.h = C3_H; c3.m = C3_M; c3.l = C3_L;
    const sig_tf_t c3r = sig_tf_mul(c3, r53);
    sig_tf_t one;
    one.h = (float64) 1.0f; one.m = (float64) 0.0f; one.l = (float64) 0.0f;
    const sig_tf_t q_un = sig_tf_add(one, c3r);
    const sig_tf_t q53 = sig_round53_near1(q_un);

    // y = RN53(p*r2 + q53), unless |r| < 2^-49 where y == 1 exactly
    const sig_df_t pr2 = sig_df_mul(p, r2);
    sig_tf_t pr2t;
    pr2t.h = pr2.h; pr2t.m = pr2.l; pr2t.l = (float64) 0.0f;
    const sig_tf_t y_un = sig_tf_add(pr2t, q53);
    const sig_tf_t y53_s = sig_round53_near1(y_un);

    // tiny-r branch: |r| < 2^-49  <=>  |r_s| < 1 (compare on the 2^49-scaled top)
    const float64 tiny = v_f32_sel_less_f32_b(v_f32_abs_b(r_s.h), (float64) 1.0f,
                                              (float64) 1.0f, (float64) 0.0f);
    sig_tf_t y53 = y53_s;
    y53.h = v_f32_sel_grt_f32_b(tiny, (float64) 0.5f, (float64) 1.0f, y53.h);
    y53.m = v_f32_sel_grt_f32_b(tiny, (float64) 0.5f, (float64) 0.0f, y53.m);
    y53.l = v_f32_sel_grt_f32_b(tiny, (float64) 0.5f, (float64) 0.0f, y53.l);

    // table index i = kd mod 32 in [0,31]; q_exp = floor(kd/32)
    const float64 qexp = v_f32_nearbyint_b(v_f32_mul_b(kd, (float64) 0.03125f), SW_RD);
    const float64 idx  = v_f32_sub_b(kd, v_f32_mul_b(qexp, (float64) 32.0f));
    const float64 ia   = v_f32_nearbyint_b(v_f32_mul_b(idx, (float64) 0.25f), SW_RD);
    const float64 ib   = v_f32_sub_b(idx, v_f32_mul_b(ia, (float64) 4.0f));
    const sig_tf_t A   = sig_table_a(ia);
    const sig_tf_t B   = sig_table_b(ib);
    const sig_tf_t Tval = sig_tf_mul(A, B);

    // w = RN53(y * Tval)
    const sig_tf_t w_un = sig_tf_mul(y53, Tval);
    const sig_tf_t w53  = sig_round53_near1(w_un);

    // e = expf(t) = RN32(2^qexp * w53)
    const float64 e = sig_rn32_scaled(w53, qexp);

    // ---- s = 1 + e (f32 RNE); y = 1/s correctly rounded via Newton + FMA ----
    const float64 s   = v_f32_add_b((float64) 1.0f, e);
    const uint64  inv_bits = sig_exact_recip_bits(s);
    // s = +inf -> +0  (s*0 is NaN iff s is inf/NaN)
    const float64 s0 = v_f32_mul_b(s, (float64) 0.0f);
    uint64 bits = v_u32_sel_eq_f32_b(s0, s0, inv_bits, 0u);

    // ---- special values of x (reconstruct x = -t from t's bits; NaN payload
    // comes from the input bits xb) ----
    const float64 xr = as_float64(v_u32_xor_b(as_uint64(t), 0x80000000u));
    // |x| < 2^-25: expf(-x) == 1.0f -> 0.5f
    bits = v_u32_sel_less_f32_b(v_f32_abs_b(xr), (float64) 0x1p-25f, 0x3f000000u, bits);
    // x > 16.7: expf(-x) <= 2^-24 -> 1 + e == 1.0f -> 1.0f
    bits = v_u32_sel_grt_f32_b(xr, (float64) 16.7f, 0x3f800000u, bits);
    // x < -88.72283172607422f: expf(-x) overflows to +inf -> +0
    bits = v_u32_sel_less_f32_b(xr, (float64) -88.72283172607422f, 0u, bits);
    // NaN: CPU result is quiet(-x) = sign-flipped input payload with the quiet
    // bit set (x86 SSE propagates the -x NaN operand through expf, 1+ and 1/).
    const uint64 nan_bits = v_u32_or_b(v_u32_xor_b(xb, 0x80000000u), 0x00400000u);
    const uint64 absxb    = v_u32_and_b(xb, 0x7fffffffu);
    const uint64 is_nan   = v_u32_sel_grt_u32_b(absxb, 0x7f800000u, 1u, 0u);
    bits = v_u32_sel_neq_u32_b(is_nan, 0u, nan_bits, bits);
    return bits;
}

#endif // GAUDI_SIGMOID_EXACT_H_INCLUDED
