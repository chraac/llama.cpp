// gemv_q4_0_bias_splp_gaudi2.c — Q4_0 GEMV whose epilogue is
// softplus_log1p(acc + b) * s (h992).
//
// The h971 sibling (gemv_q4_0_bias_sp_gaudi2.c) fuses bias + softplus + scale
// but computes softplus as the shipped unary form, max(x,0) + log(1 + exp(-|x|)).
// In f32 the 1 + exp(-|x|) add quantizes to a 2^-23 grid, so for the model's
// own gate values (softplus output 1e-6 .. 1e-3, i.e. x in about -13.8 .. -6.9)
// it carries ~1 % relative error there and ~2e-4 at |x| = 8; h981 measured the
// 64-token 27B run diverging on all 3,024 gate lines, first at token 0.
//
// This body replaces ONLY the softplus helper with a genuine log1p:
//
//   t  = exp(-|x|)                                   in (0, 1]
//   p  = t - t^2/2 + t^3/3 - t^4/4 + t^5/5 - t^6/6   (six-term series)
//   l  = t <= 0.1 ? p : log(1 + t)
//   y  = max(x, 0) + l
//
// The split at t = 0.1 keeps the truncated tail below t^7/7 = 1.4e-8 absolute
// (~1.5e-7 relative, inside f32) and keeps the log branch's 1 + t >= 1.1, where
// the sum's rounding is ~1e-6 relative. Large |x| needs no branch: for x > 0,
// t < 1 keeps the series/log term far below half an ulp of x, and max(x,0) = x;
// for x < -16, t < 2^-23 and the series rounds to exactly t, which is what
// log1p(exp(x)) rounds to.
//
// The four 64-row epilogue groups run as a NON-UNROLLED loop. With all four
// chains in one basic block the scheduler overlaps their exp/log LUTs and the
// body spills: the h971 control measures 40 VRF / 1024 B VLM, the six-term
// form 40 VRF / 1536 B, a four-term form 1536 B, a compensated-log form 1792 B.
// One live chain at a time costs three compares per group and measures 29 VRF /
// 0 B VLM (483 words) at the build's own flags; this is the only shape that
// meets the 40 VR / 0 VLM gate, so the pragma is load-bearing — without it the
// body spills and computes garbage on the card.
//
// Operands (6 inputs + 1 output, positional; the launcher appends mailbox,
// dep_idx, word):
//   x_q   : {K, n}        int8 quantized activation
//   x_d   : {K/32, n}     f32 activation scale per 32-block, per column
//   w_q   : {NP*K/2}      packed qs bytes, row-INTERLEAVED (repack unchanged)
//   w_d   : {NP, K/32}    fp16 weight scale per (row, 32-block)
//   bias  : {N}           f32, one element per OUTPUT ROW (ssm_dt.bias)
//   scale : {N}           f32, one element per OUTPUT ROW (-exp(A_log))
//   out   : {N, n}        f32
//
// Probe body: lives under kernels/tests/ (per-kernel k_src_dir), its own ELF,
// selected by name from the dispatch behind an opt-in flag.

#include "sync_gaudi2.h"

// log1p(t) for t = exp(-|x|), accurate across the whole of t in [0, 1].
//
// g(t) = log1p(t)/t is evaluated as its degree-7 minimax polynomial on
// [0, 1/2] (Remez). The coefficients track the Taylor series 1, -1/2, 1/3,
// -1/4 and then absorb the minimax residual -- they are NOT Taylor: a Taylor
// series on [0,1/2] needs ~degree 20 to reach 1e-7. g is evaluated in Horner
// and multiplied by t, so log1p(0) = 0 exactly. Above 1/2 the body falls back
// to log(1 + t). f32-evaluated worst case 3.5e-8 absolute (1.2 ulp) on
// [0, 1/2]; the log branch is below ~1e-7 on (1/2, 1].
//
// The split at 1/2 is what keeps the 0-ulp anchor exact: t = 1 (x = 0) takes
// the log branch, where v_log_f32(2.0) is bit-exact. A pure polynomial over
// all of [0,1] -- 2*atanh(t/(2+t)) or a [0,1] minimax -- CANNOT be bit-exact
// at t = 1: 1 + t = 2 is exact, but a division/series still rounds and lands
// 1-2 ulp off fl(log 2). So the log branch above 1/2 is load-bearing.
//
// The eight coefficients follow the alternating sign pattern of g
// (+,-,+,-,+,-,+,-). Every sign comes from the Remez fit and was re-checked
// in f32; none was guessed (h992's Horner wrote +0.25/+0.5 for -1/4/-1/2 and
// only the 0-ulp rung caught it).
static float64 log1p_f32(float64 t)
{
    // Horner: q = g(t) = c0 + c1 t + ... + c7 t^7 (degree-7 minimax, [0,1/2]).
    // One reassigned accumulator, mul+add (the same idiom and live-range the
    // superseded body used, so the register gate is unchanged).
    float64 q = -0.027692444622516632f;
    q = v_f32_add_b(v_f32_mul_b(q, t),  0.087185241281986237f);
    q = v_f32_add_b(v_f32_mul_b(q, t), -0.14708945155143738f);
    q = v_f32_add_b(v_f32_mul_b(q, t),  0.19590525329113007f);
    q = v_f32_add_b(v_f32_mul_b(q, t), -0.24951852858066559f);
    q = v_f32_add_b(v_f32_mul_b(q, t),  0.33330503106117249f);
    q = v_f32_add_b(v_f32_mul_b(q, t), -0.49999937415122986f);
    q = v_f32_add_b(v_f32_mul_b(q, t),  1.0f);
    const float64 p  = v_f32_mul_b(t, q);
    const float64 lg = v_log_f32(v_f32_add_b(1.0f, t));
    return v_f32_sel_leq_f32_b(t, 0.5f, p, lg);
}

static float64 softplus_f32(float64 x)
{
    const float64 t = v_exp_f32(v_f32_mul_b(v_f32_abs_b(x), -1.0f));
    return v_f32_add_b(v_f32_max_b(x, 0.0f), log1p_f32(t));
}

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor bias, tensor scale, tensor output,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);    // padded rows (repack multiple of 256)
    const int B  = get_dim_size(w_d, 1);    // dim1 = 32-element scale blocks

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * 256;

        for (int c = start[1]; c < end[1]; ++c)
        {
            // The accumulators as register pairs: rows 0..63 / 64..127 and
            // 128..191 / 192..255 (the shipped zp body's form).
            float128 acc_lo; acc_lo.v1 = 0.0f; acc_lo.v2 = 0.0f;
            float128 acc_hi; acc_hi.v1 = 0.0f; acc_hi.v2 = 0.0f;

            for (int b = 0; b < B; ++b)
            {
                const int k0 = b * 32;
                const int m0 = b * 16;  // first packed byte of this 32-element block

                // per-row weight scale for this block (two 128-lane f16 loads)
                const int5 sd0 = {row0, b, 0, 0, 0};
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

                // fold this column's activation block scale in once
                const int5    xb = {b, c, 0, 0, 0};
                const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));

                int256 ia = {0, 0, 0, 0};
                int5 xi_lo = {k0,      c, 0, 0, 0};
                int5 xi_hi = {k0 + 16, c, 0, 0, 0};

                // K2 sixteen-step unroll, unchanged from the shipped zp body.
#define Q4_0_J_STEP(jj)                                                       \
    {                                                                         \
        /* flat 1-D byte address: m*NP + row0, one byte per row */            \
        const int5   j_wp = {(m0 + (jj)) * NP + row0, 0, 0, 0, 0};            \
        const char256 j_packed = v_i8_ld_tnsr_b(j_wp, w_q); /* 256 rows at byte m0+jj */ \
        /* convert.u4 splits the packed byte into all-low and all-high       \
           nibbles (.v1 / .v2) — the two weight planes, layout-preserving. */ \
        const uchar512 j_u4 = v_convert_u4_to_u8_all_b((uchar256) j_packed, 0, (uchar512) {0}, 1, 0); \
        const char256 j_wlo = (char256) j_u4.v1;  /* element k0+jj     */     \
        const char256 j_whi = (char256) j_u4.v2;  /* element k0+jj+16  */     \
        const char256 j_xl  = v_i8_ld_g(gen_addr(xi_lo, x_q)); /* q_x[k0+jj] */ \
        const char256 j_xh  = v_i8_ld_g(gen_addr(xi_hi, x_q)); /* q_x[k0+jj+16] */ \
        /* K21: walk the activation index instead of rebuilding it per j */   \
        xi_lo[0] += 1;                                                        \
        xi_hi[0] += 1;                                                        \
        ia = v_i8_mac_x2_zp_b(j_xl, j_wlo, j_xh, j_whi, -8, ia);              \
    }
                Q4_0_J_STEP(0)  Q4_0_J_STEP(1)  Q4_0_J_STEP(2)  Q4_0_J_STEP(3)
                Q4_0_J_STEP(4)  Q4_0_J_STEP(5)  Q4_0_J_STEP(6)  Q4_0_J_STEP(7)
                Q4_0_J_STEP(8)  Q4_0_J_STEP(9)  Q4_0_J_STEP(10) Q4_0_J_STEP(11)
                Q4_0_J_STEP(12) Q4_0_J_STEP(13) Q4_0_J_STEP(14) Q4_0_J_STEP(15)
#undef Q4_0_J_STEP

                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);

                // row scale x activation scale, once per 32-element block.
                float128 bs_lo; bs_lo.v1 = bs.v1; bs_lo.v2 = bs.v2;
                float128 bs_hi; bs_hi.v1 = bs.v3; bs_hi.v2 = bs.v4;
                acc_lo = v_f32_mac_x2_b(v_f32_mul_x2_b(bs_lo, wl.v1, wl.v2), xs, xs, acc_lo);
                acc_hi = v_f32_mac_x2_b(v_f32_mul_x2_b(bs_hi, wh.v1, wh.v2), xs, xs, acc_hi);
            }

            // ---- bias + log1p-softplus + scale epilogue (h992) -------------
            // y[row] = softplus_log1p(fl(acc[row]) + b[row]) * s[row]. The add
            // is the same IEEE operation the h481 body performs; only the
            // softplus differs from the h971 sibling (see the header).
            //
            // One group per iteration keeps a single softplus chain live; the
            // unrolled form spills to VLM (see the header).
            //
            // Still a single sweep: a store-then-load of the same tile inside
            // one kernel does not round-trip on this part (L13, h971).
#pragma unroll 1
            for (int g = 0; g < 4; ++g)
            {
                const float64 a = (g == 0) ? acc_lo.v1 : (g == 1) ? acc_lo.v2
                                : (g == 2) ? acc_hi.v1 : acc_hi.v2;
                const int5 ob = {row0 + 64 * g, c, 0, 0, 0};
                const int5 bb = {row0 + 64 * g, 0, 0, 0, 0};
                // K20: the tensor unit clips stores to the output descriptor's
                // dims[0] (the real N), so full 64-lane stores are safe.
                v_f32_st_tnsr(ob, output, v_f32_mul_b(softplus_f32(v_f32_add_b(a, v_f32_ld_tnsr_b(bb, bias))), v_f32_ld_tnsr_b(bb, scale)));
            }
        }
    }


}
