// gemv_q4_0_bias_sp_gaudi2.c — Q4_0 GEMV whose epilogue is softplus(acc + b) * s (h971).
//
// Extends the shipped h481/h933 bias-epilogue pair by two nodes. llama.cpp's
// delta-net gate is
//
//   alpha = MUL_MAT(ssm_alpha, x)            (m=48, k=5120)
//   alpha = ADD(reshape(alpha), ssm_dt.bias) [fused by h933 -> gemv_q4_0_bias]
//   dt    = SOFTPLUS(alpha)                  [CPU island: a one-op host split]
//   dt    = MUL(dt, -exp(A_log))             [device, per-head scalar]
//
// The matmul is UNCHANGED — same item geometry, same MAC schedule, same weight
// plane, same body family as gemv_q4_0_bias_gaudi2.c, from which this file is
// copied verbatim up to the epilogue. The source deltas are one scale operand,
// the stable softplus form the shipped unary body uses, and one f32 multiply
// per 64-lane group. The SOFTPLUS island and its d2h boundary disappear.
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
// Exactness (h971): the accumulator and the bias add are bit-identical to the
// chain by the h481 argument (same f32 accumulator, same IEEE add, same operand
// order, f32 round-trip exact). The softplus is NOT bitwise: ggml's CPU form is
// log1p(exp(x)) with an x > 20 passthrough, this body uses the shipped unary
// kernel's max(x,0) + log(1 + exp(-|x|)) form, and the two agree to float
// precision -- the tolerance rung, not a bitwise one, is the gate here. The
// trailing multiply is the same IEEE operation on the same operands.
//
// Probe body: lives under kernels/tests/ (per-kernel k_src_dir), its own ELF,
// selected by name from the dispatch behind an opt-in flag.

#include "sync_gaudi2.h"

// the shipped unary body's softplus form (unary_f32_gaudi2.c -DUNARY_SOFTPLUS)
static float64 softplus_f32(float64 x)
{
    const float64 ax = v_f32_abs_b(x);
    const float64 ex = v_exp_f32(v_f32_mul_b(ax, -1.0f));
    return v_f32_add_b(v_f32_max_b(x, 0.0f), v_log_f32(v_f32_add_b(1.0f, ex)));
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

            // ---- bias + softplus + scale epilogue (h971) -------------------
            // y[row] = softplus(fl(acc[row]) + b[row]) * s[row], acc first and
            // the add is the same IEEE operation the h481 body performs.
            //
            // NOT a second sweep: a store-then-load of the same tile inside one
            // kernel does not round-trip on this part (no fence convention
            // exists in this tree), and the two-sweep form diverged at the FIRST
            // token of a 27B greedy run while this one holds ~40 tokens.
            // The single-sweep form spills 8 instructions to VLM, which the
            // build gates at 8 (CMakeLists ALLOW_VLM + spill_budgets.cmake);
            // measured cost vs the spill-free (wrong) form: 12.74 vs 12.77 t/s.
            const int5 ob0 = {row0,      c, 0, 0, 0};
            const int5 ob1 = {row0 + 64, c, 0, 0, 0};
            const int5 ob2 = {row0 + 128, c, 0, 0, 0};
            const int5 ob3 = {row0 + 192, c, 0, 0, 0};
            const int5 bb0 = {row0,      0, 0, 0, 0};
            const int5 bb1 = {row0 + 64, 0, 0, 0, 0};
            const int5 bb2 = {row0 + 128, 0, 0, 0, 0};
            const int5 bb3 = {row0 + 192, 0, 0, 0, 0};

            // K20: the tensor unit clips stores to the output descriptor's
            // dims[0] (the real N), so full 64-lane stores are safe.
            v_f32_st_tnsr(ob0, output, v_f32_mul_b(softplus_f32(v_f32_add_b(acc_lo.v1, v_f32_ld_tnsr_b(bb0, bias))), v_f32_ld_tnsr_b(bb0, scale)));
            v_f32_st_tnsr(ob1, output, v_f32_mul_b(softplus_f32(v_f32_add_b(acc_lo.v2, v_f32_ld_tnsr_b(bb1, bias))), v_f32_ld_tnsr_b(bb1, scale)));
            v_f32_st_tnsr(ob2, output, v_f32_mul_b(softplus_f32(v_f32_add_b(acc_hi.v1, v_f32_ld_tnsr_b(bb2, bias))), v_f32_ld_tnsr_b(bb2, scale)));
            v_f32_st_tnsr(ob3, output, v_f32_mul_b(softplus_f32(v_f32_add_b(acc_hi.v2, v_f32_ld_tnsr_b(bb3, bias))), v_f32_ld_tnsr_b(bb3, scale)));
        }
    }


}
