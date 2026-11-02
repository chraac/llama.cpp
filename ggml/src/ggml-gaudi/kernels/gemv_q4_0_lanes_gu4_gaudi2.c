// gemv_q4_0_lanes_gu4_gaudi2.c — the D4-Q4_0 pair, 4-way j unroll.
//
// h35 item 0. The evidence so far: the pair kernel's operands are byte-identical
// to the two single ops' (the self-check copies them), every single-kernel
// control is bit-exact, the fused re-run reproduces the fused output, and the
// pair fails on a layer set that moves with the allocation layout. Its .tpcasm
// spills 16 scalars to local memory and its body shares no instruction block
// with gemv_q4_0_zp; a 16-offset walk variant spills 10 and computes the
// *identical* wrong values. So the difference is the shape of the emitted
// body, not its arithmetic.
//
// The Q8_0 pair (gemv_q8_0_lanes_gu, bit-exact 49/49) has the same two-branch
// structure and the same ten-spill prologue, but its j loop is *rolled* four
// at a time (~148 words per block). This kernel is the Q4_0 pair in exactly
// that shape: one ELF, two branches, a 4-way j body. If it is correct, the
// trigger is the fully-unrolled body duplicated in one ELF (code size plus
// spills), and this is the shippable form.
//
// Selected with GGML_GAUDI_D4_Q4_KERNEL=ggml_gemv_q4_0_lanes_gu4.

#include "sync_gaudi2.h"

// One j step (K2/K21 form, but with a runtime jj so the 16 byte offsets are no
// longer live constants). Low nibble pairs with x[k0+jj], high with
// x[k0+jj+16]; the zero point rides the MAC (K26).
#define GEMV_Q4_0_J_STEP(jj, WQ)                                               \
    {                                                                          \
        const int5   j_wp = {(m0 + (jj)) * NP + row0, 0, 0, 0, 0};             \
        const char256 j_packed = v_i8_ld_tnsr_b(j_wp, WQ);                      \
        const char256 j_wlo = v_i8_and_b(j_packed, 0x0F);                      \
        const char256 j_whi = v_i8_and_b(v_i8_shr_b(j_packed, 4), 0x0F);       \
        const char256 j_xl  = v_i8_ld_g(gen_addr(xi_lo, x_q));                 \
        const char256 j_xh  = v_i8_ld_g(gen_addr(xi_hi, x_q));                 \
        xi_lo[0] += 1;                                                         \
        xi_hi[0] += 1;                                                         \
        ia = v_i8_mac_x2_zp_b(j_xl, j_wlo, j_xh, j_whi, -8, ia);               \
    }

#define GEMV_Q4_0_PROJ(WQ, WD, OUT)                                            \
    {                                                                          \
        for (int c = start[1]; c < end[1]; ++c)                               \
        {                                                                      \
            float64 acc0 = 0.0f;                                               \
            float64 acc1 = 0.0f;                                               \
            float64 acc2 = 0.0f;                                               \
            float64 acc3 = 0.0f;                                               \
                                                                               \
            for (int b = 0; b < B; ++b)                                       \
            {                                                                  \
                const int k0 = b * 32;                                        \
                const int m0 = b * 16;                                        \
                                                                               \
                const int5 sd0 = {row0, b, 0, 0, 0};                          \
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};                    \
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, WD), SW_LINEAR); \
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, WD), SW_LINEAR); \
                                                                               \
                const int5    xb = {b, c, 0, 0, 0};                            \
                const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));              \
                                                                               \
                int256 ia = {0, 0, 0, 0};                                     \
                int5 xi_lo = {k0,      c, 0, 0, 0};                            \
                int5 xi_hi = {k0 + 16, c, 0, 0, 0};                            \
                                                                               \
                for (int j = 0; j < 16; j += 4)                               \
                {                                                              \
                    GEMV_Q4_0_J_STEP(j + 0, WQ)                                \
                    GEMV_Q4_0_J_STEP(j + 1, WQ)                                \
                    GEMV_Q4_0_J_STEP(j + 2, WQ)                                \
                    GEMV_Q4_0_J_STEP(j + 3, WQ)                                \
                }                                                              \
                                                                               \
                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR); \
                                                                               \
                acc0 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs, acc0);       \
                acc1 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs, acc1);       \
                acc2 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs, acc2);       \
                acc3 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs, acc3);       \
            }                                                                  \
                                                                               \
            const int5 o0 = {row0, c, 0, 0, 0};                               \
            const int5 o1 = {row0 + 64, c, 0, 0, 0};                          \
            const int5 o2 = {row0 + 128, c, 0, 0, 0};                         \
            const int5 o3 = {row0 + 192, c, 0, 0, 0};                         \
                                                                               \
            v_f32_st_tnsr(o0, OUT, acc0);                                     \
            v_f32_st_tnsr(o1, OUT, acc1);                                     \
            v_f32_st_tnsr(o2, OUT, acc2);                                     \
            v_f32_st_tnsr(o3, OUT, acc3);                                     \
        }                                                                      \
    }

void main(tensor x_q, tensor x_d, tensor wq_a, tensor wd_a, tensor wq_b, tensor wd_b,
          tensor out_a, tensor out_b, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP  = get_dim_size(wd_a, 0);
    const int B   = get_dim_size(wd_a, 1);
    const int nrb = NP / 256;

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int proj = rb >= nrb ? 1 : 0;
        const int row0 = (rb - (proj != 0 ? nrb : 0)) * 256;

        if (proj == 0)
        {
            GEMV_Q4_0_PROJ(wq_a, wd_a, out_a)
        }
        else
        {
            GEMV_Q4_0_PROJ(wq_b, wd_b, out_b)
        }
    }
}
