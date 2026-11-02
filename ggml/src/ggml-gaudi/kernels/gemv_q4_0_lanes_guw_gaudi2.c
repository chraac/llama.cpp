// gemv_q4_0_lanes_guw_gaudi2.c — the D4-Q4_0 pair with a WALKED weight index.
//
// h35 item 0. The shipped pair kernel (gemv_q4_0_lanes_gu_gaudi2.c) is wrong on
// a layer set that MOVES when the process's allocation layout changes (h34 saw
// 9 layers, h35's checker sees 11), while every single-kernel control is
// bit-exact and a fused re-run reproduces the fused output. Its .tpcasm is the
// tell: the pair form makes tpc-clang emit 17 `st_l` and 25 `ld_l` (ten
// loop-invariant scalars spilled to local memory and reloaded per branch) and,
// unlike gemv_q4_0_zp, its body shares no instruction block with the
// one-projection kernel. The one-projection ELF compiles byte-identically to
// gemv_q4_0_zp, so the body is a compiler answer, not a source one.
//
// The spill source is `(m0 + jj) * NP + row0`: sixteen distinct constants the
// register allocator keeps for the whole unrolled block. This kernel keeps ONE
// index and walks it by NP, exactly as K21 does for the activation index
// (`xi_lo[0] += 1`), which is what removes the constants (and the spills).
//
// Everything else is the shipped pair: two exclusive branches over one body,
// 2*nrb work items, slot 6 = up, slot 7 = gate. Selected with
// GGML_GAUDI_D4_Q4_KERNEL=ggml_gemv_q4_0_lanes_guw.

#include "sync_gaudi2.h"

#define GEMV_Q4_0_J_STEP(WQ)                                                   \
    {                                                                          \
        const int5   j_wp = {wp, 0, 0, 0, 0};                                  \
        const char256 j_packed = v_i8_ld_tnsr_b(j_wp, WQ);                     \
        const char256 j_wlo = v_i8_and_b(j_packed, 0x0F);                      \
        const char256 j_whi = v_i8_and_b(v_i8_shr_b(j_packed, 4), 0x0F);       \
        const char256 j_xl  = v_i8_ld_g(gen_addr(xi_lo, x_q));                 \
        const char256 j_xh  = v_i8_ld_g(gen_addr(xi_hi, x_q));                 \
        wp += NP;                                                              \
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
                int       wp = (b * 16) * NP + row0;  /* walked, not indexed */\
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
                GEMV_Q4_0_J_STEP(WQ) GEMV_Q4_0_J_STEP(WQ)                      \
                GEMV_Q4_0_J_STEP(WQ) GEMV_Q4_0_J_STEP(WQ)                      \
                GEMV_Q4_0_J_STEP(WQ) GEMV_Q4_0_J_STEP(WQ)                      \
                GEMV_Q4_0_J_STEP(WQ) GEMV_Q4_0_J_STEP(WQ)                      \
                GEMV_Q4_0_J_STEP(WQ) GEMV_Q4_0_J_STEP(WQ)                      \
                GEMV_Q4_0_J_STEP(WQ) GEMV_Q4_0_J_STEP(WQ)                      \
                GEMV_Q4_0_J_STEP(WQ) GEMV_Q4_0_J_STEP(WQ)                      \
                GEMV_Q4_0_J_STEP(WQ) GEMV_Q4_0_J_STEP(WQ)                      \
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
