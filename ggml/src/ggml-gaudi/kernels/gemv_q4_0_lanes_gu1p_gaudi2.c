// gemv_q4_0_lanes_gu1p_gaudi2.c — the D4-Q4_0 PAIR SIGNATURE with ONE body.
//
// h36 item 0 control. The pair's 8-tensor descriptor + 2*nrb index space and
// the one-projection kernel's 5-tensor descriptor + nrb index space differ in
// two things at once, so `p0u` (the pair ELF restricted to [0, nrb)) cannot
// tell which one makes it wrong. This ELF keeps the PAIR's 11-parameter
// signature and only runs projection 0 over [start, nrb), so the launch form
// is identical to the fused one and the compiled body count is the single
// remaining variable. Used with GGML_GAUDI_D4_Q4_CHECK: read `up bad` / `p0u`
// (the gate column is expected to be stale here — nothing writes out_b).
//
// h36 item 0 step 1. The shipped pair (gemv_q4_0_lanes_gu_gaudi2.c) puts both
// projections in one rb loop and derives the row block with
//
//     proj  = rb >= nrb ? 1 : 0;
//     row0  = (rb - (proj != 0 ? nrb : 0)) * 256;
//
// which tpc-clang lowers to a `mov.i32 S, nrb, !pred` plus a `sub.i32
// neg S21, nrb<<8` — the one construct the one-projection kernel
// (gemv_q4_0_zp) never emits. Here the loop itself encodes the projection:
// projection 0 is `rb < nrb` with `row0 = rb * 256` and NO subtraction at
// all; projection 1 is `rb >= nrb` with `row0 = (rb - nrb) * 256` computed
// once per iteration in its own loop, where a subtracted base is the only
// form (and the one every correct single-projection kernel would need too).
//
// Everything else is the shipped pair, operand for operand: two exclusive
// branches over one macro body, 2 * nrb work items, slot 6 = up, slot 7 =
// gate, the K2 sixteen-step unroll and the K21 walked activation index.
//
// Selected with GGML_GAUDI_D4_Q4_KERNEL=ggml_gemv_q4_0_lanes_gu2.

#include "sync_gaudi2.h"

// One j step of the K2 sixteen-step unroll (h4-notes §25.1). The nibbles pair
// with x[k0+jj] (low) and x[k0+jj+16] (high), and `v_i8_mac_x2_zp_b` applies
// the Q4_0 zero point (-8) to the weight operand (K21's measured form).
#define GEMV_Q4_0_J_STEP(jj, WQ)                                               \
    {                                                                          \
        const int5   j_wp = {((m0 + (jj)) * NP + row0), 0, 0, 0, 0};           \
        const char256 j_packed = v_i8_ld_tnsr_b(j_wp, WQ);                      \
        const char256 j_wlo = v_i8_and_b(j_packed, 0x0F);                       \
        const char256 j_whi = v_i8_and_b(v_i8_shr_b(j_packed, 4), 0x0F);        \
        const char256 j_xl  = v_i8_ld_g(gen_addr(xi_lo, x_q));                  \
        const char256 j_xh  = v_i8_ld_g(gen_addr(xi_hi, x_q));                  \
        xi_lo[0] += 1;                                                         \
        xi_hi[0] += 1;                                                         \
        ia = v_i8_mac_x2_zp_b(j_xl, j_wlo, j_xh, j_whi, -8, ia);                \
    }

#define GEMV_Q4_0_PROJ(WQ, WD, OUT)                                            \
    {                                                                          \
        for (int c = start[1]; c < end[1]; ++c)                               \
        {                                                                      \
            float64 acc0 = 0.0f;  /* rows row0 +   0 ..  63 */                 \
            float64 acc1 = 0.0f;  /* rows row0 +  64 .. 127 */                 \
            float64 acc2 = 0.0f;  /* rows row0 + 128 .. 191 */                 \
            float64 acc3 = 0.0f;  /* rows row0 + 192 .. 255 */                 \
                                                                               \
            for (int b = 0; b < B; ++b)                                       \
            {                                                                  \
                const int k0 = b * 32;                                        \
                const int m0 = b * 16;  /* first packed byte of the block */  \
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
                GEMV_Q4_0_J_STEP(0,  WQ) GEMV_Q4_0_J_STEP(1,  WQ)              \
                GEMV_Q4_0_J_STEP(2,  WQ) GEMV_Q4_0_J_STEP(3,  WQ)              \
                GEMV_Q4_0_J_STEP(4,  WQ) GEMV_Q4_0_J_STEP(5,  WQ)              \
                GEMV_Q4_0_J_STEP(6,  WQ) GEMV_Q4_0_J_STEP(7,  WQ)              \
                GEMV_Q4_0_J_STEP(8,  WQ) GEMV_Q4_0_J_STEP(9,  WQ)              \
                GEMV_Q4_0_J_STEP(10, WQ) GEMV_Q4_0_J_STEP(11, WQ)              \
                GEMV_Q4_0_J_STEP(12, WQ) GEMV_Q4_0_J_STEP(13, WQ)              \
                GEMV_Q4_0_J_STEP(14, WQ) GEMV_Q4_0_J_STEP(15, WQ)              \
                                                                               \
                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR); \
                                                                               \
                acc0 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs, acc0);       \
                acc1 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs, acc1);       \
                acc2 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs, acc2);       \
                acc3 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs, acc3);       \
            }                                                                  \
                                                                               \
            /* K20: the tensor unit clips stores to dims[0], and the output   \
               descriptor carries the real N, so full 64-lane stores are safe. */ \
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
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP  = get_dim_size(wd_a, 0);  // padded rows (repack multiple of 256)
    const int B   = get_dim_size(wd_a, 1);  // dim1 = 32-element scale blocks
    const int nrb = NP / 256;

    // projection 0 (up): items [start, min(end, nrb)). row0 = rb * 256 — no
    // subtraction, and this is the loop the one-projection kernel's body is.
    for (int rb = start[0]; rb < end[0] && rb < nrb; ++rb)
    {
        const int row0 = rb * 256;
        GEMV_Q4_0_PROJ(wq_a, wd_a, out_a)
    }

    // NO projection-1 body in this ELF on purpose (see the header).
}
