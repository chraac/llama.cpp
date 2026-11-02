// gemv_q4_0_lanes_gu_gaudi2.c — Q4_0 gate and up in ONE launch (h33, D4-Q4_0).
//
// Same pairing as gemv_q8_0_lanes_gu_gaudi2.c (h31 D4): build_ffn hands
// ffn_up and ffn_gate the same activation, and they are two launches on the
// same work-item axis (two descriptor builds, two cross-queue fan-outs, two
// dependency edges per layer). One launch over 2 * nrb work items removes one
// of each. This is the 27B's case: its ffn pair is Q4_0, and D4 was Q8_0-only.
//
// Operand order (the launcher's descriptor is positional):
//   x_q    {K, n}        int8 activation  (shared by both projections)
//   x_d    {K/32, n}     f32 activation scale, per 32-block and column
//   wq_a   {NP*K/2}      packed qs bytes, projection 0 (up), same repack as
//   wd_a   {NP, K/32}    fp16 scales,  projection 0       gemv_q4_0_zp
//   wq_b   {NP*K/2}      packed qs bytes, projection 1 (gate)
//   wd_b   {NP, K/32}    fp16 scales,  projection 1
//   out_a  {N, n}        f32 output, projection 0
//   out_b  {N, n}        f32 output, projection 1
//
// Index space: dim0 = 2 * nrb; work items [0, nrb) are projection 0 and
// [nrb, 2*nrb) projection 1. dim1 = the column (token) axis.
//
// The body is the K26 zero-point form of gemv_q4_0_zp_gaudi2.c (measured there
// as the fastest Q4_0 decode kernel: the zero point rides the MAC instead of
// 32 `add.i8` per block). It is a macro, not a shared function: tpc-clang has
// no pointer-like `tensor` argument, and both projections must keep constant
// handles for the tensor-unit addressing. The two branches are exclusive, so
// register pressure is unchanged from the single-projection kernel; the
// I-cache pays for the second copy.
//
// This is its own ELF on purpose: adding a body to an existing kernel .c
// re-emits every other body in that file and moves their schedules (see the
// h4-notes' one-function-one-allocation rule).

#include "sync_gaudi2.h"

// One j step of the K2 sixteen-step unroll (h4-notes §25.1). The nibbles pair
// with x[k0+jj] (low) and x[k0+jj+16] (high), and `v_i8_mac_x2_zp_b` applies
// the Q4_0 zero point (-8) to the weight operand (K21's measured form).
#define GEMV_Q4_0_J_STEP(jj, WQ)                                               \
    {                                                                          \
        const int5   j_wp = {(m0 + (jj)) * NP + row0, 0, 0, 0, 0};             \
        const char256 j_packed = v_i8_ld_tnsr_b(j_wp, WQ);                      \
        const char256 j_wlo = v_i8_and_b(j_packed, 0x0F);                       \
        const char256 j_whi = v_i8_and_b(v_i8_shr_b(j_packed, 4), 0x0F);         \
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
                acc0 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs, acc0);      \
                acc1 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs, acc1);      \
                acc2 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs, acc2);      \
                acc3 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs, acc3);      \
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
