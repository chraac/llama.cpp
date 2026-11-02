// gemv_q4_0_gu1_gaudi2.c — ONE projection of the D4-Q4_0 pair (h35 item 0).
//
// The production pair kernel (gemv_q4_0_lanes_gu_gaudi2.c) is wrong on 9 of
// the 27B's 65 ffn layers and the one-projection form is the bisector:
//
//   fails the card MUL_MAT gate  -> the body / this ELF's schedule is the
//                                   variable (the two-branch form is not);
//   passes                       -> the two-branch form is: same source body
//                                   emitted twice, so the answer is in the
//                                   .tpcasm, not in the source.
//
// Operand order is exactly the shipped single-op GEMV the dispatch already
// builds for ggml_gemv_q4_0_zp, so GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_gu1
// exercises the real decode path with no new descriptor:
//   x_q {K, n} int8, x_d {K/32, n} f32, w_q {NP*K/2} packed bytes,
//   w_d {NP, K/32} fp16, out {N, n} f32.
//
// The body is gemv_q4_0_zp_gaudi2.c's, unchanged: every "lane" of this file's
// question is whether that body emits the same code here as there.

#include "sync_gaudi2.h"

// One j step of the K2 sixteen-step unroll (h4-notes §25.1).
#define GEMV_Q4_0_J_STEP(jj)                                                   \
    {                                                                          \
        const int5   j_wp = {(m0 + (jj)) * NP + row0, 0, 0, 0, 0};             \
        const char256 j_packed = v_i8_ld_tnsr_b(j_wp, w_q);                    \
        const char256 j_wlo = v_i8_and_b(j_packed, 0x0F);                      \
        const char256 j_whi = v_i8_and_b(v_i8_shr_b(j_packed, 4), 0x0F);       \
        const char256 j_xl  = v_i8_ld_g(gen_addr(xi_lo, x_q));                 \
        const char256 j_xh  = v_i8_ld_g(gen_addr(xi_hi, x_q));                 \
        xi_lo[0] += 1;                                                         \
        xi_hi[0] += 1;                                                         \
        ia = v_i8_mac_x2_zp_b(j_xl, j_wlo, j_xh, j_whi, -8, ia);               \
    }

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor out,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);  // padded rows (repack multiple of 256)
    const int B  = get_dim_size(w_d, 1);  // dim1 = 32-element scale blocks

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * 256;

        for (int c = start[1]; c < end[1]; ++c)
        {
            float64 acc0 = 0.0f;  // rows row0 +   0 ..  63
            float64 acc1 = 0.0f;  // rows row0 +  64 .. 127
            float64 acc2 = 0.0f;  // rows row0 + 128 .. 191
            float64 acc3 = 0.0f;  // rows row0 + 192 .. 255

            for (int b = 0; b < B; ++b)
            {
                const int k0 = b * 32;
                const int m0 = b * 16;  // first packed byte of this 32-element block

                const int5 sd0 = {row0, b, 0, 0, 0};
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

                const int5    xb = {b, c, 0, 0, 0};
                const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));

                int256 ia = {0, 0, 0, 0};
                int5 xi_lo = {k0,      c, 0, 0, 0};
                int5 xi_hi = {k0 + 16, c, 0, 0, 0};

                GEMV_Q4_0_J_STEP(0)  GEMV_Q4_0_J_STEP(1)  GEMV_Q4_0_J_STEP(2)  GEMV_Q4_0_J_STEP(3)
                GEMV_Q4_0_J_STEP(4)  GEMV_Q4_0_J_STEP(5)  GEMV_Q4_0_J_STEP(6)  GEMV_Q4_0_J_STEP(7)
                GEMV_Q4_0_J_STEP(8)  GEMV_Q4_0_J_STEP(9)  GEMV_Q4_0_J_STEP(10) GEMV_Q4_0_J_STEP(11)
                GEMV_Q4_0_J_STEP(12) GEMV_Q4_0_J_STEP(13) GEMV_Q4_0_J_STEP(14) GEMV_Q4_0_J_STEP(15)

                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);

                acc0 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs, acc0);
                acc1 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs, acc1);
                acc2 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs, acc2);
                acc3 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs, acc3);
            }

            // K20: the tensor unit clips stores to dims[0], and the output
            // descriptor carries the real N, so full 64-lane stores are safe.
            const int5 o0 = {row0, c, 0, 0, 0};
            const int5 o1 = {row0 + 64, c, 0, 0, 0};
            const int5 o2 = {row0 + 128, c, 0, 0, 0};
            const int5 o3 = {row0 + 192, c, 0, 0, 0};

            v_f32_st_tnsr(o0, out, acc0);
            v_f32_st_tnsr(o1, out, acc1);
            v_f32_st_tnsr(o2, out, acc2);
            v_f32_st_tnsr(o3, out, acc3);
        }
    }
}
