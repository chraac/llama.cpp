// gemv_q8_0_lanes_bc_gaudi2.c — h155/W-B: the Q8_0 decode GEMV with the
// packed activation broadcast (the W-A mint chain) in the shipped arithmetic.
//
// Same operands, index space, arithmetic and accumulation order as
// `gemv_q8_0_k2probe` (K2_UQ=4, K2_NC=1); the ONLY difference is how the
// per-k activation byte reaches the lanes. The shipped body spends one global
// scalar load per activation byte:
//
//   Q8_ACT_BC(k) = v_i8_ld_g(gen_addr({k, c}, x_q))       // 8 ld_g + 8 gen_addr
//
// per u4 group (4 j steps = 8 k values). W-A (kernels/bc_probe_gaudi2.c,
// sim-green) established that a `v_i32_ld_g` off a descriptor whose runtime
// element size is 4 B returns the WHOLE 4-byte word replicated per 32-bit
// lane, and that `(char256)` of that scalar is a bit reinterpretation (the
// vector repeats [b0 b1 b2 b3]). One constant-direction i8 SHUFFLE
// `v_i8_shuffle_b(wc, 0x80|j, 0, 0)` then puts byte j in all 256 lanes (each
// 64-lane group starts at a multiple of 4, so the gather offset j lands on
// b_j — asserted over all 256 lanes in tests/bc_probe_test.cpp).
//
// x_q is therefore declared as an i32 view {K/4, n} (4 B elements); the
// dispatch sends `{ x_q, { k/4, n_tok, 0,0,0 }, 4, {} }`. Two consecutive j
// steps of the x2 MAC read consecutive k, so ONE 4-byte word covers two steps
// and a u4 group needs two packed loads:
//
//   word A = x_q[(k0 + 2*jg)/4] -> bytes k0+2jg .. k0+2jg+3  (steps jg, jg+1)
//   word B = x_q[(k0 + 2*jg)/4 + 1] -> the next four          (steps jg+2, jg+3)
//
// Cost per u4 group: 2 ld_g + 2 gen_addr + 8 shuffle = 12 emitted words vs
// the shipped body's 8 ld_g + 8 gen_addr = 16, and 2 Load-pipe transactions
// vs 8. The four direction constants (0x80..0x83) and the shared zero are
// loop-invariant (`mov.i8` once). The body is arithmetically exact: the int32
// accumulator is the same chain, so results are bit-identical to the shipped
// kernel (the sim test asserts exact agreement with the CPU reference).
//
// Not dispatched by default. GGML_GAUDI_Q8_KERNEL=ggml_gemv_q8_0_lanes_bc
// selects it for A/B through the real path (kernels/<name>_gaudi2.o, `ggml_`
// prefix stripped).

#include "sync_gaudi2.h"

#ifndef K2_UQ
#define K2_UQ 4
#endif

#if K2_UQ != 4
#error "gemv_q8_0_lanes_bc is the K2_UQ=4 body (one word = two j steps)"
#endif

// One j step: two consecutive k of the 32-element block, one int8 x2 MAC.
// The two activation broadcasts are supplied by the packed-load mint chain.
#define Q8_0_STEP_BC(jj, xv0, xv1)                                             \
    {                                                                          \
        const int  s_ka = k0 + 2 * (jj);                                       \
        const int  s_kb = s_ka + 1;                                            \
        const int5 s_wa = {s_ka * NP + row0, 0, 0, 0, 0};                      \
        const int5 s_wc = {s_kb * NP + row0, 0, 0, 0, 0};                      \
        const char256 s_wv0 = v_i8_ld_tnsr_b(s_wa, w_q);                       \
        const char256 s_wv1 = v_i8_ld_tnsr_b(s_wc, w_q);                       \
        ia = v_i8_mac_x2_b((xv0), s_wv0, (xv1), s_wv1, ia);                    \
    }

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);
    const int N  = get_dim_size(output, 0);
    const int B  = get_dim_size(w_d, 1);

    // Loop-invariant shuffle directions: byte j of the lane's own 4-byte group.
    // With 64 g + j the pattern index is j (64 g % 4 == 0), so every lane gets
    // b_j. The `v_i8_shuffle_b` zero operand is shared as well.
    const uchar256 s_dir0 = (uchar256) 0x80;
    const uchar256 s_dir1 = (uchar256) 0x81;
    const uchar256 s_dir2 = (uchar256) 0x82;
    const uchar256 s_dir3 = (uchar256) 0x83;

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * 256;

        const int left0 = N - row0;
        const int left1 = left0 - 64;
        const int left2 = left1 - 64;
        const int left3 = left2 - 64;

        for (int c = start[1]; c < end[1]; ++c)
        {
            float64 acc0 = 0.0f;
            float64 acc1 = 0.0f;
            float64 acc2 = 0.0f;
            float64 acc3 = 0.0f;

            for (int b = 0; b < B; ++b)
            {
                const int k0 = b * 32;

                const int5 sd0 = {row0, b, 0, 0, 0};
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

                const int5    xb = {b, c, 0, 0, 0};
                const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));

                int256 ia = {0, 0, 0, 0};

                for (int jg = 0; jg < 16; jg += K2_UQ)
                {
                    // word A: k = k0+2jg .. k0+2jg+3 (steps jg, jg+1)
                    // word B: the next four k          (steps jg+2, jg+3)
                    const int  s_w0   = (k0 + 2 * jg) / 4;
                    const int5 s_xwa  = {s_w0, c, 0, 0, 0};
                    const int5 s_xwb  = {s_w0 + 1, c, 0, 0, 0};
                    const char256 s_wcA = (char256) v_i32_ld_g(gen_addr(s_xwa, x_q));
                    const char256 s_wcB = (char256) v_i32_ld_g(gen_addr(s_xwb, x_q));

                    const char256 s_xv0 = v_i8_shuffle_b(s_wcA, s_dir0, 0, (char256) 0);
                    const char256 s_xv1 = v_i8_shuffle_b(s_wcA, s_dir1, 0, (char256) 0);
                    Q8_0_STEP_BC(jg + 0, s_xv0, s_xv1)
                    const char256 s_xv2 = v_i8_shuffle_b(s_wcA, s_dir2, 0, (char256) 0);
                    const char256 s_xv3 = v_i8_shuffle_b(s_wcA, s_dir3, 0, (char256) 0);
                    Q8_0_STEP_BC(jg + 1, s_xv2, s_xv3)
                    const char256 s_xv4 = v_i8_shuffle_b(s_wcB, s_dir0, 0, (char256) 0);
                    const char256 s_xv5 = v_i8_shuffle_b(s_wcB, s_dir1, 0, (char256) 0);
                    Q8_0_STEP_BC(jg + 2, s_xv4, s_xv5)
                    const char256 s_xv6 = v_i8_shuffle_b(s_wcB, s_dir2, 0, (char256) 0);
                    const char256 s_xv7 = v_i8_shuffle_b(s_wcB, s_dir3, 0, (char256) 0);
                    Q8_0_STEP_BC(jg + 3, s_xv6, s_xv7)
                }

                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);
                acc0 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs, acc0);
                acc1 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs, acc1);
                acc2 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs, acc2);
                acc3 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs, acc3);
            }

            const int5 o0 = {row0, c, 0, 0, 0};
            const int5 o1 = {row0 + 64, c, 0, 0, 0};
            const int5 o2 = {row0 + 128, c, 0, 0, 0};
            const int5 o3 = {row0 + 192, c, 0, 0, 0};

            if (left0 >= 64)
            {
                v_f32_st_tnsr(o0, output, acc0);
            }
            else if (left0 > 0)
            {
                v_f32_st_tnsr_partial(o0, output, acc0, left0 - 1, 0);
            }
            if (left1 >= 64)
            {
                v_f32_st_tnsr(o1, output, acc1);
            }
            else if (left1 > 0)
            {
                v_f32_st_tnsr_partial(o1, output, acc1, left1 - 1, 0);
            }
            if (left2 >= 64)
            {
                v_f32_st_tnsr(o2, output, acc2);
            }
            else if (left2 > 0)
            {
                v_f32_st_tnsr_partial(o2, output, acc2, left2 - 1, 0);
            }
            if (left3 >= 64)
            {
                v_f32_st_tnsr(o3, output, acc3);
            }
            else if (left3 > 0)
            {
                v_f32_st_tnsr_partial(o3, output, acc3, left3 - 1, 0);
            }
        }
    }

}
