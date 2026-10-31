// gemv_q5_k_lanes_gaudi2.c — GEMV, Q5_K weights, integer dot (K37).
//
// dst[row, c] = sum_s d_x[s, c] * ( w_d[row, s] * A_s[row, c] - w_m[row, s] * SX_s[c] )
//   A_s  = sum_{k in sub-block s} x_q[k, c] * q_w[row, k]   (raw 5-bit codes)
//   SX_s = sum_{k in sub-block s} x_q[k, c]                 (per block, per column)
//
//   x_q : {K, n}        int8 quantized activation (symmetric, |q| <= 63)
//   x_d : {K/32, n}     f32 activation scale per 32-block, per column
//   x_s : {K/32, n}     f32 activation block SUM (ggml_quantize_q8_1s)
//   w_q : {K, N_pad}    one byte per element holding the 5-bit code (0..31),
//                       N-FASTEST and row-INTERLEAVED
//   w_d : {N_pad, K/32} fp16 per (row, 32-element sub-block), holding d * sc6
//   w_m : {N_pad, K/32} fp16 per (row, 32-element sub-block), holding dmin * m6
//   out : {N, n}        f32
//
// Q5_K is Q4_K's arithmetic with a wider code: ggml quantizes `x = d*sc*q -
// dmin*m` with q unsigned in [0,31], and the 12-byte 6-bit scale/min packing is
// byte-identical to Q4_K (get_scale_min_k4). So the second half of the loop --
// the per-sub-block `bs*w_d - w_m*SX` line -- is Q4_K's verbatim; only the
// weight decode differs, and it differs by *disappearing*: the host repack
// folds qh's fifth bit into a one-byte-per-element plane, so the kernel loads
// one code per lane with no and/shr at all (Q4_0/Q4_K pay two unpack ops per
// packed byte; that is why this loop is Q8_0's, not Q4_K's).
//
// The x2 MAC is Q8_0's form: two operand pairs, one product from each per lane,
// a whole 32-element sub-block chained in int32 (32 * 63 * 31 = 62496, no
// wrap). The weight bytes are the raw codes, so no zero point: the plain x2
// form, not `_zp`.
//
// The loop is unrolled 4x, not 16x: like Q8_0 each step carries four live
// vectors (two payload loads + two activation broadcasts), which is the
// register pressure that made Q8_0's 16-way form spill (h4-notes §25.1). Q4_0/
// Q4_K get away with 16 because a packed byte covers both products.
//
// Index space: dim0 = NP/256 row blocks, dim1 = n columns. Stores are clipped
// to the output descriptor's dims[0] (K20), so the last block needs no
// predicate.

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor x_s, tensor w_q, tensor w_d, tensor w_m, tensor output,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);  // padded rows (repack multiple of 256)
    const int B  = get_dim_size(w_d, 1);  // dim1 = 32-element sub-blocks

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

                // per-row scale and min for this sub-block (two 128-lane f16
                // loads each; w_d holds d*sc6, w_m holds dmin*m6)
                const int5 sd0 = {row0, b, 0, 0, 0};
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);
                const float128 ml = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_m), SW_LINEAR);
                const float128 mh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_m), SW_LINEAR);

                // this column's activation scale and block sum, both broadcast
                const int5    xb = {b, c, 0, 0, 0};
                const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));
                const float64 sx = v_f32_ld_g(gen_addr(xb, x_s));

                int256 ia = {0, 0, 0, 0};

                // 32 elements = 16 x2 steps; two consecutive k per step. One
                // code per lane, so two weight loads per step (Q8_0's shape).
#define Q5_K_J_STEP(jj)                                                       \
    {                                                                         \
        const int  j_ka = k0 + 2 * (jj);                                      \
        const int  j_kb = j_ka + 1;                                           \
        const int5 j_xa = {j_ka, c, 0, 0, 0};                                 \
        const int5 j_xc = {j_kb, c, 0, 0, 0};                                 \
        const int5 j_wa = {j_ka * NP + row0, 0, 0, 0, 0};                     \
        const int5 j_wc = {j_kb * NP + row0, 0, 0, 0, 0};                     \
        const char256 j_xv0 = v_i8_ld_g(gen_addr(j_xa, x_q));                 \
        const char256 j_wv0 = v_i8_ld_tnsr_b(j_wa, w_q);                      \
        const char256 j_xv1 = v_i8_ld_g(gen_addr(j_xc, x_q));                 \
        const char256 j_wv1 = v_i8_ld_tnsr_b(j_wc, w_q);                      \
        ia = v_i8_mac_x2_b(j_xv0, j_wv0, j_xv1, j_wv1, ia);                   \
    }
                for (int j = 0; j < 16; j += 4)
                {
                    Q5_K_J_STEP(j + 0)
                    Q5_K_J_STEP(j + 1)
                    Q5_K_J_STEP(j + 2)
                    Q5_K_J_STEP(j + 3)
                }
#undef Q5_K_J_STEP

                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);

                // (int dot * scale - min * block sum) * activation scale, once
                // per sub-block; v_f32_mac_b(a, b, c) = a*b + c (accumulator
                // LAST -- the Q4_0/Q6_K order).
                acc0 = v_f32_mac_b(
                    v_f32_sub_b(v_f32_mul_b(bs.v1, wl.v1), v_f32_mul_b(ml.v1, sx)), xs, acc0);
                acc1 = v_f32_mac_b(
                    v_f32_sub_b(v_f32_mul_b(bs.v2, wl.v2), v_f32_mul_b(ml.v2, sx)), xs, acc1);
                acc2 = v_f32_mac_b(
                    v_f32_sub_b(v_f32_mul_b(bs.v3, wh.v1), v_f32_mul_b(mh.v1, sx)), xs, acc2);
                acc3 = v_f32_mac_b(
                    v_f32_sub_b(v_f32_mul_b(bs.v4, wh.v2), v_f32_mul_b(mh.v2, sx)), xs, acc3);
            }

            const int5 o0 = {row0, c, 0, 0, 0};
            const int5 o1 = {row0 + 64, c, 0, 0, 0};
            const int5 o2 = {row0 + 128, c, 0, 0, 0};
            const int5 o3 = {row0 + 192, c, 0, 0, 0};

            v_f32_st_tnsr(o0, output, acc0);
            v_f32_st_tnsr(o1, output, acc1);
            v_f32_st_tnsr(o2, output, acc2);
            v_f32_st_tnsr(o3, output, acc3);
        }
    }

    sync_publish(word);  // S11: announce this partition
}
