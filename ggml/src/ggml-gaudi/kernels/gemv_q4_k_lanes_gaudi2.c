// gemv_q4_k_lanes_gaudi2.c — GEMV, Q4_K weights, integer dot (D1).
//
// dst[row, c] = sum_s d_x[s, c] * ( w_d[row, s] * A_s[row, c] - w_m[row, s] * SX_s[c] )
//   A_s  = sum_{k in sub-block s} x_q[k, c] * q_w[row, k]   (raw 4-bit codes)
//   SX_s = sum_{k in sub-block s} x_q[k, c]                 (per block, per column)
//
//   x_q : {K, n}        int8 quantized activation (symmetric, |q| <= 63)
//   x_d : {K/32, n}     f32 activation scale per 32-block, per column
//   x_s : {K/32, n}     f32 activation block SUM (ggml_quantize_q8_1s) --
//                       sum of the *quantized* values, so it is exact against
//                       the MAC's own operand
//   w_q : {K/2, N_pad}  packed nibble bytes, N-FASTEST and row-INTERLEAVED:
//                       byte (s*16 + j) of a row holds element 32s + j in the
//                       LOW nibble and 32s + j + 16 in the HIGH one
//   w_d : {N_pad, K/32} fp16 per (row, 32-element sub-block), holding d * sc6
//   w_m : {N_pad, K/32} fp16 per (row, 32-element sub-block), holding dmin * m6
//   out : {N, n}        f32
//
// Q4_K is the first AFFINE type this backend carries: ggml dequantizes it as
// `d*sc*q - dmin*m` with q unsigned in [0,15]. The min is per row *and* per
// 32-element sub-block, so unlike Q4_0's -8 and Q6_K's -32 it cannot ride in
// the x2 MAC's immediate bias (v_i8_mac_x2_zp_b takes a constant). Split the
// dot instead:
//
//   y = sum_s d_x * ( sc_s * sum x_q*q  -  m_s * sum x_q )
//
// The first term is the int8 MAC chain, one int32 accumulator per sub-block
// (32 * 63 * 15 = 30240, no wrap). The second is a per-(sub-block, column)
// scalar times a per-(row, sub-block) fp16 plane -- it is why this type needs
// a quantizer variant that emits the block sums, and why the post-MAC line has
// two multiplies and a subtract per 64-lane chunk instead of Q4_0's one.
//
// The lane map, the row interleave and the byte layout are Q4_0's: the x2 MAC
// deinterleaves its operands (lane L <- byte 4*(L&63) + 2*((L>>7)&1) +
// ((L>>6)&1), measured by x2_probe), so the host repack stores row r at that
// position. ggml's own Q4_K nibble pairing is (element j, element j+32) --
// two DIFFERENT sub-blocks -- so the repack re-pairs to (j, j+16) within one
// sub-block; that is what makes one int32 accumulator per sub-block legal.
//
// 16 MAC steps per sub-block, like Q4_0, with the j loop written out (K2: a
// rolled loop emits 20 words per 256 B of payload and stalls; the written-out
// form is 8.75/j) and the K21 index walk (one scalar add per j, no per-load
// set_indx/gen_addr).
//
// Index space: dim0 = NP/256 row blocks, dim1 = n columns (the repack pads rows
// to 256). The tensor unit clips stores to the output descriptor's dims[0]
// (K20 pad_probe), which carries the real N, so the last block needs no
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
                const int m0 = b * 16;  // first packed byte of this sub-block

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
                int5 xi_lo = {k0,      c, 0, 0, 0};
                int5 xi_hi = {k0 + 16, c, 0, 0, 0};

                // 16 MAC steps, each pairing two elements of the same
                // sub-block: low nibble = element k0+j, high = k0+j+16.
                // zp = 0 (the codes are raw), so the plain x2 form.
#define Q4_K_J_STEP(jj)                                                       \
    {                                                                         \
        const int5   j_wp = {(m0 + (jj)) * NP + row0, 0, 0, 0, 0};            \
        const char256 j_packed = v_i8_ld_tnsr_b(j_wp, w_q);                   \
        const char256 j_wlo = v_i8_and_b(j_packed, 0x0F);                     \
        const char256 j_whi = v_i8_and_b(v_i8_shr_b(j_packed, 4), 0x0F);      \
        const char256 j_xl  = v_i8_ld_g(gen_addr(xi_lo, x_q));                \
        const char256 j_xh  = v_i8_ld_g(gen_addr(xi_hi, x_q));                \
        xi_lo[0] += 1;                                                        \
        xi_hi[0] += 1;                                                        \
        ia = v_i8_mac_x2_b(j_xl, j_wlo, j_xh, j_whi, ia);                     \
    }
                Q4_K_J_STEP(0)  Q4_K_J_STEP(1)  Q4_K_J_STEP(2)  Q4_K_J_STEP(3)
                Q4_K_J_STEP(4)  Q4_K_J_STEP(5)  Q4_K_J_STEP(6)  Q4_K_J_STEP(7)
                Q4_K_J_STEP(8)  Q4_K_J_STEP(9)  Q4_K_J_STEP(10) Q4_K_J_STEP(11)
                Q4_K_J_STEP(12) Q4_K_J_STEP(13) Q4_K_J_STEP(14) Q4_K_J_STEP(15)
#undef Q4_K_J_STEP

                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);

                // (int dot * scale - min * block sum) * activation scale, once
                // per sub-block; the min term is the affine half of Q4_K.
                // v_f32_mac_b(a, b, c) = a*b + c (the accumulator is LAST — the
                // Q4_0/Q6_K order, not the `mac(acc, x, y)` reading the FA body
                // uses for its online-softmax update).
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
