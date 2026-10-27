// gemv_q8_0_lanes_gaudi2.c — GEMV, Q8_0 weights, integer dot (K8a).
//
// dst[row] = sum_k x_q[k] * d_x[k/32] * w_q[row, k] * d_w[row, k/32]
//
//   x_q : {K}        int8 quantized activation (symmetric, |q| <= 127)
//   x_d : {K/32}     f32 activation scale per 32-block
//   w_q : {N, K}     int8 weights, N-FASTEST and row-INTERLEAVED (see below)
//   w_d : {N, K/32}  fp16 weight scale per (row, 32-block)
//   out : {N}        f32
//
// Why lanes = rows: the int8 MAC covers 256 lanes per instruction, and with
// rows in the lanes K becomes a software loop, so the per-block scale is a
// lane-wise multiply with no horizontal reduce. With lanes over K the same
// instruction reaches only 16 rows and needs a 16->1 reduce per block, which is
// break-even with f32 (measured reasoning in h4-oracle-notes §11).
//
// Row-interleaved repack: `mac.i8` deinterleaves its operands -- lane L takes
// input position p = 2L (L < 128) and p = 2(L-128)+1 (L >= 128), measured with
// `gaudi-bringup imac_probe`. Storing row r at input position 2r (r < 128) and
// 2(r-128)+1 (r >= 128) puts row r back in lane r, so the accumulator comes out
// in natural row order and one contiguous 256-lane store writes it. The repack
// is a permutation, not a copy with padding.
//
// Accumulator: `mac.i8` accumulates in int16, and two products of 127x127 is
// already 32258, so the pair is widened after every block and never chained.
// The activation quantizer must stay symmetric (no -128) or 2*16384 overflows.
//
// Index space: dim0 = ceil(N/256) row blocks.

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int N = get_dim_size(w_d, 0);   // dim0 = rows (N-fastest)
    const int B = get_dim_size(w_d, 1);   // dim1 = 32-element scale blocks
    const int K = B * 32;

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * 256;

        float64 acc0 = 0.0f;  // rows row0 +   0 ..  63
        float64 acc1 = 0.0f;  // rows row0 +  64 .. 127
        float64 acc2 = 0.0f;  // rows row0 + 128 .. 191
        float64 acc3 = 0.0f;  // rows row0 + 192 .. 255

        for (int b = 0; b < B; ++b)
        {
            const int k0 = b * 32;

            short128_pair_t ia = {0};
            for (int kk = 0; kk < 32; ++kk)
            {
                const int5  xp = {k0 + kk, 0, 0, 0, 0};
                // flat 1-D byte address: k*N + row0, so no 2-D stride walk
                const int5  wp = {(k0 + kk) * N + row0, 0, 0, 0, 0};
                const char256 xv = v_i8_ld_g(gen_addr(xp, x_q));      // broadcast q_x[k]
                const char256 wv = v_i8_ld_tnsr_b(wp, w_q);           // 256 rows at k
                ia = v_i8_mac_acc16_b(xv, wv, ia);                    // int16 pair
            }

            // widen once per block (never chain the int16 accumulator)
            const float128 lo = convert_short128_to_float128(ia.v1, SW_LINEAR);
            const float128 hi = convert_short128_to_float128(ia.v2, SW_LINEAR);

            // per-row weight scale for this block (two 128-lane f16 loads)
            const int5 sd0 = {row0, b, 0, 0, 0};
            const int5 sd1 = {row0 + 128, b, 0, 0, 0};
            const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
            const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

            // fold the activation block scale in once (scalar broadcast)
            const int5  xb = {b, 0, 0, 0, 0};
            const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));

            acc0 = v_f32_mac_b(v_f32_mul_b(lo.v1, wl.v1), xs, acc0);
            acc1 = v_f32_mac_b(v_f32_mul_b(lo.v2, wl.v2), xs, acc1);
            acc2 = v_f32_mac_b(v_f32_mul_b(hi.v1, wh.v1), xs, acc2);
            acc3 = v_f32_mac_b(v_f32_mul_b(hi.v2, wh.v2), xs, acc3);
        }

        const int5 o0 = {row0, 0, 0, 0, 0};
        const int5 o1 = {row0 + 64, 0, 0, 0, 0};
        const int5 o2 = {row0 + 128, 0, 0, 0, 0};
        const int5 o3 = {row0 + 192, 0, 0, 0, 0};
        v_f32_st_tnsr(o0, output, acc0);
        v_f32_st_tnsr(o1, output, acc1);
        v_f32_st_tnsr(o2, output, acc2);
        v_f32_st_tnsr(o3, output, acc3);
    }
}
