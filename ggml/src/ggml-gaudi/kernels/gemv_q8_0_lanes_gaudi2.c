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
// Accumulator: `mac.i8` accumulates in int16 with ONE product per lane and
// instruction, so two chained MACs hold 2 * 127 * 127 = 32258 (INT16_MAX is
// 32767) and three wrap. The kernel therefore widens every TWO MACs, not once
// per 32-element block: chaining a whole block looks plausible on a fixture
// with x_q == 1 (products stay small) and is silently wrong on real data —
// measured on the card, the device summed exactly the int16-wrapped value.
// The activation quantizer must stay symmetric (no -128) or a single product
// can be 16384, and 2 * 16384 overflows.
//
// Index space: dim0 = ceil(NP/256) row blocks, NP = the padded row count the
// repack materialised (the kernel always processes whole 256-row blocks; rows
// [N, NP) read zero weights). The *real* row count comes from the output
// descriptor, and the last block's stores are predicated on it, so a tail
// never writes past the caller's buffer.

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);    // padded rows (repack multiple of 256)
    const int N  = get_dim_size(output, 0); // real rows to write
    const int B  = get_dim_size(w_d, 1);    // dim1 = 32-element scale blocks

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

            // per-row weight scale for this block (two 128-lane f16 loads)
            const int5 sd0 = {row0, b, 0, 0, 0};
            const int5 sd1 = {row0 + 128, b, 0, 0, 0};
            const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
            const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

            // fold the activation block scale in once (scalar broadcast)
            const int5    xb = {b, 0, 0, 0, 0};
            const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));

            // Widening cadence is 2 MACs, not one block: `mac.i8` accumulates
            // in int16 with ONE product per lane and instruction, so chaining
            // n of them holds n products of up to 127x127 per lane. Two is the
            // exact limit (2 * 16129 = 32258 <= INT16_MAX), three wraps —
            // and a wrapped sum still looks plausible, which is why the
            // x_q == 1 fixture passed while real activations did not.
            //
            // The widened int16 sums accumulate UNSCALED in f32 and the
            // block's weight/activation scales are applied once at the end
            // (multiplying by the per-row scale on every widen was 16x the
            // arithmetic for the same result). 32 products of 127x127 peak at
            // 516k, exactly representable in f32, so this stays lossless.
            //
            // Do NOT try to keep the partial sums in int32 (`v_i16_mac_b`
            // against ones): it compiles to a much tighter loop (no
            // unpack/mov_dg), but the int32 accumulator's lane order is the
            // MAC's position order, which no longer matches the natural-order
            // weight-scale load or the row store — measured on the card it
            // returns ~2x-wrong values per row. That route needs an interleaved
            // w_d plus an un-permute before the store.
            // Widening cadence is 4 MACs: `mac.i8` accumulates in int16 with
            // ONE product per lane and instruction, so a lane holds the sum of
            // n products. The weights are full 8-bit (|q_w| <= 127) and the
            // activation quantizer clamps to +/-63, so four products peak at
            // 4 * 127 * 63 = 32004 <= INT16_MAX. Four is what makes the kernel
            // economical: `convert_short128_to_float128` lowers to unpack.i16
            // x2 + mov_dg.unpack x2 + convert.i16 (five instructions per half),
            // so widening every two 8-bit MACs spent 160 conversion
            // instructions per 32-block against 32 MACs.
            //
            // Measured alternatives (card, K=14336/N=16384): 2-deep 8/8-bit
            // 1907 us (NMSE ok); 8-deep with 7-bit weights 825 us but NMSE
            // 5.0e-4-6.7e-4 against test-backend-ops' 5e-4 gate, i.e. a fail;
            // 4-deep 8-bit-weight / 7-bit-activation (this) is the point that
            // keeps the weights exact. Do NOT go to 5+ products with 8-bit
            // weights: it wraps, and a wrapped sum still looks plausible.
            float64 b0 = 0.0f;
            float64 b1 = 0.0f;
            float64 b2 = 0.0f;
            float64 b3 = 0.0f;

            for (int j = 0; j < 8; ++j)
            {
                short128_pair_t ia = {0};
                for (int m = 0; m < 4; ++m)
                {
                    const int kk = j * 4 + m;
                    const int5  xp = {k0 + kk, 0, 0, 0, 0};
                    // flat 1-D byte address: k*NP + row0, so no 2-D stride walk
                    const int5  wp = {(k0 + kk) * NP + row0, 0, 0, 0, 0};
                    const char256 xv = v_i8_ld_g(gen_addr(xp, x_q));  // broadcast q_x[k]
                    const char256 wv = v_i8_ld_tnsr_b(wp, w_q);       // 256 rows at k
                    ia = v_i8_mac_acc16_b(xv, wv, ia);                // int16 pair, 4 deep
                }

                const float128 lo = convert_short128_to_float128(ia.v1, SW_LINEAR);
                const float128 hi = convert_short128_to_float128(ia.v2, SW_LINEAR);

                b0 = v_f32_add_b(b0, lo.v1);
                b1 = v_f32_add_b(b1, lo.v2);
                b2 = v_f32_add_b(b2, hi.v1);
                b3 = v_f32_add_b(b3, hi.v2);
            }

            // row scale x activation scale, once per 32-element block
            acc0 = v_f32_mac_b(v_f32_mul_b(b0, wl.v1), xs, acc0);
            acc1 = v_f32_mac_b(v_f32_mul_b(b1, wl.v2), xs, acc1);
            acc2 = v_f32_mac_b(v_f32_mul_b(b2, wh.v1), xs, acc2);
            acc3 = v_f32_mac_b(v_f32_mul_b(b3, wh.v2), xs, acc3);
        }

        // Tail predicate: the repack pads rows up to a 256 multiple, so the
        // last block can run past the real N. Write whole 64-lane chunks while
        // they fit and a partial chunk on the tail — never past the buffer.
        const int left0 = N - row0;
        const int left1 = left0 - 64;
        const int left2 = left1 - 64;
        const int left3 = left2 - 64;

        const int5 o0 = {row0, 0, 0, 0, 0};
        const int5 o1 = {row0 + 64, 0, 0, 0, 0};
        const int5 o2 = {row0 + 128, 0, 0, 0, 0};
        const int5 o3 = {row0 + 192, 0, 0, 0, 0};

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
