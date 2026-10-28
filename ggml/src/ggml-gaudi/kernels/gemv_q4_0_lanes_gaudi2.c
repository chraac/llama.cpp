// gemv_q4_0_lanes_gaudi2.c — GEMV, Q4_0 weights, integer dot (N2 / D1).
//
// dst[row, c] = sum_k x_q[k, c] * d_x[k/32, c] * (q_w[row,k] - 8) * d_w[row, k/32]
//
//   x_q : {K, n}        int8 quantized activation (symmetric, |q| <= 63)
//   x_d : {K/32, n}     f32 activation scale per 32-block, per column
//   w_q : {K/2, N}      packed qs bytes, N-FASTEST and row-INTERLEAVED
//   w_d : {N, K/32}     fp16 weight scale per (row, 32-block)
//   out : {N, n}        f32
//
// n is the batch/token axis (K16), index-space dim1: n = 1 is decode, n > 1
// prefill, and one launch covers every column. The weight planes are shared
// across columns; only the activation and output addresses move.
//
// Same machinery as the Q8_0 kernel: rows live in the 256 MAC lanes, K is the
// software loop, `mac.i8` deinterleaves its operands (lane L takes position
// 2L / 2(L-128)+1), so the host repack stores row r at that position and the
// accumulator comes out in natural row order. w_d is NOT interleaved.
//
// The one layout trap: ggml's block_q4_0 qs[j] carries element j in the LOW
// nibble and element j+16 in the HIGH nibble (dequantize_row_q4_0 order), so
// the two weights in one byte are 16 apart, NOT adjacent. The repack copies
// the byte verbatim, and here the low nibble therefore pairs with
// x_q[k0+j] while the high nibble pairs with x_q[k0+j+16].
//
// Accumulator: Q4_0 weights are in [-8, 7] and the activation quantizer emits
// 7-bit values, so a whole 32-element block chains in one int16 pair:
// 32 * 8 * 63 = 16128 <= INT16_MAX. One widen per block (Q8_0 needs eight).
// The nibble unpack costs and/shift/and/sub per loaded byte; if it turns out
// to be shorter with a zero-point MAC, that is a perf follow-up, not a
// correctness one.
//
// Index space: dim0 = NP/256 row blocks, dim1 = n columns (the repack pads
// rows to 256). The real row count comes from the output descriptor and the
// tail store is predicated on it, so the last block never writes past the
// caller's buffer.

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);    // padded rows (repack multiple of 256)
    const int N  = get_dim_size(output, 0); // real rows to write
    const int B  = get_dim_size(w_d, 1);    // dim1 = 32-element scale blocks

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * 256;

        // Remaining real rows in this block (constant over columns).
        const int left0 = N - row0;
        const int left1 = left0 - 64;
        const int left2 = left1 - 64;
        const int left3 = left2 - 64;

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

                // per-row weight scale for this block (two 128-lane f16 loads)
                const int5 sd0 = {row0, b, 0, 0, 0};
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

                // fold this column's activation block scale in once
                const int5    xb = {b, c, 0, 0, 0};
                const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));

                short128_pair_t ia = {0};

                for (int j = 0; j < 16; ++j)
                {
                    // flat 1-D byte address: m*NP + row0, one byte per row
                    const int5   wp = {(m0 + j) * NP + row0, 0, 0, 0, 0};
                    const char256 packed = v_i8_ld_tnsr_b(wp, w_q);  // 256 rows at byte m0+j

                    // low nibble = element k0+j, high nibble = element k0+j+16.
                    // Mask AFTER the shift so an arithmetic shift is harmless.
                    const char256 wlo = v_i8_sub_b(v_i8_and_b(packed, 0x0F), 8);
                    const char256 whi = v_i8_sub_b(v_i8_and_b(v_i8_shr_b(packed, 4), 0x0F), 8);

                    const int5    xlo = {k0 + j, c, 0, 0, 0};
                    const int5    xhi = {k0 + j + 16, c, 0, 0, 0};
                    const char256 xl  = v_i8_ld_g(gen_addr(xlo, x_q));  // broadcast q_x[k0+j]
                    const char256 xh  = v_i8_ld_g(gen_addr(xhi, x_q));  // broadcast q_x[k0+j+16]

                    ia = v_i8_mac_acc16_b(xl, wlo, ia);
                    ia = v_i8_mac_acc16_b(xh, whi, ia);
                }

                const float128 lo = convert_short128_to_float128(ia.v1, SW_LINEAR);
                const float128 hi = convert_short128_to_float128(ia.v2, SW_LINEAR);

                // row scale x activation scale, once per 32-element block
                acc0 = v_f32_mac_b(v_f32_mul_b(lo.v1, wl.v1), xs, acc0);
                acc1 = v_f32_mac_b(v_f32_mul_b(lo.v2, wl.v2), xs, acc1);
                acc2 = v_f32_mac_b(v_f32_mul_b(hi.v1, wh.v1), xs, acc2);
                acc3 = v_f32_mac_b(v_f32_mul_b(hi.v2, wh.v2), xs, acc3);
            }

            // Tail predicate: the repack pads rows to a 256 multiple, so the last
            // block can run past the real N. Whole 64-lane chunks while they fit,
            // a partial chunk on the tail — never past the buffer.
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

    sync_publish(word);  // S11: announce this partition
}
