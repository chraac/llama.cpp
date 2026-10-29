// gemv_q8_0_lanes_gaudi2.c — GEMV, Q8_0 weights, integer dot (K8a).
//
// dst[row, c] = sum_k x_q[k, c] * d_x[k/32, c] * w_q[row, k] * d_w[row, k/32]
//
//   x_q : {K, n}        int8 quantized activation (symmetric, |q| <= 63)
//   x_d : {K/32, n}     f32 activation scale per 32-block, per column
//   w_q : {N, K}        int8 weights, N-FASTEST and row-INTERLEAVED (see below)
//   w_d : {N, K/32}     fp16 weight scale per (row, 32-block)
//   out : {N, n}        f32
//
// n is the batch/token axis (K16): n = 1 is the decode GEMV, n > 1 prefill.
// It is index-space dim1, so one launch covers every column (the 1Cat
// `control_gemv_f32` structure: row kernel + an outer token loop). The weight
// planes are shared across columns; only the activation and output addresses
// move. Columns run sequentially inside a work item, so the weight block is
// re-read per column — the kernel is instruction-bound (h4-oracle-notes §12),
// not weight-bandwidth-bound, so a token-tiled form would only trade
// registers for traffic that is not the limiter.
//
// Why lanes = rows: the int8 MAC covers 256 lanes per instruction, and with
// rows in the lanes K becomes a software loop, so the per-block scale is a
// lane-wise multiply with no horizontal reduce. With lanes over K the same
// instruction reaches only 16 rows and needs a 16->1 reduce per block, which is
// break-even with f32 (measured reasoning in h4-oracle-notes §11).
//
// Repack: the x2 integer MAC deinterleaves its operands four ways -- lane L
// takes input position p = 4*(L&63) + 2*((L>>7)&1) + ((L>>6)&1), measured with
// the sim probe kernels/x2_probe_gaudi2.c (kernels/tests/x2_probe_test.cpp:
// a[4q+t] -> lane q + 64*t). The single-operand `mac.i8` map is a different
// one (lane = 128*(p&1) + (p>>1), measured with `gaudi-bringup imac_probe`), so
// the repack moved when the kernel did. Storing row r at input position
// 4*(r&63) + 2*((r>>7)&1) + ((r>>6)&1) puts row r back in lane r, so the
// accumulator comes out in natural row order and one contiguous 256-lane store
// writes it. The repack is a permutation, not a copy with padding.
//
// Accumulator: `v_i8_mac_x2_b(a, b, c, d, acc)` takes TWO operand pairs and
// accumulates in int32, one product from each pair per lane (sim-measured:
// a lane sums a[p]*b[p] + c[p]*d[p] at the same position p). That is what makes
// the kernel cheap -- a whole 32-element block chains exactly
// (32 * 127 * 63 = 256032 << INT32_MAX), so it costs ONE
// `convert_int256_to_float256` per block instead of the eight int16 widenings
// the single-operand `mac.i8` form needed (~80 of ~220 instructions per
// 32-block). The two pairs are the same 256-row window at two consecutive k,
// so the activation needs no duplication: two broadcast scalar loads.
//
// The older int16 form chained four products before widening (4 * 127 * 63 =
// 32004 <= INT16_MAX); Q4_0 and MXFP4 still use it, so the activation
// quantizer must stay symmetric (no -128): 2 * 16384 overflows an int16 lane.
//
// Index space: dim0 = ceil(NP/256) row blocks, dim1 = n columns, NP = the
// padded row count the repack materialised (the kernel always processes whole
// 256-row blocks; rows [N, NP) read zero weights). The *real* row count comes
// from the output descriptor, and the last block's stores are predicated on
// it, so a tail never writes past the caller's buffer.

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

        // Remaining real rows in this block (constant over columns): the
        // repack pads to a 256 multiple, so only the last block has a tail.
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

                // per-row weight scale for this block (two 128-lane f16 loads)
                const int5 sd0 = {row0, b, 0, 0, 0};
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

                // fold this column's activation block scale in once (scalar
                // broadcast); per column, so unlike the weight scales it is
                // inside the column loop
                const int5    xb = {b, c, 0, 0, 0};
                const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));

                int256 ia = {0, 0, 0, 0};

                // K2 (measured, h4-notes §25.1): four j steps per group instead
                // of one. Rolled, tpc-clang overlaps nothing across iterations
                // and spends ~5 of 17 words per j on load->MAC latency fill.
                // The factor is 4, not the 16 that Q4_0/MXFP4 use: one Q8_0 j
                // step carries four live vectors (two payload loads + two
                // broadcasts) against their three, so 16-way spills (336 words
                // per block, 83 nop) and *regresses* to 359 us. Swept on the card
                // at m=4096/n=1/k=14336 (GGML_GAUDI_Q8_KERNEL probe):
                //   1x 328.8 | 2x 294.3 | 4x 284.3 | 8x 284.9 | 16x 359.4 us
                // 4 and 8 tie; 4 is fewer instructions, so it ships. Emission
                // goes 272 -> 148 words per 32-element block. This kernel is
                // the split-1 path, i.e. decode: prefill loads
                // `gemv_q8_0_lanes_splitk4` instead (K22), which has its own
                // loop and was *not* re-shaped here.
#define Q8_0_J_STEP(jj)                                                       \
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
                    Q8_0_J_STEP(j + 0)
                    Q8_0_J_STEP(j + 1)
                    Q8_0_J_STEP(j + 2)
                    Q8_0_J_STEP(j + 3)
                }
#undef Q8_0_J_STEP

                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);
                acc0 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs, acc0);
                acc1 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs, acc1);
                acc2 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs, acc2);
                acc3 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs, acc3);
            }

            // Tail predicate: the repack pads rows up to a 256 multiple, so the
            // last block can run past the real N. Write whole 64-lane chunks
            // while they fit and a partial chunk on the tail — never past the
            // buffer.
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
