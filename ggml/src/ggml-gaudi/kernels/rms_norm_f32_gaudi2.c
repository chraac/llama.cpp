// rms_norm_f32_gaudi2.c — RMS norm, f32 (catalogue D7).
//
// dst[row, :] = x[row, :] * rsqrt(mean(x[row, :]^2) + eps)
//
//   x     : {K, rows} f32, rows = ne1*ne2*ne3 flattened (contiguous)
//   eps   : {1}       f32 (a launcher-cached scalar; the op stores it in
//                     op_params, and kernels only see tensors)
//   out   : {K, rows} f32
//
// Index space: dim0 = rows, one work point per row. Per row: a 64-lane sum of
// squares over K (the k loop), one cross-lane reduce, then scale the row.
//
// Two things this kernel needs that the GEMV kernels did not:
//   * `v_f32_reduce_add` is the LUT-based cross-lane reduce (lookup_1c/2c), so
//     the launcher must have programmed the func{32,64,128,256} bases — it does
//     on every launch from build_gaudi/kernels/tpc_func_lut.bin.
//   * broadcasting the reduced sum (lane 0) to all lanes is SHUFFLE with the
//     0x80 flag, `v_f32_shuffle_b(red, 0x80, 0, red)` — the same direction-byte
//     encoding MXFP4's LUT gather uses (1Cat's `broadcast_lane_zero` is 0x80).
//   * `rsqrt` is the special-function unit: `v_f32_calc_fp_special_b(.., SW_RSQRT, ..)`.
//
// Tails: the k loop always loads whole 64-lane vectors (a load past K pads with
// 0, which adds nothing to the sum); only the final store is predicated so a
// row's tail never spills into the next row.
//
// In-place (`ggml_rms_norm_inplace`) is safe: a row is fully read into the
// accumulator before any store to that row happens, and each store chunk is
// computed from the load of the same chunk before it is written.

#include "sync_gaudi2.h"

void main(tensor x, tensor eps_t, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K = get_dim_size(x, 0);

    const int5    ez  = {0, 0, 0, 0, 0};
    const float64 eps = v_f32_ld_g(gen_addr(ez, eps_t));

    for (int row = start[0]; row < end[0]; ++row)
    {
        float64 acc = 0.0f;
        for (int k = 0; k < K; k += 64)
        {
            const int5    p = {k, row, 0, 0, 0};
            const float64 v = v_f32_ld_tnsr_b(p, x);
            acc = v_f32_mac_b(v, v, acc);
        }

        // cross-lane sum, then broadcast lane 0 (0x80 = absolute gather)
        const float64 red = v_f32_reduce_add(acc);
        const float64 sum = v_f32_shuffle_b(red, (uchar256) 0x80, 0, red);

        // mean = sum/K + eps; scale = 1/sqrt(mean)
        //
        // rsqrt is the compiler's LUT-based `v_rsqrt_f32` (the reduction's
        // lookup_1c/2c tables are loaded on every launch anyway). CALC_FP_
        // SPECIAL is NOT usable here: it consumes FCLASS masks and only
        // patches special-value lanes — for normal operands it returns income
        // (measured: the sim's outputs were x*mean, not x/sqrt(mean)).
        const float64 mean  = v_f32_add_b(v_f32_mul_b(sum, 1.0f / (float) K), eps);
        const float64 scale = v_rsqrt_f32(mean);

        for (int k = 0; k < K; k += 64)
        {
            const int5    p = {k, row, 0, 0, 0};
            const float64 y = v_f32_mul_b(v_f32_ld_tnsr_b(p, x), scale);
            const int     left = K - k;
            if (left >= 64)
            {
                v_f32_st_tnsr(p, out, y);
            }
            else
            {
                v_f32_st_tnsr_partial(p, out, y, left - 1, 0);
            }
        }
    }

    sync_publish(word);  // S11: announce this partition
}
