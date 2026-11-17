// rms_norm_scale_f32_gaudi2.c — RMS norm with the per-channel scale fused into
// its epilogue, f32 (h456 rung A, the norm->matmul dependent chain).
//
//   out[row, k] = (x[row, k] * rsqrt(mean(x[row, :]^2) + eps)) * w[k]
//
//   x   : {K, rows} f32, rows = ne1*ne2*ne3 flattened (contiguous)
//   w   : {K}       f32, the static per-channel scale (rank-1, broadcast over
//                   rows — the model-norm weight the shipped D7 MUL reads)
//   eps : {1}       f32 (a launcher-cached scalar; the op stores it in
//                   op_params, and kernels only see tensors)
//   out : {K, rows} f32
//
// This is `rms_norm_f32_gaudi2.c` plus one per-channel load and one multiply in
// the epilogue. The activation row is 5120 f32 = 20 KiB, far past the 40-VRF
// (10 KiB) file, so the body keeps the shipped shape: one work point per row,
// an 80-chunk (K/64) 64-lane sum of squares, one whole-64-lane cross-lane
// reduce, lane-0 broadcast, then a second walk of the row that normalises and
// scales and stores. Nothing is held across the two walks except `scale`.
//
// Exactness against the shipped two-launch chain (RMS_NORM then the D7
// broadcast MUL): every intermediate is an f32 vector in a register, the sum
// order is the shipped body's (chunks of 64 in increasing k, `v_f32_mac_b`),
// the same `v_f32_reduce_add` + `v_f32_shuffle_b(red, 0x80, ...)` broadcast,
// the same `sum * (1/K) + eps` and `v_rsqrt_f32`, and the final multiply is
// `f32(f32(x*scale) * w)` — the same roundings the two launches make through
// the norm's f32 output buffer. The MUL operand order (norm, w) is preserved.
//
// Why the scale is a load and not a second reduce: the census is decisive that
// every one of the 145 triples scales by an independent static f32 {K} weight
// (20,480 B) and none by the norm's own output, so the fused body has one input
// plane to read, not a data-dependent second operand.
//
// Tails / in-place are as in the shipped body: whole 64-lane loads past K pad
// with 0 (adds nothing to the sum and reads only 0 for the scale's tail, which
// is never stored), and only the final store is predicated so a row's tail
// never spills into the next row. In-place (`ggml_rms_norm_inplace`) stays safe:
// a row is fully read into the accumulator before any store to that row, and
// each stored chunk is computed from the load of the same chunk first.
//
// Its own ELF and its own register allocation: a body added to the shipped
// rms_norm file would re-emit that kernel's allocation (memory
// gaudi-tpc-kernel-one-allocation).

#include "sync_gaudi2.h"

void main(tensor x, tensor w, tensor eps_t, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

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
        // rsqrt is the compiler's LUT-based `v_rsqrt_f32`. CALC_FP_SPECIAL is
        // NOT usable here: it consumes FCLASS masks and only patches
        // special-value lanes (measured: the sim's outputs were x*mean).
        const float64 mean  = v_f32_add_b(v_f32_mul_b(sum, 1.0f / (float) K), eps);
        const float64 scale = v_rsqrt_f32(mean);

        for (int k = 0; k < K; k += 64)
        {
            const int5    p  = {k, row, 0, 0, 0};
            const int5    pw = {k, 0, 0, 0, 0};   // rank-1 weight: row 0 every work point
            const float64 y  = v_f32_mul_b(v_f32_mul_b(v_f32_ld_tnsr_b(p, x), scale),
                                           v_f32_ld_tnsr_b(pw, w));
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

}
