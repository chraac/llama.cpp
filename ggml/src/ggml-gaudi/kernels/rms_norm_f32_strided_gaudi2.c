// rms_norm_f32_strided_gaudi2.c — RMS norm, f32, 2-axis strided view (h192).
//
// dst[h, t, :] = x[h, t, :] * rsqrt(mean(x[h, t, :]^2) + eps)
//
//   x   : {K, ne1, ne2} f32, explicit element strides {1, nb1/4, nb2/4}
//         (the delta q/k conv views pad dim2; the full-attn Q view pads dim1)
//   eps : {1} f32 (the same launcher-cached scalar the dense body takes)
//   out : {K, ne1, ne2} f32, dense
//
// Same arithmetic as `rms_norm_f32_gaudi2.c` (the shipped one-axis body): a
// 64-lane sum of squares over K, one cross-lane reduce, broadcast lane 0, then
// scale the row. The only difference is the index space: dim0 = ne1 (heads),
// dim1 = ne2 (tokens), so the work point's coordinate is {k, h, t} and the
// tensor unit walks dim1/dim2 through the descriptor's explicit strides. The
// launcher still partitions ONLY dim0; dim1 arrives whole in offset/size.
//
// The dense one-axis body is deliberately NOT modified: contiguous inputs keep
// the shipped ELF and its dispatch bytes (h192's pre-card gate).
//
// Tails / in-place are as in the dense body: whole 64-lane loads past K pad with
// 0 (adds nothing), only the final store is predicated, and a row is fully read
// before any store to it happens. `ggml_rms_norm_inplace` on a strided view is
// rejected by the op gate (op==a is not contiguous).

#include "sync_gaudi2.h"

void main(tensor x, tensor eps_t, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K = get_dim_size(x, 0);

    const int5    ez  = {0, 0, 0, 0, 0};
    const float64 eps = v_f32_ld_g(gen_addr(ez, eps_t));

    for (int h = start[0]; h < end[0]; ++h)
    {
        for (int t = start[1]; t < end[1]; ++t)
        {
            float64 acc = 0.0f;
            for (int k = 0; k < K; k += 64)
            {
                const int5    p = {k, h, t, 0, 0};
                const float64 v = v_f32_ld_tnsr_b(p, x);
                acc = v_f32_mac_b(v, v, acc);
            }

            // cross-lane sum, then broadcast lane 0 (0x80 = absolute gather)
            const float64 red = v_f32_reduce_add(acc);
            const float64 sum = v_f32_shuffle_b(red, (uchar256) 0x80, 0, red);

            // mean = sum/K + eps; scale = 1/sqrt(mean)
            //
            // rsqrt is the compiler's LUT-based `v_rsqrt_f32`; CALC_FP_SPECIAL
            // is not usable here (see the dense body's note).
            const float64 mean  = v_f32_add_b(v_f32_mul_b(sum, 1.0f / (float) K), eps);
            const float64 scale = v_rsqrt_f32(mean);

            for (int k = 0; k < K; k += 64)
            {
                const int5    p = {k, h, t, 0, 0};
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
    }

}
