// fp8_epilogue_f32_gaudi2.c — h1403: the MME bf16 C plane -> f32 dst scaled
// epilogue:
//
//   dst[n, m] = C[n, m] * ((w_scale[n] * row_mult[n]) * x_scale)
//
//   C        : {N, M} bf16   the MME fp8_143_c_bf16 C plane, N (output
//                            channels) contiguous, M = tokens (the ggml
//                            [N, n_tok] layout)
//   w_scale  : {N} or {1} f32  weight scale (per-output-channel or scalar)
//   row_mult : {N} f32       rule-A row factor (1.0 or 2.0)
//   x_scale  : {1} f32       activation scale (or 1.0 when none)
//   dst      : {N, M} f32    the ggml f32 MUL_MAT output
//
// Work item: one 128-channel block x one 32-token block (index space flattened
// to nb * ntb with the channel block fastest, so consecutive items stream the
// C and dst planes in address order). The three scale vectors load ONCE per
// work item and combine into s_lo / s_hi; the token loop is unrolled by 4 so
// four 128-lane bf16 loads are in flight before the converts and stores. That
// is the h1402 epilogue falsifier's fix: the per-channel scale is no longer
// re-read per token, and each element costs one multiply.
//
// The 128-lane bf16 load is linear (h1402 probe, card bit-exact): convert with
// SW_LINEAR gives .v1 = lanes 0..63, .v2 = lanes 64..127. Lanes past N on the
// last channel block and tokens past M on the last block read the descriptor
// pad value 0 and are never stored past dims[0]/dims[1]. Multiply order is
// (w_scale * row_mult) * x_scale hoisted, then C * s -- the sim twin's host
// reference reproduces it bit-for-bit.

#include "sync_gaudi2.h"

#define FP8_EPI_CHBLOCK 128
#define FP8_EPI_TBLOCK  32

#define FP8_EPI_STORE_TOKEN(m, c)                                                       \
    do                                                                                  \
    {                                                                                   \
        v_f32_st_tnsr((int5) { n0, (m), 0, 0, 0 }, dst, v_f32_mul_b((c).v1, s_lo));     \
        v_f32_st_tnsr((int5) { n0 + 64, (m), 0, 0, 0 }, dst, v_f32_mul_b((c).v2, s_hi)); \
    } while (0)

void main(tensor src, tensor w_scale, tensor row_mult, tensor x_scale, tensor dst,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int N  = get_dim_size(src, 0);
    const int M  = get_dim_size(src, 1);
    const int wd = get_dim_size(w_scale, 0);
    const int nb  = (N + FP8_EPI_CHBLOCK - 1) / FP8_EPI_CHBLOCK;

    const int5    z  = { 0, 0, 0, 0, 0 };
    const float64 xs = v_f32_ld_g(gen_addr(z, x_scale));

    for (int e = start[0]; e < end[0]; ++e)
    {
        const int b  = e % nb;
        const int tb = e / nb;
        const int n0 = b * FP8_EPI_CHBLOCK;
        const int m0 = tb * FP8_EPI_TBLOCK;
        const int m1 = (m0 + FP8_EPI_TBLOCK < M) ? (m0 + FP8_EPI_TBLOCK) : M;

        float64 ws_lo;
        float64 ws_hi;
        if (wd == 1)
        {
            const float64 ws = v_f32_ld_g(gen_addr(z, w_scale));
            ws_lo            = ws;
            ws_hi            = ws;
        }
        else
        {
            ws_lo = v_f32_ld_tnsr_b((int5) { n0, 0, 0, 0, 0 }, w_scale);
            ws_hi = v_f32_ld_tnsr_b((int5) { n0 + 64, 0, 0, 0, 0 }, w_scale);
        }
        const float64 rm_lo = v_f32_ld_tnsr_b((int5) { n0, 0, 0, 0, 0 }, row_mult);
        const float64 rm_hi = v_f32_ld_tnsr_b((int5) { n0 + 64, 0, 0, 0, 0 }, row_mult);
        // hoisted per-channel combined scale: (w_scale * row_mult) * x_scale
        const float64 s_lo = v_f32_mul_b(v_f32_mul_b(ws_lo, rm_lo), xs);
        const float64 s_hi = v_f32_mul_b(v_f32_mul_b(ws_hi, rm_hi), xs);

        int m = m0;
        for (; m + 3 < m1; m += 4)
        {
            const bfloat128 b0 = v_bf16_ld_tnsr_b((int5) { n0, m, 0, 0, 0 }, src);
            const bfloat128 b1 = v_bf16_ld_tnsr_b((int5) { n0, m + 1, 0, 0, 0 }, src);
            const bfloat128 b2 = v_bf16_ld_tnsr_b((int5) { n0, m + 2, 0, 0, 0 }, src);
            const bfloat128 b3 = v_bf16_ld_tnsr_b((int5) { n0, m + 3, 0, 0, 0 }, src);
            {
                const float128 c0 = convert_bfloat128_to_float128(b0, SW_LINEAR);
                FP8_EPI_STORE_TOKEN(m, c0);
            }
            {
                const float128 c1 = convert_bfloat128_to_float128(b1, SW_LINEAR);
                FP8_EPI_STORE_TOKEN(m + 1, c1);
            }
            {
                const float128 c2 = convert_bfloat128_to_float128(b2, SW_LINEAR);
                FP8_EPI_STORE_TOKEN(m + 2, c2);
            }
            {
                const float128 c3 = convert_bfloat128_to_float128(b3, SW_LINEAR);
                FP8_EPI_STORE_TOKEN(m + 3, c3);
            }
        }
        for (; m < m1; ++m)
        {
            const float128 c0 =
                convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5) { n0, m, 0, 0, 0 }, src), SW_LINEAR);
            FP8_EPI_STORE_TOKEN(m, c0);
        }
    }
}
