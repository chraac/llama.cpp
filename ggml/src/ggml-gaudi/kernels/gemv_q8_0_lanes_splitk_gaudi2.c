// gemv_q8_0_lanes_splitk4_gaudi2.c — Q8_0 GEMV, split-K (K22).
//
// Same math and same 4-way repack as gemv_q8_0_lanes, but a work item is
// (row block, k slice) instead of (row block): item i covers row block i/S and
// slice i%S, accumulating only its slice's 32-blocks and writing an f32
// PARTIAL into out[row, s, c]. A second launch (ggml_reduce_splitk) sums the S
// partials.
//
// Why: rows occupy the 256 MAC lanes, so one work item is 256 rows and a decode
// GEMV of N rows has only N/256 items -- 16 at N=4096, against 12-24 TPCs. The
// measured curve is a function of item count (16 items 311 GB/s, 64 -> 467,
// 256 -> 576, h4-notes §23.1) and split-K is the standard fix for the
// small-M/large-K shape. S=4 is where it saturates: 200.2 -> 132.1 us at
// K=14336/N=4096 with all 24 TPCs (§23.2); S=8/16 add items the TPCs cannot use.
//
//   x_q : {K, n}       int8 activation (7-bit, as gemv_q8_0_lanes)
//   x_d : {K/32, n}    f32 activation block scales
//   w_q : {K, NP}      packed weights, 4-way repack
//   w_d : {NP, K/32}   fp16 weight block scales
//   out : {N, S, n}    f32 partials, out[row, s, c]
//
// Index space: dim0 = (NP/256) * S, dim1 = n columns. The weights are still read
// exactly once in total (each item reads its own k slice), so the traffic and
// the achievable GB/s are unchanged -- only the parallelism is.

#include "sync_gaudi2.h"

#ifndef SPLITK_S
#define SPLITK_S 4
#endif

// K42 (h43 item 1): the K2 step-4 body, the same unroll the split-1 kernel
// got in K2 (gemv_q8_0_lanes_gaudi2.c). Rolled, tpc-clang overlaps nothing
// across iterations; four j steps per group give it the window. Factor 4 and
// not 16 for the same reason as there: a Q8_0 j step carries four live
// vectors, and 16-way spills. Compiles to the shipped bytes when unset.
#ifndef SPLITK_K2
#define SPLITK_K2 0
#endif

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);
    const int N  = get_dim_size(output, 0);  // real rows
    const int B  = get_dim_size(w_d, 1);     // 32-element scale blocks

    for (int it = start[0]; it < end[0]; ++it)
    {
        const int rb   = it / SPLITK_S;
        const int s    = it % SPLITK_S;
        const int row0 = rb * 256;

        const int left0 = N - row0;
        const int left1 = left0 - 64;
        const int left2 = left1 - 64;
        const int left3 = left2 - 64;

        // this slice's 32-block range: boundaries stay 32-aligned, so every
        // block scale is applied exactly once
        const int b0 = (s * B) / SPLITK_S;
        const int b1 = ((s + 1) * B) / SPLITK_S;

        for (int c = start[1]; c < end[1]; ++c)
        {
            float64 acc0 = 0.0f;
            float64 acc1 = 0.0f;
            float64 acc2 = 0.0f;
            float64 acc3 = 0.0f;

            for (int b = b0; b < b1; ++b)
            {
                const int k0 = b * 32;

                const int5 sd0 = {row0, b, 0, 0, 0};
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

                const int5    xb = {b, c, 0, 0, 0};
                const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));

                int256 ia = {0, 0, 0, 0};

#if SPLITK_K2
#define Q8_0_J_STEP(jj)                                                           {                                                                                 const int  j_ka = k0 + 2 * (jj);                                              const int  j_kb = j_ka + 1;                                                   const int5 j_xa = {j_ka, c, 0, 0, 0};                                         const int5 j_xc = {j_kb, c, 0, 0, 0};                                         const int5 j_wa = {j_ka * NP + row0, 0, 0, 0, 0};                             const int5 j_wc = {j_kb * NP + row0, 0, 0, 0, 0};                             const char256 j_xv0 = v_i8_ld_g(gen_addr(j_xa, x_q));                         const char256 j_wv0 = v_i8_ld_tnsr_b(j_wa, w_q);                              const char256 j_xv1 = v_i8_ld_g(gen_addr(j_xc, x_q));                         const char256 j_wv1 = v_i8_ld_tnsr_b(j_wc, w_q);                              ia = v_i8_mac_x2_b(j_xv0, j_wv0, j_xv1, j_wv1, ia);                       }
                for (int j = 0; j < 16; j += 4)
                {
                    Q8_0_J_STEP(j + 0)
                    Q8_0_J_STEP(j + 1)
                    Q8_0_J_STEP(j + 2)
                    Q8_0_J_STEP(j + 3)
                }
#undef Q8_0_J_STEP
#else
                for (int j = 0; j < 16; ++j)
                {
                    const int  ka = k0 + 2 * j;
                    const int  kb = ka + 1;
                    const int5 xa = {ka, c, 0, 0, 0};
                    const int5 xc = {kb, c, 0, 0, 0};
                    const int5 wa = {ka * NP + row0, 0, 0, 0, 0};
                    const int5 wc = {kb * NP + row0, 0, 0, 0, 0};
                    const char256 xv0 = v_i8_ld_g(gen_addr(xa, x_q));
                    const char256 wv0 = v_i8_ld_tnsr_b(wa, w_q);
                    const char256 xv1 = v_i8_ld_g(gen_addr(xc, x_q));
                    const char256 wv1 = v_i8_ld_tnsr_b(wc, w_q);
                    ia = v_i8_mac_x2_b(xv0, wv0, xv1, wv1, ia);
                }
#endif

                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);
                acc0 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs, acc0);
                acc1 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs, acc1);
                acc2 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs, acc2);
                acc3 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs, acc3);
            }

            // partials: (row, slice, column)
            const int5 o0 = {row0, s, c, 0, 0};
            const int5 o1 = {row0 + 64, s, c, 0, 0};
            const int5 o2 = {row0 + 128, s, c, 0, 0};
            const int5 o3 = {row0 + 192, s, c, 0, 0};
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

}
