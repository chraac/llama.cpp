// gemv_bf16a_r8_gaudi2.c — h1422: the shipped gemv_bf16a body at EIGHT output
// rows per work item, branch-free on a full item.
//
// dst[row] = sum_k x[k] * w[k, row]
//   x : {K, 1} bf16 activation
//   w : {K, N} bf16 weights, FCD-first
//   o : {N, 1} f32 output
//
// Same operand contract and numerics as gemv_bf16a_gaudi2.c (128-lane
// v_bf16_ld_tnsr_b / v_bf16_mac_acc32_b on float128 accumulators, SW-linear
// reduce). One item covers rows [8*item, 8*item + 7]; each 128-k step loads
// the activation ONCE and shares it across all eight rows:
//
//   baseline per row per step : 1 act load + 1 weight load + 1 MAC (2 loads)
//   this body per 8 rows      : 1 act load + 8 weight loads + 8 MACs (9 loads)
//
// i.e. 1.125 loads per row per step against 2 (16 x 1.125 = 18 loads per row at
// K = 2048 against 32). The eight rows are independent accumulator chains.
//
// INDEX SPACE: ceil(N / 8) items. The baseline reads its index-space extent
// from get_index_space_size() (its extent IS N rows); this body cannot, so N
// is read from the output descriptor's dim 0 -- get_dim_size(output, 0), the
// store's own bound (same get_dim_size form the baseline uses for K; weight
// dim 1 agrees while the index space is divided by 8).
//
// HOT LOOP: a full item (row0 + 8 <= N -- every item except possibly the last)
// runs the K loop with NO per-row guards: one activation load, eight weight
// loads, eight MACs per 128-k step, then eight unguarded stores. Only a
// partial tail item (row0 < N < row0 + 8) takes the guarded loop, which skips
// rows past N on both the weight load and the store (no out-of-range store).
//
// Tail when K % 128 != 0: OOB lanes clamp to the descriptor pad value (0) on
// load, so the last iteration contributes 0 * 0 (as the shipped body).
//
// Probe body: lives under kernels/tests/, own ELF, loaded by name.

#include "sync_gaudi2.h"

void main(tensor activation, tensor weight, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K = get_dim_size(weight, 0);
    const int N = get_dim_size(output, 0);
    const int R = 8;

    for (int item = start[0]; item < end[0]; ++item)
    {
        const int row0 = item * R;

        if (row0 + R <= N)
        {
            // full item: branch-free k loop, all eight rows unguarded
            float128 acc0 = {0};
            float128 acc1 = {0};
            float128 acc2 = {0};
            float128 acc3 = {0};
            float128 acc4 = {0};
            float128 acc5 = {0};
            float128 acc6 = {0};
            float128 acc7 = {0};

            for (int k = 0; k < K; k += 128)
            {
                const int5 ac = {k, 0, 0, 0, 0};
                const bfloat128 a = v_bf16_ld_tnsr_b(ac, activation);

                const int5 wc0 = {k, row0, 0, 0, 0};
                const bfloat128 w0 = v_bf16_ld_tnsr_b(wc0, weight);
                acc0 = v_bf16_mac_acc32_b(a, w0, acc0);

                const int5 wc1 = {k, row0 + 1, 0, 0, 0};
                const bfloat128 w1 = v_bf16_ld_tnsr_b(wc1, weight);
                acc1 = v_bf16_mac_acc32_b(a, w1, acc1);

                const int5 wc2 = {k, row0 + 2, 0, 0, 0};
                const bfloat128 w2 = v_bf16_ld_tnsr_b(wc2, weight);
                acc2 = v_bf16_mac_acc32_b(a, w2, acc2);

                const int5 wc3 = {k, row0 + 3, 0, 0, 0};
                const bfloat128 w3 = v_bf16_ld_tnsr_b(wc3, weight);
                acc3 = v_bf16_mac_acc32_b(a, w3, acc3);

                const int5 wc4 = {k, row0 + 4, 0, 0, 0};
                const bfloat128 w4 = v_bf16_ld_tnsr_b(wc4, weight);
                acc4 = v_bf16_mac_acc32_b(a, w4, acc4);

                const int5 wc5 = {k, row0 + 5, 0, 0, 0};
                const bfloat128 w5 = v_bf16_ld_tnsr_b(wc5, weight);
                acc5 = v_bf16_mac_acc32_b(a, w5, acc5);

                const int5 wc6 = {k, row0 + 6, 0, 0, 0};
                const bfloat128 w6 = v_bf16_ld_tnsr_b(wc6, weight);
                acc6 = v_bf16_mac_acc32_b(a, w6, acc6);

                const int5 wc7 = {k, row0 + 7, 0, 0, 0};
                const bfloat128 w7 = v_bf16_ld_tnsr_b(wc7, weight);
                acc7 = v_bf16_mac_acc32_b(a, w7, acc7);
            }

            // 128 f32 lanes -> 64, then the one cross-lane reduce per row
            const int5 oc0 = {row0, 0, 0, 0, 0};
            v_f32_st_tnsr_partial(oc0, output,
                                  v_f32_reduce_add(v_f32_add_b(acc0.v1, acc0.v2)), 0, 0);
            const int5 oc1 = {row0 + 1, 0, 0, 0, 0};
            v_f32_st_tnsr_partial(oc1, output,
                                  v_f32_reduce_add(v_f32_add_b(acc1.v1, acc1.v2)), 0, 0);
            const int5 oc2 = {row0 + 2, 0, 0, 0, 0};
            v_f32_st_tnsr_partial(oc2, output,
                                  v_f32_reduce_add(v_f32_add_b(acc2.v1, acc2.v2)), 0, 0);
            const int5 oc3 = {row0 + 3, 0, 0, 0, 0};
            v_f32_st_tnsr_partial(oc3, output,
                                  v_f32_reduce_add(v_f32_add_b(acc3.v1, acc3.v2)), 0, 0);
            const int5 oc4 = {row0 + 4, 0, 0, 0, 0};
            v_f32_st_tnsr_partial(oc4, output,
                                  v_f32_reduce_add(v_f32_add_b(acc4.v1, acc4.v2)), 0, 0);
            const int5 oc5 = {row0 + 5, 0, 0, 0, 0};
            v_f32_st_tnsr_partial(oc5, output,
                                  v_f32_reduce_add(v_f32_add_b(acc5.v1, acc5.v2)), 0, 0);
            const int5 oc6 = {row0 + 6, 0, 0, 0, 0};
            v_f32_st_tnsr_partial(oc6, output,
                                  v_f32_reduce_add(v_f32_add_b(acc6.v1, acc6.v2)), 0, 0);
            const int5 oc7 = {row0 + 7, 0, 0, 0, 0};
            v_f32_st_tnsr_partial(oc7, output,
                                  v_f32_reduce_add(v_f32_add_b(acc7.v1, acc7.v2)), 0, 0);
        }
        else
        {
            // partial tail item: per-row guards on load and store
            float128 acc0 = {0};
            float128 acc1 = {0};
            float128 acc2 = {0};
            float128 acc3 = {0};
            float128 acc4 = {0};
            float128 acc5 = {0};
            float128 acc6 = {0};
            float128 acc7 = {0};

            for (int k = 0; k < K; k += 128)
            {
                const int5 ac = {k, 0, 0, 0, 0};
                const bfloat128 a = v_bf16_ld_tnsr_b(ac, activation);

                if (row0 < N)
                {
                    const int5 wc0 = {k, row0, 0, 0, 0};
                    const bfloat128 w0 = v_bf16_ld_tnsr_b(wc0, weight);
                    acc0 = v_bf16_mac_acc32_b(a, w0, acc0);
                }
                if (row0 + 1 < N)
                {
                    const int5 wc1 = {k, row0 + 1, 0, 0, 0};
                    const bfloat128 w1 = v_bf16_ld_tnsr_b(wc1, weight);
                    acc1 = v_bf16_mac_acc32_b(a, w1, acc1);
                }
                if (row0 + 2 < N)
                {
                    const int5 wc2 = {k, row0 + 2, 0, 0, 0};
                    const bfloat128 w2 = v_bf16_ld_tnsr_b(wc2, weight);
                    acc2 = v_bf16_mac_acc32_b(a, w2, acc2);
                }
                if (row0 + 3 < N)
                {
                    const int5 wc3 = {k, row0 + 3, 0, 0, 0};
                    const bfloat128 w3 = v_bf16_ld_tnsr_b(wc3, weight);
                    acc3 = v_bf16_mac_acc32_b(a, w3, acc3);
                }
                if (row0 + 4 < N)
                {
                    const int5 wc4 = {k, row0 + 4, 0, 0, 0};
                    const bfloat128 w4 = v_bf16_ld_tnsr_b(wc4, weight);
                    acc4 = v_bf16_mac_acc32_b(a, w4, acc4);
                }
                if (row0 + 5 < N)
                {
                    const int5 wc5 = {k, row0 + 5, 0, 0, 0};
                    const bfloat128 w5 = v_bf16_ld_tnsr_b(wc5, weight);
                    acc5 = v_bf16_mac_acc32_b(a, w5, acc5);
                }
                if (row0 + 6 < N)
                {
                    const int5 wc6 = {k, row0 + 6, 0, 0, 0};
                    const bfloat128 w6 = v_bf16_ld_tnsr_b(wc6, weight);
                    acc6 = v_bf16_mac_acc32_b(a, w6, acc6);
                }
                if (row0 + 7 < N)
                {
                    const int5 wc7 = {k, row0 + 7, 0, 0, 0};
                    const bfloat128 w7 = v_bf16_ld_tnsr_b(wc7, weight);
                    acc7 = v_bf16_mac_acc32_b(a, w7, acc7);
                }
            }

            if (row0 < N)
            {
                const int5 oc0 = {row0, 0, 0, 0, 0};
                v_f32_st_tnsr_partial(oc0, output,
                                      v_f32_reduce_add(v_f32_add_b(acc0.v1, acc0.v2)), 0, 0);
            }
            if (row0 + 1 < N)
            {
                const int5 oc1 = {row0 + 1, 0, 0, 0, 0};
                v_f32_st_tnsr_partial(oc1, output,
                                      v_f32_reduce_add(v_f32_add_b(acc1.v1, acc1.v2)), 0, 0);
            }
            if (row0 + 2 < N)
            {
                const int5 oc2 = {row0 + 2, 0, 0, 0, 0};
                v_f32_st_tnsr_partial(oc2, output,
                                      v_f32_reduce_add(v_f32_add_b(acc2.v1, acc2.v2)), 0, 0);
            }
            if (row0 + 3 < N)
            {
                const int5 oc3 = {row0 + 3, 0, 0, 0, 0};
                v_f32_st_tnsr_partial(oc3, output,
                                      v_f32_reduce_add(v_f32_add_b(acc3.v1, acc3.v2)), 0, 0);
            }
            if (row0 + 4 < N)
            {
                const int5 oc4 = {row0 + 4, 0, 0, 0, 0};
                v_f32_st_tnsr_partial(oc4, output,
                                      v_f32_reduce_add(v_f32_add_b(acc4.v1, acc4.v2)), 0, 0);
            }
            if (row0 + 5 < N)
            {
                const int5 oc5 = {row0 + 5, 0, 0, 0, 0};
                v_f32_st_tnsr_partial(oc5, output,
                                      v_f32_reduce_add(v_f32_add_b(acc5.v1, acc5.v2)), 0, 0);
            }
            if (row0 + 6 < N)
            {
                const int5 oc6 = {row0 + 6, 0, 0, 0, 0};
                v_f32_st_tnsr_partial(oc6, output,
                                      v_f32_reduce_add(v_f32_add_b(acc6.v1, acc6.v2)), 0, 0);
            }
            if (row0 + 7 < N)
            {
                const int5 oc7 = {row0 + 7, 0, 0, 0, 0};
                v_f32_st_tnsr_partial(oc7, output,
                                      v_f32_reduce_add(v_f32_add_b(acc7.v1, acc7.v2)), 0, 0);
            }
        }
    }

}
