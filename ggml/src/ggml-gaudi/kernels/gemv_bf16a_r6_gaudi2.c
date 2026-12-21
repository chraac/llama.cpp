// gemv_bf16a_r6_gaudi2.c — h1422: the shipped gemv_bf16a body at SIX output
// rows per work item, branch-free on a full item.
//
// dst[row] = sum_k x[k] * w[k, row]
//   x : {K, 1} bf16 activation
//   w : {K, N} bf16 weights, FCD-first
//   o : {N, 1} f32 output
//
// Same operand contract and numerics as the removed one-row gemv_bf16a body
// (git history 387b841da9): 128-lane v_bf16_ld_tnsr_b / v_bf16_mac_acc32_b on
// float128 accumulators, SW-linear reduce. One item covers rows [6*item, 6*item + 5]; each 128-k step loads
// the activation ONCE and shares it across all six rows:
//
//   baseline per row per step : 1 act load + 1 weight load + 1 MAC (2 loads)
//   this body per 6 rows      : 1 act load + 6 weight loads + 6 MACs (7 loads)
//
// i.e. 1.167 loads per row per step against 2 (16 x 1.167 = 18.67 loads per
// row at K = 2048 against 32; 112 loads per 6-row item against 192). The six
// rows are independent accumulator chains.
//
// INDEX SPACE: ceil(N / 6) items. The baseline reads its index-space extent
// from get_index_space_size() (its extent IS N rows); this body cannot, so N
// is read from the output descriptor's dim 0 -- get_dim_size(output, 0), the
// store's own bound (same get_dim_size form the baseline uses for K; weight
// dim 1 agrees while the index space is divided by 6).
//
// HOT LOOP: a full item (row0 + 6 <= N -- every item except possibly the last)
// runs the K loop with NO per-row guards: one activation load, six weight
// loads, six MACs per 128-k step, then six unguarded stores. Only a partial
// tail item (row0 < N < row0 + 6) takes the guarded loop, which skips rows
// past N on both the weight load and the store (no out-of-range store).
//
// Tail when K % 128 != 0: OOB lanes clamp to the descriptor pad value (0) on
// load, so the last iteration contributes 0 * 0 (as the shipped body).
//
// Shipped rows-per-item body: own ELF, selected by GGML_GAUDI_BF16_GEMV_BODY
// / the shape gate.

#include "sync_gaudi2.h"

void main(tensor activation, tensor weight, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K = get_dim_size(weight, 0);
    const int N = get_dim_size(output, 0);
    const int R = 6;

    for (int item = start[0]; item < end[0]; ++item)
    {
        const int row0 = item * R;

        if (row0 + R <= N)
        {
            // full item: branch-free k loop, all six rows unguarded
            float128 acc0 = {0};
            float128 acc1 = {0};
            float128 acc2 = {0};
            float128 acc3 = {0};
            float128 acc4 = {0};
            float128 acc5 = {0};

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
        }
    }

}
