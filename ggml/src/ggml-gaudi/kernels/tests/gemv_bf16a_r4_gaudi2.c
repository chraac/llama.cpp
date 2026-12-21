// gemv_bf16a_r4_gaudi2.c — h1422: the shipped gemv_bf16a body at FOUR output
// rows per work item, branch-free on a full item.
//
// dst[row] = sum_k x[k] * w[k, row]
//   x : {K, 1} bf16 activation
//   w : {K, N} bf16 weights, FCD-first
//   o : {N, 1} f32 output
//
// Same operand contract and numerics as gemv_bf16a_gaudi2.c (128-lane
// v_bf16_ld_tnsr_b / v_bf16_mac_acc32_b on float128 accumulators, SW-linear
// reduce). One item covers rows [4*item, 4*item + 3]; each 128-k step loads
// the activation ONCE and shares it across all four rows:
//
//   baseline per row per step : 1 act load + 1 weight load + 1 MAC (2 loads)
//   this body per 4 rows      : 1 act load + 4 weight loads + 4 MACs (5 loads)
//
// i.e. 1.25 loads per row per step against 2 (16 x 1.25 = 20 loads per row at
// K = 2048 against 32). The four rows are independent accumulator chains.
//
// INDEX SPACE: ceil(N / 4) items. The baseline reads its index-space extent
// from get_index_space_size() (its extent IS N rows); this body cannot, so N
// is read from the output descriptor's dim 0 -- get_dim_size(output, 0), the
// store's own bound (same get_dim_size form the baseline uses for K; weight
// dim 1 agrees while the index space is quartered).
//
// HOT LOOP: a full item (row0 + 4 <= N -- every item except possibly the last)
// runs the K loop with NO per-row guards: one activation load, four weight
// loads, four MACs per 128-k step, then four unguarded stores. Only a partial
// tail item (row0 < N < row0 + 4) takes the guarded loop, which skips rows
// past N on both the weight load and the store (no out-of-range store). The
// guarded-only snapshot is kept as gemv_bf16a_r4g_gaudi2.c for the card A/B.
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
    const int R = 4;

    for (int item = start[0]; item < end[0]; ++item)
    {
        const int row0 = item * R;

        if (row0 + R <= N)
        {
            // full item: branch-free k loop, all four rows unguarded
            float128 acc0 = {0};
            float128 acc1 = {0};
            float128 acc2 = {0};
            float128 acc3 = {0};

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
        }
        else
        {
            // partial tail item: per-row guards on load and store
            float128 acc0 = {0};
            float128 acc1 = {0};
            float128 acc2 = {0};
            float128 acc3 = {0};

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
        }
    }

}
