// gemv_bf16a_r2_gaudi2.c — h1422: the shipped gemv_bf16a body at TWO output
// rows per work item, branch-free on a full item.
//
// dst[row] = sum_k x[k] * w[k, row]
//   x : {K, 1} bf16 activation
//   w : {K, N} bf16 weights, FCD-first
//   o : {N, 1} f32 output
//
// Same operand contract and numerics as gemv_bf16a_gaudi2.c (128-lane
// v_bf16_ld_tnsr_b / v_bf16_mac_acc32_b on float128 accumulators, SW-linear
// reduce). The ONLY change is the work-item geometry: one item covers rows
// [2*item, 2*item + 1], so each 128-k step loads the activation ONCE and
// shares it across both rows:
//
//   baseline per row per step : 1 act load + 1 weight load + 1 MAC (2 loads)
//   this body per 2 rows      : 1 act load + 2 weight loads + 2 MACs (3 loads)
//
// i.e. 1.5 loads per row per step against 2 (16 x 1.5 = 24 loads per row at
// K = 2048 against 32).
//
// INDEX SPACE: ceil(N / 2) items. The baseline reads its index-space extent
// from get_index_space_size() (its extent IS N rows); this body cannot, so N
// is read from the output descriptor's dim 0 -- get_dim_size(output, 0), the
// store's own bound (same get_dim_size form the baseline uses for K; weight
// dim 1 agrees while the index space is halved).
//
// HOT LOOP: a full item (row0 + 2 <= N -- every item except possibly the last)
// runs the K loop with NO per-row guards: one activation load, two weight
// loads, two MACs per 128-k step, then two unguarded stores. Only a partial
// tail item (row0 < N < row0 + 2) takes the guarded loop, which skips the
// out-of-range row on both the weight load and the store (no out-of-range
// store). The guarded-only snapshot is kept as gemv_bf16a_r2g_gaudi2.c for the
// card A/B.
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
    const int R = 2;

    for (int item = start[0]; item < end[0]; ++item)
    {
        const int row0 = item * R;

        if (row0 + R <= N)
        {
            // full item: branch-free k loop, both rows unguarded
            float128 acc0 = {0};
            float128 acc1 = {0};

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
            }

            // 128 f32 lanes -> 64, then the one cross-lane reduce per row
            const int5 oc0 = {row0, 0, 0, 0, 0};
            v_f32_st_tnsr_partial(oc0, output,
                                  v_f32_reduce_add(v_f32_add_b(acc0.v1, acc0.v2)), 0, 0);
            const int5 oc1 = {row0 + 1, 0, 0, 0, 0};
            v_f32_st_tnsr_partial(oc1, output,
                                  v_f32_reduce_add(v_f32_add_b(acc1.v1, acc1.v2)), 0, 0);
        }
        else
        {
            // partial tail item: per-row guards on load and store
            float128 acc0 = {0};
            float128 acc1 = {0};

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
        }
    }

}
