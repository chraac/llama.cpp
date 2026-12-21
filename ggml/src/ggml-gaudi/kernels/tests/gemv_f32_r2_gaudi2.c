// gemv_f32_r2_gaudi2.c — gemv_f32 at TWO output rows per work item,
// branch-free on a full item (compile-only candidate, tests/ home).
//
// dst[row, c] = sum_k x[k, c] * w[k, row]
//   x : {K, n} f32 activation (n columns = batch tokens; n = 1 for decode)
//   w : {K, N} f32 weights, FCD-first
//   o : {N, n} f32 output
//
// Same operand contract and numerics as gemv_f32_gaudi2.c (64-lane f32
// v_f32_ld_tnsr_b / v_f32_mac_b on float64 accumulators, v_f32_reduce_add).
// The ONLY change is the work-item geometry: one item covers rows
// [2*item, 2*item + 1], so each 64-k step loads the activation ONCE per
// token column and shares it across both rows:
//
//   baseline per row per step , c : 1 act load + 1 weight load + 1 MAC
//   this body per 2 rows,     c : 1 act load + 2 weight loads + 2 MACs
//
// The activation reload stays per column (as in the shipped body); the token
// axis is still dim1 of the index space, with the same start[1]..end[1] loop.
//
// INDEX SPACE: {ceil(N / 2), n}. The baseline reads its row bound from
// get_index_space_size() (its extent IS N rows); this body cannot, so N is
// read from the output descriptor's dim 0 -- get_dim_size(output, 0), the
// store's own bound (same get_dim_size form the baseline uses for K).
//
// HOT LOOP: a full item (row0 + 2 <= N -- every item except possibly the last)
// runs the K loop with NO per-row guards: one activation load, two weight
// loads, two MACs per 64-k step, then two unguarded stores per column. Only a
// partial tail item (row0 < N < row0 + 2) takes the guarded loop, which skips
// rows past N on both the weight load and the store (no out-of-range store).
//
// Tail when K % 64 != 0: OOB lanes clamp to the pad value (0) on load, so the
// last iteration contributes 0 * 0 (as the shipped body).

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
            for (int c = start[1]; c < end[1]; ++c)
            {
                float64 acc0 = 0.0f;
                float64 acc1 = 0.0f;

                for (int k = 0; k < K; k += 64)
                {
                    const int5 ac = {k, c, 0, 0, 0};
                    const float64 a = v_f32_ld_tnsr_b(ac, activation);

                    const int5 wc0 = {k, row0, 0, 0, 0};
                    acc0 = v_f32_mac_b(a, v_f32_ld_tnsr_b(wc0, weight), acc0);

                    const int5 wc1 = {k, row0 + 1, 0, 0, 0};
                    acc1 = v_f32_mac_b(a, v_f32_ld_tnsr_b(wc1, weight), acc1);
                }

                const int5 oc0 = {row0, c, 0, 0, 0};
                v_f32_st_tnsr_partial(oc0, output, v_f32_reduce_add(acc0), 0, 0);
                const int5 oc1 = {row0 + 1, c, 0, 0, 0};
                v_f32_st_tnsr_partial(oc1, output, v_f32_reduce_add(acc1), 0, 0);
            }
        }
        else
        {
            // partial tail item: per-row guards on load and store
            for (int c = start[1]; c < end[1]; ++c)
            {
                float64 acc0 = 0.0f;
                float64 acc1 = 0.0f;

                for (int k = 0; k < K; k += 64)
                {
                    const int5 ac = {k, c, 0, 0, 0};
                    const float64 a = v_f32_ld_tnsr_b(ac, activation);

                    if (row0 < N)
                    {
                        const int5 wc0 = {k, row0, 0, 0, 0};
                        acc0 = v_f32_mac_b(a, v_f32_ld_tnsr_b(wc0, weight), acc0);
                    }
                    if (row0 + 1 < N)
                    {
                        const int5 wc1 = {k, row0 + 1, 0, 0, 0};
                        acc1 = v_f32_mac_b(a, v_f32_ld_tnsr_b(wc1, weight), acc1);
                    }
                }

                if (row0 < N)
                {
                    const int5 oc0 = {row0, c, 0, 0, 0};
                    v_f32_st_tnsr_partial(oc0, output, v_f32_reduce_add(acc0), 0, 0);
                }
                if (row0 + 1 < N)
                {
                    const int5 oc1 = {row0 + 1, c, 0, 0, 0};
                    v_f32_st_tnsr_partial(oc1, output, v_f32_reduce_add(acc1), 0, 0);
                }
            }
        }
    }

}
