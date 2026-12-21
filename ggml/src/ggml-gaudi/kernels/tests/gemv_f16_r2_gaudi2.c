// gemv_f16_r2_gaudi2.c — gemv_f16 at TWO output rows per work item,
// branch-free on a full item (compile-only candidate, tests/ home).
//
// dst[row] = sum_k x[k] * w[k, row]
//   x : {K, 1} f32 activation
//   w : {K, N} f16 weights, FCD-first
//   o : {N, 1} f32 output
//
// Same operand contract and numerics as gemv_f16_gaudi2.c: 128-lane f16
// weight load widened with convert_half128_to_float128(..., SW_LINEAR) (exact
// IEEE f16 -> f32 widening, kept verbatim), two 64-lane f32 activation loads,
// two v_f32_mac_b into a float64 accumulator, v_f32_reduce_add and a partial
// store. One item covers rows [2*item, 2*item + 1], so each 128-k step loads
// the two activation halves ONCE and shares them across both rows:
//
//   baseline per row per step : 2 act loads + 1 wt load + 1 cvt + 2 MACs
//   this body per 2 rows      : 2 act loads + 2 wt loads + 2 cvt + 4 MACs
//
// INDEX SPACE: {ceil(N / 2)}. The baseline reads its row bound from
// get_index_space_size() (its extent IS N rows); this body cannot, so N is
// read from the output descriptor's dim 0 -- get_dim_size(output, 0), the
// store's own bound (same get_dim_size form the baseline uses for K).
//
// HOT LOOP: a full item (row0 + 2 <= N -- every item except possibly the last)
// runs the K loop with NO per-row guards: two shared activation loads, then
// per row its own weight load, its own widening and its two MACs, then two
// unguarded stores. Only a partial tail item (row0 < N < row0 + 2) takes the
// guarded loop, which skips rows past N on both the weight load and the store
// (no out-of-range store).
//
// Tail when K % 128 != 0: OOB lanes clamp to pad (0) on load; the k+64
// half-load past K converts pad zeros harmlessly (as the shipped body).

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
            float64 acc0 = 0.0f;
            float64 acc1 = 0.0f;

            for (int k = 0; k < K; k += 128)
            {
                const int5 ac_lo = {k, 0, 0, 0, 0};
                const int5 ac_hi = {k + 64, 0, 0, 0, 0};
                const float64 a_lo = v_f32_ld_tnsr_b(ac_lo, activation);
                const float64 a_hi = v_f32_ld_tnsr_b(ac_hi, activation);

                const int5 wc0 = {k, row0, 0, 0, 0};
                const float128 w0 = convert_half128_to_float128(v_f16_ld_tnsr_b(wc0, weight), SW_LINEAR);
                acc0 = v_f32_mac_b(a_lo, w0.v1, acc0);
                acc0 = v_f32_mac_b(a_hi, w0.v2, acc0);

                const int5 wc1 = {k, row0 + 1, 0, 0, 0};
                const float128 w1 = convert_half128_to_float128(v_f16_ld_tnsr_b(wc1, weight), SW_LINEAR);
                acc1 = v_f32_mac_b(a_lo, w1.v1, acc1);
                acc1 = v_f32_mac_b(a_hi, w1.v2, acc1);
            }

            const int5 oc0 = {row0, 0, 0, 0, 0};
            v_f32_st_tnsr_partial(oc0, output, v_f32_reduce_add(acc0), 0, 0);
            const int5 oc1 = {row0 + 1, 0, 0, 0, 0};
            v_f32_st_tnsr_partial(oc1, output, v_f32_reduce_add(acc1), 0, 0);
        }
        else
        {
            // partial tail item: per-row guards on load and store
            float64 acc0 = 0.0f;
            float64 acc1 = 0.0f;

            for (int k = 0; k < K; k += 128)
            {
                const int5 ac_lo = {k, 0, 0, 0, 0};
                const int5 ac_hi = {k + 64, 0, 0, 0, 0};
                const float64 a_lo = v_f32_ld_tnsr_b(ac_lo, activation);
                const float64 a_hi = v_f32_ld_tnsr_b(ac_hi, activation);

                if (row0 < N)
                {
                    const int5 wc0 = {k, row0, 0, 0, 0};
                    const float128 w0 = convert_half128_to_float128(v_f16_ld_tnsr_b(wc0, weight), SW_LINEAR);
                    acc0 = v_f32_mac_b(a_lo, w0.v1, acc0);
                    acc0 = v_f32_mac_b(a_hi, w0.v2, acc0);
                }
                if (row0 + 1 < N)
                {
                    const int5 wc1 = {k, row0 + 1, 0, 0, 0};
                    const float128 w1 = convert_half128_to_float128(v_f16_ld_tnsr_b(wc1, weight), SW_LINEAR);
                    acc1 = v_f32_mac_b(a_lo, w1.v1, acc1);
                    acc1 = v_f32_mac_b(a_hi, w1.v2, acc1);
                }
            }

            if (row0 < N)
            {
                const int5 oc0 = {row0, 0, 0, 0, 0};
                v_f32_st_tnsr_partial(oc0, output, v_f32_reduce_add(acc0), 0, 0);
            }
            if (row0 + 1 < N)
            {
                const int5 oc1 = {row0 + 1, 0, 0, 0, 0};
                v_f32_st_tnsr_partial(oc1, output, v_f32_reduce_add(acc1), 0, 0);
            }
        }
    }

}
