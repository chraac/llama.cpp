// gemv_bf16a_k2_gaudi2.c — h1422: the shipped gemv_bf16a body with K unrolled
// 2x and two independent f32 accumulators (the chain-latency control).
//
// dst[row] = sum_k x[k] * w[k, row]
//   x : {K, 1} bf16 activation
//   w : {K, N} bf16 weights, FCD-first
//   o : {N, 1} f32 output
//
// Same operand contract and one-row-per-item geometry as gemv_bf16a_gaudi2.c.
// The ONLY change is the k loop: a 256-k step does two 128-k half steps into
// two independent float128 accumulators (acc0 for k, acc1 for k + 128), so the
// MAC-accumulate dependency chain is broken in half. The load count per row is
// UNCHANGED against the baseline (1 activation + 1 weight load per 128 k; two
// of each per 256-k step), as is the item index space (N rows). The two chains
// merge after the loop: lane-wise add, then the baseline's v1+v2 fold and one
// reduce.
//
// Tail when K % 128 != 0: OOB lanes clamp to the descriptor pad value (0) on
// load so the last iteration contributes 0 * 0; when K % 256 == 128 the second
// half step's coordinate k + 128 is past K and its OOB lanes load pad 0 as
// well, so it contributes 0 * 0 too (the shipped body's tail contract).
//
// Probe body: lives under kernels/tests/, own ELF, loaded by name.

#include "sync_gaudi2.h"

void main(tensor activation, tensor weight, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K = get_dim_size(weight, 0);

    for (int row = start[0]; row < end[0]; ++row)
    {
        float128 acc0 = {0};
        float128 acc1 = {0};

        for (int k = 0; k < K; k += 256)
        {
            const int5 wc0 = {k, row, 0, 0, 0};
            const int5 ac0 = {k, 0, 0, 0, 0};
            const bfloat128 w0 = v_bf16_ld_tnsr_b(wc0, weight);
            const bfloat128 a0 = v_bf16_ld_tnsr_b(ac0, activation);
            acc0 = v_bf16_mac_acc32_b(a0, w0, acc0);

            const int5 wc1 = {k + 128, row, 0, 0, 0};
            const int5 ac1 = {k + 128, 0, 0, 0, 0};
            const bfloat128 w1 = v_bf16_ld_tnsr_b(wc1, weight);
            const bfloat128 a1 = v_bf16_ld_tnsr_b(ac1, activation);
            acc1 = v_bf16_mac_acc32_b(a1, w1, acc1);
        }

        // merge the two chains: 128 f32 lanes -> 64, then the one reduce
        const float64 sum = v_f32_add_b(v_f32_add_b(acc0.v1, acc1.v1),
                                        v_f32_add_b(acc0.v2, acc1.v2));
        const int5 oc = {row, 0, 0, 0, 0};
        v_f32_st_tnsr_partial(oc, output, v_f32_reduce_add(sum), 0, 0);
    }

}
