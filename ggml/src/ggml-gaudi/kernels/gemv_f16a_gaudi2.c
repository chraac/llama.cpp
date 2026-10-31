// gemv_f16a_gaudi2.c — GEMV, f16 weights AND an f16 activation (K15 wide MAC).
//
// dst[row] = sum_k x[k] * w[k, row]
//   x : {K, 1} f16 activation
//   w : {K, N} f16 weights, FCD-first
//   o : {N, 1} f32 output
//
// gemv_bf16a's shape with f16 operands and `v_f16_mac_acc32_b` (128 MACs, f32
// accumulator). f16 keeps 10 mantissa bits, so the activation rounding is an
// order of magnitude cheaper than bf16's: random-data NMSE 3.0e-8 at k=14336
// against the 5e-4 MUL_MAT gate.
//
// Tail when K % 128 != 0: OOB lanes clamp to the descriptor pad value (0) on
// load, so the last iteration contributes 0 * 0.

#include "sync_gaudi2.h"

void main(tensor activation, tensor weight, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K = get_dim_size(weight, 0);

    for (int row = start[0]; row < end[0]; ++row)
    {
        float128 accumulator = {0};

        for (int k = 0; k < K; k += 128)
        {
            const int5 wc = {k, row, 0, 0, 0};
            const int5 ac = {k, 0, 0, 0, 0};
            const half128 w = v_f16_ld_tnsr_b(wc, weight);
            const half128 a = v_f16_ld_tnsr_b(ac, activation);
            accumulator = v_f16_mac_acc32_b(a, w, accumulator);
        }

        const int5 oc = {row, 0, 0, 0, 0};
        v_f32_st_tnsr_partial(oc, output,
                              v_f32_reduce_add(v_f32_add_b(accumulator.v1, accumulator.v2)), 0, 0);
    }

    sync_publish(word);  // S11: announce this partition
}
