// gemv_bf16a_gaudi2.c — GEMV, bf16 weights AND a bf16 activation (K3 wide MAC).
//
// dst[row] = sum_k x[k] * w[k, row]
//   x : {K, 1} bf16 activation
//   w : {K, N} bf16 weights, FCD-first
//   o : {N, 1} f32 output
//
// The same row-per-work-point shape as gemv_bf16, but both operands are 16-bit
// so the dot runs on `v_bf16_mac_acc32_b` -- 128 MACs per instruction with an
// f32 accumulator, no upconvert. Per 128 k (256 B of weights) that is
// 2 loads (weight + activation) + 1 MAC, against the upconvert kernel's
// 3 loads (weight + two f32 activation halves) + 1 convert + 2 f32 MACs:
// the load pipe is what bounds the row kernels, so this is the width fix.
//
// Numerics: the activation is rounded to bf16, which the MUL_MAT gate covers
// by two orders of magnitude -- random-data NMSE 3.2e-6 at k=14336 against
// tests/test-backend-ops.cpp's 5e-4 (`test_mul_mat::max_nmse_err`). The
// weights are already bf16, exactly as the upconvert kernel sees them.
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
            const bfloat128 w = v_bf16_ld_tnsr_b(wc, weight);
            const bfloat128 a = v_bf16_ld_tnsr_b(ac, activation);
            accumulator = v_bf16_mac_acc32_b(a, w, accumulator);
        }

        // 128 f32 lanes -> 64, then the one cross-lane reduce per row
        const int5 oc = {row, 0, 0, 0, 0};
        v_f32_st_tnsr_partial(oc, output,
                              v_f32_reduce_add(v_f32_add_b(accumulator.v1, accumulator.v2)), 0, 0);
    }

    sync_publish(word);  // S11: announce this partition
}
