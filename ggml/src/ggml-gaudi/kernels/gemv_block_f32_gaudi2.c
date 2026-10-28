// gemv_block_f32_gaudi2.c — block GEMV, f32 weights (H4 Phase 2 / K1).
//
// dst[row] = sum_k x[k] * w[k, row], with R consecutive output rows per work
// item (R = GEMV_BLOCK_R at compile time; built as gemv_f32_r{2,4,8,16}).
// R accumulator chains give R independent DRAM streams per work item — the
// one-chain kernel is latency-bound at ~50 GB/s/TPC (h4-oracle-notes §2).
//
//   x : {K, 1} f32 activation
//   w : {K, N} f32 weights, FCD-first — the descriptor must stay 2-D
//       (dims[1] = N even when N == 1): the kernel reads N to bound the tail
//   o : {N, 1} f32 output
//
// Index space: dim0 = ceil(N/R) row blocks; the launcher's tid slicing is
// opaque work-item counts and needs no change. Tail rows are predicated
// (nr = min(R, N - row0)) so no row load or store goes past N. K tails
// clamp to the pad value (0) on load — MAC identity, same as gemv_f32.

#ifndef GEMV_BLOCK_R
#define GEMV_BLOCK_R 4
#endif

#include "sync_gaudi2.h"

void main(tensor activation, tensor weight, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready
    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K = get_dim_size(weight, 0);
    const int N = get_dim_size(weight, 1);

    for (int blk = start[0]; blk < end[0]; ++blk)
    {
        const int row0 = blk * GEMV_BLOCK_R;
        const int nr   = N - row0 < GEMV_BLOCK_R ? N - row0 : GEMV_BLOCK_R;

        float64 acc[GEMV_BLOCK_R];
        for (int r = 0; r < GEMV_BLOCK_R; ++r) {
            acc[r] = 0.0f;
        }

        for (int k = 0; k < K; k += 64)
        {
            const int5   ac = {k, 0, 0, 0, 0};
            const float64 xv = v_f32_ld_tnsr_b(ac, activation);
            for (int r = 0; r < GEMV_BLOCK_R; ++r) {
                if (r < nr) {
                    const int5 wc = {k, row0 + r, 0, 0, 0};
                    acc[r] = v_f32_mac_b(xv, v_f32_ld_tnsr_b(wc, weight), acc[r]);
                }
            }
        }

        for (int r = 0; r < GEMV_BLOCK_R; ++r) {
            if (r < nr) {
                const int5 oc = {row0 + r, 0, 0, 0, 0};
                v_f32_st_tnsr_partial(oc, output, v_f32_reduce_add(acc[r]), 0, 0);
            }
        }
    }

    sync_publish(word);  // S11: announce this partition
}
