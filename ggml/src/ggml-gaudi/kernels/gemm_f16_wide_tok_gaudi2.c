// gemm_f16_wide_tok_gaudi2.c — h133: f16 token-tile GEMM for prefill.
//
// The shipped f16 path is a decode GEMV (one output row per work item, K in a
// reduce). At n_tok > 1 that re-reads the whole weight plane per column. This
// body borrows the f32 lanes=rows shape (gemv_lanes) and widens it: the 128
// output rows live in the lanes of ONE f16 weight load, and K2_N = 8 column
// accumulators each get one v_f16_mac_acc32_b per weight load — 8 MACs per
// weight load, no per-column upconvert (the MAC accumulates into f32).
//
//   activation : {K, n} f16   (f16 broadcast load: one scalar, all lanes)
//   weight     : {N, K} f16   (N-fastest repack in the 16-bit LD_TNSR unpack
//                              order: element 2j = row j, 2j+1 = row 64+j of
//                              each 128-row block, so the two 64-lane halves
//                              land on contiguous output rows)
//   output     : {N, n} f32
//
// Index space: dim0 = ceil(N/128) row blocks, dim1 = ceil(n/K2_N) column tiles.
// The dispatch gates N % 128 == 0 and n_tok % K2_N == 0 (full stores; the
// first ship has no tail predicate).
//
// Why the repack: the tensor unit walks only a unit dim0 stride, so the {K, N}
// ggml layout cannot put N in the lanes (K5's lesson, gemv_lanes). The host
// repacks once per tensor, exactly as the f32 K5 path does.
//
// h129 measured this body at K2_N = 8: 22 VRF, 0 st_l_v, 21 cycle-words per
// k-iteration (16 words/loop at K2_N = 4); predicted 18.3 ms at n=512 against
// the 17.4 ms weight bound. The single-file count is a draft — the built
// artifact's check_no_vlm gate is the real one.

#define K2_N 8

#if K2_N != 4 && K2_N != 8
#error "K2_N must be 4 or 8"
#endif

#include "sync_gaudi2.h"

#define COL_MAC(c, ACC)                                                        \
    {                                                                          \
        const int5 ac##c = {k, col0 + (c), 0, 0, 0};                           \
        const half128 xs##c = v_f16_ld_g(gen_addr(ac##c, activation));         \
        ACC = v_f16_mac_acc32_b(xs##c, w, ACC);                                \
    }

#define COL_STORE(c, ACC)                                                      \
    {                                                                          \
        const int5 ol##c = {row0,      col0 + (c), 0, 0, 0};                   \
        const int5 oh##c = {row0 + 64, col0 + (c), 0, 0, 0};                   \
        v_f32_st_tnsr(ol##c, output, ACC.v1);                                  \
        v_f32_st_tnsr(oh##c, output, ACC.v2);                                  \
    }

void main(tensor activation, tensor weight, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K = get_dim_size(weight, 1);

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * 128;
        for (int ct = start[1]; ct < end[1]; ++ct)
        {
            const int col0 = ct * K2_N;

            float128 a0 = {0};
            float128 a1 = {0};
            float128 a2 = {0};
            float128 a3 = {0};
#if K2_N >= 8
            float128 a4 = {0};
            float128 a5 = {0};
            float128 a6 = {0};
            float128 a7 = {0};
#endif

            for (int k = 0; k < K; ++k)
            {
                const int5 wc = {row0, k, 0, 0, 0};
                const half128 w = v_f16_ld_tnsr_b(wc, weight);   // ONE weight load

                COL_MAC(0, a0)
                COL_MAC(1, a1)
                COL_MAC(2, a2)
                COL_MAC(3, a3)
#if K2_N >= 8
                COL_MAC(4, a4)
                COL_MAC(5, a5)
                COL_MAC(6, a6)
                COL_MAC(7, a7)
#endif
            }

            COL_STORE(0, a0)
            COL_STORE(1, a1)
            COL_STORE(2, a2)
            COL_STORE(3, a3)
#if K2_N >= 8
            COL_STORE(4, a4)
            COL_STORE(5, a5)
            COL_STORE(6, a6)
            COL_STORE(7, a7)
#endif
        }
    }
}
