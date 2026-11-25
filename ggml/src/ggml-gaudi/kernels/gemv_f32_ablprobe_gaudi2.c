// gemv_f32_gaudi2.c — GEMV decode kernel, f32 weights (H2).
//
// dst[row, c] = sum_k x[k, c] * w[k, row]
//   x : {K, n} f32 activation (n columns = batch tokens; n = 1 for decode)
//   w : {K, N} f32 weights, FCD-first (K fastest — ggml native layout)
//   o : {N, n} f32 output
//
// Index space: dim0 = N — one work point owns a complete output row; dim1 = n
// columns (K16: one work point loops the token axis instead of one launch per
// token — the 1Cat `control_gemv_f32` pattern). No split-K, no atomics. K
// parallelism comes from the 64 f32 SIMD lanes of v_f32_mac_b; K is read from
// the weight tensor geometry, so no scalar param is needed. Tail lanes when
// K % 64 != 0 load past the tensor end and clamp to the pad value (0) — MAC
// identity.
//
// K is bounded by VLM/accumulation practicality, not by this loop: the H2
// sim tests cover K up to ~1k; production GEMV sizes ride the same code.

#include "sync_gaudi2.h"

#ifndef ABL_WTS
#define ABL_WTS 0
#endif
#ifndef ABL_ACT
#define ABL_ACT 0
#endif
#ifndef ABL_MAC
#define ABL_MAC 0
#endif

void main(tensor activation, tensor weight, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K = get_dim_size(weight, 0);

    // 2026-11-11 ablation ladder (NOSCHECK, perf-only): ABL_WTS collapses the
    // weight vector load to one per row; ABL_ACT the activation vector load;
    // ABL_MAC swaps the MAC for a same-shape add (the MAC class, 1 op for 1).
    for (int row = start[0]; row < end[0]; ++row)
    {
#if ABL_WTS
        const int5   w0 = {0, row, 0, 0, 0};
        const float64 wv = v_f32_ld_tnsr_b(w0, weight);
#endif
        for (int c = start[1]; c < end[1]; ++c)
        {
            float64 accumulator = 0.0f;
#if ABL_ACT
            const int5   a0 = {0, c, 0, 0, 0};
            const float64 av = v_f32_ld_tnsr_b(a0, activation);
#endif

            for (int k = 0; k < K; k += 64)
            {
                const int5 ac __attribute__((unused)) = {k, c, 0, 0, 0};
                const int5 wc __attribute__((unused)) = {k, row, 0, 0, 0};
#if ABL_MAC
                // h160: this arm used to be `acc = add(w, a)` -- NON-accumulating,
                // so tpc-clang deleted the whole k loop and the arm read
                // e7 = 16 vs 385 M (a dead body, not a fast one). Keep the add
                // on the accumulator so the loop and both loads stay live; the
                // marginal is one extra add, which makes the arm an upper bound
                // on the MAC's cost.
                accumulator = v_f32_add_b(accumulator,
                    v_f32_add_b(
#if ABL_WTS
                        wv,
#else
                        v_f32_ld_tnsr_b(wc, weight),
#endif
#if ABL_ACT
                        av));
#else
                        v_f32_ld_tnsr_b(ac, activation)));
#endif
#else
                accumulator = v_f32_mac_b(
#if ABL_ACT
                    av,
#else
                    v_f32_ld_tnsr_b(ac, activation),
#endif
#if ABL_WTS
                    wv,
#else
                    v_f32_ld_tnsr_b(wc, weight),
#endif
                    accumulator);
#endif
            }

            const int5 oc = {row, c, 0, 0, 0};
            v_f32_st_tnsr_partial(oc, output, v_f32_reduce_add(accumulator), 0, 0);
        }
    }

}
