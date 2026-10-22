// gemv_f32_gaudi2.c — GEMV decode kernel, f32 weights (H2).
//
// dst[row] = sum_k x[k] * w[k, row]
//   x : {K, 1} f32 activation (one K-row)
//   w : {K, N} f32 weights, FCD-first (K fastest — ggml native layout)
//   o : {N, 1} f32 output
//
// Index space: dim0 = N — one work point owns a complete output row; no
// split-K, no atomics (the 1Cat control-GEMV pattern: deepseek_v41_control_
// gemv_f32_gaudi2.c, Apache-2.0). K-parallelism comes from the 64 f32 SIMD
// lanes of v_f32_mac_b; K is read from the weight tensor geometry, so no
// scalar param is needed. Tail lanes when K % 64 != 0 load past the tensor
// end and clamp to the pad value (0) — MAC identity.
//
// K is bounded by VLM/accumulation practicality, not by this loop: the H2
// sim tests cover K up to ~1k; production GEMV sizes ride the same code.

void main(tensor activation, tensor weight, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K = get_dim_size(weight, 0);

    for (int row = start[0]; row < end[0]; ++row)
    {
        float64 accumulator = 0.0f;

        for (int k = 0; k < K; k += 64)
        {
            const int5 ac = {k, 0, 0, 0, 0};
            const int5 wc = {k, row, 0, 0, 0};
            accumulator = v_f32_mac_b(v_f32_ld_tnsr_b(ac, activation),
                                      v_f32_ld_tnsr_b(wc, weight),
                                      accumulator);
        }

        const int5 oc = {row, 0, 0, 0, 0};
        v_f32_st_tnsr_partial(oc, output, v_f32_reduce_add(accumulator), 0, 0);
    }
}
