// gemv_stream_gaudi2.c — H4 Phase 0 probe (protential-optimization T2): the
// per-TPC streaming ceiling.
//
// Streams the whole weight row through one MAC chain and stores the raw
// accumulator vector — no cross-lane reduce, so no function-LUT dependency
// and no reduce latency. The gap between this kernel's GB/s and gemv_f32's
// isolates the reduce/LUT cost; its absolute GB/s is the one-chain streaming
// ceiling the gemv_perf rung sweeps against.
//
//   x : {K, 1} f32, all ones
//   w : {K, N} f32, w[k, row] = row
//   o : {N*64, 1} f32 — one accumulator vector per row
//
// Every stored lane = (K/64)*row (integer-exact in f32; gemv_perf enforces
// K % 64 == 0). Tail lanes when K % 64 != 0 clamp to the pad value (0).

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

        const int5 oc = {row * 64, 0, 0, 0, 0};
        v_f32_st_tnsr(oc, output, accumulator);
    }
}
