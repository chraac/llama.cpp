// gemv_lanes_gaudi2.c — GEMV with the OUTPUT in lanes (H4 K5).
//
// The activation broadcast is a global scalar load: `v_f32_ld_g(gen_addr(..))`
// loads one element and replicates it across all 64 lanes (LD_G, guide §Load
// Global: "if the destination is a vector register, the value is being
// replicated across all lanes"). This replaces the original
// `v_f32_mov_b(v, j)`, which is NOT a lane broadcast — it lowered to a plain
// vector move, so every lane multiplied by a different x element (NMSE ~2 with
// random data; the x = 1 spot-check could not see it). h4-oracle-notes §6.
//
// Facts this probe established earlier and still relies on:
//   * v_f32_mac_b accumulates correctly through a chained vector accumulator;
//   * the tensor unit does NOT walk a non-unit dim0 stride (63 of 64 k-terms
//     read back 0), so the weights must be staged N-fastest (dim0 = rows
//     contiguous) — the descriptor below assumes that repack.
//
// dst[row] = sum_k x[k] * w[k, row], with 64 consecutive output rows held in
// the 64 lanes of one accumulator: lane j owns row row0 + j.
//
//   x : {K, 1}  f32 activation
//   w : {N, K}  f32 weights, N-fastest repack ({N, K}, dim0 = rows contiguous)
//   o : {N, 1}  f32 output — one full 64-lane store per work item
//
// Index space: dim0 = ceil(N/64) row blocks.
//
// Why it might win: the reduce and the partial store disappear (one full store
// per 64 rows instead of 64 reduces + 64 partial stores), and the k-loop
// revisits the same 64 cache lines, so the per-row working set is ~8 KB.
// Why it might lose: one accumulator chain per work item, and only N/64 work
// items — the K1 lesson says memory-level parallelism tracks work-item count.
// Measure before believing either.
//
// Requires N % 64 == 0 (full 64-lane store); the launcher enforces it.

void main(tensor activation, tensor weight, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K = get_dim_size(weight, 1);

    for (int blk = start[0]; blk < end[0]; ++blk)
    {
        const int row0 = blk * 64;

        float64 acc = 0.0f;

        for (int k = 0; k < K; ++k)
        {
            const int5 ac = {k, 0, 0, 0, 0};
            // one scalar global load, broadcast to all 64 lanes
            const float64 xs = v_f32_ld_g(gen_addr(ac, activation));

            const int5 wc = {row0, k, 0, 0, 0};  // lanes = rows, same k
            acc = v_f32_mac_b(xs, v_f32_ld_tnsr_b(wc, weight), acc);
        }

        const int5 oc = {row0, 0, 0, 0, 0};
        v_f32_st_tnsr(oc, output, acc);
    }
}
