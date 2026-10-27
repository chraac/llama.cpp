// gemv_lanes_gaudi2.c — GEMV with the OUTPUT in lanes (H4 K5 prototype).
//
// STATUS: DOES NOT COMPUTE YET (2026-10-27). Kept as a probe because the
// supporting facts it established are reusable:
//   * v_f32_mac_b accumulates correctly through a chained vector accumulator
//     (4 iterations of 1*2 gave 8 on silicon);
//   * a descriptor with explicit strides (dim0 stride = K) does NOT give the
//     transposed access: 63 of 64 k-terms read back as 0. The weights must be
//     staged N-fastest instead (dim0 = rows contiguous), which works.
// THE BLOCKER: v_f32_mov_b(v, j) is not a lane broadcast — the .tpcasm shows
// every MAC reading the same V1 (the whole x block), so each lane multiplies
// by a different x element. The probe's spot-check used x = 1 and could not
// see it; random data gives NMSE ~2. Candidate replacements: v_f32_shuffle_b
// (>= 4 args) or a global scalar load (v_f32_ld_g takes an address_space(3)
// pointer). Pin that before trusting any GB/s from this kernel.
// h4-oracle-notes §6.
//
// dst[row] = sum_k x[k] * w[k, row], with 64 consecutive output rows held in
// the 64 lanes of one accumulator: lane j owns row row0 + j. Each k step
// loads one weight element per row (a 64-lane load over the TRANSPOSED weight
// view) and multiplies by x[k] broadcast from lane j of an activation block.
//
//   x : {K, 1}  f32 activation
//   w : {N, K}  f32 weights, STRIDED VIEW of the FCD-first {K,N} buffer:
//               dim0 = N rows with stride K, dim1 = K with stride 1
//               (element (k,row) lives at row*K + k — the transposed
//               descriptor is what routes lanes to rows; the launcher
//               carries the strides)
//   o : {N, 1}  f32 output — one full 64-lane store per work item
//
// Index space: dim0 = ceil(N/64) row blocks.
//
// Why it might win: the reduce and the partial store disappear (one full store
// per 64 rows instead of 64 reduces + 64 partial stores), and the k-loop
// revisits the same 64 cache lines, so the per-row working set is ~8 KB.
// Why it might lose: one accumulator chain per work item, and only N/64 work
// items — the K1 lesson says memory-level parallelism tracks work-item count.
// This is a probe; measure before believing either.
//
// v_f32_mov_b(v, N) broadcasts lane N to all lanes (tpc-clang builtin).
// Requires N % 64 == 0 (full 64-lane store); the probe enforces it.

void main(tensor activation, tensor weight, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K = get_dim_size(weight, 1);

    for (int blk = start[0]; blk < end[0]; ++blk)
    {
        const int row0 = blk * 64;

        float64 acc = 0.0f;

        for (int kb = 0; kb < K; kb += 64)
        {
            const int5    ac = {kb, 0, 0, 0, 0};
            const float64 xv = v_f32_ld_tnsr_b(ac, activation);  // lane j = x[kb+j]

            // the lane index must be a compile-time constant for the compiler
            // to emit a real broadcast (a runtime index degrades to a plain
            // vector move — seen in the .tpcasm as `mov V1, V1`)
#pragma unroll
            for (int j = 0; j < 64; ++j)
            {
                const float64 xs = v_f32_mov_b(xv, j);           // broadcast x[kb+j]
                const int5    wc = {row0, kb + j, 0, 0, 0};      // lanes = rows
                acc = v_f32_mac_b(xs, v_f32_ld_tnsr_b(wc, weight), acc);
            }
        }

        const int5 oc = {row0, 0, 0, 0, 0};
        v_f32_st_tnsr(oc, output, acc);
    }
}
