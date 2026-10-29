// stream_load_gaudi2.c — T6: the load-pipe ceiling with ONE load stream.
//
// Every kernel we have measured lands at 51-55 GB/s/TPC, and the two GEMV
// shapes that dominate (gemv_f32, gemv_stream) both issue TWO loads per
// 256-byte payload: an activation broadcast plus the weight vector. The
// documented pipe is 256 B every 4 cycles, ~115 GB/s at the paper-derived
// 1.8 GHz clock (h4-oracle-notes §22.1), so "is the pipe reachable at all" has
// never been separated from "is our 2-loads-per-payload shape the reason".
//
// This kernel issues exactly ONE tensor load per 256-byte payload and consumes
// it with an add that feeds the row's single store, so the measurement is the
// load slot and nothing else. Compare its GB/s with gemv_stream's on the same
// shape and TPC count: gemv_stream has the same per-row structure with two
// streams.
//
//   w : {K, rows} f32   the streamed plane (dim0 = K contiguous, dim1 = rows)
//   o : {rows*64} f32   one 64-lane accumulator per row (content incidental)
//
// Index space: dim0 = rows (one work item per row).
//
// EIGHT independent accumulators, and that is the whole point of the design.
// Measured with two: 43.2 GB/s (168M iterations/s), i.e. *slower* than the
// two-stream TRIAD probe's 150 GB/s on the same TPC -- because a single
// accumulator chain makes every add wait for the load that feeds it, so the
// kernel measures load *latency*, not the pipe. Streaming needs enough
// independent chains in flight to cover that latency; with 8 the chain distance
// is 8 loads, which is what makes this a pipe probe at all.
//
// Not a ggml op: driven by `gaudi-bringup stream_probe`, like gemv_stream.

void main(tensor weight, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K = get_dim_size(weight, 0);

    for (int row = start[0]; row < end[0]; ++row)
    {
        float64 acc0 = (float64) 0;
        float64 acc1 = (float64) 0;
        float64 acc2 = (float64) 0;
        float64 acc3 = (float64) 0;
        float64 acc4 = (float64) 0;
        float64 acc5 = (float64) 0;
        float64 acc6 = (float64) 0;
        float64 acc7 = (float64) 0;

        int k = 0;
        for (; k + 512 <= K; k += 512)
        {
            const int5 w0 = {k, row, 0, 0, 0};
            const int5 w1 = {k + 64, row, 0, 0, 0};
            const int5 w2 = {k + 128, row, 0, 0, 0};
            const int5 w3 = {k + 192, row, 0, 0, 0};
            const int5 w4 = {k + 256, row, 0, 0, 0};
            const int5 w5 = {k + 320, row, 0, 0, 0};
            const int5 w6 = {k + 384, row, 0, 0, 0};
            const int5 w7 = {k + 448, row, 0, 0, 0};
            acc0 = v_f32_add_b(acc0, v_f32_ld_tnsr_b(w0, weight));
            acc1 = v_f32_add_b(acc1, v_f32_ld_tnsr_b(w1, weight));
            acc2 = v_f32_add_b(acc2, v_f32_ld_tnsr_b(w2, weight));
            acc3 = v_f32_add_b(acc3, v_f32_ld_tnsr_b(w3, weight));
            acc4 = v_f32_add_b(acc4, v_f32_ld_tnsr_b(w4, weight));
            acc5 = v_f32_add_b(acc5, v_f32_ld_tnsr_b(w5, weight));
            acc6 = v_f32_add_b(acc6, v_f32_ld_tnsr_b(w6, weight));
            acc7 = v_f32_add_b(acc7, v_f32_ld_tnsr_b(w7, weight));
        }
        for (; k < K; k += 64)
        {
            const int5 wa = {k, row, 0, 0, 0};
            acc0 = v_f32_add_b(acc0, v_f32_ld_tnsr_b(wa, weight));
        }

        const float64 sum = v_f32_add_b(
            v_f32_add_b(v_f32_add_b(acc0, acc1), v_f32_add_b(acc2, acc3)),
            v_f32_add_b(v_f32_add_b(acc4, acc5), v_f32_add_b(acc6, acc7)));
        const int5 oc = {row * 64, 0, 0, 0, 0};
        v_f32_st_tnsr(oc, output, sum);
    }
}
