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


#ifndef STREAM_STRIDE
#define STREAM_STRIDE 0
#endif

#if STREAM_STRIDE
// h84 (T19) — the STRIDED form of the same probe. Same tensor shape {K, rows}
// and the same one-work-item-per-row index space as the sequential body; the
// only change is the address spacing between consecutive 256 B payloads.
//
//   weight : {K, rows} f32   the streamed plane (unchanged)
//   sparam : {1} f32         the k-step in f32 ELEMENTS, read once per item
//   output : {rows*64} f32   one 64-lane accumulator per row (unchanged)
//
// The shipped body walks k += 64 inside a dense {K, rows} tensor, so its
// consecutive payloads are contiguous (that is the s=64 control arm). A GEMV
// work item instead reads 256 B at weight block j and then jumps n_pad to block
// j+1; here that spacing is the `s` operand, so one ELF sweeps every stride.
//
// EIGHT independent accumulator chains, always. Two chains turn this into a
// latency probe (43.2 GB/s measured); the chain distance is what makes it a
// pipe probe.
//
// Guard: with eight payloads spaced s apart a block needs 8s <= K. The outer
// loop therefore steps 8*s and the remainder (fewer than eight payloads) runs
// through the single-accumulator tail. s >= 64 and a multiple of 64 keeps every
// !s payload 256 B aligned and in bounds; the caller owns that.
void main(tensor weight, tensor sparam, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K = get_dim_size(weight, 0);
    // ONE scalar global load per work item, outside the row loop; every payload
    // load below is a tensor load (never ld_g). The scalar (not vector) global
    // form is forced: v_f32_ld_g yields a 64-lane vector and tpc-clang rejects
    // any conversion of that to int ("invalid conversion between vector type
    // 'float __attribute__((ext_vector_type(64)))' and integer type 'int'").
    const int s = (int) s_f32_ld_g(gen_addr((int5) {0, 0, 0, 0, 0}, sparam));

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
        for (; k + 8 * s <= K; k += 8 * s)
        {
            const int5 w0 = {k, row, 0, 0, 0};
            const int5 w1 = {k + s, row, 0, 0, 0};
            const int5 w2 = {k + 2 * s, row, 0, 0, 0};
            const int5 w3 = {k + 3 * s, row, 0, 0, 0};
            const int5 w4 = {k + 4 * s, row, 0, 0, 0};
            const int5 w5 = {k + 5 * s, row, 0, 0, 0};
            const int5 w6 = {k + 6 * s, row, 0, 0, 0};
            const int5 w7 = {k + 7 * s, row, 0, 0, 0};
            acc0 = v_f32_add_b(acc0, v_f32_ld_tnsr_b(w0, weight));
            acc1 = v_f32_add_b(acc1, v_f32_ld_tnsr_b(w1, weight));
            acc2 = v_f32_add_b(acc2, v_f32_ld_tnsr_b(w2, weight));
            acc3 = v_f32_add_b(acc3, v_f32_ld_tnsr_b(w3, weight));
            acc4 = v_f32_add_b(acc4, v_f32_ld_tnsr_b(w4, weight));
            acc5 = v_f32_add_b(acc5, v_f32_ld_tnsr_b(w5, weight));
            acc6 = v_f32_add_b(acc6, v_f32_ld_tnsr_b(w6, weight));
            acc7 = v_f32_add_b(acc7, v_f32_ld_tnsr_b(w7, weight));
        }
        for (; k + 64 <= K; k += s)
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
#else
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
#endif
