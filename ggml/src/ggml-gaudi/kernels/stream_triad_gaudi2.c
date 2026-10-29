// stream_triad_gaudi2.c — T7: the paper's STREAM TRIAD replica.
//
// The external anchor (arXiv:2501.00210v1, h4-oracle-notes §22.1) measures THIS
// silicon with TPC-C kernels: single-TPC TRIAD ~165 GB/s total traffic (two
// read streams plus a store on the separate Store slot) and ~2.0 TB/s
// aggregate at 11-15 TPCs, "no per-TPC collapse". Our every path caps near
// ~500 GB/s aggregate, so either our kernels or our launch/allocation path is
// the difference. This kernel is the paper's shape with nothing else in it:
// two 256-byte loads, one add, one 256-byte store, no unroll beyond the row
// loop, so the aggregate it reaches at 6/12/24 TPCs is directly comparable.
//
//   a, b : {K, rows} f32   read streams
//   c    : {K, rows} f32   c[k,row] = a[k,row] + b[k,row]
//
// Index space: dim0 = rows. Payload traffic per iteration = 3 * 256 B.
//
// Not a ggml op: driven by `gaudi-bringup stream_probe` (it spot-checks the
// first rows against the host sum, because a probe that only reports GB/s will
// happily stream the wrong arithmetic).

void main(tensor a, tensor b, tensor c)
{
    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K = get_dim_size(a, 0);

    for (int row = start[0]; row < end[0]; ++row)
    {
        for (int k = 0; k < K; k += 64)
        {
            const int5 p  = {k, row, 0, 0, 0};
            const float64 av = v_f32_ld_tnsr_b(p, a);
            const float64 bv = v_f32_ld_tnsr_b(p, b);
            v_f32_st_tnsr(p, c, v_f32_add_b(av, bv));
        }
    }
}
