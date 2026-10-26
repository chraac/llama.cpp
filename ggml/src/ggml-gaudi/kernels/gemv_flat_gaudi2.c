// gemv_flat_gaudi2.c — probe/fix candidate: GEMV with a *flat 1-D* weight
// descriptor (h3-oracle-notes §27).
//
// The 2-D weight descriptor's dim-1 coordinate does not select the row on
// silicon (every work item loads row 2 under our launch), while 1-D
// coordinates are proven correct by add_f32 and the store-only probes. So this
// kernel takes the weight as {K*N} and computes the element offset itself —
// the same addressing form ADD already runs with.
//
// dst[row] = sum_k x[k] * w[row*K + k]; x = {K}, w = {K*N}, o = {N}.

void main(tensor activation, tensor weight, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K = get_dim_size(activation, 0);

    for (int row = start[0]; row < end[0]; ++row)
    {
        float64 accumulator = 0.0f;
        const int base = row * K;

        for (int k = 0; k < K; k += 64)
        {
            const int5 ac = {k, 0, 0, 0, 0};
            const int5 wc = {base + k, 0, 0, 0, 0};
            accumulator = v_f32_mac_b(v_f32_ld_tnsr_b(ac, activation),
                                      v_f32_ld_tnsr_b(wc, weight),
                                      accumulator);
        }

        const int5 oc = {row, 0, 0, 0, 0};
        v_f32_st_tnsr_partial(oc, output, v_f32_reduce_add(accumulator), 0, 0);
    }
}
