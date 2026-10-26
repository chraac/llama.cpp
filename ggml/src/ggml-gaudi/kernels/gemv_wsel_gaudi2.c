// gemv_wsel_gaudi2.c — probe: does the weight tensor's dim-1 coordinate carry
// the row index when there is no k-loop? (h3-oracle-notes §27)
//
// Same index space as gemv_f32 (one work item per output row) but a single
// 64-lane load at {0, row} and no inner loop: out[row] = sum of the 64 lanes
// starting at element 0 of row `row`. With the probe data (w[k,row] = row) the
// expected result is 64*row for K >= 64; a constant result means the dim-1
// coordinate is not the row (the nested-loop / coordinate-register bug).

void main(tensor activation, tensor weight, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    for (int row = start[0]; row < end[0]; ++row)
    {
        const int5 wc = {0, row, 0, 0, 0};
        const int5 oc = {row, 0, 0, 0, 0};
        v_f32_st_tnsr_partial(oc, output, v_f32_reduce_add(v_f32_ld_tnsr_b(wc, weight)), 0, 0);
    }
}
