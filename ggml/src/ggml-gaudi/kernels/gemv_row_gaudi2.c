// gemv_row_gaudi2.c — H2 probe: is v_f32_st_tnsr_partial writing the element
// the host thinks it is on silicon? (h3-oracle-notes §27.1, H2 — ruled out)
//
// Same tensor signature, index space and output-store form as gemv_f32, but no
// loads and no math: every work item stores its own row index. In the
// simulator out[row] == row; if silicon disagrees, the partial-store path
// (lane/offset encoding) diverges from sim — and the block-GEMV rewrite
// (one full v_f32_st_tnsr per 64 rows) is the fix.

void main(tensor activation, tensor weight, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    for (int row = start[0]; row < end[0]; ++row)
    {
        const int5 oc = {row, 0, 0, 0, 0};
        v_f32_st_tnsr_partial(oc, output, (float) row, 0, 0);
    }
}
