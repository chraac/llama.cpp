// gemv_lddump_gaudi2.c — probe: dump the 64 lanes a weight load returns
// (h3-oracle-notes §27).
//
// out[row*64 + j] = lane j of the vector loaded at {0, row}. The host compares
// those 64 values with the staged weight buffer, which reveals exactly how the
// tensor unit maps lanes to elements under our launch (the sim and the HCK test
// core both map lane j -> element j; silicon under our launch does not).

void main(tensor activation, tensor weight, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    for (int row = start[0]; row < end[0]; ++row)
    {
        const int5 wc = {0, row, 0, 0, 0};
        const int5 oc = {row * 64, 0, 0, 0, 0};
        v_f32_st_tnsr(oc, output, v_f32_ld_tnsr_b(wc, weight));
    }
}
