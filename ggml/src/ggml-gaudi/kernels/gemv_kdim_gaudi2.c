// gemv_kdim_gaudi2.c — H3 probe: what does the kernel believe the weight's
// dim-0 extent is on silicon? (h3-oracle-notes §27.1, H3 — ruled out)
//
// gemv_f32 reads K from get_dim_size(weight, 0) — the VLM tensor-geometry
// query. This kernel writes that value to every output row so the host can
// compare it with the K it declared in the descriptor. If it differs, the fix
// is passing K as an SRF scalar (which also drops the VLM dependency).

void main(tensor activation, tensor weight, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int k = get_dim_size(weight, 0);

    for (int row = start[0]; row < end[0]; ++row)
    {
        const int5 oc = {row, 0, 0, 0, 0};
        v_f32_st_tnsr_partial(oc, output, (float) k, 0, 0);
    }
}
