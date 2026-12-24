// moe_slot_gather_gaudi2.c — h1450 item 3: device-side expert gather for the
// static-slot MoE template (decode F8 MUL_MAT_ID).
//
// One launch copies every slot's expert slice from the rule-A mapped F8 plane
// into the compact per-slot buffers the MME and the epilogue read, with the
// expert ids read on the device (no host read-back and no index array):
//
//   plane  : {NC, n_as*N}   f32 view of the F8 expert plane (NC = K/4 f32
//                           columns; table row e*N + r is expert e's row r at
//                           byte offset (e*N + r)*K — the view is exact because
//                           K is a multiple of 4)
//   ids    : {n_used}       i32, slot s's expert id (-1 = skipped slot)
//   rm_in  : {N, n_as}      f32 row_mult table (row e = expert e)
//   ws_in  : {N, n_as}      f32 weight-scale table (per_channel_expert)
//   w_out  : {NC, n_used*N} f32 compact weights (slot s at rows s*N..s*N+N-1)
//   rm_out : {N, n_used}    f32 compact row_mult (slot s at column s)
//   ws_out : {N, n_used}    f32 compact weight scale (slot s at column s)
//
// Index space: dim0 = N rows (partitioned across the TPCs), dim1 = n_used
// slots. dim1 > 1 keeps the launcher on its 24-part path (cols <= 1 would take
// the decode partition rule: decode_parts = 16 on a small graph, and the
// S13 chunk diet at 8 items/partition), so all 24 TPCs share the rows; the
// partition cap is min(24, N) = 24 on both real shapes (N = 512 / 2048).
//
// The slot is skipped (e < 0) by writing zeros into its weight rows and its
// row_mult / weight-scale entries: 0 * 0 * x_scale makes the epilogue result
// zero (+0 value; the sign of zero through the MME is h1450 item 5).
//
// Byte-exact: rows are moved as f32 lanes with no arithmetic, so every byte
// of the F8 plane (including byte patterns that form NaN / subnormal f32) is
// preserved.
//
// Why not the existing ggml_get_rows_f32 over the same f32 view: that body's
// item is one 64-lane block (table dim0 = NC), so the launcher can partition
// only its dim0 = ceil(NC/64) column blocks — at most 8 TPCs on gate/up
// (K = 2048) and 2 on down (K = 512) — and 32,768 single-block items/op make
// the copy latency-bound there (h1450 item 3 estimate: ~14.5 ms/token against
// ~2.4 ms/token here). This body instead puts the row on dim0 so every TPC
// gets work, and the 64-lane column loop inside a row item also exposes the
// NC/64 independent blocks per row.
//
// h1450: the host twin (tests/test-gaudi-moe-slot-twin.cpp) compiles this same
// source with the TPC intrinsics swapped under GAUDI_H1441_HOST_TWIN.

#if defined(GAUDI_H1441_HOST_TWIN)
#include "../tests/h1441-host-twin-shim.h"
#else
#include "sync_gaudi2.h"
#endif

void main(tensor plane, tensor ids, tensor rm_in, tensor ws_in,
          tensor w_out, tensor rm_out, tensor ws_out,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NC = get_dim_size(plane, 0);
    const int N  = get_dim_size(rm_in, 0);

    for (int s = start[1]; s < end[1]; ++s)
    {
        const int e = s_i32_ld_g(gen_addr((int5) {s, 0, 0, 0, 0}, ids));

        for (int r = start[0]; r < end[0]; ++r)
        {
            const int dst_row = s * N + r;
            for (int c = 0; c < NC; c += 64)
            {
                float64 v;
                if (e < 0)
                {
                    v = (float64) 0;
                }
                else
                {
                    v = v_f32_ld_tnsr_b((int5) {c, e * N + r, 0, 0, 0}, plane);
                }
                const int5 q    = {c, dst_row, 0, 0, 0};
                const int  left = NC - c;
                if (left >= 64)
                {
                    v_f32_st_tnsr(q, w_out, v);
                }
                else
                {
                    v_f32_st_tnsr_partial(q, w_out, v, left - 1, 0);
                }
            }
        }

        // row_mult and weight-scale rows for this partition's rows, in 64-row
        // blocks: the partial store clips to the partition's range, so any
        // partition split is exact.
        for (int r0 = start[0]; r0 < end[0]; r0 += 64)
        {
            const int  rem  = end[0] - r0;
            const int  last = (rem >= 64 ? 64 : rem) - 1;
            const int5 q    = {r0, s, 0, 0, 0};
            float64    vm;
            float64    vw;
            if (e < 0)
            {
                vm = (float64) 0;
                vw = (float64) 0;
            }
            else
            {
                vm = v_f32_ld_tnsr_b((int5) {r0, e, 0, 0, 0}, rm_in);
                vw = v_f32_ld_tnsr_b((int5) {r0, e, 0, 0, 0}, ws_in);
            }
            v_f32_st_tnsr_partial(q, rm_out, vm, last, 0);
            v_f32_st_tnsr_partial(q, ws_out, vw, last, 0);
        }
    }
}
