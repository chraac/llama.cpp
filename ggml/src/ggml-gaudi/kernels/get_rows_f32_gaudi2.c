// get_rows_f32_gaudi2.c — GET_ROWS gather, f32 table -> f32 rows (h20).
//
// dst[r, t] = table[r, idx[t]]
//
//   table : {NC, nrows}  f32
//   idx   : {nr}         i32   (ggml_get_rows indices are I32)
//   dst   : {NC, nr}     f32
//
// The mirror of set_rows_f32_gaudi2.c with the two planes' roles swapped: the
// written row is the one the index names, so the table's row axis becomes the
// data-dependent dimension and the output's row axis is the work-item axis.
//
// Index space: dim0 = 64-lane column blocks, dim1 = output rows. The table load
// is clipped by the descriptor's dims[0] (the row width), so the tail block
// reads the table's pad value rather than the next row, and the store is
// predicated on the real width.
//
// Why this exists: on the 27B's decode graph GET_ROWS is the largest CPU-side
// byte mover (144 nodes, ~224 MB of gathered rows per token — the delta-net's
// recurrent/conv state slices plus the token embedding), and every one of them
// is a split between the device and the CPU tower.

// h1450 item 3: the MoE slot-gather host twin (tests/test-gaudi-moe-slot-twin.cpp)
// compiles this same source with the TPC intrinsics swapped under
// GAUDI_H1441_HOST_TWIN (the shared h1441 shim); the TPC build takes the
// sync_gaudi2.h branch.
#if defined(GAUDI_H1441_HOST_TWIN)
#include "../tests/h1441-host-twin-shim.h"
#else
#include "sync_gaudi2.h"
#endif

void main(tensor table, tensor idx, tensor dst, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NC = get_dim_size(table, 0);

    for (int t = start[1]; t < end[1]; ++t)
    {
        const int5 ti  = {t, 0, 0, 0, 0};
        const int  row = s_i32_ld_g(gen_addr(ti, idx));

        for (int c = start[0] * 64; c < end[0] * 64; c += 64)
        {
            const int5    p = {c, row, 0, 0, 0};
            const float64 v = v_f32_ld_tnsr_b(p, table);

            const int5 q    = {c, t, 0, 0, 0};
            const int  left = NC - c;
            if (left >= 64)
            {
                v_f32_st_tnsr(q, dst, v);
            }
            else
            {
                v_f32_st_tnsr_partial(q, dst, v, left - 1, 0);
            }
        }
    }

}
