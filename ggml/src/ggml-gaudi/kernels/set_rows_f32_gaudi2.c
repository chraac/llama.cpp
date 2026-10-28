// set_rows_f32_gaudi2.c — KV-cache write, f32 rows -> f32 cache (P1b).
//
// Same contract as set_rows_f16, for caches that stay f32 (`-ctk f32`, and the
// f32 dst cases in test-backend-ops). No conversion: load, move, store.
//
//   src : {NC, nr}    f32
//   idx : {nr}        i64   (low 32 bits; see set_rows_f16)
//   dst : {NC, n_kv}  f32
//
// Index space: dim0 = 64-lane column blocks, dim1 = source rows.

#include "sync_gaudi2.h"

void main(tensor src, tensor idx, tensor dst, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NC = get_dim_size(dst, 0);

    for (int t = start[1]; t < end[1]; ++t)
    {
        const int row = s_i32_ld_g(gen_addr((int5) {2 * t, 0, 0, 0, 0}, idx));

        for (int c = start[0] * 64; c < end[0] * 64; c += 64)
        {
            const float64 v = v_f32_ld_tnsr_b((int5) {c, t, 0, 0, 0}, src);
            const int5    q = {c, row, 0, 0, 0};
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

    sync_publish(word);  // S11: announce this partition
}
