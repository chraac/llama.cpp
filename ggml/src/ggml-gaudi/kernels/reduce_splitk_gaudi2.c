// reduce_splitk_gaudi2.c — sum the split-K partials (K22).
//
//   partial : {N, S, n} f32   from gemv_q8_0_lanes_splitk4
//   out     : {N, n}    f32   out[row, c] = sum_s partial[row, s, c]
//
// One work item per 64-lane row chunk, so the cost is N*S floats read and N
// written: 64 KB read at N=4096/S=4, i.e. under 1 % of the 62 MB the GEMV
// streams. It is a separate launch because the split-K kernel is per-partition
// parallel and the partials of one row live in S different items.
//
// S is a compile-time constant, matching the split-K kernel it pairs with.

#include "sync_gaudi2.h"

#ifndef SPLITK_S
#define SPLITK_S 4
#endif

void main(tensor partial, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int N = get_dim_size(out, 0);  // real rows

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row = rb * 64;
        const int left = N - row;

        for (int c = start[1]; c < end[1]; ++c)
        {
            float64 acc = (float64) 0;
            for (int s = 0; s < SPLITK_S; ++s)
            {
                const int5 p = {row, s, c, 0, 0};
                acc = v_f32_add_b(acc, v_f32_ld_tnsr_b(p, partial));
            }
            const int5 o = {row, c, 0, 0, 0};
            if (left >= 64)
            {
                v_f32_st_tnsr(o, out, acc);
            }
            else if (left > 0)
            {
                v_f32_st_tnsr_partial(o, out, acc, left - 1, 0);
            }
        }
    }

    sync_publish(word);  // S11: announce this partition
}
