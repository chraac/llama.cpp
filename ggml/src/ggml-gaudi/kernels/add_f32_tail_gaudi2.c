// add_f32_tail_gaudi2.c — elementwise ADD, f32, with a predicated tail store (h115/D16).
//
// The dense body (add_f32_gaudi2.c) stores whole 64-lane vectors, and the
// dispatch's `nelements % 64 != 0` predicate exists because the tensor unit
// does NOT clamp out-of-bounds lanes: h64 measured the 48-element
// alpha + ssm_dt.bias ADD writing 48 * 192 B past its output. (The dense
// body's header comment claiming a clamp is wrong and is corrected there.)
// That ADD therefore runs as 48 CPU splits per 27B token (h115 census: 768
// nodes / 16 graph dumps = 48, all on CPU; 1.250 ms = 25.8 us x 48, h96).
//
// This body is the dense loop with the last group stored through
// v_f32_st_tnsr_partial, which honours dim0 of its address (the GDN/tower
// contract). It is selected BY NAME for a non-multiple-of-64 same-shape ADD
// only; the dense path keeps its own ELF and its own schedule.
//
// Index space: dim0 = ceil(N / 64) work items, one float64 (64-lane) vector
// each -- identical to the dense body's glue geometry.
//
// The extent comes from input0: get_dim_size() reads 0 on OUTPUT tensors
// (the GDN kernel contract), and output is the only tensor whose dim0 we
// could otherwise ask for.

#include "sync_gaudi2.h"

void main(tensor input0, tensor input1, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int n    = get_dim_size(input0, 0);
    const int step = 64;  // float64 lanes

    for (int i = start[0] * step; i < end[0] * step; i += step)
    {
        const int5 coords = {i, 0, 0, 0, 0};
        const float64 v = v_f32_add_b(v_f32_ld_tnsr_b(coords, input0),
                                      v_f32_ld_tnsr_b(coords, input1));

        // only the last work item's group is short; every other item stores
        // the whole vector through the dense form
        const int left = n - i;
        if (left >= step)
        {
            v_f32_st_tnsr(coords, output, v);
        }
        else
        {
            // the 4th argument is the highest lane written (concat uses
            // `left - 1` the same way): lanes left..63 stay untouched
            v_f32_st_tnsr_partial(coords, output, v, left - 1, 0);
        }
    }
}
