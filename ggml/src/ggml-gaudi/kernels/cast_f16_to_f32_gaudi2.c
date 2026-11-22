// cast_f16_to_f32_gaudi2.c — f16 -> f32, the reverse of cast_f32_to_f16 (h721).
//
//   src : {64, nb, n_tok} f16   dst : {64, nb, n_tok} f32
//
// The device-side widen that replaces the MME seam's host round-trip: the MME
// stores C fp16 in device scratch; this body widens it in place on the device
// instead of d2h -> host f32 widen -> h2d.
//
// h726: 64 elements per work item, because a 128-lane v_f16_ld_tnsr_b over a
// dim0=128 descriptor DE-INTERLEAVES (low lane j = element 2j, high = 2j+1),
// while v_f32_st_tnsr stores linearly -- the h721 mismatch. A dim0=64 load
// reads the line linearly into the LOW 64 lanes (the high half is pad, or the
// next dim0 line, which is discarded), so one load + convert + one 64-lane
// store is position-wise exact: element i of src widens into element i of dst.

#include "sync_gaudi2.h"

void main(tensor src, tensor dst, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    for (int b = start[0]; b < end[0]; ++b)
    {
        for (int c = start[1]; c < end[1]; ++c)
        {
            // dim0 = 64: the line reads LINEARLY into the low 64 lanes; the
            // high half is pad (or the next dim0 line) and is dropped. The
            // store is the matching 64-lane line -- position-wise exact.
            const int5 si = {0, b, c, 0, 0};
            const float128 v = convert_half128_to_float128(v_f16_ld_tnsr_b(si, src), SW_LINEAR);

            const int5 so = {0, b, c, 0, 0};
            v_f32_st_tnsr(so, dst, v.v1);
        }
    }
}
