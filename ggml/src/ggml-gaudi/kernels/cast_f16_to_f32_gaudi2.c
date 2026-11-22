// cast_f16_to_f32_gaudi2.c — f16 -> f32, the reverse of cast_f32_to_f16 (h721).
//
//   src : {N, n_tok} f16   dst : {N, n_tok} f32
//
// The device-side widen that replaces the MME seam's host round-trip: the MME
// stores C fp16 in device scratch; this body widens it in place on the device
// instead of d2h -> host f32 widen -> h2d. 128 elements per work item, one
// f16 load (`ld_tnsr unpack`) + convert + one f32 store, same tiling as the
// f32->f16 producer; the pad value covers a partial last block on the load and
// the store is clipped by the tensor unit.

#include "sync_gaudi2.h"

void main(tensor src, tensor dst, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    for (int b = start[0]; b < end[0]; ++b)
    {
        const int k0 = b * 128;

        for (int c = start[1]; c < end[1]; ++c)
        {
            // 128 halfs load as one half128 (ld_tnsr unpack); convert gives a
            // float128 whose two 64-lane float64 halves store at k0 and k0+64
            // (v_f32_st_tnsr takes one 64-lane vector, so store both).
            const int5 si = {k0, c, 0, 0, 0};
            const float128 v = convert_half128_to_float128(v_f16_ld_tnsr_b(si, src), SW_LINEAR);

            const int5 lo = {k0, c, 0, 0, 0};
            const int5 hi = {k0 + 64, c, 0, 0, 0};
            v_f32_st_tnsr(lo, dst, v.v1);
            v_f32_st_tnsr(hi, dst, v.v2);
        }
    }
}
