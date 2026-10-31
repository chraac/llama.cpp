// cast_f32_to_f16_gaudi2.c — f32 activation -> f16, the producer for
// gemv_f16a (K15).
//
//   src : {K, n} f32      dst : {K, n} f16
//
// gemv_bf16a's producer with an f16 destination (`convert_float128_to_half128`).
// Same 128 elements per work item, same tail behaviour: the pad value covers a
// partial last block on the load and the store is clipped by the tensor unit.

#include "sync_gaudi2.h"

void main(tensor src, tensor dst, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    for (int b = start[0]; b < end[0]; ++b)
    {
        const int k0 = b * 128;

        for (int c = start[1]; c < end[1]; ++c)
        {
            const int5 lo_i = {k0, c, 0, 0, 0};
            const int5 hi_i = {k0 + 64, c, 0, 0, 0};

            float128 v;
            v.v1 = v_f32_ld_tnsr_b(lo_i, src);
            v.v2 = v_f32_ld_tnsr_b(hi_i, src);

            const int5 st = {k0, c, 0, 0, 0};
            v_f16_st_tnsr(st, dst, convert_float128_to_half128(v, SW_LINEAR));
        }
    }

    sync_publish(word);  // S11: announce this partition
}
