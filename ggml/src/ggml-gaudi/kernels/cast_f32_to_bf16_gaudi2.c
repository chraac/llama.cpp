// cast_f32_to_bf16_gaudi2.c — f32 activation -> bf16, the producer for
// gemv_bf16a (K3).
//
//   src : {K, n} f32      dst : {K, n} bf16
//
// 128 elements per work item: two 64-lane f32 loads, one RNE float128 -> bf16
// convert, one 256 B store. The tail block past dims[0] loads the pad value (0)
// and the store is clipped by the tensor unit (K20), so K % 128 != 0 is safe.
//
// It exists because converting inside the GEMV would re-pay the cost the wide
// MAC removes: the row kernel re-reads the activation for every output row,
// while this launch converts it once (K/128 work items against the GEMV's N
// rows).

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
            v_bf16_st_tnsr(st, dst, convert_float128_to_bfloat128(v, SW_LINEAR));
        }
    }

    sync_publish(word);  // S11: announce this partition
}
