// cast_f32_to_bf16_u2_gaudi2.c — f32 activation -> bf16, two independent
// 128-element groups per work item.
//
//   src : {K, n} f32      dst : {K, n} bf16
//
// Same operand contract, coordinates and conversion as the shipped
// cast_f32_to_bf16_gaudi2.c: each 128-element group is two 64-lane f32 loads
// (lo at k0, hi at k0 + 64), one RNE float128 -> bf16 convert, one 256 B
// store. Here one work item owns two consecutive 128-element groups: the
// dim0 index-space extent becomes ceil(K / 256) and the item covers
// [k0, k0 + 256) with k0 = b * 256. The four 64-lane loads are issued before
// the two converts so their latencies overlap. The full/tail decision is
// hoisted outside the column loop so the full-item hot loop has no guard
// branch.
//
// Tail: a second group that starts at or past dims[0] is skipped (no store).
// Within a kept group the shipped tail contract holds: lanes past dims[0]
// load the pad value 0 and the store is clipped by the tensor unit (K20), so
// K % 128 != 0 is safe. K is read from the input descriptor (get_dim_size
// reads 0 on outputs).
//
// Probe body: lives under kernels/tests/, own ELF, loaded by name.

#include "sync_gaudi2.h"

void main(tensor src, tensor dst, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K = get_dim_size(src, 0);

    for (int b = start[0]; b < end[0]; ++b)
    {
        const int k0 = b * 256;

        if (k0 + 128 < K)
        {
            // full item: two independent 128-element groups; issue all four
            // 64-lane loads before the two converts
            for (int c = start[1]; c < end[1]; ++c)
            {
                const int5 lo0_i = {k0,       c, 0, 0, 0};
                const int5 hi0_i = {k0 + 64,  c, 0, 0, 0};
                const int5 lo1_i = {k0 + 128, c, 0, 0, 0};
                const int5 hi1_i = {k0 + 192, c, 0, 0, 0};

                const float64 l00 = v_f32_ld_tnsr_b(lo0_i, src);
                const float64 l01 = v_f32_ld_tnsr_b(hi0_i, src);
                const float64 l10 = v_f32_ld_tnsr_b(lo1_i, src);
                const float64 l11 = v_f32_ld_tnsr_b(hi1_i, src);

                float128 v0;
                v0.v1 = l00;
                v0.v2 = l01;
                float128 v1;
                v1.v1 = l10;
                v1.v2 = l11;

                const int5 st0 = {k0,       c, 0, 0, 0};
                const int5 st1 = {k0 + 128, c, 0, 0, 0};
                v_bf16_st_tnsr(st0, dst, convert_float128_to_bfloat128(v0, SW_LINEAR));
                v_bf16_st_tnsr(st1, dst, convert_float128_to_bfloat128(v1, SW_LINEAR));
            }
        }
        else
        {
            // tail: only the first 128-element group starts below K
            for (int c = start[1]; c < end[1]; ++c)
            {
                const int5 lo_i = {k0,      c, 0, 0, 0};
                const int5 hi_i = {k0 + 64, c, 0, 0, 0};

                float128 v;
                v.v1 = v_f32_ld_tnsr_b(lo_i, src);
                v.v2 = v_f32_ld_tnsr_b(hi_i, src);

                const int5 st = {k0, c, 0, 0, 0};
                v_bf16_st_tnsr(st, dst, convert_float128_to_bfloat128(v, SW_LINEAR));
            }
        }
    }
}
