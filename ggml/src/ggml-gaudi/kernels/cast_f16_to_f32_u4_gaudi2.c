// cast_f16_to_f32_u4_gaudi2.c — f16 -> f32 with FOUR independent 64-element
// chains per work item.
//
//   src : {64, nb, n_tok} f16   dst : {64, nb, n_tok} f32
//
// Same operand contract, coordinates and conversion as the shipped
// cast_f16_to_f32_gaudi2.c (h726): a dim0=64 v_f16_ld_tnsr_b reads the line
// LINEARLY into the low 64 lanes (a 128-lane load over a dim0=128 descriptor
// de-interleaves), the high half is pad/next line and is discarded, and the
// matching 64-lane v_f32_st_tnsr stores linearly -- position-wise exact.
//
// The shipped body is latency-bound (~118 ns per work item: one dependent
// load -> convert -> store, h726). Here one work item owns FOUR consecutive
// nb blocks of the same token: the nb axis' index-space extent becomes
// ceil(nb / 4) and the item covers blocks 4*b + {0, 1, 2, 3}. The four loads
// are issued before the converts so their latencies overlap. The full/tail
// decision is hoisted outside the token loop so the full-item hot loop has
// no guard branch.
//
// Tail: an item whose trailing blocks pass nb skips them (no out-of-range
// store). nb is read from the input descriptor (get_dim_size reads 0 on
// outputs).
//
// Probe body: lives under kernels/tests/, own ELF, loaded by name.

#include "sync_gaudi2.h"

void main(tensor src, tensor dst, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int nb = get_dim_size(src, 1);  // 64-element blocks along tensor dim 1

    for (int b = start[0]; b < end[0]; ++b)
    {
        const int b0 = b * 4;

        if (b0 + 4 <= nb)
        {
            // full item: four independent 64-lane chains; issue all four
            // loads before the converts so the latencies overlap
            for (int c = start[1]; c < end[1]; ++c)
            {
                const int5 si0 = {0, b0 + 0, c, 0, 0};
                const int5 si1 = {0, b0 + 1, c, 0, 0};
                const int5 si2 = {0, b0 + 2, c, 0, 0};
                const int5 si3 = {0, b0 + 3, c, 0, 0};
                const half128 h0 = v_f16_ld_tnsr_b(si0, src);
                const half128 h1 = v_f16_ld_tnsr_b(si1, src);
                const half128 h2 = v_f16_ld_tnsr_b(si2, src);
                const half128 h3 = v_f16_ld_tnsr_b(si3, src);

                const float128 v0 = convert_half128_to_float128(h0, SW_LINEAR);
                const float128 v1 = convert_half128_to_float128(h1, SW_LINEAR);
                const float128 v2 = convert_half128_to_float128(h2, SW_LINEAR);
                const float128 v3 = convert_half128_to_float128(h3, SW_LINEAR);

                const int5 so0 = {0, b0 + 0, c, 0, 0};
                const int5 so1 = {0, b0 + 1, c, 0, 0};
                const int5 so2 = {0, b0 + 2, c, 0, 0};
                const int5 so3 = {0, b0 + 3, c, 0, 0};
                v_f32_st_tnsr(so0, dst, v0.v1);
                v_f32_st_tnsr(so1, dst, v1.v1);
                v_f32_st_tnsr(so2, dst, v2.v1);
                v_f32_st_tnsr(so3, dst, v3.v1);
            }
        }
        else
        {
            // partial tail item: skip blocks past nb (no out-of-range store)
            for (int c = start[1]; c < end[1]; ++c)
            {
                if (b0 + 0 < nb)
                {
                    const int5 si = {0, b0 + 0, c, 0, 0};
                    const float128 v = convert_half128_to_float128(v_f16_ld_tnsr_b(si, src), SW_LINEAR);

                    const int5 so = {0, b0 + 0, c, 0, 0};
                    v_f32_st_tnsr(so, dst, v.v1);
                }
                if (b0 + 1 < nb)
                {
                    const int5 si = {0, b0 + 1, c, 0, 0};
                    const float128 v = convert_half128_to_float128(v_f16_ld_tnsr_b(si, src), SW_LINEAR);

                    const int5 so = {0, b0 + 1, c, 0, 0};
                    v_f32_st_tnsr(so, dst, v.v1);
                }
                if (b0 + 2 < nb)
                {
                    const int5 si = {0, b0 + 2, c, 0, 0};
                    const float128 v = convert_half128_to_float128(v_f16_ld_tnsr_b(si, src), SW_LINEAR);

                    const int5 so = {0, b0 + 2, c, 0, 0};
                    v_f32_st_tnsr(so, dst, v.v1);
                }
                if (b0 + 3 < nb)
                {
                    const int5 si = {0, b0 + 3, c, 0, 0};
                    const float128 v = convert_half128_to_float128(v_f16_ld_tnsr_b(si, src), SW_LINEAR);

                    const int5 so = {0, b0 + 3, c, 0, 0};
                    v_f32_st_tnsr(so, dst, v.v1);
                }
            }
        }
    }
}
