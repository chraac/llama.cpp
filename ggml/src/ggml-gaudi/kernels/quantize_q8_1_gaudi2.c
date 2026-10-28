// quantize_q8_1_gaudi2.c — symmetric Q8_1 activation quantization (Q2).
//
// x (f32, {K, n}) -> x_q (int8, {K, n}) + x_d (f32, {K/32, n}), one work item
// per (32-element block, column):
//
// amax = max |x[k, c]| in the block
//   d    = amax / 63                 (amax == 0 -> d = 0, q = 0)
//   q[k] = clamp(round(x[k,c] / d), -63, 63)
//
// The 7-bit range is what sets the Q8_0 GEMV's 4-deep int16 MAC cadence
// (4 * 127 * 63 = 32004 <= INT16_MAX) — see gemv_q8_0_lanes_gaudi2.c. Never
// widen either operand: at 8 bits only two products fit, and at int8 -128 a
// single product already costs 16384.
//
// n is the batch/token axis (K16): index-space dim1, so one launch quantizes
// every column of a prefill batch.
//
// Semantics follow ggml's quantize_row_q8_1_ref (d = amax/127, id = 1/d,
// round to nearest) except that the scale is kept in f32 rather than narrowed
// to fp16, and the round is RHNE, so this differs from the CPU reference only
// on exact .5 ties.
//
// Scalar loads/stores on purpose: the per-block amax is a 32-lane reduction,
// and the quantizer runs once per launch over K elements while the GEMV
// behind it runs over N*K — a shuffle-tree or LUT reduction would cost more
// instructions than it saves, and a lookup-based reduce would drag the LUT
// tables into a kernel that otherwise has no cross-lane operations at all.
//
// Index space: dim0 = K/32, dim1 = n.

#include "sync_gaudi2.h"

void main(tensor x, tensor x_q, tensor x_d, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    for (int b = start[0]; b < end[0]; ++b)
    {
        const int k0 = b * 32;

        for (int c = start[1]; c < end[1]; ++c)
        {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i)
            {
                const int5 p = {k0 + i, c, 0, 0, 0};
                float      v = s_f32_ld_g(gen_addr(p, x));
                if (v < 0.0f)
                {
                    v = -v;
                }
                if (v > amax)
                {
                    amax = v;
                }
            }

            const float d  = amax / 63.0f;
            const float id = amax != 0.0f ? 1.0f / d : 0.0f;

            for (int i = 0; i < 32; ++i)
            {
                const int5 p = {k0 + i, c, 0, 0, 0};
                float      q = s_f32_ld_g(gen_addr(p, x)) * id;
                if (q > 63.0f)
                {
                    q = 63.0f;
                }
                if (q < -63.0f)
                {
                    q = -63.0f;
                }
                s_i8_st_g(gen_addr(p, x_q), s_convert_f32_to_i8(q, SW_RHNE));
            }

            const int5 pb = {b, c, 0, 0, 0};
            s_f32_st_g(gen_addr(pb, x_d), d);
        }
    }

    sync_publish(word);  // S11: announce this partition
}
