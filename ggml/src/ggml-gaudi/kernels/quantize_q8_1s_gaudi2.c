// quantize_q8_1s_gaudi2.c — symmetric Q8_1 activation quantization WITH the
// per-block sum of the quantized values (D1, the Q4_K companion).
//
// x (f32, {K, n}) -> x_q (int8, {K, n}) + x_d (f32, {K/32, n}) + x_s (f32,
// {K/32, n}), one work item per (32-element block, column):
//
// amax = max |x[k, c]| in the block
//   d    = amax / 63                 (amax == 0 -> d = 0, q = 0)
//   q[k] = clamp(round(x[k,c] / d), -63, 63)
//   s    = sum of the q[k]           (the SX term of the affine Q4_K dot)
//
// The arithmetic is byte-for-byte the shipped ggml_quantize_q8_1: this kernel
// exists only because Q4_K is affine (`d*sc*q - dmin*m`), so its GEMV needs
// `sum_k x_q` over each 32-element sub-block -- one scalar per (block, column)
// -- to apply the min term, and computing it here costs one add per element
// instead of a second launch (the h21 lesson: a launch is ~0.5 ms/layer) or a
// ones-MAC in the GEMV (which would double the MAC count).
//
// The sum is over the QUANTIZED values, not the float input, so it is exactly
// consistent with the MAC's own operand: the correction is
// `w_m[row, s] * d_x[s, c] * sum(x_q)`, with no second rounding.
//
// 32 is Q4_K's sub-block size, so a Q4_K GEMV indexes x_d/x_s by its sub-block
// index directly. This kernel is only dispatched for Q4_K; every other type
// keeps the two-output quantizer and its schedule.
//
// Scalar loads/stores on purpose (as in the shipped quantizer): the per-block
// amax is a 32-lane reduction and the quantizer runs once over K elements
// while the GEMV behind it runs over N*K.
//
// Index space: dim0 = K/32, dim1 = n.

#include "sync_gaudi2.h"

void main(tensor x, tensor x_q, tensor x_d, tensor x_s, tensor mailbox, tensor dep_idx, tensor word)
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

            float sum = 0.0f;
            for (int i = 0; i < 32; ++i)
            {
                const int5  p  = {k0 + i, c, 0, 0, 0};
                float       q  = s_f32_ld_g(gen_addr(p, x)) * id;
                if (q > 63.0f)
                {
                    q = 63.0f;
                }
                if (q < -63.0f)
                {
                    q = -63.0f;
                }
                const char qi = s_convert_f32_to_i8(q, SW_RHNE);
                s_i8_st_g(gen_addr(p, x_q), qi);
                sum += (float) qi;
            }

            const int5 pb = {b, c, 0, 0, 0};
            s_f32_st_g(gen_addr(pb, x_d), d);
            s_f32_st_g(gen_addr(pb, x_s), sum);
        }
    }

    sync_publish(word);  // S11: announce this partition
}
