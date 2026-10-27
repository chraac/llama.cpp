// quantize_q8_1_gaudi2.c — symmetric Q8_1 activation quantization (Q2).
//
// x (f32, K) -> x_q (int8, K) + x_d (f32, K/32), one work item per 32-element
// block:
//
//   amax = max |x[k]| in the block
//   d    = amax / 127                (amax == 0 -> d = 0, q = 0)
//   q[k] = clamp(round(x[k] / d), -127, 127)
//
// The clamp is +/-127 on purpose and must never be widened to -128: an int8
// -128 squares to 16384, two of those overflow the int16 accumulator that the
// Q8_0 GEMV widens per block (h4-oracle-notes §11), and the corruption is
// silent. ggml's own quantizer clamps the same way.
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
// Index space: dim0 = K/32.

void main(tensor x, tensor x_q, tensor x_d)
{
    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    for (int b = start[0]; b < end[0]; ++b)
    {
        const int k0 = b * 32;

        float amax = 0.0f;
        for (int i = 0; i < 32; ++i)
        {
            const int5 p = {k0 + i, 0, 0, 0, 0};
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

        const float d  = amax / 127.0f;
        const float id = amax != 0.0f ? 1.0f / d : 0.0f;

        for (int i = 0; i < 32; ++i)
        {
            const int5 p = {k0 + i, 0, 0, 0, 0};
            float      q = s_f32_ld_g(gen_addr(p, x)) * id;
            if (q > 127.0f)
            {
                q = 127.0f;
            }
            if (q < -127.0f)
            {
                q = -127.0f;
            }
            s_i8_st_g(gen_addr(p, x_q), s_convert_f32_to_i8(q, SW_RHNE));
        }

        const int5 pb = {b, 0, 0, 0, 0};
        s_f32_st_g(gen_addr(pb, x_d), d);
    }
}
