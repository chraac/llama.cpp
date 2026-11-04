// ssm_conv_f32_gaudi2.c — GGML_OP_SSM_CONV, f32 (h54).
//
//   in  : conv_x {NCS, DH, NS} f32          NCS = d_conv - 1 + n_t
//         weight {DC, DH} f32               DC = d_conv (generic, not 4)
//   out : {DH, n_t, NS} f32
//
// out[ch, t, s] = sum_{k = 0 .. DC-1} conv_x[k + t, ch, s] * weight[k, ch]
//
// Mirrors ggml-cpu/ops.cpp's ggml_compute_forward_ssm_conv_f32 exactly: same
// ascending tap order, same float accumulator, one FMA per tap (the CPU loop's
// `sumf += s*c`; the reference comment says the sum is deliberately float, not
// double).
//
// Vector axis: the 64 lanes are *channels*, so the operands are declared as
// transposed views — conv_x {DH, NCS, NS} with element strides
// {NCS, 1, NCS*DH}, weight {DH, DC} with {DC, 1}. A 64-lane load at
// (channel_block, tap + t, s) then gathers 64 channels at once instead of
// walking the token axis. Output is dense {DH, n_t, NS}, so the 64-lane
// accumulator stores straight back.
//
// Index space: dim0 = ceil(DH / 64), dim1 = n_t, dim2 = NS.

#include "sync_gaudi2.h"

void main(tensor conv_x, tensor weight, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int dh = get_dim_size(conv_x, 0);  // d_inner (channel axis of the view)
    const int dc = get_dim_size(weight, 1);  // d_conv, generic (weight is {DH, DC})

    for (int i3 = start[2]; i3 < end[2]; i3++)
    {
        for (int i2 = start[1]; i2 < end[1]; i2++)
        {
            for (int i0 = start[0]; i0 < end[0]; i0++)
            {
                const int base = i0 * 64;

                float64 acc = 0.0f;
                for (int k = 0; k < dc; k++)
                {
                    const int5 sc = {base, k + i2, i3, 0, 0};
                    const int5 wc = {base, k, 0, 0, 0};
                    acc = v_f32_mac_b(v_f32_ld_tnsr_b(sc, conv_x), v_f32_ld_tnsr_b(wc, weight), acc);
                }

                const int5 oc   = {base, i2, i3, 0, 0};
                const int  left = dh - base;
                if (left >= 64)
                {
                    v_f32_st_tnsr(oc, out, acc);
                }
                else
                {
                    v_f32_st_tnsr_partial(oc, out, acc, left - 1, 0);
                }
            }
        }
    }

}
