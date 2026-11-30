// ssm_conv_f32_gaudi2.c — GGML_OP_SSM_CONV, f32, d_conv == 4 (h1180).
//
//   sx  : {d_conv - 1 + n_t, d_inner, n_s} f32   the conv-state | qkv concat
//   w   : {d_conv, d_inner}                f32   the depthwise conv weight
//   dst : {d_inner, n_t, n_s}              f32
//
//   dst[c, t, s] = sum_{k=0..3} sx[t + k, c, s] * w[k, c]
//
// The input's dim0 is TIME and the output's dim0 is CHANNEL, so this is a
// transpose as well as a depthwise conv. The tensor unit only lanes along dim0
// (and does not walk a non-unit dim0 stride — h54 card proof, "63 of 64 lanes
// read 0"), so sx is read as 16 channel-row registers, each carrying the
// 16-time window t0..t0+15 of ONE channel (dim0-contiguous). A 16x16 register
// transpose — the shuffle_transpose_f32 encoding: v_f32_shuffle_b broadcasts
// source column j inside every 16-lane group, v_f32_sel_eq_u32_b places row i
// into lane i — turns that into, for each output time, a vector whose lanes are
// the 16 channels. The four tap vectors are combined with the weight columns
// (the same shuffle/select gather applied to the weight rows, whose dim0 is the
// four taps) and stored back along dst's dim0 (channels).
//
// Index space: dim0 = channel blocks of CH=8, dim1 = sequence. Tokens are
// walked inside in blocks of TB=4 (the 4 outputs of a block need the 7 loaded
// time lanes t0..t0+6). d_conv is fixed at 4 by the dispatch gate (the loop
// books are unrolled statically, so no runtime-length register array).
//
// h1180 build 2: the first body was the same transpose at CH=16 (a full 16x16
// register tile) and spilled 2304 B VLM at 41 VRF. CH=8 carries 8 source rows,
// 7 columns and 4 weight vectors -- about 19 live vectors -- and costs the same
// transpose ops per element (a full 16-row tile pays the select for all 16
// rows whether or not 8 of them are stored).
//
// Falsifier this body answers (plan item 1): 0 VLM, IRF within the shipped
// band, no `exceeds LUT cache capacity`. The live set is some 27 vectors
// (16 window rows + 7 transposed columns + 4 weight columns), the same shape
// the shipped 16x16 transpose body carries.

#include "sync_gaudi2.h"

#define CH 8              // channels per work item (half a lane group)
#define TB 4              // output tokens per inner block
#define NC 4              // d_conv, fixed by the dispatch gate
#define NCOL (TB + NC - 1)  // transposed time columns needed per block

void main(tensor sx, tensor w, tensor dst, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int ncs = get_dim_size(sx, 0);       // d_conv - 1 + n_t
    const int nr  = get_dim_size(sx, 1);       // d_inner
    const int n_t = ncs - (NC - 1);            // tokens per sequence

    const uint64 lane = read_lane_id_4b_b();

    for (int i3 = start[1]; i3 < end[1]; ++i3)
    {
        for (int b = start[0]; b < end[0]; ++b)
        {
            const int c0 = b * CH;
            const int wm = (nr - c0 < CH) ? (nr - c0) : CH;  // channels to store

            // weight: w[k, c0..c0+7] as four channel-lane vectors. The weight
            // row load puts the four taps in lanes 0..3 (dim0 == d_conv); lanes
            // past dim0 read padding, which the shuffle never selects.
            float64 wr[CH];
            #pragma unroll
            for (int i = 0; i < CH; ++i)
            {
                const int rr = (c0 + i < nr) ? (c0 + i) : (nr - 1);
                wr[i] = v_f32_ld_tnsr_b((int5) {0, rr, 0, 0, 0}, w);
            }
            float64 wv[NC];
            #pragma unroll
            for (int k = 0; k < NC; ++k)
            {
                const int      d   = 0x80 | (k & 7) | ((k & 8) << 2);
                const uchar256 dir = (uchar256) d;
                float64 acc = v_f32_shuffle_b(wr[0], dir, 0, (float64) 0.0f);
                #pragma unroll
                for (int i = 1; i < CH; ++i)
                {
                    const float64 sh = v_f32_shuffle_b(wr[i], dir, 0, (float64) 0.0f);
                    acc = v_f32_sel_eq_u32_b(lane, (uint64) i, sh, acc);
                }
                wv[k] = acc;
            }

            for (int t0 = 0; t0 < n_t; t0 += TB)
            {
                const int nb = (n_t - t0 < TB) ? (n_t - t0) : TB;

                // CH channel rows, lanes 0..15 = time t0..t0+15 of that channel
                float64 sr[CH];
                #pragma unroll
                for (int i = 0; i < CH; ++i)
                {
                    const int rr = (c0 + i < nr) ? (c0 + i) : (nr - 1);
                    sr[i] = v_f32_ld_tnsr_b((int5) {t0, rr, i3, 0, 0}, sx);
                }

                // columns j = 0..NCOL-1: lane i = sx[t0 + j, c0 + i]
                float64 col[NCOL];
                #pragma unroll
                for (int j = 0; j < NCOL; ++j)
                {
                    const int      d   = 0x80 | (j & 7) | ((j & 8) << 2);
                    const uchar256 dir = (uchar256) d;
                    float64 acc = v_f32_shuffle_b(sr[0], dir, 0, (float64) 0.0f);
                    #pragma unroll
                    for (int i = 1; i < CH; ++i)
                    {
                        const float64 sh = v_f32_shuffle_b(sr[i], dir, 0, (float64) 0.0f);
                        acc = v_f32_sel_eq_u32_b(lane, (uint64) i, sh, acc);
                    }
                    col[j] = acc;
                }

                // the four-tap dot, in the CPU op's accumulation order
                #pragma unroll
                for (int t = 0; t < TB; ++t)
                {
                    if (t < nb)
                    {
                        float64 o = v_f32_mul_b(col[t], wv[0]);
                        #pragma unroll
                        for (int k = 1; k < NC; ++k)
                        {
                            o = v_f32_add_b(o, v_f32_mul_b(col[t + k], wv[k]));
                        }
                        v_f32_st_tnsr_partial((int5) {c0, t0 + t, i3, 0, 0}, dst, o, wm - 1, 0);
                    }
                }
            }
        }
    }
}
