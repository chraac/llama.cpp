// quantize_q8_1s_gaudi2.c — symmetric Q8_1 activation quantization WITH the
// per-block sum of the quantized values (D1, the Q4_K companion), vector form
// (K35).
//
// x (f32, {K, n}) -> x_q (int8, {K, n}) + x_d (f32, {K/32, n}) + x_s (f32,
// {K/32, n}), ONE WORK ITEM PER 256 ELEMENTS (8 blocks) of one column.
//
// amax = max |x[k, c]| in each 32-element block
//   d    = amax / 63                 (amax == 0 -> d = 0, q = 0)
//   q[k] = clamp(round(x[k,c] / d), -63, 63)      (round = RHNE)
//   s    = sum of the q[k]           (the SX term of the affine Q4_K dot)
//
// The sum is over the QUANTIZED values, not the float input, so it is exactly
// consistent with the MAC's own operand: the correction is
// `w_m[row, s] * d_x[s, c] * sum(x_q)`, with no second rounding. Here that is
// free of extra work in the arithmetic sense — the clamped f32 values ARE the
// int8 values (they are small integers, so the f32 sums are exact), and the
// per-block sum is one more lane-masked `v_f32_reduce_add`.
//
// Everything else is quantize_q8_1's vector form: four 64-lane loads per item,
// a lane-masked LUT reduce per 32-element block for the max (the f32 SHUFFLE
// cannot cross the 16-lane group, and the skewed-load alternative cannot fill
// the odd groups — see the h24 notes), one 256-lane convert, one i8 store.
// This variant costs two reduces per block (max + sum) against the base
// kernel's one, which is still ~11x the scalar form it replaces (the scalar
// kernel runs two 32-iteration loops plus the element-wise sum).
//
// Probed primitives: kernels/tests/k35_probe_test.cpp. `convert_float256_to_
// char256(v, SW_LINEAR | SW_RHNE)` keeps lane order (the default SWIZZLES) and
// matches the scalar SW_RHNE mode; `v_div_f32`/`v_reciprocal_f32` are the
// compiler's high-level vector divide and reciprocal.
//
// Index space: dim0 = ceil((K/32)/8) work items, dim1 = n. A short last item
// reads the descriptor pad value 0 past dims[0] (K20) and its stores are cut
// to the real extent.

#include "sync_gaudi2.h"

#define K35_BLOCKS_PER_ITEM 8

void main(tensor x, tensor x_q, tensor x_d, tensor x_s, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    // K comes from the only tensor whose geometry the kernel may read
    // (get_dim_size is an INPUT-tensor intrinsic; an output id returns 0).
    const int kdim = get_dim_size(x, 0);        // K
    const int nb   = kdim / 32;                 // 32-element blocks per column

    const uint64 lane = read_lane_id_4b_b();
    const uint64 m32  = (uint64) 32;

    for (int it = start[0]; it < end[0]; ++it)
    {
        const int b0     = it * K35_BLOCKS_PER_ITEM;
        const int blocks = (nb - b0) < K35_BLOCKS_PER_ITEM ? (nb - b0) : K35_BLOCKS_PER_ITEM;
        const int k0     = b0 * 32;

        for (int c = start[1]; c < end[1]; ++c)
        {
            float256 qv;   // per-lane x*id, clamped

            // ---- 4 quarters x 2 blocks: max, scale, reciprocal, sum -------
#define K35_QUARTER(Q)                                                            \
    {                                                                             \
        const int5    p  = {k0 + 64 * ((Q) - 1), c, 0, 0, 0};                     \
        const float64 xv = v_f32_ld_tnsr_b(p, x);                                 \
        const float64 ax = v_f32_abs_b(xv);                                       \
        /* lanes 0..31 = the low block of |x|, zero elsewhere, and the mirror */   \
        const float64 am_lo = v_f32_reduce_max(                                   \
            v_f32_sel_less_u32_b(lane, m32, ax, (float64) 0));                    \
        const float64 am_hi = v_f32_reduce_max(                                   \
            v_f32_sel_less_u32_b(lane, m32, (float64) 0, ax));                    \
        const float64 d_lo = v_f32_mul_b(am_lo, 1.0f / 63.0f);                    \
        const float64 d_hi = v_f32_mul_b(am_hi, 1.0f / 63.0f);                    \
        const float64 i_lo = v_f32_sel_eq_f32_b(am_lo, (float64) 0, (float64) 0,  \
                                                v_reciprocal_f32(d_lo));          \
        const float64 i_hi = v_f32_sel_eq_f32_b(am_hi, (float64) 0, (float64) 0,  \
                                                v_reciprocal_f32(d_hi));          \
        const float64 idv = v_f32_sel_less_u32_b(lane, m32, i_lo, i_hi);          \
        const float64 pu  = v_f32_max_b(v_f32_mul_b(xv, idv), -63.0f);            \
        const float64 pv  = v_f32_min_b(pu, 63.0f);                             \
        qv.v##Q = pv;                                                            \
        /* the block sums of the QUANTIZED values (exact: p is integral) */      \
        const float64 s_lo = v_f32_reduce_add(                                   \
            v_f32_sel_less_u32_b(lane, m32, pv, (float64) 0));                    \
        const float64 s_hi = v_f32_reduce_add(                                   \
            v_f32_sel_less_u32_b(lane, m32, (float64) 0, pv));                    \
        {                                                                        \
            const int5 pa = {b0 + 2 * ((Q) - 1), c, 0, 0, 0};                     \
            const int5 pb = {b0 + 2 * ((Q) - 1) + 1, c, 0, 0, 0};                 \
            if (b0 + 2 * ((Q) - 1) < nb)                                          \
            {                                                                     \
                v_f32_st_tnsr_partial(pa, x_d, d_lo, 0, 0);                       \
                v_f32_st_tnsr_partial(pa, x_s, s_lo, 0, 0);                       \
            }                                                                     \
            if (b0 + 2 * ((Q) - 1) + 1 < nb)                                      \
            {                                                                     \
                v_f32_st_tnsr_partial(pb, x_d, d_hi, 0, 0);                       \
                v_f32_st_tnsr_partial(pb, x_s, s_hi, 0, 0);                       \
            }                                                                     \
        }                                                                         \
    }

            K35_QUARTER(1)
            K35_QUARTER(2)
            K35_QUARTER(3)
            K35_QUARTER(4)
#undef K35_QUARTER

            // ---- 256 int8 values in one convert and one store ---------------
            const char256 q8 = convert_float256_to_char256(qv, SW_LINEAR | SW_RHNE);
            // back to f32 for the block sums: these ARE the int8 operands, so
            // the sums are exact (an f32 sum of integers below 2^24 is)
            const float256 qf = convert_char256_to_float256(q8, SW_LINEAR);

#define K35_SUM(Q)                                                                \
    {                                                                             \
        const float64 s_lo = v_f32_reduce_add(                                    \
            v_f32_sel_less_u32_b(lane, m32, qf.v##Q, (float64) 0));               \
        const float64 s_hi = v_f32_reduce_add(                                    \
            v_f32_sel_less_u32_b(lane, m32, (float64) 0, qf.v##Q));               \
        const int5 pa = {b0 + 2 * ((Q) - 1), c, 0, 0, 0};                         \
        const int5 pb = {b0 + 2 * ((Q) - 1) + 1, c, 0, 0, 0};                     \
        if (b0 + 2 * ((Q) - 1) < nb)                                              \
        {                                                                         \
            v_f32_st_tnsr_partial(pa, x_s, s_lo, 0, 0);                           \
        }                                                                         \
        if (b0 + 2 * ((Q) - 1) + 1 < nb)                                          \
        {                                                                         \
            v_f32_st_tnsr_partial(pb, x_s, s_hi, 0, 0);                           \
        }                                                                         \
    }
            K35_SUM(1)
            K35_SUM(2)
            K35_SUM(3)
            K35_SUM(4)
#undef K35_SUM

            const int5    pq   = {k0, c, 0, 0, 0};
            const int     want = blocks * 32;
            if (want == 256 && k0 + 256 <= kdim)
            {
                v_i8_st_tnsr(pq, x_q, q8);
            }
            else
            {
                const int n = (want < (kdim - k0) ? want : (kdim - k0)) - 1;
                if (n >= 0)
                {
                    v_i8_st_tnsr_partial(pq, x_q, q8, n, 0);
                }
            }
        }
    }

    sync_publish(word);  // S11: announce this partition
}
