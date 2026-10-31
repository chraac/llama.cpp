// gemv_q4_k_lanes_tok_gaudi2.c — Q4_K lanes GEMV with token tiling (K36).
//
// Same operands, index space and arithmetic as `gemv_q4_k_lanes`, but the loop
// nest is transposed: the launcher partitions only dim0, so one work item covers
// every column of its 256-row block. The untiled kernel therefore re-issues the
// whole weight plane per column — m=4096/k=14336 measured 868.96 us at n=8 and
// 47.35 ms at n=512 against Q4_0's 564.03 / 35.44 (h23 perf log), and Q4_0's
// tile took the same shape 939.6 -> 724.4 us at n=8 and 45.29 -> 37.67 ms at
// n=512 (K24, h4-notes §25.3).
//
// Here K2_TOK columns advance together: one weight load, one nibble unpack and
// one affine plane load feed K2_TOK MACs, each with its own activation
// broadcasts and its own int32 accumulator. Q4_K costs one more plane than
// Q4_0 (w_m, the per-(row, sub-block) min) and one more multiply per chunk in
// the post-MAC line, so the register budget — not the loop — is the design
// question: the product K2_TOK x K2_UJ has to stay inside the file (h24 notes;
// Q8_0's tiled loop was already load-issue bound at 4x4).
//
// The affine line per (column, 64-lane chunk):
//
//     acc += ( bs * w_d - w_m * SX ) * x_d
//
// with SX the column's per-sub-block sum of the quantized activation (the
// quantizer's third output). bs is the int32 MAC accumulator widened; w_d/w_m
// are fp16 planes widened once per block; x_d and SX are scalar broadcasts.
//
// Dispatch: only when there are at least K2_TOK columns, because the last tile
// clamps dead lanes onto the last real column (recomputing it into an
// accumulator that is not stored). Q4_K stays out of split-K.
//
// Index space: dim0 = NP/256 row blocks, dim1 = n columns. Stores are clipped
// to the output descriptor's dims[0] by the tensor unit (K20), so only the
// column tail is predicated.

#ifndef K2_TOK
#define K2_TOK 4
#endif

#ifndef K2_UJ
#define K2_UJ 4
#endif

#include "sync_gaudi2.h"

#if K2_TOK != 2 && K2_TOK != 4
#error "K2_TOK must be 2 or 4"
#endif

#if K2_UJ != 2 && K2_UJ != 4 && K2_UJ != 8
#error "K2_UJ must be 2, 4 or 8"
#endif

// Weight load + nibble unpack for iteration jj of a 32-element sub-block,
// shared by every column in the tile. Q4_K codes are raw (0..15): no zero
// point, so the plain x2 form.
#define TOK_W_LOAD(jj)                                                        \
    const int5   j_wp = {(m0 + (jj)) * NP + row0, 0, 0, 0, 0};                \
    const char256 j_packed = v_i8_ld_tnsr_b(j_wp, w_q);                       \
    const char256 j_wlo = v_i8_and_b(j_packed, 0x0F);                         \
    const char256 j_whi = v_i8_and_b(v_i8_shr_b(j_packed, 4), 0x0F);

// Extra MACs for the columns beyond the first.
#if K2_TOK == 2
#define TOK_MAC_EXTRA(jj) TOK_MAC(1, jj)
#else
#define TOK_MAC_EXTRA(jj) TOK_MAC(1, jj) TOK_MAC(2, jj) TOK_MAC(3, jj)
#endif

// One column's contribution: two activation broadcasts and one x2 MAC.
#define TOK_MAC(t, jj)                                                        \
    {                                                                         \
        const char256 t_xl = v_i8_ld_g(gen_addr(xl##t, x_q));                 \
        const char256 t_xh = v_i8_ld_g(gen_addr(xh##t, x_q));                 \
        xl##t[0] += 1;                                                        \
        xh##t[0] += 1;                                                        \
        ia##t = v_i8_mac_x2_b(t_xl, j_wlo, t_xh, j_whi, ia##t);               \
    }

// Widen one column's accumulator and fold the affine min term + activation
// scale into its four 64-lane chunks. v_f32_mac_b(a, b, c) = a*b + c: the
// accumulator is LAST (the Q4_0/Q6_K order, not FA's `mac(acc, x, y)`).
#define TOK_FOLD(t)                                                            \
    {                                                                          \
        const float256 t_bs = convert_int256_to_float256(ia##t, SW_LINEAR);    \
        const float64  t_sx = sx##t;                                           \
        const float64  t_xd = xs##t;                                           \
        a0##t = v_f32_mac_b(v_f32_sub_b(v_f32_mul_b(t_bs.v1, wl.v1),           \
                                        v_f32_mul_b(ml.v1, t_sx)), t_xd, a0##t); \
        a1##t = v_f32_mac_b(v_f32_sub_b(v_f32_mul_b(t_bs.v2, wl.v2),           \
                                        v_f32_mul_b(ml.v2, t_sx)), t_xd, a1##t); \
        a2##t = v_f32_mac_b(v_f32_sub_b(v_f32_mul_b(t_bs.v3, wh.v1),           \
                                        v_f32_mul_b(mh.v1, t_sx)), t_xd, a2##t); \
        a3##t = v_f32_mac_b(v_f32_sub_b(v_f32_mul_b(t_bs.v4, wh.v2),           \
                                        v_f32_mul_b(mh.v2, t_sx)), t_xd, a3##t); \
    }

void main(tensor x_q, tensor x_d, tensor x_s, tensor w_q, tensor w_d, tensor w_m, tensor output,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);  // padded rows (repack multiple of 256)
    const int B  = get_dim_size(w_d, 1);  // dim1 = 32-element sub-blocks

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0  = rb * 256;
        const int c_end = end[1];

        for (int c0 = start[1]; c0 < c_end; c0 += K2_TOK)
        {
            // Column indices of this tile. Dead lanes re-read the last real
            // column (in-range) and are masked off at the store instead.
            const int col0 = c0;
            const int col1 = (c0 + 1 < c_end) ? (c0 + 1) : (c_end - 1);
#if K2_TOK >= 4
            const int col2 = (c0 + 2 < c_end) ? (c0 + 2) : (c_end - 1);
            const int col3 = (c0 + 3 < c_end) ? (c0 + 3) : (c_end - 1);
#endif

            // one f32 accumulator set per column, carried across the block loop
            float64 a00 = 0.0f, a10 = 0.0f, a20 = 0.0f, a30 = 0.0f;
            float64 a01 = 0.0f, a11 = 0.0f, a21 = 0.0f, a31 = 0.0f;
#if K2_TOK >= 4
            float64 a02 = 0.0f, a12 = 0.0f, a22 = 0.0f, a32 = 0.0f;
            float64 a03 = 0.0f, a13 = 0.0f, a23 = 0.0f, a33 = 0.0f;
#endif

            for (int b = 0; b < B; ++b)
            {
                const int k0 = b * 32;
                const int m0 = b * 16;

                // per-row scale and min for this sub-block: two 128-lane f16
                // loads each (w_d holds d*sc6, w_m holds dmin*m6)
                const int5 sd0 = {row0, b, 0, 0, 0};
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);
                const float128 ml = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_m), SW_LINEAR);
                const float128 mh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_m), SW_LINEAR);

                // each column's activation scale and block sum, both broadcast
                const int5    xb0 = {b, col0, 0, 0, 0};
                const float64 xs0 = v_f32_ld_g(gen_addr(xb0, x_d));
                const float64 sx0 = v_f32_ld_g(gen_addr(xb0, x_s));
                const int5    xb1 = {b, col1, 0, 0, 0};
                const float64 xs1 = v_f32_ld_g(gen_addr(xb1, x_d));
                const float64 sx1 = v_f32_ld_g(gen_addr(xb1, x_s));
#if K2_TOK >= 4
                const int5    xb2 = {b, col2, 0, 0, 0};
                const float64 xs2 = v_f32_ld_g(gen_addr(xb2, x_d));
                const float64 sx2 = v_f32_ld_g(gen_addr(xb2, x_s));
                const int5    xb3 = {b, col3, 0, 0, 0};
                const float64 xs3 = v_f32_ld_g(gen_addr(xb3, x_d));
                const float64 sx3 = v_f32_ld_g(gen_addr(xb3, x_s));
#endif

                int256 ia0 = {0, 0, 0, 0};
                int256 ia1 = {0, 0, 0, 0};
#if K2_TOK >= 4
                int256 ia2 = {0, 0, 0, 0};
                int256 ia3 = {0, 0, 0, 0};
#endif

                // K21: one walker per column per nibble half; dim0 advances by
                // one element per j step instead of rebuilding the int5.
                int5 xl0 = {k0,      col0, 0, 0, 0};
                int5 xh0 = {k0 + 16, col0, 0, 0, 0};
                int5 xl1 = {k0,      col1, 0, 0, 0};
                int5 xh1 = {k0 + 16, col1, 0, 0, 0};
#if K2_TOK >= 4
                int5 xl2 = {k0,      col2, 0, 0, 0};
                int5 xh2 = {k0 + 16, col2, 0, 0, 0};
                int5 xl3 = {k0,      col3, 0, 0, 0};
                int5 xh3 = {k0 + 16, col3, 0, 0, 0};
#endif

                // j steps, each sharing one weight load across the tile. The
                // product K2_TOK x K2_UJ is the register budget.
#define TOK_ALL(jj)                                                           \
    {                                                                         \
        TOK_W_LOAD(jj)                                                        \
        TOK_MAC(0, jj)                                                        \
        TOK_MAC_EXTRA(jj)                                                     \
    }
                for (int jg = 0; jg < 16; jg += K2_UJ)
                {
                    TOK_ALL(jg + 0)
#if K2_UJ >= 2
                    TOK_ALL(jg + 1)
#endif
#if K2_UJ >= 4
                    TOK_ALL(jg + 2)
                    TOK_ALL(jg + 3)
#endif
#if K2_UJ >= 8
                    TOK_ALL(jg + 4)
                    TOK_ALL(jg + 5)
                    TOK_ALL(jg + 6)
                    TOK_ALL(jg + 7)
#endif
                }
#undef TOK_ALL

                TOK_FOLD(0)
                TOK_FOLD(1)
#if K2_TOK >= 4
                TOK_FOLD(2)
                TOK_FOLD(3)
#endif
            }

            // Tail predicate on columns (the last tile may be short); row
            // tails are clipped by the output descriptor (K20).
#define TOK_STORE(cs, b0, b1, b2, b3)                                         \
    if (cs < c_end) {                                                         \
        const int5 o0 = {row0, cs, 0, 0, 0};                                  \
        const int5 o1 = {row0 + 64, cs, 0, 0, 0};                             \
        const int5 o2 = {row0 + 128, cs, 0, 0, 0};                            \
        const int5 o3 = {row0 + 192, cs, 0, 0, 0};                            \
        v_f32_st_tnsr(o0, output, b0);                                        \
        v_f32_st_tnsr(o1, output, b1);                                        \
        v_f32_st_tnsr(o2, output, b2);                                        \
        v_f32_st_tnsr(o3, output, b3);                                        \
    }
            TOK_STORE(col0, a00, a10, a20, a30)
            TOK_STORE(col1, a01, a11, a21, a31)
#if K2_TOK >= 4
            TOK_STORE(col2, a02, a12, a22, a32)
            TOK_STORE(col3, a03, a13, a23, a33)
#endif
#undef TOK_STORE
        }
    }

    sync_publish(word);  // S11: announce this partition
}
