// gemv_q6_k_lanes_tok_gaudi2.c — Q6_K lanes GEMV with token tiling (K43 item 2).
//
// Same operands, index space and arithmetic as `gemv_q6_k_lanes`, but the loop
// nest is transposed: the launcher partitions only dim0, so one work item covers
// every column of its 256-row block and the untiled kernel re-issues the whole
// weight plane per column. Q4_K's tile took 47.35 -> 12.10 ms at n=512 (K36),
// Q5_K's the same shape (K37); Q6_K is the last quantized dtype without one.
//
// K2_TOK columns advance together: the two weight loads of one step feed
// K2_TOK x2 MACs, each with its own activation broadcasts and its own int32
// accumulator. The product K2_TOK x K2_UJ is the register budget, not the loop.
//
// Q6_K's two planes are Q8_0's (one byte per element of decoded 6-bit code,
// N-fastest and row-interleaved), so there is no unpack and no min plane: the
// zero point rides in the MAC (`v_i8_mac_x2_zp_b(..., -32)`) and the fold is
// the plain
//
//     acc += ( bs * w_d ) * x_d
//
// per 64-lane chunk. The scale plane is the one structural difference from
// Q8_0/Q5_K: w_d is {N, K/16}, one f16 per 16-element sub-block, so the `h`
// loop stays inside the 32-block loop exactly as in the untiled kernel. Its two
// 128-lane f16 loads per (32-block, h) are shared across the whole tile -- that
// reuse is what the tile buys. Do not fold h into the j group: the 8 x2 steps
// of one h cover one sub-block, which is what keeps the per-16 scale legal.
//
// Dispatch: only when there are at least K2_TOK columns, because the last tile
// clamps dead lanes onto the last real column (recomputing it into an
// accumulator that is not stored). Q6_K stays out of split-K.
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

// Two weight byte planes for iteration jj of a 16-element sub-block (elements
// kb+2jj, kb+2jj+1), shared by every column in the tile. Q6_K codes are raw
// 0..63: no unpack, the -32 zero point is in the MAC.
#ifndef K2_IDXWALK
#define K2_IDXWALK 0
#endif
#if K2_IDXWALK
#define TOK_W_LOAD(jj)                                                        \
    const char256 j_wv0 = v_i8_ld_tnsr_b(wai, w_q);                           \
    wai[0] += 2 * NP;                                                         \
    const char256 j_wv1 = v_i8_ld_tnsr_b(wbi, w_q);                           \
    wbi[0] += 2 * NP;
#else
#define TOK_W_LOAD(jj)                                                        \
    const int  j_ka = kb + 2 * (jj);                                          \
    const int  j_kb = j_ka + 1;                                               \
    const int5 j_wa = {j_ka * NP + row0, 0, 0, 0, 0};                         \
    const int5 j_wb = {j_kb * NP + row0, 0, 0, 0, 0};                         \
    const char256 j_wv0 = v_i8_ld_tnsr_b(j_wa, w_q);                          \
    const char256 j_wv1 = v_i8_ld_tnsr_b(j_wb, w_q);
#endif

// Extra MACs for the columns beyond the first.
#if K2_TOK == 2
#define TOK_MAC_EXTRA(jj) TOK_MAC(1, jj)
#else
#define TOK_MAC_EXTRA(jj) TOK_MAC(1, jj) TOK_MAC(2, jj) TOK_MAC(3, jj)
#endif

// One column's contribution: two activation broadcasts and one x2 MAC. The
// walkers are the K21 form the q5_K tile ships (xa##t[0] += 2 per step).
#define TOK_MAC(t, jj)                                                        \
    {                                                                         \
        const char256 t_xa = v_i8_ld_g(gen_addr(xa##t, x_q));                 \
        const char256 t_xc = v_i8_ld_g(gen_addr(xc##t, x_q));                 \
        xa##t[0] += 2;                                                        \
        xc##t[0] += 2;                                                        \
        ia##t = v_i8_mac_x2_zp_b(t_xa, j_wv0, t_xc, j_wv1, -32, ia##t);       \
    }

// Widen one column's accumulator and fold the activation scale into its four
// 64-lane chunks. v_f32_mac_b(a, b, c) = a*b + c. No min term: Q6_K has none.
#define TOK_FOLD(t)                                                           \
    {                                                                         \
        const float256 t_bs = convert_int256_to_float256(ia##t, SW_LINEAR);   \
        const float64  t_xd = xs##t;                                          \
        a0##t = v_f32_mac_b(v_f32_mul_b(t_bs.v1, wl.v1), t_xd, a0##t);        \
        a1##t = v_f32_mac_b(v_f32_mul_b(t_bs.v2, wl.v2), t_xd, a1##t);        \
        a2##t = v_f32_mac_b(v_f32_mul_b(t_bs.v3, wh.v1), t_xd, a2##t);        \
        a3##t = v_f32_mac_b(v_f32_mul_b(t_bs.v4, wh.v2), t_xd, a3##t);        \
    }

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);  // padded rows (repack multiple of 256)
    const int B  = get_dim_size(x_d, 0);  // dim0 of x_d = 32-element blocks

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

                // each column's activation scale for this 32-block, shared by
                // its two 16-element sub-blocks (as in the untiled kernel)
                const int5    xb0 = {b, col0, 0, 0, 0};
                const float64 xs0 = v_f32_ld_g(gen_addr(xb0, x_d));
                const int5    xb1 = {b, col1, 0, 0, 0};
                const float64 xs1 = v_f32_ld_g(gen_addr(xb1, x_d));
#if K2_TOK >= 4
                const int5    xb2 = {b, col2, 0, 0, 0};
                const float64 xs2 = v_f32_ld_g(gen_addr(xb2, x_d));
                const int5    xb3 = {b, col3, 0, 0, 0};
                const float64 xs3 = v_f32_ld_g(gen_addr(xb3, x_d));
#endif

                for (int h = 0; h < 2; ++h)
                {
                    const int sb = 2 * b + h;   // 16-element sub-block index
                    const int kb = k0 + 16 * h; // its first k
#if K2_IDXWALK
                    int5 wai = {kb * NP + row0, 0, 0, 0, 0};
                    int5 wbi = {(kb + 1) * NP + row0, 0, 0, 0, 0};
#endif

                    // per-row weight scale for this sub-block: two 128-lane f16
                    // loads, already d * scales[s] from the repack, shared by
                    // every column in the tile
                    const int5 sd0 = {row0, sb, 0, 0, 0};
                    const int5 sd1 = {row0 + 128, sb, 0, 0, 0};
                    const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                    const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

                    int256 ia0 = {0, 0, 0, 0};
                    int256 ia1 = {0, 0, 0, 0};
#if K2_TOK >= 4
                    int256 ia2 = {0, 0, 0, 0};
                    int256 ia3 = {0, 0, 0, 0};
#endif

                    // one walker pair per column, re-initialized per sub-block:
                    // its 8 x2 steps cover exactly the 16 elements of sb.
                    int5 xa0 = {kb, col0, 0, 0, 0};
                    int5 xc0 = {kb + 1, col0, 0, 0, 0};
                    int5 xa1 = {kb, col1, 0, 0, 0};
                    int5 xc1 = {kb + 1, col1, 0, 0, 0};
#if K2_TOK >= 4
                    int5 xa2 = {kb, col2, 0, 0, 0};
                    int5 xc2 = {kb + 1, col2, 0, 0, 0};
                    int5 xa3 = {kb, col3, 0, 0, 0};
                    int5 xc3 = {kb + 1, col3, 0, 0, 0};
#endif

                    // j steps, each sharing two weight loads across the tile.
                    // 8 steps = 16 elements = one sub-block (per-16 scale).
#define TOK_ALL(jj)                                                           \
    {                                                                         \
        TOK_W_LOAD(jj)                                                        \
        TOK_MAC(0, jj)                                                        \
        TOK_MAC_EXTRA(jj)                                                     \
    }
                    for (int jg = 0; jg < 8; jg += K2_UJ)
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

}
