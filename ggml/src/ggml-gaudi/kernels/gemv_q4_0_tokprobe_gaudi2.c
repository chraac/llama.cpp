// gemv_q4_0_tokprobe_gaudi2.c — prefill token-tiling probe for the Q4_0 lanes
// kernel.
//
// Same operands, index space and arithmetic as `gemv_q4_0_lanes`; the only
// change is the *loop nest*. The shipped kernel walks columns outermost:
//
//     for c in columns:            // one column at a time
//         for b in blocks:         // re-loads and re-unpacks every weight byte
//             load w (256 B), unpack, 2 broadcasts, 1 MAC
//
// so each column re-issues the whole weight plane -- 16 loads + 80 unpack ALU
// ops per 32-element block that do not depend on the column at all. The
// launcher partitions only dim0 (row blocks), so at n=512 one work item covers
// all 512 columns and re-reads its 1.8 MB block 512 times; at n=512 Q4_0 moves
// 15 GB of *issued* weight loads in 45.3 ms (331 GB/s) while the real DRAM
// traffic is 29 MB. Prefill is therefore instruction/latency-bound on work the
// columns share, not bandwidth-bound (contrast q8_0's split-K path, which is at
// ~556 GB/s of true re-reads).
//
// This probe tiles K2_TOK columns together: the weight load and the nibble
// unpack happen once per (block, j) and feed K2_TOK MACs, each with its own
// broadcasts and its own int32 accumulator. Per-block emitted ops go from
//
//     T=1:  16 ld + 80 alu            + 1*(32 ld_g + 16 mac)  = ~144
//     T=4:  16 ld + 80 alu (shared)   + 4*(32 ld_g + 16 mac)  = ~288  (72/column)
//
// i.e. ~1.9x fewer words per column at T=4, bounded by the Load slot at
// (16 + 4*32)/288 = 0.5 per word.
//
// The last tile of a column range may be partial (n_tok not a multiple of
// K2_TOK, or a caller that gives the item fewer than K2_TOK columns). Loads for
// the dead lanes are clamped to the last real column -- recomputing a column
// into an accumulator that is then not stored -- and the stores are predicated
// on `c0 + t < end[1]`, so nothing is written out of range. That means this
// kernel is *wrong for decode* only in the sense that it does up to 4x the work
// for one column: use it when cols > 1 (the dispatch seam is manual).
//
// MEASURED NEGATIVE (h4-notes §25.2): tok2 emits 216 words per column against the
// rolled kernel's 142 — the 16-way unrolled body plus two int256 and eight
// float64 accumulators spills — and the card agrees (n=512 54.2 vs 45.3 ms).
// K2_TOK=4 does not finish compiling in 10 minutes and is left out of the build.
// The likely-fixable part is the *product* of the token factor and the j-unroll
// (2x4 / 4x2 rather than 2x16); this file is the starting point for that sweep.
//
// Not dispatched by default. Select with
// GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_tok{K2_TOK}.
#ifndef K2_TOK
#define K2_TOK 4
#endif

#include "sync_gaudi2.h"

#if K2_TOK != 1 && K2_TOK != 2 && K2_TOK != 4
#error "K2_TOK must be 1, 2 or 4"
#endif

// Weight load + nibble unpack for iteration jj of a 32-element block: shared by
// every column in the tile. Declares j_wlo/j_whi that the MACs below consume.
#define TOK_W_LOAD(jj)                                                        \
    const int5   j_wp = {(m0 + (jj)) * NP + row0, 0, 0, 0, 0};                \
    const char256 j_packed = v_i8_ld_tnsr_b(j_wp, w_q);                       \
    const char256 j_wlo = v_i8_sub_b(v_i8_and_b(j_packed, 0x0F), 8);          \
    const char256 j_whi = v_i8_sub_b(v_i8_and_b(v_i8_shr_b(j_packed, 4), 0x0F), 8);

// One column's contribution: two activation broadcasts and one x2 MAC.
#define TOK_MAC(t, jj)                                                        \
    {                                                                         \
        const int5 t_xlo = {k0 + (jj), col##t, 0, 0, 0};                      \
        const int5 t_xhi = {k0 + (jj) + 16, col##t, 0, 0, 0};                 \
        const char256 t_xl = v_i8_ld_g(gen_addr(t_xlo, x_q));                 \
        const char256 t_xh = v_i8_ld_g(gen_addr(t_xhi, x_q));                 \
        ia##t = v_i8_mac_x2_b(t_xl, j_wlo, t_xh, j_whi, ia##t);               \
    }

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);
    const int N  = get_dim_size(output, 0);
    const int B  = get_dim_size(w_d, 1);

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * 256;

        const int left0 = N - row0;
        const int left1 = left0 - 64;
        const int left2 = left1 - 64;
        const int left3 = left2 - 64;

        const int c_end = end[1];

        for (int c0 = start[1]; c0 < c_end; c0 += K2_TOK)
        {
            // Column indices of this tile. Dead lanes re-read the last real
            // column (in-range) and are masked off at the store instead.
            const int col0 = c0;
#if K2_TOK >= 2
            const int col1 = (c0 + 1 < c_end) ? (c0 + 1) : (c_end - 1);
#endif
#if K2_TOK >= 4
            const int col2 = (c0 + 2 < c_end) ? (c0 + 2) : (c_end - 1);
            const int col3 = (c0 + 3 < c_end) ? (c0 + 3) : (c_end - 1);
#endif

            // one float accumulator set per column in the tile, carried across
            // the block loop (the int32 accumulators are per block, below)
            float64 a00 = 0.0f, a10 = 0.0f, a20 = 0.0f, a30 = 0.0f;
#if K2_TOK >= 2
            float64 a01 = 0.0f, a11 = 0.0f, a21 = 0.0f, a31 = 0.0f;
#endif
#if K2_TOK >= 4
            float64 a02 = 0.0f, a12 = 0.0f, a22 = 0.0f, a32 = 0.0f;
            float64 a03 = 0.0f, a13 = 0.0f, a23 = 0.0f, a33 = 0.0f;
#endif

            for (int b = 0; b < B; ++b)
            {
                const int k0 = b * 32;
                const int m0 = b * 16;

                const int5 sd0 = {row0, b, 0, 0, 0};
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

                const int5    xb0 = {b, col0, 0, 0, 0};
                const float64 xs0 = v_f32_ld_g(gen_addr(xb0, x_d));
#if K2_TOK >= 2
                const int5    xb1 = {b, col1, 0, 0, 0};
                const float64 xs1 = v_f32_ld_g(gen_addr(xb1, x_d));
#endif
#if K2_TOK >= 4
                const int5    xb2 = {b, col2, 0, 0, 0};
                const float64 xs2 = v_f32_ld_g(gen_addr(xb2, x_d));
                const int5    xb3 = {b, col3, 0, 0, 0};
                const float64 xs3 = v_f32_ld_g(gen_addr(xb3, x_d));
#endif

                int256 ia0 = {0, 0, 0, 0};
#if K2_TOK >= 2
                int256 ia1 = {0, 0, 0, 0};
#endif
#if K2_TOK >= 4
                int256 ia2 = {0, 0, 0, 0};
                int256 ia3 = {0, 0, 0, 0};
#endif

                // 16 j steps, each sharing one weight load across the tile
#define TOK_J(jj)                                                             \
    {                                                                         \
        TOK_W_LOAD(jj)                                                        \
        TOK_MAC(0, jj)                                                        \
        TOK_MAC(1, jj)                                                        \
        TOK_MAC(2, jj)                                                        \
        TOK_MAC(3, jj)                                                        \
    }
                // K2_TOK=4 expands all four MACs; the 2/1 variants below only
                // include the live ones so the emitted code matches the factor.
#if K2_TOK == 4
                TOK_J(0)  TOK_J(1)  TOK_J(2)  TOK_J(3)
                TOK_J(4)  TOK_J(5)  TOK_J(6)  TOK_J(7)
                TOK_J(8)  TOK_J(9)  TOK_J(10) TOK_J(11)
                TOK_J(12) TOK_J(13) TOK_J(14) TOK_J(15)
#else
#undef TOK_J
#define TOK_J1(jj)                                                            \
    {                                                                         \
        TOK_W_LOAD(jj)                                                        \
        TOK_MAC(0, jj)                                                        \
        TOK_MAC(1, jj)                                                        \
    }
#define TOK_J2(jj)                                                            \
    {                                                                         \
        TOK_W_LOAD(jj)                                                        \
        TOK_MAC(0, jj)                                                        \
    }
#if K2_TOK == 2
                TOK_J1(0)  TOK_J1(1)  TOK_J1(2)  TOK_J1(3)
                TOK_J1(4)  TOK_J1(5)  TOK_J1(6)  TOK_J1(7)
                TOK_J1(8)  TOK_J1(9)  TOK_J1(10) TOK_J1(11)
                TOK_J1(12) TOK_J1(13) TOK_J1(14) TOK_J1(15)
#else
                TOK_J2(0)  TOK_J2(1)  TOK_J2(2)  TOK_J2(3)
                TOK_J2(4)  TOK_J2(5)  TOK_J2(6)  TOK_J2(7)
                TOK_J2(8)  TOK_J2(9)  TOK_J2(10) TOK_J2(11)
                TOK_J2(12) TOK_J2(13) TOK_J2(14) TOK_J2(15)
#endif
#undef TOK_J1
#undef TOK_J2
#endif
#undef TOK_J

                // widen + fold each column's block scale in
                {
                    const float256 bs = convert_int256_to_float256(ia0, SW_LINEAR);
                    a00 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs0, a00);
                    a10 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs0, a10);
                    a20 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs0, a20);
                    a30 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs0, a30);
                }
#if K2_TOK >= 2
                {
                    const float256 bs = convert_int256_to_float256(ia1, SW_LINEAR);
                    a01 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs1, a01);
                    a11 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs1, a11);
                    a21 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs1, a21);
                    a31 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs1, a31);
                }
#endif
#if K2_TOK >= 4
                {
                    const float256 bs = convert_int256_to_float256(ia2, SW_LINEAR);
                    a02 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs2, a02);
                    a12 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs2, a12);
                    a22 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs2, a22);
                    a32 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs2, a32);
                }
                {
                    const float256 bs = convert_int256_to_float256(ia3, SW_LINEAR);
                    a03 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs3, a03);
                    a13 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs3, a13);
                    a23 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs3, a23);
                    a33 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs3, a33);
                }
#endif
            }

            // Tail predicate on rows (repack pads to 256) *and* on columns (the
            // last tile may be short). Store the four 64-lane chunks per column.
#define TOK_STORE(t, cs, a0, a1, a2, a3)                                      \
    if (cs < c_end) {                                                        \
        {                                                                     \
            const int5 o = {row0, cs, 0, 0, 0};                               \
            if (left0 >= 64)      { v_f32_st_tnsr(o, output, a0); }           \
            else if (left0 > 0)   { v_f32_st_tnsr_partial(o, output, a0, left0 - 1, 0); } \
            const int5 o1m = {row0 + 64, cs, 0, 0, 0};                        \
            if (left1 >= 64)      { v_f32_st_tnsr(o1m, output, a1); }         \
            else if (left1 > 0)   { v_f32_st_tnsr_partial(o1m, output, a1, left1 - 1, 0); } \
            const int5 o2m = {row0 + 128, cs, 0, 0, 0};                       \
            if (left2 >= 64)      { v_f32_st_tnsr(o2m, output, a2); }         \
            else if (left2 > 0)   { v_f32_st_tnsr_partial(o2m, output, a2, left2 - 1, 0); } \
            const int5 o3m = {row0 + 192, cs, 0, 0, 0};                       \
            if (left3 >= 64)      { v_f32_st_tnsr(o3m, output, a3); }         \
            else if (left3 > 0)   { v_f32_st_tnsr_partial(o3m, output, a3, left3 - 1, 0); } \
        }                                                                     \
    }
            TOK_STORE(0, col0, a00, a10, a20, a30)
#if K2_TOK >= 2
            TOK_STORE(1, col1, a01, a11, a21, a31)
#endif
#if K2_TOK >= 4
            TOK_STORE(2, col2, a02, a12, a22, a32)
            TOK_STORE(3, col3, a03, a13, a23, a33)
#endif
#undef TOK_STORE
        }
    }

    sync_publish(word);  // S11: announce this partition
}
