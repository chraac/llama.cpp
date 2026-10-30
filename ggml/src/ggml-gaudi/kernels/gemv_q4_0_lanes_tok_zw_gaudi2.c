// gemv_q4_0_lanes_tok_zw_gaudi2.c -- the shipped Q4_0 prefill tile with the two
// 2026-10-30 diets: `v_i8_mac_x2_zp_b` carrying the Q4_0 zero point (pass -8;
// the hardware ADDs the zp to the weight operand), and K21's index walker for
// the activation (dim0 += 1 per j instead of 2 set_indx + gen_addr per load).
//
// Same operands, index space, dispatch rule (n_tok >= 4) and store masking as
// gemv_q4_0_lanes_tok_gaudi2.c; built with K2_TOK=4, K2_UJ=4. A/B with
// GGML_GAUDI_Q4_TOK_KERNEL=ggml_gemv_q4_0_lanes_tok_zw4.
//
// ---------------------------------------------------------------------------
// gemv_q4_0_lanes_tok_gaudi2.c — Q4_0 lanes GEMV with token tiling (prefill).
//
// Same operands, index space and arithmetic as `gemv_q4_0_lanes`, but the loop
// nest is transposed: the shipped kernel walks columns outermost and re-issues
// the whole weight plane per column (16 `ld_tnsr` + 80 unpack ALU per
// 32-element block that do not depend on the column), while the launcher
// partitions only dim0, so one work item covers every column of its 256-row
// block. At n=512 Q4_0 issues 15 GB of weight loads in 45.3 ms against 29 MB of
// real DRAM traffic (h4-notes §25.2).
//
// Here K2_TOK columns advance together: one weight load and one nibble unpack
// feed K2_TOK MACs, each with its own activation broadcasts and its own int32
// accumulator. The measured constraint is the *product* of the token factor and
// the number of j steps written out per group (K2_UJ) — the whole unrolled body
// has to stay in registers (h4-notes §25.2):
//
//   TOK x UJ    n=8        n=512          (m=4096, k=14336; shipped = 1x)
//   1 x 16      939.6 us   45.29 ms
//   2 x 16      970.5      54.24   <- spill
//   2 x 4       832.1      40.59
//   4 x 2       737.3      39.25
//   4 x 4       724.4      37.67   <- shipped prefill shape (1.30x / 1.20x)
//   4 x 8       725.1      37.70
//
// Dispatch: only when there are at least K2_TOK columns (`n_tok >= 4`), because
// the last tile clamps dead lanes onto the last real column, which at n=1 would
// be 4x the work for one column (decode measured 2.92 -> 2.75 t/s on the 27B).
//
// The last tile may be short (n_tok not a multiple of K2_TOK): loads for the
// dead lanes are clamped to the last real column — recomputing a column into an
// accumulator that is then not stored — and stores are predicated on
// `c0 + t < end[1]`, so nothing is written out of range.

#ifndef K2_TOK
#define K2_TOK 4
#endif

#include "sync_gaudi2.h"

#if K2_TOK != 1 && K2_TOK != 2 && K2_TOK != 4
#error "K2_TOK must be 1, 2 or 4"
#endif

#ifndef K2_UJ
#define K2_UJ 16
#endif

#if K2_UJ != 2 && K2_UJ != 4 && K2_UJ != 8 && K2_UJ != 16
#error "K2_UJ must be 2, 4, 8 or 16"
#endif

// Weight load + nibble unpack for iteration jj of a 32-element block: shared by
// every column in the tile. Declares j_wlo/j_whi that the MACs below consume.
#define TOK_W_LOAD(jj)                                                        \
    const int5   j_wp = {(m0 + (jj)) * NP + row0, 0, 0, 0, 0};                \
    const char256 j_packed = v_i8_ld_tnsr_b(j_wp, w_q);                       \
    const char256 j_wlo = v_i8_and_b(j_packed, 0x0F);                        \
    const char256 j_whi = v_i8_and_b(v_i8_shr_b(j_packed, 4), 0x0F);       \

// Extra MACs for the columns beyond the first, selected once by K2_TOK so the
// emitted code matches the factor exactly.
#if K2_TOK == 1
#define TOK_MAC_1(jj)
#elif K2_TOK == 2
#define TOK_MAC_1(jj) TOK_MAC(1, jj)
#else
#define TOK_MAC_1(jj) TOK_MAC(1, jj) TOK_MAC(2, jj) TOK_MAC(3, jj)
#endif

// One column's contribution: two activation broadcasts and one x2 MAC.
#define TOK_MAC(t, jj)                                                        \
    {                                                                         \
        const char256 t_xl = v_i8_ld_g(gen_addr(xl##t, x_q));                 \
        const char256 t_xh = v_i8_ld_g(gen_addr(xh##t, x_q));                 \
        xl##t[0] += 1;                                                        \
        xh##t[0] += 1;                                                        \
        ia##t = v_i8_mac_x2_zp_b(t_xl, j_wlo, t_xh, j_whi, -8, ia##t);        \
    }

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);
    const int B  = get_dim_size(w_d, 1);

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * 256;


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

                // K21: one walker per column per nibble half; dim0 advances
                // by one byte per j step instead of rebuilding the int5.
                int5 xl0 = {k0,      col0, 0, 0, 0};
                int5 xh0 = {k0 + 16, col0, 0, 0, 0};
#if K2_TOK >= 2
                int5 xl1 = {k0,      col1, 0, 0, 0};
                int5 xh1 = {k0 + 16, col1, 0, 0, 0};
#endif
#if K2_TOK >= 4
                int5 xl2 = {k0,      col2, 0, 0, 0};
                int5 xh2 = {k0 + 16, col2, 0, 0, 0};
                int5 xl3 = {k0,      col3, 0, 0, 0};
                int5 xh3 = {k0 + 16, col3, 0, 0, 0};
#endif
#endif

                // j steps, each sharing one weight load across the tile. The
                // *product* K2_TOK x K2_UJ is what has to fit in registers: a
                // 16-step body already sits near the limit at TOK=1, so the
                // group loop keeps the written-out depth at K2_UJ.
#define TOK_ALL(jj)                                                               {                                                                                 TOK_W_LOAD(jj)                                                                TOK_MAC(0, jj)                                                                TOK_MAC_1(jj)                                                             }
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
#if K2_UJ >= 16
                    TOK_ALL(jg + 8)
                    TOK_ALL(jg + 9)
                    TOK_ALL(jg + 10)
                    TOK_ALL(jg + 11)
                    TOK_ALL(jg + 12)
                    TOK_ALL(jg + 13)
                    TOK_ALL(jg + 14)
                    TOK_ALL(jg + 15)
#endif
                }
#undef TOK_ALL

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
        /* K20: stores are clipped to the output dims[0] (pad_probe), so    \
           the row tail needs no predicate -- only the column one. */       \
        const int5 o0 = {row0, cs, 0, 0, 0};                                 \
        const int5 o1 = {row0 + 64, cs, 0, 0, 0};                            \
        const int5 o2 = {row0 + 128, cs, 0, 0, 0};                           \
        const int5 o3 = {row0 + 192, cs, 0, 0, 0};                           \
        v_f32_st_tnsr(o0, output, a0);                                       \
        v_f32_st_tnsr(o1, output, a1);                                       \
        v_f32_st_tnsr(o2, output, a2);                                       \
        v_f32_st_tnsr(o3, output, a3);                                       \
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
