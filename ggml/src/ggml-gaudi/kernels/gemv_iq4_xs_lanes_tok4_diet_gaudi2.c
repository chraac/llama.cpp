// gemv_iq4_xs_lanes_tok4_diet_gaudi2.c — the shipped IQ4_XS 4-column prefill
// tile with the K21 activation-index walker transplanted from Q4_0.
//
// Donor: kernels/gemv_q4_0_lanes_tok_zw_gaudi2.c (h95's `TOK_MAC` walker form:
// `int5 xl##t/xh##t` hoisted to the b level, `v_i8_ld_g(gen_addr(...))`, then a
// scalar `xl##t[0] += 1` per j step). Only the activation-index construction
// below differs from the shipped body.
//
// Derived step: **dim0 += 1 per j step** (identical to the donor's). The
// shipped source (gemv_iq4_xs_lanes_tok_gaudi2.c, TOK_MAC) builds
//
//     const int5 t_xlo = {k0 + (jj),      col##t, 0, 0, 0};
//     const int5 t_xhi = {k0 + (jj) + 16, col##t, 0, 0, 0};
//
// so the high nibble half spans k0+16..k0+31 and both coordinates advance by
// exactly one element of dim0 as jj goes jg+0 .. jg+15 (the group loop runs
// 16 consecutive steps). The walkers are therefore seeded at {k0, col} and
// {k0+16, col} once per b iteration and advanced once per TOK_MAC call. The
// step is 1; no two steps are folded onto one walker.
//
// Everything else — operands, index space, the K2_TOK x K2_UJ product (4x4),
// the kvalues_iq4nl LUT decode, the signed f32 scale plane and the store
// masking — is the shipped body verbatim. It is a separate ELF so
// gemv_iq4_xs_lanes_tok4 stays loadable as the card A/B control (A/B with
// GGML_GAUDI_IQX_KERNEL).
//
// CLOSED PRE-CARD (h97, 2026-11-07, dev c178e5883): compiled 76 words / Load 53
// / VPU 48 / Store 33, VLM 34 -> 58 (7424 B spill) — the q4_0 walker does not
// transfer to a LUT-decoded body already at 40/40 VRF. Not registered, not
// built, not dispatched. Kept as the measured source for any corrected variant.

// ---------------------------------------------------------------------------
// gemv_iq4_xs_lanes_tok_gaudi2.c — IQ4_XS lanes GEMV with token tiling (K38).
//
// The Q4_0 tiled kernel (gemv_q4_0_lanes_tok_gaudi2.c, h4-notes §25.3) with
// IQ4_XS's block body: MXFP4's shuffle LUT and f32 scale plane, but the table is
// kvalues_iq4nl and the scale is the signed `d * (ls - 32)`. Same operands and
// index space as `gemv_iq4_xs_lanes` plus the `lut` tensor the decode gathers
// from. Three deltas from the Q4_0 form:
//
//   * the nibble decode is the shuffle LUT (`v_u8_ld_tnsr_b` + `0x80 | idx`
//     direction bytes) instead of and/shr/sub,
//   * the per-row scale plane is **f32 and signed** (IQ4_XS's 6-bit scale with
//     the -32 bias), so it is four 64-lane loads rather than two f16 loads
//     widened,
//   * one extra tensor for the table, loaded once before the loops.
//
// Everything about the tiling, the TOK x UJ register product and the dispatch
// rule (n_tok >= 4) is inherited from §25.2/§25.3 unchanged.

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
    const int5     j_wp = {(m0 + (jj)) * NP + row0, 0, 0, 0, 0};              \
    const uchar256 j_packed = v_u8_ld_tnsr_b(j_wp, w_q);                      \
    /* direction byte = 0x80 | index (bit 7 selects absolute gather); the      \
       high path needs no mask because the shift is the logical shr.u8 */      \
    const uchar256 j_ilo = v_u8_or_b(v_u8_and_b(j_packed, 0x0F), 0x80);       \
    const uchar256 j_ihi = v_u8_or_b(v_u8_shr_b(j_packed, 4), 0x80);          \
    const char256 j_wlo = v_i8_shuffle_b(table, j_ilo, 0, (char256) 0);       \
    const char256 j_whi = v_i8_shuffle_b(table, j_ihi, 0, (char256) 0);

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
// K21 diet: the two int5 coordinates are hoisted to the b level (xl##t/xh##t
// above) and advance by one dim0 element per j step; the shipped body rebuilt
// them with set_indx + gen_addr on every load.
#define TOK_MAC(t, jj)                                                        \
    {                                                                         \
        const char256 t_xl = v_i8_ld_g(gen_addr(xl##t, x_q));                 \
        const char256 t_xh = v_i8_ld_g(gen_addr(xh##t, x_q));                 \
        xl##t[0] += 1;                                                        \
        xh##t[0] += 1;                                                        \
        ia##t = v_i8_mac_x2_b(t_xl, j_wlo, t_xh, j_whi, ia##t);               \
    }

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor lut, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);
    const int B  = get_dim_size(w_d, 1);

    // kvalues_iq4nl, already replicated over all 256 bytes by the host
    const int5    zp    = {0, 0, 0, 0, 0};
    const char256 table = v_i8_ld_tnsr_b(zp, lut);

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

                // per-row weight scale: f32, one 64-lane load per acc
                const int5    sd0 = {row0, b, 0, 0, 0};
                const int5    sd1 = {row0 + 64, b, 0, 0, 0};
                const int5    sd2 = {row0 + 128, b, 0, 0, 0};
                const int5    sd3 = {row0 + 192, b, 0, 0, 0};
                const float64 wl0 = v_f32_ld_tnsr_b(sd0, w_d);
                const float64 wl1 = v_f32_ld_tnsr_b(sd1, w_d);
                const float64 wh0 = v_f32_ld_tnsr_b(sd2, w_d);
                const float64 wh1 = v_f32_ld_tnsr_b(sd3, w_d);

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

                // K21: one walker per column per nibble half; dim0 advances
                // by one element per j step instead of rebuilding the int5.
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
                    a00 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl0), xs0, a00);
                    a10 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl1), xs0, a10);
                    a20 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh0), xs0, a20);
                    a30 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh1), xs0, a30);
                }
#if K2_TOK >= 2
                {
                    const float256 bs = convert_int256_to_float256(ia1, SW_LINEAR);
                    a01 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl0), xs1, a01);
                    a11 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl1), xs1, a11);
                    a21 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh0), xs1, a21);
                    a31 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh1), xs1, a31);
                }
#endif
#if K2_TOK >= 4
                {
                    const float256 bs = convert_int256_to_float256(ia2, SW_LINEAR);
                    a02 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl0), xs2, a02);
                    a12 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl1), xs2, a12);
                    a22 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh0), xs2, a22);
                    a32 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh1), xs2, a32);
                }
                {
                    const float256 bs = convert_int256_to_float256(ia3, SW_LINEAR);
                    a03 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl0), xs3, a03);
                    a13 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl1), xs3, a13);
                    a23 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh0), xs3, a23);
                    a33 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh1), xs3, a33);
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

}
