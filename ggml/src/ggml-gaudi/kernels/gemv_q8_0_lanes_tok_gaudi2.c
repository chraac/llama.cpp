// gemv_q8_0_lanes_tok_gaudi2.c — Q8_0 lanes GEMV with token tiling (prefill).
//
// Same operands, index space and arithmetic as `gemv_q8_0_lanes`, but the loop
// nest is transposed: K2_TOK columns advance together, so one weight load pair
// feeds K2_TOK x2 MACs instead of one. The launcher partitions only dim0, so a
// work item already covers every column of its 256-row block and the untiled
// kernel re-issues the whole weight plane per column -- at n=512 that is 4 MB
// of issued weight loads per block against 8 KB of unique payload (K24 for
// Q4_0/MXFP4, h4-notes §25.2/§25.3).
//
// The constraint is the *product* K2_TOK x K2_UJ: everything written out in one
// group has to stay in registers. Q8_0's j step carries two payload loads and
// two broadcasts per column (four live vectors at TOK=1, against Q4_0's three),
// which is why its untiled form unrolls 4-way, not 16 (h4-notes §25.1). The
// tiled grid is swept on the card; the shipped point is 4x4:
//
//   TOK x UJ    n=8        n=512          (m=4096, k=14336; untiled = 1093 us / 49.36 ms)
//   4 x 4       ...        ...            <- shipped prefill shape
//
// Dispatch (gaudi-ops.cpp): only on the split-1 route with n_tok >= 4. Split-K
// is the shipped prefill default and was faster than the split-1 kernel
// *before* K2 (h4-notes §23.2); it also happens to be what makes the card
// bit-identical to the CPU (§25.5), so this kernel is selected when
// GGML_GAUDI_SPLITK=0 and nowhere else. Below 4 columns the last tile would
// clamp three dead lanes onto the one real column, i.e. 4x the work per column.
//
// The last tile may be short (n_tok not a multiple of K2_TOK): loads for the
// dead lanes are clamped to the last real column -- recomputing a column into
// an accumulator that is then not stored -- and stores are predicated on
// `c0 + t < c_end`, so nothing is written out of range.

#ifndef K2_TOK
#define K2_TOK 4
#endif

#ifndef K2_UJ
#define K2_UJ 4
#endif

#include "sync_gaudi2.h"

#if K2_TOK != 1 && K2_TOK != 2 && K2_TOK != 4
#error "K2_TOK must be 1, 2 or 4"
#endif

#if K2_UJ != 2 && K2_UJ != 4 && K2_UJ != 8 && K2_UJ != 16
#error "K2_UJ must be 2, 4, 8 or 16"
#endif

// Weight load for step jj of a 32-element block: the two k planes the x2 MAC
// consumes at once, shared by every column in the tile. Declares j_w0/j_w1.
#define TOK_W_LOAD(jj)                                                        \
    const int5    j_wa = {(k0 + 2 * (jj)) * NP + row0, 0, 0, 0, 0};           \
    const char256 j_w0 = v_i8_ld_tnsr_b(j_wa, w_q);                           \
    const int5    j_wb = {(k0 + 2 * (jj) + 1) * NP + row0, 0, 0, 0, 0};       \
    const char256 j_w1 = v_i8_ld_tnsr_b(j_wb, w_q);

// Extra MACs for the columns beyond the first, selected once by K2_TOK so the
// emitted code matches the factor exactly.
#if K2_TOK == 1
#define TOK_MAC_1(jj)
#elif K2_TOK == 2
#define TOK_MAC_1(jj) TOK_MAC(1, jj)
#else
#define TOK_MAC_1(jj) TOK_MAC(1, jj) TOK_MAC(2, jj) TOK_MAC(3, jj)
#endif

// One column's contribution: the two activation broadcasts and one x2 MAC over
// the shared weight pair. Same operand order as the untiled kernel.
#define TOK_MAC(t, jj)                                                        \
    {                                                                         \
        const int5 t_xa = {k0 + 2 * (jj), col##t, 0, 0, 0};                   \
        const int5 t_xb = {k0 + 2 * (jj) + 1, col##t, 0, 0, 0};               \
        const char256 t_x0 = v_i8_ld_g(gen_addr(t_xa, x_q));                  \
        const char256 t_x1 = v_i8_ld_g(gen_addr(t_xb, x_q));                  \
        ia##t = v_i8_mac_x2_b(t_x0, j_w0, t_x1, j_w1, ia##t);                 \
    }

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);    // padded rows (repack multiple of 256)
    const int B  = get_dim_size(w_d, 1);    // dim1 = 32-element scale blocks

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

                const int5 sd0 = {row0, b, 0, 0, 0};
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

                // per-column activation block scale, folded in once below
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

                // 16 j steps per 32-element block, K2_UJ of them written out per
                // group: one weight pair load shared across the tile, then one
                // x2 MAC per column.
#define TOK_ALL(jj)                                                           \
    {                                                                         \
        TOK_W_LOAD(jj)                                                        \
        TOK_MAC(0, jj)                                                        \
        TOK_MAC_1(jj)                                                         \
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

            // Row tail needs no predicate: the tensor unit clips stores to the
            // output descriptor's dims[0] (K20, gaudi-bringup pad_probe). Only
            // the column tail of the last tile is predicated.
#define TOK_STORE(t, cs, a0, a1, a2, a3)                                      \
    if (cs < c_end) {                                                         \
        const int5 o0 = {row0, cs, 0, 0, 0};                                  \
        const int5 o1 = {row0 + 64, cs, 0, 0, 0};                             \
        const int5 o2 = {row0 + 128, cs, 0, 0, 0};                            \
        const int5 o3 = {row0 + 192, cs, 0, 0, 0};                            \
        v_f32_st_tnsr(o0, output, a0);                                        \
        v_f32_st_tnsr(o1, output, a1);                                        \
        v_f32_st_tnsr(o2, output, a2);                                        \
        v_f32_st_tnsr(o3, output, a3);                                        \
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
