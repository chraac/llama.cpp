// gemv_q8_0_lanes_tok4_bc_gaudi2.c — h156/W-D: the q8_0 4-column prefill tile
// with the h155 packed activation broadcast (the W-A mint chain).
//
// Same operands, index space, arithmetic, loop nest, weight stream, accumulator
// convert, stores and column-tail clamp as `gemv_q8_0_lanes_tok4` (this file is
// that body with TOK_MAC's per-column activation `ld_g`/`gen_addr` pair
// replaced). The shipped tile spends, per column per j step, one global scalar
// load and one address:
//
//   t_x0 = v_i8_ld_g(gen_addr({k0+2jj,   col}, x_q))   // one BYTE broadcast
//   t_x1 = v_i8_ld_g(gen_addr({k0+2jj+1, col}, x_q))
//
// h155/W-A (kernels/bc_probe_gaudi2.c, sim-green) proved that a `v_i32_ld_g`
// off a descriptor whose runtime element size is 4 B returns the WHOLE 4-byte
// word replicated per 32-bit lane, and that `(char256)` of that scalar is a bit
// reinterpretation. One constant-direction i8 SHUFFLE `v_i8_shuffle_b(wc, dir,
// 0, 0)` with dir = 0x80|j then puts byte j in all 256 lanes (64-lane groups
// start on a multiple of 4, so offset j lands on b_j; asserted over all 256
// lanes in tests/bc_probe_test.cpp).
//
// x_q is therefore declared as an i32 view {K/4, n} (4 B elements); the
// dispatch's `_bc` suffix already selects `{ x_q, { k/4, n_tok }, 4 }` in
// gaudi-ops.cpp. Two consecutive j steps of the x2 MAC read consecutive k, so
// ONE 4-byte word covers two steps; a u4 group needs two packed words per
// column:
//
//   word A = x_q[(k0 + 2*jg)/4]     -> bytes k0+2jg .. k0+2jg+3 (steps jg, jg+1)
//   word B = x_q[(k0 + 2*jg)/4 + 1] -> the next four              (steps jg+2, jg+3)
//
// Steps jg and jg+2 use bytes (0,1) = directions 0x80/0x81; steps jg+1 and
// jg+3 use bytes (2,3) = directions 0x82/0x83. The four direction constants
// (plus the shuffle's zero operand) are loop-invariant and rematerialize as
// `mov.i8` inside the group loop, exactly as in the decode body
// (gemv_q8_0_lanes_bc_gaudi2.c). Each broadcast is minted immediately before
// the MAC that consumes it.
//
// h156 register diet (this is the only sim-correct form at this register
// point). The straight port -- all four columns' word A (then word B) live
// across two steps -- compiles to 40 VRF / 6144 B spill VLM and is WRONG in
// the sim: the byte-3 broadcast of word B (k = 7 mod 8) comes out zero. The
// delta-weight basis probe pins it to the activation side (a k-dependent
// weight plane is read correctly), and the aliasing explanation is refuted
// (a negative byte-2 broadcast would have produced -1, not 0). This form loads
// each column's word inside its MAC macro and lets the compiler CSE the two
// same-word loads of a step pair back to one: 8 ld_g + 32 shuffle per group,
// one packed word per column live at a time, 6/6 exact in the sim.
//
// Measured, per .LBB0_7 group loop (.tpcasm): 8 ld_g + 8 gen_addr + 32 shuffle
// + 8 ld_tnsr + 16 mac + 44 mov.i8 + 4 st_l_v + 4 ld_l_v = 171 words in
// 70 non-nop bundles, vs the shipped tile's 32 ld_g + 32 gen_addr + 8 ld_tnsr
// + 16 mac + 57 index/const = 194 words in 71 non-nop bundles. Activation
// loads drop 32 -> 8 (a 4x cut in Load-pipe transactions) but the body still
// spills: 40 VRF / 6656 B spill VLM (the straight port: 6144 B), i.e. 3.25x
// the shipped tile's recorded 2048 B. NO spill_budgets row was added: a row is
// a pass, and this object is a card-free CLOSED item.
//
// Not dispatched by default: GGML_GAUDI_Q8_KERNEL=ggml_gemv_q8_0_lanes_tok4_bc
// selects it for A/B through the real path (kernels/<name>_gaudi2.o, `ggml_`
// prefix stripped). The `_bc` suffix is the i32 descriptor-view seam and the
// `_tok` substring keeps the prefill-name guard satisfied.

#include "sync_gaudi2.h"

#ifndef K2_TOK
#define K2_TOK 4
#endif

#ifndef K2_UJ
#define K2_UJ 4
#endif

#if K2_TOK != 4 || K2_UJ != 4
#error "gemv_q8_0_lanes_tok4_bc is the 4x4 point (word A covers steps jg, jg+1)"
#endif

// Weight load for step jj of a 32-element block: the two k planes the x2 MAC
// consumes at once, shared by every column in the tile. Declares j_w0/j_w1.
// Unchanged from the shipped tile.
#define TOK_W_LOAD(jj)                                                        \
    const int5    j_wa = {(k0 + 2 * (jj)) * NP + row0, 0, 0, 0, 0};           \
    const char256 j_w0 = v_i8_ld_tnsr_b(j_wa, w_q);                           \
    const int5    j_wb = {(k0 + 2 * (jj) + 1) * NP + row0, 0, 0, 0, 0};       \
    const char256 j_w1 = v_i8_ld_tnsr_b(j_wb, w_q);

// One column's contribution at step jj: load that column's packed word (the
// only packed word live in the body), mint both byte broadcasts (byte d0 and
// byte d1 of each lane's own 4-byte group), then one x2 MAC over the shared
// weight pair. Same operand order as the shipped tile. The second shuffle
// writes over the load destination, so a column holds one packed register.
// h156 register diet: v1 kept all four columns' words A (then B) live across
// two steps; this keeps one word per column and reloads it for the second
// step, trading Load-pipe words for VRF.
#define TOK_MAC_BC(t, widx, col, d0, d1)                                      \
    {                                                                         \
        const int5    t_wi = {(widx), (col), 0, 0, 0};                        \
        char256       t_w  = (char256) v_i32_ld_g(gen_addr(t_wi, x_q));        \
        const char256 t_x0 = v_i8_shuffle_b(t_w, (d0), 0, (char256) 0);       \
        t_w = v_i8_shuffle_b(t_w, (d1), 0, (char256) 0);                      \
        ia##t = v_i8_mac_x2_b(t_x0, j_w0, t_w, j_w1, ia##t);                  \
    }

// One j step for the whole 4-column tile: the shared weight pair, then one MAC
// per column (same order as the shipped TOK_ALL). `widx` is the packed word's
// k index: (k0 + 2*jj)/4 for steps jg and jg+1, +1 for jg+2 and jg+3.
#define TOK_STEP(jj, widx, d0, d1)                                            \
    {                                                                         \
        TOK_W_LOAD(jj)                                                        \
        TOK_MAC_BC(0, widx, col0, d0, d1)                                     \
        TOK_MAC_BC(1, widx, col1, d0, d1)                                     \
        TOK_MAC_BC(2, widx, col2, d0, d1)                                     \
        TOK_MAC_BC(3, widx, col3, d0, d1)                                     \
    }

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);    // padded rows (repack multiple of 256)
    const int B  = get_dim_size(w_d, 1);    // dim1 = 32-element scale blocks

    // Loop-invariant shuffle directions: byte j of the lane's own 4-byte group.
    // With 64 g + j the pattern index is j (64 g % 4 == 0), so every lane gets
    // b_j. The `v_i8_shuffle_b` zero operand is shared as well. Declared here
    // and left to rematerialize as `mov.i8` inside the loop (the decode body's
    // measured pattern: they cost no register).
    const uchar256 s_dir0 = (uchar256) 0x80;
    const uchar256 s_dir1 = (uchar256) 0x81;
    const uchar256 s_dir2 = (uchar256) 0x82;
    const uchar256 s_dir3 = (uchar256) 0x83;

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * 256;

        const int c_end = end[1];

        for (int c0 = start[1]; c0 < c_end; c0 += K2_TOK)
        {
            // Column indices of this tile. Dead lanes re-read the last real
            // column (in-range) and are masked off at the store instead. Same
            // clamp as the shipped tile.
            const int col0 = c0;
            const int col1 = (c0 + 1 < c_end) ? (c0 + 1) : (c_end - 1);
            const int col2 = (c0 + 2 < c_end) ? (c0 + 2) : (c_end - 1);
            const int col3 = (c0 + 3 < c_end) ? (c0 + 3) : (c_end - 1);

            // one float accumulator set per column in the tile, carried across
            // the block loop (the int32 accumulators are per block, below)
            float64 a00 = 0.0f, a10 = 0.0f, a20 = 0.0f, a30 = 0.0f;
            float64 a01 = 0.0f, a11 = 0.0f, a21 = 0.0f, a31 = 0.0f;
            float64 a02 = 0.0f, a12 = 0.0f, a22 = 0.0f, a32 = 0.0f;
            float64 a03 = 0.0f, a13 = 0.0f, a23 = 0.0f, a33 = 0.0f;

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
                const int5    xb1 = {b, col1, 0, 0, 0};
                const float64 xs1 = v_f32_ld_g(gen_addr(xb1, x_d));
                const int5    xb2 = {b, col2, 0, 0, 0};
                const float64 xs2 = v_f32_ld_g(gen_addr(xb2, x_d));
                const int5    xb3 = {b, col3, 0, 0, 0};
                const float64 xs3 = v_f32_ld_g(gen_addr(xb3, x_d));

                int256 ia0 = {0, 0, 0, 0};
                int256 ia1 = {0, 0, 0, 0};
                int256 ia2 = {0, 0, 0, 0};
                int256 ia3 = {0, 0, 0, 0};

                // 16 j steps per 32-element block, 4 per group: two packed
                // activation words per column cover the group (a word serves
                // the two steps whose k bytes it holds), reloaded per step.
                for (int jg = 0; jg < 16; jg += K2_UJ)
                {
                    const int wA = (k0 + 2 * jg) / 4;

                    // word A: steps jg, jg+1 (bytes 0..3)
                    TOK_STEP(jg + 0, wA, s_dir0, s_dir1)
                    TOK_STEP(jg + 1, wA, s_dir2, s_dir3)

                    // word B: steps jg+2, jg+3 (bytes of the next word)
                    TOK_STEP(jg + 2, wA + 1, s_dir0, s_dir1)
                    TOK_STEP(jg + 3, wA + 1, s_dir2, s_dir3)
                }

                // widen + fold each column's block scale in (shipped sequence)
                {
                    const float256 bs = convert_int256_to_float256(ia0, SW_LINEAR);
                    a00 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs0, a00);
                    a10 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs0, a10);
                    a20 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs0, a20);
                    a30 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs0, a30);
                }
                {
                    const float256 bs = convert_int256_to_float256(ia1, SW_LINEAR);
                    a01 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs1, a01);
                    a11 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs1, a11);
                    a21 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs1, a21);
                    a31 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs1, a31);
                }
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
            }

            // Row tail needs no predicate: the tensor unit clips stores to the
            // output descriptor's dims[0] (K20, gaudi-bringup pad_probe). Only
            // the column tail of the last tile is predicated. Shipped logic.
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
            TOK_STORE(1, col1, a01, a11, a21, a31)
            TOK_STORE(2, col2, a02, a12, a22, a32)
            TOK_STORE(3, col3, a03, a13, a23, a33)
#undef TOK_STORE
        }
    }

}
