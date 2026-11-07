// gemv_q8_0_lanes_splitk_tok_adiet_gaudi2.c — Q8_0 split-K GEMV with a column
// tile (K44), plus the h99 activation-side K21 walker.
//
// h100: this is h99's `variant.c` (dev c178e5883) as its own ELF, so the shipped
// tok2 diet (gemv_q8_0_lanes_splitk_tok_gaudi2.c, -DK2_IDXWALK=1) stays
// byte-identical and loadable as the card A/B control. Body diff against that
// source is exactly two hunks: K44_MAC walks each column's two activation
// coordinates (xka##t/xkb##t, dim0 += 2 per j step), and the int5 walkers are
// declared once per block beside the weight walkers. Compile recipe is the
// shipped diet's: -DK2_TOK=2 -DSPLITK_S=4 -DK2_IDXWALK=1.
//
// Same operands, index space, slice split and {N, S, n} partial plane as
// gemv_q8_0_lanes_splitk_gaudi2.c (the K22/K42 split-K kernel), with the
// K2_TOK-column tile of gemv_q8_0_lanes_tok_gaudi2.c (the K24/K25 split-1
// kernel) put inside its block loop.
//
// Why: the shipped split-K nest runs the column loop OUTSIDE the block loop,
// and every weight-side operand -- the two w_d scale vectors (wl/wh) and the
// two w_q payload vectors a j step consumes -- depends on `b` and the row block
// only, never on the column. Each column therefore re-reads the item's whole
// weight slice: 512 columns x 62.4 MB = ~32 GB for 60.1 GFLOP at m=4096,
// k=14336. K42 took the body off instruction issue and onto the TPC pipe
// (~90 % of ~2 TB/s at n=512), so the one lever left is holding a weight pair
// in registers and accumulating K2_TOK columns against it before advancing k:
// the weight traffic halves at K2_TOK=2 and quarters at 4.
//
// Nest (one work item = row block it/SPLITK_S, k slice it%SPLITK_S):
//
//   for c0 in columns, step K2_TOK
//       K2_TOK accumulator sets (float64 x4 chunks each)
//       for b in [b0, b1)
//           wl/wh : ONE w_d read pair, shared by the whole tile
//           xs_t  : one activation block scale per column
//           for j in the 4-step group (K2's written-out steps)
//               j_w0/j_w1 : ONE w_q payload pair, shared by the whole tile
//               one v_i8_mac_x2_b per column
//           K2_TOK folds (int -> float, per-column xs, shared wl/wh)
//       K2_TOK predicated partial stores (row tail as shipped)
//
// The dead lanes of a short last tile (n not a multiple of K2_TOK) clamp onto
// the last real column and are masked off at the store, exactly as
// gemv_q8_0_lanes_tok_gaudi2.c:95-106; nothing is written past c_end.
//
// One body, three -D values (the sim/mock/loader name rule turns
// -DK2_TOK=T into ggml_gemv_q8_0_lanes_splitk4_tokT):
//   tok1  control: must emit the shipped K2 body plus tile scaffolding, so a
//         words/MAC gap at T=1 prices the scaffolding itself;
//   tok2  first shipping candidate (traffic 32 -> 16 GB at n=512);
//   tok4  the register stretch: 4 accumulator sets + 4 int256 + 4 xs against
//         the 8 shared weight vectors and a 40-entry VRF.
// The j group is written out K2_UJ steps at a time as K2 does (4 by default) on
// purpose: a `#pragma unroll` caps at 8 and measured slower (h4-notes §25.1).
// K2_UJ is the second axis of the product that has to fit in the VRF, so the
// plan's spill fallback (sweep TOK x UJ = 4x4, 4x2, 2x4 as h24 did) is a -D on
// this one body: measured here 2026-11-03, T=4/UJ=4 spills 2048 B to VLM.

#ifndef K2_TOK
#define K2_TOK 2
#endif

#ifndef K2_UJ
#define K2_UJ 4
#endif

#ifndef SPLITK_S
#define SPLITK_S 4
#endif

#include "sync_gaudi2.h"

#if K2_TOK != 1 && K2_TOK != 2 && K2_TOK != 4
#error "K2_TOK must be 1, 2 or 4"
#endif

#if K2_UJ != 2 && K2_UJ != 4 && K2_UJ != 8 && K2_UJ != 16
#error "K2_UJ must be 2, 4, 8 or 16"
#endif

#if SPLITK_S != 4
#error "the split-K tile is written against the shipped S=4 slice count"
#endif

// h82: the K21 int5 walker on the *weight* side. Each x2 step consumes two
// k planes 2*NP apart and the 16 steps of a block walk that index upward, so a
// single register advanced by 2*NP replaces a fresh {k*NP + row0} per load.
// Kept behind K2_IDXWALK so the shipped compile emits the byte-identical body
// (the diet is a separate ELF; it becomes the dispatch name only if the card
// A/B clears the 5 % bar). Measured 2026-11-06 at a66bc26ad: the innermost
// loop 48 -> 42 cycle-words, SPU 47 -> 35, Load 43 -> 38, binding bound 47 -> 38
// (SPU-bound -> Load-bound), VLM 0 unchanged.
#ifndef K2_IDXWALK
#define K2_IDXWALK 0
#endif

#if K2_IDXWALK
// Weight pair for step jj of a 32-element block: two walked coordinate
// registers, advanced in place. The x2 MAC's two planes are CONSECUTIVE k
// (k, k+1), so the pair is two walkers offset by one NP and each advancing
// 2*NP per step -- a single walker advanced between the pair reads k+2 and the
// sim rejects it (5118 vs 88.5 at K64N300, the first build of this diet).
// Declares j_w0/j_w1.
#define K44_W_LOAD(jj)                                                        \
    const char256 j_w0 = v_i8_ld_tnsr_b(wai, w_q);                            \
    wai[0] += 2 * NP;                                                         \
    const char256 j_w1 = v_i8_ld_tnsr_b(wbi, w_q);                            \
    wbi[0] += 2 * NP;
#else
// Weight pair for step jj of a 32-element block: the two k planes the x2 MAC
// consumes at once, shared by every column in the tile. Declares j_w0/j_w1.
#define K44_W_LOAD(jj)                                                        \
    const int5    j_wa = {(k0 + 2 * (jj)) * NP + row0, 0, 0, 0, 0};           \
    const char256 j_w0 = v_i8_ld_tnsr_b(j_wa, w_q);                           \
    const int5    j_wb = {(k0 + 2 * (jj) + 1) * NP + row0, 0, 0, 0, 0};       \
    const char256 j_w1 = v_i8_ld_tnsr_b(j_wb, w_q);
#endif

// One column's contribution: the two activation loads and one x2 MAC over the
// shared weight pair. Same operand order as the shipped split-K kernel.
#define K44_MAC(t, jj)                                                        \
    {                                                                         \
        const char256 t_x0 = v_i8_ld_g(gen_addr(xka##t, x_q));                \
        const char256 t_x1 = v_i8_ld_g(gen_addr(xkb##t, x_q));                \
        xka##t[0] += 2;                                                       \
        xkb##t[0] += 2;                                                       \
        ia##t = v_i8_mac_x2_b(t_x0, j_w0, t_x1, j_w1, ia##t);                 \
    }

// Extra MACs for the columns beyond the first, selected once by K2_TOK so the
// emitted code matches the factor exactly (tok_gaudi2.c's TOK_MAC_1 shape).
#if K2_TOK == 1
#define K44_MAC_1(jj)
#elif K2_TOK == 2
#define K44_MAC_1(jj) K44_MAC(1, jj)
#else
#define K44_MAC_1(jj) K44_MAC(1, jj) K44_MAC(2, jj) K44_MAC(3, jj)
#endif

// One j step: the shared weight pair, then one MAC per column in the tile.
#define K44_STEP(jj)                                                          \
    {                                                                         \
        K44_W_LOAD(jj)                                                        \
        K44_MAC(0, jj)                                                        \
        K44_MAC_1(jj)                                                         \
    }

// Widen one column's int accumulator and fold its activation block scale in
// against the shared w_d scales. Per column, so the float order is the shipped
// one: b ascending, j in groups of 4, one scale multiply per block.
#define K44_FOLD(t, iat, xs)                                                  \
    {                                                                         \
        const float256 t_bs = convert_int256_to_float256(iat, SW_LINEAR);     \
        a0##t = v_f32_mac_b(v_f32_mul_b(t_bs.v1, wl.v1), xs, a0##t);          \
        a1##t = v_f32_mac_b(v_f32_mul_b(t_bs.v2, wl.v2), xs, a1##t);          \
        a2##t = v_f32_mac_b(v_f32_mul_b(t_bs.v3, wh.v1), xs, a2##t);          \
        a3##t = v_f32_mac_b(v_f32_mul_b(t_bs.v4, wh.v2), xs, a3##t);          \
    }

// One column's partials: (row, slice, column), row tail exactly as the shipped
// kernel (left0..left3 are row-block quantities). The column tail is the tile's
// addition: a dead lane's accumulator is recomputed but never stored.
#define K44_STORE(t, cs, a0, a1, a2, a3)                                      \
    if (c0 + (t) < c_end) {                                                   \
        const int5 t_o0 = {row0,       s, (cs), 0, 0};                        \
        const int5 t_o1 = {row0 + 64,  s, (cs), 0, 0};                        \
        const int5 t_o2 = {row0 + 128, s, (cs), 0, 0};                        \
        const int5 t_o3 = {row0 + 192, s, (cs), 0, 0};                        \
        if (left0 >= 64)                                                      \
        {                                                                     \
            v_f32_st_tnsr(t_o0, output, (a0));                                \
        }                                                                     \
        else if (left0 > 0)                                                   \
        {                                                                     \
            v_f32_st_tnsr_partial(t_o0, output, (a0), left0 - 1, 0);          \
        }                                                                     \
        if (left1 >= 64)                                                      \
        {                                                                     \
            v_f32_st_tnsr(t_o1, output, (a1));                                \
        }                                                                     \
        else if (left1 > 0)                                                   \
        {                                                                     \
            v_f32_st_tnsr_partial(t_o1, output, (a1), left1 - 1, 0);          \
        }                                                                     \
        if (left2 >= 64)                                                      \
        {                                                                     \
            v_f32_st_tnsr(t_o2, output, (a2));                                \
        }                                                                     \
        else if (left2 > 0)                                                   \
        {                                                                     \
            v_f32_st_tnsr_partial(t_o2, output, (a2), left2 - 1, 0);          \
        }                                                                     \
        if (left3 >= 64)                                                      \
        {                                                                     \
            v_f32_st_tnsr(t_o3, output, (a3));                                \
        }                                                                     \
        else if (left3 > 0)                                                   \
        {                                                                     \
            v_f32_st_tnsr_partial(t_o3, output, (a3), left3 - 1, 0);          \
        }                                                                     \
    }

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);
    const int N  = get_dim_size(output, 0);  // real rows
    const int B  = get_dim_size(w_d, 1);     // 32-element scale blocks

    for (int it = start[0]; it < end[0]; ++it)
    {
        const int rb   = it / SPLITK_S;
        const int s    = it % SPLITK_S;
        const int row0 = rb * 256;

        const int left0 = N - row0;
        const int left1 = left0 - 64;
        const int left2 = left1 - 64;
        const int left3 = left2 - 64;

        // this slice's 32-block range: boundaries stay 32-aligned, so every
        // block scale is applied exactly once
        const int b0 = (s * B) / SPLITK_S;
        const int b1 = ((s + 1) * B) / SPLITK_S;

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
            // the block loop (the int accumulators are per block, below)
            float64 a00 = 0.0f, a10 = 0.0f, a20 = 0.0f, a30 = 0.0f;
#if K2_TOK >= 2
            float64 a01 = 0.0f, a11 = 0.0f, a21 = 0.0f, a31 = 0.0f;
#endif
#if K2_TOK >= 4
            float64 a02 = 0.0f, a12 = 0.0f, a22 = 0.0f, a32 = 0.0f;
            float64 a03 = 0.0f, a13 = 0.0f, a23 = 0.0f, a33 = 0.0f;
#endif

            for (int b = b0; b < b1; ++b)
            {
                const int k0 = b * 32;
#if K2_IDXWALK
                // h82: two weight coordinate registers for the block's 16
                // steps -- the x2 pair is (k, k+1), each walks by 2*NP
                int5 wai = {k0 * NP + row0, 0, 0, 0, 0};
                int5 wbi = {(k0 + 1) * NP + row0, 0, 0, 0, 0};
#endif
                // h99: the K21 activation walker. The body steps k in twos
                // (k0 + 2*jj, k0 + 2*jj + 1), so each column carries two int5s
                // offset by one k plane and each advances dim0 by 2 per step.
                int5 xka0 = {k0,     col0, 0, 0, 0};
                int5 xkb0 = {k0 + 1, col0, 0, 0, 0};
#if K2_TOK >= 2
                int5 xka1 = {k0,     col1, 0, 0, 0};
                int5 xkb1 = {k0 + 1, col1, 0, 0, 0};
#endif
#if K2_TOK >= 4
                int5 xka2 = {k0,     col2, 0, 0, 0};
                int5 xkb2 = {k0 + 1, col2, 0, 0, 0};
                int5 xka3 = {k0,     col3, 0, 0, 0};
                int5 xkb3 = {k0 + 1, col3, 0, 0, 0};
#endif

                // shared by every column of the tile, once per block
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

                // 16 j steps per 32-element block, K2_UJ of them written out
                // per group: one weight pair per step shared by the whole tile,
                // then one x2 MAC per column.
                for (int jg = 0; jg < 16; jg += K2_UJ)
                {
                    K44_STEP(jg + 0)
#if K2_UJ >= 2
                    K44_STEP(jg + 1)
#endif
#if K2_UJ >= 4
                    K44_STEP(jg + 2)
                    K44_STEP(jg + 3)
#endif
#if K2_UJ >= 8
                    K44_STEP(jg + 4)
                    K44_STEP(jg + 5)
                    K44_STEP(jg + 6)
                    K44_STEP(jg + 7)
#endif
#if K2_UJ >= 16
                    K44_STEP(jg + 8)
                    K44_STEP(jg + 9)
                    K44_STEP(jg + 10)
                    K44_STEP(jg + 11)
                    K44_STEP(jg + 12)
                    K44_STEP(jg + 13)
                    K44_STEP(jg + 14)
                    K44_STEP(jg + 15)
#endif
                }

                K44_FOLD(0, ia0, xs0)
#if K2_TOK >= 2
                K44_FOLD(1, ia1, xs1)
#endif
#if K2_TOK >= 4
                K44_FOLD(2, ia2, xs2)
                K44_FOLD(3, ia3, xs3)
#endif
            }

            // partials: (row, slice, column); row tail as shipped, column tail
            // predicated on the real column
            K44_STORE(0, col0, a00, a10, a20, a30)
#if K2_TOK >= 2
            K44_STORE(1, col1, a01, a11, a21, a31)
#endif
#if K2_TOK >= 4
            K44_STORE(2, col2, a02, a12, a22, a32)
            K44_STORE(3, col3, a03, a13, a23, a33)
#endif
        }
    }

}
