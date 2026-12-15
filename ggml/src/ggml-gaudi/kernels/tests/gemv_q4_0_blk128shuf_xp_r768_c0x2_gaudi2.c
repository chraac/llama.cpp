// gemv_q4_0_blk128shuf_xp_r768_c0x2_gaudi2.c — decode-optimization-phase4
// item B: the shipped 512-row in-plane xp body (gemv_q4_0_blk128shuf_xp) at a
// 768-row work item (6 x 128-row tiles), exact arithmetic.
//
// WHY: N 17408 (gate/up) makes 34 512-row items and the launcher's rule
// ceil(items / ceil(items / 24)) puts them on 17 TPCs, two items (1024 rows)
// on the busiest; a 768-row item makes 23 items -> 23 TPCs, one item (768
// rows) each. The weight plane is, per (512-row plane item, 32-k block),
// [bi 0..3][cc 0..7][256 B] at plane*B*8192 + b*8192 + bi*2048 + cc*256, so a
// 128-row tile is contiguous 2048 B per block and needs no re-pack.
//
// GEOMETRY: item rb covers tiles t = rb*6 .. rb*6+5, i.e. rows
// [rb*768, rb*768+768); tile t is plane item t/4, tile bi = t%4, output rows
// [t*128, t*128+128). Because 6 and the pair stride 2 are even, a pair of
// tiles (t0 = rb*6 + 2*pair, t1 = t0+1) always sits inside ONE 512-row plane
// item (t0%4 is 0 or 2), so the pair's plane base is
// (t0/4)*B*8192 + (t0%4)*2048 and its two tiles are base+0 / base+2048 --
// the r256 body's addressing generalised to tile-pair index t0.
//
// REGISTER WALL: six 128-row tiles cannot be held unrolled in the 40-general
// VRF budget (the shipped 512-row xp body is 39 general, h1362's 512-row
// unroll spilled at 41, and 6 tiles = 12 acc vectors + 12 ia vectors). So the
// body loops over the three tile pairs OUTER to the b loop and runs the exact
// 256-row c0x2 pair schedule (gemv_q4_0_blk128shuf_xp_r256_c0x2_gaudi2.c: 30
// general VRF, the c0 loop unrolled to one straight-line pass per 32-k block)
// per pair. Per-row arithmetic is that body's bit for bit; the activation
// plane is re-read once per pair (3x per item, as the r256 body reads it 2x
// per 512 rows).
//
// LAST ITEM: w_pad = get_dim_size(w_d, 0) is the 512-row padded row count, so
// ntiles = w_pad / 128 is a multiple of 4 and t0 is even; a pair is in range
// iff t0 < ntiles (then t0+1 <= ntiles-1 as well). Out-of-range pairs skip
// all weight/scale loads and stores (item 22 of N 17408 covers tiles
// 132..137: pairs (132,133), (134,135) run, pair (136,137) is skipped).
//
// Everything else is the shipped xp body's: the lane map (parity l&1), the
// packed activation plane with the block scale in its dead bytes, SW_LINEAR
// fold, epilogue and stores.
//
// Probe / opt-in ELF: no sim glue; loaded by name from the stage_probe
// fixture (GAUDI_STAGE_BODY=xp768c0x2) or gated by GGML_GAUDI_GEMV_GATEUP_R768
// for the 27B gate/up launches (Q4_0, n_tok == 1, k == 5120, n == 17408).

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word) {
    sync_publish_behalf(dep_idx, word);

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int B = get_dim_size(w_d, 1);  // dim1 = 32-element scale blocks
    // w_d dim0 = w_pad (the 512-row padded row count); one 128-row tile per
    // 128 rows of the plane.
    const int ntiles = get_dim_size(w_d, 0) / 128;

    const uchar256 lid   = read_lane_id_1b_b();
    const uchar256 qoff  = (uchar256) v_i8_shl_b((char256) v_u8_and_b(lid, 0x01), 1);  // 0 or 2 by lane parity
    const uchar256 ia_lo = v_u8_or_b(qoff, 0x80);                                      // k 4cc  (even) / 4cc+2 (odd)
    const uchar256 ia_hi = v_u8_or_b(qoff, 0x81);                                      // k 4cc+1 (even) / 4cc+3 (odd)

    for (int rb = start[0]; rb < end[0]; ++rb) {
        const int item_row0 = rb * 768;

        for (int c = start[1]; c < end[1]; ++c) {
            // Three tile pairs (256 rows each) = the 768-row item.
            for (int pair = 0; pair < 3; ++pair) {
                const int t0 = rb * 6 + pair * 2;
                if (t0 >= ntiles) {
                    break;  // partial last item: this pair and the rest are out of range
                }
                const int row0  = item_row0 + pair * 256;
                const int wbase = (t0 >> 2) * B * 8192 + (t0 & 3) * 2048;

                float128 acc0;
                acc0.v1 = 0.0f;
                acc0.v2 = 0.0f;
                float128 acc1;
                acc1.v1 = 0.0f;
                acc1.v2 = 0.0f;

                for (int b = 0; b < B; ++b) {
                    short256 ia0;
                    ia0.v1 = 0;
                    ia0.v2 = 0;
                    short256 ia1;
                    ia1.v1 = 0;
                    ia1.v2 = 0;

                    const int wb  = wbase + b * 8192;
                    // the packed activation plane is shared by every row block:
                    // one 1024-B (4 x 256-B) vector group per 32-k block.
                    const int xpb = b * 1024;

                    int5 wc = { wb, 0, 0, 0, 0 };
                    int5 xc = { xpb, 0, 0, 0, 0 };

                    // exact r256 c0x2 pair schedule: one straight-line pass per
                    // 32-k block, the block scale broadcast once.
                    char256 xv0 = v_i8_ld_tnsr_b(xc, x_q);
                    xc[0] += 256;
                    const float64 xs_b = v_f32_shuffle_b((float64) xv0, (uchar256) (0x80 | 2), 0, (float64) xv0);
                    char256 xv1 = v_i8_ld_tnsr_b(xc, x_q);
                    xc[0] += 256;

#define BLK128_C(LO, HI)                                                                                             \
    {                                                                                                                \
        const int5 ix0 = { wc[0], 0, 0, 0, 0 };                                                                      \
        const int5 ix1 = { wc[0] + 2048, 0, 0, 0, 0 };                                                               \
        wc[0] += 256;                                                                                                \
        const uchar512 u0 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix0, w_q), 0, (uchar512){ 0 }, 1, 0); \
        const uchar512 u1 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix1, w_q), 0, (uchar512){ 0 }, 1, 0); \
        ia0               = v_i8_mac_x2_zp_acc16_b(LO, (char256) u0.v1, HI, (char256) u0.v2, -8, ia0);               \
        ia1               = v_i8_mac_x2_zp_acc16_b(LO, (char256) u1.v1, HI, (char256) u1.v2, -8, ia1);               \
    }
                    const uchar256 ib_lo_ = v_u8_or_b(ia_lo, 0x04);
                    const uchar256 ib_hi_ = v_u8_or_b(ia_hi, 0x04);
                    {
                        const char256 lo = v_i8_shuffle_b(xv0, ia_lo, 0, (char256) 0);
                        const char256 hi = v_i8_shuffle_b(xv0, ia_hi, 0, (char256) 0);
                        BLK128_C(lo, hi)
                    }
                    {
                        const char256 lo = v_i8_shuffle_b(xv0, ib_lo_, 0, (char256) 0);
                        const char256 hi = v_i8_shuffle_b(xv0, ib_hi_, 0, (char256) 0);
                        BLK128_C(lo, hi)
                    }
                    {
                        const char256 lo = v_i8_shuffle_b(xv1, ia_lo, 0, (char256) 0);
                        const char256 hi = v_i8_shuffle_b(xv1, ia_hi, 0, (char256) 0);
                        BLK128_C(lo, hi)
                    }
                    {
                        const char256 lo = v_i8_shuffle_b(xv1, ib_lo_, 0, (char256) 0);
                        const char256 hi = v_i8_shuffle_b(xv1, ib_hi_, 0, (char256) 0);
                        BLK128_C(lo, hi)
                    }
                    // the unrolled second c0 iteration
                    xv0 = v_i8_ld_tnsr_b(xc, x_q);
                    xc[0] += 256;
                    xv1 = v_i8_ld_tnsr_b(xc, x_q);
                    xc[0] += 256;
                    {
                        const char256 lo = v_i8_shuffle_b(xv0, ia_lo, 0, (char256) 0);
                        const char256 hi = v_i8_shuffle_b(xv0, ia_hi, 0, (char256) 0);
                        BLK128_C(lo, hi)
                    }
                    {
                        const char256 lo = v_i8_shuffle_b(xv0, ib_lo_, 0, (char256) 0);
                        const char256 hi = v_i8_shuffle_b(xv0, ib_hi_, 0, (char256) 0);
                        BLK128_C(lo, hi)
                    }
                    {
                        const char256 lo = v_i8_shuffle_b(xv1, ia_lo, 0, (char256) 0);
                        const char256 hi = v_i8_shuffle_b(xv1, ia_hi, 0, (char256) 0);
                        BLK128_C(lo, hi)
                    }
                    {
                        const char256 lo = v_i8_shuffle_b(xv1, ib_lo_, 0, (char256) 0);
                        const char256 hi = v_i8_shuffle_b(xv1, ib_hi_, 0, (char256) 0);
                        BLK128_C(lo, hi)
                    }
#undef BLK128_C

                    // the plane carries the scale; the broadcast is the block's value
                    const float64 xs = xs_b;

                    const float128 f0 = convert_short128_to_float128((short128) (ia0.v1 + ia0.v2), SW_LINEAR);
                    const float128 f1 = convert_short128_to_float128((short128) (ia1.v1 + ia1.v2), SW_LINEAR);

                    // one row scale f16 load per tile per block, consumed immediately
#define BLK128_EPI(F, ROWOFF, ACC)                                                            \
    {                                                                                         \
        const int5     sd = { row0 + (ROWOFF), b, 0, 0, 0 };                                  \
        const float128 wv = convert_half128_to_float128(v_f16_ld_tnsr_b(sd, w_d), SW_LINEAR); \
        ACC               = v_f32_mac_x2_b(v_f32_mul_x2_b((F), wv.v1, wv.v2), xs, xs, ACC);   \
    }
                    BLK128_EPI(f0, 0, acc0)
                    BLK128_EPI(f1, 128, acc1)
#undef BLK128_EPI
                }

                const int5 o0 = { row0, c, 0, 0, 0 };
                const int5 o1 = { row0 + 64, c, 0, 0, 0 };
                const int5 o2 = { row0 + 128, c, 0, 0, 0 };
                const int5 o3 = { row0 + 192, c, 0, 0, 0 };

                v_f32_st_tnsr(o0, output, acc0.v1);
                v_f32_st_tnsr(o1, output, acc0.v2);
                v_f32_st_tnsr(o2, output, acc1.v1);
                v_f32_st_tnsr(o3, output, acc1.v2);
            }
        }
    }
}
