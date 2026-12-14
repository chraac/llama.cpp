// gemv_q4_0_blk128shuf_xp_r256_noact_bx2_gaudi2.c — h1362: the 256-row xp
// noact timing ablation with its b loop unrolled by 2.
//
// ABLATION (timing only): everything gemv_q4_0_blk128shuf_xp_r256_noshuf_gaudi2.c
// removes (the 16 operand shuffles per 32-k block), PLUS the two 256-B activation
// loads and the scale broadcast: xv0 / xv1 are the register constants ia_lo /
// ia_hi (both non-zero) and xs_b is 1.0f, so the body is the weight stream +
// converts + MACs + epilogue with no activation read.
//
// UNROLL: the b loop processes TWO 32-k blocks per iteration (blocks b and b+1),
// each with its own four int accumulators and its own weight cursor; inside each
// c0 iteration the four BLK128_C calls of block b are followed by the four of
// block b+1, and the fold + epilogue run for block b then block b+1. An odd B
// runs the last block alone. The outputs are WRONG BY DESIGN -- a timing
// ablation, not a reader.
//
// WHY: a class has N / 512 items, and the launcher uses
// ceil(items / ceil(items / 24)) TPCs, so N 5120 stops at 10 TPCs and N 17408
// at 17. The weight plane is, per (512-row superblock, 32-k block),
// [bi 0..3][cc 0..7][256 B] at rb*B*8192 + b*8192 + bi*2048 + cc*256, so a
// 128-row tile is a contiguous 2048 B per block and a finer item needs no
// re-pack: this body walks the two tiles of one half.
//
// GEOMETRY: item rb covers rows [rb*256, rb*256 + 256): tiles bi = 0,1 for an
// even rb and bi = 2,3 for an odd rb, so the cursor starts at
// (rb >> 1) * B * 8192 + (rb & 1) * 4096 and the chunk cursor advances 256 B
// per chunk (8 chunks = 2048 B per tile per block). The index space is N / 256.
//
// The lane map (parity l&1, not the row-half bit) still selects the two
// non-zero constants; the SW_LINEAR fold, the epilogue and the stores are the
// shipped body's.
//
// Probe ELF: no dispatch name selects it; the h1362 fixture loads it by name.

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word) {
    sync_publish_behalf(dep_idx, word);

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int B = get_dim_size(w_d, 1);  // dim1 = 32-element scale blocks

    const uchar256 lid   = read_lane_id_1b_b();
    const uchar256 qoff  = (uchar256) v_i8_shl_b((char256) v_u8_and_b(lid, 0x01), 1);  // 0 or 2 by lane parity
    const uchar256 ia_lo = v_u8_or_b(qoff, 0x80);                                      // k 4cc  (even) / 4cc+2 (odd)
    const uchar256 ia_hi = v_u8_or_b(qoff, 0x81);                                      // k 4cc+1 (even) / 4cc+3 (odd)

    for (int rb = start[0]; rb < end[0]; ++rb) {
        const int row0  = rb * 256;
        const int wbase = (rb >> 1) * B * 8192 + (rb & 1) * 4096;

        for (int c = start[1]; c < end[1]; ++c) {
            float128 acc0;
            acc0.v1 = 0.0f;
            acc0.v2 = 0.0f;
            float128 acc1;
            acc1.v1 = 0.0f;
            acc1.v2 = 0.0f;

            // UNROLL bx2: two 32-k blocks per iteration; an odd trailing block
            // falls through to the single-block tail below. Wrong output by design.
            const int B2 = B & ~1;
            for (int b = 0; b < B2; b += 2) {
                short256 ia0b;
                ia0b.v1 = 0;
                ia0b.v2 = 0;
                short256 ia1b;
                ia1b.v1 = 0;
                ia1b.v2 = 0;
                short256 ia0c;
                ia0c.v1 = 0;
                ia0c.v2 = 0;
                short256 ia1c;
                ia1c.v1 = 0;
                ia1c.v2 = 0;

                int5 wcb = { wbase + b * 8192, 0, 0, 0, 0 };
                int5 wcc = { wbase + (b + 1) * 8192, 0, 0, 0, 0 };

                // ABLATION: no activation loads and no scale broadcast; the
                // block scale is the constant 1.0f.
                const float64 xs_b = 1.0f;
#define BLK128_C(LO, HI, WC, IA0, IA1)                                                                               \
    {                                                                                                                \
        const int5 ix0 = { (WC)[0], 0, 0, 0, 0 };                                                                    \
        const int5 ix1 = { (WC)[0] + 2048, 0, 0, 0, 0 };                                                             \
        (WC)[0] += 256;                                                                                              \
        const uchar512 u0 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix0, w_q), 0, (uchar512){ 0 }, 1, 0); \
        const uchar512 u1 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix1, w_q), 0, (uchar512){ 0 }, 1, 0); \
        IA0               = v_i8_mac_x2_zp_acc16_b(LO, (char256) u0.v1, HI, (char256) u0.v2, -8, IA0);               \
        IA1               = v_i8_mac_x2_zp_acc16_b(LO, (char256) u1.v1, HI, (char256) u1.v2, -8, IA1);               \
    }
                // ABLATION: the operand shuffles are gone; the register
                // constants feed the MACs directly. Wrong output by design.
                // wright's shape: the counted loop is the c0 group (4 chunks x
                // 2 row tiles = 8 chunk-MACs); fold + epilogue run once per
                // 32-k group, OUTSIDE it.
#pragma unroll 1
                for (int c0 = 0; c0 < 2; ++c0) {
                    // block b
                    {
                        const char256 lo = (char256) ia_lo;
                        const char256 hi = (char256) ia_lo;
                        BLK128_C(lo, hi, wcb, ia0b, ia1b)
                    }
                    {
                        const char256 lo = (char256) ia_lo;
                        const char256 hi = (char256) ia_lo;
                        BLK128_C(lo, hi, wcb, ia0b, ia1b)
                    }
                    {
                        const char256 lo = (char256) ia_hi;
                        const char256 hi = (char256) ia_hi;
                        BLK128_C(lo, hi, wcb, ia0b, ia1b)
                    }
                    {
                        const char256 lo = (char256) ia_hi;
                        const char256 hi = (char256) ia_hi;
                        BLK128_C(lo, hi, wcb, ia0b, ia1b)
                    }
                    // block b + 1
                    {
                        const char256 lo = (char256) ia_lo;
                        const char256 hi = (char256) ia_lo;
                        BLK128_C(lo, hi, wcc, ia0c, ia1c)
                    }
                    {
                        const char256 lo = (char256) ia_lo;
                        const char256 hi = (char256) ia_lo;
                        BLK128_C(lo, hi, wcc, ia0c, ia1c)
                    }
                    {
                        const char256 lo = (char256) ia_hi;
                        const char256 hi = (char256) ia_hi;
                        BLK128_C(lo, hi, wcc, ia0c, ia1c)
                    }
                    {
                        const char256 lo = (char256) ia_hi;
                        const char256 hi = (char256) ia_hi;
                        BLK128_C(lo, hi, wcc, ia0c, ia1c)
                    }
                }
#undef BLK128_C

                // the ablation's constant scale
                const float64 xs = xs_b;

                const float128 f0b = convert_short128_to_float128((short128) (ia0b.v1 + ia0b.v2), SW_LINEAR);
                const float128 f1b = convert_short128_to_float128((short128) (ia1b.v1 + ia1b.v2), SW_LINEAR);
                const float128 f0c = convert_short128_to_float128((short128) (ia0c.v1 + ia0c.v2), SW_LINEAR);
                const float128 f1c = convert_short128_to_float128((short128) (ia1c.v1 + ia1c.v2), SW_LINEAR);

                // one row scale f16 load per tile per block, consumed immediately
#define BLK128_EPI(F, ROWOFF, BIDX, ACC)                                                      \
    {                                                                                         \
        const int5     sd = { row0 + (ROWOFF), (BIDX), 0, 0, 0 };                             \
        const float128 wv = convert_half128_to_float128(v_f16_ld_tnsr_b(sd, w_d), SW_LINEAR); \
        ACC               = v_f32_mac_x2_b(v_f32_mul_x2_b((F), wv.v1, wv.v2), xs, xs, ACC);   \
    }
                BLK128_EPI(f0b, 0, b, acc0)
                BLK128_EPI(f1b, 128, b, acc1)
                BLK128_EPI(f0c, 0, b + 1, acc0)
                BLK128_EPI(f1c, 128, b + 1, acc1)
#undef BLK128_EPI
            }

            if (B & 1) {
                // the last block alone: the base body's single-block code
                const int b = B - 1;
                short256 ia0;
                ia0.v1 = 0;
                ia0.v2 = 0;
                short256 ia1;
                ia1.v1 = 0;
                ia1.v2 = 0;

                int5 wc = { wbase + b * 8192, 0, 0, 0, 0 };

                // ABLATION: no activation loads and no scale broadcast; the
                // block scale is the constant 1.0f.
                const float64 xs_b = 1.0f;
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
                // ABLATION: the operand shuffles are gone; the register
                // constants feed the MACs directly. Wrong output by design.
#pragma unroll 1
                for (int c0 = 0; c0 < 2; ++c0) {
                    {
                        const char256 lo = (char256) ia_lo;
                        const char256 hi = (char256) ia_lo;
                        BLK128_C(lo, hi)
                    }
                    {
                        const char256 lo = (char256) ia_lo;
                        const char256 hi = (char256) ia_lo;
                        BLK128_C(lo, hi)
                    }
                    {
                        const char256 lo = (char256) ia_hi;
                        const char256 hi = (char256) ia_hi;
                        BLK128_C(lo, hi)
                    }
                    {
                        const char256 lo = (char256) ia_hi;
                        const char256 hi = (char256) ia_hi;
                        BLK128_C(lo, hi)
                    }
                }
#undef BLK128_C

                // the ablation's constant scale
                const float64 xs = xs_b;

                const float128 f0 = convert_short128_to_float128((short128) (ia0.v1 + ia0.v2), SW_LINEAR);
                const float128 f1 = convert_short128_to_float128((short128) (ia1.v1 + ia1.v2), SW_LINEAR);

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
