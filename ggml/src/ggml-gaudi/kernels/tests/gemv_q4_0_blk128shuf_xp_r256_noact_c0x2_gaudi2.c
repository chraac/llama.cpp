// gemv_q4_0_blk128shuf_xp_r256_noact_c0x2_gaudi2.c — h1362: the 256-row xp
// noact timing ablation with its c0 loop unrolled by 2.
//
// ABLATION (timing only): everything gemv_q4_0_blk128shuf_xp_r256_noshuf_gaudi2.c
// removes (the 16 operand shuffles per 32-k block), PLUS the two 256-B activation
// loads and the scale broadcast: xv0 / xv1 are the register constants ia_lo /
// ia_hi (both non-zero) and xs_b is 1.0f, so the body is the weight stream +
// converts + MACs + epilogue with no activation read.
//
// UNROLL: the base body's 2-iteration c0 loop is unrolled by 2 — one pass per
// 32-k block issues all EIGHT BLK128_C calls (lo, lo, hi, hi, then the same
// four again) with the same weight cursor walking 256 B per call, so no inner
// c0 loop remains. The outputs are WRONG BY DESIGN -- a timing ablation, not a
// reader.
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

            for (int b = 0; b < B; ++b) {
                short256 ia0;
                ia0.v1 = 0;
                ia0.v2 = 0;
                short256 ia1;
                ia1.v1 = 0;
                ia1.v2 = 0;

                const int wb  = wbase + b * 8192;

                // ONE weight cursor walked 256 B per chunk; the tile offset is a
                // constant addend, so two tile cursors do not stay live.
                int5 wc = { wb, 0, 0, 0, 0 };

                // ABLATION: no activation loads and no scale broadcast; the
                // block scale is the constant 1.0f.
                const float64 xs_b = 1.0f;
                // UNROLL c0x2: all eight chunk-MACs of this 32-k block issue in
                // one straight-line pass; no c0 loop remains. Wrong output by design.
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
                // the unrolled second c0 iteration: the same four calls again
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
#undef BLK128_C

                // the ablation's constant scale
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
