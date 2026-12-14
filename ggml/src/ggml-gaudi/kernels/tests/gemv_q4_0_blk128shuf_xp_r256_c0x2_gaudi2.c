// gemv_q4_0_blk128shuf_xp_r256_c0x2_gaudi2.c — h1362: the shipped 256-row xp
// body (gemv_q4_0_blk128shuf_xp_r256_gaudi2.c) with its c0 loop unrolled by 2.
//
// EXACT BODY: the output is the base body's, bit for bit. The c0 loop is
// unrolled (one straight-line pass per 32-k block: xv0 / xv1 are loaded once
// per chunk pair and the block scale is broadcast once) and the eight chunk
// groups issue in the same order the two loop iterations produce, so each
// accumulator sees the same sequence of MACs.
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
// UNROLL: the base body's 2-iteration c0 loop is unrolled by 2 — one pass per
// 32-k block issues all EIGHT BLK128_C calls (xv0: ia, ib; xv1: ia, ib; then
// the next pair again), the same weight cursor walking 256 B per call, so no
// inner c0 loop remains. The activation plane's four 256-B vectors are read in
// two pairs so only two are live at a time, as in the base. Exact body.
//
// Everything else is the shipped body's: the lane map (parity l&1, not the
// row-half bit), the packed activation plane with the block scale in its dead
// bytes, the SW_LINEAR fold, the epilogue and the stores. The output is the
// shipped body's at the same rows.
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
                // the packed activation plane is shared by every row block:
                // one 1024-B (4 x 256-B) vector group per 32-k block.
                const int xpb = b * 1024;

                // ONE weight cursor walked 256 B per chunk; the tile offset is a
                // constant addend, so two tile cursors do not stay live.
                int5 wc = { wb, 0, 0, 0, 0 };
                int5 xc = { xpb, 0, 0, 0, 0 };

                // UNROLL c0x2: the base body's 2-iteration c0 loop is unrolled
                // by 2. Each chunk pair is computed immediately before its MACs
                // so only two operands are live at a time; the block scale is
                // broadcast once (all four plane vectors carry the same exact
                // f32 bits, see the plane contract in the shipped body).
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
                // the unrolled second c0 iteration: the next two plane vectors,
                // the same four chunk groups (ia, ib for each), the same cursor.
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
