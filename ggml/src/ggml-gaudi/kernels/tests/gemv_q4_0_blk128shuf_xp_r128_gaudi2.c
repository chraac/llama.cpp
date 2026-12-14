// gemv_q4_0_blk128shuf_xp_r128_gaudi2.c — h1362: the shipped xp body
// (gemv_q4_0_blk128shuf_xp_gaudi2.c) with a 128-row work item instead of 512:
// one 128-row tile of the weight plane per item.
//
// GEOMETRY: item rb covers rows [rb*128, rb*128 + 128): tile bi = rb & 3 of
// superblock rb >> 2, so the cursor starts at
// (rb >> 2) * B * 8192 + (rb & 3) * 2048 and the chunk cursor advances 256 B
// per chunk (8 chunks = 2048 B per block). The index space is N / 128.
//
// Everything else is the shipped body's: the lane map (parity l&1, not the
// row-half bit), the packed activation plane with the block scale in its dead
// bytes, the c0 loop, the SW_LINEAR fold, the epilogue and the stores. The
// output is the shipped body's at the same rows.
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
        const int row0  = rb * 128;
        const int wbase = (rb >> 2) * B * 8192 + (rb & 3) * 2048;

        for (int c = start[1]; c < end[1]; ++c) {
            float128 acc0;
            acc0.v1 = 0.0f;
            acc0.v2 = 0.0f;

            for (int b = 0; b < B; ++b) {
                short256 ia0;
                ia0.v1 = 0;
                ia0.v2 = 0;

                const int wb  = wbase + b * 8192;
                // the packed activation plane is shared by every row block:
                // one 1024-B (4 x 256-B) vector group per 32-k block.
                const int xpb = b * 1024;

                int5 wc = { wb, 0, 0, 0, 0 };
                int5 xc = { xpb, 0, 0, 0, 0 };

                // the counted loop is the c0 group (4 chunks x 1 row tile =
                // 4 chunk-MACs); fold + epilogue run once per 32-k group.
                float64 xs_b = 0.0f;
#pragma unroll 1
                for (int c0 = 0; c0 < 2; ++c0) {
                    const char256 xv0 = v_i8_ld_tnsr_b(xc, x_q);
                    xc[0] += 256;
                    // the block scale rides as exact f32 bits in the dead bytes
                    // 8..11 of every packed-activation vector; one VPU shuffle
                    // broadcasts it.
                    xs_b              = v_f32_shuffle_b((float64) xv0, (uchar256) (0x80 | 2), 0, (float64) xv0);
                    const char256 xv1 = v_i8_ld_tnsr_b(xc, x_q);
                    xc[0] += 256;

#define BLK128_C(LO, HI)                                                                                             \
    {                                                                                                                \
        const int5 ix0 = { wc[0], 0, 0, 0, 0 };                                                                      \
        wc[0] += 256;                                                                                                \
        const uchar512 u0 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix0, w_q), 0, (uchar512){ 0 }, 1, 0); \
        ia0               = v_i8_mac_x2_zp_acc16_b(LO, (char256) u0.v1, HI, (char256) u0.v2, -8, ia0);               \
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
#undef BLK128_C
                }

                // the plane carries the scale; the last c0 iteration's
                // broadcast is the block's value.
                const float64 xs = xs_b;

                const float128 f0 = convert_short128_to_float128((short128) (ia0.v1 + ia0.v2), SW_LINEAR);

                // one row scale f16 load per block, consumed immediately
#define BLK128_EPI(F, ROWOFF, ACC)                                                            \
    {                                                                                         \
        const int5     sd = { row0 + (ROWOFF), b, 0, 0, 0 };                                  \
        const float128 wv = convert_half128_to_float128(v_f16_ld_tnsr_b(sd, w_d), SW_LINEAR); \
        ACC               = v_f32_mac_x2_b(v_f32_mul_x2_b((F), wv.v1, wv.v2), xs, xs, ACC);   \
    }
                BLK128_EPI(f0, 0, acc0)
#undef BLK128_EPI
            }

            const int5 o0 = { row0, c, 0, 0, 0 };
            const int5 o1 = { row0 + 64, c, 0, 0, 0 };

            v_f32_st_tnsr(o0, output, acc0.v1);
            v_f32_st_tnsr(o1, output, acc0.v2);
        }
    }
}
