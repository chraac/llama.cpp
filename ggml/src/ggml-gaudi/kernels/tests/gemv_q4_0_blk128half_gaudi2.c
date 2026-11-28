// gemv_q4_0_blk128half_gaudi2.c — h1064: the Q4_0 decode body on 256-row
// HALF items (RB=2 row blocks of 128 rows), the same blk128 plane, the same
// arithmetic per output row, and — by construction — bit-identical output.
//
// This is a copy of the shipped body (gemv_q4_0_blk128shuf_gaudi2.c, 512-row
// items, 4 row blocks) with EXACTLY three changes (plan h1064 item 0/RESULT 0):
//
//   1  the weight base is a half-block offset:
//        shipped:  wbase = rb * B * 8192
//        half:     wbase = (rb >> 1) * B * 8192 + (rb & 1) * 4096
//      so work item rb = 2g + h reads bytes [4096h, 4096h+4096) of every 8 KiB
//      block (= bi pair 0,1 for h=0 or bi pair 2,3 for h=1). This is a pure
//      partition of the existing plane: disjoint, complete, no byte twice.
//   2  two weight loads at wc[0] + {0, 2048} instead of four at {0, 2048, 4096,
//      6144}, and two accumulators (ia0, ia1) instead of four. The four
//      BLK128_C calls are unchanged: the bi selection lives entirely in the
//      loads and accumulators inside the macro, and the only thing the four
//      calls vary is the activation operand (xv0/xv1 x ia/ib).
//   3  the epilogue covers two 128-row blocks at row0 + {0, 128} (with
//      row0 = (rb >> 1) * 512 + (rb & 1) * 256, the item's own absolute row
//      base), i.e. two BLK128_EPI chains and four 128-row stores instead of
//      four chains and eight stores. `w_d {w_pad, nb}` is row-indexed by the
//      absolute output row, so the BLK128_EPI form is unchanged.
//
// Consequences, measured / reasoned in the plan:
//   * per output row the arithmetic is the SAME sequence of b-ordered
//     `acc += f*wv*xs`, so the rung's expectation is BITWISE EQUAL (RESULT 0).
//   * register pressure FALLS: two float128 accumulators instead of four, so
//     VRF lands under the shipped body's 39.
//   * the real cost is the activation shuffle: each v_i8_shuffle_b result now
//     serves two bi instead of four, i.e. 2x the shuffles per weight byte, and
//     each work item walks the whole per-token activation plane, so the
//     activation READ volume doubles. The price is what this ELF measures.
//
// Loaded by name from the stage_probe rung (GAUDI_STAGE_BODY=half); no sim
// test, no glue blob -- own ELF so the shipped body's schedule is untouched (a
// runtime branch would re-emit it).

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int B  = get_dim_size(w_d, 1);    // dim1 = 32-element scale blocks

    // Same real index vectors as the shipped body. The i8 shuffle gather is
    // group-relative (source = 64*(l>>6) + (dir&0x7f); (64g+off)&7 == off), so
    // the dir low bits are the k offset 0..7 inside the 8-k vector. The acc16
    // x2 MAC maps operand byte p -> acc lane 128*(p&1)+(p>>1): operand lane 2r
    // (EVEN) -> acc lane r, lane 2r+1 (ODD) -> acc lane 128+r, and the fold sums
    // those. The activation operand must therefore carry, per chunk, k=4cc at
    // EVEN lanes and k=4cc+2 at ODD lanes (low operand) and 4cc+1 / 4cc+3 (high
    // one); the offset depends on the LANE PARITY l&1, NOT the row-half bit.
    //   ia_lo: even 0x80 (k4cc)   odd 0x82 (k4cc+2)
    //   ia_hi: even 0x81 (4cc+1)  odd 0x83 (4cc+3)
    // The b-pair dir is a |0x04 of the a-pair; built per c0 group and consumed
    // immediately (holding all four prologue vectors spills VLM).
    const uchar256 lid  = read_lane_id_1b_b();
    const uchar256 qoff = (uchar256) v_i8_shl_b((char256) v_u8_and_b(lid, 0x01), 1);  // 0 or 2 by lane parity
    const uchar256 ia_lo = v_u8_or_b(qoff, 0x80);   // k 4cc  (even) / 4cc+2 (odd)
    const uchar256 ia_hi = v_u8_or_b(qoff, 0x81);   // k 4cc+1(even) / 4cc+3 (odd)

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        // rb = 2g + h: item rb is the h-half (256 rows) of 512-row group g.
        // row0 is the item's absolute output-row base; wbase points at the
        // h-half of group g's weight plane (the (rb & 1) * 4096 term).
        const int row0  = (rb >> 1) * 512 + (rb & 1) * 256;
        const int wbase = (rb >> 1) * B * 8192 + (rb & 1) * 4096;

        for (int c = start[1]; c < end[1]; ++c)
        {
            float128 acc0; acc0.v1 = 0.0f; acc0.v2 = 0.0f;
            float128 acc1; acc1.v1 = 0.0f; acc1.v2 = 0.0f;

            for (int b = 0; b < B; ++b)
            {
                short256 ia0; ia0.v1 = 0; ia0.v2 = 0;
                short256 ia1; ia1.v1 = 0; ia1.v2 = 0;

                const int wb = wbase + b * 8192;
                // the packed activation plane is shared by every row block:
                // one 1024-B (4 x 256-B) vector group per 32-k block.
                const int xpb = b * 1024;

                // ONE weight cursor walked 256 B per chunk; the row-block pair
                // is a constant addend, so two block cursors do not stay live.
                int5 wc = {wb, 0, 0, 0, 0};
                int5 xc = {xpb, 0, 0, 0, 0};

                // the counted loop is the c0 group (4 chunks x 2 row blocks = 8
                // chunk-MACs, half the shipped body's 16); fold + epilogue run
                // once per 32-k group, OUTSIDE it.
                #pragma unroll 1
                for (int c0 = 0; c0 < 2; ++c0)
                {
                    const char256 xv0 = v_i8_ld_tnsr_b(xc, x_q); xc[0] += 256;
                    const char256 xv1 = v_i8_ld_tnsr_b(xc, x_q); xc[0] += 256;

                    // chunk pair computed immediately before its MAC so only
                    // two chunk operands are live at a time.
#define BLK128_HALF(LO, HI)                                                       \
    {                                                                             \
        const int5 ix0 = {wc[0],        0, 0, 0, 0};                              \
        const int5 ix1 = {wc[0] + 2048, 0, 0, 0, 0};                              \
        wc[0] += 256;                                                             \
        const uchar512 u0 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix0, w_q), 0, (uchar512) {0}, 1, 0); \
        const uchar512 u1 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix1, w_q), 0, (uchar512) {0}, 1, 0); \
        ia0 = v_i8_mac_x2_zp_acc16_b(LO, (char256) u0.v1, HI, (char256) u0.v2, -8, ia0); \
        ia1 = v_i8_mac_x2_zp_acc16_b(LO, (char256) u1.v1, HI, (char256) u1.v2, -8, ia1); \
    }
                    const uchar256 ib_lo_ = v_u8_or_b(ia_lo, 0x04);
                    const uchar256 ib_hi_ = v_u8_or_b(ia_hi, 0x04);
                    {
                        const char256 lo = v_i8_shuffle_b(xv0, ia_lo, 0, (char256) 0);
                        const char256 hi = v_i8_shuffle_b(xv0, ia_hi, 0, (char256) 0);
                        BLK128_HALF(lo, hi)
                    }
                    {
                        const char256 lo = v_i8_shuffle_b(xv0, ib_lo_, 0, (char256) 0);
                        const char256 hi = v_i8_shuffle_b(xv0, ib_hi_, 0, (char256) 0);
                        BLK128_HALF(lo, hi)
                    }
                    {
                        const char256 lo = v_i8_shuffle_b(xv1, ia_lo, 0, (char256) 0);
                        const char256 hi = v_i8_shuffle_b(xv1, ia_hi, 0, (char256) 0);
                        BLK128_HALF(lo, hi)
                    }
                    {
                        const char256 lo = v_i8_shuffle_b(xv1, ib_lo_, 0, (char256) 0);
                        const char256 hi = v_i8_shuffle_b(xv1, ib_hi_, 0, (char256) 0);
                        BLK128_HALF(lo, hi)
                    }
#undef BLK128_HALF
                }

                // scales read AFTER the c0 loop: kept live across it they cost
                // 9 VRF and the shipped body's first draft spilled 2816 B VLM.
                const int5    xb_ = {b, c, 0, 0, 0};
                const float64 xs = v_f32_ld_g(gen_addr(xb_, x_d));

                // SW_LINEAR, not the default swizzle: keeps fold lane r -> f
                // lane r, so row r <- fold lane r (the shipped body's choice).
                const float128 f0 = convert_short128_to_float128((short128) (ia0.v1 + ia0.v2), SW_LINEAR);
                const float128 f1 = convert_short128_to_float128((short128) (ia1.v1 + ia1.v2), SW_LINEAR);

                // one row scale f16 load per block, consumed immediately;
                // row0 is the item's absolute row base, so {row0+0, row0+128}
                // index w_d at exactly the shipped body's rows for this half.
#define BLK128_EPI(F, ROWOFF, ACC)                                                    \
    {                                                                                 \
        const int5 sd = {row0 + (ROWOFF), b, 0, 0, 0};                                \
        const float128 wv = convert_half128_to_float128(v_f16_ld_tnsr_b(sd, w_d), SW_LINEAR); \
        ACC = v_f32_mac_x2_b(v_f32_mul_x2_b((F), wv.v1, wv.v2), xs, xs, ACC);         \
    }
                BLK128_EPI(f0, 0,   acc0)
                BLK128_EPI(f1, 128, acc1)
#undef BLK128_EPI
            }

            const int5 o0 = {row0,       c, 0, 0, 0};
            const int5 o1 = {row0 + 64,  c, 0, 0, 0};
            const int5 o2 = {row0 + 128, c, 0, 0, 0};
            const int5 o3 = {row0 + 192, c, 0, 0, 0};

            v_f32_st_tnsr(o0, output, acc0.v1);
            v_f32_st_tnsr(o1, output, acc0.v2);
            v_f32_st_tnsr(o2, output, acc1.v1);
            v_f32_st_tnsr(o3, output, acc1.v2);
        }
    }
}
