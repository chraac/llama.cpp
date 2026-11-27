// gemv_q4_0_blk128shuf_rot_gaudi2.c — h1013: the shipped Q4_0 blk128 decode
// body (gemv_q4_0_blk128shuf_gaudi2.c) with ONE change: the four 2 KiB weight
// chunk loads (ix0..ix3 at +0/+2048/+4096/+6144) are ISSUED in the per-partition
// rotated order (rb + k) % 4 instead of always 0,1,2,3.
//
// WHY (h1011): the body's four weight loads sit at a 2 KiB stride inside the
// 8 KiB (32-k block, 512-row item) plane. Every partition — index-space dim0 is
// the 512-row block `rb` — read chunk 0 first, so at any instant every TPC sat
// in the SAME 2 KiB phase. The synthetic rung measured that stride at
// 449.3 GB/s @12 TPCs / 466.1 @24, against 1079.5 contiguous: the cap is the
// stride, not the TPC count. Rotating the issue order by rb staggers adjacent
// partitions across the four chunks, so no two neighbours start on one phase.
//
// EXACTNESS IS BY CONSTRUCTION (h1013 item 0). The four accumulators ia0..ia3
// are independent, each fed by exactly one chunk (iaK <- uK <- ixK, offset
// +2048*K), and the fold/scale/store epilogue below is byte-identical to the
// shipped body. This file only reorders the four load STATEMENTS inside the
// rotation switch; every load still targets its own ix/accumulator, so the
// arithmetic, the accumulators and the fold are untouched. The order is a
// scheduling hint to the load queue, not a data change. Verify on the 0-ulp
// rung; never trust this comment for exactness.
//
// REGISTER GATE: the shipped body is 39 VRF / 0 VLM / 51 cw. Each switch arm is
// the shipped body's own load+MAC block (four live uchar512 operands) so the
// per-arm peak is unchanged; the only added state is the scalar phase `ph`.
// The budget is 41 VRF / 0 VLM (a VLM spill computes garbage on the card). If
// the switch forces a register over that, close card-free and report the count
// — do not force it. Opt-in behind GGML_GAUDI_Q4_ROT (empty = OFF); the shipped
// gemv_q4_0_blk128shuf body stays the default and the A/B control.
//
// ---- the shipped body's prologue follows (unchanged) ----------------------
//
// gemv_q4_0_blk128shuf_gaudi2.c — h223: the q4_0 decode body on 512-row
// items (RB=4 row blocks of 128 rows), 4 CONSECUTIVE k per chunk, the packed
// 8-k-per-256-B activation plane expanded by v_i8_shuffle_b, and the Q4_0 zero
// point folded into the acc16 MAC (-8).
//
// GEOMETRY (h222 §"Plan corrections", verified against wright's syn_qmm.c):
//
//   weight plane, per (512-row item, 32-k block) = [bi 0..3][cc 0..7][256 B],
//   offset = rb*B*8192 + b*8192 + bi*2048 + cc*256 + pos. Chunk cc holds the
//   FOUR CONSECUTIVE elements 4cc..4cc+3 of the 32-element block:
//     position 2r   = row (128*bi + r) byte 2cc   (elements 4cc, 4cc+1)
//     position 2r+1 = row (128*bi + r) byte 2cc+1 (elements 4cc+2, 4cc+3)
//   With the acc16 lane map lane = 128*(p&1) + (p>>1) over operand position p,
//   acc lane r <- position 2r (row r, k 4cc/4cc+1) and acc lane 128+r <-
//   position 2r+1 (row r, k 4cc+2/4cc+3); the fold (v1+v2) sums all four k in
//   natural row order.
//
//   packed activation plane, per 32-k block = 4 x 256 B (one vector per 8 k):
//   byte l of vector j = x_q[8j + (l & 7)] (32 replicas of each k). Chunks
//   a,b read vector 2*c0 (k 16*c0+0..7); c,d read vector 2*c0+1.
//
// ZERO POINT: v_i8_mac_x2_zp_acc16_b applies the zp to the weight operand as
// an add (measured, x2_zp_probe 2026-10-30; h208's acc16c2zp arms spot-check
// PASS 0/8). Q4_0's weight is (code - 8), so -8 here.

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int B  = get_dim_size(w_d, 1);    // dim1 = 32-element scale blocks

    // Real index vectors. The i8 shuffle gather is group-relative
    // (source = 64*(l>>6) + (dir&0x7f); (64g+off)&7 == off), so the dir low bits
    // are the k offset 0..7 inside the 8-k vector. The acc16 x2 MAC maps operand
    // byte p -> acc lane 128*(p&1)+(p>>1): operand lane 2r (EVEN) -> acc lane r,
    // lane 2r+1 (ODD) -> acc lane 128+r, and the fold sums those. So the
    // activation operand must carry, per chunk, k=4cc at EVEN lanes and k=4cc+2
    // at ODD lanes (for the low/nibble-low operand) and 4cc+1 / 4cc+3 for the
    // high one. The offset therefore depends on the LANE PARITY l&1, NOT on the
    // row-half bit (l>>7). ia_lo: even 0x80 / odd 0x82; ia_hi: even 0x81 / odd
    // 0x83. The b-pair dir is a |0x04, built per c0 group and consumed
    // immediately (holding all four prologue vectors spills VLM).
    const uchar256 lid  = read_lane_id_1b_b();
    const uchar256 qoff = (uchar256) v_i8_shl_b((char256) v_u8_and_b(lid, 0x01), 1);  // 0 or 2 by lane parity
    const uchar256 ia_lo = v_u8_or_b(qoff, 0x80);   // k 4cc  (even) / 4cc+2 (odd)
    const uchar256 ia_hi = v_u8_or_b(qoff, 0x81);   // k 4cc+1(even) / 4cc+3 (odd)

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * 512;
        const int wbase = rb * B * 8192;
        // h1013: the per-partition rotation phase. dim0 of the index space is
        // the 512-row block `rb`, so adjacent work points differ in rb and, with
        // this phase, start their four 2 KiB chunk loads on different chunks.
        const int ph = rb & 3;

        for (int c = start[1]; c < end[1]; ++c)
        {
            float128 acc0; acc0.v1 = 0.0f; acc0.v2 = 0.0f;
            float128 acc1; acc1.v1 = 0.0f; acc1.v2 = 0.0f;
            float128 acc2; acc2.v1 = 0.0f; acc2.v2 = 0.0f;
            float128 acc3; acc3.v1 = 0.0f; acc3.v2 = 0.0f;

            for (int b = 0; b < B; ++b)
            {
                short256 ia0; ia0.v1 = 0; ia0.v2 = 0;
                short256 ia1; ia1.v1 = 0; ia1.v2 = 0;
                short256 ia2; ia2.v1 = 0; ia2.v2 = 0;
                short256 ia3; ia3.v1 = 0; ia3.v2 = 0;

                const int wb = wbase + b * 8192;
                // the packed activation plane is shared by every row block:
                // one 1024-B (4 x 256-B) vector group per 32-k block.
                const int xpb = b * 1024;

                // ONE weight cursor walked 256 B per chunk; the row block is a
                // constant addend, so four block cursors do not stay live.
                int5 wc = {wb, 0, 0, 0, 0};
                int5 xc = {xpb, 0, 0, 0, 0};

                // wright's shape: the counted loop is the c0 group.
                #pragma unroll 1
                for (int c0 = 0; c0 < 2; ++c0)
                {
                    const char256 xv0 = v_i8_ld_tnsr_b(xc, x_q); xc[0] += 256;
                    const char256 xv1 = v_i8_ld_tnsr_b(xc, x_q); xc[0] += 256;

                    // h1013: the four weight loads, ISSUED in the rotated order
                    // (ph + k) & 3 instead of the shipped fixed 0,1,2,3. Each
                    // load still targets its own ix (offset +2048*K) and feeds
                    // its own accumulator uK -> iaK, so the arithmetic and the
                    // fold are the shipped body's verbatim; only the issue order
                    // of the four independent loads moves. The self-contained arm
                    // (const u0..u3 + the MACs) keeps the shipped body's own
                    // four-live-operand peak, so the rotation adds no vector phi
                    // across a branch.
#define BLK128_LD(U, IX)                                                          \
        const uchar512 U = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(IX, w_q), 0, (uchar512) {0}, 1, 0);
#define BLK128_MAC(LO, HI)                                                        \
        ia0 = v_i8_mac_x2_zp_acc16_b(LO, (char256) u0.v1, HI, (char256) u0.v2, -8, ia0); \
        ia1 = v_i8_mac_x2_zp_acc16_b(LO, (char256) u1.v1, HI, (char256) u1.v2, -8, ia1); \
        ia2 = v_i8_mac_x2_zp_acc16_b(LO, (char256) u2.v1, HI, (char256) u2.v2, -8, ia2); \
        ia3 = v_i8_mac_x2_zp_acc16_b(LO, (char256) u3.v1, HI, (char256) u3.v2, -8, ia3);
#define BLK128_C(LO, HI)                                                          \
    {                                                                             \
        const int5 ix0 = {wc[0],        0, 0, 0, 0};                              \
        const int5 ix1 = {wc[0] + 2048, 0, 0, 0, 0};                              \
        const int5 ix2 = {wc[0] + 4096, 0, 0, 0, 0};                              \
        const int5 ix3 = {wc[0] + 6144, 0, 0, 0, 0};                              \
        wc[0] += 256;                                                             \
        switch (ph) {                                                             \
        case 0: {                                                                 \
            BLK128_LD(u0, ix0) BLK128_LD(u1, ix1)                                 \
            BLK128_LD(u2, ix2) BLK128_LD(u3, ix3)                                 \
            BLK128_MAC(LO, HI)                                                    \
        } break;                                                                  \
        case 1: {                                                                 \
            BLK128_LD(u1, ix1) BLK128_LD(u2, ix2)                                 \
            BLK128_LD(u3, ix3) BLK128_LD(u0, ix0)                                 \
            BLK128_MAC(LO, HI)                                                    \
        } break;                                                                  \
        case 2: {                                                                 \
            BLK128_LD(u2, ix2) BLK128_LD(u3, ix3)                                 \
            BLK128_LD(u0, ix0) BLK128_LD(u1, ix1)                                 \
            BLK128_MAC(LO, HI)                                                    \
        } break;                                                                  \
        default: {                                                                \
            BLK128_LD(u3, ix3) BLK128_LD(u0, ix0)                                 \
            BLK128_LD(u1, ix1) BLK128_LD(u2, ix2)                                 \
            BLK128_MAC(LO, HI)                                                    \
        } break;                                                                  \
        }                                                                         \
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
#undef BLK128_MAC
#undef BLK128_LD
                }

                // scales read AFTER the c0 loop: kept live across it they cost
                // 9 VRF and the first draft spilled 2816 B VLM.
                const int5    xb_ = {b, c, 0, 0, 0};
                const float64 xs = v_f32_ld_g(gen_addr(xb_, x_d));

                // h238: SW_LINEAR, not the default swizzle (see the shipped body).
                const float128 f0 = convert_short128_to_float128((short128) (ia0.v1 + ia0.v2), SW_LINEAR);
                const float128 f1 = convert_short128_to_float128((short128) (ia1.v1 + ia1.v2), SW_LINEAR);
                const float128 f2 = convert_short128_to_float128((short128) (ia2.v1 + ia2.v2), SW_LINEAR);
                const float128 f3 = convert_short128_to_float128((short128) (ia3.v1 + ia3.v2), SW_LINEAR);

                // one row scale f16 load per block, consumed immediately
#define BLK128_EPI(F, ROWOFF, ACC)                                                    \
    {                                                                                 \
        const int5 sd = {row0 + (ROWOFF), b, 0, 0, 0};                                \
        const float128 wv = convert_half128_to_float128(v_f16_ld_tnsr_b(sd, w_d), SW_LINEAR); \
        ACC = v_f32_mac_x2_b(v_f32_mul_x2_b((F), wv.v1, wv.v2), xs, xs, ACC);         \
    }
                BLK128_EPI(f0, 0,   acc0)
                BLK128_EPI(f1, 128, acc1)
                BLK128_EPI(f2, 256, acc2)
                BLK128_EPI(f3, 384, acc3)
#undef BLK128_EPI
            }

            const int5 o0 = {row0,       c, 0, 0, 0};
            const int5 o1 = {row0 + 64,  c, 0, 0, 0};
            const int5 o2 = {row0 + 128, c, 0, 0, 0};
            const int5 o3 = {row0 + 192, c, 0, 0, 0};
            const int5 o4 = {row0 + 256, c, 0, 0, 0};
            const int5 o5 = {row0 + 320, c, 0, 0, 0};
            const int5 o6 = {row0 + 384, c, 0, 0, 0};
            const int5 o7 = {row0 + 448, c, 0, 0, 0};

            v_f32_st_tnsr(o0, output, acc0.v1);
            v_f32_st_tnsr(o1, output, acc0.v2);
            v_f32_st_tnsr(o2, output, acc1.v1);
            v_f32_st_tnsr(o3, output, acc1.v2);
            v_f32_st_tnsr(o4, output, acc2.v1);
            v_f32_st_tnsr(o5, output, acc2.v2);
            v_f32_st_tnsr(o6, output, acc3.v1);
            v_f32_st_tnsr(o7, output, acc3.v2);
        }
    }
}
