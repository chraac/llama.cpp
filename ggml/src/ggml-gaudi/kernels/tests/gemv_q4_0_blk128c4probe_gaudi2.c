// gemv_q4_0_blk128shufprobe_gaudi2.c — h223: the q4_0 decode body on 512-row
// items (RB=4 row blocks of 128 rows), 4 CONSECUTIVE k per chunk, the packed
// 8-k-per-256-B activation plane expanded by v_i8_shuffle_b, and the Q4_0 zero
// point folded into the acc16 MAC (-8).
//
// Predecessors: h222 censused this structure at 50 cw with PLACEHOLDER index
// vectors; this file carries the REAL ones and the real zero point.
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
//   index vectors: the i8 shuffle gather is relative to the lane's own 64-lane
//   group -- source = 64*(l>>6) + (dir&0x7f) (measured, h4-notes; the h80
//   note), so the dir low 3 bits select the k offset 0..7 inside the 8-k vector
//   because (64g + off) & 7 == off. The acc16 x2 MAC maps operand byte p -> acc
//   lane 128*(p&1)+(p>>1): operand lane 2r (EVEN) -> acc lane r, lane 2r+1
//   (ODD) -> acc lane 128+r, and the fold sums them. So each chunk's activation
//   operand carries k=4cc at EVEN lanes and k=4cc+2 at ODD lanes (low operand),
//   k=4cc+1 / 4cc+3 (high operand): dir = 0x80 | (offset + 2*(l&1)) with
//   offset 0/1 for chunk a, 4/5 for chunk b. The parity is l&1, NOT the row-half
//   bit l>>7 -- using l>>7 was the h223 spot-check bug (8/8 bad; see the
//   prologue note). wright's XS[] also keys on (lane&1), which here is correct.
//
// ZERO POINT: v_i8_mac_x2_zp_acc16_b applies the zp to the weight operand as
// an add (measured, x2_zp_probe 2026-10-30; h208's acc16c2zp arms spot-check
// PASS 0/8). Q4_0's weight is (code - 8), so -8 here, and the op is the same
// counted word as the plain acc16 MAC. (The h223 plan said no acc16 zp MAC
// exists; that probed the wrong spelling -- v_i8_mac_x2_acc16_zp_b. The real
// builtin is v_i8_mac_x2_zp_acc16_b, already used by gemv_q4_0_acc16probe.)
//
// REGISTER WALL (h223, measured, tpc-clang 2.7.33): the real indices cost +6
// VRF over the h222 placeholder (34 -> 40 for the 4 dir vectors) and the zp MAC
// costs one more (40 -> 41), which is over the 40-VRF cap and spills 512 B VLM
// -- a VLM spill computes garbage on the card. Two shape changes close it with
// no geometry change: (a) the b-pair dir is the a-pair |0x04, a short-lived
// transient rather than a fourth held vector; (b) each chunk pair is shuffled
// immediately before its MAC, so only two chunk operands are live at a time
// (holding all 8 through the four MACs was the peak). Net 39 VRF, 0 VLM, loop
// unchanged at 51 cw.
//
// h307 (card probe): the SAME arithmetic as gemv_q4_0_blk128shuf, with
// wright's addressing form. Four persistent weight cursors, one per row block,
// each bumped 256 B in place after the loads that read it, instead of one
// cursor plus three constant addends rebuilt into scalar addresses and
// `set_indx` per load. The shuffle merge operand is left undefined (every lane
// of every direction vector carries 0x80, so it is never selected), and ia_hi
// is derived per c0 group instead of held.
//
// Census (tpc-clang 2.7.33): loop 51 -> 46 cw, Load 31 -> 19, SPU 35 -> 18,
// VPU 47 -> 42, Store 9 -> 0; 41 VRF and 512 B of VLM (acc0 parked around the
// c0 loop: store in the preheader, load in the epilogue) against the shuf
// body's 39 VRF / 0. The point of the card arm is whether that trade is
// correct and faster; the spill-class question is h307's.
//
// Selected by name (GGML_SPMU_Q4X_KERNEL); nothing ships.

#include "sync_gaudi2.h"

// The merge operand is never selected (0x80 on every direction lane), so it is
// left undefined; asking for a real (char256) 0 makes tpc-clang materialise
// `mov.i8 Vd, 0x0` before each shuffle. Wright's syn_qmm.c does the same.
static inline char256 undef_c256() {
    char256 u;
    return u;
}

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
    // row-half bit (l>>7): that was the h223 spot-check bug (8/8 bad; a CPU
    // emulation of this exact plane/operand/fold is exact with l&1 and off by up
    // to 1261 integer counts with l>>7).
    //   ia_lo: even 0x80 (k4cc)   odd 0x82 (k4cc+2)
    //   ia_hi: even 0x81 (4cc+1)  odd 0x83 (4cc+3)
    // The b-pair dir is a |0x04 of the a-pair; it is built per c0 group and
    // consumed immediately (holding all four prologue vectors spills VLM).
    const uchar256 lid  = read_lane_id_1b_b();
    const uchar256 qoff = (uchar256) v_i8_shl_b((char256) v_u8_and_b(lid, 0x01), 1);  // 0 or 2 by lane parity
    const uchar256 ia_lo = v_u8_or_b(qoff, 0x80);   // k 4cc  (even) / 4cc+2 (odd)
    // ia_hi is derived per c0 group (ia_lo | 0x01) instead of held.

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * 512;
        const int wbase = rb * B * 8192;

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

                // h307: ONE CURSOR PER ROW BLOCK, bumped in place. This is
                // wright's addressing form (add.i32 on the index register the
                // load just used) and it is what takes the c0 loop 51 -> 46 cw:
                // Load 31 -> 19, SPU 35 -> 18, Store 9 -> 0. It costs 2 VRF
                // (39 -> 41), which is why this arm spills and the shuf body
                // does not.
                int5 w0 = {wb,        0, 0, 0, 0};
                int5 w1 = {wb + 2048, 0, 0, 0, 0};
                int5 w2 = {wb + 4096, 0, 0, 0, 0};
                int5 w3 = {wb + 6144, 0, 0, 0, 0};
                int5 xc = {xpb, 0, 0, 0, 0};

                // wright's shape: the counted loop is the c0 group (4 chunks x
                // 4 row blocks = 16 chunk-MACs); fold + epilogue run once per
                // 32-k group, OUTSIDE it.
                #pragma unroll 1
                for (int c0 = 0; c0 < 2; ++c0)
                {
                    const char256 xv0 = v_i8_ld_tnsr_b(xc, x_q); xc[0] += 256;
                    const char256 xv1 = v_i8_ld_tnsr_b(xc, x_q); xc[0] += 256;

                    // chunk pair computed immediately before its MAC so only
                    // two chunk operands are live at a time (holding all 8
                    // across the four MACs was the 512 B VLM spill's peak).
#define BLK128_C(LO, HI)                                                          \
    {                                                                             \
        const uchar512 u0 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(w0, w_q), 0, (uchar512) {0}, 1, 0); \
        const uchar512 u1 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(w1, w_q), 0, (uchar512) {0}, 1, 0); \
        const uchar512 u2 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(w2, w_q), 0, (uchar512) {0}, 1, 0); \
        const uchar512 u3 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(w3, w_q), 0, (uchar512) {0}, 1, 0); \
        w0[0] += 256; w1[0] += 256; w2[0] += 256; w3[0] += 256;                    \
        ia0 = v_i8_mac_x2_zp_acc16_b(LO, (char256) u0.v1, HI, (char256) u0.v2, -8, ia0); \
        ia1 = v_i8_mac_x2_zp_acc16_b(LO, (char256) u1.v1, HI, (char256) u1.v2, -8, ia1); \
        ia2 = v_i8_mac_x2_zp_acc16_b(LO, (char256) u2.v1, HI, (char256) u2.v2, -8, ia2); \
        ia3 = v_i8_mac_x2_zp_acc16_b(LO, (char256) u3.v1, HI, (char256) u3.v2, -8, ia3); \
    }
                    const uchar256 ib_lo_ = v_u8_or_b(ia_lo, 0x04);
                    const uchar256 ia_hi_ = v_u8_or_b(ia_lo, 0x01);
                    const uchar256 ib_hi_ = v_u8_or_b(ia_hi_, 0x04);
                    {
                        const char256 lo = v_i8_shuffle_b(xv0, ia_lo, 0, undef_c256());
                        const char256 hi = v_i8_shuffle_b(xv0, ia_hi_, 0, undef_c256());
                        BLK128_C(lo, hi)
                    }
                    {
                        const char256 lo = v_i8_shuffle_b(xv0, ib_lo_, 0, undef_c256());
                        const char256 hi = v_i8_shuffle_b(xv0, ib_hi_, 0, undef_c256());
                        BLK128_C(lo, hi)
                    }
                    {
                        const char256 lo = v_i8_shuffle_b(xv1, ia_lo, 0, undef_c256());
                        const char256 hi = v_i8_shuffle_b(xv1, ia_hi_, 0, undef_c256());
                        BLK128_C(lo, hi)
                    }
                    {
                        const char256 lo = v_i8_shuffle_b(xv1, ib_lo_, 0, undef_c256());
                        const char256 hi = v_i8_shuffle_b(xv1, ib_hi_, 0, undef_c256());
                        BLK128_C(lo, hi)
                    }
#undef BLK128_C
                }

                // scales read AFTER the c0 loop: kept live across it they cost
                // 9 VRF and the first draft spilled 2816 B VLM.
                const int5    xb_ = {b, c, 0, 0, 0};
                const float64 xs = v_f32_ld_g(gen_addr(xb_, x_d));

                // h238: SW_LINEAR, not the default swizzle. The default
                // convert de-interleaves (fold lane 2j -> f.v1[j], 2j+1 ->
                // f.v2[j]); with the natural epilogue/store that is exactly
                // the card's perm4 row order (row j <- fold lane 2j, row
                // 64+j <- 2j+1; h235 fit, both captured runs). SW_LINEAR
                // keeps fold lane r -> f lane r, so row r <- fold lane r.
                // The compiler realizes it with unpack.i16 element_stride=2
                // + mov_dg (the even/odd de-interleave), outside the counted
                // c0 loop: loop stays 51 cw, 39 VRF, 0 VLM.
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
