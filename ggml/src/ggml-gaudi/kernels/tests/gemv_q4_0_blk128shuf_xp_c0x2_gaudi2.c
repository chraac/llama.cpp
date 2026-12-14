// gemv_q4_0_blk128shuf_xp_c0x2_gaudi2.c — h1362: the shipped Q4_0 blk128 xp
// decode body (gemv_q4_0_blk128shuf_xp_gaudi2.c) with its c0 loop unrolled by 2.
//
// NOT BUILT: the unrolled 512-row body needs 41 VRF and spills 15104 B to VLM
// (build9, check_spill_counts). It is kept as the record of the register wall
// and is off every build list.
//
// EXACT BODY: the output is the base body's, bit for bit. The c0 loop is
// unrolled (one straight-line pass per 32-k block: xv0 / xv1 are loaded once
// per chunk pair and the block scale is broadcast once) and the eight chunk
// groups issue in the same order the two loop iterations produce, so each
// accumulator sees the same sequence of MACs.
//
// The shipped body spends ~30 % of its time at the production point in ONE
// per-block scalar load, `v_f32_ld_g(gen_addr(xb_, x_d))` (h1230: 129.1 ->
// 90.0 us at the production point when it is removed; 233.7 -> 114.2 at 24
// TPCs). This body drops that load and its addressing and instead broadcasts
// the scale from the plane vector the block loop already loads:
//
//     xs = v_f32_shuffle_b(xv0, 0x80 | 2, 0, xv0)
//
// One VPU shuffle.f32 (broadcast f32 element 2) replaces the scalar load. The
// arithmetic, weight plane, fold, epilogue and stores are the shipped body's,
// byte for byte; the output is device-exact (h1233: 0-ulp at the production
// point, 129.1 -> 90.0 us).
//
// PLANE CONTRACT (h1234; produced by quantize_q8_1_pack with XD_IN_PLANE=1):
// in addition to the code layout below, every 256-B vector of every 32-k block
// carries the block's f32 scale (the exact bits written to x_d) at f32 element
// 2 of EACH of its four 64-byte groups -- bytes 8..11, 72..75, 136..139,
// 200..203 (16 positions per block, four per vector). The f32 SHUFFLE is
// group-relative in 64-BYTE units (16 f32 lanes), so the broadcast reads
// element 2 of its own group; all 16 positions must carry the same value.
// These bytes are dead to every blk128 i8 gather, whose source is
// 64*(l>>6) + (dir&0x7f) -> only bytes 0..7 of each 64-byte group.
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
// counted word as the plain acc16 MAC.
//
// REGISTER WALL (h223, measured, tpc-clang 2.7.33): the real indices and the
// zp MAC cost 41 VRF (a VLM spill) with all four dir vectors held. Two shape
// changes close it with no geometry change: (a) the b-pair dir is the a-pair
// |0x04, a short-lived transient; (b) each chunk pair is shuffled immediately
// before its MAC. Net 39 VRF, 0 VLM, loop 51 cw.
//
// h1232/h1233/h1235: this xp form censuses at 217 words / 51 cw / 40 printed
// VRF / 0 VLM, exact at k=5120/6144 and saves at every production chunk
// geometry (h1235: 45.6 us on the gate/up 12x3 class at k=5120, 38.8 on down,
// 34.7/26.2/21.5/18.9/17.0 on the rest, 0 on the 1-2-TPC tiny classes).
//
// UNROLL: the base body's 2-iteration c0 loop is unrolled by 2 — one pass per
// 32-k block issues all EIGHT BLK128_C calls (xv0: ia, ib; xv1: ia, ib; then
// the next pair again), the same weight cursor walking 256 B per call and the
// four-tile BLK128_C, so no inner c0 loop remains. The activation plane's four
// 256-B vectors are read in two pairs so only two are live at a time, as in the
// base. Exact body.
//
// DISPATCH: default ON; GGML_GAUDI_Q4_XD_IN_PLANE=0 is the off arm (decode
// n_tok == 1 only, on
// the same blk128 plane). The knob also switches the producer to
// quantize_q8_1_pack_xp. With the knob at "0" this ELF is never selected and
// the plane is byte-identical to the pre-h1234 tree's, so the shipped body
// stays the A/B control by name.
//
// Probe ELF: no dispatch name selects it; the h1362 fixture loads it by name.

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word) {
    sync_publish_behalf(dep_idx, word);

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int B = get_dim_size(w_d, 1);  // dim1 = 32-element scale blocks

    // Real index vectors. The i8 shuffle gather is group-relative
    // (source = 64*(l>>6) + (dir&0x7f); (64g+off)&7 == off), so the dir low bits
    // are the k offset 0..7 inside the 8-k vector. The acc16 x2 MAC maps operand
    // byte p -> acc lane 128*(p&1)+(p>>1): operand lane 2r (EVEN) -> acc lane r,
    // lane 2r+1 (ODD) -> acc lane 128+r, and the fold sums those. So the
    // activation operand must carry, per chunk, k=4cc at EVEN lanes and 4cc+2
    // at ODD lanes (for the low/nibble-low operand) and 4cc+1 / 4cc+3 for the
    // high one. The offset therefore depends on the LANE PARITY l&1, NOT on the
    // row-half bit (l>>7): that was the h223 spot-check bug (8/8 bad; a CPU
    // emulation of this exact plane/operand/fold is exact with l&1 and off by up
    // to 1261 integer counts with l>>7).
    //   ia_lo: even 0x80 (k4cc)   odd 0x82 (k4cc+2)
    //   ia_hi: even 0x81 (4cc+1)  odd 0x83 (4cc+3)
    // The b-pair dir is a |0x04 of the a-pair; it is built per block and
    // consumed immediately (holding all four prologue vectors spills VLM).
    const uchar256 lid   = read_lane_id_1b_b();
    const uchar256 qoff  = (uchar256) v_i8_shl_b((char256) v_u8_and_b(lid, 0x01), 1);  // 0 or 2 by lane parity
    const uchar256 ia_lo = v_u8_or_b(qoff, 0x80);                                      // k 4cc  (even) / 4cc+2 (odd)
    const uchar256 ia_hi = v_u8_or_b(qoff, 0x81);                                      // k 4cc+1(even) / 4cc+3 (odd)

    for (int rb = start[0]; rb < end[0]; ++rb) {
        const int row0  = rb * 512;
        const int wbase = rb * B * 8192;

        for (int c = start[1]; c < end[1]; ++c) {
            float128 acc0;
            acc0.v1 = 0.0f;
            acc0.v2 = 0.0f;
            float128 acc1;
            acc1.v1 = 0.0f;
            acc1.v2 = 0.0f;
            float128 acc2;
            acc2.v1 = 0.0f;
            acc2.v2 = 0.0f;
            float128 acc3;
            acc3.v1 = 0.0f;
            acc3.v2 = 0.0f;

            for (int b = 0; b < B; ++b) {
                short256 ia0;
                ia0.v1 = 0;
                ia0.v2 = 0;
                short256 ia1;
                ia1.v1 = 0;
                ia1.v2 = 0;
                short256 ia2;
                ia2.v1 = 0;
                ia2.v2 = 0;
                short256 ia3;
                ia3.v1 = 0;
                ia3.v2 = 0;

                const int wb  = wbase + b * 8192;
                // the packed activation plane is shared by every row block:
                // one 1024-B (4 x 256-B) vector group per 32-k block.
                const int xpb = b * 1024;

                // ONE weight cursor walked 256 B per chunk; the row block is a
                // constant addend, so four block cursors do not stay live.
                int5 wc = { wb, 0, 0, 0, 0 };
                int5 xc = { xpb, 0, 0, 0, 0 };

                // UNROLL c0x2: the base body's 2-iteration c0 loop is unrolled
                // by 2. Each chunk pair is computed immediately before its MACs
                // so only two operands are live at a time; the block scale is
                // broadcast once (all four plane vectors carry the same exact
                // f32 bits, see the plane contract above). Fold + epilogue run
                // once per 32-k block, after the eight chunk groups.
                char256 xv0 = v_i8_ld_tnsr_b(xc, x_q);
                xc[0] += 256;
                const float64 xs_b = v_f32_shuffle_b((float64) xv0, (uchar256) (0x80 | 2), 0, (float64) xv0);
                char256 xv1 = v_i8_ld_tnsr_b(xc, x_q);
                xc[0] += 256;

#define BLK128_C(LO, HI)                                                                                             \
    {                                                                                                                \
        const int5 ix0 = { wc[0], 0, 0, 0, 0 };                                                                      \
        const int5 ix1 = { wc[0] + 2048, 0, 0, 0, 0 };                                                               \
        const int5 ix2 = { wc[0] + 4096, 0, 0, 0, 0 };                                                               \
        const int5 ix3 = { wc[0] + 6144, 0, 0, 0, 0 };                                                               \
        wc[0] += 256;                                                                                                \
        const uchar512 u0 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix0, w_q), 0, (uchar512){ 0 }, 1, 0); \
        const uchar512 u1 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix1, w_q), 0, (uchar512){ 0 }, 1, 0); \
        const uchar512 u2 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix2, w_q), 0, (uchar512){ 0 }, 1, 0); \
        const uchar512 u3 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix3, w_q), 0, (uchar512){ 0 }, 1, 0); \
        ia0               = v_i8_mac_x2_zp_acc16_b(LO, (char256) u0.v1, HI, (char256) u0.v2, -8, ia0);               \
        ia1               = v_i8_mac_x2_zp_acc16_b(LO, (char256) u1.v1, HI, (char256) u1.v2, -8, ia1);               \
        ia2               = v_i8_mac_x2_zp_acc16_b(LO, (char256) u2.v1, HI, (char256) u2.v2, -8, ia2);               \
        ia3               = v_i8_mac_x2_zp_acc16_b(LO, (char256) u3.v1, HI, (char256) u3.v2, -8, ia3);               \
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

                // h238: SW_LINEAR, not the default swizzle. The default
                // convert de-interleaves (fold lane 2j -> f.v1[j], 2j+1 ->
                // f.v2[j]); with the natural epilogue/store that is exactly
                // the card's perm4 row order (row j <- fold lane 2j, row
                // 64+j <- 2j+1; h235 fit, both captured runs). SW_LINEAR
                // keeps fold lane r -> f lane r, so row r <- fold lane r.
                const float128 f0 = convert_short128_to_float128((short128) (ia0.v1 + ia0.v2), SW_LINEAR);
                const float128 f1 = convert_short128_to_float128((short128) (ia1.v1 + ia1.v2), SW_LINEAR);
                const float128 f2 = convert_short128_to_float128((short128) (ia2.v1 + ia2.v2), SW_LINEAR);
                const float128 f3 = convert_short128_to_float128((short128) (ia3.v1 + ia3.v2), SW_LINEAR);

                // one row scale f16 load per block, consumed immediately
#define BLK128_EPI(F, ROWOFF, ACC)                                                            \
    {                                                                                         \
        const int5     sd = { row0 + (ROWOFF), b, 0, 0, 0 };                                  \
        const float128 wv = convert_half128_to_float128(v_f16_ld_tnsr_b(sd, w_d), SW_LINEAR); \
        ACC               = v_f32_mac_x2_b(v_f32_mul_x2_b((F), wv.v1, wv.v2), xs, xs, ACC);   \
    }
                BLK128_EPI(f0, 0, acc0)
                BLK128_EPI(f1, 128, acc1)
                BLK128_EPI(f2, 256, acc2)
                BLK128_EPI(f3, 384, acc3)
#undef BLK128_EPI
            }

            const int5 o0 = { row0, c, 0, 0, 0 };
            const int5 o1 = { row0 + 64, c, 0, 0, 0 };
            const int5 o2 = { row0 + 128, c, 0, 0, 0 };
            const int5 o3 = { row0 + 192, c, 0, 0, 0 };
            const int5 o4 = { row0 + 256, c, 0, 0, 0 };
            const int5 o5 = { row0 + 320, c, 0, 0, 0 };
            const int5 o6 = { row0 + 384, c, 0, 0, 0 };
            const int5 o7 = { row0 + 448, c, 0, 0, 0 };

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
