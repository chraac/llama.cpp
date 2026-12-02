// gemv_q4_0_blk128bias_xr_gaudi2.c — h1239 item 3 (form (ii), the card-proven
// `bias_xr`): the shipped fused residual body kernels/tests/
// gemv_q4_0_blk128bias_gaudi2.c (the blk128 decode GEMV + bias-only epilogue,
// h1005) with its per-block x_d SCALAR load replaced by the reader-only form the
// registered kernels/gemv_q4_0_blk128shuf_xr_gaudi2.c writes:
//
//     for (g_ = 0; g_ < (B + 63) >> 6; ++g_) {               // group header
//         xrow_ = v_f32_ld_tnsr_b({64*g_, c, 0,0,0}, x_d);  // 64 f32 = 256 B
//         for (b = 64*g_; b < min(64*g_ + 64, B); ++b) {
//             ... the shipped fused body's c0 loop, fold and epilogue, verbatim ...
//             xs = v_broadcast_element_f32(xrow_, b - 64*g_);
//         }
//     }
// followed by the shipped body's bias-only epilogue verbatim. Everything outside
// the scale fetch is the control's byte for byte (the matmul, the acc16 lane
// map, the zero point, the fold, the eight acc+b stores); see that file's
// prologue for the weight plane, the packed activation plane and the bias
// epilogue's exactness against the two-launch chain.
//
// WHY (h1239, model-free on the card at dev 68a99fab73): the fused body pays
// the same per-block x_d stall the plain body did -- its const-scale twin
// recovers 38.3 us of the plain body's 38.8 at k=17408 and 16.0 of 17.0 at
// k=6144. This form was byte-identical to the shipped fused body in 3/3
// geometries (dump md5 SAME at k=17408 p10 / p16 and k=6144 p16) and recovers
// 98-99 % of the twin (37.8 / 37.9 / 15.7 us). 128 launches per 27B token (64
// ffn_out at k=17408 + 64 at k=6144); the TOKEN is not measured yet (item 4).
//
// EXACTNESS CONTRACT. For every block b the broadcast lane is b - 64*g_, the
// block's own offset inside its group, so xs carries the same f32 bits the
// shipped scalar load read (x_d[b] at column c) and everything downstream is the
// shipped body's -> the output is bitwise the shipped fused body's (the dump
// identity above). The register row of a v_f32_ld_tnsr_b IS memory order (the
// xdrow_blk128 witness: 64/64 lanes ok).
//
// TAIL CONTRACT (source-read; the production dispatch's first card proof is the
// item-4 A/B): the last group's 256-B read runs up to 63 floats past its start
// (k=17408: nb = 544 = 8x64 + 32, so 32 floats past x_d's end; k=6144: nb = 192
// = 3x64, none). Those lanes are NEVER broadcast -- the block loop stops at
// min(64*g_ + 64, B). In production the x_d sub-range is page-rounded (>= 63
// floats of slack for every nb) and the TPC tensor unit clips to dims[0] (K20:
// 56/56 on the card), so no byte past the page is read; the shipped body's raw
// 256-B scalar load at b = nb-1 already over-reads the same bytes. (The
// model-free probe's x_d sits in a 768 MiB allocation with the bias right
// behind it -- h1239 item 1.) The sim twin poisons 64 floats of slack.
//
// PLANE / PRODUCER: this body reads the ORDINARY {nb, nc} x_d tensor and IGNORES
// the packed plane's dead bytes, so its producer is whatever quant_pack already
// chose (the xp packer -- the default -- or the shipped packer) and it needs NO
// knob-state term; it is valid in every GGML_GAUDI_Q4_XD_IN_PLANE state.
//
// OPERANDS (positional; the launcher appends mailbox, dep_idx, word) -- the
// shipped fused body's:
//   x_q  : {nb*1024, n}  int8 packed activation plane (4 x 256 B per block)
//   x_d  : {nb, n}       f32 activation scale per 32-block, per column -- READ
//                        here as one 64-lane row per group of 64 blocks
//   w_q  : {w_pad*K/2}   blk128-packed qs bytes, 512-row items (flat)
//   w_d  : {w_pad, nb}   fp16 weight scale per (row, 32-block)
//   bias : {N}           f32, one element per OUTPUT ROW (the ADD's src1)
//   out  : {N, n}        f32, one element per output row per column
//
// CENSUS (tpc-clang 2.7.33, -Wall -march=gaudi2 -O2 -mllvm -spill-count, the
// container single-file census at the build's exact flags -- build_check/h1239/):
// 263 words / 51 cw (the c0 loop .LBB0_8; the shipped fused body's is 50) / 41
// printed VRF (40 general + %V_LANE_ID_8) / 0 VLM / 0 SLM; the block body's x_d
// ld_g is gone (ld_g total 2 -> 1), ld_tnsr 30 -> 31 (the one group read).
// AT the 40-general-VRF wall: spill_budgets.cmake carries the row, and 0 VLM is
// the hard gate -- a VLM spill is sim-invisible and computes garbage on the
// card.
//
// DISPATCH: GGML_GAUDI_Q4_XD_IN_PLANE_BIAS=1 selects this body for the blk128
// fused residual family ONLY (n == 5120 && k in {6144, 17408} with n_tok == 1 --
// bias_state.blk128, chosen by bias_fused_kernel() in gaudi-ops.cpp); unset /
// empty / anything but the literal "1" keeps ggml_gemv_q4_0_blk128bias. DEFAULT
// OFF (h1239 item 3 is an enabler; the flip to default ON is its own commit
// after the item-4 gate). No n_tok != 1 launch ever names it.
//
// The control kernels/tests/gemv_q4_0_blk128bias_gaudi2.c is never edited: it
// stays the A/B control by name.

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor bias, tensor output,
          tensor mailbox, tensor dep_idx, tensor word)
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
    // activation operand must carry, per chunk, k=4cc at EVEN lanes and 4cc+2
    // at ODD lanes (for the low/nibble-low operand) and 4cc+1 / 4cc+3 for the
    // high one. The offset therefore depends on the LANE PARITY l&1, NOT on the
    // row-half bit (l>>7): that was the h223 spot-check bug.
    //   ia_lo: even 0x80 (k4cc)   odd 0x82 (k4cc+2)
    //   ia_hi: even 0x81 (4cc+1)  odd 0x83 (4cc+3)
    // The b-pair dir is a |0x04 of the a-pair; it is built per c0 group and
    // consumed immediately (holding all four prologue vectors spills VLM).
    const uchar256 lid  = read_lane_id_1b_b();
    const uchar256 qoff = (uchar256) v_i8_shl_b((char256) v_u8_and_b(lid, 0x01), 1);  // 0 or 2 by lane parity
    const uchar256 ia_lo = v_u8_or_b(qoff, 0x80);   // k 4cc  (even) / 4cc+2 (odd)
    const uchar256 ia_hi = v_u8_or_b(qoff, 0x81);   // k 4cc+1(even) / 4cc+3 (odd)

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

            // h1239 form (ii) == kernels/gemv_q4_0_blk128shuf_xr_gaudi2.c:94-103:
            // one 64-lane (256 B) tensor read of the activation scale plane per
            // group of 64 blocks (the group header, OUTSIDE the counted loops);
            // the per-block scale is a lane broadcast of this held row.
            for (int g_ = 0; g_ < ((B + 63) >> 6); ++g_)
            {
                const int b0_ = g_ << 6;
                const int5 gr_ = {b0_, c, 0, 0, 0};
                const float64 xrow_ = v_f32_ld_tnsr_b(gr_, x_d);
                const int bhi_ = (b0_ + 64 < B) ? (b0_ + 64) : B;
            for (int b = b0_; b < bhi_; ++b)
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
        const int5 ix0 = {wc[0],        0, 0, 0, 0};                              \
        const int5 ix1 = {wc[0] + 2048, 0, 0, 0, 0};                              \
        const int5 ix2 = {wc[0] + 4096, 0, 0, 0, 0};                              \
        const int5 ix3 = {wc[0] + 6144, 0, 0, 0, 0};                              \
        wc[0] += 256;                                                             \
        const uchar512 u0 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix0, w_q), 0, (uchar512) {0}, 1, 0); \
        const uchar512 u1 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix1, w_q), 0, (uchar512) {0}, 1, 0); \
        const uchar512 u2 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix2, w_q), 0, (uchar512) {0}, 1, 0); \
        const uchar512 u3 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix3, w_q), 0, (uchar512) {0}, 1, 0); \
        ia0 = v_i8_mac_x2_zp_acc16_b(LO, (char256) u0.v1, HI, (char256) u0.v2, -8, ia0); \
        ia1 = v_i8_mac_x2_zp_acc16_b(LO, (char256) u1.v1, HI, (char256) u1.v2, -8, ia1); \
        ia2 = v_i8_mac_x2_zp_acc16_b(LO, (char256) u2.v1, HI, (char256) u2.v2, -8, ia2); \
        ia3 = v_i8_mac_x2_zp_acc16_b(LO, (char256) u3.v1, HI, (char256) u3.v2, -8, ia3); \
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

                // h1239 form (ii) == xr_gaudi2.c:173-174: documented lane
                // broadcast (runtime lane index); lanes >= B - b0_ are never
                // broadcast, so the group's tail read is dead.
                const float64 xs = v_broadcast_element_f32(xrow_, b - b0_);

                // h238: SW_LINEAR, not the default swizzle. The default
                // convert de-interleaves (fold lane 2j -> f.v1[j], 2j+1 ->
                // f.v2[j]); SW_LINEAR keeps fold lane r -> f lane r, so
                // row r <- fold lane r. The compiler realizes it with
                // unpack.i16 element_stride=2 + mov_dg, outside the counted
                // c0 loop.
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
            }

            // ---- bias-only epilogue (h1005) --------------------------------
            // y[row] = fl(acc[row]) + b[row], acc first -- the ADD's operand
            // order (ggml_vec_add_f32 / ADD(gemv, hidden)). One 64-lane bias
            // load per output row group, consumed immediately before its
            // store; the bias is 1-D, so dim1 is 0 for every column. Eight
            // groups of 64 rows cover the 512-row item.
            const int5 o0 = {row0,       c, 0, 0, 0};
            const int5 o1 = {row0 + 64,  c, 0, 0, 0};
            const int5 o2 = {row0 + 128, c, 0, 0, 0};
            const int5 o3 = {row0 + 192, c, 0, 0, 0};
            const int5 o4 = {row0 + 256, c, 0, 0, 0};
            const int5 o5 = {row0 + 320, c, 0, 0, 0};
            const int5 o6 = {row0 + 384, c, 0, 0, 0};
            const int5 o7 = {row0 + 448, c, 0, 0, 0};
            const int5 b0 = {row0,       0, 0, 0, 0};
            const int5 b1 = {row0 + 64,  0, 0, 0, 0};
            const int5 b2 = {row0 + 128, 0, 0, 0, 0};
            const int5 b3 = {row0 + 192, 0, 0, 0, 0};
            const int5 b4 = {row0 + 256, 0, 0, 0, 0};
            const int5 b5 = {row0 + 320, 0, 0, 0, 0};
            const int5 b6 = {row0 + 384, 0, 0, 0, 0};
            const int5 b7 = {row0 + 448, 0, 0, 0, 0};

            v_f32_st_tnsr(o0, output, v_f32_add_b(acc0.v1, v_f32_ld_tnsr_b(b0, bias)));
            v_f32_st_tnsr(o1, output, v_f32_add_b(acc0.v2, v_f32_ld_tnsr_b(b1, bias)));
            v_f32_st_tnsr(o2, output, v_f32_add_b(acc1.v1, v_f32_ld_tnsr_b(b2, bias)));
            v_f32_st_tnsr(o3, output, v_f32_add_b(acc1.v2, v_f32_ld_tnsr_b(b3, bias)));
            v_f32_st_tnsr(o4, output, v_f32_add_b(acc2.v1, v_f32_ld_tnsr_b(b4, bias)));
            v_f32_st_tnsr(o5, output, v_f32_add_b(acc2.v2, v_f32_ld_tnsr_b(b5, bias)));
            v_f32_st_tnsr(o6, output, v_f32_add_b(acc3.v1, v_f32_ld_tnsr_b(b6, bias)));
            v_f32_st_tnsr(o7, output, v_f32_add_b(acc3.v2, v_f32_ld_tnsr_b(b7, bias)));
        }
    }
}
