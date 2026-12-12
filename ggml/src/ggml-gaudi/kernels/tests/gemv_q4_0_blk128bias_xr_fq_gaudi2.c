// gemv_q4_0_blk128bias_xr_fq_gaudi2.c — h1345: the fused quantizer + GEMV
// probe body for the blk128 fused-residual reader (bias_xr), shape C: the
// column is quantized once per work item into local memory, then the shipped
// bias_xr nest runs on that plane. The xp form's sibling; the same contract,
// the same two passes, the shipped bias-only epilogue.
// See kernels/gemv_q4_0_blk128shuf_xp_fq_gaudi2.c for the contract, the
// local-memory size and why the math is not inside the block loop.
//
// OPERANDS (positional; the launcher appends mailbox, dep_idx, word):
//   x    : {K, n}    f32 activation, the quantizer's input
//   w_q  : {w_pad*K/2} blk128-packed qs bytes, 512-row items (flat)
//   w_d  : {w_pad, nb} fp16 weight scale per (row, 32-block)
//   bias : {N}       f32, one element per OUTPUT ROW (the ADD's src1)
//   out  : {N, n}    f32, one element per output row per column
//
// STATUS: a named probe body (own ELF, no glue, no sim test, no fixture
// drives it yet). It is never selected by a shipped dispatch.

#include "sync_gaudi2.h"

void main(tensor x, tensor w_q, tensor w_d, tensor bias, tensor output,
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
    // pack direction and the dead-byte masks pass 1 needs (the producer's)
    const uchar256 pk0   = v_u8_or_b(v_u8_and_b(lid, 0x07), 0x80);
    const uchar256 t38   = v_u8_and_b(lid, 0x38);
    const uchar256 t_nz  = v_u8_or_b(t38, (uchar256) v_u8_sub_b((uchar256) 0, t38));
    const char256 keep07 = (char256) v_u8_sub_b(v_u8_shr_b(t_nz, 7), (uchar256) 1);
    const char256 dead07 = v_i8_xor_b(keep07, (char256) -1);

    // ---- pass 1: the column's blocks, quantized once into local memory --
    // B x 1024 B: 160 KB at K = 5120, 544 KB at K = 17408.
    for (int c = start[1]; c < end[1]; ++c)
    {
        for (int b = 0; b < B; ++b)
        {
            const float64 xv = v_f32_ld_tnsr_b((int5) { b * 32, c, 0, 0, 0 }, x);
            const float64 xh = v_f32_ld_tnsr_b((int5) { b * 32 + 16, c, 0, 0, 0 }, x);
            float64       m  = v_f32_max_b(v_f32_abs_b(xv), v_f32_abs_b(xh));
            m = v_f32_max_b(m, v_f32_shuffle_b(m, (uchar256) 0xA0, 0, m));
            m = v_f32_max_b(m, v_f32_shuffle_b(m, (uchar256) 0x84, 0, m));
            m = v_f32_max_b(m, v_f32_shuffle_b(m, (uchar256) 0x82, 0, m));
            m = v_f32_max_b(m, v_f32_shuffle_b(m, (uchar256) 0x81, 0, m));
            const float64 am = (float64) v_i8_mov_dual_group_all_b((char256) m, 0xFFFFFFFFu, 0, 0, 0, 0,
                                                                   MkWrA(3, 3, 3, 3), (char256) 0);
            const float64 a  = v_f32_shuffle_b(am, (uchar256) 0x80, 0, am);
            const float64 d  = v_f32_mul_b(a, 1.0f / 63.0f);
            const float64 id = v_f32_sel_eq_f32_b(a, (float64) 0, (float64) 0, v_reciprocal_f32(d));
            float256 qv;
            qv.v1 = v_f32_min_b(v_f32_max_b(v_f32_mul_b(xv, id), -63.0f), 63.0f);
            qv.v2 = (float64) 0;
            qv.v3 = (float64) 0;
            qv.v4 = (float64) 0;
            const char256 q8  = convert_float256_to_char256(qv, SW_LINEAR | SW_RHNE);
            const char256 src = v_i8_mov_dual_group_all_b(q8, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), (char256) 0);
            // the xp plane format: the codes in bytes 0..7 of every 64-byte
            // group, the block's f32 scale in bytes 8..11 (the reader
            // broadcasts it with one shuffle)
            const char256 sp = v_i8_and_b((char256) d, dead07);
            const int     xa = b * 1024;
            v_i8_st_l_v(xa, v_i8_or_b(v_i8_and_b(v_i8_shuffle_b(src, pk0, 0, (char256) 0), keep07), sp));
            v_i8_st_l_v(xa + 256, v_i8_or_b(v_i8_and_b(v_i8_shuffle_b(src, v_u8_add_b(pk0, (uchar256) 8), 0, (char256) 0), keep07), sp));
            v_i8_st_l_v(xa + 512, v_i8_or_b(v_i8_and_b(v_i8_shuffle_b(src, v_u8_add_b(pk0, (uchar256) 16), 0, (char256) 0), keep07), sp));
            v_i8_st_l_v(xa + 768, v_i8_or_b(v_i8_and_b(v_i8_shuffle_b(src, v_u8_add_b(pk0, (uchar256) 24), 0, (char256) 0), keep07), sp));
        }
    }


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
            for (int b = 0; b < B; ++b)
            {
                short256 ia0; ia0.v1 = 0; ia0.v2 = 0;
                short256 ia1; ia1.v1 = 0; ia1.v2 = 0;
                short256 ia2; ia2.v1 = 0; ia2.v2 = 0;
                short256 ia3; ia3.v1 = 0; ia3.v2 = 0;

                const int wb = wbase + b * 8192;
                // the packed activation plane is shared by every row block:
                // one 1024-B (4 x 256-B) vector group per 32-k block.

                // ONE weight cursor walked 256 B per chunk; the row block is a
                // constant addend, so four block cursors do not stay live.
                int5 wc = {wb, 0, 0, 0, 0};

                // wright's shape: the counted loop is the c0 group (4 chunks x
                // 4 row blocks = 16 chunk-MACs); fold + epilogue run once per
                // 32-k group, OUTSIDE it.
                float64 xs_b = 0.0f;
                #pragma unroll 1
                for (int c0 = 0; c0 < 2; ++c0)
                {
                    // the plane vectors the shipped reader loads from x_q; here
                    // from local memory, where pass 1 left the column's blocks
                    const int      xa  = b * 1024 + 512 * c0;
                    const char256  xv0 = v_i8_ld_l_v_b(xa);
                    const char256  xv1 = v_i8_ld_l_v_b(xa + 256);
                    // the block's scale, from the plane's dead bytes
                    xs_b              = v_f32_shuffle_b((float64) xv0, (uchar256) (0x80 | 2), 0, (float64) xv0);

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
                const float64 xs = xs_b;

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
