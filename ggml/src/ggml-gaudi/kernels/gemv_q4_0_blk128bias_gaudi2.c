// gemv_q4_0_blk128bias_gaudi2.c — h1005: the shipped blk128 decode body
// (gemv_q4_0_blk128shuf, 39 VRF / 0 VLM / 51 cw) with a BIAS-ONLY epilogue,
// so the 128 residual `MUL_MAT -> ADD` pairs per token fuse on the blk128
// weight plane instead of being forced onto the natural plane by the h481
// shape gate.
//
// WHY THIS BODY EXISTS. h995 closed the residual-ADD fusion card-free not
// because the pair predicate is wrong but because `gemv_bias_shape`
// (gaudi-ops.cpp) admits only n == 48 / k == 5120, and `q4_blk128 = ... &&
// !gemv_bias_shape` therefore keeps the residual families (n == 5120) OFF the
// shipped +8.41 % blk128 plane whenever a bias fusion is armed. This ELF is the
// SAME matmul as gemv_q4_0_blk128shuf -- item geometry, weight plane, packed
// activation plane, shuffle indices, acc16 zp MAC, fold and scale all
// unchanged -- plus ONE f32 add per output row at the store. It is NOT the
// h982 bias+softplus port (that full epilogue spilled 6,656 B and is CLOSED);
// h982's D1 diagnostic (bias + scale, no softplus) fitted at 41 VRF / 0 VLM,
// and bias-only is strictly smaller.
//
// EXACTNESS vs the two-launch chain (ADD(gemv, hidden)). The chain stores
// fl(acc) to f32 memory and the ADD loads that exact f32 and computes
// fl(acc + b). Here the register accumulator is bitwise the value the chain
// would have stored (same arithmetic, same order, and an f32 store/load
// round-trip is exact), and the epilogue adds the same f32 b AFTER the block
// loop, accumulating the SAME two operands in the SAME order -- `acc` first,
// bias second, which is ggml_vec_add_f32's operand order and exactly the form
// gemv_q4_0_bias_gaudi2.c:131-134 uses. Nothing in the block arithmetic sees
// the bias, so the fused output is bit-identical to the chain.
//
// GEOMETRY (identical to gemv_q4_0_blk128shuf -- see that file's prologue for
// the weight plane, the packed activation plane and the lane-parity shuffle
// direction derivation).
//
//   weight plane, per (512-row item, 32-k block) = [bi 0..3][cc 0..7][256 B],
//   offset = rb*B*8192 + b*8192 + bi*2048 + cc*256 + pos.
//
// OPERANDS (positional; the launcher appends mailbox, dep_idx, word):
//   x_q  : {nb*1024, n}  int8 packed activation plane (4 x 256 B per block)
//   x_d  : {nb, n}       f32 activation scale per 32-block, per column
//   w_q  : {w_pad*K/2}   blk128-packed qs bytes, 512-row items (flat)
//   w_d  : {w_pad, nb}   fp16 weight scale per (row, 32-block)
//   bias : {N}           f32, one element per OUTPUT ROW (the ADD's src1)
//   out  : {N, n}        f32, one element per output row per column
//
// REGISTER BUDGET. The matmul is the shipped body verbatim, so its live set is
// unchanged (39 reported VRF incl. %V_LANE_ID_8). The epilogue adds eight
// 64-lane bias loads + eight f32 adds OUTSIDE the counted c0 loop, each load
// consumed immediately before its store; the bias body precedent
// (gemv_q4_0_bias, 28 VRF) is the same pattern at four groups. Hard cap 41
// VRF / 0 VLM (D1's measured budget): a VLM spill is sim-invisible and
// computes garbage on the card, so if a future edit pushes past it the
// spill_budgets.cmake row fails the build.
//
// A/B CONTROL BODY (h1249). `GGML_GAUDI_GEMV_BIAS_BLK128` widens the dispatch
// gate and this ELF is kept LOADABLE BY NAME as the A/B control; the shipped
// residual body is now its reader-only sibling (gemv_q4_0_blk128bias_xr, h1239)
// and the two-launch chain is the reference. The knob is not a
// GGML_GAUDI_Q4_KERNEL value, so this name is never a gate selector.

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

                // scales read AFTER the c0 loop: kept live across it they cost
                // 9 VRF and the first draft spilled 2816 B VLM.
                const int5    xb_ = {b, c, 0, 0, 0};
                const float64 xs = v_f32_ld_g(gen_addr(xb_, x_d));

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
