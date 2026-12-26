// gemv_q4_0_blk128bias_xr_r256_c0x2_gaudi2.c — decode-optimization-phase4
// item A: the shipped fused residual body gemv_q4_0_blk128bias_xr_gaudi2.c
// (512-row item, reader-only 64-lane x_d scale rows + bias epilogue) at a
// 256-ROW work item with its c0 loop unrolled by 2 (the exact c0x2 schedule
// of the h1362 body gemv_q4_0_blk128shuf_xp_r256_c0x2_gaudi2.c).
//
// MERGE of the two parents, both byte-for-byte where they overlap:
//   * geometry (h1362): item rb covers rows [rb*256, rb*256 + 256) -- tiles
//     bi = 0,1 for an even rb and bi = 2,3 for an odd rb, so
//     row0  = rb * 256,
//     wbase = (rb >> 1) * B * 8192 + (rb & 1) * 4096,
//     and the chunk cursor advances 256 B per group (two tiles at wc and
//     wc + 2048: a 128-row tile is a contiguous 2048 B per 32-k block). No
//     re-pack: the plane is the shipped 512-row blk128 plane.
//   * inner loop (h1362 c0x2): the two c0 iterations of the 512-row body are
//     unrolled into ONE straight-line pass per 32-k block -- eight BLK128_C
//     groups in the same chunk order the two loop iterations produce, xv0/xv1
//     read in two pairs so only two operands are live at a time.
//   * scale + epilogue (h1239 bias_xr): the block scale is one 64-lane f32
//     tensor read of the ORDINARY x_d {nb, nc} per group of 64 blocks, held
//     across the group, broadcast by lane b - 64*g_ (so every block reads the
//     same f32 bits the shipped per-block scalar load did; it ignores the
//     plane's dead bytes and is valid in every xd-in-plane state). Fold is
//     SW_LINEAR; the two 128-row tiles fold into acc0/acc1; the bias-only
//     epilogue stores acc + bias in the ADD's operand order (acc first).
//
// EXACTNESS: for every row the MAC sequence is the shipped bias_xr body's
// (same per-block chunk order, same zero point, same fold, same epilogue);
// only the work-item partitioning of rows changes. Output equals the shipped
// body's at the same rows, bit for bit.
//
// OPERANDS (positional; the launcher appends mailbox, dep_idx, word):
//   x_q  : {nb*1024, n}  int8 packed activation plane (4 x 256 B per block)
//   x_d  : {nb, n}       f32 activation scale per 32-block, per column -- read
//                        here as one 64-lane row per group of 64 blocks
//   w_q  : {w_pad*K/2}   blk128-packed qs bytes, 512-row superblock plane (flat)
//   w_d  : {w_pad, nb}   fp16 weight scale per (row, 32-block)
//   bias : {N}           f32, one element per OUTPUT ROW (the ADD's src1)
//   out  : {N, n}        f32, one element per output row per column
//
// INDEX SPACE: N / 256 items (the shipped 512-row body's index space x 2).
//
// DISPATCH: GGML_GAUDI_GEMV_FFN_OUT_R256 (default ON; exactly "0" opts out;
// read once in ops_knobs), the fused blk128 residual launch at n == 5120 &&
// k == 17408 && n_tok == 1 (the 27B ffn_out; K 6144 by opt-in
// GGML_GAUDI_GEMV_K6144_R256, closed at fixture); the fixture loads it by
// name (GAUDI_STAGE_BODY=bias256c0x2).
//
// Probe ELF, like the h1362 r256 bodies: no default dispatch names it, the
// two candidate-stage knobs gate it. Spill/budget numbers live in
// kernels/spill_budgets.cmake and kernels/word_budgets.cmake.

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor bias, tensor output,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int B  = get_dim_size(w_d, 1);    // dim1 = 32-element scale blocks

    // Real index vectors (the shipped body's lane map: parity l&1, not the
    // row-half bit):
    //   ia_lo: even 0x80 (k4cc)   odd 0x82 (k4cc+2)
    //   ia_hi: even 0x81 (4cc+1)  odd 0x83 (4cc+3)
    const uchar256 lid  = read_lane_id_1b_b();
    const uchar256 qoff = (uchar256) v_i8_shl_b((char256) v_u8_and_b(lid, 0x01), 1);  // 0 or 2 by lane parity
    const uchar256 ia_lo = v_u8_or_b(qoff, 0x80);   // k 4cc  (even) / 4cc+2 (odd)
    const uchar256 ia_hi = v_u8_or_b(qoff, 0x81);   // k 4cc+1(even) / 4cc+3 (odd)

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0  = rb * 256;
        const int wbase = (rb >> 1) * B * 8192 + (rb & 1) * 4096;

        for (int c = start[1]; c < end[1]; ++c)
        {
            float128 acc0; acc0.v1 = 0.0f; acc0.v2 = 0.0f;
            float128 acc1; acc1.v1 = 0.0f; acc1.v2 = 0.0f;

            // One 64-lane (256 B) tensor read of the activation scale plane
            // per group of 64 blocks (the group header, OUTSIDE the counted
            // loops); the per-block scale is a lane broadcast of this row.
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

                const int wb  = wbase + b * 8192;
                // the packed activation plane is shared by every row block:
                // one 1024-B (4 x 256-B) vector group per 32-k block.
                const int xpb = b * 1024;

                // ONE weight cursor walked 256 B per group; the tile offset is a
                // constant addend, so two tile cursors do not stay live.
                int5 wc = {wb, 0, 0, 0, 0};
                int5 xc = {xpb, 0, 0, 0, 0};

                // c0x2: the two c0 iterations of the shipped body unrolled into
                // one pass per 32-k block; each chunk pair is computed right
                // before its MACs so only two chunk operands are live.
#define BLK128_C(LO, HI)                                                          \
    {                                                                             \
        const int5 ix0 = {wc[0],        0, 0, 0, 0};                              \
        const int5 ix1 = {wc[0] + 2048, 0, 0, 0, 0};                              \
        wc[0] += 256;                                                             \
        const uchar512 u0 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix0, w_q), 0, (uchar512) {0}, 1, 0); \
        const uchar512 u1 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix1, w_q), 0, (uchar512) {0}, 1, 0); \
        ia0 = v_i8_mac_x2_zp_acc16_b(LO, (char256) u0.v1, HI, (char256) u0.v2, -8, ia0); \
        ia1 = v_i8_mac_x2_zp_acc16_b(LO, (char256) u1.v1, HI, (char256) u1.v2, -8, ia1); \
    }
                char256 xv0 = v_i8_ld_tnsr_b(xc, x_q);
                xc[0] += 256;
                char256 xv1 = v_i8_ld_tnsr_b(xc, x_q);
                xc[0] += 256;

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

                // documented lane broadcast (runtime lane index); lanes >=
                // B - b0_ are never broadcast, so the group's tail read is dead.
                const float64 xs = v_broadcast_element_f32(xrow_, b - b0_);

                // SW_LINEAR fold: fold lane r -> float lane r, so row r <-
                // fold lane r (the shipped fold).
                const float128 f0 = convert_short128_to_float128((short128) (ia0.v1 + ia0.v2), SW_LINEAR);
                const float128 f1 = convert_short128_to_float128((short128) (ia1.v1 + ia1.v2), SW_LINEAR);

                // one row scale f16 load per tile per block, consumed immediately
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
            }

            // ---- bias-only epilogue (the shipped fused body's) --------------
            // y[row] = fl(acc[row]) + b[row], acc first -- the ADD's operand
            // order. One 64-lane bias load per output row group, consumed
            // immediately before its store; four groups cover the 256-row item.
            const int5 o0 = {row0,       c, 0, 0, 0};
            const int5 o1 = {row0 + 64,  c, 0, 0, 0};
            const int5 o2 = {row0 + 128, c, 0, 0, 0};
            const int5 o3 = {row0 + 192, c, 0, 0, 0};
            const int5 b0 = {row0,       0, 0, 0, 0};
            const int5 b1 = {row0 + 64,  0, 0, 0, 0};
            const int5 b2 = {row0 + 128, 0, 0, 0, 0};
            const int5 b3 = {row0 + 192, 0, 0, 0, 0};

            v_f32_st_tnsr(o0, output, v_f32_add_b(acc0.v1, v_f32_ld_tnsr_b(b0, bias)));
            v_f32_st_tnsr(o1, output, v_f32_add_b(acc0.v2, v_f32_ld_tnsr_b(b1, bias)));
            v_f32_st_tnsr(o2, output, v_f32_add_b(acc1.v1, v_f32_ld_tnsr_b(b2, bias)));
            v_f32_st_tnsr(o3, output, v_f32_add_b(acc1.v2, v_f32_ld_tnsr_b(b3, bias)));
        }
    }
}
