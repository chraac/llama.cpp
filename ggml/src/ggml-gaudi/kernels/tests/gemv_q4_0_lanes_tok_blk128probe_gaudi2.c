// gemv_q4_0_lanes_tok_blk128probe_gaudi2.c — h323: the Q4_0 prefill tile on
// the blk128 weight plane, acc16 x2, no packed activation plane.
//
// WHAT THIS IS
// ---------------------------------------------------------------- ——————————
// h316 phase 1 was re-cut card-free: the 4-column packed activation plane is
// not affordable (128*K B per row block, the quantizer at 39/40 VRF), so the
// surviving body is "blk128 weights + acc16 x2, activation side untouched".
// This file is that body, built to price it before the plane move. h316's
// wording ("keep the existing scalar ld_g broadcasts") is UNDERSPECIFIED for
// the acc16 map, and the correction is the whole point of this body:
//
//   the acc16 x2 MAC maps operand position 2r -> acc lane r and 2r+1 ->
//   lane 128+r (measured 256/256, h226).  The blk128 chunk puts
//   position 2r = byte 2cc (k 4cc, 4cc+1) and 2r+1 = byte 2cc+1
//   (k 4cc+2, 4cc+3).  So the low-nibble operand must carry x[4cc] at EVEN
//   positions and x[4cc+2] at ODD positions: a PERIOD-2 vector. A 1-byte
//   scalar `ld_g` broadcast (the shipped tile's activation side) is PERIOD-1
//   and cannot supply it — it would multiply k 4cc+2 by x[4cc].
//
//   The fix is the shipped `_bc` seam (gemv_q8_0_lanes_tok4_bc): pass x_q
//   through a 4-byte-element view {k/4, n_tok} and mint the byte broadcasts
//   with v_i8_shuffle_b. Here one 4-byte word covers a whole 4-k chunk
//   ([x0 x1 x2 x3]), and two lane-parity shuffles split it:
//     dir_lo = 0x80 | 2*(l&1)  -> even lanes word[0]=x[4cc], odd word[2]=x[4cc+2]
//     dir_hi = dir_lo | 1      -> even word[1]=x[4cc+1], odd word[3]=x[4cc+3]
//   The source is uniform across 64-lane groups, so the shuffle's
//   group-relative gather is irrelevant (64g % 4 == 0). That is exactly the
//   operand pair the packed-plane c4 body built with a shuffle from a 32x
//   replicated plane (h223); this body gets it from the un-replicated x_q.
//
// GEOMETRY (the shipped blk128 plane, q4_0_blk128_repack_host)
// ----------------------------------------------------------------
//   weight plane per (512-row item, 32-k block) = [bi 0..3][cc 0..7][256 B];
//   offset = item*B*8192 + b*8192 + bi*2048 + cc*256 + 2r (+1).
//     position 2r   = row (128*bi + r) byte 2cc   (k 4cc,   4cc+1)
//     position 2r+1 = row (128*bi + r) byte 2cc+1 (k 4cc+2, 4cc+3)
//   With the acc16 lane map above, position 2r -> lane r and 2r+1 ->
//   lane 128+r; the fold (ia.v1 + ia.v2 = lane r + lane 128+r) sums all four
//   consecutive k of natural row order. Scales are the natural-order f16
//   plane, one 128-lane load per row block per 32-k block.
//
//   index space: one work item = (512-row block, ONE column). dim0 =
//   nrb512 * n_tok, dim1 = 1. One column per item is the register cap: 4
//   row-block accumulators (4 short256 = 8 VRF) + 4 float128 (8 VRF) plus
//   weight/activation operands leaves no room for a second column, and the
//   grid still has nrb*n_tok items (more than the shipped 4-column tile's
//   nrb256 * ceil(n/4) at n_tok >= 8).
//
// ZERO POINT: v_i8_mac_x2_zp_acc16_b applies the Q4_0 -8 as an add on the
// weight operand (h208, x2_zp_probe 2026-10-30). Same counted word as the
// plain acc16 MAC.
//
// Selected by name: GGML_GAUDI_Q4_TOK_KERNEL=gemv_q4_0_lanes_tok_blk128probe
// (launcher: the blk128 weight plane + the 4-byte activation view + the
// flat grid). Nothing ships by default; the shipped natural-plane tile stays
// loadable and is the A/B control.

#include "sync_gaudi2.h"

// The shuffle merge operand is never selected (0x80 on every direction lane),
// so leave it undefined rather than materialise a `mov.i8 Vd, 0x0` (h307).
static inline char256 undef_c256() {
    char256 u;
    return u;
}

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int B     = get_dim_size(w_d, 1);   // 32-element blocks
    const int n_tok = get_dim_size(x_q, 1);   // the 4-byte view keeps dim1 = n_tok

    // Lane-parity shuffle directions (see the prologue). ia_lo/ia_hi are the
    // packed-plane c4 body's index vectors unchanged; only the source changes.
    const uchar256 lid   = read_lane_id_1b_b();
    const uchar256 qoff  = (uchar256) v_i8_shl_b((char256) v_u8_and_b(lid, 0x01), 1);
    const uchar256 ia_lo = v_u8_or_b(qoff, 0x80);
    const uchar256 ia_hi = v_u8_or_b(ia_lo, 0x01);

    for (int idx = start[0]; idx < end[0]; ++idx)
    {
        const int rb = idx / n_tok;          // 512-row block
        const int c  = idx - rb * n_tok;     // the single column
        const int row0 = rb * 512;

        // one float128 per 128-row block, natural row order after the fold
        float128 acc0; acc0.v1 = 0.0f; acc0.v2 = 0.0f;
        float128 acc1; acc1.v1 = 0.0f; acc1.v2 = 0.0f;
        float128 acc2; acc2.v1 = 0.0f; acc2.v2 = 0.0f;
        float128 acc3; acc3.v1 = 0.0f; acc3.v2 = 0.0f;

        const int wbase = rb * B * 8192;

        for (int b = 0; b < B; ++b)
        {
            short256 ia0; ia0.v1 = 0; ia0.v2 = 0;
            short256 ia1; ia1.v1 = 0; ia1.v2 = 0;
            short256 ia2; ia2.v1 = 0; ia2.v2 = 0;
            short256 ia3; ia3.v1 = 0; ia3.v2 = 0;

            const int wb = wbase + b * 8192;
            const int xw = b * 8;   // 4-byte-word index of this 32-k block

            // four persistent weight cursors, bumped in place (wright's form,
            // h307). They cost 4 VRF; one column leaves the budget for it.
            int5 w0 = {wb,        0, 0, 0, 0};
            int5 w1 = {wb + 2048, 0, 0, 0, 0};
            int5 w2 = {wb + 4096, 0, 0, 0, 0};
            int5 w3 = {wb + 6144, 0, 0, 0, 0};

            // The counted loop is FOUR chunks (16 k), the same row-k span as
            // the shipped tile's 4-j loop: one chunk alone is 19 cw for 2048
            // row-k, i.e. 55 % worse than the shipped 49 cw / 8192 row-k,
            // because the loop overhead and the weight-load latency stop
            // amortising. Four chunks put 16 weight loads + 16 converts +
            // 16 MACs behind 4 activation loads in one body.
#pragma unroll 1
            for (int c0 = 0; c0 < 2; ++c0)
            {
#define BLK128_U4(CUR, ACC)                                                        \
    {                                                                              \
        const uchar512 u = v_convert_u4_to_u8_all_b(                               \
            (uchar256) v_i8_ld_tnsr_b(CUR, w_q), 0, (uchar512) {0}, 1, 0);         \
        CUR[0] += 256;                                                             \
        ACC = v_i8_mac_x2_zp_acc16_b(lo, (char256) u.v1, hi, (char256) u.v2, -8, ACC); \
    }
                // one 4-k chunk: one activation word, two lane-parity
                // shuffles, then the four row blocks' loads/converts/MACs
#define BLK128_CHUNK(CC)                                                           \
    {                                                                              \
        const int5 xi = {xw + (CC), c, 0, 0, 0};                                   \
        const char256 xword = (char256) v_i32_ld_g(gen_addr(xi, x_q));             \
        const char256 lo = v_i8_shuffle_b(xword, ia_lo, 0, undef_c256());          \
        const char256 hi = v_i8_shuffle_b(xword, ia_hi, 0, undef_c256());          \
        BLK128_U4(w0, ia0)                                                         \
        BLK128_U4(w1, ia1)                                                         \
        BLK128_U4(w2, ia2)                                                         \
        BLK128_U4(w3, ia3)                                                         \
    }
                BLK128_CHUNK(4 * c0 + 0)
                BLK128_CHUNK(4 * c0 + 1)
                BLK128_CHUNK(4 * c0 + 2)
                BLK128_CHUNK(4 * c0 + 3)
#undef BLK128_CHUNK
#undef BLK128_U4
            }

            // fold + weight scale + activation scale, once per 32-k block.
            // SW_LINEAR keeps fold lane r -> f lane r (natural row order):
            // the default swizzle de-interleaves (h238).
            const int5    xb = {b, c, 0, 0, 0};
            const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));

            const float128 f0 = convert_short128_to_float128((short128) (ia0.v1 + ia0.v2), SW_LINEAR);
            const float128 f1 = convert_short128_to_float128((short128) (ia1.v1 + ia1.v2), SW_LINEAR);
            const float128 f2 = convert_short128_to_float128((short128) (ia2.v1 + ia2.v2), SW_LINEAR);
            const float128 f3 = convert_short128_to_float128((short128) (ia3.v1 + ia3.v2), SW_LINEAR);

#define BLK128_EPI(F, ROWOFF, ACC)                                                     \
    {                                                                                  \
        const int5 sd = {row0 + (ROWOFF), b, 0, 0, 0};                                 \
        const float128 wv = convert_half128_to_float128(v_f16_ld_tnsr_b(sd, w_d), SW_LINEAR); \
        ACC = v_f32_mac_x2_b(v_f32_mul_x2_b((F), wv.v1, wv.v2), xs, xs, ACC);          \
    }
            BLK128_EPI(f0, 0,   acc0)
            BLK128_EPI(f1, 128, acc1)
            BLK128_EPI(f2, 256, acc2)
            BLK128_EPI(f3, 384, acc3)
#undef BLK128_EPI
        }

        // 512 rows -> eight 64-lane stores. The store clips to the output's
        // dims[0], so the row tail needs no predicate (h20/K20).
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
