// gemv_q4_0_blk128shufprobe_gaudi2.c — h222 Item 3 census form: 512-row items
// (RB=4 row blocks of 128 rows), 4 consecutive-k chunks, and the packed
// activation plane expanded by v_i8_shuffle_b.
//
// This is the geometry the h222 plan argues for: one shuffle feeds 1 chunk x 4
// row blocks, so the shuffles amortise 4-way and the activation side drops from
// 2 scalar loads per chunk per 256 rows to 1 vector load per 8 k. At RB=2 the
// shuffles do NOT amortise (measured 97 cw, no better than the shipped 96), and
// the pack's k layout has to change to 4 CONSECUTIVE k per chunk (ggml's
// k/k+16-in-one-byte order cannot share an x vector across a chunk pair).
//
// CENSUS PROBE. The x index vectors below are placeholder lane-id patterns:
// they set the instruction mix (what this probe measures) but they do NOT
// encode the shipped lane map. Correct indices are the next step and are gated
// by the fixture, exactly as h204 did for the acc16 map.

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);    // padded rows (repack multiple of 512)
    const int B  = get_dim_size(w_d, 1);

    // placeholder direction vectors, built once per launch (wright builds its
    // XS[] the same way). Two per x load: the two chunks a load serves.
    const uchar256 lid = (uchar256) read_lane_id_1b_b();
    const uchar256 xa  = (uchar256) ((lid & (uchar256) 0x0f) | (uchar256) 0x80);
    const uchar256 xb  = (uchar256) ((lid & (uchar256) 0x0f) | (uchar256) 0xa0);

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
                const int xpb = ((rb * B) + b) * 1024;

                // ONE weight cursor walked 256 B per chunk; the row block is a
                // constant addend, so four block cursors do not stay live.
                int5 wc = {wb, 0, 0, 0, 0};
                int5 xc = {xpb, 0, 0, 0, 0};

                // wright's shape: the counted loop is the c0 group (4 chunks x
                // 4 row blocks = 16 chunk-MACs); fold + epilogue run once per
                // 32-k group, OUTSIDE it. A census compared to syn_qmm.c's
                // 45 cw is only honest in this shape.
                #pragma unroll 1
                for (int c0 = 0; c0 < 2; ++c0)
                {
                    const char256 xv0 = v_i8_ld_tnsr_b(xc, x_q); xc[0] += 256;
                    const char256 xv1 = v_i8_ld_tnsr_b(xc, x_q); xc[0] += 256;

                    const char256 a_lo = v_i8_shuffle_b(xv0, xa, 0, (char256) 0);
                    const char256 a_hi = v_i8_shuffle_b(xv0, xb, 0, (char256) 0);
                    const char256 b_lo = v_i8_shuffle_b(xv0, xb, 0, (char256) 0);
                    const char256 b_hi = v_i8_shuffle_b(xv0, xa, 0, (char256) 0);
                    const char256 c_lo = v_i8_shuffle_b(xv1, xa, 0, (char256) 0);
                    const char256 c_hi = v_i8_shuffle_b(xv1, xb, 0, (char256) 0);
                    const char256 d_lo = v_i8_shuffle_b(xv1, xb, 0, (char256) 0);
                    const char256 d_hi = v_i8_shuffle_b(xv1, xa, 0, (char256) 0);

#define BLK128_C(LO, HI)                                                          \
    {                                                                             \
        const int5 ix0 = {wc[0],        0, 0, 0, 0};                              \
        const int5 ix1 = {wc[0] + 2048, 0, 0, 0, 0};                              \
        const int5 ix2 = {wc[0] + 4096, 0, 0, 0, 0};                              \
        const int5 ix3 = {wc[0] + 6144, 0, 0, 0, 0};                              \
        wc[0] += 256;                                                             \
        const char256 p0 = v_i8_ld_tnsr_b(ix0, w_q);                              \
        const char256 p1 = v_i8_ld_tnsr_b(ix1, w_q);                              \
        const char256 p2 = v_i8_ld_tnsr_b(ix2, w_q);                              \
        const char256 p3 = v_i8_ld_tnsr_b(ix3, w_q);                              \
        const uchar512 u0 = v_convert_u4_to_u8_all_b((uchar256) p0, 0, (uchar512) {0}, 1, 0); \
        const uchar512 u1 = v_convert_u4_to_u8_all_b((uchar256) p1, 0, (uchar512) {0}, 1, 0); \
        const uchar512 u2 = v_convert_u4_to_u8_all_b((uchar256) p2, 0, (uchar512) {0}, 1, 0); \
        const uchar512 u3 = v_convert_u4_to_u8_all_b((uchar256) p3, 0, (uchar512) {0}, 1, 0); \
        ia0 = v_i8_mac_x2_acc16_b(LO,  (char256) u0.v1, HI,  (char256) u0.v2, ia0); \
        ia1 = v_i8_mac_x2_acc16_b(LO,  (char256) u1.v1, HI,  (char256) u1.v2, ia1); \
        ia2 = v_i8_mac_x2_acc16_b(LO,  (char256) u2.v1, HI,  (char256) u2.v2, ia2); \
        ia3 = v_i8_mac_x2_acc16_b(LO,  (char256) u3.v1, HI,  (char256) u3.v2, ia3); \
    }

                    BLK128_C(a_lo, a_hi)
                    BLK128_C(b_lo, b_hi)
                    BLK128_C(c_lo, c_hi)
                    BLK128_C(d_lo, d_hi)
#undef BLK128_C
                }

                // scales + activation scale are read AFTER the c0 loop: kept
                // live across it they cost 9 VRF and the first draft spilled
                // 2816 B VLM (a VLM spill computes garbage on the card).
                const int5    xb_ = {b, c, 0, 0, 0};
                const float64 xs = v_f32_ld_g(gen_addr(xb_, x_d));

                const float128 f0 = convert_short128_to_float128((short128) (ia0.v1 + ia0.v2), 0);
                const float128 f1 = convert_short128_to_float128((short128) (ia1.v1 + ia1.v2), 0);
                const float128 f2 = convert_short128_to_float128((short128) (ia2.v1 + ia2.v2), 0);
                const float128 f3 = convert_short128_to_float128((short128) (ia3.v1 + ia3.v2), 0);

                // one row scale f16 load per block, consumed immediately: all
                // four declared together cost 8 VRF across the c0 loop.
#define BLK128_EPI(F, ROWOFF, ACC)                                                    {                                                                                     const int5 sd = {row0 + (ROWOFF), b, 0, 0, 0};                                    const float128 wv = convert_half128_to_float128(v_f16_ld_tnsr_b(sd, w_d), SW_LINEAR);         ACC = v_f32_mac_x2_b(v_f32_mul_x2_b((F), wv.v1, wv.v2), xs, xs, ACC);          }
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
