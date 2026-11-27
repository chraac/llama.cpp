// stage4_blk128_gaudi2.c — h1032 stage 4: stage 3 plus the w_d scale stream
// and the epilogue. This is the shipped body's inner loop complete (the plan's
// reproduction check): if its floor-subtracted rate lands near the body's
// measured ~470 GB/s, the limiter is this stage; if it stays ~1.3 TB/s the rung
// does not model the body and the gap is outside the inner loop.
//
// Same loop, planes, addresses and load order as stage 3 (the body's BLK128_C
// load/convert/MAC block), plus the body's own epilogue exactly as
// gemv_q4_0_blk128shuf_gaudi2.c:184-233:
//   * one w_d f16 batch per 128 rows, four per 32-k block, at element
//     {row0 + 0/128/256/384, b} (= row + b*w_pad), converted with SW_LINEAR;
//   * the x_d activation-scale broadcast (v_f32_ld_g at {b, c});
//   * fold each short256 (v1+v2) -> float128, then
//     acc = v_f32_mac_x2_b(v_f32_mul_x2_b(f, wv.v1, wv.v2), xs, xs, acc)
//     into four float128 accumulators (one per row block), per column c;
//   * the body's final store: eight float64 stores at {row0 + 0/64/.../448, c}.
//
// The int accumulators (ia0..ia3) reset per 32-k block (they feed the per-block
// epilogue); the float128 accumulators (acc0..acc3) reset per column and sum
// the blocks -- exactly the body's nesting, which is what keeps it at 39 VRF.
//
// VRF budget: the shipped body is 39/40, 0 VLM. Stage 4 is that body verbatim;
// if it spills past 40 / 0 VLM the build gate fails and the VRF/VLM figure IS
// the result -- the budget is not relaxed.

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int B = get_dim_size(w_d, 1);   // dim1 = 32-element scale blocks

    const uchar256 lid  = read_lane_id_1b_b();
    const uchar256 qoff = (uchar256) v_i8_shl_b((char256) v_u8_and_b(lid, 0x01), 1);  // 0 or 2 by lane parity
    const uchar256 ia_lo = v_u8_or_b(qoff, 0x80);   // k 4cc  (even) / 4cc+2 (odd)
    const uchar256 ia_hi = v_u8_or_b(qoff, 0x81);   // k 4cc+1(even) / 4cc+3 (odd)

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0  = rb * 512;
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

                const int wb  = wbase + b * 8192;
                const int xpb = b * 1024;

                int5 wc = { wb,  0, 0, 0, 0 };
                int5 xc = { xpb, 0, 0, 0, 0 };

                #pragma unroll 1
                for (int c0 = 0; c0 < 2; ++c0)
                {
                    const char256 xv0 = v_i8_ld_tnsr_b(xc, x_q); xc[0] += 256;
                    const char256 xv1 = v_i8_ld_tnsr_b(xc, x_q); xc[0] += 256;

#define STAGE4_BLK(XV, DLO, DHI)                                                             \
    {                                                                                         \
        const char256 lo = v_i8_shuffle_b((XV), (DLO), 0, (char256) 0);                        \
        const char256 hi = v_i8_shuffle_b((XV), (DHI), 0, (char256) 0);                        \
        const int5 ix0 = { wc[0],        0, 0, 0, 0 };                                         \
        const int5 ix1 = { wc[0] + 2048, 0, 0, 0, 0 };                                         \
        const int5 ix2 = { wc[0] + 4096, 0, 0, 0, 0 };                                         \
        const int5 ix3 = { wc[0] + 6144, 0, 0, 0, 0 };                                         \
        wc[0] += 256;                                                                           \
        const uchar512 u0 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix0, w_q), 0, (uchar512) {0}, 1, 0); \
        const uchar512 u1 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix1, w_q), 0, (uchar512) {0}, 1, 0); \
        const uchar512 u2 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix2, w_q), 0, (uchar512) {0}, 1, 0); \
        const uchar512 u3 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix3, w_q), 0, (uchar512) {0}, 1, 0); \
        ia0 = v_i8_mac_x2_zp_acc16_b(lo, (char256) u0.v1, hi, (char256) u0.v2, -8, ia0);       \
        ia1 = v_i8_mac_x2_zp_acc16_b(lo, (char256) u1.v1, hi, (char256) u1.v2, -8, ia1);       \
        ia2 = v_i8_mac_x2_zp_acc16_b(lo, (char256) u2.v1, hi, (char256) u2.v2, -8, ia2);       \
        ia3 = v_i8_mac_x2_zp_acc16_b(lo, (char256) u3.v1, hi, (char256) u3.v2, -8, ia3);       \
    }
                    const uchar256 ib_lo_ = v_u8_or_b(ia_lo, 0x04);
                    const uchar256 ib_hi_ = v_u8_or_b(ia_hi, 0x04);
                    STAGE4_BLK(xv0, ia_lo, ia_hi)
                    STAGE4_BLK(xv0, ib_lo_, ib_hi_)
                    STAGE4_BLK(xv1, ia_lo, ia_hi)
                    STAGE4_BLK(xv1, ib_lo_, ib_hi_)
#undef STAGE4_BLK
                }

                // ---- epilogue: activation scale, fold, weight scale, accumulate
                const int5    xb_ = { b, c, 0, 0, 0 };
                const float64 xs  = v_f32_ld_g(gen_addr(xb_, x_d));

                const float128 f0 = convert_short128_to_float128((short128) (ia0.v1 + ia0.v2), SW_LINEAR);
                const float128 f1 = convert_short128_to_float128((short128) (ia1.v1 + ia1.v2), SW_LINEAR);
                const float128 f2 = convert_short128_to_float128((short128) (ia2.v1 + ia2.v2), SW_LINEAR);
                const float128 f3 = convert_short128_to_float128((short128) (ia3.v1 + ia3.v2), SW_LINEAR);

#define STAGE4_EPI(F, ROWOFF, ACC)                                                           \
    {                                                                                        \
        const int5 sd = { row0 + (ROWOFF), b, 0, 0, 0 };                                     \
        const float128 wv = convert_half128_to_float128(v_f16_ld_tnsr_b(sd, w_d), SW_LINEAR); \
        ACC = v_f32_mac_x2_b(v_f32_mul_x2_b((F), wv.v1, wv.v2), xs, xs, ACC);                \
    }
                STAGE4_EPI(f0, 0,   acc0)
                STAGE4_EPI(f1, 128, acc1)
                STAGE4_EPI(f2, 256, acc2)
                STAGE4_EPI(f3, 384, acc3)
#undef STAGE4_EPI
            }

            // the body's final store: one float128 per row block as two float64
            const int5 o0 = { row0,       c, 0, 0, 0 };
            const int5 o1 = { row0 + 64,  c, 0, 0, 0 };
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
