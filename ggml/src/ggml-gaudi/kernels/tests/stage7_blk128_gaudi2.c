// stage7_blk128_gaudi2.c — h1033 stage 7: the faithful body minus the store.
//
// This is stage4_blk128_gaudi2.c verbatim (which is the shipped body's inner
// loop complete: BLK128_C plus the body's own epilogue, gemv_q4_0_blk128shuf_
// gaudi2.c:184-233) with ONE change: the body's EIGHT float64 stores (:226-233,
// the real {row0 + 0/64/.../448, c} f32 output) are replaced by a digest of the
// four float128 column accumulators and a SINGLE float64 store per work item.
//
// Everything that makes stage 4 expensive is kept EXACTLY:
//   * the four int chains reset per 32-k block (the body's nesting, so the
//     fold/convert feed the per-block epilogue);
//   * the x_d activation-scale load (v_f32_ld_g at {b, c});
//   * the per-row-block fold (ia.v1 + ia.v2) + convert_short128_to_float128;
//   * the w_d f16 scale load + convert_half128_to_float128 per row block;
//   * acc = v_f32_mac_x2_b(v_f32_mul_x2_b(f, wv.v1, wv.v2), xs, xs, acc) into
//     four float128 accumulators that persist across blocks -- the b-order of
//     each chain is the body's, unchanged (this must stay a faithful body).
//
// Stage 4 = stage 7 + the real store, so stage4 - stage7 prices the store by
// difference. The digest consumes ALL eight accumulator halves (acc0.v1 ..
// acc3.v2) so no multiply chain can be dead-code-eliminated.
//
// VRF budget: stage 4 is 39/40, 0 VLM. Stage 7 replaces the eight-store block
// with 7 v_f32_add_b + 1 store; the digest temp reuses registers freed after
// the b loop, so the figure should not move. If it spills the build gate fails
// and the VRF/VLM figure IS the result -- the budget is not relaxed.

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

#define STAGE7_BLK(XV, DLO, DHI)                                                             \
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
                    STAGE7_BLK(xv0, ia_lo, ia_hi)
                    STAGE7_BLK(xv0, ib_lo_, ib_hi_)
                    STAGE7_BLK(xv1, ia_lo, ia_hi)
                    STAGE7_BLK(xv1, ib_lo_, ib_hi_)
#undef STAGE7_BLK
                }

                // ---- epilogue: activation scale, fold, weight scale, accumulate
                const int5    xb_ = { b, c, 0, 0, 0 };
                const float64 xs  = v_f32_ld_g(gen_addr(xb_, x_d));

                const float128 f0 = convert_short128_to_float128((short128) (ia0.v1 + ia0.v2), SW_LINEAR);
                const float128 f1 = convert_short128_to_float128((short128) (ia1.v1 + ia1.v2), SW_LINEAR);
                const float128 f2 = convert_short128_to_float128((short128) (ia2.v1 + ia2.v2), SW_LINEAR);
                const float128 f3 = convert_short128_to_float128((short128) (ia3.v1 + ia3.v2), SW_LINEAR);

#define STAGE7_EPI(F, ROWOFF, ACC)                                                           \
    {                                                                                        \
        const int5 sd = { row0 + (ROWOFF), b, 0, 0, 0 };                                     \
        const float128 wv = convert_half128_to_float128(v_f16_ld_tnsr_b(sd, w_d), SW_LINEAR); \
        ACC = v_f32_mac_x2_b(v_f32_mul_x2_b((F), wv.v1, wv.v2), xs, xs, ACC);                \
    }
                STAGE7_EPI(f0, 0,   acc0)
                STAGE7_EPI(f1, 128, acc1)
                STAGE7_EPI(f2, 256, acc2)
                STAGE7_EPI(f3, 384, acc3)
#undef STAGE7_EPI
            }

            // ---- STORE DEFERRED: digest all eight accumulator halves into one
            // float64 and store once per work item (stage 4 stores eight float64
            // at {row0 + 0/64/.../448, c} here). All four multiply chains stay
            // live because both halves of every acc feed the digest.
            const float64 dg = v_f32_add_b(
                v_f32_add_b(v_f32_add_b(acc0.v1, acc0.v2), v_f32_add_b(acc1.v1, acc1.v2)),
                v_f32_add_b(v_f32_add_b(acc2.v1, acc2.v2), v_f32_add_b(acc3.v1, acc3.v2)));
            const int5 od = { rb * 64, 0, 0, 0, 0 };
            v_f32_st_tnsr(od, output, dg);
        }
    }
}
