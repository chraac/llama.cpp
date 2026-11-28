// stage10_blk128_gaudi2.c — h1033 stage 10: stage 7a with the DEFAULT swizzle.
//
// stage9_blk128_gaudi2.c verbatim (stage 6 plus the f16->f32 convert of the w_d
// load, digested with one v_f32_add_b per call) with ONE change: the four
// convert_half128_to_float128 calls take the DEFAULT swizzle (0) instead of
// SW_LINEAR. This is a RATE PROBE only, not a candidate: the body chose
// SW_LINEAR precisely so row r lands in lane r (the h223/h235 lane-order story,
// gemv_q4_0_blk128shuf_gaudi2.c:189-197); the default convert de-interleaves
// (fold lane 2j -> f.v1[j], 2j+1 -> f.v2[j]), so it permutes rows and would
// break the store's lane order. The 9-vs-10 delta only asks whether the linear
// swizzle itself costs anything over the default de-interleave.
//
// Verified on tpc-clang 2.7.33: the default swizzle is `0` (it shares its .text
// with SW_RHNE and differs from SW_LINEAR), so the only source delta vs stage 9
// is the swizzle argument.
//
// The convert_short128_to_float128 calls of the int-chain fold stay SW_LINEAR
// (the task scopes only the w_d half->float swizzle). VRF: stage 9's figure
// should hold; if it spills the build gate fails and the figure IS the result.

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int B = get_dim_size(w_d, 1);   // 32-element scale blocks (nb = k/32)

    const uchar256 lid  = read_lane_id_1b_b();
    const uchar256 qoff = (uchar256) v_i8_shl_b((char256) v_u8_and_b(lid, 0x01), 1);  // 0 or 2 by lane parity
    const uchar256 ia_lo = v_u8_or_b(qoff, 0x80);   // k 4cc  (even) / 4cc+2 (odd)
    const uchar256 ia_hi = v_u8_or_b(qoff, 0x81);   // k 4cc+1(even) / 4cc+3 (odd)

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int wbase = rb * B * 8192;
        const int row0  = rb * 512;   // w_d row base for this 512-row item

        // FOUR int accumulator chains, one per row block (the body's ia0..ia3)
        short256 ia0; ia0.v1 = 0; ia0.v2 = 0;
        short256 ia1; ia1.v1 = 0; ia1.v2 = 0;
        short256 ia2; ia2.v1 = 0; ia2.v2 = 0;
        short256 ia3; ia3.v1 = 0; ia3.v2 = 0;

        // stage-6 consumer: the float digest of the fold/convert of the chains
        float64 fdg; fdg = 0.0f;
        // stage-9/10 addition: the float128 digest of the CONVERTED w_d loads
        float128 fdg128; fdg128.v1 = 0.0f; fdg128.v2 = 0.0f;

        for (int c = start[1]; c < end[1]; ++c)
        {
            (void) c;
            for (int b = 0; b < B; ++b)
            {
                const int wb  = wbase + b * 8192;
                const int xpb = b * 1024;   // one 1024-B vector group per 32-k block

                int5 wc = { wb,  0, 0, 0, 0 };
                int5 xc = { xpb, 0, 0, 0, 0 };

                #pragma unroll 1
                for (int c0 = 0; c0 < 2; ++c0)
                {
                    const char256 xv0 = v_i8_ld_tnsr_b(xc, x_q); xc[0] += 256;
                    const char256 xv1 = v_i8_ld_tnsr_b(xc, x_q); xc[0] += 256;

#define STAGE10_BLK(XV, DLO, DHI)                                                            \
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
                    STAGE10_BLK(xv0, ia_lo, ia_hi)
                    STAGE10_BLK(xv0, ib_lo_, ib_hi_)
                    STAGE10_BLK(xv1, ia_lo, ia_hi)
                    STAGE10_BLK(xv1, ib_lo_, ib_hi_)
#undef STAGE10_BLK
                }

                // ---- stage-6 addition: the body's per-row-block fold
                // (v1+v2) + convert_short128_to_float128 (:198-201), consumed
                // into the running float digest. No scale multiply, no store.
                {
                    float128 f = convert_short128_to_float128((short128) (ia0.v1 + ia0.v2), SW_LINEAR);
                    fdg = v_f32_add_b(fdg, f.v1);
                    f = convert_short128_to_float128((short128) (ia1.v1 + ia1.v2), SW_LINEAR);
                    fdg = v_f32_add_b(fdg, f.v1);
                    f = convert_short128_to_float128((short128) (ia2.v1 + ia2.v2), SW_LINEAR);
                    fdg = v_f32_add_b(fdg, f.v1);
                    f = convert_short128_to_float128((short128) (ia3.v1 + ia3.v2), SW_LINEAR);
                    fdg = v_f32_add_b(fdg, f.v1);
                }

                // ---- stage-5 addition (kept verbatim): the four w_d f16 scale
                // loads per block (:203-213). The SAME load feeds the raw int
                // digest (stage 6) AND -- stage-9/10 addition -- the f16->f32
                // convert, digested with a single float128 add. Stage 10 uses
                // the DEFAULT swizzle (0) on the convert instead of SW_LINEAR
                // (rate probe only; the body needs SW_LINEAR for lane order).
                const int5 sd0 = { row0,       b, 0, 0, 0 };
                const int5 sd1 = { row0 + 128, b, 0, 0, 0 };
                const int5 sd2 = { row0 + 256, b, 0, 0, 0 };
                const int5 sd3 = { row0 + 384, b, 0, 0, 0 };
                const half128 w0 = v_f16_ld_tnsr_b(sd0, w_d);
                const half128 w1 = v_f16_ld_tnsr_b(sd1, w_d);
                const half128 w2 = v_f16_ld_tnsr_b(sd2, w_d);
                const half128 w3 = v_f16_ld_tnsr_b(sd3, w_d);
                ia0.v1 = ia0.v1 + as_short128(w0);
                ia1.v1 = ia1.v1 + as_short128(w1);
                ia2.v1 = ia2.v1 + as_short128(w2);
                ia3.v1 = ia3.v1 + as_short128(w3);
                // stage 10: the DEFAULT swizzle (0). v_f32_add_b is float64-only
                // (float128 is a struct of two float64), so the float128 digest
                // is updated on BOTH halves per call -- the whole de-interleave
                // stays live, no v_f32_mul_x2_b / no v_f32_mac_x2_b.
                const float128 c0 = convert_half128_to_float128(w0, 0);
                const float128 c1 = convert_half128_to_float128(w1, 0);
                const float128 c2 = convert_half128_to_float128(w2, 0);
                const float128 c3 = convert_half128_to_float128(w3, 0);
                fdg128.v1 = v_f32_add_b(fdg128.v1, c0.v1);
                fdg128.v1 = v_f32_add_b(fdg128.v1, c1.v1);
                fdg128.v1 = v_f32_add_b(fdg128.v1, c2.v1);
                fdg128.v1 = v_f32_add_b(fdg128.v1, c3.v1);
                fdg128.v2 = v_f32_add_b(fdg128.v2, c0.v2);
                fdg128.v2 = v_f32_add_b(fdg128.v2, c1.v2);
                fdg128.v2 = v_f32_add_b(fdg128.v2, c2.v2);
                fdg128.v2 = v_f32_add_b(fdg128.v2, c3.v2);
            }
        }

        // fold the four chains (v1 + v2 each), sum, store one float64 per work
        // item; both per-block convert digests (fdg, fdg128) are folded in so
        // every path is live (store form unchanged: one float64 at {rb*64})
        const short128 s01 = (short128) (ia0.v1 + ia0.v2) + (short128) (ia1.v1 + ia1.v2);
        const short128 s23 = (short128) (ia2.v1 + ia2.v2) + (short128) (ia3.v1 + ia3.v2);
        const float128 g   = convert_short128_to_float128((short128) (s01 + s23), SW_LINEAR);
        const int5     oc  = { rb * 64, 0, 0, 0, 0 };
        v_f32_st_tnsr(oc, output,
                      v_f32_add_b(v_f32_add_b(g.v1, fdg),
                                  v_f32_add_b(fdg128.v1, fdg128.v2)));
    }
}
