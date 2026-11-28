// stage9_blk128_gaudi2.c — h1033 stage 7a: stage 6 plus the f16->f32 convert.
//
// The h1033 CORRECTION found that stage 7's -35.9 % bundles THREE operations:
// (a) the f16->f32 de-interleave (convert_half128_to_float128: unpack.i16 +
// mov_dg), (b) v_f32_mul_x2_b, and (c) v_f32_mac_x2_b. Stage 5/6 digested the
// w_d load with `as_short128` (a raw bit reinterpret, NO convert), so the
// convert had never been priced alone. This ELF is that arm.
//
// stage6_blk128_gaudi2.c verbatim (the four int chains with the weight MACs,
// the per-block v1+v2 fold + convert_short128_to_float128 digest, the four w_d
// f16 scale loads per block) plus ONE addition per row sub-block: the SAME w_d
// load is ALSO run through convert_half128_to_float128(., SW_LINEAR) and
// consumed into a float128 digest with a single v_f32_add_b per call. Nothing
// else changes: no v_f32_mul_x2_b, no v_f32_mac_x2_b, no x_d, no store change
// (still one float64 per work item at {rb*64}).
//
// The load is issued ONCE and shared by both digests, so the w_d read traffic
// is exactly stage 6's -- the 6->9 delta is the convert (+ its one-add
// consumer) and only that. To keep BOTH halves of each convert live (so the
// de-interleave is not half-eliminated), the digest is a float128 and the
// single add consumes the whole float128.
//
// Stage number 8 is reserved for h1054's shape-exact twin; this arm is stage 9.
//
// VRF budget: stage 6 is 32/40, 0 VLM. Stage 9 adds a float128 digest + the
// convert temp; if it spills past 40 / 0 VLM the build gate fails and the
// VRF/VLM figure IS the result -- the budget is not relaxed.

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
        // stage-9 addition: the float128 digest of the CONVERTED w_d loads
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

#define STAGE9_BLK(XV, DLO, DHI)                                                             \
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
                    STAGE9_BLK(xv0, ia_lo, ia_hi)
                    STAGE9_BLK(xv0, ib_lo_, ib_hi_)
                    STAGE9_BLK(xv1, ia_lo, ia_hi)
                    STAGE9_BLK(xv1, ib_lo_, ib_hi_)
#undef STAGE9_BLK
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
                // digest (stage 6) AND -- stage-9 addition -- the f16->f32
                // convert, digested with a single float128 add.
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
                // stage-9: the convert alone. v_f32_add_b is float64-only
                // (float128 is a struct of two float64), so the float128 digest
                // is updated on BOTH halves per call -- one add per half, still
                // no v_f32_mul_x2_b / no v_f32_mac_x2_b. This keeps the WHOLE
                // de-interleave live, which is what prices the convert.
                const float128 c0 = convert_half128_to_float128(w0, SW_LINEAR);
                const float128 c1 = convert_half128_to_float128(w1, SW_LINEAR);
                const float128 c2 = convert_half128_to_float128(w2, SW_LINEAR);
                const float128 c3 = convert_half128_to_float128(w3, SW_LINEAR);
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
