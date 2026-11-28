// gemv_q4_0_blk128look_gaudi2.c -- h1066: the shipped blk128 decode body with
// its per-group weight loads issued ONE GROUP EARLIER (a wider load-use
// distance), and NOTHING ELSE changed.
//
// This is a copy of the shipped body (gemv_q4_0_blk128shuf_gaudi2.c) with the
// loads reordered only. The shipped chain per 4-chunk group is
//
//     issue 4 weight loads -> convert them -> MAC them -> next 4
//
// so only those 4 weight loads are ever outstanding. Here the NEXT group's four
// raw v_i8_ld_tnsr_b are issued BEFORE the current group's converts and MACs:
// the same 32 loads per block (16 per c0 group), the same 16 u4 converts and
// 16 acc16 MACs, the same two activation loads -- only the load ISSUE order
// moves. No prefetch intrinsic (K27: +74 %), no extra movs, no extra loads.
//
// The pipeline is one group deep. Per c0 group: preload group 0 at the top,
// then call0 prefetches group 1, call1 group 2, call2 group 3; call3 consumes
// group 3 with no prefetch (so no read past the block's 8 KiB plane). The four
// weight loads per call are the four bi row-blocks of one 256-B chunk column,
// exactly the shipped BLK128_C form; only their destination (the NEXT group's
// raw registers) differs from the group the same call converts.
//
// Arithmetic is untouched: the converts and MACs run in the same order on the
// same bytes, so the rung's expectation is BITWISE EQUAL to the shipped body.
//
// Loaded by name from the stage_probe rung (GAUDI_STAGE_BODY=look); no sim
// test, no glue blob -- own ELF so the shipped body's schedule is untouched
// (a runtime branch would re-emit it). Depth variants (4 -> 2 -> 1 extra loads)
// are built by editing this file; never step up.

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int B  = get_dim_size(w_d, 1);    // dim1 = 32-element scale blocks

    // Same real index vectors as the shipped body (see its prologue for the
    // full derivation of the l&1 parity and the 0x80 gather base).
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
                const int xpb = b * 1024;

                int5 wc = {wb, 0, 0, 0, 0};
                int5 xc = {xpb, 0, 0, 0, 0};

                // Issue the four bi row-block loads of one 256-B chunk column
                // at the CURRENT cursor, then advance the cursor to the next
                // group. The raw i8 is kept (converted later, one call behind).
                #define BLK128_PRE(N0, N1, N2, N3)                                        \
    {                                                                             \
        const int5 jx0 = {wc[0],        0, 0, 0, 0};                              \
        const int5 jx1 = {wc[0] + 2048, 0, 0, 0, 0};                              \
        const int5 jx2 = {wc[0] + 4096, 0, 0, 0, 0};                              \
        const int5 jx3 = {wc[0] + 6144, 0, 0, 0, 0};                              \
        wc[0] += 256;                                                             \
        N0 = v_i8_ld_tnsr_b(jx0, w_q);                                           \
        N1 = v_i8_ld_tnsr_b(jx1, w_q);                                           \
        N2 = v_i8_ld_tnsr_b(jx2, w_q);                                           \
        N3 = v_i8_ld_tnsr_b(jx3, w_q);                                           \
    }

                // Convert + MAC the ALREADY-LOADED raw group (R0..R3) -- exactly
                // the shipped BLK128_C body minus its four loads.
                #define BLK128_CM(LO, HI, R0, R1, R2, R3)                                 \
    {                                                                             \
        const uchar512 u0 = v_convert_u4_to_u8_all_b((uchar256) (R0), 0, (uchar512) {0}, 1, 0); \
        const uchar512 u1 = v_convert_u4_to_u8_all_b((uchar256) (R1), 0, (uchar512) {0}, 1, 0); \
        const uchar512 u2 = v_convert_u4_to_u8_all_b((uchar256) (R2), 0, (uchar512) {0}, 1, 0); \
        const uchar512 u3 = v_convert_u4_to_u8_all_b((uchar256) (R3), 0, (uchar512) {0}, 1, 0); \
        ia0 = v_i8_mac_x2_zp_acc16_b(LO, (char256) u0.v1, HI, (char256) u0.v2, -8, ia0); \
        ia1 = v_i8_mac_x2_zp_acc16_b(LO, (char256) u1.v1, HI, (char256) u1.v2, -8, ia1); \
        ia2 = v_i8_mac_x2_zp_acc16_b(LO, (char256) u2.v1, HI, (char256) u2.v2, -8, ia2); \
        ia3 = v_i8_mac_x2_zp_acc16_b(LO, (char256) u3.v1, HI, (char256) u3.v2, -8, ia3); \
    }

                #pragma unroll 1
                for (int c0 = 0; c0 < 2; ++c0)
                {
                    const char256 xv0 = v_i8_ld_tnsr_b(xc, x_q); xc[0] += 256;
                    const char256 xv1 = v_i8_ld_tnsr_b(xc, x_q); xc[0] += 256;

                    // one group of raw weight loads per call; a is the group
                    // the previous loop iteration (or this top) prefetched.
                    char256 a0, a1, a2, a3;
                    char256 b0, b1, b2, b3;
                    char256 c0r, c1r, c2r, c3r;
                    char256 d0, d1, d2, d3;

                    // group 2*c0: preload before the first convert so its
                    // consumer (call0) sees it after call0's own prefetch of
                    // group 2*c0+1 has already been issued.
                    BLK128_PRE(a0, a1, a2, a3);

                    const uchar256 ib_lo_ = v_u8_or_b(ia_lo, 0x04);
                    const uchar256 ib_hi_ = v_u8_or_b(ia_hi, 0x04);
                    {
                        // prefetch the NEXT group BEFORE converting this one
                        BLK128_PRE(b0, b1, b2, b3);
                        const char256 lo = v_i8_shuffle_b(xv0, ia_lo, 0, (char256) 0);
                        const char256 hi = v_i8_shuffle_b(xv0, ia_hi, 0, (char256) 0);
                        BLK128_CM(lo, hi, a0, a1, a2, a3)
                    }
                    {
                        BLK128_PRE(c0r, c1r, c2r, c3r);
                        const char256 lo = v_i8_shuffle_b(xv0, ib_lo_, 0, (char256) 0);
                        const char256 hi = v_i8_shuffle_b(xv0, ib_hi_, 0, (char256) 0);
                        BLK128_CM(lo, hi, b0, b1, b2, b3)
                    }
                    {
                        BLK128_PRE(d0, d1, d2, d3);
                        const char256 lo = v_i8_shuffle_b(xv1, ia_lo, 0, (char256) 0);
                        const char256 hi = v_i8_shuffle_b(xv1, ia_hi, 0, (char256) 0);
                        BLK128_CM(lo, hi, c0r, c1r, c2r, c3r)
                    }
                    {
                        // last group: consumed, no prefetch (no read past 8 KiB)
                        const char256 lo = v_i8_shuffle_b(xv1, ib_lo_, 0, (char256) 0);
                        const char256 hi = v_i8_shuffle_b(xv1, ib_hi_, 0, (char256) 0);
                        BLK128_CM(lo, hi, d0, d1, d2, d3)
                    }
                }
                #undef BLK128_PRE
                #undef BLK128_CM

                // scales read AFTER the c0 loop: kept live across it they cost
                // 9 VRF and the shipped body's first draft spilled 2816 B VLM.
                const int5    xb_ = {b, c, 0, 0, 0};
                const float64 xs = v_f32_ld_g(gen_addr(xb_, x_d));

                const float128 f0 = convert_short128_to_float128((short128) (ia0.v1 + ia0.v2), SW_LINEAR);
                const float128 f1 = convert_short128_to_float128((short128) (ia1.v1 + ia1.v2), SW_LINEAR);
                const float128 f2 = convert_short128_to_float128((short128) (ia2.v1 + ia2.v2), SW_LINEAR);
                const float128 f3 = convert_short128_to_float128((short128) (ia3.v1 + ia3.v2), SW_LINEAR);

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
