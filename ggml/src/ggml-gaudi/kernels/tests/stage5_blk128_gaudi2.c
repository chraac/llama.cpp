// stage5_blk128_gaudi2.c — h1033 stage 5: stage 3 plus the w_d scale plane.
//
// This is stage3_blk128_gaudi2.c verbatim (same loop, planes, dims, weight
// address pattern, activation plane, shuffle and the four int accumulator
// chains that persist across blocks) plus ONE addition: the body's four w_d
// f16 scale loads per 32-k block, at {row0 + 0/128/256/384, b}
// (gemv_q4_0_blk128shuf_gaudi2.c:203-213, the second plane), each consumed as
// an INTEGER ADD of the loaded bits into the matching int chain's low half.
//
// NO fold (v1+v2), NO convert_short128_to_float128, NO scale multiply, NO
// x_d activation scale, no f32 store. The goal is to price the w_d plane's
// ACCESS PATTERN alone: 1 KiB contiguous per (item, block) at the body's
// address (a w_pad*2-byte jump between consecutive b), on top of stage 3's
// weight + activation streams.
//
// The digest deliberately lands in ia0.v1..ia3.v1 (which already feed the
// final per-item store) so the scale loads cannot be dead-code-eliminated.
// The four int chains persist across c and b and are folded once per item,
// exactly as stage 3 -- so this is stage 3's liveness with the w_d loads added.
//
// VRF budget: stage 3 is well under the default 40 / 0 VLM. The four loads are
// consumed immediately into existing registers (as_short128 = __builtin_astype
// is a bitcast, the add is one v_i16 add); if it spills the build gate fails
// and the VRF/VLM figure IS the result -- the budget is not relaxed.

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int B = get_dim_size(w_d, 1);   // 32-element scale blocks (nb = k/32)

    // the body's dir vectors (real indices): the i8 shuffle gather is
    // group-relative, so the low dir bits are the k offset inside the 8-k
    // vector and the offset keys on the LANE PARITY l&1 (:97-100).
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

                    // one chunk: two shuffles, then four loads + converts + MACs
                    // (one per row block), the body's BLK128_C.
#define STAGE5_BLK(XV, DLO, DHI)                                                            \
    {                                                                                        \
        const char256 lo = v_i8_shuffle_b((XV), (DLO), 0, (char256) 0);                       \
        const char256 hi = v_i8_shuffle_b((XV), (DHI), 0, (char256) 0);                       \
        const int5 ix0 = { wc[0],        0, 0, 0, 0 };                                        \
        const int5 ix1 = { wc[0] + 2048, 0, 0, 0, 0 };                                        \
        const int5 ix2 = { wc[0] + 4096, 0, 0, 0, 0 };                                        \
        const int5 ix3 = { wc[0] + 6144, 0, 0, 0, 0 };                                        \
        wc[0] += 256;                                                                          \
        const uchar512 u0 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix0, w_q), 0, (uchar512) {0}, 1, 0); \
        const uchar512 u1 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix1, w_q), 0, (uchar512) {0}, 1, 0); \
        const uchar512 u2 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix2, w_q), 0, (uchar512) {0}, 1, 0); \
        const uchar512 u3 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix3, w_q), 0, (uchar512) {0}, 1, 0); \
        ia0 = v_i8_mac_x2_zp_acc16_b(lo, (char256) u0.v1, hi, (char256) u0.v2, -8, ia0);      \
        ia1 = v_i8_mac_x2_zp_acc16_b(lo, (char256) u1.v1, hi, (char256) u1.v2, -8, ia1);      \
        ia2 = v_i8_mac_x2_zp_acc16_b(lo, (char256) u2.v1, hi, (char256) u2.v2, -8, ia2);      \
        ia3 = v_i8_mac_x2_zp_acc16_b(lo, (char256) u3.v1, hi, (char256) u3.v2, -8, ia3);      \
    }
                    // the b-pair dir is the a-pair |0x04, built per c0 group and
                    // consumed immediately (holding all four spills VLM; :159)
                    const uchar256 ib_lo_ = v_u8_or_b(ia_lo, 0x04);
                    const uchar256 ib_hi_ = v_u8_or_b(ia_hi, 0x04);
                    STAGE5_BLK(xv0, ia_lo, ia_hi)
                    STAGE5_BLK(xv0, ib_lo_, ib_hi_)
                    STAGE5_BLK(xv1, ia_lo, ia_hi)
                    STAGE5_BLK(xv1, ib_lo_, ib_hi_)
#undef STAGE5_BLK
                }

                // ---- stage-5 addition: the four w_d f16 scale loads per block
                // (the body's second plane, :203-213), consumed as an integer
                // add of the loaded bits into the matching int chain. This is
                // the second plane's access pattern ONLY: no fold, no convert,
                // no scale multiply.
                const int5 sd0 = { row0,       b, 0, 0, 0 };
                const int5 sd1 = { row0 + 128, b, 0, 0, 0 };
                const int5 sd2 = { row0 + 256, b, 0, 0, 0 };
                const int5 sd3 = { row0 + 384, b, 0, 0, 0 };
                ia0.v1 = ia0.v1 + as_short128(v_f16_ld_tnsr_b(sd0, w_d));
                ia1.v1 = ia1.v1 + as_short128(v_f16_ld_tnsr_b(sd1, w_d));
                ia2.v1 = ia2.v1 + as_short128(v_f16_ld_tnsr_b(sd2, w_d));
                ia3.v1 = ia3.v1 + as_short128(v_f16_ld_tnsr_b(sd3, w_d));
            }
        }

        // fold the four chains (v1 + v2 each), sum, store one float64 per work
        // item so nothing above is dead (stage 3's ending verbatim)
        const short128 s01 = (short128) (ia0.v1 + ia0.v2) + (short128) (ia1.v1 + ia1.v2);
        const short128 s23 = (short128) (ia2.v1 + ia2.v2) + (short128) (ia3.v1 + ia3.v2);
        const float128 g   = convert_short128_to_float128((short128) (s01 + s23), SW_LINEAR);
        const int5     oc  = { rb * 64, 0, 0, 0, 0 };
        v_f32_st_tnsr(oc, output, g.v1);
    }
}
