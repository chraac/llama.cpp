// stage3_blk128_gaudi2.c — h1032 stage 3: stage 2 plus the real activation
// plane and the two v_i8_shuffle_b per cc.
//
// Same loop, planes, dims, weight address pattern, load order and 32 MACs per
// 32-k block as stage 2. The additions are the body's own:
//   * the packed activation plane (x_q_blk): per 32-k block 4 x 256 B, byte l
//     of vector j = x_q[8j + (l & 7)] (each k replicated 32x). Per block the
//     body reads FOUR 256-B vectors {xv0, xv1} per c0 group (4 KiB? no: 1024 B
//     per block), exactly gemv_q4_0_blk128shuf_gaudi2.c:137-138;
//   * the dir vectors and the two v_i8_shuffle_b per cc, exactly :97-100 and
//     :159-180 (d0_lo = qoff|0x80, d0_hi = |0x81, d1 = d0|0x04; LO/HI are the
//     shuffled vectors, fed to the MAC in place of stage 2's register-constant).
//
// The MACs are the body's: four per cc into four short256 chains, operands
// (LO, u.v1, HI, u.v2), zp -8 (gemv_q4_0_blk128shuf_gaudi2.c:154-157).
//
// Weight traffic is unchanged (32 x 256 B per block); the activation adds
// items*nb*1024 B = w_q/8 = +12.5 % of reads (the rung reports it separately
// and keeps the fit weight-only so the stages stay comparable).
//
// VRF budget: the shipped body is 39 VRF / 0 VLM. Stage 3 is that body minus
// the f32 scale epilogue; if it spills past 40 / 0 VLM the build gate fails and
// the VRF/VLM figure IS the result -- the budget is not relaxed.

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
#define STAGE3_BLK(XV, DLO, DHI)                                                            \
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
                    STAGE3_BLK(xv0, ia_lo, ia_hi)
                    STAGE3_BLK(xv0, ib_lo_, ib_hi_)
                    STAGE3_BLK(xv1, ia_lo, ia_hi)
                    STAGE3_BLK(xv1, ib_lo_, ib_hi_)
#undef STAGE3_BLK
                }
            }
        }

        // fold the four chains (v1 + v2 each), sum, store one float64 per work
        // item so nothing above is dead
        const short128 s01 = (short128) (ia0.v1 + ia0.v2) + (short128) (ia1.v1 + ia1.v2);
        const short128 s23 = (short128) (ia2.v1 + ia2.v2) + (short128) (ia3.v1 + ia3.v2);
        const float128 g   = convert_short128_to_float128((short128) (s01 + s23), SW_LINEAR);
        const int5     oc  = { rb * 64, 0, 0, 0, 0 };
        v_f32_st_tnsr(oc, output, g.v1);
    }
}
