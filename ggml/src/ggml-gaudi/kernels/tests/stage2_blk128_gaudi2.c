// stage2_blk128_gaudi2.c — h1032 stage 2: stage 1 plus the acc16 x2 MAC.
//
// Same loop, planes, dims, address pattern and load order as stage 1
// (stage1_blk128_gaudi2.c): per (512-row item, 32-k block b), eight cc chunks,
// four 256-B weight loads per cc at wc[0] + {0, 2048, 4096, 6144}, wc[0] += 256.
// The ONE compute added over stage 1 is the shipped body's int16 x2 MAC.
//
// It mirrors gemv_q4_0_blk128shuf_gaudi2.c's BLK128_C exactly (lines 143-158):
// FOUR int accumulator chains, one short256 per row block (bi), and per cc the
// four v_i8_mac_x2_zp_acc16_b calls with the body's -8 zero-point fold. The
// four converted weight chunks feed them one per bi (u0..u3).
//
// The activation operand does NOT touch memory at this stage: it is built in
// registers as two constant char256 (LO, HI). That keeps stage 2's addition
// exactly the MAC (stage 3 introduces the shuffle and the real activation
// plane). The accumulators are folded v1+v2 and reduced to one float64 per
// work item at the end, so neither the MACs nor the loads can be eliminated.
//
// VRF budget: stage 1 is 39/40. If the MAC spills past 40 / 0 VLM the build's
// spill gate fails and the VRF/VLM figure IS the result -- the budget is not
// relaxed (kernels/spill_budgets.cmake stays untouched).

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int B = get_dim_size(w_d, 1);   // 32-element scale blocks (nb = k/32)

    // register-built activation operands (no memory stream at this stage)
    const char256 LO = (char256) 0x10;
    const char256 HI = (char256) 0x20;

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
                const int wb = wbase + b * 8192;

                int5 wc = { wb, 0, 0, 0, 0 };

                // per cc: four 256-B loads + four converts + four zp MACs, one
                // MAC per row block, exactly as the body's BLK128_C.
#define STAGE2_CC()                                                                          \
    {                                                                                        \
        const int5 ix0 = { wc[0],        0, 0, 0, 0 };                                       \
        const int5 ix1 = { wc[0] + 2048, 0, 0, 0, 0 };                                       \
        const int5 ix2 = { wc[0] + 4096, 0, 0, 0, 0 };                                       \
        const int5 ix3 = { wc[0] + 6144, 0, 0, 0, 0 };                                       \
        wc[0] += 256;                                                                         \
        const uchar512 u0 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix0, w_q), 0, (uchar512) {0}, 1, 0); \
        const uchar512 u1 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix1, w_q), 0, (uchar512) {0}, 1, 0); \
        const uchar512 u2 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix2, w_q), 0, (uchar512) {0}, 1, 0); \
        const uchar512 u3 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix3, w_q), 0, (uchar512) {0}, 1, 0); \
        ia0 = v_i8_mac_x2_zp_acc16_b(LO, (char256) u0.v1, HI, (char256) u0.v2, -8, ia0);    \
        ia1 = v_i8_mac_x2_zp_acc16_b(LO, (char256) u1.v1, HI, (char256) u1.v2, -8, ia1);    \
        ia2 = v_i8_mac_x2_zp_acc16_b(LO, (char256) u2.v1, HI, (char256) u2.v2, -8, ia2);    \
        ia3 = v_i8_mac_x2_zp_acc16_b(LO, (char256) u3.v1, HI, (char256) u3.v2, -8, ia3);    \
    }
                STAGE2_CC()
                STAGE2_CC()
                STAGE2_CC()
                STAGE2_CC()
                STAGE2_CC()
                STAGE2_CC()
                STAGE2_CC()
                STAGE2_CC()
#undef STAGE2_CC
            }
        }

        // fold the four chains (v1 + v2 each), sum, and store one float64 per
        // work item so nothing above is dead
        const short128 s01 = (short128) (ia0.v1 + ia0.v2) + (short128) (ia1.v1 + ia1.v2);
        const short128 s23 = (short128) (ia2.v1 + ia2.v2) + (short128) (ia3.v1 + ia3.v2);
        const float128 g   = convert_short128_to_float128((short128) (s01 + s23), SW_LINEAR);
        const int5     oc  = { rb * 64, 0, 0, 0, 0 };
        v_f32_st_tnsr(oc, output, g.v1);
    }
}
