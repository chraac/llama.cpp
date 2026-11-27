// stage1_blk128_gaudi2.c — h1032 stage 1: stage 0 plus the nibble unpack.
//
// IDENTICAL to stage0_blk128_gaudi2.c below the STAGE1_CC macro: same planes,
// same dims, same index space, same eight per-cc accumulators, same load order.
// The ONE added operation is v_convert_u4_to_u8_all_b on every 256-B weight
// load, exactly as the shipped body's BLK128_C issues it (four converts per
// chunk). The converted 512-lane value is folded back to 256 lanes for the add
// (u.v1 + u.v2); that fold is the only way to consume a uchar512 with v_i8_add
// and is not extra work relative to stage 0 (the body consumes both halves in
// its MAC).
//
// So the delta between the two ELFs is the nibble unpack and nothing else. If
// stage 1 loses >= 15 % of stage 0's floor-subtracted weight rate, the unpack
// is the blk128 body's limiter (h1032 item 1).

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int B = get_dim_size(w_d, 1);   // 32-element scale blocks (nb = k/32)

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int wbase = rb * B * 8192;

        char256 a0 = (char256) 0;
        char256 a1 = (char256) 0;
        char256 a2 = (char256) 0;
        char256 a3 = (char256) 0;
        char256 a4 = (char256) 0;
        char256 a5 = (char256) 0;
        char256 a6 = (char256) 0;
        char256 a7 = (char256) 0;

        for (int c = start[1]; c < end[1]; ++c)
        {
            (void) c;
            for (int b = 0; b < B; ++b)
            {
                const int wb = wbase + b * 8192;

                int5 wc = { wb, 0, 0, 0, 0 };

#define STAGE1_CC(ACC)                                                                          \
    {                                                                                           \
        const int5 ix0 = { wc[0],        0, 0, 0, 0 };                                          \
        const int5 ix1 = { wc[0] + 2048, 0, 0, 0, 0 };                                          \
        const int5 ix2 = { wc[0] + 4096, 0, 0, 0, 0 };                                          \
        const int5 ix3 = { wc[0] + 6144, 0, 0, 0, 0 };                                          \
        wc[0] += 256;                                                                            \
        const uchar512 u0 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix0, w_q), 0, (uchar512) {0}, 1, 0); \
        const uchar512 u1 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix1, w_q), 0, (uchar512) {0}, 1, 0); \
        const uchar512 u2 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix2, w_q), 0, (uchar512) {0}, 1, 0); \
        const uchar512 u3 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix3, w_q), 0, (uchar512) {0}, 1, 0); \
        const char256 l0 = v_i8_add_b((char256) u0.v1, (char256) u0.v2);                         \
        const char256 l1 = v_i8_add_b((char256) u1.v1, (char256) u1.v2);                         \
        const char256 l2 = v_i8_add_b((char256) u2.v1, (char256) u2.v2);                         \
        const char256 l3 = v_i8_add_b((char256) u3.v1, (char256) u3.v2);                         \
        ACC = v_i8_add_b(ACC,                                                                    \
                         v_i8_add_b(v_i8_add_b(l0, l1), v_i8_add_b(l2, l3)));                    \
    }
                STAGE1_CC(a0)
                STAGE1_CC(a1)
                STAGE1_CC(a2)
                STAGE1_CC(a3)
                STAGE1_CC(a4)
                STAGE1_CC(a5)
                STAGE1_CC(a6)
                STAGE1_CC(a7)
#undef STAGE1_CC
            }
        }

        const char256 s = v_i8_add_b(
            v_i8_add_b(v_i8_add_b(a0, a1), v_i8_add_b(a2, a3)),
            v_i8_add_b(v_i8_add_b(a4, a5), v_i8_add_b(a6, a7)));
        const int5 oc = { rb * 256, 0, 0, 0, 0 };
        v_i8_st_tnsr(oc, output, s);
    }
}
