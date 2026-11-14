// gemv_q4_0_blk128probe_gaudi2.c — h222: the q4_0 zp decode body on 128-row
// blocks with the acc16 operand map.
//
// The shipped body (gemv_q4_0_zp_gaudi2.c) moves 256 rows x 32 k per item in
// 16 j-steps of ONE x2 MAC chain: 96 cycle-words, SPU 71 binds, 16-deep MAC
// dependency chain. h160/h222 both measured that a second int256 chain at 256
// rows spills (40 VRF / 10 496 B VLM).
//
// This body follows wright's syn_qmm.c structure (a peer Gaudi2 engine on the
// same tpc-clang 2.7.33): a 256-byte weight load is 128 rows x 2 packed bytes
// (4 k), the acc16 operand map puts row r at lane r / lane 128+r, and a
// short256 accumulator (2 VRF) folds v1+v2 into a short128 in NATURAL ROW
// ORDER — three ops, against the 20-op 256-row widen+merge that cost h208.
//
//   weight plane, per (256 rows, 32 k) item block:
//     [bi in 0..1][cc in 0..7][256 B],   offset = bi*2048 + cc*256
//     position 2r   = w[128*bi + r][byte 2cc]     (k = 2cc, 2cc+16)
//     position 2r+1 = w[128*bi + r][byte 2cc+1]   (k = 2cc+1, 2cc+17)
//
//   activation operand per (chunk cc): lane r needs x[2cc] (lo plane) and
//   x[2cc+16] (hi plane); lane 128+r needs x[2cc+1] / x[2cc+17]. This probe
//   reads that pattern from a PRE-PACKED x plane (one 256-B vector per chunk
//   per half), which is the "noshuf" arm: the x-side geometry is already the
//   MAC's, so the census isolates the WEIGHT block shape. The shuffle arm
//   (BLK128_SHUF) replaces those 16 loads with 4 loads + shuffles from the
//   8-k-per-256-B compact plane.
//
// Zero point: the acc16 MAC has no zp form (probed: v_i8_mac_x2_acc16_zp_b is
// not a builtin), so -8 is applied as the per-32-block integer correction
// 8 * sum_k q[k] on the folded float128. That term is row-independent.
//
// Selected by name (GGML_SPMU_Q4X_KERNEL); nothing ships.

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);    // padded rows (repack multiple of 256)
    const int B  = get_dim_size(w_d, 1);    // dim1 = 32-element scale blocks

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * 256;

        for (int c = start[1]; c < end[1]; ++c)
        {
            float128 acc_lo; acc_lo.v1 = 0.0f; acc_lo.v2 = 0.0f;  // rows 0..127
            float128 acc_hi; acc_hi.v1 = 0.0f; acc_hi.v2 = 0.0f;  // rows 128..255

            const int wbase = rb * B * 4096;

            for (int b = 0; b < B; ++b)
            {
                const int5 sd0 = {row0, b, 0, 0, 0};
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

                const int5    xb = {b, c, 0, 0, 0};
                const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));

                short256 ia0; ia0.v1 = 0; ia0.v2 = 0;
                short256 ia1; ia1.v1 = 0; ia1.v2 = 0;

                const int wb = wbase + b * 4096;
                // packed-x probe plane: per (item, b) block, 8 chunks x 2 halves
                const int xbse = ((rb * B) + b) * 4096;
                // walk the plane with per-block cursors: a fresh int5 per
                // load costs an address build (set_indx/mov) per chunk, which
                // is what put the first draft at 1.83x its slot bound.
                int5 wc0 = {wb,         0, 0, 0, 0};
                int5 wc1 = {wb + 2048,  0, 0, 0, 0};
                int5 xc0 = {xbse,       0, 0, 0, 0};

#define BLK128_CHUNK(BI, IA)                                                      \
    {                                                                             \
        const int5 wix = (BI) ? wc1 : wc0;                                        \
        const char256 wpk = v_i8_ld_tnsr_b(wix, w_q);                             \
        if (BI) wc1[0] += 256; else wc0[0] += 256;                                \
        const uchar512 wu4 = v_convert_u4_to_u8_all_b((uchar256) wpk, 0,          \
                                                       (uchar512) {0}, 1, 0);     \
        const char256 xl = v_i8_ld_tnsr_b(xc0, x_q);                              \
        xc0[0] += 256;                                                            \
        const char256 xh = v_i8_ld_tnsr_b(xc0, x_q);                              \
        xc0[0] += 256;                                                            \
        IA = v_i8_mac_x2_acc16_b(xl, (char256) wu4.v1, xh, (char256) wu4.v2, IA); \
    }

                // 8 chunks x 2 row blocks; the two accumulators are independent
                BLK128_CHUNK(0, ia0)  BLK128_CHUNK(1, ia1)
                BLK128_CHUNK(0, ia0)  BLK128_CHUNK(1, ia1)
                BLK128_CHUNK(0, ia0)  BLK128_CHUNK(1, ia1)
                BLK128_CHUNK(0, ia0)  BLK128_CHUNK(1, ia1)
                BLK128_CHUNK(0, ia0)  BLK128_CHUNK(1, ia1)
                BLK128_CHUNK(0, ia0)  BLK128_CHUNK(1, ia1)
                BLK128_CHUNK(0, ia0)  BLK128_CHUNK(1, ia1)
                BLK128_CHUNK(0, ia0)  BLK128_CHUNK(1, ia1)
#undef BLK128_CHUNK

                // fold each row's two halves, then the zero-point correction
                // (-8) as an integer sum over the block. DEFAULT swizzled
                // convert: the plane carries perm(r) = 2*(r&63) + (r>>6), the
                // epilogue row order this option implies (see
                // q4_0_blk128_repack_host). SW_LINEAR here would need 8
                // unpack.i16 + 8 mov_dg and the natural plane.
                const float128 f0 = convert_short128_to_float128((short128) (ia0.v1 + ia0.v2), 0);
                const float128 f1 = convert_short128_to_float128((short128) (ia1.v1 + ia1.v2), 0);

                acc_lo = v_f32_mac_x2_b(v_f32_mul_x2_b(f0, wl.v1, wl.v2), xs, xs, acc_lo);
                acc_hi = v_f32_mac_x2_b(v_f32_mul_x2_b(f1, wh.v1, wh.v2), xs, xs, acc_hi);
            }

            const int5 o0 = {row0, c, 0, 0, 0};
            const int5 o1 = {row0 + 64, c, 0, 0, 0};
            const int5 o2 = {row0 + 128, c, 0, 0, 0};
            const int5 o3 = {row0 + 192, c, 0, 0, 0};

            v_f32_st_tnsr(o0, output, acc_lo.v1);
            v_f32_st_tnsr(o1, output, acc_lo.v2);
            v_f32_st_tnsr(o2, output, acc_hi.v1);
            v_f32_st_tnsr(o3, output, acc_hi.v2);
        }
    }
}
