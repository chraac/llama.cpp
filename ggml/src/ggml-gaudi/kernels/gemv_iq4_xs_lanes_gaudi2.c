// gemv_iq4_xs_lanes_gaudi2.c — GEMV, IQ4_XS weights, integer dot (K38).
//
// dst[row, c] = sum_k x_q[k, c] * d_x[k/32, c] * kvalues[q_w[row, k]] * d_w[row, k/32]
//
//   x_q : {K, n}        int8 quantized activation (symmetric, |q| <= 63)
//   x_d : {K/32, n}     f32 activation scale per 32-block, per column
//   w_q : {K/2, N}      packed 4-bit code-book indices, N-FASTEST and row-
//                       INTERLEAVED (byte-identical to the Q4_0/MXFP4 plane)
//   w_d : {N, K/32}     f32 weight scale per (row, 32-block) = d * (ls - 32)
//   lut : {256}         kvalues_iq4nl replicated 16x
//   out : {N, n}        f32
//
// IQ4_XS is MXFP4's machinery with a different table and a different scale:
//
//   * the packed plane is verbatim Q4_0's (low nibble = element k0+j, high =
//     k0+j+16) -- IQ4_XS's qs byte 16*ib + j holds exactly that pair, so the
//     repack only permutes rows;
//   * the values are ggml's kvalues_iq4nl, {-127 .. 113}: int8, so the whole
//     32-element block chains in the x2 MAC's int32 accumulator
//     (32 * 127 * 63 = 256032, no wrap) and the gather is the same
//     `v_i8_shuffle_b` LUT read -- a 256-byte replicated table, because the i8
//     SHUFFLE cannot reach across a 64-lane group (h18);
//   * w_d is f32 and SIGNED: `d * (ls - 32)` with a 6-bit ls, so a negative
//     scale is legal and must not be clamped. No min term -- the table is
//     asymmetric but there is no per-sub-block offset, so unlike Q4_K/Q5_K the
//     kernel needs no activation block sums and the post-MAC line is MXFP4's
//     one multiply.
//
// Everything else -- the 4-way row interleave (`v_i8_mac_x2_b`'s map), the one
// int32 widen per 32-block, the column axis, the descriptor-clipped tail -- is
// the MXFP4 kernel (gemv_mxfp4_lanes_gaudi2.c); this file is that body with the
// operand names re-commented for the new type, kept separate so the loader can
// resolve `ggml_gemv_iq4_xs_lanes` to its own ELF.

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor lut, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);    // padded rows (repack multiple of 256)
    const int B  = get_dim_size(w_d, 1);    // dim1 = 32-element scale blocks

    // kvalues_iq4nl, already replicated over all 256 bytes by the host
    const int5    zp    = {0, 0, 0, 0, 0};
    const char256 table = v_i8_ld_tnsr_b(zp, lut);

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * 256;

        for (int c = start[1]; c < end[1]; ++c)
        {
            float64 acc0 = 0.0f;  // rows row0 +   0 ..  63
            float64 acc1 = 0.0f;  // rows row0 +  64 .. 127
            float64 acc2 = 0.0f;  // rows row0 + 128 .. 191
            float64 acc3 = 0.0f;  // rows row0 + 192 .. 255

            for (int b = 0; b < B; ++b)
            {
                const int k0 = b * 32;
                const int m0 = b * 16;  // first packed byte of this 32-element block

                // per-row weight scale: f32, one 64-lane load per acc
                const int5    sd0 = {row0, b, 0, 0, 0};
                const int5    sd1 = {row0 + 64, b, 0, 0, 0};
                const int5    sd2 = {row0 + 128, b, 0, 0, 0};
                const int5    sd3 = {row0 + 192, b, 0, 0, 0};
                const float64 wl0 = v_f32_ld_tnsr_b(sd0, w_d);
                const float64 wl1 = v_f32_ld_tnsr_b(sd1, w_d);
                const float64 wh0 = v_f32_ld_tnsr_b(sd2, w_d);
                const float64 wh1 = v_f32_ld_tnsr_b(sd3, w_d);

                // fold this column's activation block scale in once
                const int5    xb = {b, c, 0, 0, 0};
                const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));

                int256 ia = {0, 0, 0, 0};

                // K2 (h4-notes §25.1): the 16 j iterations are written out, not
                // rolled -- rolled, tpc-clang overlaps nothing across iterations
                // and 8 of 22 words per j are latency fill.
#define IQ4_XS_J_STEP(jj)                                                     \
    {                                                                         \
        const int5     j_wp     = {(m0 + (jj)) * NP + row0, 0, 0, 0, 0};      \
        const uchar256 j_packed = v_u8_ld_tnsr_b(j_wp, w_q);                  \
        /* Direction byte = 0x80 | source index. The i8 SHUFFLE is           \
           group-relative (source = 64*(lane>>6) + (dir & 0x7f), h18), and    \
           the 16-entry table is replicated every 16 B, so every 64-lane      \
           group window holds a full copy. The high path needs no mask: the   \
           shift is `shr.u8`, so its result is 0..15. */                      \
        const uchar256 j_ilo = v_u8_or_b(v_u8_and_b(j_packed, 0x0F), 0x80);   \
        const uchar256 j_ihi = v_u8_or_b(v_u8_shr_b(j_packed, 4), 0x80);      \
        const char256 j_wlo = v_i8_shuffle_b(table, j_ilo, 0, (char256) 0);   \
        const char256 j_whi = v_i8_shuffle_b(table, j_ihi, 0, (char256) 0);   \
        const int5    j_xlo = {k0 + (jj), c, 0, 0, 0};                        \
        const int5    j_xhi = {k0 + (jj) + 16, c, 0, 0, 0};                   \
        const char256 j_xl  = v_i8_ld_g(gen_addr(j_xlo, x_q));                \
        const char256 j_xh  = v_i8_ld_g(gen_addr(j_xhi, x_q));                \
        ia = v_i8_mac_x2_b(j_xl, j_wlo, j_xh, j_whi, ia);                     \
    }
                IQ4_XS_J_STEP(0)  IQ4_XS_J_STEP(1)  IQ4_XS_J_STEP(2)  IQ4_XS_J_STEP(3)
                IQ4_XS_J_STEP(4)  IQ4_XS_J_STEP(5)  IQ4_XS_J_STEP(6)  IQ4_XS_J_STEP(7)
                IQ4_XS_J_STEP(8)  IQ4_XS_J_STEP(9)  IQ4_XS_J_STEP(10) IQ4_XS_J_STEP(11)
                IQ4_XS_J_STEP(12) IQ4_XS_J_STEP(13) IQ4_XS_J_STEP(14) IQ4_XS_J_STEP(15)
#undef IQ4_XS_J_STEP

                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);

                // row scale x activation scale, once per 32-element block
                acc0 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl0), xs, acc0);
                acc1 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl1), xs, acc1);
                acc2 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh0), xs, acc2);
                acc3 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh1), xs, acc3);
            }

            // K20 (gaudi-bringup pad_probe): the tensor unit clips stores to
            // the output descriptor's dims[0], which always carries the real N.
            const int5 o0 = {row0, c, 0, 0, 0};
            const int5 o1 = {row0 + 64, c, 0, 0, 0};
            const int5 o2 = {row0 + 128, c, 0, 0, 0};
            const int5 o3 = {row0 + 192, c, 0, 0, 0};

            v_f32_st_tnsr(o0, output, acc0);
            v_f32_st_tnsr(o1, output, acc1);
            v_f32_st_tnsr(o2, output, acc2);
            v_f32_st_tnsr(o3, output, acc3);
        }
    }

    sync_publish(word);  // S11: announce this partition
}
