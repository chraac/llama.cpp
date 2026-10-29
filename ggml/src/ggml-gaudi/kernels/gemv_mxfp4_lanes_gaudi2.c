// gemv_mxfp4_lanes_gaudi2.c — GEMV, MXFP4 weights, integer dot (K19).
//
// dst[row, c] = sum_k x_q[k, c] * d_x[k/32, c] * kvalues[q_w[row, k]] * d_w[row, k/32]
//
//   x_q : {K, n}        int8 quantized activation (symmetric, |q| <= 63)
//   x_d : {K/32, n}     f32 activation scale per 32-block, per column
//   w_q : {K/2, N}      packed E2M1 nibbles, N-FASTEST and row-INTERLEAVED
//   w_d : {N, K/32}     f32 weight scale per (row, 32-block) = 2^(e-128)
//   lut : {256}         E2M1 doubled {0,1,2,3,4,6,8,12,0,-1,...,-12} x16
//   out : {N, n}        f32
//
// MXFP4 is Q4_0's plumbing with a different value decode:
//   * the packed plane is byte-identical to Q4_0's (low nibble = element k0+j,
//     high = k0+j+16, verbatim from ggml's block_mxfp4.qs);
//   * ggml's kvalues_fp4 is E2M1 *doubled*, i.e. the integers {-12..12}, and
//     the block scale is 2^(e-128) — so a whole 32-element block chains in the
//     x2 MAC's int32 accumulator (32 * 12 * 63 = 24192, no int16 lane to
//     overflow), and the int8 MAC serves the format unchanged;
//   * the nibble->value map is not affine (0,1,2,3,4,6,8,12), so it is a
//     16-entry gather: `v_i8_shuffle_b` with the table replicated 16x over its
//     256-byte source reads one entry per lane in ONE instruction (measured
//     `.tpcasm`: `shuffle.i8 V1, V3, V2`), where Q4_0 spends and/shr/and/sub.
//   * w_d is f32: 2^(e-128) can leave fp16's range, and the kernel then skips
//     the f16->f32 convert per block that Q4_0 pays.
//
// Everything else — the 4-way row interleave (`v_i8_mac_x2_b`'s map), the one
// int32 widen per 32-block, the tail predicate, the column axis — is the Q4_0
// kernel (see gemv_q4_0_lanes_gaudi2.c and h4-oracle-notes §14/§16/§21).

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor lut, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);    // padded rows (repack multiple of 256)
    const int N  = get_dim_size(output, 0); // real rows to write
    const int B  = get_dim_size(w_d, 1);    // dim1 = 32-element scale blocks

    // E2M1 decode table, already replicated over all 256 bytes by the host
    const int5    zp    = {0, 0, 0, 0, 0};
    const char256 table = v_i8_ld_tnsr_b(zp, lut);

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * 256;

        // Remaining real rows in this block (constant over columns).
        const int left0 = N - row0;
        const int left1 = left0 - 64;
        const int left2 = left1 - 64;
        const int left3 = left2 - 64;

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
                // rolled — rolled, tpc-clang overlaps nothing across iterations
                // and 8 of 22 words per j are latency fill. Same change as the
                // Q4_0 kernel (358.7 -> 265.5 us at m=4096/n=1/k=14336);
                // `#pragma unroll` is not enough (tpc-clang caps at 8 and that
                // form is slower), so the sequence is explicit and the macro
                // only keeps it readable.
#define MXFP4_J_STEP(jj)                                                      \
    {                                                                         \
        /* flat 1-D byte address: m*NP + row0, one byte per row */            \
        const int5     j_wp     = {(m0 + (jj)) * NP + row0, 0, 0, 0, 0};      \
        const uchar256 j_packed = v_u8_ld_tnsr_b(j_wp, w_q);                  \
        /* Direction byte = 0x80 | source index (1Cat's `broadcast_lane_zero` \
           is literally 0x80): bit 7 selects "absolute gather" mode, the low  \
           bits the source byte. Without the flag the index is relative to    \
           the lane's own group and the gather silently reads the wrong       \
           entries. The high path needs no mask: the shift is `shr.u8`        \
           (logical), so its result is 0..15. */                              \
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
                MXFP4_J_STEP(0)  MXFP4_J_STEP(1)  MXFP4_J_STEP(2)  MXFP4_J_STEP(3)
                MXFP4_J_STEP(4)  MXFP4_J_STEP(5)  MXFP4_J_STEP(6)  MXFP4_J_STEP(7)
                MXFP4_J_STEP(8)  MXFP4_J_STEP(9)  MXFP4_J_STEP(10) MXFP4_J_STEP(11)
                MXFP4_J_STEP(12) MXFP4_J_STEP(13) MXFP4_J_STEP(14) MXFP4_J_STEP(15)
#undef MXFP4_J_STEP

                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);

                // row scale x activation scale, once per 32-element block
                acc0 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl0), xs, acc0);
                acc1 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl1), xs, acc1);
                acc2 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh0), xs, acc2);
                acc3 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh1), xs, acc3);
            }

            // Tail predicate: the repack pads rows to a 256 multiple, so the last
            // block can run past the real N. Whole 64-lane chunks while they fit,
            // a partial chunk on the tail — never past the buffer.
            const int5 o0 = {row0, c, 0, 0, 0};
            const int5 o1 = {row0 + 64, c, 0, 0, 0};
            const int5 o2 = {row0 + 128, c, 0, 0, 0};
            const int5 o3 = {row0 + 192, c, 0, 0, 0};

            if (left0 >= 64)
            {
                v_f32_st_tnsr(o0, output, acc0);
            }
            else if (left0 > 0)
            {
                v_f32_st_tnsr_partial(o0, output, acc0, left0 - 1, 0);
            }
            if (left1 >= 64)
            {
                v_f32_st_tnsr(o1, output, acc1);
            }
            else if (left1 > 0)
            {
                v_f32_st_tnsr_partial(o1, output, acc1, left1 - 1, 0);
            }
            if (left2 >= 64)
            {
                v_f32_st_tnsr(o2, output, acc2);
            }
            else if (left2 > 0)
            {
                v_f32_st_tnsr_partial(o2, output, acc2, left2 - 1, 0);
            }
            if (left3 >= 64)
            {
                v_f32_st_tnsr(o3, output, acc3);
            }
            else if (left3 > 0)
            {
                v_f32_st_tnsr_partial(o3, output, acc3, left3 - 1, 0);
            }
        }
    }

    sync_publish(word);  // S11: announce this partition
}
