// gemv_iq4_xs_lanes_constxprobe_gaudi2.c — h1413: the CARD-ONLY, DELIBERATELY
// WRONG-ARITHMETIC twin of the shipped IQ4_XS decode GEMV
// (gemv_iq4_xs_lanes_gaudi2.c) with the per-block activation-scale scalar load
//
//     const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));      // shipped
//
// replaced by the constant 1.0f. It isolates the cost of that scalar load on
// the IQ4_XS body (the same measurement control the h1264 const-x twin is for
// Q8_0). Its output is NOT the model's: it equals the shipped output evaluated
// with every activation block scale forced to 1.0.
//
// Own ELF, no glue blob, no sim test, never selected by default: it is loaded
// by name through the existing raw-name seam
// GGML_GAUDI_IQX_KERNEL=ggml_gemv_iq4_xs_lanes_constxprobe (decode, n_tok==1).
// Its source lives under kernels/tests/ (probe bodies live there).
//
// Everything else -- operands, index space, weight scale plane, LUT gather,
// MAC chain and epilogue -- is gemv_iq4_xs_lanes_gaudi2.c verbatim.

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor lut, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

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

                // h1413: the const twin -- the shipped body's per-block scalar
                // x_d load is replaced by 1.0f; the x_d tensor stays in the
                // signature (unused) so the descriptor geometry is unchanged.
                const float64 xs = 1.0f;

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

}
