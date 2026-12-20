// gemv_q8_0_lanes_xdp_gaudi2.c — h1413 prototype A: the shipped Q8_0 decode
// GEMV (gemv_q8_0_lanes) with ONLY the per-block activation-scale scalar load
// (`v_f32_ld_g(gen_addr(xb, x_d))`) replaced by an in-plane read of x_pack.
//
// The activation weight path (32 scalar `v_i8_ld_g` + 32 `gen_addr` per 32-k
// block), the int32 `v_i8_mac_x2_b` accumulator chain, the fold and the
// epilogue are the shipped body's, verbatim, in the same order, so the output
// is bit-identical to gemv_q8_0_lanes whenever x_q/x_d are the same values the
// producer packed into x_pack.
//
// CONTRACT (matches kernels/tests/quantize_q8_1_packprobe_gaudi2.c compiled
// PACK=1 XD_IN_PLANE=1 as ggml_quantize_q8_1_pack_xp):
//
//   x_pack : { B * 1024, n } i8/char, contiguous (element size 1 byte,
//            dim1 stride = B*1024 bytes). Per 32-k block b (B = K/32 = dim1 of
//            w_d): four 256-B vectors at dim0 offsets b*1024 + j*256, j=0..3.
//            Every 64-B group of every vector carries the block's exact x_d
//            f32 bits at bytes 8..11 (f32 element 2 of the 16-lane group).
//
// This prototype reads only vector j=0 of each block:
//
//   const int5 xp = { b * 1024, c, 0, 0, 0 };
//   const char256 xpv = v_i8_ld_tnsr_b(xp, x_pack);
//   xs = v_f32_shuffle_b((float64) xpv, (uchar256) 0x82, 0, (float64) xpv);
//
// The f32 shuffle is group-relative (source lane = (l & ~15) | 2), so it
// broadcasts f32 element 2 of each 16-lane group; all 16 positions in the
// block carry the same bits, so every lane gets x_d[b, c] bit-exactly. The
// shuffle direction constant 0x82 has bit 7 enable set and low bits 2.
//
// TENSOR LIST: same as gemv_q8_0_lanes (x_q, x_d, w_q, w_d, output, mailbox,
// dep_idx, word) with x_pack inserted after x_d. x_d is retained in the
// signature for drop-in compatibility but is NOT read by this body.

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor x_pack, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);    // padded rows (repack multiple of 256)
    const int B  = get_dim_size(w_d, 1);    // dim1 = 32-element scale blocks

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

                // per-row weight scale for this block (two 128-lane f16 loads)
                const int5 sd0 = {row0, b, 0, 0, 0};
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

                // activation block scale: in-plane read of vector 0 + f32
                // group-relative broadcast of f32 element 2 (replaces the
                // shipped scalar v_f32_ld_g(gen_addr(xb, x_d))).
                const int5 xp = {b * 1024, c, 0, 0, 0};
                const char256 xpv = v_i8_ld_tnsr_b(xp, x_pack);
                const float64 xs = v_f32_shuffle_b((float64) xpv, (uchar256) (0x80 | 2), 0, (float64) xpv);

                int256 ia = {0, 0, 0, 0};

                // K2 body: the shipped body's four j steps per group, verbatim.
#define Q8_0_J_STEP(jj)                                                       \
    {                                                                         \
        const int  j_ka = k0 + 2 * (jj);                                      \
        const int  j_kb = j_ka + 1;                                           \
        const int5 j_xa = {j_ka, c, 0, 0, 0};                                 \
        const int5 j_xc = {j_kb, c, 0, 0, 0};                                 \
        const int5 j_wa = {j_ka * NP + row0, 0, 0, 0, 0};                     \
        const int5 j_wc = {j_kb * NP + row0, 0, 0, 0, 0};                     \
        const char256 j_xv0 = v_i8_ld_g(gen_addr(j_xa, x_q));                 \
        const char256 j_wv0 = v_i8_ld_tnsr_b(j_wa, w_q);                      \
        const char256 j_xv1 = v_i8_ld_g(gen_addr(j_xc, x_q));                 \
        const char256 j_wv1 = v_i8_ld_tnsr_b(j_wc, w_q);                      \
        ia = v_i8_mac_x2_b(j_xv0, j_wv0, j_xv1, j_wv1, ia);                   \
    }
                for (int j = 0; j < 16; j += 4)
                {
                    Q8_0_J_STEP(j + 0)
                    Q8_0_J_STEP(j + 1)
                    Q8_0_J_STEP(j + 2)
                    Q8_0_J_STEP(j + 3)
                }
#undef Q8_0_J_STEP

                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);
                acc0 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs, acc0);
                acc1 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs, acc1);
                acc2 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs, acc2);
                acc3 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs, acc3);
            }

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
