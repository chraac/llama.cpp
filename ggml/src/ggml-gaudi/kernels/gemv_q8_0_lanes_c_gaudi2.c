// gemv_q8_0_lanes_c_gaudi2.c — h1264 item 2: the shipped Q8_0 decode GEMV
// (gemv_q8_0_lanes_gaudi2.c) as the READER-ONLY C form of the per-block
// activation-scale load (the h1237/h1254 form proven on q4_0 and q6_K). The
// shipped scalar load
//
//     const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));      // shipped :96
//
// becomes ONE 64-lane f32 tensor read of x_d per group of 64 blocks, issued in
// the group header OUTSIDE the block loop, plus a lane broadcast with the
// runtime block index:
//
//     for (g = 0; g < (B + 63) >> 6; ++g) {                 // group header
//         xrow = v_f32_ld_tnsr_b({64*g, c, 0,0,0}, x_d);    // 64 f32 = 256 B
//         for (b = 64*g; b < min(64*g + 64, B); ++b) {
//             ... the shipped body's j loop, fold and epilogue, verbatim ...
//             xs = v_broadcast_element_f32(xrow, b - 64*g);
//
// EXACTNESS CONTRACT (h1237 form C): for every block b the broadcast lane is
// b - 64*g, the block's own offset inside its group, so xs carries the same f32
// bits the shipped scalar load read (x_d[b] at column c) and everything
// downstream is the shipped body's byte for byte -> the output is bitwise the
// shipped body's. The register row of a v_f32_ld_tnsr_b IS memory order
// (xdrow_blk128 witness). The last group's read runs up to 63 floats past B:
// those lanes are NEVER broadcast (the block loop stops at min(64*g + 64, B)),
// and the tensor unit returns the descriptor's padding value for lanes past
// dims[0] (K20 pad_probe), so no byte past x_d + 4*B is used.
//
// PRODUCER-AGNOSTIC: this body reads the ORDINARY x_d tensor, so its producer is
// the shipped activation quantizer (x_q + x_d scratch), NOT a plane-stuffed
// variant.
//
// The shipped source is NEVER edited: it stays the same-binary A/B control and
// the sim's bitwise oracle. Dispatch stays on gemv_q8_0_lanes until the card
// prices this body; the selection seam is GGML_GAUDI_Q8_KERNEL=
// ggml_gemv_q8_0_lanes_c (decode-only; the decode name seam accepts any body).

#if defined(GAUDI_H1441_HOST_TWIN)
#include "../tests/h1441-host-twin-shim.h"
#else
#include "sync_gaudi2.h"
#endif

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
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

            // h1264 item 2: the group header. One 256-B tensor read of x_d
            // serves the next 64 blocks; the block loop broadcasts lane
            // (b - 64*g) for block b.
            for (int g = 0; g < (B + 63) >> 6; ++g)
            {
                const int b0 = g << 6;
                const int5 gr = {b0, c, 0, 0, 0};
                const float64 xrow = v_f32_ld_tnsr_b(gr, x_d);
                const int bhi = (b0 + 64 < B) ? (b0 + 64) : B;

            for (int b = b0; b < bhi; ++b)
            {
                const int k0 = b * 32;

                // per-row weight scale for this block (two 128-lane f16 loads)
                const int5 sd0 = {row0, b, 0, 0, 0};
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

                // activation block scale: a lane broadcast of the held group row
                const float64 xs = v_broadcast_element_f32(xrow, b - b0);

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
            }  // group header

            // Tail predicate: the tensor unit clips the store to the
            // descriptor's dims[0] (K20), so plain full stores are safe.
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
