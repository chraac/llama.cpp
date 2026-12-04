// gemv_q6_k_lanes_c_gaudi2.c — h1254: the shipped Q6_K decode GEMV
// (gemv_q6_k_lanes_gaudi2.c) as the READER-ONLY C form of the per-block
// activation-scale load. The shipped scalar load
//
//     const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));      // shipped :90
//
// becomes ONE 64-lane f32 tensor read of x_d per group of 64 blocks, issued in
// the group header OUTSIDE the block loop, plus a documented lane broadcast
// with the runtime block index:
//
//     for (g = 0; g < (B + 63) >> 6; ++g) {                 // group header
//         xrow = v_f32_ld_tnsr_b({64*g, c, 0,0,0}, x_d);    // 64 f32 = 256 B
//         for (b = 64*g; b < min(64*g + 64, B); ++b) {
//             ... the shipped body's h loop, fold and epilogue, verbatim ...
//             xs = v_broadcast_element_f32(xrow, b - 64*g);
//
// EXACTNESS CONTRACT (h1237 form C, proven on the q4_0 blk128 bodies): for
// every block b the broadcast lane is b - 64*g, the block's own offset inside
// its group, so xs carries the same f32 bits the shipped scalar load read
// (x_d[b] at column c) and everything downstream is the shipped body's byte
// for byte -> the output is bitwise the shipped body's. The register row of a
// v_f32_ld_tnsr_b IS memory order (xdrow_blk128 witness). The last group's
// read runs up to 63 floats past B: those lanes are NEVER broadcast (the block
// loop stops at min(64*g + 64, B)), and the tensor unit returns the
// descriptor's padding value for lanes past dims[0] (K20 pad_probe), so no byte
// past x_d + 4*B is used.
//
// PRODUCER-AGNOSTIC: this body reads the ORDINARY x_d tensor, so its producer
// is the shipped activation quantizer (x_q + x_d scratch), NOT a plane-stuffed
// variant. That is the LM head's actual producer each decode step.
//
// CENSUS (tpc-clang 2.7.33, the build's exact command line; h1240 item 2b,
// build_check/h1240/q6k_c.c): 236 words / 71 cw (the innermost c0 loop, the
// shipped body's identical 71) / 25 printed general VRF / 0 VLM / 0 SLM; the
// x_d ld_g 1 -> 0 and the x_d tensor read is ONE ld_tnsr in the group header.
//
// The shipped source is NEVER edited: it stays the same-binary A/B control and
// the sim's bitwise oracle. Dispatch remains on gemv_q6_k_lanes until the
// model-free card probe (h1254 item 2) prices this body at >= 4.5 %; the port
// is a separate round.

#include "sync_gaudi2.h"

// The feature macros are the shipped body's: this file is the shipped text
// with only the x_d read swapped, so the K21 walkers and the default schedule
// are byte-for-byte the control's.
#ifndef Q6K_K21
#define Q6K_K21 1
#endif

#ifndef Q6K_HOIST
#define Q6K_HOIST 0
#endif

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);  // padded rows (repack multiple of 256)
    const int B  = get_dim_size(x_d, 0);  // dim1 of x_d = 32-element blocks

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * 256;

        for (int c = start[1]; c < end[1]; ++c)
        {
            float64 acc0 = 0.0f;  // rows row0 +   0 ..  63
            float64 acc1 = 0.0f;  // rows row0 +  64 .. 127
            float64 acc2 = 0.0f;  // rows row0 + 128 .. 191
            float64 acc3 = 0.0f;  // rows row0 + 192 .. 255

            // h1237 form C: the group header. One 256-B tensor read of x_d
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

                // activation block scale: a lane broadcast of the held group row
                const float64 xs = v_broadcast_element_f32(xrow, b - b0);

#if Q6K_HOIST && Q6K_K21
                int5 xa = {k0,     c, 0, 0, 0};
                int5 xc = {k0 + 1, c, 0, 0, 0};
                int5 wa = {k0 * NP + row0, 0, 0, 0, 0};
                int5 wb = {(k0 + 1) * NP + row0, 0, 0, 0, 0};
#endif

                for (int h = 0; h < 2; ++h)
                {
                    const int sb = 2 * b + h;  // 16-element sub-block index
                    const int kb __attribute__((unused)) = k0 + 16 * h;  // its first k

                    // per-row weight scale for this sub-block (two 128-lane
                    // f16 loads), already d * scales[s] from the repack
                    const int5 sd0 = {row0, sb, 0, 0, 0};
                    const int5 sd1 = {row0 + 128, sb, 0, 0, 0};
                    const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                    const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

                    int256 ia = {0, 0, 0, 0};

                    // 8 MAC steps, each pairing two adjacent k. The two pairs of
                    // one x2 MAC are the same 256-row window at k and k+1, so a
                    // whole 16-element sub-block chains in int32.
#if Q6K_K21
                    // K43 route A: the K21 int5 walkers, as the q4_0/q5_K tiles
                    // ship them. kb is the only value that changes between the
                    // two h iterations, so the walkers are re-initialized twice
                    // per 32-block, not per step. The two k of one step are
                    // consecutive, so each walker advances by 2 per step (the
                    // weight walker by 2*NP).
#if !Q6K_HOIST
                    int5 xa = {kb,     c, 0, 0, 0};
                    int5 xc = {kb + 1, c, 0, 0, 0};
                    int5 wa = {kb * NP + row0, 0, 0, 0, 0};
                    int5 wb = {(kb + 1) * NP + row0, 0, 0, 0, 0};
#endif

#define Q6_K_J_STEP(t)                                                        \
    {                                                                         \
        const char256 j_xv0 = v_i8_ld_g(gen_addr(xa, x_q));                   \
        const char256 j_wv0 = v_i8_ld_tnsr_b(wa, w_q);                        \
        const char256 j_xv1 = v_i8_ld_g(gen_addr(xc, x_q));                   \
        const char256 j_wv1 = v_i8_ld_tnsr_b(wb, w_q);                        \
        xa[0] += 2;                                                           \
        xc[0] += 2;                                                           \
        wa[0] += 2 * NP;                                                      \
        wb[0] += 2 * NP;                                                      \
        ia = v_i8_mac_x2_zp_b(j_xv0, j_wv0, j_xv1, j_wv1, -32, ia);           \
    }
#else
                    // pre-K21 body (the A/B reference): rebuild j_ka/j_kb and
                    // their four int5s from kb every step.
#define Q6_K_J_STEP(t)                                                        \
    {                                                                         \
        const int j_ka = kb + 2 * (t);                                        \
        const int j_kb = j_ka + 1;                                            \
        const int5 j_xa = {j_ka, c, 0, 0, 0};                                 \
        const int5 j_xb = {j_kb, c, 0, 0, 0};                                 \
        const int5 j_wa = {j_ka * NP + row0, 0, 0, 0, 0};                     \
        const int5 j_wb = {j_kb * NP + row0, 0, 0, 0, 0};                     \
        const char256 j_xv0 = v_i8_ld_g(gen_addr(j_xa, x_q));                 \
        const char256 j_wv0 = v_i8_ld_tnsr_b(j_wa, w_q);                      \
        const char256 j_xv1 = v_i8_ld_g(gen_addr(j_xb, x_q));                 \
        const char256 j_wv1 = v_i8_ld_tnsr_b(j_wb, w_q);                      \
        ia = v_i8_mac_x2_zp_b(j_xv0, j_wv0, j_xv1, j_wv1, -32, ia);           \
    }
#endif
                    Q6_K_J_STEP(0) Q6_K_J_STEP(1) Q6_K_J_STEP(2) Q6_K_J_STEP(3)
                    Q6_K_J_STEP(4) Q6_K_J_STEP(5) Q6_K_J_STEP(6) Q6_K_J_STEP(7)
#undef Q6_K_J_STEP

                    const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);

                    // row scale x activation scale, once per sub-block
                    acc0 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs, acc0);
                    acc1 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs, acc1);
                    acc2 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs, acc2);
                    acc3 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs, acc3);
                }
            }
            }  // group header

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
