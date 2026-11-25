// gemv_q6_k_lanes_gaudi2.c — GEMV, Q6_K weights, integer dot (D1).
//
// dst[row, c] = sum_k x_q[k, c] * d_x[k/32, c] * (q_w[row, k] - 32) * d_w[row, k/16]
//
//   x_q : {K, n}        int8 quantized activation (symmetric, |q| <= 63)
//   x_d : {K/32, n}     f32 activation scale per 32-block, per column
//   w_q : {K*N, 0}      int8 weights in the raw 6-bit code (0..63), N-FASTEST
//                       and row-INTERLEAVED (same flat plane as Q8_0)
//   w_d : {N, K/16}     fp16 weight scale per (row, 16-element sub-block),
//                       holding d * scale (the super-block scale times its
//                       int8 sub-scale)
//   out : {N, n}        f32
//
// Q6_K is a 256-element super-block: ql[128] (low 4 bits), qh[64] (high 2
// bits), scales[16] (int8, one per 16 consecutive elements) and a fp16 d. The
// host repack decodes each element to its raw 6-bit code and folds
// d * scales[s] into the f16 scale plane, so this kernel sees the same
// two-plane form as Q8_0/Q4_0: one int8 weight byte per element and one scale
// per 16-element sub-block. The code's -32 zero point rides in the MAC (the
// Q4_0 form), not in the plane.
//
// The scale granularity is the only structural difference from Q8_0. The x2
// MAC's two operand pairs are two *adjacent* k (a/c = their activation
// broadcasts, b/d = their weight vectors), so 8 MAC steps cover exactly 16
// elements -- one sub-block -- and the whole sub-block chains in one int32
// accumulator before `convert_int256_to_float256`. Pairing k with k+1 is what
// keeps the per-16 scale legal: any other pairing would put two sub-blocks in
// one accumulator. Q6_K values are in [-32, 31], so 16 * 32 * 63 = 32256 is
// still nowhere near the int32 wrap.
//
// The zero point moves into the MAC (`v_i8_mac_x2_zp_b`, the K26 form, measured
// on the card by gaudi-bringup x2_zp_probe): it applies to the second operand
// of each pair -- the weights here -- and is an add, so Q6_K passes -32.
//
// Repack: the x2 lane map is Q8_0's (lane L <- position
// 4*(L&63) + 2*((L>>7)&1) + ((L>>6)&1)), so the weight plane is laid out
// exactly like Q8_0's; only the scale plane's block size differs (16 vs 32).
//
// Index space: dim0 = NP/256 row blocks, dim1 = n columns (the repack pads rows
// to 256). The tensor unit clips stores to the output descriptor's dims[0] (K20
// pad_probe), which carries the real N, so the last block needs no predicate.

#include "sync_gaudi2.h"

// K43 route A: 1 = the K21 int5 walkers (hoisted to the h level and advanced
// per step); 0 = the pre-K21 body that rebuilds j_ka/j_kb and their four int5s
// from scratch every step. The pre-K21 body is built as its own ELF
// (gemv_q6_k_lanes_pre_k21) with -DQ6K_K21=0 for the same-binary A/B.
#ifndef Q6K_K21
#define Q6K_K21 1
#endif

// h79: 1 = lift the four K21 int5 walkers out of the `h` loop to the `b` level
// (a pure reorder: they advance 16 over one h iteration, exactly the kb step,
// so h=1 continues them). Measured 71 -> 58 hot-loop words / 15 -> 8 empty /
// slot bound 42 -> 37 (1.69x -> 1.57x), load-use min 4 held, VLM 0. It ships
// as its own ELF (gemv_q6_k_lanes_hoist) with -DQ6K_HOIST=1 so the default
// body here stays token-identical.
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

            for (int b = 0; b < B; ++b)
            {
                const int k0 = b * 32;

                // activation block scale, shared by the two sub-blocks inside it
                const int5    xb = {b, c, 0, 0, 0};
                const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));

#if Q6K_HOIST && Q6K_K21
                // h79: the K21 walkers hoisted to the `b` level. One `h`
                // iteration advances kb by 16, which is exactly what the 8
                // j steps of a sub-block do, so h=1 picks up where h=0 stopped.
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
                    // weight walker by 2*NP). xa/xc follow the q5_K tile's names
                    // (the enclosing `xb` is the x_d scale broadcast).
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
