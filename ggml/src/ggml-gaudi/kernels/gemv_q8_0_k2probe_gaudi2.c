// gemv_q8_0_k2probe_gaudi2.c — K2 unroll-factor probe for the Q8_0 lanes kernel.
//
// Same operands, index space and arithmetic as `gemv_q8_0_lanes`; the only
// difference is how many j iterations the compiler is allowed to see at once.
//
// Why this kernel needs its own probe: the 16-way unroll that pays 1.35x on
// Q4_0 (§25.1) *spills* here. One Q8_0 j step carries four live vectors (two
// payload `ld_tnsr` + two activation broadcasts) against Q4_0's three, so
// unrolled 16 the emitted block grows from 299 to 336 words — 83 of them nop —
// and the card regresses 327.8 -> 360.4 us at m=4096/n=1/k=14336. This probe
// sweeps the factor instead of assuming 16 (or 1).
//
// K2_UQ = the number of j steps written out per group (1, 2, 4, 8 or 16); the
// group loop then runs 16/K2_UQ times, so K2_UQ=1 is the shipped rolled form
// and K2_UQ=16 is the fully unrolled form that regressed. Arithmetic and
// accumulation order are identical for every factor: the int32 accumulator is
// exact, so results are bit-identical and any factor may be shipped if it wins.
//
// Not dispatched by default. GGML_GAUDI_Q8_KERNEL selects a variant for A/B
// through the real path (kernels/<name>_gaudi2.o, `ggml_` prefix stripped).

#include "sync_gaudi2.h"

#ifndef K2_UQ
#define K2_UQ 4
#endif

#if K2_UQ != 1 && K2_UQ != 2 && K2_UQ != 4 && K2_UQ != 8 && K2_UQ != 16
#error "K2_UQ must be 1, 2, 4, 8 or 16"
#endif

// 2026-11-09 chain probe: K2_NC=2 splits the block's 16 j steps across TWO
// int256 accumulators (even steps -> ia0, odd -> ia1) and merges them with an
// exact int add before the convert. Every product still lands in int32 (each
// chain covers 16 MACs of <= 32*63*127), and int32 addition is associative,
// so the result is BIT-IDENTICAL to the single-chain form. The u8 A/B
// (2026-11-09) showed per-item LOAD pipelining buys ~0.5 % deployed; this
// tests whether per-item ACCUMULATOR chains are the deployed binder (the
// FA 2-chain precedent). K2_NC defaults to 1, which leaves the k2_u*
// objects byte-identical.
#ifndef K2_NC
#define K2_NC 1
#endif
#if K2_NC != 1 && K2_NC != 2 && K2_NC != 4 && K2_NC != 8
#error "K2_NC must be 1, 2, 4 or 8"
#endif
#if (K2_NC == 4 || K2_NC == 8) && K2_UQ != 4
#error "K2_NC=4/8 are only built at K2_UQ=4 (one chain per written-out step)"
#endif

// 2026-11-10 blocker probe: K2_NOACT=1 loads the activation ONCE per block
// (one broadcast reused by every step) instead of twice per step - it removes
// 31 of the 32 scalar load transactions and 8 of 16 broadcast issues per u4
// group, leaving the weight stream untouched. The arithmetic is wrong on
// purpose (same x for every k); run the fixture with GAUDI_Q8_NOSCHECK=1.
// Pre-registered: rate >= 93 GB/s => the scalar transactions are the blocker;
// <= 85 => payload bytes bind; between => mixed.
#ifndef K2_NOACT
#define K2_NOACT 0
#endif
#ifndef K2_NOWTS
#define K2_NOWTS 0
#endif
#ifndef K2_NOMAC
#define K2_NOMAC 0
#endif

// NOACT collapses the per-step activation broadcasts to one register held per
// block (the loads disappear; the weight stream is untouched).
#if K2_NOWTS
#define Q8_WTS_LD(a) s_wv_bc0
#else
#define Q8_WTS_LD(a) v_i8_ld_tnsr_b(a, w_q)
#endif

#if K2_NOACT
#define Q8_ACT_BC(a) s_xv_bc
#else
#define Q8_ACT_BC(a) v_i8_ld_g(gen_addr(a, x_q))
#endif

// 2026-11-11 ablation ladder: K2_NOMAC replaces the x2 MAC with a 3-op xor
// placeholder that uses all four operands (no load dies to DCE); if THAT is
// flat, the MAC class is free and +2 VPU ops are too.
#if K2_NOMAC
// placeholder: one single-product MAC + 2 ands (all four operands live, no
// DCE); if flat vs baseline, the x2 MAC's second product AND +2 VPU ops are free
#define Q8_MAC_OP(a, b, c, d, acc) v_i8_mac_b(v_i8_and_b(a, c), v_i8_and_b(b, d), acc)
#else
#define Q8_MAC_OP(a, b, c, d, acc) v_i8_mac_x2_b(a, b, c, d, acc)
#endif

// One j step: two consecutive k of the 32-element block, one int8 x2 MAC.
// `iac` is the accumulator register the step folds into (K2_NC's chain).
// K2_NOWTS (ablation): the weight tensor loads collapse to two per-block
// registers - the load-path class's marginal cost.
#define Q8_0_STEP_A(jj, iac)                                                   \
    {                                                                          \
        const int  s_ka = k0 + 2 * (jj);                                       \
        const int  s_kb = s_ka + 1;                                            \
        const int5 s_xa __attribute__((unused)) = {s_ka, c, 0, 0, 0};                                  \
        const int5 s_xc __attribute__((unused)) = {s_kb, c, 0, 0, 0};                                  \
        const int5 s_wa __attribute__((unused)) = {s_ka * NP + row0, 0, 0, 0, 0};                      \
        const int5 s_wc __attribute__((unused)) = {s_kb * NP + row0, 0, 0, 0, 0};                      \
        const char256 s_wv0 = Q8_WTS_LD(s_wa);                                 \
        const char256 s_wv1 = Q8_WTS_LD(s_wc);                                 \
        const char256 s_xv0 = Q8_ACT_BC(s_xa);                                 \
        const char256 s_xv1 = Q8_ACT_BC(s_xc);                                 \
        iac = Q8_MAC_OP(s_xv0, s_wv0, s_xv1, s_wv1, iac);                      \
    }

#if K2_NC == 2
#define Q8_0_STEP_EVEN(jj) Q8_0_STEP_A(jj, ia0)
#define Q8_0_STEP_ODD(jj)  Q8_0_STEP_A(jj, ia1)
#else
#define Q8_0_STEP_EVEN(jj) Q8_0_STEP_A(jj, ia)
#define Q8_0_STEP_ODD(jj)  Q8_0_STEP_A(jj, ia)
#endif

// K2_NC=4 (2026-11-10): one accumulator per step of the u4 group. The c2 A/B
// measured 2 chains flat (+0.5 % op, e2e unchanged); this is the 4-point of
// the same axis - compiled first, card only if the artifact is clean.

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);
    const int N  = get_dim_size(output, 0);
    const int B  = get_dim_size(w_d, 1);

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * 256;

        const int left0 = N - row0;
        const int left1 = left0 - 64;
        const int left2 = left1 - 64;
        const int left3 = left2 - 64;

        for (int c = start[1]; c < end[1]; ++c)
        {
            float64 acc0 = 0.0f;
            float64 acc1 = 0.0f;
            float64 acc2 = 0.0f;
            float64 acc3 = 0.0f;

            for (int b = 0; b < B; ++b)
            {
                const int k0 = b * 32;

                const int5 sd0 = {row0, b, 0, 0, 0};
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

                const int5    xb = {b, c, 0, 0, 0};
                const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));

#if K2_NOACT
                // one broadcast per block, reused by every step (the probe)
                const int5    xa0 = {k0, c, 0, 0, 0};
                const char256 s_xv_bc = v_i8_ld_g(gen_addr(xa0, x_q));
#endif
#if K2_NOWTS
                // two weight broadcasts per block, reused by every step (the
                // load-path ablation; the s_wa/s_wc machinery goes unused)
                const int5    wa0 = {k0 * NP + row0, 0, 0, 0, 0};
                const int5    wa1 = {(k0 + 1) * NP + row0, 0, 0, 0, 0};
                const char256 s_wv_bc0 = v_i8_ld_tnsr_b(wa0, w_q);
                const char256 s_wv_bc1 __attribute__((unused)) = v_i8_ld_tnsr_b(wa1, w_q);
#endif

#if K2_NC == 8
                int256 ia0 = {0, 0, 0, 0};
                int256 ia1 = {0, 0, 0, 0};
                int256 ia2 = {0, 0, 0, 0};
                int256 ia3 = {0, 0, 0, 0};
                int256 ia4 = {0, 0, 0, 0};
                int256 ia5 = {0, 0, 0, 0};
                int256 ia6 = {0, 0, 0, 0};
                int256 ia7 = {0, 0, 0, 0};
#elif K2_NC == 4
                int256 ia0 = {0, 0, 0, 0};
                int256 ia1 = {0, 0, 0, 0};
                int256 ia2 = {0, 0, 0, 0};
                int256 ia3 = {0, 0, 0, 0};
#elif K2_NC == 2
                int256 ia0 = {0, 0, 0, 0};
                int256 ia1 = {0, 0, 0, 0};
#else
                int256 ia = {0, 0, 0, 0};
#endif

#if K2_NC == 8
                // 8 chains: the whole 16-step block written out statically,
                // steps 0-7 -> ia0..ia7, steps 8-15 -> ia0..ia7 again
                Q8_0_STEP_A(0, ia0)
                Q8_0_STEP_A(1, ia1)
                Q8_0_STEP_A(2, ia2)
                Q8_0_STEP_A(3, ia3)
                Q8_0_STEP_A(4, ia4)
                Q8_0_STEP_A(5, ia5)
                Q8_0_STEP_A(6, ia6)
                Q8_0_STEP_A(7, ia7)
                Q8_0_STEP_A(8, ia0)
                Q8_0_STEP_A(9, ia1)
                Q8_0_STEP_A(10, ia2)
                Q8_0_STEP_A(11, ia3)
                Q8_0_STEP_A(12, ia4)
                Q8_0_STEP_A(13, ia5)
                Q8_0_STEP_A(14, ia6)
                Q8_0_STEP_A(15, ia7)
#elif K2_NC == 4
                for (int jg = 0; jg < 16; jg += K2_UQ)
                {
                    Q8_0_STEP_A(jg + 0, ia0)
                    Q8_0_STEP_A(jg + 1, ia1)
                    Q8_0_STEP_A(jg + 2, ia2)
                    Q8_0_STEP_A(jg + 3, ia3)
                }
#else
                for (int jg = 0; jg < 16; jg += K2_UQ)
                {
                    Q8_0_STEP_EVEN(jg + 0)
#if K2_UQ >= 2
                    Q8_0_STEP_ODD(jg + 1)
#endif
#if K2_UQ >= 4
                    Q8_0_STEP_EVEN(jg + 2)
                    Q8_0_STEP_ODD(jg + 3)
#endif
#if K2_UQ >= 8
                    Q8_0_STEP_EVEN(jg + 4)
                    Q8_0_STEP_ODD(jg + 5)
                    Q8_0_STEP_EVEN(jg + 6)
                    Q8_0_STEP_ODD(jg + 7)
#endif
#if K2_UQ >= 16
                    Q8_0_STEP_EVEN(jg + 8)
                    Q8_0_STEP_ODD(jg + 9)
                    Q8_0_STEP_EVEN(jg + 10)
                    Q8_0_STEP_ODD(jg + 11)
                    Q8_0_STEP_EVEN(jg + 12)
                    Q8_0_STEP_ODD(jg + 13)
                    Q8_0_STEP_EVEN(jg + 14)
                    Q8_0_STEP_ODD(jg + 15)
#endif
                }
#endif  // K2_NC == 4

#if K2_NC == 8
                // exact pairwise add-tree merge (same bounds argument)
                const float256 e0 = convert_int256_to_float256(ia0, SW_LINEAR);
                const float256 e1 = convert_int256_to_float256(ia1, SW_LINEAR);
                const float256 e2 = convert_int256_to_float256(ia2, SW_LINEAR);
                const float256 e3 = convert_int256_to_float256(ia3, SW_LINEAR);
                const float256 e4 = convert_int256_to_float256(ia4, SW_LINEAR);
                const float256 e5 = convert_int256_to_float256(ia5, SW_LINEAR);
                const float256 e6 = convert_int256_to_float256(ia6, SW_LINEAR);
                const float256 e7 = convert_int256_to_float256(ia7, SW_LINEAR);
                const float256 bs = {
                    v_f32_add_b(v_f32_add_b(v_f32_add_b(e0.v1, e1.v1), v_f32_add_b(e2.v1, e3.v1)),
                                v_f32_add_b(v_f32_add_b(e4.v1, e5.v1), v_f32_add_b(e6.v1, e7.v1))),
                    v_f32_add_b(v_f32_add_b(v_f32_add_b(e0.v2, e1.v2), v_f32_add_b(e2.v2, e3.v2)),
                                v_f32_add_b(v_f32_add_b(e4.v2, e5.v2), v_f32_add_b(e6.v2, e7.v2))),
                    v_f32_add_b(v_f32_add_b(v_f32_add_b(e0.v3, e1.v3), v_f32_add_b(e2.v3, e3.v3)),
                                v_f32_add_b(v_f32_add_b(e4.v3, e5.v3), v_f32_add_b(e6.v3, e7.v3))),
                    v_f32_add_b(v_f32_add_b(v_f32_add_b(e0.v4, e1.v4), v_f32_add_b(e2.v4, e3.v4)),
                                v_f32_add_b(v_f32_add_b(e4.v4, e5.v4), v_f32_add_b(e6.v4, e7.v4))) };
#elif K2_NC == 4
                const float256 c0 = convert_int256_to_float256(ia0, SW_LINEAR);
                const float256 c1 = convert_int256_to_float256(ia1, SW_LINEAR);
                const float256 c2 = convert_int256_to_float256(ia2, SW_LINEAR);
                const float256 c3 = convert_int256_to_float256(ia3, SW_LINEAR);
                const float256 bs = {
                    v_f32_add_b(v_f32_add_b(c0.v1, c1.v1), v_f32_add_b(c2.v1, c3.v1)),
                    v_f32_add_b(v_f32_add_b(c0.v2, c1.v2), v_f32_add_b(c2.v2, c3.v2)),
                    v_f32_add_b(v_f32_add_b(c0.v3, c1.v3), v_f32_add_b(c2.v3, c3.v3)),
                    v_f32_add_b(v_f32_add_b(c0.v4, c1.v4), v_f32_add_b(c2.v4, c3.v4)) };
#elif K2_NC == 2
                // exact merge: each chain covers 16 MACs of <= 32*63*127
                // (~516k) and int->f32 is exact to 2^24, so convert+add
                // reproduces the single-chain convert bit-for-bit
                const float256 b0 = convert_int256_to_float256(ia0, SW_LINEAR);
                const float256 b1 = convert_int256_to_float256(ia1, SW_LINEAR);
                const float256 bs = { v_f32_add_b(b0.v1, b1.v1), v_f32_add_b(b0.v2, b1.v2),
                                      v_f32_add_b(b0.v3, b1.v3), v_f32_add_b(b0.v4, b1.v4) };
#else
                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);
#endif
                acc0 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs, acc0);
                acc1 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs, acc1);
                acc2 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs, acc2);
                acc3 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs, acc3);
            }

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

}
