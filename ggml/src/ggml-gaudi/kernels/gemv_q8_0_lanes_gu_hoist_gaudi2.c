// gemv_q8_0_lanes_gu_hoist_gaudi2.c — the q8_0 gate/up pair body with the
// K21 activation-index walker, 4-step loop retained.
//
// h161 item 0 (card-free). Same operand contract, index space, arithmetic and
// accumulation order as gemv_q8_0_lanes_gu_gaudi2.c; the ONLY difference is
// the activation addressing:
//
//   shipped: each J_STEP rebuilds the activation coordinate from k0 + 2*jj
//            and calls gen_addr on it (SPU 37 of the 38-cw loop = 97 %)
//   hoist:   one int5 per k parity (xi_lo, xi_hi) is hoisted to the b level
//            and advanced by 2 per step, so the coordinate is a live register
//            the address generator consumes; the 4-step j loop is retained
//
// The explicit 16-step unroll (all j steps, same walkers) was compiled first
// and FAILED: tpc-clang kept the unrolled body at 40 VRF with 5 632 B of VLM
// spill (192 B SLM), and the b loop measured 211 cw / 372 ops. The plan's
// "T=1/4" alternative — keep the loop, hoist the walker — is what this file
// carries: 21 VRF, 0 VLM, 4 B SLM, hot loop 30 cw / 70 ops / 0 empty words,
// SPU 30 = 100 % (down from 38 cw, SPU 37).
//
// The two weight planes keep the shipped addressing: `j_wa/j_wc =
// (k0 + 2*jj) * NP + row0` per step. Only the activation index moves to the
// walkers.
//
// This is its own ELF on purpose: adding a body to an existing kernel .c
// re-emits every other body in that file (the one-function-one-allocation
// rule). Probe-only: loaded by name, no glue append.

#include "sync_gaudi2.h"

// One j step of the 4-step j loop. Two consecutive k through the x2 int8
// MAC, rows in the lanes. xi_lo/xi_hi are the activation walkers: step jj
// reads k0 + 2*jj (lo) and k0 + 2*jj + 1 (hi), then both advance by 2, so the
// next step's coordinates are already in the registers. Same values the
// shipped body rebuilds with `{k0 + 2*jj, c, 0, 0, 0}`.
#define GEMV_Q8_0_J_STEP(jj, WQ)                                               \
    {                                                                          \
        const int  j_ka = k0 + 2 * (jj);                                       \
        const int  j_kb = j_ka + 1;                                            \
        const int5 j_wa = {j_ka * NP + row0, 0, 0, 0, 0};                      \
        const int5 j_wc = {j_kb * NP + row0, 0, 0, 0, 0};                      \
        const char256 j_xv0 = v_i8_ld_g(gen_addr(xi_lo, x_q));                 \
        const char256 j_wv0 = v_i8_ld_tnsr_b(j_wa, WQ);                        \
        const char256 j_xv1 = v_i8_ld_g(gen_addr(xi_hi, x_q));                 \
        const char256 j_wv1 = v_i8_ld_tnsr_b(j_wc, WQ);                        \
        xi_lo[0] += 2;                                                         \
        xi_hi[0] += 2;                                                         \
        ia = v_i8_mac_x2_b(j_xv0, j_wv0, j_xv1, j_wv1, ia);                    \
    }

#define GEMV_Q8_0_PROJ(WQ, WD, OUT)                                            \
    {                                                                          \
        for (int c = start[1]; c < end[1]; ++c)                               \
        {                                                                      \
            float64 acc0 = 0.0f;                                              \
            float64 acc1 = 0.0f;                                              \
            float64 acc2 = 0.0f;                                              \
            float64 acc3 = 0.0f;                                              \
                                                                               \
            for (int b = 0; b < B; ++b)                                       \
            {                                                                  \
                const int k0 = b * 32;                                        \
                                                                               \
                const int5 sd0 = {row0, b, 0, 0, 0};                          \
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};                    \
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, WD), SW_LINEAR); \
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, WD), SW_LINEAR); \
                                                                               \
                const int5    xb = {b, c, 0, 0, 0};                           \
                const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));             \
                                                                               \
                int256 ia = {0, 0, 0, 0};                                     \
                int5 xi_lo = {k0,     c, 0, 0, 0};                            \
                int5 xi_hi = {k0 + 1, c, 0, 0, 0};                            \
                                                                               \
                for (int j = 0; j < 16; j += 4)                               \
                {                                                              \
                    GEMV_Q8_0_J_STEP(j + 0, WQ)                               \
                    GEMV_Q8_0_J_STEP(j + 1, WQ)                               \
                    GEMV_Q8_0_J_STEP(j + 2, WQ)                               \
                    GEMV_Q8_0_J_STEP(j + 3, WQ)                               \
                }                                                              \
                                                                               \
                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR); \
                acc0 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs, acc0);      \
                acc1 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs, acc1);      \
                acc2 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs, acc2);      \
                acc3 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs, acc3);      \
            }                                                                  \
                                                                               \
            const int5 o0 = {row0, c, 0, 0, 0};                               \
            const int5 o1 = {row0 + 64, c, 0, 0, 0};                          \
            const int5 o2 = {row0 + 128, c, 0, 0, 0};                         \
            const int5 o3 = {row0 + 192, c, 0, 0, 0};                         \
                                                                               \
            v_f32_st_tnsr(o0, OUT, acc0);                                     \
            v_f32_st_tnsr(o1, OUT, acc1);                                     \
            v_f32_st_tnsr(o2, OUT, acc2);                                     \
            v_f32_st_tnsr(o3, OUT, acc3);                                     \
        }                                                                      \
    }

void main(tensor x_q, tensor x_d, tensor wq_a, tensor wd_a, tensor wq_b, tensor wd_b,
          tensor out_a, tensor out_b, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP  = get_dim_size(wd_a, 0);  // padded rows (repack multiple of 256)
    const int B   = get_dim_size(wd_a, 1);  // dim1 = 32-element scale blocks
    const int nrb = NP / 256;

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int proj = rb >= nrb ? 1 : 0;
        const int row0 = (rb - (proj != 0 ? nrb : 0)) * 256;

        if (proj == 0)
        {
            GEMV_Q8_0_PROJ(wq_a, wd_a, out_a)
        }
        else
        {
            GEMV_Q8_0_PROJ(wq_b, wd_b, out_b)
        }
    }
}
