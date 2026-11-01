// gemv_q8_0_lanes_gu_gaudi2.c — gate and up in ONE launch (h31 D4).
//
// build_ffn hands ffn_up and ffn_gate the same activation, and llama.cpp emits
// up first, then gate (llama-graph.cpp: build_lora_mm(up, cur) then
// build_lora_mm(gate, cur)). They are the same GEMV on the same work-item
// axis, so one launch over 2 * nrb work items writes both outputs and removes
// one descriptor, one cross-queue fan-out and one dependency edge per layer.
//
// Operand order (the launcher's descriptor is positional):
//   x_q    {K, n}        int8 activation  (shared by both projections)
//   x_d    {K/32, n}     f32 activation scale, per 32-block and column
//   wq_a   {NP*K}        int8 weights, projection 0 (up), same repack as
//   wd_a   {NP, K/32}    fp16 scales,  projection 0       gemv_q8_0_lanes
//   wq_b   {NP*K}        int8 weights, projection 1 (gate)
//   wd_b   {NP, K/32}    fp16 scales,  projection 1
//   out_a  {N, n}        f32 output, projection 0
//   out_b  {N, n}        f32 output, projection 1
//
// Index space: dim0 = 2 * ceil(NP/256); work items [0, nrb) are projection 0
// and [nrb, 2*nrb) projection 1, so a partition can straddle the boundary and
// each work item picks its own tensors. dim1 = the column (token) axis.
//
// The body is a macro, not a shared function: tpc-clang has no pointer-like
// `tensor` argument, and the two projections must keep constant handles for
// the descriptor's tensor-unit addressing. The two branches are exclusive, so
// register pressure is unchanged from gemv_q8_0_lanes (4 x float64 accumulators
// per branch); the I-cache pays for the second copy, which the q8_0 body
// (~148 words per 32-element block) can afford.
//
// This is its own ELF on purpose: adding a body to an existing kernel .c
// re-emits every other body in that file and moves their schedules (see the
// h4-notes' one-function-one-allocation rule).

#include "sync_gaudi2.h"

// One j step of the K2 four-way unroll (h4-notes §25.1): two consecutive k at
// a time through the x2 int8 MAC, rows in the lanes. Same shape as
// gemv_q8_0_lanes_gaudi2.c; WQ is the projection's weight plane.
#define GEMV_Q8_0_J_STEP(jj, WQ)                                                   \
    {                                                                          \
        const int  j_ka = k0 + 2 * (jj);                                       \
        const int  j_kb = j_ka + 1;                                            \
        const int5 j_xa = {j_ka, c, 0, 0, 0};                                  \
        const int5 j_xc = {j_kb, c, 0, 0, 0};                                  \
        const int5 j_wa = {j_ka * NP + row0, 0, 0, 0, 0};                      \
        const int5 j_wc = {j_kb * NP + row0, 0, 0, 0, 0};                      \
        const char256 j_xv0 = v_i8_ld_g(gen_addr(j_xa, x_q));                  \
        const char256 j_wv0 = v_i8_ld_tnsr_b(j_wa, WQ);                        \
        const char256 j_xv1 = v_i8_ld_g(gen_addr(j_xc, x_q));                  \
        const char256 j_wv1 = v_i8_ld_tnsr_b(j_wc, WQ);                        \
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
                                                                               \
                for (int j = 0; j < 16; j += 4)                               \
                {                                                              \
                    GEMV_Q8_0_J_STEP(j + 0, WQ)                                   \
                    GEMV_Q8_0_J_STEP(j + 1, WQ)                                   \
                    GEMV_Q8_0_J_STEP(j + 2, WQ)                                   \
                    GEMV_Q8_0_J_STEP(j + 3, WQ)                                   \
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
