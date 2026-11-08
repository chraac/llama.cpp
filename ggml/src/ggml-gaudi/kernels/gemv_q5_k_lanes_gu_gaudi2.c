// gemv_q5_k_lanes_gu_gaudi2.c — Q5_K gate and up in ONE launch (h112, D4-Q5_K).
//
// Same pairing as gemv_q4_k_lanes_gu_gaudi2.c (h104) and gemv_q4_0_lanes_gu
// (h33): build_ffn hands ffn_up and ffn_gate the same activation and they are
// two launches on the same work-item axis. One launch over 2 * nrb work items
// removes one descriptor build, one cross-queue fan-out and one dependency
// edge per layer. Q4_K's pair is the shipped decode default; Q5_K is the same
// eleven operands and the same row mapping, and differs only in the unpack.
//
// Operand order (positional; 11 operands <= the GAUDI_MAX_TENSORS cap of 12):
//   x_q    {K, n}        int8 activation        (shared by both projections)
//   x_d    {K/32, n}     f32 activation scale   (shared)
//   x_s    {K/32, n}     f32 activation block sum (shared)
//   wq_a   {K, NP}       one byte per element holding the 5-bit code,
//                        N-fastest and row-interleaved, projection 0 (up)
//   wd_a   {NP, K/32}    fp16 d*sc6,            projection 0
//   wm_a   {NP, K/32}    fp16 dmin*m6,          projection 0
//   wq_b   {K, NP}       the same,              projection 1 (gate)
//   wd_b   {NP, K/32}    fp16 d*sc6,            projection 1
//   wm_b   {NP, K/32}    fp16 dmin*m6,          projection 1
//   out_a  {N, n}        f32 output, projection 0
//   out_b  {N, n}        f32 output, projection 1
//
// Index space: dim0 = 2 * nrb; work items [0, nrb) are projection 0 and
// [nrb, 2*nrb) projection 1. dim1 = the column (token) axis.
//
// The body is gemv_q5_k_lanes_gaudi2.c's arithmetic unchanged -- 16 x2 steps
// of two adjacent k per step, one code per lane so two weight loads and no
// and/shr (the host repack folds qh's fifth bit into the byte plane), then the
// affine (int dot * scale - min * sum) * activation scale -- duplicated per
// projection as a macro, exactly like the Q4_K pair. The j loop keeps the
// single body's 4x unroll: four live vectors per step is the register
// pressure that made a 16x Q5_K form spill (see the single body's header).
//
// This is its own ELF on purpose: adding a body to an existing kernel .c
// re-emits every other body in that file and moves their schedules (the
// one-function-one-allocation rule).

#include "sync_gaudi2.h"

// One x2 step of the 32-element sub-block: two adjacent k, one code per lane.
#define GEMV_Q5_K_J_STEP(jj, WQ)                                               \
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

#define GEMV_Q5_K_PROJ(WQ, WD, WM, OUT)                                        \
    {                                                                          \
        for (int c = start[1]; c < end[1]; ++c)                                \
        {                                                                      \
            float64 acc0 = 0.0f;  /* rows row0 +   0 ..  63 */                 \
            float64 acc1 = 0.0f;  /* rows row0 +  64 .. 127 */                 \
            float64 acc2 = 0.0f;  /* rows row0 + 128 .. 191 */                 \
            float64 acc3 = 0.0f;  /* rows row0 + 192 .. 255 */                 \
                                                                               \
            for (int b = 0; b < B; ++b)                                       \
            {                                                                  \
                const int k0 = b * 32;                                        \
                                                                               \
                /* per-row scale and min for this sub-block (two 128-lane    \
                   f16 loads each; w_d holds d*sc6, w_m holds dmin*m6) */     \
                const int5 sd0 = {row0, b, 0, 0, 0};                          \
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};                    \
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, WD), SW_LINEAR); \
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, WD), SW_LINEAR); \
                const float128 ml = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, WM), SW_LINEAR); \
                const float128 mh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, WM), SW_LINEAR); \
                                                                               \
                /* this column's activation scale and block sum, broadcast */ \
                const int5    xb = {b, c, 0, 0, 0};                            \
                const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));              \
                const float64 sx = v_f32_ld_g(gen_addr(xb, x_s));              \
                                                                               \
                int256 ia = {0, 0, 0, 0};                                     \
                                                                               \
                for (int j = 0; j < 16; j += 4)                               \
                {                                                              \
                    GEMV_Q5_K_J_STEP(j + 0, WQ)                               \
                    GEMV_Q5_K_J_STEP(j + 1, WQ)                               \
                    GEMV_Q5_K_J_STEP(j + 2, WQ)                               \
                    GEMV_Q5_K_J_STEP(j + 3, WQ)                               \
                }                                                              \
                                                                               \
                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR); \
                                                                               \
                /* (int dot * scale - min * block sum) * activation scale.    \
                   v_f32_mac_b(a, b, c) = a*b + c (accumulator LAST). */       \
                acc0 = v_f32_mac_b(                                            \
                    v_f32_sub_b(v_f32_mul_b(bs.v1, wl.v1), v_f32_mul_b(ml.v1, sx)), xs, acc0); \
                acc1 = v_f32_mac_b(                                            \
                    v_f32_sub_b(v_f32_mul_b(bs.v2, wl.v2), v_f32_mul_b(ml.v2, sx)), xs, acc1); \
                acc2 = v_f32_mac_b(                                            \
                    v_f32_sub_b(v_f32_mul_b(bs.v3, wh.v1), v_f32_mul_b(mh.v1, sx)), xs, acc2); \
                acc3 = v_f32_mac_b(                                            \
                    v_f32_sub_b(v_f32_mul_b(bs.v4, wh.v2), v_f32_mul_b(mh.v2, sx)), xs, acc3); \
            }                                                                  \
                                                                               \
            /* the tensor unit clips stores to dims[0] and the output         \
               descriptor carries the real N, so full 64-lane stores are safe */ \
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

void main(tensor x_q, tensor x_d, tensor x_s,
          tensor wq_a, tensor wd_a, tensor wm_a,
          tensor wq_b, tensor wd_b, tensor wm_b,
          tensor out_a, tensor out_b,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP  = get_dim_size(wd_a, 0);  // padded rows (repack multiple of 256)
    const int B   = get_dim_size(wd_a, 1);  // dim1 = 32-element sub-blocks
    const int nrb = NP / 256;

    // The projection branch is hoisted OUT of the row loop, not kept as an
    // if/else per rb: with the branch inside, the compiler copies the four
    // loop-carried accumulators (and the scale planes) at the join and the
    // hot b loop grows 32 -> 37 slots. Splitting the range at nrb is exact:
    // work items below nrb are projection 0, at/above are projection 1, and
    // either loop simply does not run for a range that does not reach it.
    const int rb_end0   = end[0] < nrb ? end[0] : nrb;   // exclusive, proj 0
    const int rb_begin1 = start[0] > nrb ? start[0] : nrb;  // inclusive, proj 1

    for (int rb = start[0]; rb < rb_end0; ++rb)
    {
        const int row0 = rb * 256;
        GEMV_Q5_K_PROJ(wq_a, wd_a, wm_a, out_a)
    }
    for (int rb = rb_begin1; rb < end[0]; ++rb)
    {
        const int row0 = (rb - nrb) * 256;
        GEMV_Q5_K_PROJ(wq_b, wd_b, wm_b, out_b)
    }
}
