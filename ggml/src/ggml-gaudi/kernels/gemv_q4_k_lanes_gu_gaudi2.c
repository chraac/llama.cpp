// gemv_q4_k_lanes_gu_gaudi2.c — Q4_K gate and up in ONE launch (h104, D4-Q4_K).
//
// Same pairing as gemv_q4_0_lanes_gu_gaudi2.c (h33 D4-Q4_0): build_ffn hands
// ffn_up and ffn_gate the same activation, and they are two launches on the
// same work-item axis (two descriptor builds, two cross-queue fan-outs, two
// dependency edges per layer). One launch over 2 * nrb work items removes one
// of each. Q4_K was the first affine type with a decode GEMV pair; Q5_K's is
// gemv_q5_k_lanes_gu_gaudi2.c (h112) and differs only in the unpack.
//
// Operand order (the launcher's descriptor is positional; 11 operands <= the
// GAUDI_MAX_TENSORS cap of 12):
//   x_q    {K, n}        int8 activation        (shared by both projections)
//   x_d    {K/32, n}     f32 activation scale   (shared)
//   x_s    {K/32, n}     f32 activation block sum (shared;
//                        ggml_quantize_q8_1s emits it for the affine min term)
//   wq_a   {K/2, NP}     packed nibble bytes,  projection 0 (up)
//   wd_a   {NP, K/32}    fp16 d*sc6,            projection 0
//   wm_a   {NP, K/32}    fp16 dmin*m6,          projection 0
//   wq_b   {K/2, NP}     packed nibble bytes,  projection 1 (gate)
//   wd_b   {NP, K/32}    fp16 d*sc6,            projection 1
//   wm_b   {NP, K/32}    fp16 dmin*m6,          projection 1
//   out_a  {N, n}        f32 output, projection 0
//   out_b  {N, n}        f32 output, projection 1
//
// Index space: dim0 = 2 * nrb; work items [0, nrb) are projection 0 and
// [nrb, 2*nrb) projection 1. dim1 = the column (token) axis.
//
// The body is gemv_q4_k_lanes_gaudi2.c's arithmetic unchanged -- the int8 MAC
// chain for `sum x_q*q` plus the affine `- dmin*m6 * sum x_q` plane pair --
// duplicated per projection as a macro, exactly like the Q4_0 pair: tpc-clang
// has no pointer-like `tensor` argument, and both projections must keep
// constant handles for the tensor-unit addressing. The two branches are
// exclusive, so register pressure is unchanged from the single-projection
// kernel; the I-cache pays for the second copy.
//
// This is its own ELF on purpose: adding a body to an existing kernel .c
// re-emits every other body in that file and moves their schedules (see the
// h4-notes' one-function-one-allocation rule).

#include "sync_gaudi2.h"

// One j step of the K2 sixteen-step unroll. The nibbles pair with x[k0+jj]
// (low) and x[k0+jj+16] (high), both inside the same 32-element sub-block, so
// the x2 MAC's int32 accumulator is per sub-block. zp = 0 (raw 4-bit codes).
// h259 candidate: the weight index is a mutable int5 advanced by NP per j step
// (mirrors the shipped x path's `xi_lo[0] += 1` lowering) instead of a
// per-step constant (m0+jj)*NP + row0, which the scheduler strength-reduces
// into 16 scalar offset chains + 10 descriptor copies + 14 set_indx +
// 16 masked int5 adds. Hoisted above the b loop: 16 steps of NP per block
// lands exactly on the next block base, so no per-block rebase is needed.
#define GEMV_Q4_K_J_STEP(WQ)                                               \
    {                                                                          \
        const char256 j_packed = v_i8_ld_tnsr_b(j_wp, WQ);                      \
        const uchar512 j_wlo_u4 = v_convert_u4_to_u8_all_b((uchar256) (j_packed), 0, (uchar512) {0}, 1, 0); \
        const char256 j_wlo = (char256) j_wlo_u4.v1;                           \
        const char256 j_whi = (char256) j_wlo_u4.v2;                           \
        const char256 j_xl  = v_i8_ld_g(gen_addr(xi_lo, x_q));                  \
        const char256 j_xh  = v_i8_ld_g(gen_addr(xi_hi, x_q));                  \
        xi_lo[0] += 1;                                                         \
        xi_hi[0] += 1;                                                         \
        j_wp[0] += NP;                                                         \
        ia = v_i8_mac_x2_b(j_xl, j_wlo, j_xh, j_whi, ia);                      \
    }

#define GEMV_Q4_K_PROJ(WQ, WD, WM, OUT)                                        \
    {                                                                          \
        for (int c = start[1]; c < end[1]; ++c)                                \
        {                                                                      \
            /* register pairs: {rows 0..63, 64..127} and {128..191, 192..255} */ \
            float128 acc_lo; acc_lo.v1 = 0.0f; acc_lo.v2 = 0.0f;               \
            float128 acc_hi; acc_hi.v1 = 0.0f; acc_hi.v2 = 0.0f;               \
            int5 j_wp = {row0, 0, 0, 0, 0};  /* h259: mutable weight index */  \
                                                                               \
            for (int b = 0; b < B; ++b)                                       \
            {                                                                  \
                const int k0 = b * 32;                                        \
                const int m0 = b * 16;  /* first packed byte of the block */  \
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
                int5 xi_lo = {k0,      c, 0, 0, 0};                            \
                int5 xi_hi = {k0 + 16, c, 0, 0, 0};                            \
                                                                               \
                GEMV_Q4_K_J_STEP(WQ) GEMV_Q4_K_J_STEP(WQ)              \
                GEMV_Q4_K_J_STEP(WQ) GEMV_Q4_K_J_STEP(WQ)              \
                GEMV_Q4_K_J_STEP(WQ) GEMV_Q4_K_J_STEP(WQ)              \
                GEMV_Q4_K_J_STEP(WQ) GEMV_Q4_K_J_STEP(WQ)              \
                GEMV_Q4_K_J_STEP(WQ) GEMV_Q4_K_J_STEP(WQ)              \
                GEMV_Q4_K_J_STEP(WQ) GEMV_Q4_K_J_STEP(WQ)              \
                GEMV_Q4_K_J_STEP(WQ) GEMV_Q4_K_J_STEP(WQ)              \
                GEMV_Q4_K_J_STEP(WQ) GEMV_Q4_K_J_STEP(WQ)              \
                                                                               \
                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR); \
                                                                               \
                /* (int dot * scale - min * block sum) * activation scale.    \
                   v_f32_mac_b(a, b, c) = a*b + c (accumulator LAST). */       \
                float128 bs_lo; bs_lo.v1 = bs.v1; bs_lo.v2 = bs.v2;            \
                float128 bs_hi; bs_hi.v1 = bs.v3; bs_hi.v2 = bs.v4;            \
                /* the min term as a 128-lane pair: ml*sx (both halves share   \
                   sx) -- 2 mul + 2 sub + 2 mac replace 4 + 4 + 4. */          \
                const float128 mls = v_f32_mul_x2_b(ml, sx, sx);               \
                const float128 mhs = v_f32_mul_x2_b(mh, sx, sx);               \
                acc_lo = v_f32_mac_x2_b(                                       \
                    v_f32_sub_x2_b(v_f32_mul_x2_b(bs_lo, wl.v1, wl.v2),        \
                                   mls.v1, mls.v2), xs, xs, acc_lo);           \
                acc_hi = v_f32_mac_x2_b(                                       \
                    v_f32_sub_x2_b(v_f32_mul_x2_b(bs_hi, wh.v1, wh.v2),        \
                                   mhs.v1, mhs.v2), xs, xs, acc_hi);           \
            }                                                                  \
                                                                               \
            /* the tensor unit clips stores to dims[0] and the output         \
               descriptor carries the real N, so full 64-lane stores are safe */ \
            const int5 o0 = {row0, c, 0, 0, 0};                               \
            const int5 o1 = {row0 + 64, c, 0, 0, 0};                          \
            const int5 o2 = {row0 + 128, c, 0, 0, 0};                         \
            const int5 o3 = {row0 + 192, c, 0, 0, 0};                         \
                                                                               \
            v_f32_st_tnsr(o0, OUT, acc_lo.v1);                                \
            v_f32_st_tnsr(o1, OUT, acc_lo.v2);                                \
            v_f32_st_tnsr(o2, OUT, acc_hi.v1);                                \
            v_f32_st_tnsr(o3, OUT, acc_hi.v2);                                \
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

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int proj = rb >= nrb ? 1 : 0;
        const int row0 = (rb - (proj != 0 ? nrb : 0)) * 256;

        if (proj == 0)
        {
            GEMV_Q4_K_PROJ(wq_a, wd_a, wm_a, out_a)
        }
        else
        {
            GEMV_Q4_K_PROJ(wq_b, wd_b, wm_b, out_b)
        }
    }
}
