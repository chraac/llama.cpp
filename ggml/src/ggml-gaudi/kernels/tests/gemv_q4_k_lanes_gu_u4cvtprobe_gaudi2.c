// gemv_q4_k_lanes_gu_u4cvtprobe_gaudi2.c — h251: the q4_K gate+up PAIR body
// as an A/B probe. Same two seams as h248's single-projection probe, applied
// to BOTH exclusive projection branches through the shared PROJ macro (so the
// pair's control arm must reproduce the shipped pair census: each of
// .LBB0_7 / .LBB0_12 at 111 cw, Load 68 / SPU 88 / VPU 89 / bound 89):
//
//   U4CVT=0  the shipped unpack: and(j_packed, 0x0F) and
//            and(shr(j_packed, 4), 0x0F) -- 3 VPU ops per packed byte.
//   U4CVT=1  one `convert.u4 all_lanes target_type=uint8`: it splits the
//            256-byte register into all-low-nibbles (.v1) and all-high-nibbles
//            (.v2), exactly this body's two weight planes at the same byte
//            position, so the host repack and the fixture row map are
//            unchanged and the arithmetic is bit-exact (wright's CHUNK_P4).
//
//   EPI_X2=0 the shipped epilogue: 4 mul.f32 + 4 sub.f32 + 4 mac.f32 per
//            32-element sub-block.
//   EPI_X2=1 the same arithmetic in the wide f32 forms: v_f32_mul_x2_b /
//            v_f32_sub_x2_vb / v_f32_mac_x2_b take a 128-lane vector and a
//            scalar PAIR (lanes 0..63 / 64..127), so 2 mul + 2 sub + 2 mac
//            replace 4 + 4 + 4 -- 8 fewer VPU. No reassociation: each lane
//            computes ((bs*wl - ml*sx) * xs) + acc exactly as the scalar form
//            does, so the fixture's affine spot-check must stay bit-exact.
//
// (shipped kernel's contract follows)
//
// gemv_q4_k_lanes_gu_gaudi2.c — Q4_K gate and up in ONE launch (h104, D4-Q4_K).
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
// duplicated per projection as a macro, exactly like the Q4_0 pair. The two
// branches are exclusive, so register pressure is unchanged from the
// single-projection kernel; the I-cache pays for the second copy.

#include "sync_gaudi2.h"

#ifndef U4CVT
#define U4CVT 1
#endif
#ifndef EPI_X2
#define EPI_X2 0
#endif

#if U4CVT
#define Q4_K_UNPACK(packed, lo, hi)                                           \
        const uchar512 lo##_u4 = v_convert_u4_to_u8_all_b((uchar256) (packed), 0, (uchar512) {0}, 1, 0); \
        const char256 lo = (char256) lo##_u4.v1;                               \
        const char256 hi = (char256) lo##_u4.v2;
#else
#define Q4_K_UNPACK(packed, lo, hi)                                           \
        const char256 lo = v_i8_and_b((packed), 0x0F);                          \
        const char256 hi = v_i8_and_b(v_i8_shr_b((packed), 4), 0x0F);
#endif

// One j step of the K2 sixteen-step unroll. The nibbles pair with x[k0+jj]
// (low) and x[k0+jj+16] (high), both inside the same 32-element sub-block, so
// the x2 MAC's int32 accumulator is per sub-block. zp = 0 (raw 4-bit codes).
#define GEMV_Q4_K_J_STEP(jj, WQ)                                               \
    {                                                                          \
        const int5   j_wp = {(m0 + (jj)) * NP + row0, 0, 0, 0, 0};             \
        const char256 j_packed = v_i8_ld_tnsr_b(j_wp, WQ);                      \
        Q4_K_UNPACK(j_packed, j_wlo, j_whi)                                     \
        const char256 j_xl  = v_i8_ld_g(gen_addr(xi_lo, x_q));                  \
        const char256 j_xh  = v_i8_ld_g(gen_addr(xi_hi, x_q));                  \
        xi_lo[0] += 1;                                                         \
        xi_hi[0] += 1;                                                         \
        ia = v_i8_mac_x2_b(j_xl, j_wlo, j_xh, j_whi, ia);                      \
    }

// The EPI half is selected at file scope: a preprocessor conditional cannot
// live inside a #define. U4CVT lives in the shared J_STEP above, applied to
// both branches because the same PROJ macro is expanded in each.
#if EPI_X2
#define GEMV_Q4_K_PROJ(WQ, WD, WM, OUT)                                        \
    {                                                                          \
        for (int c = start[1]; c < end[1]; ++c)                                \
        {                                                                      \
            /* register pairs: {rows 0..63, 64..127} and {128..191, 192..255} */ \
            float128 acc_lo; acc_lo.v1 = 0.0f; acc_lo.v2 = 0.0f;               \
            float128 acc_hi; acc_hi.v1 = 0.0f; acc_hi.v2 = 0.0f;               \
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
                GEMV_Q4_K_J_STEP(0,  WQ) GEMV_Q4_K_J_STEP(1,  WQ)              \
                GEMV_Q4_K_J_STEP(2,  WQ) GEMV_Q4_K_J_STEP(3,  WQ)              \
                GEMV_Q4_K_J_STEP(4,  WQ) GEMV_Q4_K_J_STEP(5,  WQ)              \
                GEMV_Q4_K_J_STEP(6,  WQ) GEMV_Q4_K_J_STEP(7,  WQ)              \
                GEMV_Q4_K_J_STEP(8,  WQ) GEMV_Q4_K_J_STEP(9,  WQ)              \
                GEMV_Q4_K_J_STEP(10, WQ) GEMV_Q4_K_J_STEP(11, WQ)              \
                GEMV_Q4_K_J_STEP(12, WQ) GEMV_Q4_K_J_STEP(13, WQ)              \
                GEMV_Q4_K_J_STEP(14, WQ) GEMV_Q4_K_J_STEP(15, WQ)              \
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
#else
// U4CVT=0 AND EPI_X2=0: the shipped _gu body verbatim. The (0,0) arm must
// reproduce 111 cw / Load 68 / SPU 88 / VPU 89 on both projection loops.
#define GEMV_Q4_K_PROJ(WQ, WD, WM, OUT)                                        \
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
                GEMV_Q4_K_J_STEP(0,  WQ) GEMV_Q4_K_J_STEP(1,  WQ)              \
                GEMV_Q4_K_J_STEP(2,  WQ) GEMV_Q4_K_J_STEP(3,  WQ)              \
                GEMV_Q4_K_J_STEP(4,  WQ) GEMV_Q4_K_J_STEP(5,  WQ)              \
                GEMV_Q4_K_J_STEP(6,  WQ) GEMV_Q4_K_J_STEP(7,  WQ)              \
                GEMV_Q4_K_J_STEP(8,  WQ) GEMV_Q4_K_J_STEP(9,  WQ)              \
                GEMV_Q4_K_J_STEP(10, WQ) GEMV_Q4_K_J_STEP(11, WQ)              \
                GEMV_Q4_K_J_STEP(12, WQ) GEMV_Q4_K_J_STEP(13, WQ)              \
                GEMV_Q4_K_J_STEP(14, WQ) GEMV_Q4_K_J_STEP(15, WQ)              \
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
#endif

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
