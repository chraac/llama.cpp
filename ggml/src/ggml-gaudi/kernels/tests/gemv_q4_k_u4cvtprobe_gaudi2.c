// gemv_q4_k_u4cvtprobe_gaudi2.c — h248: the Q4_K decode body as an A/B probe.
//
// Two independent seams, each proven by a control arm:
//
//   U4CVT=0  the shipped unpack: and(j_packed, 0x0F) and
//            and(shr(j_packed, 4), 0x0F) -- 3 VPU ops per packed byte.
//   U4CVT=1  one `convert.u4 all_lanes target_type=uint8`: it splits the
//            256-byte register into all-low-nibbles (.v1) and all-high-nibbles
//            (.v2), exactly this body's two weight planes at the same byte
//            position, so the host repack and the fixture row map are
//            unchanged and the arithmetic is bit-exact (wright's CHUNK_P4;
//            the q4_0 body shipped the same change in h221).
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
// The body is gemv_q4_k_lanes_gaudi2.c's (the single-projection kernel the
// spmu q4x fixture launches for GAUDI_SPMU_Q4X_BODY=q4_k), with the two knobs
// applied. The _gu (gate+up) kernel is a textual duplicate of this body; the
// census here is the one that governs the fixture arm.
//
// (shipped kernel's contract follows)
//
// dst[row, c] = sum_s d_x[s, c] * ( w_d[row, s] * A_s[row, c] - w_m[row, s] * SX_s[c] )
//   A_s  = sum_{k in sub-block s} x_q[k, c] * q_w[row, k]   (raw 4-bit codes)
//   SX_s = sum_{k in sub-block s} x_q[k, c]
//
//   x_q : {K, n}        int8 quantized activation (symmetric, |q| <= 63)
//   x_d : {K/32, n}     f32 activation scale per 32-block, per column
//   x_s : {K/32, n}     f32 activation block SUM (exact against the MAC operand)
//   w_q : {K/2, N_pad}  packed nibble bytes, N-FASTEST and row-INTERLEAVED:
//                       byte (s*16 + j) holds element 32s+j LOW, 32s+j+16 HIGH
//   w_d : {N_pad, K/32} fp16 per (row, 32-element sub-block), holding d * sc6
//   w_m : {N_pad, K/32} fp16 per (row, 32-element sub-block), holding dmin * m6
//   out : {N, n}        f32
//
// The int32 MAC accumulator is per sub-block: 32 * 15 * 63 = 30240, no wrap.
// Index space: dim0 = NP/256 row blocks, dim1 = n columns; the tensor unit
// clips stores to the output descriptor's dims[0] (K20 pad_probe).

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

void main(tensor x_q, tensor x_d, tensor x_s, tensor w_q, tensor w_d, tensor w_m, tensor output,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);  // padded rows (repack multiple of 256)
    const int B  = get_dim_size(w_d, 1);  // dim1 = 32-element sub-blocks

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * 256;

        for (int c = start[1]; c < end[1]; ++c)
        {
#if EPI_X2
            // register pairs: {rows 0..63, 64..127} and {128..191, 192..255}
            float128 acc_lo; acc_lo.v1 = 0.0f; acc_lo.v2 = 0.0f;
            float128 acc_hi; acc_hi.v1 = 0.0f; acc_hi.v2 = 0.0f;
#else
            float64 acc0 = 0.0f;  // rows row0 +   0 ..  63
            float64 acc1 = 0.0f;  // rows row0 +  64 .. 127
            float64 acc2 = 0.0f;  // rows row0 + 128 .. 191
            float64 acc3 = 0.0f;  // rows row0 + 192 .. 255
#endif

            for (int b = 0; b < B; ++b)
            {
                const int k0 = b * 32;
                const int m0 = b * 16;  // first packed byte of this sub-block

                // per-row scale and min for this sub-block (two 128-lane f16
                // loads each; w_d holds d*sc6, w_m holds dmin*m6)
                const int5 sd0 = {row0, b, 0, 0, 0};
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);
                const float128 ml = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_m), SW_LINEAR);
                const float128 mh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_m), SW_LINEAR);

                // this column's activation scale and block sum, both broadcast
                const int5    xb = {b, c, 0, 0, 0};
                const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));
                const float64 sx = v_f32_ld_g(gen_addr(xb, x_s));

                int256 ia = {0, 0, 0, 0};
                int5 xi_lo = {k0,      c, 0, 0, 0};
                int5 xi_hi = {k0 + 16, c, 0, 0, 0};

                // 16 MAC steps, each pairing two elements of the same
                // sub-block: low nibble = element k0+j, high = k0+j+16.
                // zp = 0 (the codes are raw), so the plain x2 form.
#define Q4_K_J_STEP(jj)                                                       \
    {                                                                         \
        const int5   j_wp = {(m0 + (jj)) * NP + row0, 0, 0, 0, 0};            \
        const char256 j_packed = v_i8_ld_tnsr_b(j_wp, w_q);                   \
        Q4_K_UNPACK(j_packed, j_wlo, j_whi)                                   \
        const char256 j_xl  = v_i8_ld_g(gen_addr(xi_lo, x_q));                \
        const char256 j_xh  = v_i8_ld_g(gen_addr(xi_hi, x_q));                \
        xi_lo[0] += 1;                                                        \
        xi_hi[0] += 1;                                                        \
        ia = v_i8_mac_x2_b(j_xl, j_wlo, j_xh, j_whi, ia);                     \
    }
                Q4_K_J_STEP(0)  Q4_K_J_STEP(1)  Q4_K_J_STEP(2)  Q4_K_J_STEP(3)
                Q4_K_J_STEP(4)  Q4_K_J_STEP(5)  Q4_K_J_STEP(6)  Q4_K_J_STEP(7)
                Q4_K_J_STEP(8)  Q4_K_J_STEP(9)  Q4_K_J_STEP(10) Q4_K_J_STEP(11)
                Q4_K_J_STEP(12) Q4_K_J_STEP(13) Q4_K_J_STEP(14) Q4_K_J_STEP(15)
#undef Q4_K_J_STEP

                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);

                // (int dot * scale - min * block sum) * activation scale, once
                // per sub-block; the min term is the affine half of Q4_K.
#if EPI_X2
                float128 bs_lo; bs_lo.v1 = bs.v1; bs_lo.v2 = bs.v2;
                float128 bs_hi; bs_hi.v1 = bs.v3; bs_hi.v2 = bs.v4;
                // the min term as a 128-lane pair: ml*sx (both halves share sx)
                const float128 mls = v_f32_mul_x2_b(ml, sx, sx);
                const float128 mhs = v_f32_mul_x2_b(mh, sx, sx);
                acc_lo = v_f32_mac_x2_b(
                    v_f32_sub_x2_b(v_f32_mul_x2_b(bs_lo, wl.v1, wl.v2),
                                   mls.v1, mls.v2), xs, xs, acc_lo);
                acc_hi = v_f32_mac_x2_b(
                    v_f32_sub_x2_b(v_f32_mul_x2_b(bs_hi, wh.v1, wh.v2),
                                   mhs.v1, mhs.v2), xs, xs, acc_hi);
#else
                acc0 = v_f32_mac_b(
                    v_f32_sub_b(v_f32_mul_b(bs.v1, wl.v1), v_f32_mul_b(ml.v1, sx)), xs, acc0);
                acc1 = v_f32_mac_b(
                    v_f32_sub_b(v_f32_mul_b(bs.v2, wl.v2), v_f32_mul_b(ml.v2, sx)), xs, acc1);
                acc2 = v_f32_mac_b(
                    v_f32_sub_b(v_f32_mul_b(bs.v3, wh.v1), v_f32_mul_b(mh.v1, sx)), xs, acc2);
                acc3 = v_f32_mac_b(
                    v_f32_sub_b(v_f32_mul_b(bs.v4, wh.v2), v_f32_mul_b(mh.v2, sx)), xs, acc3);
#endif
            }

            const int5 o0 = {row0, c, 0, 0, 0};
            const int5 o1 = {row0 + 64, c, 0, 0, 0};
            const int5 o2 = {row0 + 128, c, 0, 0, 0};
            const int5 o3 = {row0 + 192, c, 0, 0, 0};

#if EPI_X2
            v_f32_st_tnsr(o0, output, acc_lo.v1);
            v_f32_st_tnsr(o1, output, acc_lo.v2);
            v_f32_st_tnsr(o2, output, acc_hi.v1);
            v_f32_st_tnsr(o3, output, acc_hi.v2);
#else
            v_f32_st_tnsr(o0, output, acc0);
            v_f32_st_tnsr(o1, output, acc1);
            v_f32_st_tnsr(o2, output, acc2);
            v_f32_st_tnsr(o3, output, acc3);
#endif
        }
    }

}
