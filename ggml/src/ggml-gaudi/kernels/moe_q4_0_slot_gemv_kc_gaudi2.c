// moe_q4_0_slot_gemv_kc_gaudi2.c — h1458: fused device-routed MoE decode GEMV
// for Q4_0 expert weights read from a contiguous per-tensor natural-plane
// arena. One fixed-grid launch per MUL_MAT_ID op at n_tok == 1 computes every
// routing slot's expert slice; ids are read on the device and each slot writes
// straight into its dst column.
//
//   slot s: e = ids[s]  (e < 0 or e >= n_as -> the slot's rows are +0.0)
//           col = s % b_rows
//           dst[r, s] = dense Q4_0 GEMV of slice e and activation column col
//
// Tensor ABI (dims FCD-first; explicit strides in elements unless noted):
//   x_q  : {K, b_rows}          int8 activation, K contiguous per column
//   x_d  : {K/32, b_rows}       f32 block scales, dense {1, K/32}
//   w_q  : {wq_plane_bytes, n_as}  packed Q4_0 plane arena, strides {1,
//                               wq_plane_bytes}; slice e at e*plane_bytes
//   w_d  : {wd_plane_elems, n_as}  fp16 scale plane arena, strides {1,
//                               wd_plane_elems}; slice e at e*plane_elems
//   ids  : {n_used}             i32 expert id per slot, stride nb[0]/4
//   dst  : {N, n_used}          f32 ggml [N, n_used, 1] output; slot s is
//                               column s (element offset s*N)
//   mailbox, dep_idx, word      launcher sync records (h29, sync_gaudi2.h)
//
// Index space: dim0 = n_used * (N_pad/256), dim1 = 1. Item `it` is slot-major:
// slot = it / nrb, rb = it % nrb, row0 = rb * 256. One item owns one 256-row
// block of one slot's expert plane. N must be a multiple of 256 (the predicate
// requires it), so nrb = N/256 = the padded plane's row blocks.
//
// The arithmetic is the shipped dense Q4_0 zero-point body's, verbatim per
// (row block, slot): ascending 32-element block loop, 16 unrolled j steps,
// low nibble paired with x[k0+j] and high with x[k0+j+16], the x2 MAC with the
// -8 zero point, int32 block sum converted to f32, row scale = fp16 -> f32
// SW_LINEAR, and acc = fma((block_sum * row_scale), x_scale, acc). The plane
// address is the dense body's flat byte index (m0+jj)*NP + row0 inside slice
// e; w_d is at b*NP + row inside slice e. NP = w_d plane elements / B.
//
// Skipped slots: e < 0 writes +0.0 to the slot's rows. e >= n_as is treated
// the same way (defensive: the router cannot emit one and the host path
// refuses it, but a device kernel must not read out of the plane).
//
// h1458: the host twin (tests/test-gaudi-moe-q4-slot-twin.cpp) compiles this
// same source and the shipped dense body under GAUDI_H1441_HOST_TWIN and
// compares them bit for bit on the same planes.

#if defined(GAUDI_H1441_HOST_TWIN)
#include "../tests/h1441-host-twin-shim.h"
#else
#include "sync_gaudi2.h"
#endif

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor ids, tensor dst,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int b_rows = get_dim_size(x_q, 1);
    const int n_as   = get_dim_size(w_q, 1);
    const int B      = get_dim_size(x_d, 0);   // 32-element blocks per column
    const int wd_el  = get_dim_size(w_d, 0);   // NP * B elements per slice
    const int NP     = wd_el / B;              // padded rows per slice
    const int nrb    = NP >> 8;                // 256-row blocks per slice

    for (int it = start[0]; it < end[0]; ++it)
    {
        const int slot = it / nrb;
        const int row0 = (it % nrb) * 256;
        const int col  = slot % b_rows;
        const int e    = s_i32_ld_g(gen_addr((int5) { slot, 0, 0, 0, 0 }, ids));

        if (e < 0 || e >= n_as)
        {
            // skipped (or defensive out-of-range) slot: +0.0 for this block
            const float64 zero = (float64) 0;
            v_f32_st_tnsr((int5) { row0,       slot, 0, 0, 0 }, dst, zero);
            v_f32_st_tnsr((int5) { row0 +  64, slot, 0, 0, 0 }, dst, zero);
            v_f32_st_tnsr((int5) { row0 + 128, slot, 0, 0, 0 }, dst, zero);
            v_f32_st_tnsr((int5) { row0 + 192, slot, 0, 0, 0 }, dst, zero);
        }
        else
        {
            float128 acc_lo; acc_lo.v1 = 0.0f; acc_lo.v2 = 0.0f;
            float128 acc_hi; acc_hi.v1 = 0.0f; acc_hi.v2 = 0.0f;

            for (int b = 0; b < B; ++b)
            {
                const int k0 = b * 32;
                const int m0 = b * 16;  // first packed byte of this 32-element block

                // per-row weight scale for this block (two 128-lane f16 loads),
                // inside slice e: coordinate {b*NP + row, e}
                const int5 sd0 = { b * NP + row0,       e, 0, 0, 0 };
                const int5 sd1 = { b * NP + row0 + 128, e, 0, 0, 0 };
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

                // fold this slot column's activation block scale in once
                const int5    xb = { b, col, 0, 0, 0 };
                const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));

                int256 ia = {0, 0, 0, 0};
                int5 xi_lo = { k0,      col, 0, 0, 0 };
                int5 xi_hi = { k0 + 16, col, 0, 0, 0 };

#define Q4_0_J_STEP(jj)                                                              \
    {                                                                                \
        /* flat byte address inside slice e: (m*NP + row0, e) */                     \
        const int5   j_wp = { (m0 + (jj)) * NP + row0, e, 0, 0, 0 };                 \
        const char256 j_packed = v_i8_ld_tnsr_b(j_wp, w_q); /* 256 rows at byte m0+jj */ \
        const uchar512 j_u4 = v_convert_u4_to_u8_all_b((uchar256) j_packed, 0, (uchar512) {0}, 1, 0); \
        const char256 j_wlo = (char256) j_u4.v1;  /* element k0+jj     */            \
        const char256 j_whi = (char256) j_u4.v2;  /* element k0+jj+16  */            \
        const char256 j_xl  = v_i8_ld_g(gen_addr(xi_lo, x_q)); /* q_x[k0+jj, col] */ \
        const char256 j_xh  = v_i8_ld_g(gen_addr(xi_hi, x_q)); /* q_x[k0+jj+16, col] */ \
        xi_lo[0] += 1;                                                               \
        xi_hi[0] += 1;                                                               \
        ia = v_i8_mac_x2_zp_b(j_xl, j_wlo, j_xh, j_whi, -8, ia);                     \
    }
                Q4_0_J_STEP(0)  Q4_0_J_STEP(1)  Q4_0_J_STEP(2)  Q4_0_J_STEP(3)
                Q4_0_J_STEP(4)  Q4_0_J_STEP(5)  Q4_0_J_STEP(6)  Q4_0_J_STEP(7)
                Q4_0_J_STEP(8)  Q4_0_J_STEP(9)  Q4_0_J_STEP(10) Q4_0_J_STEP(11)
                Q4_0_J_STEP(12) Q4_0_J_STEP(13) Q4_0_J_STEP(14) Q4_0_J_STEP(15)
#undef Q4_0_J_STEP

                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);
                float128 bs_lo; bs_lo.v1 = bs.v1; bs_lo.v2 = bs.v2;
                float128 bs_hi; bs_hi.v1 = bs.v3; bs_hi.v2 = bs.v4;
                acc_lo = v_f32_mac_x2_b(v_f32_mul_x2_b(bs_lo, wl.v1, wl.v2), xs, xs, acc_lo);
                acc_hi = v_f32_mac_x2_b(v_f32_mul_x2_b(bs_hi, wh.v1, wh.v2), xs, xs, acc_hi);
            }

            // dst[row, slot]; the tensor unit clips stores at dims[0] = N
            const int5 o0 = { row0,       slot, 0, 0, 0 };
            const int5 o1 = { row0 +  64, slot, 0, 0, 0 };
            const int5 o2 = { row0 + 128, slot, 0, 0, 0 };
            const int5 o3 = { row0 + 192, slot, 0, 0, 0 };
            v_f32_st_tnsr(o0, dst, acc_lo.v1);
            v_f32_st_tnsr(o1, dst, acc_lo.v2);
            v_f32_st_tnsr(o2, dst, acc_hi.v1);
            v_f32_st_tnsr(o3, dst, acc_hi.v2);
        }
    }
}
