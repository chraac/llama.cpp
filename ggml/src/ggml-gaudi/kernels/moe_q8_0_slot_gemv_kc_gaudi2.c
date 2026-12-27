// moe_q8_0_slot_gemv_kc_gaudi2.c — h1458: fused device-routed MoE decode GEMV
// for Q8_0 expert weights read from a contiguous per-tensor natural-plane
// arena; the Q8_0 sibling of moe_q4_0_slot_gemv_kc_gaudi2.c (own ELF,
// selected by GGML_GAUDI_MOE_SLOT_QUANT_Q8, default ON, exactly "0" off). One
// fixed-grid launch per MUL_MAT_ID op at
// n_tok == 1 computes every routing slot's expert slice; ids are read on the
// device and each slot writes straight into its dst column.
//
//   slot s: e = ids[s]  (e < 0 or e >= n_as -> the slot's rows are +0.0)
//           col = s % b_rows
//           dst[r, s] = dense Q8_0 GEMV of slice e and activation column col
//
// Tensor ABI (dims FCD-first; explicit strides in elements unless noted):
//   x_q  : {K, b_rows}             int8 activation, K contiguous per column
//   x_d  : {K/32, b_rows}          f32 block scales, dense {1, K/32}
//   w_q  : {wq_plane_bytes, n_as}  packed Q8_0 int8 plane arena, strides {1,
//                                  wq_plane_bytes}; slice e at e*plane_bytes
//   w_d  : {wd_plane_elems, n_as}  fp16 scale plane arena, strides {1,
//                                  wd_plane_elems}; slice e at e*plane_elems
//   ids  : {n_used}                i32 expert id per slot, stride nb[0]/4
//   dst  : {N, n_used}             f32 ggml [N, n_used, 1] output; slot s is
//                                  column s (element offset s*N)
//   mailbox, dep_idx, word         launcher sync records (h29, sync_gaudi2.h)
//
// Index space: dim0 = n_used * (N_pad/256), dim1 = 1. Item `it` is slot-major:
// slot = it / nrb, rb = it % nrb, row0 = rb * 256. One item owns one 256-row
// block of one slot's expert plane. N must be a multiple of 256 (the predicate
// requires it), so nrb = N/256 = the padded plane's row blocks.
//
// The arithmetic is the shipped dense Q8_0 decode body gemv_q8_0_lanes_c's,
// verbatim per (row block, slot): ascending 32-element block loop, x_d read in
// 64-block groups (one 64-lane f32 tensor read per group plus a runtime lane
// broadcast that returns the block's own scale bits), 16 unrolled k-pair steps
// (four j steps per group), the x2 i8 MAC with no zero point
// (v_i8_mac_x2_b, restoring natural row order), int32 block sum converted to
// f32, row scale = fp16 -> f32 SW_LINEAR, and
// acc = fma((block_sum * row_scale), x_scale, acc). The plane address is the
// dense body's flat byte index (j_ka*NP + row0 inside slice e; NP = w_d plane
// elements / B); w_d is at b*NP + row inside slice e.
//
// Skipped slots: e < 0 writes +0.0 to the slot's rows. e >= n_as is treated
// the same way (defensive: the router cannot emit one and the host path
// refuses it, but a device kernel must not read out of the plane).
//
// h1458: the host twin (tests/test-gaudi-moe-q8-slot-twin.cpp) compiles this
// same source and gemv_q8_0_lanes_c_gaudi2.c under GAUDI_H1441_HOST_TWIN and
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
            float64 acc0 = 0.0f;  // rows row0 +   0 ..  63
            float64 acc1 = 0.0f;  // rows row0 +  64 .. 127
            float64 acc2 = 0.0f;  // rows row0 + 128 .. 191
            float64 acc3 = 0.0f;  // rows row0 + 192 .. 255

            // the dense C body's group header: one 256-B tensor read of x_d
            // serves the next 64 blocks; lane (b - b0) is broadcast per block.
            for (int g = 0; g < (B + 63) >> 6; ++g)
            {
                const int b0 = g << 6;
                const int5 gr = { b0, col, 0, 0, 0 };
                const float64 xrow = v_f32_ld_tnsr_b(gr, x_d);
                const int bhi = (b0 + 64 < B) ? (b0 + 64) : B;

                for (int b = b0; b < bhi; ++b)
                {
                    const int k0 = b * 32;

                    // per-row weight scale for this block (two 128-lane f16
                    // loads), inside slice e: coordinate {b*NP + row, e}
                    const int5 sd0 = { b * NP + row0,       e, 0, 0, 0 };
                    const int5 sd1 = { b * NP + row0 + 128, e, 0, 0, 0 };
                    const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                    const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

                    // activation block scale: a lane broadcast of the held row
                    const float64 xs = v_broadcast_element_f32(xrow, b - b0);

                    int256 ia = {0, 0, 0, 0};

                    // the dense C body's K2 body, verbatim per slot column
#define Q8_0_J_STEP(jj)                                                       \
    {                                                                         \
        const int  j_ka = k0 + 2 * (jj);                                      \
        const int  j_kb = j_ka + 1;                                           \
        const int5 j_xa = { j_ka, col, 0, 0, 0 };                             \
        const int5 j_xc = { j_kb, col, 0, 0, 0 };                             \
        const int5 j_wa = { j_ka * NP + row0, e, 0, 0, 0 };                   \
        const int5 j_wc = { j_kb * NP + row0, e, 0, 0, 0 };                   \
        const char256 j_xv0 = v_i8_ld_g(gen_addr(j_xa, x_q));                 \
        const char256 j_wv0 = v_i8_ld_tnsr_b(j_wa, w_q);                      \
        const char256 j_xv1 = v_i8_ld_g(gen_addr(j_xc, x_q));                 \
        const char256 j_wv1 = v_i8_ld_tnsr_b(j_wc, w_q);                      \
        ia = v_i8_mac_x2_b(j_xv0, j_wv0, j_xv1, j_wv1, ia);                   \
    }
                    for (int j = 0; j < 16; j += 4)
                    {
                        Q8_0_J_STEP(j + 0)
                        Q8_0_J_STEP(j + 1)
                        Q8_0_J_STEP(j + 2)
                        Q8_0_J_STEP(j + 3)
                    }
#undef Q8_0_J_STEP

                    const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);
                    acc0 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs, acc0);
                    acc1 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs, acc1);
                    acc2 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs, acc2);
                    acc3 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs, acc3);
                }
            }  // group header

            // dst[row, slot]; the tensor unit clips stores at dims[0] = N
            const int5 o0 = { row0,       slot, 0, 0, 0 };
            const int5 o1 = { row0 +  64, slot, 0, 0, 0 };
            const int5 o2 = { row0 + 128, slot, 0, 0, 0 };
            const int5 o3 = { row0 + 192, slot, 0, 0, 0 };
            v_f32_st_tnsr(o0, dst, acc0);
            v_f32_st_tnsr(o1, dst, acc1);
            v_f32_st_tnsr(o2, dst, acc2);
            v_f32_st_tnsr(o3, dst, acc3);
        }
    }
}
