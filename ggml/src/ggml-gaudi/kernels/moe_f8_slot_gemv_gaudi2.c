// moe_f8_slot_gemv_gaudi2.c — h1450 route C: fused device-routed MoE decode
// GEMV for FP8 E4M3 (fp8_143) expert weights on the N-fastest TPC plane.
//
// One fixed-grid launch per F8 MUL_MAT_ID op at n_tok == 1 computes every
// routing slot's expert slice. The expert ids are read on the device, each
// slot's rows are written straight into its destination slot, and no weight
// copy or scatter launch is needed:
//
//   slot s: e = ids[s]  (e < 0 or e >= n_as -> the slot's rows are +0.0)
//           col = s % b_rows
//           dst[r, s] = (sum_k decode_fp8_143(w_e[r, k]) * decode_fp8_143(x[k, col]))
//                       * ((w_scale_e[r] * row_mult_e[r]) * x_scale[col])
//
// Tensor ABI (dims FCD-first; tight strides unless noted):
//   x_q      : {K, b_rows}      fp8_143 activation bytes, K contiguous per column
//   w_q      : {NP, K, n_as}    fp8_143 expert-plane image, N-fastest 4-way
//                               row-interleaved per expert (expert e at byte
//                               e*NP*K; NP = pad256(N)); the descriptor walks
//                               rows r = block*256 .. block*256+255 along dim0
//   w_scale  : {N, n_as}        f32 per-channel-expert weight scale (dim1 stride
//                               = the scale table's expert stride). Also admits
//                               {1, n_as} per-expert scalars or {1, 1} one
//                               shared scalar, like the dense F8 GEMV body.
//   row_mult : {N, n_as}        f32 rule-A row factor per expert
//   x_scale  : {b_rows}         f32 per-column activation scale (or {1} one
//                               shared scalar)
//   ids      : {n_used}         i32 expert id per slot
//   dst      : {N, n_used}      f32 ggml [N, n_used, 1] output: slot s is
//                               column s (row offset s*N in the flat buffer)
//   mailbox, dep_idx, word      launcher sync records (h29, sync_gaudi2.h)
//
// Index space: dim0 = n_used * (NP / 256) items (n_used * (N / 256) on both
// real shapes, N = 512 / 2048: 16 for gate/up, 64 for down), dim1 = 1. Item
// `it` is slot = it / blocks, block = it % blocks (slot-major), blocks =
// NP / 256. Block `block` owns output rows block*256 .. block*256+255 of the
// slot (stores clip to dst's dim0 on a row tail), and the plane rows
// block*256 .. of the slot's expert slice.
//
// Arithmetic is the shipped dense F8 GEMV body's, unchanged in order: the
// same 8-unrolled four-accumulator K loop (a0..a3), the same tail loop, the
// same ((w_scale * row_mult) * x_scale) scale product and one p * s multiply
// per output row. The slot, expert and block change only the load/store
// addresses, so a slot's result is bit-identical to ggml_gemv_f8_e4m3_lanes
// run on that expert's plane, column and scales (h1404 dense body).
//
// Skipped slots: e < 0 writes +0.0 to the slot's rows. e >= n_as is treated
// the same way (defensive: the router cannot emit one and the host path
// refuses it, but a device kernel must not read out of the plane).
//
// h1450: the host twin (tests/test-gaudi-moe-f8-slot-twin.cpp) compiles this
// same source with the TPC intrinsics swapped under GAUDI_H1441_HOST_TWIN.

#if defined(GAUDI_H1441_HOST_TWIN)
#include "../tests/h1441-host-twin-shim.h"
#else
#include "sync_gaudi2.h"
#endif

#define F8_SLOT_GEMV_ROWS 256

// one k step: 256-row fp8 weight load of the slot's expert + broadcast
// activation byte of the slot's column + fp8 MAC (the dense body's step)
#define F8_SLOT_KSTEP(j, acc)                                                                    \
    do                                                                                           \
    {                                                                                            \
        const minifloat256 jw = v_f8_ld_tnsr_b((int5) { row0, k + (j), e, 0, 0 }, w_q);          \
        const minifloat256 jx = v_f8_ld_g(gen_addr((int5) { k + (j), col, 0, 0, 0 }, x_q));      \
        acc = v_f8_mac_acc32_b(jw, jx, acc, 0, 1, 0);                                            \
    } while (0)

void main(tensor x_q, tensor w_q, tensor w_scale, tensor row_mult, tensor x_scale, tensor ids, tensor dst,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int  K      = get_dim_size(x_q, 0);
    const int  b_rows = get_dim_size(x_q, 1);
    const int  blocks = get_dim_size(w_q, 0) / F8_SLOT_GEMV_ROWS;
    const int  n_as   = get_dim_size(w_q, 2);
    const int  wd     = get_dim_size(w_scale, 0);
    const bool wsc    = (wd == 1);
    const bool wsp    = wsc && (get_dim_size(w_scale, 1) > 1);
    const bool xsc    = (get_dim_size(x_scale, 0) == 1);

    int it    = start[0];
    int slot  = it / blocks;
    int block = it % blocks;

    for (; it < end[0]; ++it)
    {
        const int e    = s_i32_ld_g(gen_addr((int5) { slot, 0, 0, 0, 0 }, ids));
        const int row0 = block * F8_SLOT_GEMV_ROWS;

        if (e < 0 || e >= n_as)
        {
            // skipped (or defensive out-of-range) slot: +0.0 for every row
            const float64 zero = (float64) 0;
            v_f32_st_tnsr((int5) { row0, slot, 0, 0, 0 }, dst, zero);
            v_f32_st_tnsr((int5) { row0 + 64, slot, 0, 0, 0 }, dst, zero);
            v_f32_st_tnsr((int5) { row0 + 128, slot, 0, 0, 0 }, dst, zero);
            v_f32_st_tnsr((int5) { row0 + 192, slot, 0, 0, 0 }, dst, zero);
        }
        else
        {
            const int col = slot % b_rows;

            float256 a0 = { 0 };
            float256 a1 = { 0 };
            float256 a2 = { 0 };
            float256 a3 = { 0 };

            int k = 0;
            for (; k + 7 < K; k += 8)
            {
                F8_SLOT_KSTEP(0, a0);
                F8_SLOT_KSTEP(1, a1);
                F8_SLOT_KSTEP(2, a2);
                F8_SLOT_KSTEP(3, a3);
                F8_SLOT_KSTEP(4, a0);
                F8_SLOT_KSTEP(5, a1);
                F8_SLOT_KSTEP(6, a2);
                F8_SLOT_KSTEP(7, a3);
            }
            for (; k < K; ++k)
            {
                F8_SLOT_KSTEP(0, a0);
            }

            const float64 p0 = v_f32_add_b(v_f32_add_b(a0.v1, a1.v1), v_f32_add_b(a2.v1, a3.v1));
            const float64 p1 = v_f32_add_b(v_f32_add_b(a0.v2, a1.v2), v_f32_add_b(a2.v2, a3.v2));
            const float64 p2 = v_f32_add_b(v_f32_add_b(a0.v3, a1.v3), v_f32_add_b(a2.v3, a3.v3));
            const float64 p3 = v_f32_add_b(v_f32_add_b(a0.v4, a1.v4), v_f32_add_b(a2.v4, a3.v4));

            float64 ws0_l, ws1_l, ws2_l, ws3_l;
            if (wsc)
            {
                // scalar weight scale: every lane uses ws0 (the epilogue's form)
                const float64 ws0 = v_f32_ld_g(gen_addr((int5) { 0, wsp ? e : 0, 0, 0, 0 }, w_scale));
                ws0_l = ws0;
                ws1_l = ws0;
                ws2_l = ws0;
                ws3_l = ws0;
            }
            else
            {
                ws0_l = v_f32_ld_tnsr_b((int5) { row0, e, 0, 0, 0 }, w_scale);
                ws1_l = v_f32_ld_tnsr_b((int5) { row0 + 64, e, 0, 0, 0 }, w_scale);
                ws2_l = v_f32_ld_tnsr_b((int5) { row0 + 128, e, 0, 0, 0 }, w_scale);
                ws3_l = v_f32_ld_tnsr_b((int5) { row0 + 192, e, 0, 0, 0 }, w_scale);
            }
            const float64 rm0 = v_f32_ld_tnsr_b((int5) { row0, e, 0, 0, 0 }, row_mult);
            const float64 rm1 = v_f32_ld_tnsr_b((int5) { row0 + 64, e, 0, 0, 0 }, row_mult);
            const float64 rm2 = v_f32_ld_tnsr_b((int5) { row0 + 128, e, 0, 0, 0 }, row_mult);
            const float64 rm3 = v_f32_ld_tnsr_b((int5) { row0 + 192, e, 0, 0, 0 }, row_mult);
            const float64 xs  = v_f32_ld_g(gen_addr((int5) { xsc ? 0 : col, 0, 0, 0, 0 }, x_scale));

            // hoisted per-row combined scale: (w_scale * row_mult) * x_scale
            const float64 s0 = v_f32_mul_b(v_f32_mul_b(ws0_l, rm0), xs);
            const float64 s1 = v_f32_mul_b(v_f32_mul_b(ws1_l, rm1), xs);
            const float64 s2 = v_f32_mul_b(v_f32_mul_b(ws2_l, rm2), xs);
            const float64 s3 = v_f32_mul_b(v_f32_mul_b(ws3_l, rm3), xs);

            v_f32_st_tnsr((int5) { row0, slot, 0, 0, 0 }, dst, v_f32_mul_b(p0, s0));
            v_f32_st_tnsr((int5) { row0 + 64, slot, 0, 0, 0 }, dst, v_f32_mul_b(p1, s1));
            v_f32_st_tnsr((int5) { row0 + 128, slot, 0, 0, 0 }, dst, v_f32_mul_b(p2, s2));
            v_f32_st_tnsr((int5) { row0 + 192, slot, 0, 0, 0 }, dst, v_f32_mul_b(p3, s3));
        }

        ++block;
        if (block == blocks)
        {
            block = 0;
            ++slot;
        }
    }
}
