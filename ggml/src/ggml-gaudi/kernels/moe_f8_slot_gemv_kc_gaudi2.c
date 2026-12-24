// moe_f8_slot_gemv_kc_gaudi2.c — h1450 route C (K-contiguous alternative):
// fused device-routed MoE decode GEMV for FP8 E4M3 (fp8_143) expert weights
// read directly from the existing MME expert plane, which is [n_as][N][K]
// with K contiguous per row. No second N-fastest TPC plane is needed.
//
// One fixed-grid launch per F8 MUL_MAT_ID op at n_tok == 1 computes every
// routing slot's expert slice. Expert ids are read on the device, each row's
// dot product runs over the K-contiguous row, the scale epilogue is folded in,
// and every (slot, row) result is stored straight into dst:
//
//   slot s: e = ids[s]  (e < 0 or e >= n_as -> the slot's rows are +0.0)
//           col = s % b_rows
//           dst[r, s] = (sum_k decode_fp8_143(w_e[r, k]) * decode_fp8_143(x[k, col]))
//                       * ((w_scale_e[r] * row_mult_e[r]) * x_scale[col])
//
// Tensor ABI (dims FCD-first; tight strides unless noted):
//   x_q      : {K, b_rows}      fp8_143 activation bytes, K contiguous per column
//   w_q      : {K, N, n_as}     fp8_143 MME expert plane, row r of expert e at
//                               byte ((size_t) e * N + r) * K; K contiguous per
//                               row; strides {1, K, N*K}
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
// Index space: dim0 = n_used * N items (4096 gate/up at N = 512, 16384 down at
// N = 2048), dim1 = 1. Item `it` is slot-major: slot = it / N, row = it % N.
// One item owns one output row (row, slot) of one expert slice.
//
// Arithmetic: the shipped dense F8 GEMV body's fp8 MAC, unchanged in kind and
// scale order. Each K chunk of 256 bytes loads the row's weight bytes and the
// activation column's bytes with `v_f8_ld_tnsr_b` and accumulates their
// lane-wise fp8_143 products into a 256-lane f32 accumulator with
// `v_f8_mac_acc32_b` (mac.f8_143 acc_fp32: 256 exact fp8 products, one f32
// rounding per chunk). The 4x64 accumulator fields are combined lane-wise
// (v1+v2)+(v3+v4) and reduced by one v_f32_reduce_add (64-lane broadcast sum),
// so the K-chunk accumulation order and the 64-lane reduction tree differ from
// the N-fastest body's four-accumulator row sum: the result is a deterministic
// f32 dot in this body's own order, close to but not bit-identical to the
// N-fastest body (the host twin reports the measured difference). The scale
// product is ((w_scale * row_mult) * x_scale) and one p * s multiply per row.
//
// K tails: the loop steps by 256 and the last load's lanes past K read the
// tensor descriptor's padding value 0, so a non-multiple K needs no tail loop.
//
// Skipped slots: e < 0 writes +0.0 to the slot's rows. e >= n_as is treated the
// same way (defensive: the router cannot emit one and the host path refuses it,
// but a device kernel must not read out of the plane).
//
// h1450: the host twin (tests/test-gaudi-moe-f8-slot-twin-kc.cpp) compiles this
// same source with the TPC intrinsics swapped under GAUDI_H1441_HOST_TWIN.

#if defined(GAUDI_H1441_HOST_TWIN)
#include "../tests/h1441-host-twin-shim.h"
#else
#include "sync_gaudi2.h"
#endif

#define F8_SLOT_KC_CHUNK 256

void main(tensor x_q, tensor w_q, tensor w_scale, tensor row_mult, tensor x_scale, tensor ids, tensor dst,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int  K      = get_dim_size(x_q, 0);
    const int  b_rows = get_dim_size(x_q, 1);
    const int  N      = get_dim_size(dst, 0);
    const int  n_as   = get_dim_size(w_q, 2);
    const int  wd     = get_dim_size(w_scale, 0);
    const bool wsc    = (wd == 1);
    const bool wsp    = wsc && (get_dim_size(w_scale, 1) > 1);
    const bool xsc    = (get_dim_size(x_scale, 0) == 1);

    int it   = start[0];
    int slot = it / N;
    int row  = it % N;
    int col  = slot % b_rows;

    for (; it < end[0]; ++it)
    {
        const int e = s_i32_ld_g(gen_addr((int5) { slot, 0, 0, 0, 0 }, ids));

        if (e < 0 || e >= n_as)
        {
            // skipped (or defensive out-of-range) slot: +0.0 for this row
            const float64 zero = (float64) 0;
            v_f32_st_tnsr_partial((int5) { row, slot, 0, 0, 0 }, dst, zero, 0, 0);
        }
        else
        {
            float256 acc = { 0 };
            for (int k = 0; k < K; k += F8_SLOT_KC_CHUNK)
            {
                const minifloat256 jw = v_f8_ld_tnsr_b((int5) { k, row, e, 0, 0 }, w_q);
                const minifloat256 jx = v_f8_ld_tnsr_b((int5) { k, col, 0, 0, 0 }, x_q);
                acc = v_f8_mac_acc32_b(jw, jx, acc, 0, 1, 0);
            }

            // 4x64 accumulator fields -> one 64-lane vector -> one reduce_add
            const float64 q01 = v_f32_add_b(acc.v1, acc.v2);
            const float64 q23 = v_f32_add_b(acc.v3, acc.v4);
            const float64 p   = v_f32_reduce_add(v_f32_add_b(q01, q23));

            float64 ws;
            if (wsc)
            {
                // scalar weight scale: every row uses ws0 (the epilogue's form)
                ws = v_f32_ld_g(gen_addr((int5) { 0, wsp ? e : 0, 0, 0, 0 }, w_scale));
            }
            else
            {
                ws = v_f32_ld_g(gen_addr((int5) { row, e, 0, 0, 0 }, w_scale));
            }
            const float64 rm = v_f32_ld_g(gen_addr((int5) { row, e, 0, 0, 0 }, row_mult));
            const float64 xs = v_f32_ld_g(gen_addr((int5) { xsc ? 0 : col, 0, 0, 0, 0 }, x_scale));

            // hoisted per-row combined scale: (w_scale * row_mult) * x_scale
            const float64 s = v_f32_mul_b(v_f32_mul_b(ws, rm), xs);

            v_f32_st_tnsr_partial((int5) { row, slot, 0, 0, 0 }, dst, v_f32_mul_b(p, s), 0, 0);
        }

        if (++row == N)
        {
            row = 0;
            ++slot;
            col = slot % b_rows;
        }
    }
}
