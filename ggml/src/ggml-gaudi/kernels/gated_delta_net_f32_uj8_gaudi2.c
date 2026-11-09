// gated_delta_net_f32_uj8_gaudi2.c -- h139 unroll-8 candidate body for
// GGML_OP_GATED_DELTA_NET, gate form GDA (g a scalar per (head, token)), K = 1,
// qwen3.5 hybrid delta-net. Same arithmetic and operand order as the shipped
// gated_delta_net_f32_gaudi2.c (the A/B control); only the row-loop structure
// differs: the token pass is written out literally for s_in (t = 0) and s_out
// (t >= 1) so a one-row loop can carry `#pragma unroll 8`. The pragma cannot
// live inside the shipped GDN_TOKEN(SRC) macro -- _Pragma breaks the expansion
// and tpc-clang dies -- which is why the body is duplicated here.
//
// Basis (h21-delta-handover.md / h131, measured on this exact kernel, simulator
// cycles for the whole index space on one TPC):
//
//   1 row/iteration           656,902   (0 spills)
//   2 rows, hand-written      371,206   (0 spills)  <- shipped, the A/B control
//   #pragma unroll 8          327,810   (0 spills)  <- this body (11.8 % fewer)
//   #pragma unroll 16         330,116   (2 spills)
//
// The shipped body stays loadable as the control; this is a separate ELF so the
// card A/B can name both. The cache_invalidate(SW_D) / cache_flush() pair is a
// correctness contract (see the shipped file) and is kept per token pass.
//
//   q,k : {S_v, H_q, T, 1} f32   (may carry fewer heads than v: head h uses
//                                 h % H_q, the op's own repeat contract)
//   v   : {S_v, H,   T, 1} f32
//   g   : {1,   H,   T, 1} f32   beta : {1, H, T, 1} f32
//   s_in : {S_v, S_v, H, 1} f32  (contiguous)
//   attn : {S_v, H,   T, 1} f32  out
//   s_out: {S_v, S_v, H, 1} f32  new state (dst + S_v*H*T)
//
// Per head h and token t the CPU reference is
//
//   S    *= exp(g[h,t])                (S stored transposed: M[j][i] = S[i][j])
//   d[j]  = (v[j,t] - M[j] . k[h,t]) * beta[h,t]
//   M[j] += d[j] * k[h,t]
//   out[j,h,t] = (M[j] . q[h,t]) / sqrt(S_v)
//
// Index space: dim0 = H * GDN_ROW_BLOCKS. Keep GDN_ROW_BLOCKS in sync with the
// dispatch (gaudi-ops.cpp) and the glue (entry_points.cpp).

#include "sync_gaudi2.h"

#define GDN_ROW_BLOCKS 8

void main(tensor q, tensor k, tensor v, tensor g, tensor beta,
          tensor s_in, tensor attn, tensor s_out,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int SV = get_dim_size(s_in, 0);   // 64 or 128
    // h41: the dispatch zeroes trailing extent-1 dims (gaudi_tensor_view), so a
    // one-token launch declares dims[2] == 0 and get_dim_size reads it
    // literally -- without this guard the whole kernel body is skipped at
    // nt=1 and every decode step writes nothing. flash_attn_ext has the same
    // guard for the same reason.
    const int NTw = get_dim_size(v, 2);
    const int NT = NTw > 0 ? NTw : 1;       // tokens
    const int HQ = get_dim_size(q, 1);
    const int HK = get_dim_size(k, 1);
    const int HV = get_dim_size(v, 1);      // heads (attn's flat stride)
    const int RP = SV / GDN_ROW_BLOCKS;     // rows per item

    // out[j,h,t] = (M[j] . q) / sqrt(S_v); rsqrt is the compiler's LUT form
    const float64 inv_sqrt = v_rsqrt_f32((float) SV);

    for (int item = start[0]; item < end[0]; ++item)
    {
        const int h  = item / GDN_ROW_BLOCKS;
        const int b  = item - h * GDN_ROW_BLOCKS;
        const int qh = h % HQ;
        const int kh = h % HK;
        const int r0 = b * RP;
        const int r1 = r0 + RP;

        // first token reads s_in; one row per iteration, unrolled 8x
        if (NT > 0)
        {
            const int t = 0;
            /* h41: token t re-reads the rows token t-1 stored, and the TPC data */
            /* cache is not coherent with its own store queue for that pattern (the */
            /* sim models coherent memory and cannot see it). Same pair the block  */
            /* has carried since h39: invalidate before the loads, flush the       */
            /* stores so the next token's loads miss to memory. Measured: nt=2    */
            /* read the sentinel the fixture left in s_out (max miss ~7.8e3).      */
            cache_invalidate(SW_D);
            const float gt = s_f32_ld_g(gen_addr((int5) {0, h, t, 0, 0}, g));
            const float bt = s_f32_ld_g(gen_addr((int5) {0, h, t, 0, 0}, beta));
            const float64 eg  = v_exp_f32((float64) gt);
            const float64 bet = (float64) bt;

            const float64 q0 = v_f32_ld_tnsr_b((int5) {0,  qh, t, 0, 0}, q);
            const float64 q1 = v_f32_ld_tnsr_b((int5) {64, qh, t, 0, 0}, q);
            const float64 k0 = v_f32_ld_tnsr_b((int5) {0,  kh, t, 0, 0}, k);
            const float64 k1 = v_f32_ld_tnsr_b((int5) {64, kh, t, 0, 0}, k);
            const float64 kq = v_f32_reduce_add(v_f32_mac_b(k0, q0, v_f32_mul_b(k1, q1)));

            #pragma unroll 8
            for (int j = r0; j < r1; ++j)
            {
                const float64 a0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0, j, h, 0, 0}, s_in), eg);
                const float64 a1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j, h, 0, 0}, s_in), eg);

                const float64 mk = v_f32_reduce_add(v_f32_mac_b(a0, k0, v_f32_mul_b(a1, k1)));
                const float64 mq = v_f32_reduce_add(v_f32_mac_b(a0, q0, v_f32_mul_b(a1, q1)));

                const float64 vj = s_f32_ld_g(gen_addr((int5) {j, h, t, 0, 0}, v));
                const float64 d  = v_f32_mul_b(v_f32_sub_b(vj, mk), bet);

                v_f32_st_tnsr((int5) {0, j, h, 0, 0}, s_out, v_f32_mac_b(k0, d, a0));
                v_f32_st_tnsr((int5) {64, j, h, 0, 0}, s_out, v_f32_mac_b(k1, d, a1));

                const float64 o = v_f32_mul_b(v_f32_mac_b(d, kq, mq), inv_sqrt);
                /* h41: the partial store honours only dim0 of its address (measured: */
                /* every (h,t) collapsed onto h=0,t=0), so attn is declared flat and */
                /* indexed flat -- j + SV*h + SV*HV*t is the same memory element.    */
                v_f32_st_tnsr_partial((int5) {j + SV * h + SV * HV * t, 0, 0, 0, 0},
                                      attn, o, 0, 0);
            }
            cache_flush();
        }

        // remaining tokens read s_out; identical one-row unrolled pass
        for (int t = 1; t < NT; ++t)
        {
            /* h41: see the first-token pass above -- invalidate before the loads, */
            /* flush the stores so the next token's loads miss to memory.          */
            cache_invalidate(SW_D);
            const float gt = s_f32_ld_g(gen_addr((int5) {0, h, t, 0, 0}, g));
            const float bt = s_f32_ld_g(gen_addr((int5) {0, h, t, 0, 0}, beta));
            const float64 eg  = v_exp_f32((float64) gt);
            const float64 bet = (float64) bt;

            const float64 q0 = v_f32_ld_tnsr_b((int5) {0,  qh, t, 0, 0}, q);
            const float64 q1 = v_f32_ld_tnsr_b((int5) {64, qh, t, 0, 0}, q);
            const float64 k0 = v_f32_ld_tnsr_b((int5) {0,  kh, t, 0, 0}, k);
            const float64 k1 = v_f32_ld_tnsr_b((int5) {64, kh, t, 0, 0}, k);
            const float64 kq = v_f32_reduce_add(v_f32_mac_b(k0, q0, v_f32_mul_b(k1, q1)));

            #pragma unroll 8
            for (int j = r0; j < r1; ++j)
            {
                const float64 a0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0, j, h, 0, 0}, s_out), eg);
                const float64 a1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j, h, 0, 0}, s_out), eg);

                const float64 mk = v_f32_reduce_add(v_f32_mac_b(a0, k0, v_f32_mul_b(a1, k1)));
                const float64 mq = v_f32_reduce_add(v_f32_mac_b(a0, q0, v_f32_mul_b(a1, q1)));

                const float64 vj = s_f32_ld_g(gen_addr((int5) {j, h, t, 0, 0}, v));
                const float64 d  = v_f32_mul_b(v_f32_sub_b(vj, mk), bet);

                v_f32_st_tnsr((int5) {0, j, h, 0, 0}, s_out, v_f32_mac_b(k0, d, a0));
                v_f32_st_tnsr((int5) {64, j, h, 0, 0}, s_out, v_f32_mac_b(k1, d, a1));

                const float64 o = v_f32_mul_b(v_f32_mac_b(d, kq, mq), inv_sqrt);
                /* h41: flat partial store, same element as {j, h, t}. */
                v_f32_st_tnsr_partial((int5) {j + SV * h + SV * HV * t, 0, 0, 0, 0},
                                      attn, o, 0, 0);
            }
            cache_flush();
        }
    }

}
