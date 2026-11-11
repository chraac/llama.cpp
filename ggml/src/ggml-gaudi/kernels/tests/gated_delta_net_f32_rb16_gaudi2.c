// gated_delta_net_f32_rb16_gaudi2.c — h171 PROBE body.
//
// Copy of gated_delta_net_f32_gaudi2.c with exactly one change: GDN_ROW_BLOCKS
// is 16 instead of 8 (so RP = SV / 16 and dim0 = H * 16). Rows are independent,
// so the recurrence is unchanged; this is a row-decomposition A/B body.
// Selected by GGML_GAUDI_GDN_KERNEL=ggml_gated_delta_net_f32_rb16; the
// gaudi-ops.cpp probe seam sets index_space[0] = hv * 16 for that name.
//
// GGML_OP_GATED_DELTA_NET, gate form GDA
// (g a scalar per (head, token)), K = 1, qwen3.5 hybrid delta-net.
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
// Two shape decisions come from the measured item-count curve (K27: the same
// kernel at 16 work items moves 311 GB/s, at 256 items 576), not from a paper
// estimate:
//
//   * the state plane is split into GDN_ROW_BLOCKS row ranges per head, so a
//     decode launch has H*GDN_ROW_BLOCKS items instead of H and every TPC holds several
//     independent row streams. Rows are independent (the update is per row),
//     so the split does not change the recurrence.
//   * out = M.q + d.(k.q): the second dot reads the row *before* the update,
//     so both reductions are independent and the per-row chain has one reduce
//     in it rather than two. k.q is a per-(head, token) constant.
//
// The row loop is written out two rows per iteration. That is where the
// register file ends: four rows is 16 % faster in the simulator but spills six
// vectors to VLM, and the spill store is scheduled in the same bundle as the
// load that fills it (the h14 stale-spill trap). The compiler's
// `#pragma unroll 8` on a one-row loop is better still (327,810 vs 371,206
// cycles, no spills) but cannot live inside the token macro -- `_Pragma` there
// breaks the expansion and tpc-clang dies -- so it needs the body written out
// for s_in and s_out separately. Not worth it while the launch, not this
// kernel, is the cost (plans/h21-delta-handover.md).
//
// Index space: dim0 = H * GDN_ROW_BLOCKS. Keep GDN_ROW_BLOCKS in sync with the
// dispatch (gaudi-ops.cpp) and the glue (entry_points.cpp).

#include "sync_gaudi2.h"

#define GDN_ROW_BLOCKS 16

// one token's pass over this item's row range; SRC is s_in on the first token
// and s_out after it (the recurrence is sequential in t)
#define GDN_TOKEN(SRC)                                                                        \
    {                                                                                         \
        /* h41: token t re-reads the rows token t-1 stored, and the TPC data */               \
        /* cache is not coherent with its own store queue for that pattern (the */            \
        /* sim models coherent memory and cannot see it). Same pair the block  */             \
        /* has carried since h39: invalidate before the loads, flush the       */              \
        /* stores so the next token's loads miss to memory. Measured: nt=2    */              \
        /* read the sentinel the fixture left in s_out (max miss ~7.8e3).      */              \
        cache_invalidate(SW_D);                                                               \
        const float gt = s_f32_ld_g(gen_addr((int5) {0, h, t, 0, 0}, g));                     \
        const float bt = s_f32_ld_g(gen_addr((int5) {0, h, t, 0, 0}, beta));                  \
        const float64 eg  = v_exp_f32((float64) gt);                                          \
        const float64 bet = (float64) bt;                                                     \
                                                                                              \
        const float64 q0 = v_f32_ld_tnsr_b((int5) {0,  qh, t, 0, 0}, q);                      \
        const float64 q1 = v_f32_ld_tnsr_b((int5) {64, qh, t, 0, 0}, q);                      \
        const float64 k0 = v_f32_ld_tnsr_b((int5) {0,  kh, t, 0, 0}, k);                      \
        const float64 k1 = v_f32_ld_tnsr_b((int5) {64, kh, t, 0, 0}, k);                      \
        const float64 kq = v_f32_reduce_add(v_f32_mac_b(k0, q0, v_f32_mul_b(k1, q1)));        \
                                                                                              \
        for (int j = r0; j < r1; j += 2)                                                      \
        {                                                                                     \
            const float64 a0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  j, h, 0, 0}, SRC), eg);\
            const float64 a1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j, h, 0, 0}, SRC), eg);\
            const float64 b0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  j + 1, h, 0, 0}, SRC), eg);\
            const float64 b1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j + 1, h, 0, 0}, SRC), eg);\
                                                                                              \
            const float64 mka = v_f32_reduce_add(v_f32_mac_b(a0, k0, v_f32_mul_b(a1, k1)));   \
            const float64 mqa = v_f32_reduce_add(v_f32_mac_b(a0, q0, v_f32_mul_b(a1, q1)));   \
            const float64 mkb = v_f32_reduce_add(v_f32_mac_b(b0, k0, v_f32_mul_b(b1, k1)));   \
            const float64 mqb = v_f32_reduce_add(v_f32_mac_b(b0, q0, v_f32_mul_b(b1, q1)));   \
                                                                                              \
            const float64 vja = s_f32_ld_g(gen_addr((int5) {j, h, t, 0, 0}, v));              \
            const float64 vjb = s_f32_ld_g(gen_addr((int5) {j + 1, h, t, 0, 0}, v));          \
            const float64 da  = v_f32_mul_b(v_f32_sub_b(vja, mka), bet);                      \
            const float64 db  = v_f32_mul_b(v_f32_sub_b(vjb, mkb), bet);                      \
                                                                                              \
            v_f32_st_tnsr((int5) {0,  j, h, 0, 0}, s_out, v_f32_mac_b(k0, da, a0));           \
            v_f32_st_tnsr((int5) {64, j, h, 0, 0}, s_out, v_f32_mac_b(k1, da, a1));           \
            v_f32_st_tnsr((int5) {0,  j + 1, h, 0, 0}, s_out, v_f32_mac_b(k0, db, b0));       \
            v_f32_st_tnsr((int5) {64, j + 1, h, 0, 0}, s_out, v_f32_mac_b(k1, db, b1));       \
                                                                                              \
            const float64 oa = v_f32_mul_b(v_f32_mac_b(da, kq, mqa), inv_sqrt);               \
            const float64 ob = v_f32_mul_b(v_f32_mac_b(db, kq, mqb), inv_sqrt);               \
            /* h41: the partial store honours only dim0 of its address (measured: */          \
            /* every (h,t) collapsed onto h=0,t=0), so attn is declared flat and */           \
            /* indexed flat -- j + SV*h + SV*HV*t is the same memory element.    */           \
            v_f32_st_tnsr_partial((int5) {j + SV * h + SV * HV * t, 0, 0, 0, 0},               \
                                  attn, oa, 0, 0);                                            \
            v_f32_st_tnsr_partial((int5) {j + 1 + SV * h + SV * HV * t, 0, 0, 0, 0},           \
                                  attn, ob, 0, 0);                                            \
        }                                                                                     \
        cache_flush();                                                                        \
    }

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

        if (NT > 0)
        {
            int t = 0;
            GDN_TOKEN(s_in);
        }
        for (int t = 1; t < NT; ++t)
        {
            GDN_TOKEN(s_out);
        }
    }

}
