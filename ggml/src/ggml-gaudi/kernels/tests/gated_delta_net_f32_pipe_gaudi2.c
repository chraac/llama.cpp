// gated_delta_net_f32_pipe_gaudi2.c - GGML_OP_GATED_DELTA_NET, gate form GDA,
// K = 1, qwen3.5 hybrid delta-net: the h190 cross-token q/k load pipeline.
//
// PROBE / OPT-IN body. Selected inline by
//   GGML_GAUDI_GDN_KERNEL=ggml_gated_delta_net_f32_pipe
// The shipped default is unchanged (ggml_gated_delta_net_f32). It is compiled
// from kernels/tests/ because it is an alternative schedule of the shipped
// 2-block body, not a new op lowering.
//
// Basis: the SHIPPED gated_delta_net_f32_gaudi2.c (GDN_ROW_BLOCKS 2) verbatim.
// The row loop, the kq reduce, the 8 state stores, the 4 partial attn stores
// and every f32 op are unchanged; the ONLY difference is when the four
// per-token q/k v_f32_ld_tnsr_b issue:
//
//   shipped: load q/k(t) -> kq(t) -> row loop(t) -> flush
//   pipe   : q/k(t) was loaded two tokens earlier; iteration t prefetches
//            q/k(t+2) into a third buffer and rotates a<-b<-c after the flush
//
// TWO-deep, not one-deep: tpc-clang 2.7.33 rotates the token loop and sinks a
// loop-carried prefetch into the latch (after the row loop). A one-deep (t+1)
// prefetch therefore lands only ~15 cw ahead of its kq consumer (h190
// Falsifier A: A, C, A1g all emit the loads after the row-loop exit). At two
// deep the latch load is consumed by token t+2's kq, with a full row loop and a
// full token body in between, so the load latency overlaps row work.
//
// Single-file gate (tpc-clang 2.7.33, -O2 -mllvm -spill-count): 34 VRF,
// 0 VLM / 0 SLM. Row loop 136 cw in the t=0 body and 137 cw in the pipelined
// body (one extra address-setup word; VPU 113, 8 ld_tnsr, 8 st_tnsr + 4
// st_tnsr_partial, four reduce_x2_add are identical to the shipped body).
//
// Correctness: the prefetch index is clamped to NT-1, so the last two
// iterations re-load the last token and no load reads past dim 2. The loaded
// values and their use are bit-identical to the shipped body.

#include "sync_gaudi2.h"

#define GDN_ROW_BLOCKS 2

#define GDN_QLOAD(Q0, Q1, K0, K1, T)                                              \
    {                                                                             \
        Q0 = v_f32_ld_tnsr_b((int5) {0,  qh, T, 0, 0}, q);                        \
        Q1 = v_f32_ld_tnsr_b((int5) {64, qh, T, 0, 0}, q);                        \
        K0 = v_f32_ld_tnsr_b((int5) {0,  kh, T, 0, 0}, k);                        \
        K1 = v_f32_ld_tnsr_b((int5) {64, kh, T, 0, 0}, k);                        \
    }

#define GDN_BODY(SRC, Q0, Q1, K0, K1, T)                                              \
    {                                                                                 \
        const float gt = s_f32_ld_g(gen_addr((int5) {0, h, T, 0, 0}, g));             \
        const float bt = s_f32_ld_g(gen_addr((int5) {0, h, T, 0, 0}, beta));          \
        const float64 eg  = v_exp_f32((float64) gt);                                  \
        const float64 bet = (float64) bt;                                             \
        const float64 kq = v_f32_reduce_add(v_f32_mac_b(K0, Q0, v_f32_mul_b(K1, Q1)));\
                                                                                      \
        for (int j = r0; j < r1; j += 4)                                              \
        {                                                                             \
            const float64 a0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  j, h, 0, 0}, SRC), eg);\
            const float64 a1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j, h, 0, 0}, SRC), eg);\
            const float64 b0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  j + 1, h, 0, 0}, SRC), eg);\
            const float64 b1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j + 1, h, 0, 0}, SRC), eg);\
            const float64 c0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  j + 2, h, 0, 0}, SRC), eg);\
            const float64 c1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j + 2, h, 0, 0}, SRC), eg);\
            const float64 d0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  j + 3, h, 0, 0}, SRC), eg);\
            const float64 d1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j + 3, h, 0, 0}, SRC), eg);\
                                                                                          \
            const float128 mkqa = v_f32_reduce_x2_add(                                     \
                v_f32_mac_b(a0, K0, v_f32_mul_b(a1, K1)),                                  \
                v_f32_mac_b(a0, Q0, v_f32_mul_b(a1, Q1)));                                 \
            const float128 mkqb = v_f32_reduce_x2_add(                                     \
                v_f32_mac_b(b0, K0, v_f32_mul_b(b1, K1)),                                  \
                v_f32_mac_b(b0, Q0, v_f32_mul_b(b1, Q1)));                                 \
            const float128 mkqc = v_f32_reduce_x2_add(                                     \
                v_f32_mac_b(c0, K0, v_f32_mul_b(c1, K1)),                                  \
                v_f32_mac_b(c0, Q0, v_f32_mul_b(c1, Q1)));                                 \
            const float128 mkqd = v_f32_reduce_x2_add(                                     \
                v_f32_mac_b(d0, K0, v_f32_mul_b(d1, K1)),                                  \
                v_f32_mac_b(d0, Q0, v_f32_mul_b(d1, Q1)));                                 \
            const float64 mka = mkqa.v1;                                                   \
            const float64 mqa = mkqa.v2;                                                   \
            const float64 mkb = mkqb.v1;                                                   \
            const float64 mqb = mkqb.v2;                                                   \
            const float64 mkc = mkqc.v1;                                                   \
            const float64 mqc = mkqc.v2;                                                   \
            const float64 mkd = mkqd.v1;                                                   \
            const float64 mqd = mkqd.v2;                                                   \
                                                                                          \
            const float64 vja = s_f32_ld_g(gen_addr((int5) {j, h, T, 0, 0}, v));           \
            const float64 vjb = s_f32_ld_g(gen_addr((int5) {j + 1, h, T, 0, 0}, v));       \
            const float64 vjc = s_f32_ld_g(gen_addr((int5) {j + 2, h, T, 0, 0}, v));       \
            const float64 vjd = s_f32_ld_g(gen_addr((int5) {j + 3, h, T, 0, 0}, v));       \
            const float64 da  = v_f32_mul_b(v_f32_sub_b(vja, mka), bet);                   \
            const float64 db  = v_f32_mul_b(v_f32_sub_b(vjb, mkb), bet);                   \
            const float64 dc  = v_f32_mul_b(v_f32_sub_b(vjc, mkc), bet);                   \
            const float64 dd  = v_f32_mul_b(v_f32_sub_b(vjd, mkd), bet);                   \
                                                                                          \
            v_f32_st_tnsr((int5) {0,  j, h, 0, 0}, s_out, v_f32_mac_b(K0, da, a0));       \
            v_f32_st_tnsr((int5) {64, j, h, 0, 0}, s_out, v_f32_mac_b(K1, da, a1));       \
            v_f32_st_tnsr((int5) {0,  j + 1, h, 0, 0}, s_out, v_f32_mac_b(K0, db, b0));   \
            v_f32_st_tnsr((int5) {64, j + 1, h, 0, 0}, s_out, v_f32_mac_b(K1, db, b1));   \
            v_f32_st_tnsr((int5) {0,  j + 2, h, 0, 0}, s_out, v_f32_mac_b(K0, dc, c0));   \
            v_f32_st_tnsr((int5) {64, j + 2, h, 0, 0}, s_out, v_f32_mac_b(K1, dc, c1));   \
            v_f32_st_tnsr((int5) {0,  j + 3, h, 0, 0}, s_out, v_f32_mac_b(K0, dd, d0));   \
            v_f32_st_tnsr((int5) {64, j + 3, h, 0, 0}, s_out, v_f32_mac_b(K1, dd, d1));   \
                                                                                          \
            const float64 oa = v_f32_mul_b(v_f32_mac_b(da, kq, mqa), inv_sqrt);            \
            const float64 ob = v_f32_mul_b(v_f32_mac_b(db, kq, mqb), inv_sqrt);            \
            const float64 oc = v_f32_mul_b(v_f32_mac_b(dc, kq, mqc), inv_sqrt);            \
            const float64 od = v_f32_mul_b(v_f32_mac_b(dd, kq, mqd), inv_sqrt);            \
            v_f32_st_tnsr_partial((int5) {j + SV * h + SV * HV * T, 0, 0, 0, 0},           \
                                  attn, oa, 0, 0);                                         \
            v_f32_st_tnsr_partial((int5) {j + 1 + SV * h + SV * HV * T, 0, 0, 0, 0},       \
                                  attn, ob, 0, 0);                                         \
            v_f32_st_tnsr_partial((int5) {j + 2 + SV * h + SV * HV * T, 0, 0, 0, 0},       \
                                  attn, oc, 0, 0);                                         \
            v_f32_st_tnsr_partial((int5) {j + 3 + SV * h + SV * HV * T, 0, 0, 0, 0},       \
                                  attn, od, 0, 0);                                         \
        }                                                                                 \
    }


void main(tensor q, tensor k, tensor v, tensor g, tensor beta,
          tensor s_in, tensor attn, tensor s_out,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int SV = get_dim_size(s_in, 0);
    const int NTw = get_dim_size(v, 2);
    const int NT = NTw > 0 ? NTw : 1;
    const int HQ = get_dim_size(q, 1);
    const int HK = get_dim_size(k, 1);
    const int HV = get_dim_size(v, 1);
    const int RP = SV / GDN_ROW_BLOCKS;

    const float64 inv_sqrt = v_rsqrt_f32((float) SV);

    for (int item = start[0]; item < end[0]; ++item)
    {
        const int h  = item / GDN_ROW_BLOCKS;
        const int b  = item - h * GDN_ROW_BLOCKS;
        const int qh = h % HQ;
        const int kh = h % HK;
        const int r0 = b * RP;
        const int r1 = r0 + RP;

        // two-deep rotation: a = q/k(t), b = q/k(t+1), c = prefetch q/k(t+2)
        float64 a0, a1, a2, a3;
        float64 b0, b1, b2, b3;
        float64 c0, c1, c2, c3;

        if (NT > 0)
        {
            GDN_QLOAD(a0, a1, a2, a3, 0);
            GDN_QLOAD(b0, b1, b2, b3, (NT > 1) ? 1 : 0);
            // t = 0 on s_in
            cache_invalidate(SW_D);
            GDN_QLOAD(c0, c1, c2, c3, (2 < NT) ? 2 : NT - 1);
            GDN_BODY(s_in, a0, a1, a2, a3, 0);
            cache_flush();
            a0 = b0; a1 = b1; a2 = b2; a3 = b3;
            b0 = c0; b1 = c1; b2 = c2; b3 = c3;
        }
        for (int t = 1; t < NT; ++t)
        {
            cache_invalidate(SW_D);
            const int tn = (t + 2 < NT) ? (t + 2) : (NT - 1);
            GDN_QLOAD(c0, c1, c2, c3, tn);
            GDN_BODY(s_out, a0, a1, a2, a3, t);
            cache_flush();
            a0 = b0; a1 = b1; a2 = b2; a3 = b3;
            b0 = c0; b1 = c1; b2 = c2; b3 = c3;
        }
    }

}
