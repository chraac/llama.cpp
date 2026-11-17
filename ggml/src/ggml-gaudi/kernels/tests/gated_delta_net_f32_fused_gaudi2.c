// gated_delta_net_f32_fused_gaudi2.c — h401: the 4-row fused GDN body (h392).
//
// The shipped body (gated_delta_net_f32) reads q/k AFTER their L2 SCALE:
//   q = scale(rms_norm(q_conv, eps/n), 1/sqrt(n))
// so the two SCALE launches are separate device dispatches. This body reads
// the raw (RMS-normed) q/k and applies the same factor itself — a single
// v_f32_mul_b per loaded half-row, hoisted out of the row loop exactly as the
// shipped body's loads are — and writes the new state straight into the
// recurrent-cache view (the downstream CPY is not needed when the destination
// is passed as s_out). Net: the q SCALE, the k SCALE, the recurrence and the
// state CPY collapse into ONE launch.
//
// This is the h36/h39/h41 block body, re-derived on the SHIPPED 4-row loop
// (h171/h173) rather than the block's 2-row loop: the block reloaded q/k
// inside its row loop, which this form does not. Everything inside the row
// loop is byte-for-byte the shipped body's; the only additions are four
// per-token multiplies and one scalar load of inv_n.
//
// h401 registration: selected by GGML_GAUDI_GDN_KERNEL=ggml_gated_delta_net_f32_fused
// through the block's descriptor (gdn_blk_desc) — the same operand order and
// the same liveness contract (GGML_GAUDI_GDN_BLOCK=1 attaches src[6]/src[7]).
// It is a probe ELF by name (no glue blob, no entry_points): the card loads
// kernels/gated_delta_net_f32_fused_gaudi2.o from GGML_GAUDI_KERNEL_PATH.
//
// Operands (positional, the launcher's descriptor):
//   q     {S_v, H_q, T}   raw f32  (RMS-normed conv view, pre-SCALE)
//   k     {S_v, H_k, T}   raw f32  (RMS-normed conv view, pre-SCALE)
//   v     {S_v, H_v, T}   f32      (conv view)
//   beta  {1,  H_v, T}    f32      sigmoid(beta projection)   (already gated)
//   gate  {1,  H_v, T}    f32      softplus(alpha + dt) * A   (already gated)
//   s_in  {S_v, S_v, H}   f32      recurrent state, transposed (M[j][i]=S[i][j])
//   invn  {1}             f32      1/sqrt(S_v) — the two SCALEs' factor
//   attn  {S_v, H_v, T}   f32  out
//   s_out {S_v, S_v, H_v} f32  out  (written direct; the CPY is folded)
//
// Bit-exactness: the graph's SCALE computes q_raw * invn with the same f32
// multiply this body uses, so the products are bit-identical — the in-run
// check (GGML_GAUDI_GDN_BLOCK_CHECK) compares exactly that.
//
// Index space: dim0 = H_v * GDN_ROW_BLOCKS (the shipped body's grid); rows are
// independent so the block count does not change the recurrence.

#include "sync_gaudi2.h"

#define GDN_ROW_BLOCKS 2

#define GDN_TOKEN(SRC)                                                                        \
    {                                                                                         \
        cache_invalidate(SW_D);                                                               \
        const float gt = s_f32_ld_g(gen_addr((int5) {0, h, t, 0, 0}, gate));                     \
        const float bt = s_f32_ld_g(gen_addr((int5) {0, h, t, 0, 0}, beta));                  \
        const float64 eg  = v_exp_f32((float64) gt);                                          \
        const float64 bet = (float64) bt;                                                     \
                                                                                              \
        const float64 q0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  qh, t, 0, 0}, q), inv_n);  \
        const float64 q1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, qh, t, 0, 0}, q), inv_n);  \
        const float64 k0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  kh, t, 0, 0}, k), inv_n);  \
        const float64 k1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, kh, t, 0, 0}, k), inv_n);  \
        const float64 kq = v_f32_reduce_add(v_f32_mac_b(k0, q0, v_f32_mul_b(k1, q1)));        \
                                                                                              \
        for (int j = r0; j < r1; j += 4)                                                      \
        {                                                                                     \
            const float64 a0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  j, h, 0, 0}, SRC), eg);\
            const float64 a1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j, h, 0, 0}, SRC), eg);\
            const float64 b0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  j + 1, h, 0, 0}, SRC), eg);\
            const float64 b1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j + 1, h, 0, 0}, SRC), eg);\
            const float64 c0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  j + 2, h, 0, 0}, SRC), eg);\
            const float64 c1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j + 2, h, 0, 0}, SRC), eg);\
            const float64 d0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  j + 3, h, 0, 0}, SRC), eg);\
            const float64 d1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j + 3, h, 0, 0}, SRC), eg);\
                                                                                              \
            const float128 mkqa = v_f32_reduce_x2_add(                                         \
                v_f32_mac_b(a0, k0, v_f32_mul_b(a1, k1)),                                      \
                v_f32_mac_b(a0, q0, v_f32_mul_b(a1, q1)));                                     \
            const float128 mkqb = v_f32_reduce_x2_add(                                         \
                v_f32_mac_b(b0, k0, v_f32_mul_b(b1, k1)),                                      \
                v_f32_mac_b(b0, q0, v_f32_mul_b(b1, q1)));                                     \
            const float128 mkqc = v_f32_reduce_x2_add(                                         \
                v_f32_mac_b(c0, k0, v_f32_mul_b(c1, k1)),                                      \
                v_f32_mac_b(c0, q0, v_f32_mul_b(c1, q1)));                                     \
            const float128 mkqd = v_f32_reduce_x2_add(                                         \
                v_f32_mac_b(d0, k0, v_f32_mul_b(d1, k1)),                                      \
                v_f32_mac_b(d0, q0, v_f32_mul_b(d1, q1)));                                     \
            const float64 mka = mkqa.v1;                                                       \
            const float64 mqa = mkqa.v2;                                                       \
            const float64 mkb = mkqb.v1;                                                       \
            const float64 mqb = mkqb.v2;                                                       \
            const float64 mkc = mkqc.v1;                                                       \
            const float64 mqc = mkqc.v2;                                                       \
            const float64 mkd = mkqd.v1;                                                       \
            const float64 mqd = mkqd.v2;                                                       \
                                                                                              \
            const float64 vja = s_f32_ld_g(gen_addr((int5) {j, h, t, 0, 0}, v));              \
            const float64 vjb = s_f32_ld_g(gen_addr((int5) {j + 1, h, t, 0, 0}, v));          \
            const float64 vjc = s_f32_ld_g(gen_addr((int5) {j + 2, h, t, 0, 0}, v));          \
            const float64 vjd = s_f32_ld_g(gen_addr((int5) {j + 3, h, t, 0, 0}, v));          \
            const float64 da  = v_f32_mul_b(v_f32_sub_b(vja, mka), bet);                      \
            const float64 db  = v_f32_mul_b(v_f32_sub_b(vjb, mkb), bet);                      \
            const float64 dc  = v_f32_mul_b(v_f32_sub_b(vjc, mkc), bet);                      \
            const float64 dd  = v_f32_mul_b(v_f32_sub_b(vjd, mkd), bet);                      \
                                                                                              \
            v_f32_st_tnsr((int5) {0,  j, h, 0, 0}, s_out, v_f32_mac_b(k0, da, a0));           \
            v_f32_st_tnsr((int5) {64, j, h, 0, 0}, s_out, v_f32_mac_b(k1, da, a1));           \
            v_f32_st_tnsr((int5) {0,  j + 1, h, 0, 0}, s_out, v_f32_mac_b(k0, db, b0));       \
            v_f32_st_tnsr((int5) {64, j + 1, h, 0, 0}, s_out, v_f32_mac_b(k1, db, b1));       \
            v_f32_st_tnsr((int5) {0,  j + 2, h, 0, 0}, s_out, v_f32_mac_b(k0, dc, c0));       \
            v_f32_st_tnsr((int5) {64, j + 2, h, 0, 0}, s_out, v_f32_mac_b(k1, dc, c1));       \
            v_f32_st_tnsr((int5) {0,  j + 3, h, 0, 0}, s_out, v_f32_mac_b(k0, dd, d0));       \
            v_f32_st_tnsr((int5) {64, j + 3, h, 0, 0}, s_out, v_f32_mac_b(k1, dd, d1));       \
                                                                                              \
            const float64 oa = v_f32_mul_b(v_f32_mac_b(da, kq, mqa), inv_sqrt);               \
            const float64 ob = v_f32_mul_b(v_f32_mac_b(db, kq, mqb), inv_sqrt);               \
            const float64 oc = v_f32_mul_b(v_f32_mac_b(dc, kq, mqc), inv_sqrt);               \
            const float64 od = v_f32_mul_b(v_f32_mac_b(dd, kq, mqd), inv_sqrt);               \
            v_f32_st_tnsr_partial((int5) {j + SV * h + SV * HV * t, 0, 0, 0, 0},               \
                                  attn, oa, 0, 0);                                            \
            v_f32_st_tnsr_partial((int5) {j + 1 + SV * h + SV * HV * t, 0, 0, 0, 0},           \
                                  attn, ob, 0, 0);                                            \
            v_f32_st_tnsr_partial((int5) {j + 2 + SV * h + SV * HV * t, 0, 0, 0, 0},           \
                                  attn, oc, 0, 0);                                            \
            v_f32_st_tnsr_partial((int5) {j + 3 + SV * h + SV * HV * t, 0, 0, 0, 0},           \
                                  attn, od, 0, 0);                                            \
        }                                                                                     \
        cache_flush();                                                                        \
    }

void main(tensor q, tensor k, tensor v, tensor beta, tensor gate,
          tensor s_in, tensor invn, tensor attn, tensor s_out,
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
    const float64 inv_n    = v_f32_ld_g(gen_addr((int5) {0, 0, 0, 0, 0}, invn));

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
