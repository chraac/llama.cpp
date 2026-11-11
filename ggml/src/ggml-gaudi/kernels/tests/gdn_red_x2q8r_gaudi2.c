// gdn_red_x2q8r_gaudi2.c — h173 probe: the x2-reduce body widened to an
// EIGHT-row loop at the shipped GDN_ROW_BLOCKS 4. Derived from the 4-row x2
// body (gdn_red_x2q_rb4): the token prologue and the store tail are unchanged;
// the row loop writes out eight rows per iteration, so each halving stage
// carries eight independent packed chains and the fold-stage latency is filled
// by 16 dot-products (q and k for each of the eight rows) from eight
// v_f32_reduce_x2_add calls. The arithmetic is exactly the 4-row body's, just
// peeled twice as wide.
//
// Legal only if it stays at 0 SLM / 0 VLM spill and IRF <= 34 (the 4-row form
// is 32 VRF / 31 IRF; eight rows may not fit, which is what this gate is for).
// RP = SV/4 is 16 or 32, so a stride-8 row loop needs RP % 8 == 0: both points
// are exact.

#include "sync_gaudi2.h"

#define GDN_ROW_BLOCKS 4

#define GDN_TOKEN(SRC)                                                                        \
    {                                                                                         \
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
        for (int j = r0; j < r1; j += 8)                                                      \
        {                                                                                     \
            const float64 a0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  j, h, 0, 0}, SRC), eg);\
            const float64 a1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j, h, 0, 0}, SRC), eg);\
            const float64 b0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  j + 1, h, 0, 0}, SRC), eg);\
            const float64 b1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j + 1, h, 0, 0}, SRC), eg);\
            const float64 c0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  j + 2, h, 0, 0}, SRC), eg);\
            const float64 c1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j + 2, h, 0, 0}, SRC), eg);\
            const float64 d0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  j + 3, h, 0, 0}, SRC), eg);\
            const float64 d1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j + 3, h, 0, 0}, SRC), eg);\
            const float64 e0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  j + 4, h, 0, 0}, SRC), eg);\
            const float64 e1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j + 4, h, 0, 0}, SRC), eg);\
            const float64 f0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  j + 5, h, 0, 0}, SRC), eg);\
            const float64 f1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j + 5, h, 0, 0}, SRC), eg);\
            const float64 g0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  j + 6, h, 0, 0}, SRC), eg);\
            const float64 g1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j + 6, h, 0, 0}, SRC), eg);\
            const float64 u0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  j + 7, h, 0, 0}, SRC), eg);\
            const float64 u1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j + 7, h, 0, 0}, SRC), eg);\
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
            const float128 mkqe = v_f32_reduce_x2_add(                                         \
                v_f32_mac_b(e0, k0, v_f32_mul_b(e1, k1)),                                      \
                v_f32_mac_b(e0, q0, v_f32_mul_b(e1, q1)));                                     \
            const float128 mkqf = v_f32_reduce_x2_add(                                         \
                v_f32_mac_b(f0, k0, v_f32_mul_b(f1, k1)),                                      \
                v_f32_mac_b(f0, q0, v_f32_mul_b(f1, q1)));                                     \
            const float128 mkqg = v_f32_reduce_x2_add(                                         \
                v_f32_mac_b(g0, k0, v_f32_mul_b(g1, k1)),                                      \
                v_f32_mac_b(g0, q0, v_f32_mul_b(g1, q1)));                                     \
            const float128 mkqh = v_f32_reduce_x2_add(                                         \
                v_f32_mac_b(u0, k0, v_f32_mul_b(u1, k1)),                                      \
                v_f32_mac_b(u0, q0, v_f32_mul_b(u1, q1)));                                     \
            const float64 mka = mkqa.v1;                                                       \
            const float64 mqa = mkqa.v2;                                                       \
            const float64 mkb = mkqb.v1;                                                       \
            const float64 mqb = mkqb.v2;                                                       \
            const float64 mkc = mkqc.v1;                                                       \
            const float64 mqc = mkqc.v2;                                                       \
            const float64 mkd = mkqd.v1;                                                       \
            const float64 mqd = mkqd.v2;                                                       \
            const float64 mke = mkqe.v1;                                                       \
            const float64 mqe = mkqe.v2;                                                       \
            const float64 mkf = mkqf.v1;                                                       \
            const float64 mqf = mkqf.v2;                                                       \
            const float64 mkg = mkqg.v1;                                                       \
            const float64 mqg = mkqg.v2;                                                       \
            const float64 mkh = mkqh.v1;                                                       \
            const float64 mqh = mkqh.v2;                                                       \
                                                                                              \
            const float64 vja = s_f32_ld_g(gen_addr((int5) {j, h, t, 0, 0}, v));              \
            const float64 vjb = s_f32_ld_g(gen_addr((int5) {j + 1, h, t, 0, 0}, v));          \
            const float64 vjc = s_f32_ld_g(gen_addr((int5) {j + 2, h, t, 0, 0}, v));          \
            const float64 vjd = s_f32_ld_g(gen_addr((int5) {j + 3, h, t, 0, 0}, v));          \
            const float64 vje = s_f32_ld_g(gen_addr((int5) {j + 4, h, t, 0, 0}, v));          \
            const float64 vjf = s_f32_ld_g(gen_addr((int5) {j + 5, h, t, 0, 0}, v));          \
            const float64 vjg = s_f32_ld_g(gen_addr((int5) {j + 6, h, t, 0, 0}, v));          \
            const float64 vjh = s_f32_ld_g(gen_addr((int5) {j + 7, h, t, 0, 0}, v));          \
            const float64 da  = v_f32_mul_b(v_f32_sub_b(vja, mka), bet);                      \
            const float64 db  = v_f32_mul_b(v_f32_sub_b(vjb, mkb), bet);                      \
            const float64 dc  = v_f32_mul_b(v_f32_sub_b(vjc, mkc), bet);                      \
            const float64 dd  = v_f32_mul_b(v_f32_sub_b(vjd, mkd), bet);                      \
            const float64 de  = v_f32_mul_b(v_f32_sub_b(vje, mke), bet);                      \
            const float64 df  = v_f32_mul_b(v_f32_sub_b(vjf, mkf), bet);                      \
            const float64 dg  = v_f32_mul_b(v_f32_sub_b(vjg, mkg), bet);                      \
            const float64 dh  = v_f32_mul_b(v_f32_sub_b(vjh, mkh), bet);                      \
                                                                                              \
            v_f32_st_tnsr((int5) {0,  j, h, 0, 0}, s_out, v_f32_mac_b(k0, da, a0));           \
            v_f32_st_tnsr((int5) {64, j, h, 0, 0}, s_out, v_f32_mac_b(k1, da, a1));           \
            v_f32_st_tnsr((int5) {0,  j + 1, h, 0, 0}, s_out, v_f32_mac_b(k0, db, b0));       \
            v_f32_st_tnsr((int5) {64, j + 1, h, 0, 0}, s_out, v_f32_mac_b(k1, db, b1));       \
            v_f32_st_tnsr((int5) {0,  j + 2, h, 0, 0}, s_out, v_f32_mac_b(k0, dc, c0));       \
            v_f32_st_tnsr((int5) {64, j + 2, h, 0, 0}, s_out, v_f32_mac_b(k1, dc, c1));       \
            v_f32_st_tnsr((int5) {0,  j + 3, h, 0, 0}, s_out, v_f32_mac_b(k0, dd, d0));       \
            v_f32_st_tnsr((int5) {64, j + 3, h, 0, 0}, s_out, v_f32_mac_b(k1, dd, d1));       \
            v_f32_st_tnsr((int5) {0,  j + 4, h, 0, 0}, s_out, v_f32_mac_b(k0, de, e0));       \
            v_f32_st_tnsr((int5) {64, j + 4, h, 0, 0}, s_out, v_f32_mac_b(k1, de, e1));       \
            v_f32_st_tnsr((int5) {0,  j + 5, h, 0, 0}, s_out, v_f32_mac_b(k0, df, f0));       \
            v_f32_st_tnsr((int5) {64, j + 5, h, 0, 0}, s_out, v_f32_mac_b(k1, df, f1));       \
            v_f32_st_tnsr((int5) {0,  j + 6, h, 0, 0}, s_out, v_f32_mac_b(k0, dg, g0));       \
            v_f32_st_tnsr((int5) {64, j + 6, h, 0, 0}, s_out, v_f32_mac_b(k1, dg, g1));       \
            v_f32_st_tnsr((int5) {0,  j + 7, h, 0, 0}, s_out, v_f32_mac_b(k0, dh, u0));       \
            v_f32_st_tnsr((int5) {64, j + 7, h, 0, 0}, s_out, v_f32_mac_b(k1, dh, u1));       \
                                                                                              \
            const float64 oa = v_f32_mul_b(v_f32_mac_b(da, kq, mqa), inv_sqrt);               \
            const float64 ob = v_f32_mul_b(v_f32_mac_b(db, kq, mqb), inv_sqrt);               \
            const float64 oc = v_f32_mul_b(v_f32_mac_b(dc, kq, mqc), inv_sqrt);               \
            const float64 od = v_f32_mul_b(v_f32_mac_b(dd, kq, mqd), inv_sqrt);               \
            const float64 oe = v_f32_mul_b(v_f32_mac_b(de, kq, mqe), inv_sqrt);               \
            const float64 of = v_f32_mul_b(v_f32_mac_b(df, kq, mqf), inv_sqrt);               \
            const float64 og = v_f32_mul_b(v_f32_mac_b(dg, kq, mqg), inv_sqrt);               \
            const float64 oh = v_f32_mul_b(v_f32_mac_b(dh, kq, mqh), inv_sqrt);               \
            v_f32_st_tnsr_partial((int5) {j + SV * h + SV * HV * t, 0, 0, 0, 0},               \
                                  attn, oa, 0, 0);                                            \
            v_f32_st_tnsr_partial((int5) {j + 1 + SV * h + SV * HV * t, 0, 0, 0, 0},           \
                                  attn, ob, 0, 0);                                            \
            v_f32_st_tnsr_partial((int5) {j + 2 + SV * h + SV * HV * t, 0, 0, 0, 0},           \
                                  attn, oc, 0, 0);                                            \
            v_f32_st_tnsr_partial((int5) {j + 3 + SV * h + SV * HV * t, 0, 0, 0, 0},           \
                                  attn, od, 0, 0);                                            \
            v_f32_st_tnsr_partial((int5) {j + 4 + SV * h + SV * HV * t, 0, 0, 0, 0},           \
                                  attn, oe, 0, 0);                                            \
            v_f32_st_tnsr_partial((int5) {j + 5 + SV * h + SV * HV * t, 0, 0, 0, 0},           \
                                  attn, of, 0, 0);                                            \
            v_f32_st_tnsr_partial((int5) {j + 6 + SV * h + SV * HV * t, 0, 0, 0, 0},           \
                                  attn, og, 0, 0);                                            \
            v_f32_st_tnsr_partial((int5) {j + 7 + SV * h + SV * HV * t, 0, 0, 0, 0},           \
                                  attn, oh, 0, 0);                                            \
        }                                                                                     \
        cache_flush();                                                                        \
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
