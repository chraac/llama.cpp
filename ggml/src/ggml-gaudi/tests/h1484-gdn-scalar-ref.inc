// h1484-gdn-scalar-ref.inc -- SNAPSHOT of the pre-h1484 Lane C body of
// kernels/gated_delta_net_f32_gaudi2.c (base 16eccad7d), verbatim below the
// include line. It is the host-twin CONTROL for the new tensor-load body: the
// only edit is the twin include wrapper (gated_delta_net_f32_gaudi2.c has the
// same one). Compiled by tests/test-gaudi-gdn-vplane-twin.cpp with main renamed;
// NOT a product kernel (the .inc extension keeps it out of the kernels build).
#if defined(GAUDI_H1441_HOST_TWIN)
#    ifndef GAUDI_H1441_HOST_TWIN_CACHE_OPS
#        define GAUDI_H1441_HOST_TWIN_CACHE_OPS 1
#    endif
#    include "h1441-host-twin-shim.h"
#else
#    include "sync_gaudi2.h"
#endif

#define GDN_ROW_BLOCKS 2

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
