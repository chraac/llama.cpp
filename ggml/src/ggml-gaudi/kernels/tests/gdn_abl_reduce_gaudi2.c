// gdn_abl_reduce_gaudi2.c — h167 GDN ablation, TIMING-ONLY.
//
// Copy of gated_delta_net_f32_gaudi2.c with exactly one work class removed:
// every `v_f32_reduce_add(x)` is replaced by a non-foldable vector
// pass-through `v_f32_mul_b(x, lane_vec)`, where `lane_vec` is built once per
// token from the runtime scalar bet (so it cannot be constant-folded). All
// loads, macs, muls, sub, state stores and partial attn stores are kept; the
// row loop carries 0 cross-lane reductions (the baseline's mov_dg.all /
// shuffle.f32 sequences). Correctness is NOT expected. Selected by
// GGML_GAUDI_GDN_KERNEL=ggml_gdn_abl_reduce.
//
// Index space: dim0 = H * GDN_ROW_BLOCKS. Keep GDN_ROW_BLOCKS in sync with the
// dispatch (gaudi-ops.cpp) and the glue (entry_points.cpp).

#include "sync_gaudi2.h"

#define GDN_ROW_BLOCKS 8

// one token's pass over this item's row range; SRC is s_in on the first token
// and s_out after it (the recurrence is sequential in t)
#define GDN_TOKEN(SRC)                                                                        \
    {                                                                                         \
        cache_invalidate(SW_D);                                                               \
        const float gt = s_f32_ld_g(gen_addr((int5) {0, h, t, 0, 0}, g));                     \
        const float bt = s_f32_ld_g(gen_addr((int5) {0, h, t, 0, 0}, beta));                  \
        const float64 eg  = v_exp_f32((float64) gt);                                          \
        const float64 bet = (float64) bt;                                                     \
        /* the reduction replacement: one runtime vector, built once per token */             \
        const float64 lane_vec = v_f32_mul_b(bet, (float64) 0.5f);                            \
                                                                                              \
        const float64 q0 = v_f32_ld_tnsr_b((int5) {0,  qh, t, 0, 0}, q);                      \
        const float64 q1 = v_f32_ld_tnsr_b((int5) {64, qh, t, 0, 0}, q);                      \
        const float64 k0 = v_f32_ld_tnsr_b((int5) {0,  kh, t, 0, 0}, k);                      \
        const float64 k1 = v_f32_ld_tnsr_b((int5) {64, kh, t, 0, 0}, k);                      \
        const float64 kq = v_f32_mul_b(v_f32_mac_b(k0, q0, v_f32_mul_b(k1, q1)), lane_vec);   \
                                                                                              \
        for (int j = r0; j < r1; j += 2)                                                      \
        {                                                                                     \
            const float64 a0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  j, h, 0, 0}, SRC), eg);\
            const float64 a1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j, h, 0, 0}, SRC), eg);\
            const float64 b0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  j + 1, h, 0, 0}, SRC), eg);\
            const float64 b1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j + 1, h, 0, 0}, SRC), eg);\
                                                                                              \
            /* the removed class: reduce_add -> vector pass-through */                        \
            const float64 mka = v_f32_mul_b(v_f32_mac_b(a0, k0, v_f32_mul_b(a1, k1)), lane_vec);\
            const float64 mqa = v_f32_mul_b(v_f32_mac_b(a0, q0, v_f32_mul_b(a1, q1)), lane_vec);\
            const float64 mkb = v_f32_mul_b(v_f32_mac_b(b0, k0, v_f32_mul_b(b1, k1)), lane_vec);\
            const float64 mqb = v_f32_mul_b(v_f32_mac_b(b0, q0, v_f32_mul_b(b1, q1)), lane_vec);\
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
    sync_publish_behalf(dep_idx, word);

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int SV = get_dim_size(s_in, 0);   // 64 or 128
    const int NTw = get_dim_size(v, 2);
    const int NT = NTw > 0 ? NTw : 1;       // tokens
    const int HQ = get_dim_size(q, 1);
    const int HK = get_dim_size(k, 1);
    const int HV = get_dim_size(v, 1);      // heads (attn's flat stride)
    const int RP = SV / GDN_ROW_BLOCKS;     // rows per item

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
