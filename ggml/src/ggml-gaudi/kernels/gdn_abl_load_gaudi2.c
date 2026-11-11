// gdn_abl_load_gaudi2.c — h167 GDN ablation, TIMING-ONLY.
//
// Copy of gated_delta_net_f32_gaudi2.c with exactly one work class removed:
// the four row `ld_tnsr` of the pair (a0/a1/b0/b1) become constant row vectors
// derived from the loop index j (a broadcast scalar) — the row loop carries
// 0 ld_tnsr, the token-level q/k ld_tnsr_b stay. Every other op is kept: the
// `eg` muls, the four dot reductions, the two v loads, the four state stores,
// the two partial attn stores. Distinct j offsets keep the compiler from CSEing
// the four reconstructed rows, so the reductions stay loop-variant and inside
// the row loop. Correctness is NOT expected; this arm exists to price the row
// loads. Selected by GGML_GAUDI_GDN_KERNEL=ggml_gdn_abl_load (loader appends
// _gaudi2.o).
//
// Index space: dim0 = H * GDN_ROW_BLOCKS. Keep GDN_ROW_BLOCKS in sync with the
// dispatch (gaudi-ops.cpp) and the glue (entry_points.cpp).

#include "sync_gaudi2.h"

#define GDN_ROW_BLOCKS 8

// one token's pass over this item's row range; SRC is s_in on the first token
// and s_out after it (the recurrence is sequential in t). SRC is unused here:
// this arm removes the row loads.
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
        for (int j = r0; j < r1; j += 2)                                                      \
        {                                                                                     \
            /* the removed class: four row ld_tnsr -> index-derived row vectors */            \
            const float64 a0 = v_f32_mul_b((float64) (float) (j),     eg);                    \
            const float64 a1 = v_f32_mul_b((float64) (float) (j + 1), eg);                    \
            const float64 b0 = v_f32_mul_b((float64) (float) (j + 2), eg);                    \
            const float64 b1 = v_f32_mul_b((float64) (float) (j + 3), eg);                    \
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
