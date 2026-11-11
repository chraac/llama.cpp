// gated_delta_net_f32_daddr_gaudi2.c — GATED_DELTA_NET, gate form GDA (g a
// scalar per (head, token)), K = 1, qwen3.5 hybrid delta-net.
//
// h164: the shipped body's row loop with ONE prefetched row of look-ahead
// (h152's gdn_pre1 form), written so every row coordinate is ONE int5 base
// plus a constant dim0 offset for the 64-lane high half. Two changes from the
// shipped 2-row body, both address-form/loop-shape only — every mac, reduce,
// mul, sub and every store target is byte-identical to the shipped body:
//
//   * derived high half. The shipped body spells the two halves as separate
//     index vectors, (int5){0,row,h,0,0} and (int5){64,row,h,0,0}. Here the
//     high half is base + GDN_HI. tpc-clang emits that as
//     `add.i32 Ihi, Ilo, Idelta` with Idelta a loop-invariant constant vector,
//     so one base per row drives both halves of its load and its store.
//   * clamped single body. h152's prefetch peeled the final pair into an
//     epilogue copy of the whole body; that second body is what spilled
//     (measured 160 B SLM literal / 140 B derived). The loop now runs over
//     every pair and clamps the two look-ahead rows into range on the last
//     iteration; those loads are dead. One body, 0 SLM.
//
// Measured at h164 (tpc-clang 2.7.33, -O2 -mllvm -spill-count):
//   30 VRF / 31 IRF / 0 SLM / 0 VLM, row loop 97-98 cycle-words / 2 rows
//   (48.5-49 words/row; shipped 51), look-ahead ld_tnsr before the pair's
//   st_tnsr in both token bodies. The literal-address form of the SAME clamped
//   loop still spills 20 B, so the derivation is load-bearing, not cosmetic.
//
// Arithmetic, the h41 cache protocol, the h41 flat attn store and the
// one-token launch guard are the shipped body's. See the shipped
// gated_delta_net_f32_gaudi2.c for the shape and index-space contract; this
// file reads it and is selected by name (GGML_GAUDI_GDN_KERNEL=
// ggml_gated_delta_net_f32_daddr -> gated_delta_net_f32_daddr_gaudi2.o).

#include "sync_gaudi2.h"

#define GDN_ROW_BLOCKS 8

// the constant dim0 displacement between the two 64-lane halves of a row
#define GDN_HI ((int5) {64, 0, 0, 0, 0})

// one token's pass over this item's row range; SRC is s_in on the first token
// and s_out after it (the recurrence is sequential in t)
#define GDN_TOKEN(SRC)                                                                        \
    {                                                                                         \
        /* h41: token t re-reads the rows token t-1 stored; invalidate before the */          \
        /* loads, flush the stores so the next token's loads miss to memory.      */          \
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
        /* prologue: the first pair, rows r0 and r0+1 (one base per row) */                    \
        const int5 p0 = (int5) {0, r0, h, 0, 0};                                              \
        const int5 p1 = (int5) {0, r0 + 1, h, 0, 0};                                          \
        float64 a0 = v_f32_mul_b(v_f32_ld_tnsr_b(p0, SRC), eg);                               \
        float64 a1 = v_f32_mul_b(v_f32_ld_tnsr_b(p0 + GDN_HI, SRC), eg);                      \
        float64 b0 = v_f32_mul_b(v_f32_ld_tnsr_b(p1, SRC), eg);                               \
        float64 b1 = v_f32_mul_b(v_f32_ld_tnsr_b(p1 + GDN_HI, SRC), eg);                      \
                                                                                              \
        for (int j = r0; j < r1; j += 2)                                                      \
        {                                                                                     \
            /* ONE row of look-ahead into the dedicated pair, before the stores; the */        \
            /* last pair clamps to a valid row and its prefetch is dead.             */        \
            const int jp2 = (j + 2 < r1) ? j + 2 : r1 - 1;                                    \
            const int jp3 = (j + 3 < r1) ? j + 3 : r1 - 1;                                    \
            const int5 pc = (int5) {0, jp2, h, 0, 0};                                         \
            const float64 c0 = v_f32_mul_b(v_f32_ld_tnsr_b(pc, SRC), eg);                     \
            const float64 c1 = v_f32_mul_b(v_f32_ld_tnsr_b(pc + GDN_HI, SRC), eg);            \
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
            const int5 pj  = (int5) {0, j, h, 0, 0};                                          \
            const int5 pj1 = (int5) {0, j + 1, h, 0, 0};                                      \
            v_f32_st_tnsr(pj,      s_out, v_f32_mac_b(k0, da, a0));                           \
            v_f32_st_tnsr(pj + GDN_HI,  s_out, v_f32_mac_b(k1, da, a1));                      \
            v_f32_st_tnsr(pj1,     s_out, v_f32_mac_b(k0, db, b0));                           \
            v_f32_st_tnsr(pj1 + GDN_HI, s_out, v_f32_mac_b(k1, db, b1));                      \
                                                                                              \
            const float64 oa = v_f32_mul_b(v_f32_mac_b(da, kq, mqa), inv_sqrt);               \
            const float64 ob = v_f32_mul_b(v_f32_mac_b(db, kq, mqb), inv_sqrt);               \
            /* h41: attn is declared flat and indexed flat (partial store honours  */         \
            /* only dim0); j + SV*h + SV*HV*t is the same memory element.          */          \
            v_f32_st_tnsr_partial((int5) {j + SV * h + SV * HV * t, 0, 0, 0, 0},               \
                                  attn, oa, 0, 0);                                            \
            v_f32_st_tnsr_partial((int5) {j + 1 + SV * h + SV * HV * t, 0, 0, 0, 0},           \
                                  attn, ob, 0, 0);                                            \
                                                                                              \
            /* rotate to the next pair (row j+2, row j+3) */                                   \
            a0 = c0; a1 = c1;                                                                 \
            const int5 p3 = (int5) {0, jp3, h, 0, 0};                                         \
            b0 = v_f32_mul_b(v_f32_ld_tnsr_b(p3, SRC), eg);                                   \
            b1 = v_f32_mul_b(v_f32_ld_tnsr_b(p3 + GDN_HI, SRC), eg);                          \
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
