// gated_delta_net_f32_gaudi2.c — GGML_OP_GATED_DELTA_NET, gate form GDA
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
// SHIPPED BODY since h170/h171 (2026-11-11). Two changes from the h21-era
// 2-row / 8-block body, both measured on the 27B Q4_0 pp32 carrier in
// reversed pairs at rev 5769f8eb0:
//
//   * GDN_ROW_BLOCKS 4 (index space H*4). The block count is the larger
//     lever: 4 blocks is +11.79 % pooled over the old 8 (62.88/56.33 and
//     62.71/56.01), and 16 blocks is -18.10 %. Each block reloads the same
//     per-token q/k, so fewer blocks buy back redundant loads without
//     starving the TPCs.
//   * the row loop is FOUR rows and each pair of dots is one
//     v_f32_reduce_x2_add. At the old block count that is +1.33 % pooled;
//     composed with the block count it is +14.53 % (64.04/56.04 and
//     64.19/55.92). The reduce class falls from 50 cw/pair to 33. The 2-row
//     x2 form loses (58 cw/pair) because it halves the per-stage ILP, and
//     the 4-row single-reduce form is rejected on class (44). That 4-row
//     form does NOT spill at tpc-clang 2.7.33 (41 VRF / 0 VLM), so the h148
//     note that a 4-row body spills six vectors is stale here.
//
// Gates on the shipping binary: 27B greedy text identical to the previous
// body (build-independent hash f5aecf77...), MUL_MAT 532/532, D4 oracle
// 0 bad fields, 1B determinism 8/8.
//
// h173 (2026-11-11): the curve continues below 4 and bottoms at TWO blocks.
// Only GDN_ROW_BLOCKS changed from the h171 ship. 27B Q4_0 reversed pairs at
// rev 842f03aba against the 4-block body: pp32 66.02/63.45 and 66.25/63.72
// (+4.26 % pooled, x2 4-row form; the 2-row old lowering at 2 blocks is
// +4.01 %, so the reduce body still wins), pp512 95.28/87.47 and
// 95.55/87.69 (+8.94 % pooled). One block loses in both directions
// (x2q_rb1 -3.89 % pp32, rb1 -7.02 %): H*1 items underfill 24 TPCs. The
// 8-row x2 form at 4 blocks spilled 3328 B of VLM and is not built.
//
// Index space: dim0 = H * GDN_ROW_BLOCKS. Keep GDN_ROW_BLOCKS in sync with
// the dispatch (gaudi-ops.cpp) and the glue (entry_points.hpp); probe bodies
// under tests/ that still use 8 are mapped explicitly in the dispatch.
//
// h1484 Lane C (2026-12-31): the per-row v[j] scalar global loads
// (`s_f32_ld_g`, 1 per row per item per token = SV loads/item/token, 6,144 per
// 27B launch, 48 delta layers -> ~304k/token) are replaced by ONE 64-lane
// tensor load of the item's row window per token plus an in-register lane
// broadcast per row:
//
//     const float64 vrow = v_f32_ld_tnsr_b((int5) {rb, h, t, 0, 0}, v);
//     vja = v_broadcast_element_f32(vrow, j - rb);   (and +1, +2, +3)
//
// Exactness contract (card-measured rules):
//   * a 64-lane tensor load walks CONTIGUOUS elements from the coordinate base
//     (a descriptor stride scales only the coordinate offset; it is NOT a
//     lane-to-lane step) — gaudi-tpc-strided-tensor-lane-walk;
//   * the register row of v_f32_ld_tnsr_b IS memory order (xdrow_blk128
//     witness, 64/64 lanes ok on the card);
//   * v_broadcast_element_f32 returns the exact bits of lane idx to all 64
//     lanes (h1237 form C, card-proven in the q4_0/q6_k/q8_0 _xr/_c bodies;
//     it does not have the 16-lane-group restriction of v_f32_shuffle_b —
//     gaudi-f32-shuffle-half-bit-rule).
// v's descriptor has dim0 = S_v with stride 1 (the conv-output view's rows are
// dense along dim0) and the grid splits S_v into GDN_ROW_BLOCKS = 2 blocks; the
// glue/dispatch gate admits S_v = 64 or 128, so RP = S_v/2 is 32 or 64. The
// 64-aligned window base rb = r0 & ~63 covers every row of the block inside one
// 64-lane row: S_v = 128 -> rb = r0 in {0, 64}, lanes 0..63 in the block's
// own half; S_v = 64 -> rb = 0 for both blocks, lanes 0..63 are the whole row.
// All lanes are strictly inside dims[0], so no padding lane is relied on.
// Row j's value is the same f32 bits the scalar load read and every downstream
// operation is unchanged -> bitwise the previous body's outputs (host twin
// tests/test-gaudi-gdn-vplane-twin.cpp on the 27B head shapes, 64-wide, padded
// rows and multi-token). g and beta keep their scalar loads (outside the row
// loop; recorded in the h1484 Lane A audit as once per item/token).

#if defined(GAUDI_H1441_HOST_TWIN)
// the host twin's coherence pair is opt-in in the shared shim
#    ifndef GAUDI_H1441_HOST_TWIN_CACHE_OPS
#        define GAUDI_H1441_HOST_TWIN_CACHE_OPS 1
#    endif
#    include "../tests/h1441-host-twin-shim.h"
#else
#    include "sync_gaudi2.h"
#endif

#define GDN_ROW_BLOCKS 2

#define GDN_TOKEN(SRC)                                                                        \
    {                                                                                         \
        cache_invalidate(SW_D);                                                               \
        const float gt = s_f32_ld_g(gen_addr((int5) {0, h, t, 0, 0}, g));                     \
        const float bt = s_f32_ld_g(gen_addr((int5) {0, h, t, 0, 0}, beta));                  \
        const float64 vrow = v_f32_ld_tnsr_b((int5) {rb, h, t, 0, 0}, v);                     \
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
            const float64 vja = v_broadcast_element_f32(vrow, j - rb);                        \
            const float64 vjb = v_broadcast_element_f32(vrow, j - rb + 1);                    \
            const float64 vjc = v_broadcast_element_f32(vrow, j - rb + 2);                    \
            const float64 vjd = v_broadcast_element_f32(vrow, j - rb + 3);                    \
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
        const int rb = r0 & ~63;  // 64-aligned v row-window base (see header)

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
