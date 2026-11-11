// gated_delta_net_f32_skel2_gaudi2.c — h180 GDN ablation, TIMING-ONLY.
//
// WRONG ARITHMETIC — PERF-ONLY. This body never ships and is never a default;
// it exists only to time the row-body share of the per-token pass at the
// shipped GDN_ROW_BLOCKS = 2. Do not use it for a correctness run.
// Selected by GGML_GAUDI_GDN_KERNEL=ggml_gated_delta_net_f32_skel2.
//
// Copy of tests/gdn_abl_skeleton_gaudi2.c (the h167 8-block floor template)
// with exactly one change: GDN_ROW_BLOCKS is 2 instead of 8, so the item
// count is H*2 and the body is comparable to the shipped 2-block body
// (the h167 ladder at 8 blocks conflates body with block count).
//
// Floor: the token macro and its two call sites stay (first token s_in, the
// rest s_out), the row loop keeps its trip count r0..r1 step 2 and carries
// exactly one vector op and one store per pair. Everything else — row loads,
// q/k loads, reductions, the v loads and both store classes — is gone.
//
// DEAD-LENS GUARD: the row-loop trip count is driven by r0/r1 (runtime values
// from the index space, not constants), and the stored value depends on j
// (v_f32_mul_b of j and eg), so tpc-clang cannot hoist the store out of the
// loop or delete the token loop. Gate on the trace count, not the exit code.
//
// Index space: dim0 = H * GDN_ROW_BLOCKS. Keep GDN_ROW_BLOCKS in sync with the
// dispatch (gaudi-ops.cpp) and the glue (entry_points.cpp).

#include "sync_gaudi2.h"

#define GDN_ROW_BLOCKS 2

// one token's pass over this item's row range; SRC is s_in on the first token
// and s_out after it (the recurrence is sequential in t). SRC is unused: the
// skeleton keeps only the loop/iteration floor.
#define GDN_TOKEN(SRC)                                                                        \
    {                                                                                         \
        cache_invalidate(SW_D);                                                               \
        const float gt = s_f32_ld_g(gen_addr((int5) {0, h, t, 0, 0}, g));                     \
        const float64 eg = v_exp_f32((float64) gt);                                           \
                                                                                              \
        for (int j = r0; j < r1; j += 2)                                                      \
        {                                                                                     \
            /* the floor: one vector op and one store per pair */                             \
            const float64 x = v_f32_mul_b((float64) (float) (j), eg);                         \
            v_f32_st_tnsr((int5) {0, j, h, 0, 0}, s_out, x);                                  \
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
