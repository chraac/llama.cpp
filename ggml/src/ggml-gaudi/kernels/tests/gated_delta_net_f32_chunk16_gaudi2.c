// gated_delta_net_f32_chunk16_gaudi2.c — h215 probe body: the C = 16 chunked
// (parallel) delta rule, Gaudi2 TPC. PRE-CARD COMPILE/FIT GATE ONLY; not
// registered in CMake, the glue or the dispatch.
//
// Shapes (GGUF, h212): D = S_v = 128 (dim0 of q/k/v/s_in/s_out), H = 48 value
// heads, H_q = H_k = 16 q/k heads (head h uses h % 16), 48 delta layers,
// state {128, 128, 48, 1}. This body implements D = 128 only (the plan's
// shape); a 64-wide state would need a one-half build.
//
//   q,k : {D, H_q, T, 1}   v : {D, H, T, 1}
//   g   : {1, H, T, 1}     beta : {1, H, T, 1}     s_in/s_out : {D, D, H, 1}
//   attn: {D, H, T, 1} out                s_out = new state
//
// The shipped body is the token-serial recurrence
//
//   S *= exp(g);  d = (v - S k) beta;  S += d k^T;  out = (S q) / sqrt(D)
//
// and this body computes the SAME recurrence over 16-token chunks with the
// algebra of ggml/src/ggml-cuda/gated-delta-net-mma.cu (same rev), per head,
// chunk [t0, t0+16):
//
//   pfx[t] = sum_{u<=t} g[u]                          (inclusive prefix)
//   A[r][c] = beta_r * exp(pfx_r - pfx_c) * (k_r . k_c)      c < r   (strict)
//   P[r][c] =            exp(pfx_r - pfx_c) * (q_r . k_c)    c <= r
//   delta[r] = beta_r * (v_r - exp(pfx_r) * (S k_r))
//   x = (I + A)^-1 delta                              (forward substitution)
//   out_r = exp(pfx_r) * ((q_r / sqrt(D)) . S) + sum_{c<=r} P[r][c] x_c
//   S' = exp(pfx[valid-1]) S + sum_c exp(pfx[valid-1] - pfx_c) x_c k_c^T
//
// i.e. the CUDA reference's masked intra-chunk Q K^T, K K^T Gram, UT/triangular
// solve, inter-chunk state contraction, and its per-(head, token) gate folding
// (g and beta are per token, never per chunk). q is pre-scaled by
// exp(pfx_r)/sqrt(D) at load, which is the reference's `s.q = q * scale`
// folded with the decay factor of its base output; both terms of out carry
// that factor, so the folding is exact.
//
// Item split (h173: H*1 underfills the TPCs): one item is (head, value slice),
// index space dim0 = H * GDNC_SLICES = 96 at the 27B shape. A slice owns 64
// value rows of the state (lanes 0..63 = the value axis v), so the C x V tile
// (delta / solved / base / out) is one 64-lane vector per token and the q/k
// and state-row loads are lanes = key axis i (two 64-lane halves per row).
//
// ---- the fit gate, and why this file is the second formulation ------------
//
// Attempt 1 (registers-only: the 16 solved rows as scalars, the C x C solve
// expanded to 120 straight-line pairs so every index was a literal) does NOT
// fit. tpc-clang 2.7.33 aborts in Prologue/Epilogue Insertion:
//
//   fatal error: error in backend: Too many vector spills.
//   Available: 16384. Used: 16640.
//
// i.e. the allocator wanted 65 VLM vectors for a body that must reach 40 VRF:
// the C x V tile stays live across every row's straight-line pair list, and
// the scheduler batches the pair loads. No `.tpcasm` is produced, so attempt 1
// has no slot table. (Source and log kept at tmp_h215/...att1...)
//
// This file is the alternative the task pre-registered: hold the C x V tile in
// VLM (the recorded 16 KB budget, not the 80 KB no-lookup one), and roll the C
// loops so no literal-indexed register tile exists.
//
//   VLM: xv[16] (delta -> solved) and bv[16] (base output) = 2 x 16 x 256 B
//        = 8192 B, well inside the 16384 B budget; expected Spill VLM = 0.
//
// The price of rolling the C loops is that the base output needs its own C x V
// array (attempt 1 held it in two registers per group); the win is that the
// solve becomes the reference's real forward substitution and the C x C x V
// work runs at ~20 live vectors.
//
// State: the item copies its 64 state rows from s_in to s_out once, then each
// chunk reads and rewrites s_out in place (the shipped body's s_in -> s_out
// ping-pong collapsed to a copy), so no chunk ever writes s_in.
//
// Source map: stage 1 projections (8 two-token groups, one state pass each,
// the K.S and Q.S dots of both tokens in one v_f32_reduce_x2_add) -> stage 2
// forward substitution + out (one rolled c loop per row) -> stage 3 the chunk
// decay of the solved rows -> stage 4 the state contraction (4 value rows per
// block, rolled over the chunk). Eight state passes at G = 2 is the
// register-limited width; with the tile already in VLM the next structural
// option is G = 4 (four passes, ~46 kB -> ~26 kB per head-token), which the
// fit gate does not measure.

#include "sync_gaudi2.h"

#define GDNC_C      16   // tokens per chunk
#define GDNC_V      64   // value rows per item (one 64-lane vector)
#define GDNC_SLICES 2    // value slices per head -> 96 items at H = 48
#define GDNC_VB     4    // state rows per state-update block

// broadcast lane I of V to all 64 lanes (V's other lanes must be zero)
#define GDNC_BC(V, I) \
    v_f32_reduce_add(v_f32_sel_eq_u32_b(lane, (uint64) (I), (V), (float64) 0.0f))

// shuffle direction: broadcast element I inside every 16-lane group
// (shuffle_transpose_f32_gaudi2.c: measured encoding, bit 7 = enable)
#define GDNC_DIR(I) ((uchar256) (0x80 | ((I) & 7) | (((I) & 8) << 2)))

void main(tensor q, tensor k, tensor v, tensor g, tensor beta,
          tensor s_in, tensor attn, tensor s_out,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int SV  = get_dim_size(s_in, 0);      // 128 (D = 128 only)
    const int NTw = get_dim_size(v, 2);
    const int NT  = NTw > 0 ? NTw : 1;
    const int HQ  = get_dim_size(q, 1);
    const int HK  = get_dim_size(k, 1);

    if (SV != 128 || HQ < 1 || HK < 1)
    {
        return;                                  // this body is the 128 form
    }

    const float64 inv_sqrt = v_rsqrt_f32((float) SV);
    const uint64  lane     = read_lane_id_4b_b();

    for (int item = start[0]; item < end[0]; ++item)
    {
        const int h   = item / GDNC_SLICES;
        const int sl  = item - h * GDNC_SLICES;
        const int v0  = sl * GDNC_V;
        const int qhh = h % HQ;
        const int khh = h % HK;

        // Seed s_out with this item's slice of s_in, then every chunk reads
        // and rewrites s_out in place (a chunk never writes s_in).
        cache_invalidate(SW_D);
        for (int rr = 0; rr < GDNC_V; ++rr)
        {
            v_f32_st_tnsr((int5) {0,  v0 + rr, h, 0, 0}, s_out,
                          v_f32_ld_tnsr_b((int5) {0,  v0 + rr, h, 0, 0}, s_in));
            v_f32_st_tnsr((int5) {64, v0 + rr, h, 0, 0}, s_out,
                          v_f32_ld_tnsr_b((int5) {64, v0 + rr, h, 0, 0}, s_in));
        }
        cache_flush();

        // The C x V working set, lanes = v. xv[c] is delta_c until stage 2
        // solves row c and the solved row afterwards; bv[c] is base_c. Both
        // arrays are indexed only dynamically, so they live in VLM.
        float64 xv[GDNC_C];
        float64 bv[GDNC_C];

        for (int t0 = 0; t0 < NT; t0 += GDNC_C)
        {
            const int valid = NT - t0 < GDNC_C ? NT - t0 : GDNC_C;

            // ---- per-token gates: lanes 0..15 = the chunk's tokens ---------
            float64 gv = (float64) 0.0f;
            for (int i = 0; i < GDNC_C; ++i)
            {
                const int ti = t0 + i < NT ? t0 + i : NT - 1;
                gv = v_f32_sel_eq_u32_b(lane, (uint64) i,
                         (float64) s_f32_ld_g(gen_addr((int5) {0, h, ti, 0, 0}, g)), gv);
            }
            if (valid < GDNC_C)
            {
                gv = v_f32_sel_less_u32_b(lane, (uint64) valid, gv, (float64) 0.0f);
            }

            // inclusive prefix scan inside lanes 0..15
            float64 pfx = (float64) 0.0f;
            for (int i = 0; i < GDNC_C; ++i)
            {
                const float64 gb = v_f32_shuffle_b(gv, GDNC_DIR(i), 0, (float64) 0.0f);
                pfx = v_f32_add_b(pfx, v_f32_sel_less_u32_b(
                    lane, (uint64) i, (float64) 0.0f, gb));
            }

            float64 betv = (float64) 0.0f;
            for (int i = 0; i < GDNC_C; ++i)
            {
                const int ti = t0 + i < NT ? t0 + i : NT - 1;
                betv = v_f32_sel_eq_u32_b(lane, (uint64) i,
                           (float64) s_f32_ld_g(gen_addr((int5) {0, h, ti, 0, 0}, beta)),
                           betv);
            }

            cache_invalidate(SW_D);

            // ---- stage 1: delta and base, 2 tokens per state pass ---------
            for (int gc = 0; gc < GDNC_C; gc += 2)
            {
                const int ta = t0 + gc     < NT ? t0 + gc     : NT - 1;
                const int tb = t0 + gc + 1 < NT ? t0 + gc + 1 : NT - 1;

                const float64 egA = v_exp_f32(GDNC_BC(pfx, gc));
                const float64 egB = v_exp_f32(GDNC_BC(pfx, gc + 1));
                const float64 btA = GDNC_BC(betv, gc);
                const float64 btB = GDNC_BC(betv, gc + 1);
                const float64 beA = v_f32_mul_b(btA, egA);   // beta * decay
                const float64 beB = v_f32_mul_b(btB, egB);
                const float64 qsA = v_f32_mul_b(egA, inv_sqrt);
                const float64 qsB = v_f32_mul_b(egB, inv_sqrt);

                const float64 qa0 = v_f32_mul_b(
                    v_f32_ld_tnsr_b((int5) {0,  qhh, ta, 0, 0}, q), qsA);
                const float64 qa1 = v_f32_mul_b(
                    v_f32_ld_tnsr_b((int5) {64, qhh, ta, 0, 0}, q), qsA);
                const float64 ka0 = v_f32_ld_tnsr_b((int5) {0,  khh, ta, 0, 0}, k);
                const float64 ka1 = v_f32_ld_tnsr_b((int5) {64, khh, ta, 0, 0}, k);
                const float64 qb0 = v_f32_mul_b(
                    v_f32_ld_tnsr_b((int5) {0,  qhh, tb, 0, 0}, q), qsB);
                const float64 qb1 = v_f32_mul_b(
                    v_f32_ld_tnsr_b((int5) {64, qhh, tb, 0, 0}, q), qsB);
                const float64 kb0 = v_f32_ld_tnsr_b((int5) {0,  khh, tb, 0, 0}, k);
                const float64 kb1 = v_f32_ld_tnsr_b((int5) {64, khh, tb, 0, 0}, k);
                const float64 vva = v_f32_mul_b(
                    v_f32_ld_tnsr_b((int5) {v0, h, ta, 0, 0}, v), btA);
                const float64 vvb = v_f32_mul_b(
                    v_f32_ld_tnsr_b((int5) {v0, h, tb, 0, 0}, v), btB);

                float64 da = (float64) 0.0f, db = (float64) 0.0f;
                float64 ba = (float64) 0.0f, bb = (float64) 0.0f;
                for (int vr = 0; vr < GDNC_V; ++vr)
                {
                    const float64 m0 = v_f32_ld_tnsr_b(
                        (int5) {0,  v0 + vr, h, 0, 0}, s_out);
                    const float64 m1 = v_f32_ld_tnsr_b(
                        (int5) {64, v0 + vr, h, 0, 0}, s_out);
                    const float128 ra = v_f32_reduce_x2_add(
                        v_f32_mac_b(m1, ka1, v_f32_mul_b(m0, ka0)),
                        v_f32_mac_b(m1, qa1, v_f32_mul_b(m0, qa0)));
                    const float128 rb = v_f32_reduce_x2_add(
                        v_f32_mac_b(m1, kb1, v_f32_mul_b(m0, kb0)),
                        v_f32_mac_b(m1, qb1, v_f32_mul_b(m0, qb0)));
                    da = v_f32_sel_eq_u32_b(lane, (uint64) vr,
                             v_f32_sub_b(vva, v_f32_mul_b(beA, ra.v1)), da);
                    ba = v_f32_sel_eq_u32_b(lane, (uint64) vr, ra.v2, ba);
                    db = v_f32_sel_eq_u32_b(lane, (uint64) vr,
                             v_f32_sub_b(vvb, v_f32_mul_b(beB, rb.v1)), db);
                    bb = v_f32_sel_eq_u32_b(lane, (uint64) vr, rb.v2, bb);
                }
                xv[gc]     = da;
                bv[gc]     = ba;
                xv[gc + 1] = db;
                bv[gc + 1] = bb;
            }

            // ---- stage 2: forward substitution of (I + A) x = delta, then
            // the out product row by row (the reference's UT solve) ---------
            for (int r = 0; r < valid; ++r)
            {
                const int     tr   = t0 + r;
                const float64 pfr  = GDNC_BC(pfx, r);
                const float64 brow = v_f32_sel_less_u32_b(
                    lane, (uint64) GDNC_C,
                    v_exp_f32(v_f32_sub_b(pfr, pfx)), (float64) 0.0f);
                const float64 btR  = GDNC_BC(betv, r);
                const float64 qsR  = v_f32_mul_b(v_exp_f32(pfr), inv_sqrt);
                const float64 kr0  = v_f32_ld_tnsr_b((int5) {0,  khh, tr, 0, 0}, k);
                const float64 kr1  = v_f32_ld_tnsr_b((int5) {64, khh, tr, 0, 0}, k);
                const float64 qr0  = v_f32_mul_b(
                    v_f32_ld_tnsr_b((int5) {0,  qhh, tr, 0, 0}, q), qsR);
                const float64 qr1  = v_f32_mul_b(
                    v_f32_ld_tnsr_b((int5) {64, qhh, tr, 0, 0}, q), qsR);

                float64 xr  = xv[r];
                float64 orr = bv[r];
                for (int c = 0; c < r; ++c)
                {
                    const float64 kc0 = v_f32_ld_tnsr_b(
                        (int5) {0,  khh, t0 + c, 0, 0}, k);
                    const float64 kc1 = v_f32_ld_tnsr_b(
                        (int5) {64, khh, t0 + c, 0, 0}, k);
                    const float128 dk = v_f32_reduce_x2_add(
                        v_f32_mac_b(kc1, kr1, v_f32_mul_b(kc0, kr0)),
                        v_f32_mac_b(kc1, qr1, v_f32_mul_b(kc0, qr0)));
                    const float64 fc = GDNC_BC(brow, c);
                    const float64 xc = xv[c];
                    xr  = v_f32_sub_b(xr, v_f32_mul_b(
                              xc, v_f32_mul_b(v_f32_mul_b(fc, dk.v1), btR)));
                    orr = v_f32_mac_b(xc, v_f32_mul_b(fc, dk.v2), orr);
                }
                // the diagonal: P[r][r] = dot(q_r, k_r), exp(0) = 1
                orr = v_f32_mac_b(xr, v_f32_reduce_add(
                          v_f32_mac_b(kr1, qr1, v_f32_mul_b(kr0, qr0))), orr);
                xv[r] = xr;
                v_f32_st_tnsr((int5) {v0, h, tr, 0, 0}, attn, orr);
            }

            // ---- stage 3: the chunk-end decay of the solved rows ----------
            const float64 pfe = GDNC_BC(pfx, valid - 1);
            const float64 dec = v_exp_f32(pfe);
            for (int c = 0; c < valid; ++c)
            {
                xv[c] = v_f32_mul_b(xv[c],
                            v_exp_f32(v_f32_sub_b(pfe, GDNC_BC(pfx, c))));
            }

            // ---- stage 4: S' = dec S + sum_c x_c k_c^T, in place ----------
            for (int vb = 0; vb < GDNC_V; vb += GDNC_VB)
            {
                const int r0 = v0 + vb;
                float64 sa0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  r0,     h, 0, 0}, s_out), dec);
                float64 sb0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, r0,     h, 0, 0}, s_out), dec);
                float64 sa1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  r0 + 1, h, 0, 0}, s_out), dec);
                float64 sb1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, r0 + 1, h, 0, 0}, s_out), dec);
                float64 sa2 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  r0 + 2, h, 0, 0}, s_out), dec);
                float64 sb2 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, r0 + 2, h, 0, 0}, s_out), dec);
                float64 sa3 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  r0 + 3, h, 0, 0}, s_out), dec);
                float64 sb3 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, r0 + 3, h, 0, 0}, s_out), dec);
                for (int c = 0; c < valid; ++c)
                {
                    const float64 kc0 = v_f32_ld_tnsr_b(
                        (int5) {0,  khh, t0 + c, 0, 0}, k);
                    const float64 kc1 = v_f32_ld_tnsr_b(
                        (int5) {64, khh, t0 + c, 0, 0}, k);
                    const float64 xc  = xv[c];
                    sa0 = v_f32_mac_b(kc0, GDNC_BC(xc, vb + 0), sa0);
                    sb0 = v_f32_mac_b(kc1, GDNC_BC(xc, vb + 0), sb0);
                    sa1 = v_f32_mac_b(kc0, GDNC_BC(xc, vb + 1), sa1);
                    sb1 = v_f32_mac_b(kc1, GDNC_BC(xc, vb + 1), sb1);
                    sa2 = v_f32_mac_b(kc0, GDNC_BC(xc, vb + 2), sa2);
                    sb2 = v_f32_mac_b(kc1, GDNC_BC(xc, vb + 2), sb2);
                    sa3 = v_f32_mac_b(kc0, GDNC_BC(xc, vb + 3), sa3);
                    sb3 = v_f32_mac_b(kc1, GDNC_BC(xc, vb + 3), sb3);
                }
                v_f32_st_tnsr((int5) {0,  r0,     h, 0, 0}, s_out, sa0);
                v_f32_st_tnsr((int5) {64, r0,     h, 0, 0}, s_out, sb0);
                v_f32_st_tnsr((int5) {0,  r0 + 1, h, 0, 0}, s_out, sa1);
                v_f32_st_tnsr((int5) {64, r0 + 1, h, 0, 0}, s_out, sb1);
                v_f32_st_tnsr((int5) {0,  r0 + 2, h, 0, 0}, s_out, sa2);
                v_f32_st_tnsr((int5) {64, r0 + 2, h, 0, 0}, s_out, sb2);
                v_f32_st_tnsr((int5) {0,  r0 + 3, h, 0, 0}, s_out, sa3);
                v_f32_st_tnsr((int5) {64, r0 + 3, h, 0, 0}, s_out, sb3);
            }

            cache_flush();
        }
    }
}
