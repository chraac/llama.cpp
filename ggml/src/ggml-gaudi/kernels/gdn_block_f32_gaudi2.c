// gdn_block_f32_gaudi2.c — the qwen3.5 delta-net tower as ONE launch (h36).
//
// The per-SSM-layer device graph today is ~10 launches with ~3 host splits
// between them: the two gates, the two L2 norms, the recurrence and the state
// write-back all touch the same {S_v, H, T} planes, and every launch is a
// descriptor build + a cross-queue fan-out + a dependency edge. This kernel
// owns all of it from the raw projections:
//
//   beta           = sigmoid(beta_raw)
//   gate           = softplus(alpha_raw + dt) * a_mul
//   q' / k'        = l2norm(q_raw) / l2norm(k_raw)     (rms_norm(eps/n) * 1/sqrt(n))
//   recurrence     = the gated delta rule (gated_delta_net_f32's body)
//   state write    = straight into the cache view (the CPY is skipped)
//
// Operand order (positional, the launcher's descriptor):
//   q     {S_v, H_q, T}   f32  raw conv output view (strided)
//   k     {S_v, H_k, T}   f32  raw conv output view
//   v     {S_v, H_v, T}   f32  raw conv output view
//   beta  {1,  H_v, T}    f32  the beta projection (pre-sigmoid)
//   alpha {H_v, T}        f32  the alpha projection (pre-add/softplus)
//   dt    {H_v}           f32  ssm_dt bias
//   amul  {H_v}           f32  ssm_a (-A_log.exp())
//   s_in  {S_v, S_v, H_v} f32  recurrent state, transposed (M[j][i] = S[i][j])
//   attn  {S_v, H_v, T}   f32  out (the GDN op's dst)
//   s_out {S_v, S_v, H_v} f32  out (the state CPY's destination, written direct)
//   epsn  {1}             f32  eps/n (the RMS_NORM op's eps)
//   invn  {1}             f32  1/sqrt(n) (the following SCALE op's factor)
//
// The norm is written to match rms_norm_f32 + scale_f32 operand for operand
// (mean = sum * (1/K) + eps; y = x * rsqrt(mean); y *= 1/sqrt(n)) so the block
// and the unfused launches are bit-identical on the same bytes -- the in-run
// check (GGML_GAUDI_GDN_BLOCK_CHECK) compares exactly that.
//
// Index space: dim0 = H_v * GDN_ROW_BLOCKS (same as the recurrence kernel);
// rows are independent, so the split does not change the recurrence.

#include "sync_gaudi2.h"

#define GDN_ROW_BLOCKS 8

// l2norm(x) for one (head, token) row, as the two-op graph computes it.
// S_v is 64 or 128 (the recurrence kernel's existing assumption).
//
// eps_n < 0 selects the PRE-NORMED form: the graph's rms_norm already ran (it
// stays on the CPU for a strided conv-output view), so the input here is the
// RMS-normed tensor and only the SCALE factor is applied -- the same single
// multiply scale_f32 does. Otherwise the block owns the whole l2 norm.
//
// Only the resulting per-(head, token) scale is kept: the operand rows are
// re-loaded inside the row loop, which is what keeps this kernel out of VLM
// (see GDN_TOKEN).
#define GDN_L2NORM(X, T, HX, SC)                                                     \
    {                                                                                \
        float64 sc = 1.0f;                                                           \
        if (eps_s >= 0.0f)                                                           \
        {                                                                            \
            float64 ssq = 0.0f;                                                      \
            for (int kk = 0; kk < SV; kk += 64)                                      \
            {                                                                        \
                const float64 xk = v_f32_ld_tnsr_b((int5) {kk, HX, T, 0, 0}, X);      \
                ssq = v_f32_mac_b(xk, xk, ssq);                                      \
            }                                                                        \
            const float64 red  = v_f32_reduce_add(ssq);                              \
            const float64 ssum = v_f32_shuffle_b(red, (uchar256) 0x80, 0, red);      \
            const float64 mean = v_f32_add_b(v_f32_mul_b(ssum, 1.0f / (float) SV), eps_n); \
            sc = v_rsqrt_f32(mean);                                                  \
        }                                                                            \
        SC = v_f32_mul_b(sc, inv_n);                                                 \
    }

// one token's pass over this item's row range; SRC is s_in on the first token
// and s_out after it (the recurrence is sequential in t)
//
// Register budget: this kernel must not spill (see check_no_vlm.cmake and the
// h14 stale-spill trap -- at -O2 the allocator emitted 15 st_l_v pairs, the
// simulator still passed and the card computed garbage). Live across the row
// loop is therefore only the two per-token scales, exp(g), sigmoid(beta),
// k.q and 1/sqrt(S_v); the q/k rows are loaded per row exactly as the
// recurrence kernel loads them. That form allocates with zero spills at -O2.
#define GDN_TOKEN(SRC, T)                                                                    \
    {                                                                                        \
        const float64 eg = v_exp_f32(gt);                                                    \
        const float64 kq = v_f32_reduce_add(v_f32_mac_b(                                     \
            v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  kh, T, 0, 0}, k), sk),                   \
            v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  qh, T, 0, 0}, q), sq),                   \
            v_f32_mul_b(v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, kh, T, 0, 0}, k), sk),       \
                        v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, qh, T, 0, 0}, q), sq))));    \
                                                                                             \
        for (int j = r0; j < r1; ++j)                                                        \
        {                                                                                    \
            const float64 a0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  j, h, 0, 0}, SRC), eg); \
            const float64 a1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j, h, 0, 0}, SRC), eg); \
            const float64 k0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  kh, T, 0, 0}, k), sk);  \
            const float64 k1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, kh, T, 0, 0}, k), sk);  \
            const float64 q0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  qh, T, 0, 0}, q), sq);  \
            const float64 q1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, qh, T, 0, 0}, q), sq);  \
                                                                                             \
            const float64 mka = v_f32_reduce_add(v_f32_mac_b(a0, k0, v_f32_mul_b(a1, k1)));  \
            const float64 mqa = v_f32_reduce_add(v_f32_mac_b(a0, q0, v_f32_mul_b(a1, q1)));  \
                                                                                             \
            const float64 vj = s_f32_ld_g(gen_addr((int5) {j, h, T, 0, 0}, v));              \
            const float64 d  = v_f32_mul_b(v_f32_sub_b(vj, mka), bet);                       \
                                                                                             \
            v_f32_st_tnsr((int5) {0,  j, h, 0, 0}, s_out, v_f32_mac_b(k0, d, a0));           \
            v_f32_st_tnsr((int5) {64, j, h, 0, 0}, s_out, v_f32_mac_b(k1, d, a1));           \
                                                                                             \
            const float64 oa = v_f32_mul_b(v_f32_mac_b(d, kq, mqa), inv_sqrt);               \
            v_f32_st_tnsr_partial((int5) {j, h, T, 0, 0}, attn, oa, 0, 0);                   \
        }                                                                                    \
    }

// the two gates for one (head, token), as unary_f32 + add + mul compute them.
// dt/amul are re-loaded per token rather than kept live across the row loop:
// two more scalar loads are free next to an 8-row pass, and they buy back two
// VRF entries (see GDN_TOKEN).
#define GDN_GATES(T)                                                                         \
    const float64 dth = s_f32_ld_g(gen_addr((int5) {h, 0, 0, 0, 0}, dt));                    \
    const float64 amh = s_f32_ld_g(gen_addr((int5) {h, 0, 0, 0, 0}, amul));                  \
    const float64 bt  = s_f32_ld_g(gen_addr((int5) {0, h, T, 0, 0}, beta));                  \
    const float64 al  = s_f32_ld_g(gen_addr((int5) {h, T, 0, 0, 0}, alpha));                 \
    const float64 alb = v_f32_add_b(al, dth);                                                \
    const float64 sp  = v_f32_add_b(v_f32_max_b(alb, 0.0f),                                  \
                                    v_log_f32(v_f32_add_b(1.0f,                              \
                                        v_exp_f32(v_f32_mul_b(v_f32_abs_b(alb), -1.0f)))));  \
    const float64 gt  = v_f32_mul_b(sp, amh);                                                \
    const float64 bet = v_sigmoid_f32(bt);

// inputs first, then outputs: the launcher's dependency registration keys on
// that split, so the two scalar words must not sit after the outputs.
void main(tensor q, tensor k, tensor v, tensor beta, tensor alpha, tensor dt, tensor amul,
          tensor s_in, tensor epsn, tensor invn, tensor attn, tensor s_out,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int SV = get_dim_size(s_in, 0);   // 64 or 128
    const int NT = get_dim_size(v, 2);      // tokens
    const int HQ = get_dim_size(q, 1);
    const int HK = get_dim_size(k, 1);
    const int RP = SV / GDN_ROW_BLOCKS;     // rows per item

    // scalar form for the branch below (a float64 compare would be a vector)
    const float   eps_s = s_f32_ld_g(gen_addr((int5) {0, 0, 0, 0, 0}, epsn));
    const float64 eps_n = (float64) eps_s;
    const float64 inv_n = v_f32_ld_g(gen_addr((int5) {0, 0, 0, 0, 0}, invn));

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
            GDN_GATES(0)
            float64 sq, sk;
            GDN_L2NORM(q, 0, qh, sq)
            GDN_L2NORM(k, 0, kh, sk)
            GDN_TOKEN(s_in, 0)
        }
        for (int t = 1; t < NT; ++t)
        {
            GDN_GATES(t)
            float64 sq, sk;
            GDN_L2NORM(q, t, qh, sq)
            GDN_L2NORM(k, t, kh, sk)
            GDN_TOKEN(s_out, t)
        }
    }
}
