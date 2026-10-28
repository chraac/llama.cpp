// flash_attn_ext_f32_gaudi2.c — decode flash attention (P1c).
//
//   q    : {DK, 1, n_head_q}  f32    (decode: one query token)
//   k    : {DK, n_head_kv, n_kv} f16 (a permuted view of the K cache)
//   v    : {DV, n_head_kv, n_kv} f16 (a permuted view of the V cache)
//   mask : {n_kv, 1, 1, 1}    f16    (kq_mask: -inf on masked rows)
//   scale: {1}                f32    (kq_scale)
//   out  : {DV, n_head_q, 1}  f32
//
//   out[h] = softmax_r(scale * q[h] . k[hk(h), r] + mask[r]) . v[hk(h), r]
//
// This is the fused replacement for CONT(transpose(v)) -> MUL_MAT(kq) ->
// SOFT_MAX -> MUL_MAT(kqv): with it claimed the whole attention tower is one
// device node, so the CPU no longer sits between the rope/cache writes and the
// output projection.
//
// Index space: dim0 = q heads (the partitioned axis). One work point walks the
// KV rows of its head's KV group and keeps the online-softmax state in vectors
// (max M, sum S, accumulator acc), so every per-row value is a 64-lane vector
// and no scalar/vector round trip is needed:
//   * the row score is one MAC + `v_f32_reduce_add`, whose result the LUT
//     reduction leaves in ALL lanes (that is why rms_norm's follow-up shuffle
//     is a no-op);
//   * the mask value is selected out of a 64-row f16 chunk by lane id and
//     broadcast by the same reduce;
//   * exp is `v_exp_f32` (tpc-special.h) and runs on the vector.
//
// Masking: a masked row's score is -inf. It must not poison the running max,
// so the max tracks `max(score, -1e30)` while the *exponent* uses the raw
// score: exp(-inf - M) == 0, and the whole-masked prefix keeps M == -1e30 so
// alpha == exp(0) == 1 with acc still 0. A head whose every row is masked ends
// with S == 0 and writes 0, matching the CPU path (which guards S_inv).
//
// GQA: heads are visited one at a time (better partition balance than one work
// point per KV group) and hk = h / (n_head_q / n_head_kv).
//
// Accumulation is f32 throughout (llama marks the node GGML_PREC_F32). The CPU
// reference accumulates V in f16; being more accurate than the reference is
// fine at the 5e-4 NMSE gate and required for the model's own tolerance.

#include "sync_gaudi2.h"

void main(tensor q, tensor k, tensor v, tensor mask, tensor scale_t, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int DK  = get_dim_size(q, 0);   // head dim (== 64, the claim)
    const int NHK = get_dim_size(k, 1);   // KV heads
    const int NKV = get_dim_size(k, 2);   // KV rows
    const int NQH = get_dim_size(q, 2);   // q heads
    const int gqa = NQH / NHK;

    const float64 scale = v_f32_ld_g(gen_addr((int5) {0, 0, 0, 0, 0}, scale_t));
    const uint64  lane  = read_lane_id_4b_b();

    for (int h = start[0]; h < end[0]; ++h)
    {
        const int     hk = h / gqa;
        const float64 qv = v_f32_ld_tnsr_b((int5) {0, 0, h, 0, 0}, q);

        float64 M   = -1e30f;
        float64 S   = 0.0f;
        float64 acc = 0.0f;
        float64 mf  = 0.0f;   // current 64-row mask chunk

        for (int r = 0; r < NKV; ++r)
        {
            if ((r & 63) == 0)
            {
                mf = convert_half128_to_float128(
                         v_f16_ld_tnsr_b((int5) {r, 0, 0, 0, 0}, mask), SW_LINEAR).v1;
            }

            const float64 kv = convert_half128_to_float128(
                                   v_f16_ld_tnsr_b((int5) {0, hk, r, 0, 0}, k), SW_LINEAR).v1;
            const float64 dot = v_f32_reduce_add(v_f32_mul_b(qv, kv));

            // this row's mask value: keep its lane, then the reduce broadcasts
            const float64 mv = v_f32_reduce_add(
                v_f32_sel_eq_u32_b(lane, (uint64) (r & 63), mf, 0.0f));

            const float64 s     = v_f32_mac_b(dot, scale, mv);        // may be -inf
            const float64 Mn    = v_f32_max_b(M, v_f32_max_b(s, -1e30f));
            const float64 alpha = v_exp_f32(v_f32_sub_b(M, Mn));
            const float64 p     = v_exp_f32(v_f32_sub_b(s, Mn));      // masked -> 0

            const float64 vv = convert_half128_to_float128(
                                   v_f16_ld_tnsr_b((int5) {0, hk, r, 0, 0}, v), SW_LINEAR).v1;

            acc = v_f32_mac_b(acc, alpha, v_f32_mul_b(p, vv));
            S   = v_f32_mac_b(S, alpha, p);
            M   = Mn;
        }

        // 1/S with the all-masked guard the CPU path uses (S == 0 -> 0)
        const float64 s_inv = v_f32_sel_grt_f32_b(S, 0.0f, v_reciprocal_f32(S), 0.0f);

        v_f32_st_tnsr((int5) {0, h, 0, 0, 0}, out, v_f32_mul_b(acc, s_inv));
    }

    sync_publish(word);  // S11: announce this partition
}
