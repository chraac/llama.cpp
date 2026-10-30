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
// Head dim: a row is walked as DK/64 chunks of a 64-lane f32 vector, so the
// admitted DK = DV values are 64, 128 and 256 (Llama-3.2's 64, Llama-3.x-3B's
// 128, qwen35's key_length 256). The state that is *per row* — the running max
// M, the sum S, the mask pick — stays one 64-lane vector; only the dot and the
// V accumulator widen. The dot sums the chunks with `v_f32_mac_b` and does ONE
// reduce at the end: NV separate reductions would serialise on the same
// 64-lane reduction tree for no reason. K/V chunks are loaded 128 f16 lanes at
// a time and split through `convert_half128_to_float128`'s two halves, so a
// 256-wide head costs two loads per row, not four.
//
// The three widths are three separate loop nests with *named* vectors (qv0,
// acc0, ...), not arrays and not a shared body behind an `if`. Both of those
// were tried and both miscompile on this toolchain: the shared body through a
// static-inline helper produced NMSE 7e-2 on the 64 path that is exact when the
// branch is folded away, and an array of `float64` with a literal bound made
// the 256 path depend on the surrounding register allocation (the same body
// gave 1e-2 in one build and 1e0 in another). Straight-line code over named
// vectors is the form the shipped tiled GEMV kernels use, and it is the only
// form that has been numerically stable here.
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

// One q head over the whole KV axis when the head row is a single 64-lane
// chunk: the original P1c body, unchanged, so the 64 path keeps the schedule
// every measurement since P1c was taken on.
#define FA_BODY_NV1()                                                         \
    {                                                                         \
        const float64 qv = v_f32_ld_tnsr_b((int5) {0, 0, h, 0, 0}, q);        \
                                                                              \
        float64 M   = -1e30f;                                                 \
        float64 S   = 0.0f;                                                   \
        float64 acc = 0.0f;                                                   \
        float64 mf  = 0.0f;   /* current 64-row mask chunk */                 \
                                                                              \
        for (int r = 0; r < NKV; ++r)                                         \
        {                                                                     \
            if ((r & 63) == 0)                                                \
            {                                                                 \
                mf = convert_half128_to_float128(                             \
                         v_f16_ld_tnsr_b((int5) {r, 0, 0, 0, 0}, mask), SW_LINEAR).v1; \
            }                                                                 \
                                                                              \
            const float64 kv = convert_half128_to_float128(                   \
                                   v_f16_ld_tnsr_b((int5) {0, hk, r, 0, 0}, k), SW_LINEAR).v1; \
            const float64 dot = v_f32_reduce_add(v_f32_mul_b(qv, kv));        \
                                                                              \
            const float64 mv = v_f32_reduce_add(                              \
                v_f32_sel_eq_u32_b(lane, (uint64) (r & 63), mf, 0.0f));       \
                                                                              \
            const float64 s     = v_f32_mac_b(dot, scale, mv);                \
            const float64 Mn    = v_f32_max_b(M, v_f32_max_b(s, -1e30f));     \
            const float64 alpha = v_exp_f32(v_f32_sub_b(M, Mn));              \
            const float64 p     = v_exp_f32(v_f32_sub_b(s, Mn));              \
                                                                              \
            const float64 vv = convert_half128_to_float128(                   \
                                   v_f16_ld_tnsr_b((int5) {0, hk, r, 0, 0}, v), SW_LINEAR).v1; \
                                                                              \
            acc = v_f32_mac_b(acc, alpha, v_f32_mul_b(p, vv));                \
            S   = v_f32_mac_b(S, alpha, p);                                   \
            M   = Mn;                                                         \
        }                                                                     \
                                                                              \
        const float64 s_inv =                                                 \
            v_f32_sel_grt_f32_b(S, 0.0f, v_reciprocal_f32(S), 0.0f);          \
                                                                              \
        v_f32_st_tnsr((int5) {0, h, 0, 0, 0}, out, v_f32_mul_b(acc, s_inv));  \
    }

// head_dim 128: two named chunks per row, one 128-lane f16 load per operand.
#define FA_BODY_NV2()                                                         \
    {                                                                         \
        const float64 qv0 = v_f32_ld_tnsr_b((int5) {0,   0, h, 0, 0}, q);     \
        const float64 qv1 = v_f32_ld_tnsr_b((int5) {64,  0, h, 0, 0}, q);     \
                                                                              \
        float64 M  = -1e30f;                                                  \
        float64 S  = 0.0f;                                                    \
        float64 mf = 0.0f;                                                    \
        float64 acc0 = 0.0f;                                                  \
        float64 acc1 = 0.0f;                                                  \
                                                                              \
        for (int r = 0; r < NKV; ++r)                                         \
        {                                                                     \
            if ((r & 63) == 0)                                                \
            {                                                                 \
                mf = convert_half128_to_float128(                             \
                         v_f16_ld_tnsr_b((int5) {r, 0, 0, 0, 0}, mask), SW_LINEAR).v1; \
            }                                                                 \
                                                                              \
            const float128 kk = convert_half128_to_float128(                  \
                v_f16_ld_tnsr_b((int5) {0, hk, r, 0, 0}, k), SW_LINEAR);      \
            float64 dotv = v_f32_mul_b(qv0, kk.v1);                           \
            dotv = v_f32_mac_b(qv1, kk.v2, dotv);                             \
            const float64 dot = v_f32_reduce_add(dotv);                       \
                                                                              \
            const float64 mv = v_f32_reduce_add(                              \
                v_f32_sel_eq_u32_b(lane, (uint64) (r & 63), mf, 0.0f));       \
                                                                              \
            const float64 s     = v_f32_mac_b(dot, scale, mv);                \
            const float64 Mn    = v_f32_max_b(M, v_f32_max_b(s, -1e30f));     \
            const float64 alpha = v_exp_f32(v_f32_sub_b(M, Mn));              \
            const float64 p     = v_exp_f32(v_f32_sub_b(s, Mn));              \
                                                                              \
            const float128 vv = convert_half128_to_float128(                  \
                v_f16_ld_tnsr_b((int5) {0, hk, r, 0, 0}, v), SW_LINEAR);      \
                                                                              \
            acc0 = v_f32_mac_b(acc0, alpha, v_f32_mul_b(p, vv.v1));           \
            acc1 = v_f32_mac_b(acc1, alpha, v_f32_mul_b(p, vv.v2));           \
            S    = v_f32_mac_b(S, alpha, p);                                  \
            M    = Mn;                                                        \
        }                                                                     \
                                                                              \
        const float64 s_inv =                                                 \
            v_f32_sel_grt_f32_b(S, 0.0f, v_reciprocal_f32(S), 0.0f);          \
                                                                              \
        v_f32_st_tnsr((int5) {0,  h, 0, 0, 0}, out, v_f32_mul_b(acc0, s_inv)); \
        v_f32_st_tnsr((int5) {64, h, 0, 0, 0}, out, v_f32_mul_b(acc1, s_inv)); \
    }

// head_dim 256: four named chunks per row, two 128-lane f16 loads per operand.
//
// q is re-read from the tensor *per row* rather than held across the KV loop.
// That is a correctness decision, not a throughput one: the rung measures the
// same 224.6 ns/row/head either way (a row costs the online-softmax reduction,
// not its loads). With all four q chunks live across the loop this is the only
// body that spills (`st_l_v`/`ld_l_v` of one chunk, VLM 256 B), and the shipped
// compiler schedules the spill store one bundle after the `ld_tnsr` that fills
// it — a long-latency global load feeding a VLM store with no wait between
// them. Once VLM holds a previous kernel's spill (any large op sweep), the
// *first head of each launch* then computes its first chunk from stale data:
// 2-6 % NMSE, exact in isolation, all shapes. Re-reading q keeps every value in
// a register (VLM 0 B) and the unfiltered op suite goes green.
//
// `r & z0` is what keeps the load inside the loop: z0 is a volatile zero in
// `main`, so the index is the same `{c, 0, h}` the other bodies use, but the
// compiler cannot fold it and cannot hoist the load back out of the loop.
#define FA_BODY_NV4()                                                         \
    {                                                                         \
        float64 qv0 = 0.0f;                                                   \
        float64 qv1 = 0.0f;                                                   \
        float64 qv2 = 0.0f;                                                   \
        float64 qv3 = 0.0f;                                                   \
                                                                              \
        float64 M  = -1e30f;                                                  \
        float64 S  = 0.0f;                                                    \
        float64 mf = 0.0f;                                                    \
        float64 acc0 = 0.0f;                                                  \
        float64 acc1 = 0.0f;                                                  \
        float64 acc2 = 0.0f;                                                  \
        float64 acc3 = 0.0f;                                                  \
                                                                              \
        for (int r = 0; r < NKV; ++r)                                         \
        {                                                                     \
            if ((r & 63) == 0)                                                \
            {                                                                 \
                mf = convert_half128_to_float128(                             \
                         v_f16_ld_tnsr_b((int5) {r, 0, 0, 0, 0}, mask), SW_LINEAR).v1; \
            }                                                                 \
                                                                              \
            qv0 = v_f32_ld_tnsr_b((int5) {0,   (r & z0), h, 0, 0}, q);        \
            qv1 = v_f32_ld_tnsr_b((int5) {64,  (r & z0), h, 0, 0}, q);        \
            qv2 = v_f32_ld_tnsr_b((int5) {128, (r & z0), h, 0, 0}, q);        \
            qv3 = v_f32_ld_tnsr_b((int5) {192, (r & z0), h, 0, 0}, q);        \
                                                                              \
            const float128 kk0 = convert_half128_to_float128(                 \
                v_f16_ld_tnsr_b((int5) {0, hk, r, 0, 0}, k), SW_LINEAR);      \
            const float128 kk1 = convert_half128_to_float128(                 \
                v_f16_ld_tnsr_b((int5) {128, hk, r, 0, 0}, k), SW_LINEAR);    \
            float64 dotv = v_f32_mul_b(qv0, kk0.v1);                          \
            dotv = v_f32_mac_b(qv1, kk0.v2, dotv);                            \
            dotv = v_f32_mac_b(qv2, kk1.v1, dotv);                            \
            dotv = v_f32_mac_b(qv3, kk1.v2, dotv);                            \
            const float64 dot = v_f32_reduce_add(dotv);                       \
                                                                              \
            const float64 mv = v_f32_reduce_add(                              \
                v_f32_sel_eq_u32_b(lane, (uint64) (r & 63), mf, 0.0f));       \
                                                                              \
            const float64 s     = v_f32_mac_b(dot, scale, mv);                \
            const float64 Mn    = v_f32_max_b(M, v_f32_max_b(s, -1e30f));     \
            const float64 alpha = v_exp_f32(v_f32_sub_b(M, Mn));              \
            const float64 p     = v_exp_f32(v_f32_sub_b(s, Mn));              \
                                                                              \
            const float128 vv0 = convert_half128_to_float128(                 \
                v_f16_ld_tnsr_b((int5) {0, hk, r, 0, 0}, v), SW_LINEAR);      \
            const float128 vv1 = convert_half128_to_float128(                 \
                v_f16_ld_tnsr_b((int5) {128, hk, r, 0, 0}, v), SW_LINEAR);    \
                                                                              \
            acc0 = v_f32_mac_b(acc0, alpha, v_f32_mul_b(p, vv0.v1));          \
            acc1 = v_f32_mac_b(acc1, alpha, v_f32_mul_b(p, vv0.v2));          \
            acc2 = v_f32_mac_b(acc2, alpha, v_f32_mul_b(p, vv1.v1));          \
            acc3 = v_f32_mac_b(acc3, alpha, v_f32_mul_b(p, vv1.v2));          \
            S    = v_f32_mac_b(S, alpha, p);                                  \
            M    = Mn;                                                        \
        }                                                                     \
                                                                              \
        const float64 s_inv =                                                 \
            v_f32_sel_grt_f32_b(S, 0.0f, v_reciprocal_f32(S), 0.0f);          \
                                                                              \
        v_f32_st_tnsr((int5) {0,   h, 0, 0, 0}, out, v_f32_mul_b(acc0, s_inv)); \
        v_f32_st_tnsr((int5) {64,  h, 0, 0, 0}, out, v_f32_mul_b(acc1, s_inv)); \
        v_f32_st_tnsr((int5) {128, h, 0, 0, 0}, out, v_f32_mul_b(acc2, s_inv)); \
        v_f32_st_tnsr((int5) {192, h, 0, 0, 0}, out, v_f32_mul_b(acc3, s_inv)); \
    }

void main(tensor q, tensor k, tensor v, tensor mask, tensor scale_t, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NHK = get_dim_size(k, 1);   // KV heads
    const int NKV = get_dim_size(k, 2);   // KV rows
    const int NQH = get_dim_size(q, 2);   // q heads
    const int gqa = NQH / NHK;
    const int hd  = get_dim_size(q, 0);   // head dim: 64, 128 or 256
    // A runtime zero for the case-256 body's q re-read (see FA_BODY_NV4). It
    // has to be opaque to the optimiser *and* exact at every descriptor shape
    // the kernel is driven with — the dispatcher declares the mask dim1 = 0
    // while the sim harness passes 1, so a descriptor-derived zero is not
    // portable. A volatile local is: 4 B of SLM, one scalar load per row.
    volatile int z0 = 0;

    const float64 scale = v_f32_ld_g(gen_addr((int5) {0, 0, 0, 0, 0}, scale_t));
    const uint64  lane  = read_lane_id_4b_b();

    if (hd == 64)
    {
        for (int h = start[0]; h < end[0]; ++h)
        {
            const int hk = h / gqa;
            FA_BODY_NV1();
        }
    }
    else if (hd == 128)
    {
        for (int h = start[0]; h < end[0]; ++h)
        {
            const int hk = h / gqa;
            FA_BODY_NV2();
        }
    }
    else
    {
        for (int h = start[0]; h < end[0]; ++h)
        {
            const int hk = h / gqa;
            FA_BODY_NV4();
        }
    }

    sync_publish(word);  // S11: announce this partition
}
