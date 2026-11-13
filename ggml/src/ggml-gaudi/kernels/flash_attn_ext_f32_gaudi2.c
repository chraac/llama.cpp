// flash_attn_ext_f32_gaudi2.c — flash attention (P1c decode, D8 prefill).
//
//   q    : {DK, n_tok, n_head_q}  f32 (n_tok == 1 is the decode graph)
//   k    : {DK, n_head_kv, n_kv}  f16 (a permuted view of the K cache)
//   v    : {DV, n_head_kv, n_kv}  f16 (a permuted view of the V cache)
//   mask : {n_kv, n_tok}          f16 (kq_mask: -inf on masked rows, one row
//                                      per q token)
//   scale: {1}                    f32 (kq_scale)
//   out  : {DV, n_tok, n_head_q}  f32
//
//   out[t, h] = softmax_r(scale * q[t, h] . k[hk(h), r] + mask[t, r]) . v[hk(h), r]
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
// Index space: one work item per (q head, q token), named `h` and `t` in
// `main` and used implicitly by every body below (the same convention as hk,
// NKV, scale). One work point walks the KV rows of its head's KV group and
// keeps the online-softmax state in vectors (max M, sum S, accumulator acc),
// so every per-row value is a 64-lane vector and no scalar/vector round trip
// is needed:
//   * the row score is one MAC + `v_f32_reduce_add`, whose result the LUT
//     reduction leaves in ALL lanes (that is why rms_norm's follow-up shuffle
//     is a no-op);
//   * the mask value is selected out of a 64-row f16 chunk by lane id and
//     broadcast by the same reduce; the chunk comes from the token's own mask
//     row, so the causal prefill mask costs nothing extra;
//   * exp is `v_exp_f32` (tpc-special.h) and runs on the vector.
//
// Prefill: the state is per q row, so a work item is one (head, token) pair and
// holds exactly the state a decode item holds — no array of M/S/acc and no
// register pressure beyond the decode body. The index space is flat over
// both axes so a prefill launch (tokens × heads items) still divides evenly
// across the partitions; ordering h-major means neighbouring items share a KV
// group and read the same K/V rows.
//
// The tile (inventory D8/K29): with a token batch, one work item runs two
// independent online-softmax chains. Heads of one KV group are the axis of
// choice — they share the K row and the V row, and, unlike tokens, they also
// share the *mask* row, so the per-row mask select+reduce is paid once for the
// pair instead of twice. That makes the latency of the two per-row reductions
// overlap (independent chains, same lanes) instead of serialising. Two is the
// register-file limit: four chains, and even two with v_exp_f32's range selects,
// spill (see the body block below and check_no_vlm.cmake). head_dim 256 and
// 3B-style gqa 3 stay single-chain — 256's body already sits at 39 of 40 VRF.
//
// The index space is *not* shrunk for the tile: one item is still one
// (head, token), and the items that do not start a tile exit before touching
// any tensor. That keeps the dispatcher, the glue index space and the
// `fattn_kv` rung byte-identical to the untiled form — a skipped item costs an
// integer divide against a tile's ~NKV x 300 cycles — and it means the tile
// axis can only ever add work, never recompute an item.
//
// Masking: a masked row's score is -inf. It must not poison the running max,
// so the max tracks `max(score, -1e30)` while the *exponent* uses the raw
// score: exp(-inf - M) == 0, and the whole-masked prefix keeps M == -1e30 so
// alpha == exp(0) == 1 with acc still 0. A head whose every row is masked ends
// with S == 0 and writes 0, matching the CPU path (which guards S_inv). The
// tile body reaches the same two facts differently — a clamped fast exp and an
// S threshold — because v_exp_f32's range selects do not fit the register file;
// the body block below spells out why that is exact for this domain.
//
// GQA: heads are visited one at a time (better partition balance than one work
// point per KV group) and hk = h / (n_head_q / n_head_kv).
//
// Accumulation is f32 throughout (llama marks the node GGML_PREC_F32). The CPU
// reference accumulates V in f16; being more accurate than the reference is
// fine at the 5e-4 NMSE gate and required for the model's own tolerance.

#include "sync_gaudi2.h"

// K50 stage (a), h109: one Cephes exp + the decay select instead of the two LUT
// exps in the single-chain bodies. Built as its own ELF
// (flash_attn_ext_f32_cephes, -DFA_CEPHES=1) so the shipped body stays the
// card A/B control by name (GGML_GAUDI_FA_KERNEL); the default compile is
// token-identical to the shipped source.
//
// decay = exp(-|s - M|); the side that was exp(0) becomes a select:
//   s <= M  ->  p = decay, alpha = 1     (Mn = M)
//   s >  M  ->  p = 1,     alpha = decay (Mn = s)
// which is exactly exp(s-Mn) / exp(M-Mn) because at equality Cephes(0) is
// exactly 1.0. -inf and the first-unmasked-row jump from -1e30 stay 0 through
// Cephes' own underflow select (-87.336 -> 0), the same value the LUT exp's
// underflow select gives; the S > 0 store guard then turns an all-masked chain
// into out == 0 unchanged.
//
// NOT applied to the prefill tile body: its two chains share ONE running max,
// so alpha is shared and is not either chain's decay. That body keeps its
// clamped fast exp and acts as an A/A control at n_tok > 1.
#ifndef FA_CEPHES
#define FA_CEPHES 0
#endif

// K50 stage (b), h113: two interleaved softmax chains per decode work item, on
// the Cephes-exp base. Its own ELF (-DFA_CEPHES=1 -DFA_CHAIN2=1) so the shipped
// and stage-(a) bodies stay the A/B controls by name (GGML_GAUDI_FA_KERNEL).
//
// The 2-chain body is the EXISTING prefill tile body (FA_BODY_NV1_T2), selected
// at decode too. A dedicated per-chain-maximum Cephes body was written first
// and spent the register file: 41 VRF and a 768 B VLM spill, both with the
// chains sharing one V vector and with them finished one at a time (the two
// live decay/select triples are the pressure). The tile's form is the plan's
// pre-registered fallback — ONE running max shared by the chains, and the
// clamped fast exp instead of the per-chain decay select — and it fits in the
// cephes ELF's 36 VRF with VLM 0. Sharing the max makes alpha common, so the
// decay select (which is per-chain by construction) cannot be used; the tile's
// exactness argument for the clamp and its 1e-20 all-masked threshold carry
// over unchanged, and the sim proves the all-masked case.
//
// What it buys at decode: the tile body's schedule is 232 words for TWO chains
// (116/chain) against the single cephes body's 195 for one, and its empty
// fraction is 32 % against that body's 60 %. That is the stage-(b) mechanism —
// fill the issue slots — even though the per-row slot bound is 146 (73/chain)
// against the single body's 69.
#ifndef FA_CHAIN2
#define FA_CHAIN2 0
#endif

// h256: the head_dim 256 V accumulator as one x2 pair per 128-lane V load.
//
// The shipped 256 body keeps four 64-lane accumulators and pays 4 VPU ops per
// row on them (4 mul + 4 mac over two 128-lane V chunks, i.e. 8 ops). The pairs
// are the two halves of the same lane mapping, so they can be one float128
// each: acc01 = {rows 0..63, rows 64..127}, acc23 = {rows 128..191, 192..255}.
// Two v_f32_mul_x2_b + two v_f32_mac_x2_b is 4 VPU ops per row -- half.
//
// The arithmetic is the SHIPPED per-lane order, not a reassociation: p*v is
// formed before the MAC and the MAC is acc*alpha + (p*v), exactly
// v_f32_mac_b(acc, alpha, v_f32_mul_b(p, v)). Only the 64-lane operands are
// paired into a 128-lane register, so each lane sees the same mul then mac as
// the control. (`pa = p*alpha` would be wrong: it drops the accumulator
// rescale, giving (acc + p*v)*... instead of acc*alpha + p*v.)
//
// The pv temp is declared after the previous mac so only one 128-lane temp is
// live at a time. Own ELF (-DFA_CEPHES=1 -DFA_CHAIN2=1 -DFA_ACCX2=1) so the
// chains2 control stays the A/B by name.
#ifndef FA_ACCX2
#define FA_ACCX2 0
#endif

#if FA_ACCX2
// The 256 body's accumulator, selected at compile time (see the block above).
// The names stay in the body's block scope so the loop and the stores below
// see them exactly where acc0..acc3 sit in the control.
#define FA_ACC_DECL_256()                                                     \
        float128 acc01;                                                       \
        acc01.v1 = 0.0f;                                                      \
        acc01.v2 = 0.0f;                                                      \
        float128 acc23;                                                       \
        acc23.v1 = 0.0f;                                                      \
        acc23.v2 = 0.0f;
#define FA_ACC_ROW_256(vv0, vv1)                                              \
            const float128 pv0 = v_f32_mul_x2_b((vv0), p, p);                 \
            acc01 = v_f32_mac_x2_b(acc01, alpha, alpha, pv0);                 \
            const float128 pv1 = v_f32_mul_x2_b((vv1), p, p);                 \
            acc23 = v_f32_mac_x2_b(acc23, alpha, alpha, pv1);
#define FA_ACC_STORE_256(s_inv)                                               \
        v_f32_st_tnsr((int5) {0,   t, h, 0, 0}, out,                          \
                      v_f32_mul_b(acc01.v1, (s_inv)));                        \
        v_f32_st_tnsr((int5) {64,  t, h, 0, 0}, out,                          \
                      v_f32_mul_b(acc01.v2, (s_inv)));                        \
        v_f32_st_tnsr((int5) {128, t, h, 0, 0}, out,                          \
                      v_f32_mul_b(acc23.v1, (s_inv)));                        \
        v_f32_st_tnsr((int5) {192, t, h, 0, 0}, out,                          \
                      v_f32_mul_b(acc23.v2, (s_inv)));
#else
#define FA_ACC_DECL_256()                                                     \
        float64 acc0 = 0.0f;                                                  \
        float64 acc1 = 0.0f;                                                  \
        float64 acc2 = 0.0f;                                                  \
        float64 acc3 = 0.0f;
#define FA_ACC_ROW_256(vv0, vv1)                                              \
            acc0 = v_f32_mac_b(acc0, alpha, v_f32_mul_b(p, (vv0).v1));        \
            acc1 = v_f32_mac_b(acc1, alpha, v_f32_mul_b(p, (vv0).v2));        \
            acc2 = v_f32_mac_b(acc2, alpha, v_f32_mul_b(p, (vv1).v1));        \
            acc3 = v_f32_mac_b(acc3, alpha, v_f32_mul_b(p, (vv1).v2));
#define FA_ACC_STORE_256(s_inv)                                               \
        v_f32_st_tnsr((int5) {0,   t, h, 0, 0}, out,                          \
                      v_f32_mul_b(acc0, (s_inv)));                            \
        v_f32_st_tnsr((int5) {64,  t, h, 0, 0}, out,                          \
                      v_f32_mul_b(acc1, (s_inv)));                            \
        v_f32_st_tnsr((int5) {128, t, h, 0, 0}, out,                          \
                      v_f32_mul_b(acc2, (s_inv)));                            \
        v_f32_st_tnsr((int5) {192, t, h, 0, 0}, out,                          \
                      v_f32_mul_b(acc3, (s_inv)));
#endif

#if FA_CEPHES
#define FA_ALPHA_P(s, M, Mn)                                                  \
            const float64 decay = v_exp_cephes_f32(                          \
                v_f32_min_b(v_f32_sub_b((s), (M)), v_f32_sub_b((M), (s))));   \
            const float64 alpha = v_f32_sel_leq_f32_b((s), (M), 1.0f, decay); \
            const float64 p     = v_f32_sel_leq_f32_b((s), (M), decay, 1.0f);
#else
#define FA_ALPHA_P(s, M, Mn)                                                  \
            const float64 alpha = v_exp_f32(v_f32_sub_b((M), (Mn)));          \
            const float64 p     = v_exp_f32(v_f32_sub_b((s), (Mn)));
#endif

// One q head over the whole KV axis when the head row is a single 64-lane
// chunk: the original P1c body, unchanged, so the 64 path keeps the schedule
// every measurement since P1c was taken on.
#define FA_BODY_NV1()                                                         \
    {                                                                         \
        const float64 qv = v_f32_ld_tnsr_b((int5) {0, t, h, 0, 0}, q);        \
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
                         v_f16_ld_tnsr_b((int5) {r, t, 0, 0, 0}, mask), SW_LINEAR).v1; \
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
            FA_ALPHA_P(s, M, Mn)                                              \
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
        v_f32_st_tnsr((int5) {0, t, h, 0, 0}, out, v_f32_mul_b(acc, s_inv));  \
    }

// head_dim 128: two named chunks per row, one 128-lane f16 load per operand.
#define FA_BODY_NV2()                                                         \
    {                                                                         \
        const float64 qv0 = v_f32_ld_tnsr_b((int5) {0,   t, h, 0, 0}, q);     \
        const float64 qv1 = v_f32_ld_tnsr_b((int5) {64,  t, h, 0, 0}, q);     \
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
                         v_f16_ld_tnsr_b((int5) {r, t, 0, 0, 0}, mask), SW_LINEAR).v1; \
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
            FA_ALPHA_P(s, M, Mn)                                              \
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
        v_f32_st_tnsr((int5) {0,  t, h, 0, 0}, out, v_f32_mul_b(acc0, s_inv)); \
        v_f32_st_tnsr((int5) {64, t, h, 0, 0}, out, v_f32_mul_b(acc1, s_inv)); \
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
// `t + (r & z0)` is what keeps the load inside the loop: z0 is a volatile zero
// in `main`, so the index is the same `{c, t, h}` the other bodies use, but the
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
        FA_ACC_DECL_256()                                                     \
                                                                              \
        for (int r = 0; r < NKV; ++r)                                         \
        {                                                                     \
            if ((r & 63) == 0)                                                \
            {                                                                 \
                mf = convert_half128_to_float128(                             \
                         v_f16_ld_tnsr_b((int5) {r, t, 0, 0, 0}, mask), SW_LINEAR).v1; \
            }                                                                 \
                                                                              \
            qv0 = v_f32_ld_tnsr_b((int5) {0,   t + (r & z0), h, 0, 0}, q);    \
            qv1 = v_f32_ld_tnsr_b((int5) {64,  t + (r & z0), h, 0, 0}, q);    \
            qv2 = v_f32_ld_tnsr_b((int5) {128, t + (r & z0), h, 0, 0}, q);    \
            qv3 = v_f32_ld_tnsr_b((int5) {192, t + (r & z0), h, 0, 0}, q);    \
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
            FA_ALPHA_P(s, M, Mn)                                              \
                                                                              \
            const float128 vv0 = convert_half128_to_float128(                 \
                v_f16_ld_tnsr_b((int5) {0, hk, r, 0, 0}, v), SW_LINEAR);      \
            const float128 vv1 = convert_half128_to_float128(                 \
                v_f16_ld_tnsr_b((int5) {128, hk, r, 0, 0}, v), SW_LINEAR);    \
                                                                              \
            FA_ACC_ROW_256(vv0, vv1)                                          \
            S    = v_f32_mac_b(S, alpha, p);                                  \
            M    = Mn;                                                        \
        }                                                                     \
                                                                              \
        const float64 s_inv =                                                 \
            v_f32_sel_grt_f32_b(S, 0.0f, v_reciprocal_f32(S), 0.0f);          \
                                                                              \
        FA_ACC_STORE_256(s_inv)                                               \
    }

// ---- the tile body (D8/K29) ---------------------------------------------
//
// Prefill tile: two q heads of one KV group per work item (the same KV head, so
// one K row and one V row serve both chains) and — the reason heads are
// preferred to tokens — one mask row, so the per-row mask select+reduce is
// paid once for two chains instead of twice. The two chains are independent
// online softmaxes, which is the whole point: the two 64-lane reductions and
// the exp latency per row overlap instead of serialising.
//
// Three things in this body exist purely to make it fit in the 40-entry VRF;
// each was measured with check_no_vlm.cmake (2026-10-31, and every one of them
// is load-bearing — drop any of them and the body spills):
//
//   * ONE running max shared by the chains instead of one each. Mathematically
//     the same softmax (M is just a reference point; a shared one is >= both
//     individual maxima), and it costs one max tree at the top of the row: 3
//     exps per row instead of 4, one live M instead of two.
//   * q is re-read per row (the NV4 trick, `t + (r & z0)` with a volatile zero)
//     instead of held across the loop: two fewer loop-carried vectors, for two
//     loads per row of a 256-B tensor that is in cache anyway.
//   * v_exp_fast_f32 with the argument clamped, not v_exp_f32. v_exp_f32 is
//     v_exp_fast_f32 plus three range selects (underflow -> 0, overflow -> inf,
//     NaN passthrough) and those three selects are what pushes this body over
//     the register file: 142 VLM instructions with plain v_exp_f32, 8 with
//     v_exp_f32 after the q re-read, 0 with the clamp below. Our arguments are
//     all <= 0 and the only special ones are -inf (a masked row) and the jump
//     from -1e30 on the first unmasked row; exp(-80) = 1.8e-35 clamped against
//     that is 35 decades below any live term.
//
// The all-masked chain (every row -inf, M never leaves -1e30, every p ==
// exp(-80) instead of 0) is closed at the store by testing S against 1e-20
// rather than 0: a chain with one unmasked row has p == 1 for its max row, so
// its S >= 1, while an all-masked chain's S is 64 * 1.8e-35. That reproduces
// the CPU path's S_inv guard exactly (out == 0) without needing a vector->scalar
// test inside the loop.
#define FA_EXP_TILE(x) v_exp_fast_f32(v_f32_max_b((x), -80.0f))

#define FA_S_INV_TILE(S)                                                      \
    v_f32_sel_grt_f32_b(S, 1e-20f, v_reciprocal_f32(S), 0.0f)

#define FA_BODY_NV1_T2()                                                      \
    {                                                                         \
        float64 qv0 = 0.0f;                                                   \
        float64 qv1 = 0.0f;                                                   \
        float64 M   = -1e30f;                                                 \
        float64 S0  = 0.0f;  float64 acc0 = 0.0f;                             \
        float64 S1  = 0.0f;  float64 acc1 = 0.0f;                             \
        float64 mf  = 0.0f;   /* current 64-row mask chunk */                 \
                                                                              \
        for (int r = 0; r < NKV; ++r)                                         \
        {                                                                     \
            if ((r & 63) == 0)                                                \
            {                                                                 \
                mf = convert_half128_to_float128(                             \
                         v_f16_ld_tnsr_b((int5) {r, t, 0, 0, 0}, mask), SW_LINEAR).v1; \
            }                                                                 \
                                                                              \
            qv0 = v_f32_ld_tnsr_b((int5) {0, t + (r & z0), h,     0, 0}, q);  \
            qv1 = v_f32_ld_tnsr_b((int5) {0, t + (r & z0), h + 1, 0, 0}, q);  \
                                                                              \
            const float64 kv = convert_half128_to_float128(                   \
                                   v_f16_ld_tnsr_b((int5) {0, hk, r, 0, 0}, k), SW_LINEAR).v1; \
            const float64 d0 = v_f32_reduce_add(v_f32_mul_b(qv0, kv));        \
            const float64 d1 = v_f32_reduce_add(v_f32_mul_b(qv1, kv));        \
                                                                              \
            /* one mask pick for both chains */                               \
            const float64 mv = v_f32_reduce_add(                              \
                v_f32_sel_eq_u32_b(lane, (uint64) (r & 63), mf, 0.0f));       \
                                                                              \
            const float64 s0 = v_f32_mac_b(d0, scale, mv);                    \
            const float64 s1 = v_f32_mac_b(d1, scale, mv);                    \
            const float64 Mn = v_f32_max_b(M, v_f32_max_b(                    \
                                   v_f32_max_b(s0, -1e30f),                   \
                                   v_f32_max_b(s1, -1e30f)));                 \
                                                                              \
            const float64 alpha = FA_EXP_TILE(v_f32_sub_b(M, Mn));            \
            const float64 p0    = FA_EXP_TILE(v_f32_sub_b(s0, Mn));           \
            const float64 p1    = FA_EXP_TILE(v_f32_sub_b(s1, Mn));           \
                                                                              \
            const float64 vv = convert_half128_to_float128(                   \
                                   v_f16_ld_tnsr_b((int5) {0, hk, r, 0, 0}, v), SW_LINEAR).v1; \
                                                                              \
            acc0 = v_f32_mac_b(acc0, alpha, v_f32_mul_b(p0, vv));             \
            acc1 = v_f32_mac_b(acc1, alpha, v_f32_mul_b(p1, vv));             \
            S0   = v_f32_mac_b(S0, alpha, p0);                                \
            S1   = v_f32_mac_b(S1, alpha, p1);                                \
            M    = Mn;                                                        \
        }                                                                     \
                                                                              \
        v_f32_st_tnsr((int5) {0, t, h,     0, 0}, out,                        \
                      v_f32_mul_b(acc0, FA_S_INV_TILE(S0)));                  \
        v_f32_st_tnsr((int5) {0, t, h + 1, 0, 0}, out,                        \
                      v_f32_mul_b(acc1, FA_S_INV_TILE(S1)));                  \
    }

void main(tensor q, tensor k, tensor v, tensor mask, tensor scale_t, tensor out, tensor mailbox, tensor dep_idx, tensor word){
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NHK = get_dim_size(k, 1);   // KV heads
    const int NKV = get_dim_size(k, 2);   // KV rows
    const int NQH = get_dim_size(q, 2);   // q heads
    const int NT  = get_dim_size(q, 1) > 0 ? get_dim_size(q, 1) : 1;  // q tokens
    const int gqa = NQH / NHK;
    const int hd  = get_dim_size(q, 0);   // head dim: 64, 128 or 256
    // A runtime zero for the case-256 body's q re-read (see FA_BODY_NV4). It
    // has to be opaque to the optimiser *and* exact at every descriptor shape
    // the kernel is driven with, so it cannot be derived from a descriptor dim
    // (dim1 carries the token count, and the mask's token axis is 1 for a
    // broadcast mask). A volatile local is both: 4 B of SLM, one scalar load
    // per row.
    volatile int z0 = 0;

    const float64 scale = v_f32_ld_g(gen_addr((int5) {0, 0, 0, 0, 0}, scale_t));
    const uint64  lane  = read_lane_id_4b_b();

    // Work item i -> (h, t), h-major: consecutive items share a KV group and
    // read the same K/V rows. The index space is flat over heads × tokens
    // (D8 prefill) so the launcher's dim0 partitioning divides either axis.
    //
    // Tile selection (D8/K29): only a token batch pays for the tile — at decode
    // the item count is already the head count and the tile would shrink it.
    // gqa bounds the block: heads h and h+1 share a KV head only when they are
    // in the same group, so 2 | gqa (the 1B's 4 and the 27B's 6 qualify; the
    // 3B's 3 does not and keeps the single-chain body). The block's odd items
    // exit before reading any tensor, so the index space stays exactly
    // one-item-per-(head, token) — the dispatcher, the glue index space and the
    // `fattn_kv` rung are untouched by the tile, and a skipped item costs an
    // integer divide against a tile's ~NKV x 300 cycles.
#if FA_CHAIN2
    // Stage (b): the tile body is selected on `gqa` alone at decode too (n_tok
    // == 1). At n_tok > 1 the same body is the prefill tile.
    const bool tile2 = (gqa & 1) == 0;
#else
    const bool tile2 = NT > 1 && (gqa & 1) == 0;
#endif

    if (hd == 64)
    {
        if (tile2)
        {
            for (int i = start[0]; i < end[0]; ++i)
            {
                const int h = i / NT;
                if ((h & 1) != 0)
                {
                    continue;
                }
                const int t  = i - h * NT;
                const int hk = h / gqa;
                FA_BODY_NV1_T2();
            }
        }
        else
        {
            for (int i = start[0]; i < end[0]; ++i)
            {
                const int h  = i / NT;
                const int t  = i - h * NT;
                const int hk = h / gqa;
                FA_BODY_NV1();
            }
        }
    }
    else if (hd == 128)
    {
        for (int i = start[0]; i < end[0]; ++i)
        {
            const int h  = i / NT;
            const int t  = i - h * NT;
            const int hk = h / gqa;
            FA_BODY_NV2();
        }
    }
    else
    {
        for (int i = start[0]; i < end[0]; ++i)
        {
            const int h  = i / NT;
            const int t  = i - h * NT;
            const int hk = h / gqa;
            FA_BODY_NV4();
        }
    }

}
