// gdn_block_f32_gaudi2.c — the qwen3.5 delta-net tower as ONE launch (h36).
//
// The per-SSM-layer device graph today is ~10 launches with ~3 host splits
// between them: the two gates, the two L2 norms, the recurrence and the state
// write-back all touch the same {S_v, H, T} planes, and every launch is a
// descriptor build + a cross-queue fan-out + a dependency edge. This kernel
// owns all of it from the raw projections:
//
//   q' / k'        = l2norm(q_raw) / l2norm(k_raw)     (rms_norm(eps/n) * 1/sqrt(n))
//   recurrence     = the gated delta rule (gated_delta_net_f32's body)
//   state write    = straight into the cache view (the CPY is skipped)
//
// The two gates are NOT computed here (h39). They are the backend's own
// SIGMOID / ADD-broadcast / SOFTPLUS / MUL launches, left on the device, and
// the block reads their results exactly as gated_delta_net_f32 does. That is a
// correctness requirement, not a simplification: sigmoid + exp + log + rsqrt
// together exceed the TPC's LUT cache (the compile warns "number of requested
// special function IDs exceeds LUT cache capacity"; a miss returns garbage and
// the simulator cannot see it). The norm is not computed here either -- the
// graph's rms_norm has already run and this kernel applies only the SCALE
// factor. What remains is the recurrence, whose special-function set is a
// subset of the card-proven gated_delta_net_f32's.
// See check_no_lut_overflow.cmake.
//
// Operand order (positional, the launcher's descriptor):
//   q     {S_v, H_q, T}   f32  raw conv output view (strided)
//   k     {S_v, H_k, T}   f32  raw conv output view
//   v     {S_v, H_v, T}   f32  raw conv output view
//   beta  {1,  H_v, T}    f32  sigmoid(beta projection)   -- already gated
//   gate  {1,  H_v, T}    f32  softplus(alpha + dt) * a   -- already gated
//   s_in  {S_v, S_v, H_v} f32  recurrent state, transposed (M[j][i] = S[i][j])
//   invn  {1}             f32  1/sqrt(n) (the SCALE op's factor)
//   attn  {S_v, H_v, T}   f32  out (the GDN op's dst)
//   s_out {S_v, S_v, H_v} f32  out (the state CPY's destination, written direct)
//
// Bit-exactness with the unfused launches: the q/k the block reads are the
// RMS-normed tensors, and its one multiply is the SCALE's factor, so the
// products are bit-identical on the same bytes -- the in-run check
// (GGML_GAUDI_GDN_BLOCK_CHECK) compares exactly that.
//
// Index space: dim0 = H_v * GDN_ROW_BLOCKS (same as the recurrence kernel);
// rows are independent, so the split does not change the recurrence.

#include "sync_gaudi2.h"

#define GDN_ROW_BLOCKS 8

// l2norm(x) for one (head, token) row: the graph's rms_norm has already run
// (it stays on the CPU for a strided conv-output view), so this is only the
// SCALE factor -- the same single multiply scale_f32 does. The kernel does NOT
// compute a norm: h39 removed the `eps_n >= 0` branch that would have, because
// it was dead (the dispatch always passes the pre-normed form) and its
// rsqrt+shuffle+reduce requests were what tipped the kernel over the TPC LUT
// cache. Keep it that way: this file's special-function budget is the
// recurrence's alone (check_no_lut_overflow.cmake).
#define GDN_L2NORM(X, T, HX, SC)                                                     \
    {                                                                                \
        (void) X; (void) T; (void) HX;                                               \
        SC = inv_n;                                                                  \
    }

// one token's pass over this item's row range; SRC is s_in on the first token
// and s_out after it (the recurrence is sequential in t)
//
// h39: the t > 0 iterations read the rows this same item stored at t-1, and
// `st_tnsr -> ld_tnsr` is not ordered on this part -- the data cache is
// per-TPC and its own stores do not invalidate resident lines. Measured on the
// card: at nt=2 every block was EXACT at token 0 and diverged at token 1 in
// half the row blocks (the lines that had been evicted read correct data, the
// resident ones stale). The simulator models coherent memory and cannot see
// this. Hence the invalidate before the loads and the flush after the stores.
//
// Register budget: this kernel must not spill (see check_no_vlm.cmake and the
// h14 stale-spill trap -- at -O2 the allocator emitted 15 st_l_v pairs, the
// simulator still passed and the card computed garbage). The row loop is the
// card-proven gated_delta_net_f32's form -- two rows, four state stores per
// iteration -- with this kernel's sq/sk factors on the loaded rows; it
// allocates with zero spills at -O2 (h37's one-row form was a workaround for
// spills that the two compile flags had already removed).
#define GDN_TOKEN(SRC, T)                                                                    \
    {                                                                                        \
        cache_invalidate(SW_D);                                                              \
        const float64 eg = v_exp_f32(gt);                                                    \
        const float64 kq = v_f32_reduce_add(v_f32_mac_b(                                     \
            v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  kh, T, 0, 0}, k), sk),                   \
            v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  qh, T, 0, 0}, q), sq),                   \
            v_f32_mul_b(v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, kh, T, 0, 0}, k), sk),       \
                        v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, qh, T, 0, 0}, q), sq))));    \
                                                                                             \
        for (int j = r0; j < r1; j += 2)                                                     \
        {                                                                                    \
            const float64 k0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  kh, T, 0, 0}, k), sk);  \
            const float64 k1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, kh, T, 0, 0}, k), sk);  \
            const float64 q0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  qh, T, 0, 0}, q), sq);  \
            const float64 q1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, qh, T, 0, 0}, q), sq);  \
            const float64 a0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  j, h, 0, 0}, SRC), eg); \
            const float64 a1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j, h, 0, 0}, SRC), eg); \
            const float64 b0 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {0,  j + 1, h, 0, 0}, SRC), eg); \
            const float64 b1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) {64, j + 1, h, 0, 0}, SRC), eg); \
                                                                                             \
            const float64 mka = v_f32_reduce_add(v_f32_mac_b(a0, k0, v_f32_mul_b(a1, k1)));  \
            const float64 mqa = v_f32_reduce_add(v_f32_mac_b(a0, q0, v_f32_mul_b(a1, q1)));  \
            const float64 mkb = v_f32_reduce_add(v_f32_mac_b(b0, k0, v_f32_mul_b(b1, k1)));  \
            const float64 mqb = v_f32_reduce_add(v_f32_mac_b(b0, q0, v_f32_mul_b(b1, q1)));  \
                                                                                             \
            const float64 vja = s_f32_ld_g(gen_addr((int5) {j, h, T, 0, 0}, v));             \
            const float64 vjb = s_f32_ld_g(gen_addr((int5) {j + 1, h, T, 0, 0}, v));         \
            const float64 da  = v_f32_mul_b(v_f32_sub_b(vja, mka), bet);                     \
            const float64 db  = v_f32_mul_b(v_f32_sub_b(vjb, mkb), bet);                     \
                                                                                             \
            v_f32_st_tnsr((int5) {0,  j, h, 0, 0}, s_out, v_f32_mac_b(k0, da, a0));          \
            v_f32_st_tnsr((int5) {64, j, h, 0, 0}, s_out, v_f32_mac_b(k1, da, a1));          \
            v_f32_st_tnsr((int5) {0,  j + 1, h, 0, 0}, s_out, v_f32_mac_b(k0, db, b0));      \
            v_f32_st_tnsr((int5) {64, j + 1, h, 0, 0}, s_out, v_f32_mac_b(k1, db, b1));      \
                                                                                             \
            const float64 oa = v_f32_mul_b(v_f32_mac_b(da, kq, mqa), inv_sqrt);              \
            const float64 ob = v_f32_mul_b(v_f32_mac_b(db, kq, mqb), inv_sqrt);              \
            /* h41: attn is declared flat -- the partial store honours only dim0 of */        \
            /* its address (every (h,t) collapsed onto h=0,t=0 otherwise).        */          \
            v_f32_st_tnsr_partial((int5) {j + SV * h + SV * HV * T, 0, 0, 0, 0},              \
                                  attn, oa, 0, 0);                                           \
            v_f32_st_tnsr_partial((int5) {j + 1 + SV * h + SV * HV * T, 0, 0, 0, 0},          \
                                  attn, ob, 0, 0);                                           \
        }                                                                                    \
        /* h39: token t+1 re-reads the rows this item just stored, and the TPC */            \
        /* data cache is not coherent with its own store queue for that pattern */           \
        /* (the sim models coherent memory and cannot see it). Flush the stores; */          \
        /* the next token's GDN_TOKEN start invalidates before it loads.          */          \
        cache_flush();                                                                       \
    }

// the two gates for one (head, token), read from the tower's own launches.
// They are scalar loads from {1, H, T} operands, exactly like gated_delta_net's
// g/beta loads; keeping sigmoid/exp/log out of this kernel is what keeps its
// special-function request inside the LUT cache (h39).
#define GDN_GATES(T)                                                                         \
    const float64 gt  = s_f32_ld_g(gen_addr((int5) {0, h, T, 0, 0}, gate));                  \
    const float64 bet = s_f32_ld_g(gen_addr((int5) {0, h, T, 0, 0}, beta));

// inputs first, then outputs: the launcher's dependency registration keys on
// that split, so the scalar word must not sit after the outputs.
void main(tensor q, tensor k, tensor v, tensor beta, tensor gate, tensor s_in,
          tensor invn, tensor attn, tensor s_out,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int SV = get_dim_size(s_in, 0);   // 64 or 128
    // h41: same guard as gated_delta_net_f32 -- dims[2] is 0 for a one-token
    // launch, and get_dim_size reads the field literally, so the block body
    // was skipped at nt=1 (h40's 336 nt=1 blocks, 0 exact).
    const int NTw = get_dim_size(v, 2);
    const int NT = NTw > 0 ? NTw : 1;       // tokens
    const int HQ = get_dim_size(q, 1);
    const int HK = get_dim_size(k, 1);
    const int HV = get_dim_size(v, 1);      // heads (attn's flat stride)
    const int RP = SV / GDN_ROW_BLOCKS;     // rows per item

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
