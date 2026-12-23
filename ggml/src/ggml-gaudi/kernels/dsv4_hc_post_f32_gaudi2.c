// dsv4_hc_post_f32_gaudi2.c — h1441: the hyper-connection combine,
// GGML_OP_DSV4_HC_POST with comb == nullptr (Qwen4-35B-A3B decode).
//
//   x        : {n_embd, n_tokens}       f32, dense
//   post     : {hc, n_tokens}           f32, dense (w = scale(sigmoid(inject), 2.0))
//   residual : {n_embd, hc, n_tokens}   f32, dense
//   out      : {n_embd, hc, n_tokens}   f32, dense
//
//   out[e, h, t] = residual[e, h, t] + x[e, t] * post[h, t]
//
// ggml/src/ggml-cpu/ops.cpp:11873/11881 computes the CPU reference in two
// steps:
//
//     float sum = xv * pv;
//     sum += residual;
//
// The shipped ggml-cpu (GCC 13.3.0, Release -O3 -DNDEBUG, -msse4.2 -mf16c
// -mfma -mbmi2 -mavx -mavx2) emits vmulss followed by vaddss — NOT an FMA:
// the runtime `if (comb)` sits between the multiply and the add, so `sum` is
// live across the branch and GCC does not contract the pair (the compiled
// ggml_compute_forward_dsv4_hc_post has 0 vfmadd/vfmsub). The body therefore
// uses the separate v_f32_mul_b then v_f32_add_b in that same order, never
// v_f32_mac_b.
//
// Index space: dim0 = ceil(n_embd / 64) 64-lane blocks along e, dim1 = hc,
// dim2 = n_tokens. Every n_tokens is accepted (decode and prefill; the
// framework's resolve probe builds the graph at n_tokens_per_seq * n_seqs, so
// a decode-only claim could pass the probe and leave prefill on the CPU).
// The tail block of the last 64-lane group is stored through
// v_f32_st_tnsr_partial; the descriptor clips dim0 loads at n_embd.
//
// Host twin: gaudi-h1441-claims tests/test-gaudi-h1441-twin.cpp compiles this
// same source with the intrinsics swapped for scalar 64-lane loops under
// -ffp-contract=off.
//
// Exact-store note (h1440 fix): the TPC f32 vector unit flushes subnormal
// operands/results and canonicalises NaN results. The body loads the raw u32
// bit patterns (bit-preserving loads), computes RN_even(x*post) then
// RN_even(prod + residual) with fx_mul_bits / fx_add_bits (f32_exact_ops.h)
// and stores the resulting bit pattern through v_u32_st_tnsr.

#if defined(GAUDI_H1441_HOST_TWIN)
#include "../tests/h1441-host-twin-shim.h"
#else
#include "sync_gaudi2.h"
#endif
#include "f32_exact_ops.h"

void main(tensor x, tensor post, tensor residual, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int N = get_dim_size(x, 0);

    for (int t = start[2]; t < end[2]; ++t)
    {
        for (int h = start[1]; h < end[1]; ++h)
        {
            // the per-(h, t) scatter weight: one scalar, replicated to all lanes
            const int5   pc = {h, t, 0, 0, 0};
            const uint64 pw = v_u32_ld_g(gen_addr(pc, post));

            for (int b = start[0]; b < end[0]; ++b)
            {
                const int  base = b * 64;
                const int5 xc   = {base, t, 0, 0, 0};
                const int5 rc   = {base, h, t, 0, 0};

                const uint64 xv = v_u32_ld_tnsr_b(xc, x);
                const uint64 rv = v_u32_ld_tnsr_b(rc, residual);
                // the CPU's rounding sequence: RN(x*post), then RN(+residual)
                const uint64 y  = fx_add_bits(fx_mul_bits(xv, pw), rv);

                const int left = N - base;
                if (left >= 64)
                {
                    v_u32_st_tnsr(rc, out, y);
                }
                else
                {
                    v_u32_st_tnsr_partial(rc, out, y, left - 1, 0);
                }
            }
        }
    }
}
