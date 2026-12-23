// mul_f32_dim0_bcast_gaudi2.c — h1443: elementwise multiply of a 3-D activation
// by a per-column (dim1) broadcast weight — the MoE expert-combine multiply.
//
//   a   : {n_embd, k, 1} f32   (n_embd = 2048, k = 8 at decode)
//   b   : {1, k, 1}      f32   (the normalized router weights)
//   out : {n_embd, k, 1} f32
//
//   out[i, j] = a[i, j] * b[0, j]
//
// src/llama-graph.cpp:2820-2822 (weight_before_ffn == false for qwen4exp):
//   experts = ggml_mul(ctx0, experts, weights)   // {2048, 8, 1} * {1, 8, 1}
// where experts is the down-projection MUL_MAT_ID output and weights is the
// {1, n_expert_used, n_tokens} view of ffn_moe_weights_norm. ggml-cpu
// binary-ops.cpp:17/26-48 reads the broadcast src1 per element:
// op_mul(a[i, j], b[0, j]) = a[i, j] * b[0, j], one f32 multiply per element.
//
// Index space: dim0 = ceil(n_embd / 64) 64-lane blocks along the contiguous
// dim0 of a/out, dim1 = k (one scalar b[0, j] per row j, replicated across
// the lanes), dim2 = 1. The last block of dim0 is stored through
// v_u32_st_tnsr_partial.
//
// Exact-store note (h1440 fix): the TPC f32 vector unit flushes subnormal
// operands/results and canonicalises NaN results. The body loads the raw u32
// bit patterns (bit-preserving tensor/global loads), computes the bit-exact
// RN_even(a * b) with fx_mul_bits (f32_exact_ops.h) and stores the resulting
// bit pattern through v_u32_st_tnsr. fx_mul_bits takes a as the SSE
// destination operand, matching op_mul(a[i, j], b[0, j]).

#if defined(GAUDI_H1441_HOST_TWIN)
#include "../tests/h1441-host-twin-shim.h"
#else
#include "sync_gaudi2.h"
#endif
#include "f32_exact_ops.h"

void main(tensor a, tensor b, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int N = get_dim_size(a, 0);  // n_embd (dim0 of a and out)

    for (int j = start[1]; j < end[1]; ++j)
    {
        // b is {1, k}: b[0, j] is the scalar weight for this column j
        const int5   pb = {0, j, 0, 0, 0};
        const uint64 sb = v_u32_ld_g(gen_addr(pb, b));

        for (int i = start[0] * 64; i < end[0] * 64; i += 64)
        {
            const int5   c  = {i, j, 0, 0, 0};
            const uint64 ab = v_u32_ld_tnsr_b(c, a);
            const uint64 y  = fx_mul_bits(ab, sb);

            const int left = N - i;
            if (left >= 64)
            {
                v_u32_st_tnsr(c, out, y);
            }
            else
            {
                v_u32_st_tnsr_partial(c, out, y, left - 1, 0);
            }
        }
    }
}
