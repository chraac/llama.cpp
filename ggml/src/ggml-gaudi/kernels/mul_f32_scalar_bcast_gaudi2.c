// mul_f32_scalar_bcast_gaudi2.c — h1441: elementwise multiply by a scalar
// tensor (the shared-expert gate and PLE gate's multiply).
//
//   a   : {N} f32 (flattened dense)
//   b   : {1} f32 scalar
//   out : {N} f32
//
//   out[i] = a[i] * b[0]
//
// ggml-cpu/binary-ops.cpp:17/26-48 with a {1,1,1,1} src1 reads the single
// scalar and evaluates op_mul(a[i], b[0]) = a[i] * b[0] for every element —
// one f32 multiply per element, bit-exact to the RNE product (the order a*b
// is IEEE-commutative). No SIGMOID here: the shared gate's sigmoid is h1440's
// exact claim; this body only replaces the dim0-broadcast MUL that
// kernels/mul_f32_gaudi2.c cannot express (its b is {K} row-broadcast or the
// same shape, never a {1,1} scalar over a {2048,1} / {2048,hc,1} operand).
//
// Index space: dim0 = ceil(N / 64) work items, one float64 (64-lane) vector
// each — scale_f32's geometry. The scalar is a global load replicated across
// the lanes; the last group is stored through v_u32_st_tnsr_partial.
//
// Exact-store note (h1440 fix): the TPC f32 vector unit flushes subnormal
// operands/results and canonicalises NaN results. The body loads the raw u32
// bit patterns (v_u32_ld_tnsr_b / v_u32_ld_g, bit-preserving), computes the
// bit-exact RN_even(a*b) with fx_mul_bits (f32_exact_ops.h) and stores the
// resulting bit pattern through v_u32_st_tnsr.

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

    const int5  z  = {0, 0, 0, 0, 0};
    const int   N  = get_dim_size(a, 0);
    const uint64 sb = v_u32_ld_g(gen_addr(z, b));

    for (int i = start[0] * 64; i < end[0] * 64; i += 64)
    {
        const int5   c   = {i, 0, 0, 0, 0};
        const uint64 ab  = v_u32_ld_tnsr_b(c, a);
        const uint64 y   = fx_mul_bits(ab, sb);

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
