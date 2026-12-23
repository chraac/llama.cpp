/*
 * Copyright (c) 2023-2026 The ggml authors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

// scale_f32_exact_gaudi2.c — h1443: bit-exact scalar multiply, dst = src * s.
//
//   in  : {N} f32 (flattened)
//   s   : {1} f32 (GGML_OP_SCALE's factor, from op_params; session-cached
//         device word, the same operand scale_f32_gaudi2.c takes)
//   out : {N} f32
//
//   out[i] = RN_even(in[i] * s[0])
//
// Same geometry as scale_f32_gaudi2.c: dim0 = ceil(N / 64) work items, one
// float64 (64-lane) vector each. The difference is the arithmetic: the TPC
// f32 vector unit flushes subnormal operands/results to +0 and canonicalises
// NaN results, so the shipped body (v_f32_mul_b + v_f32_st_tnsr) is NOT
// bit-exact for tiny inputs (s = 0.25 makes x * s subnormal whenever
// |x| < 2^-124). This body reads the raw u32 bits (v_u32_ld_tnsr_b /
// v_u32_ld_g), computes the bit-exact product with fx_mul_bits
// (f32_exact_ops.h) and stores the resulting bit pattern through
// v_u32_st_tnsr / v_u32_st_tnsr_partial.
//
// The CPU body (ggml-cpu/ops.cpp ggml_vec_scale_f32) evaluates y[i] *= v;
// one IEEE RNE multiply per element, so the result is the exact product with
// the source operand's quieted NaN payload when only the source is NaN.

#if defined(GAUDI_H1441_HOST_TWIN)
#include "../tests/h1441-host-twin-shim.h"
#else
#include "sync_gaudi2.h"
#endif
#include "f32_exact_ops.h"

void main(tensor in, tensor s, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int5  z  = {0, 0, 0, 0, 0};
    const int   N  = get_dim_size(in, 0);
    const uint64 sb = v_u32_ld_g(gen_addr(z, s));

    for (int i = start[0] * 64; i < end[0] * 64; i += 64)
    {
        const int5   c  = {i, 0, 0, 0, 0};
        const uint64 ab = v_u32_ld_tnsr_b(c, in);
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
