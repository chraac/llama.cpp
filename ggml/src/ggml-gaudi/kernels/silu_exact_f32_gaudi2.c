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

// silu_exact_f32_gaudi2.c — h1485: bit-exact f32 SiLU, one elementwise pass,
// 64 lanes per item.
//
//   in  : {N} f32 (flattened)
//   out : {N} f32
//
// y = x / (1.f + exp(-x)) bit-identical to the ggml-cpu AVX2+FMA vec.h body
// (ggml_vec_silu_f32 -> ggml_v_silu / ggml_v_expf) that the CPU backend runs
// on a dense f32 SILU in the card build (GGML_NATIVE=OFF -> -mavx2 -mfma,
// GGML_AVX512 off). The body lives in silu_exact.h as
// ggml_silu_exact_bits_f32(), lane-wise and branch-free, returning the u32
// bit pattern (exact normal/subnormal/NaN bits) so it is stored through
// v_u32_st_tnsr.
//
// Index space: dim0 = ceil(N / 64) instances, one float64 (64-lane) vector
// each — add_f32's / sigmoid_exact_f32's geometry. The last block uses
// v_u32_st_tnsr_partial so a non-multiple-of-64 N never writes past dim0.
//
// Build note: the body includes f32_exact_ops.h (fx_div_bits) and runs the
// exp polynomial in vector f32; it is registered with
// -mllvm -enable-misched=false (the form sigmoid_exact_f32 / dsv4_hc_post_f32
// use to keep fx_div_bits' live ranges at 0 VLM spill).
//
// Exact-store note: the TPC f32 vector unit flushes subnormal arithmetic
// operands/results to zero and canonicalises NaN results; the u32 lanes and
// the tensor store are bit-preserving. The body computes the exact f32 bit
// pattern and stores it with v_u32_st_tnsr. No launcher or descriptor change
// is needed: a TPC tensor descriptor carries only the 4-byte element size,
// so the same flat descriptor serves the u32 store.

#if defined(GAUDI_H1441_HOST_TWIN)
#include "../tests/h1441-host-twin-shim.h"
#else
#include "sync_gaudi2.h"
#endif
#include "silu_exact.h"

void main(tensor in, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;
    const int  N     = get_dim_size(in, 0);

    for (int i = start[0] * 64; i < end[0] * 64; i += 64)
    {
        const int5    c = {i, 0, 0, 0, 0};
        const float64 x = v_f32_ld_tnsr_b(c, in);
        const uint64  y = ggml_silu_exact_bits_f32(x);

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
