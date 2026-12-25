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

// div_f32_exact_gaudi2.c — h1451 Stage A: bit-exact broadcast DIV
// out[i] = RN_even(a[i] / b[0]).
//
//   a   : {N} f32 (flattened) — the router form is {8,1}
//   b   : {1} f32 (the {1,1} divisor)
//   out : {N} f32
//
// The quotient is computed by fx_div_bits (f32_exact_ops.h): pure integer
// restoring division of the normalized 24-bit significands, rounded once to
// f32 RNE including the subnormal 2^-149 grid and the x86 SSE NaN/inf/zero
// classes.  No TPC f32 arithmetic is used, so subnormal results and NaN
// payloads are stored bit-exactly through the raw u32 store.

#if defined(GAUDI_H1441_HOST_TWIN)
#include "../tests/h1441-host-twin-shim.h"
#else
#include "sync_gaudi2.h"
#endif
#include "f32_exact_ops.h"

void main(tensor a, tensor b, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int5   z  = {0, 0, 0, 0, 0};
    const int    N  = get_dim_size(a, 0);
    const uint64 bb = v_u32_ld_g(gen_addr(z, b));

    for (int i = start[0] * 64; i < end[0] * 64; i += 64)
    {
        const int5   c  = {i, 0, 0, 0, 0};
        const uint64 av = v_u32_ld_tnsr_b(c, a);
        const uint64 y  = fx_div_bits(av, bb);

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
