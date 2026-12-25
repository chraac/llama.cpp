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

// clamp_f32_exact_gaudi2.c — h1451 Stage A: bit-exact CLAMP
// (MAX(MIN(x, max), min) with the ggml-impl.h macro semantics).
//
//   in  : {N} f32 (flattened) — the router form is {1,1}
//   mn  : {1} f32 (the op_params min word, session-cached device scalar)
//   mx  : {1} f32 (the op_params max word, session-cached device scalar)
//   out : {N} f32
//
// The body is pure u32 bit arithmetic (f32_exact_ops.h fx_clamp_bits): raw
// u32 loads/stores preserve subnormals and NaN payloads, and ordered IEEE
// compares are rebuilt in integer class logic, so the TPC f32 vector unit's
// subnormal flush / NaN canonicalisation never touches a value.  Ties and NaN
// follow the C macros exactly: MIN(a,b)=(a<b)?a:b and MAX(a,b)=(a>b)?a:b
// pick the second argument on false (including NaN and +-0 equality).

#if defined(GAUDI_H1441_HOST_TWIN)
#include "../tests/h1441-host-twin-shim.h"
#else
#include "sync_gaudi2.h"
#endif
#include "f32_exact_ops.h"

void main(tensor in, tensor mn, tensor mx, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int5   z   = {0, 0, 0, 0, 0};
    const int    N   = get_dim_size(in, 0);
    const uint64 mnb = v_u32_ld_g(gen_addr(z, mn));
    const uint64 mxb = v_u32_ld_g(gen_addr(z, mx));

    for (int i = start[0] * 64; i < end[0] * 64; i += 64)
    {
        const int5   c = {i, 0, 0, 0, 0};
        const uint64 x = v_u32_ld_tnsr_b(c, in);
        const uint64 y = fx_clamp_bits(x, mnb, mxb);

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
