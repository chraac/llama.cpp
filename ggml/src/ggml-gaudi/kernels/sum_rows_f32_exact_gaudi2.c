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

// sum_rows_f32_exact_gaudi2.c — h1451 Stage A: bit-exact SUM_ROWS
// out[0] = (float)(double(x[0]) + ... + double(x[7])) in order.
//
//   in  : {8,1} f32 — the router weights row
//   out : {1,1} f32
//
// The CPU reference (ggml-cpu/vec.h ggml_vec_sum_f32) accumulates in a C
// double sequentially and casts to f32 at the end; a plain f32 chain is not
// the reference.  f32_exact_ops.h emulates each binary64 add exactly in
// scalar u32 bit arithmetic (no fp64 on the TPC; the row is one scalar
// reduction, so the TPC scalar unit is used instead of a 64-lane vector body
// that spilled VLM) and does the final f64->f32 RNE, including f32 subnormal
// results and the x86 NaN/inf/zero classes.

#if defined(GAUDI_H1441_HOST_TWIN)
#include "../tests/h1441-host-twin-shim.h"
#else
#include "sync_gaudi2.h"
#endif
#include "f32_exact_ops.h"

void main(tensor in, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int5 z = {0, 0, 0, 0, 0};

    for (int r = start[0]; r < end[0]; ++r)
    {
        fx_b64_s s = fx_b64_zero_s();
        for (int k = 0; k < 8; ++k)
        {
            const int5 c = {k, 0, 0, 0, 0};
            const unsigned int xv = (unsigned int) s_i32_ld_g(gen_addr(c, in));
            s = fx_b64_add_f32_s(s, xv);
        }
        const unsigned int bits = fx_b64_to_f32_bits_s(s);
        const uint64 outv = (uint64) bits;
        // lane 0 only: out is {1,1}, and a full 64-lane store would run past
        // the one-element tensor on the device (the tails elsewhere in this
        // backend are partial stores for the same reason).
        v_u32_st_tnsr_partial(z, out, outv, 0, 0);
    }
}
