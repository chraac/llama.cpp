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

// router_norm_f32_exact_gaudi2.c — h1451 fused router normalisation: the
// SUM_ROWS -> CLAMP -> DIV chain in one launch (own ELF, one function).
//
//   in  : {8,1} f32 — the router weights row (the SUM_ROWS source)
//   mn  : {1} f32 — the CLAMP op_params min word (session-cached scalar)
//   mx  : {1} f32 — the CLAMP op_params max word (session-cached scalar)
//   out : {8,1} f32 — the DIV destination
//
// The body is the exact three-kernel composition, step for step:
//   1. SUM_ROWS: sequential binary64 accumulation of the eight f32 weights in
//      order 0..7 (fx_b64_add_f32_s), cast to f32 RNE
//      (fx_b64_to_f32_bits_s) — the ggml-cpu/vec.h ggml_vec_sum_f32 contract.
//   2. CLAMP: MAX(MIN(sum, mx), mn) with the ggml-impl.h macro semantics
//      (fx_clamp_bits), mn/mx taken from the scalar operands, not hard-coded.
//   3. DIV: each weight divided by the clamped sum with fx_div_bits
//      (correctly rounded RNE, integer restoring division).
//
// Every arithmetic step is raw u32 bit arithmetic from f32_exact_ops.h: the
// TPC vector f32 unit flushes subnormals and canonicalises NaN, while u32
// loads/stores and integer selects compare bit-preservingly on every lane.
// The scalar unit (SRF) carries the binary64 sum; the 64-lane vector path
// carries only the clamp and the eight divisions, then a partial store writes
// lanes 0..7 (out is {8,1}; a full 64-lane store would run past the tensor,
// the same rule as sum_rows_f32_exact_gaudi2.c).
//
// The chain form is claimed only for the router's exact decode shapes
// (gaudi-router-claim.h) and behind GGML_GAUDI_ROUTER_NORM_EXACT +
// GGML_GAUDI_ROUTER_NORM_FUSED (gaudi-router-chain.h); the host twin is
// tests/test-gaudi-router-fused-twin.cpp.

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
    const uint64 mnb = v_u32_ld_g(gen_addr(z, mn));
    const uint64 mxb = v_u32_ld_g(gen_addr(z, mx));
    // the eight weights in lanes 0..7 (dim0 = 8; lanes 8..63 are descriptor
    // padding and are never stored)
    const uint64 wv  = v_u32_ld_tnsr_b(z, in);

    for (int r = start[0]; r < end[0]; ++r)
    {
        // 1. SUM_ROWS: the same sequential binary64 sum as the Stage A kernel
        fx_b64_s s = fx_b64_zero_s();
        for (int k = 0; k < 8; ++k)
        {
            const int5         c  = {k, 0, 0, 0, 0};
            const unsigned int xv = (unsigned int) s_i32_ld_g(gen_addr(c, in));
            s                     = fx_b64_add_f32_s(s, xv);
        }
        const unsigned int sum_bits = fx_b64_to_f32_bits_s(s);
        // 2. CLAMP: broadcast the scalar sum to all lanes, clamp with the
        //    scalar bounds (lanes are identical, so the clamped sum is too)
        const uint64 clamped = fx_clamp_bits((uint64) sum_bits, mnb, mxb);
        // 3. DIV: RN_even(w[i] / clamped sum) for lanes 0..7
        const uint64 y = fx_div_bits(wv, clamped);
        v_u32_st_tnsr_partial(z, out, y, 7, 0);
    }
}
