// fp8_amax_f32_gaudi2.c — h1403: per-tensor amax partials for the dynamic
// FP8 activation quantizer (scale = amax / 240 when no input scale is given).
//
//   x       : {K * n_tok} f32   the dense activation, viewed flat (the ggml
//                               [K, n_tok] tensor is contiguous)
//   partial : {64} f32          one max |x| per work item
//
// Index space: dim0 = 64 items. Item g scans the flat range
// [g*chunk, (g+1)*chunk) where chunk is a 64-aligned slice with 64*chunk >=
// total, so every element is covered by its own item's range; the last load of
// an item may overlap the next range or the tensor tail (lanes past dims[0]
// read the descriptor pad value 0), which cannot raise the global max. The
// global amax is max over the 64 partials (the dynamic quantizer reduces them
// with one 64-lane load + v_f32_reduce_max).
//
// Four independent 64-lane loads per iteration (256 elements) keep the load
// pipe busy; each item is a long stream, so the launcher's min-items floor must
// not cut the fan-out (the claim sets items_are_streams). NaN handling: the
// lane max is v_f32_max_b, which follows IEEE maxNum (the sim twin plants a
// NaN and the max is the finite maximum); a NaN element of the activation is
// then encoded to the canonical NaN code 0x7F by the quantizer, while an
// all-NaN input gives amax 0 -> scale 0 -> every NaN element stays 0x7F.

#include "sync_gaudi2.h"

void main(tensor x, tensor partial, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int total = get_dim_size(x, 0);
    // 64 * chunk >= total, chunk a multiple of 64 (load alignment).
    const int chunk = ((total + 4095) / 4096) * 64;

    for (int g = start[0]; g < end[0]; ++g)
    {
        const int lo = g * chunk;
        const int hi = (lo + chunk < total) ? (lo + chunk) : total;
        float64   acc = (float64) 0;
        for (int i = lo; i < hi; i += 256)
        {
            const float64 a0 = v_f32_abs_b(v_f32_ld_tnsr_b((int5) { i, 0, 0, 0, 0 }, x));
            const float64 a1 = v_f32_abs_b(v_f32_ld_tnsr_b((int5) { i + 64, 0, 0, 0, 0 }, x));
            const float64 a2 = v_f32_abs_b(v_f32_ld_tnsr_b((int5) { i + 128, 0, 0, 0, 0 }, x));
            const float64 a3 = v_f32_abs_b(v_f32_ld_tnsr_b((int5) { i + 192, 0, 0, 0, 0 }, x));
            const float64 m01 = v_f32_max_b(a0, a1);
            const float64 m23 = v_f32_max_b(a2, a3);
            acc = v_f32_max_b(acc, v_f32_max_b(m01, m23));
        }
        const float64 r = v_f32_reduce_max(acc);
        v_f32_st_tnsr_partial((int5) { g, 0, 0, 0, 0 }, partial, r, 0, 0);
    }
}
