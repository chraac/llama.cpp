// fp8_amax_cols_f32_gaudi2.c — h1450 route C: per-column amax partials for the
// dynamic FP8 activation quantizer.
//
// The shipped fp8_amax_f32 scans the flat {K * n_tok} activation for ONE global
// amax, and fp8_quant_dyn_f32 writes ONE shared scale — neither can emit a
// per-column scale. The MoE down projection (MUL_MAT_ID at n_tok == 1,
// b_rows == 8) feeds one activation column per routing slot, so its dynamic
// scale is per column; this body is the per-column amax half (the scale half
// is fp8_quant_dyn_cols_f32), one function, its own ELF.
//
//   x       : {K, n_cols} f32   the dense activation columns (K contiguous
//                               per column; dim1 stride K)
//   partial : {64, n_cols} f32  one max |x| per work item and column
//
// Index space: dim0 = 64 * n_cols, item it = col * 64 + g (g fastest). Item g
// of column col scans [g*chunk, (g+1)*chunk) with chunk a 64-aligned slice and
// 64*chunk >= K (the shipped fp8_amax_f32 rule per column). The last load of
// an item may overlap the next range or the column tail (lanes past dim0 read
// the descriptor pad value 0), which cannot raise the max. NaN handling is the
// shipped body's: v_f32_max_b follows IEEE maxNum, so a NaN element cannot
// poison the max and an all-NaN column gives 0.
//
// h1450: the host twin (tests/test-gaudi-fp8-col-twin.cpp) compiles this same
// source under the h1441 shim (GAUDI_H1441_HOST_TWIN).

#if defined(GAUDI_H1441_HOST_TWIN)
#include "../tests/h1441-host-twin-shim.h"
#else
#include "sync_gaudi2.h"
#endif

#define FP8_AMAX_COLS_CHUNK_ALIGN 64

void main(tensor x, tensor partial, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K = get_dim_size(x, 0);
    const int P = get_dim_size(partial, 0);
    // 64 * chunk >= K, chunk a multiple of 64 (load alignment).
    const int chunk = ((K + 4095) / 4096) * FP8_AMAX_COLS_CHUNK_ALIGN;

    for (int it = start[0]; it < end[0]; ++it)
    {
        const int col = it / P;
        const int g   = it % P;
        const int lo  = g * chunk;
        const int hi  = (lo + chunk < K) ? (lo + chunk) : K;
        float64   acc = (float64) 0;
        for (int i = lo; i < hi; i += 256)
        {
            const float64 a0 = v_f32_abs_b(v_f32_ld_tnsr_b((int5) { i, col, 0, 0, 0 }, x));
            const float64 a1 = v_f32_abs_b(v_f32_ld_tnsr_b((int5) { i + 64, col, 0, 0, 0 }, x));
            const float64 a2 = v_f32_abs_b(v_f32_ld_tnsr_b((int5) { i + 128, col, 0, 0, 0 }, x));
            const float64 a3 = v_f32_abs_b(v_f32_ld_tnsr_b((int5) { i + 192, col, 0, 0, 0 }, x));
            const float64 m01 = v_f32_max_b(a0, a1);
            const float64 m23 = v_f32_max_b(a2, a3);
            acc = v_f32_max_b(acc, v_f32_max_b(m01, m23));
        }
        const float64 r = v_f32_reduce_max(acc);
        v_f32_st_tnsr_partial((int5) { g, col, 0, 0, 0 }, partial, r, 0, 0);
    }
}
