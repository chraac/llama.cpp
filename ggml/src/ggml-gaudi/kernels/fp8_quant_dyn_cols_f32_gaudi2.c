// fp8_quant_dyn_cols_f32_gaudi2.c — h1450 route C: per-column dynamic FP8
// activation quantizer (the scale half of fp8_amax_cols_f32's per-column amax).
//
// The shipped fp8_quant_dyn_f32 reduces one {64} partial vector to ONE scale
// for the whole activation; the MoE down projection at n_tok == 1 needs one
// scale per activation column (b_rows == 8, one column per routing slot). This
// body is the per-column variant, one function, its own ELF.
//
//   x       : {K, n_cols} f32    the dense activation columns (K contiguous)
//   partial : {64, n_cols} f32   per-column amax partials (fp8_amax_cols_f32)
//   a       : {K, n_cols} fp8_143 output bytes (MME/TPC A layout, K contiguous)
//   x_scale : {n_cols} f32       the computed per-column quant scale
//
// Index space: dim0 = nbk * n_cols, e = c * nbk + b (k-block fastest, the
// shipped flattening). Item (b, c) quantizes K block b of column c with the
// column's scale: amax = max(partial[0..63, c]), scale = amax * (1/240),
// inv = guarded reciprocal(scale) — the shipped fp8_quant_dyn_f32 arithmetic,
// per column. The column's scale is cached across that column's k-blocks and
// written once, by the (b == 0) item of the column. The 256-element work item,
// RNE + clip_fp + fp8_bias7 convert and the -0 -> +0 / NaN -> 0x7F rules are
// the shipped quantizer's.
//
// h1450: the host twin (tests/test-gaudi-fp8-col-twin.cpp) compiles this same
// source under the h1441 shim (GAUDI_H1441_HOST_TWIN).

#if defined(GAUDI_H1441_HOST_TWIN)
#include "../tests/h1441-host-twin-shim.h"
#else
#include "sync_gaudi2.h"
#endif

#define FP8_QUANT_COLS_KBLOCK 256

void main(tensor x, tensor partial, tensor a, tensor x_scale,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K   = get_dim_size(x, 0);
    const int nbk = (K + FP8_QUANT_COLS_KBLOCK - 1) / FP8_QUANT_COLS_KBLOCK;

    // e = c*nbk + b (k-block fastest): one division per partition, then the
    // loop carries (b, c) incrementally (the shipped quantizer's rule).
    int b = start[0] % nbk;
    int c = start[0] / nbk;

    int     cur_col = -1;
    float64 inv     = (float64) 0;
    for (int e = start[0]; e < end[0]; ++e)
    {
        const int k0 = b * FP8_QUANT_COLS_KBLOCK;

        if (c != cur_col)
        {
            cur_col             = c;
            const float64 pv    = v_f32_ld_tnsr_b((int5) { 0, c, 0, 0, 0 }, partial);
            const float64 amax  = v_f32_reduce_max(pv);
            const float64 scale = v_f32_mul_b(amax, 1.0f / 240.0f);
            inv = v_f32_sel_eq_f32_b(scale, (float64) 0, (float64) 0, v_reciprocal_f32(scale));
            if (b == 0)
            {
                v_f32_st_tnsr_partial((int5) { c, 0, 0, 0, 0 }, x_scale, scale, 0, 0);
            }
        }

        float256 v;
        v.v1 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) { k0, c, 0, 0, 0 }, x), inv);
        v.v2 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) { k0 + 64, c, 0, 0, 0 }, x), inv);
        v.v3 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) { k0 + 128, c, 0, 0, 0 }, x), inv);
        v.v4 = v_f32_mul_b(v_f32_ld_tnsr_b((int5) { k0 + 192, c, 0, 0, 0 }, x), inv);

        const minifloat256 f =
            convert_float256_to_minifloat256(v, SW_LINEAR | SW_RHNE | SW_CLIP_FP | SW_FP8_BIAS7);
        v_f8_st_tnsr((int5) { k0, c, 0, 0, 0 }, a, f);

        if (++b == nbk)
        {
            b = 0;
            ++c;
        }
    }
}
