// fp8_quant_dyn_f32_gaudi2.c — h1403: f32 activation -> Gaudi2 fp8_143 with a
// dynamic per-tensor scale (amax / 240, Gaudi2's fp8_143 range, not 448).
//
//   x       : {K, n_tok} f32     the dense ggml activation
//   partial : {64} f32           the amax partials (fp8_amax_f32)
//   a       : {K, n_tok} fp8_143 MME A operand
//   x_scale : {1} f32            the computed quant scale (for the epilogue)
//
// Same 256-element work item and RNE + clip_fp convert as fp8_quant_f32, with
// the scale formed here: amax = max(partial[0..63]) (one 64-lane load +
// reduce_max), x_scale = amax * (1/240) (multiply, matching the host reference
// bitwise), inv = guarded reciprocal(x_scale). Item e == 0 writes x_scale;
// every item reads the same partials. K tail, scale 0, saturation, NaN (0x7F)
// and -0 -> +0 behave as in fp8_quant_f32.

#include "sync_gaudi2.h"

#define FP8_QUANT_KBLOCK 256

void main(tensor x, tensor partial, tensor a, tensor x_scale,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K   = get_dim_size(x, 0);
    const int nbk = (K + FP8_QUANT_KBLOCK - 1) / FP8_QUANT_KBLOCK;

    const int5    z     = { 0, 0, 0, 0, 0 };
    const float64 pv    = v_f32_ld_tnsr_b(z, partial);
    const float64 amax  = v_f32_reduce_max(pv);
    const float64 scale = v_f32_mul_b(amax, 1.0f / 240.0f);
    const float64 inv   = v_f32_sel_eq_f32_b(scale, (float64) 0, (float64) 0, v_reciprocal_f32(scale));

    // h1403 (W8): e = c*nbk + b (k-block fastest); one division per partition,
    // then the loop carries (b, c) incrementally.
    int b = start[0] % nbk;
    int c = start[0] / nbk;
    for (int e = start[0]; e < end[0]; ++e)
    {
        const int k0 = b * FP8_QUANT_KBLOCK;

        if (e == 0)
        {
            v_f32_st_tnsr_partial(z, x_scale, scale, 0, 0);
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
