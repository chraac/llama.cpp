// fp8_quant_f32_gaudi2.c — h1403: f32 activation -> Gaudi2 fp8_143 with a
// static (input) scale.
//
//   x       : {K, n_tok} f32        the dense ggml activation (K contiguous)
//   x_scale : {1} f32               the scale_b scalar (quant scale = x_scale)
//   a       : {K, n_tok} fp8_143    MME A operand (1 B/element, K contiguous)
//
// One work item per 256 K elements of one token: four 64-lane f32 loads, one
// 256-lane convert (convert_float256_to_minifloat256, SW_RHNE | SW_LINEAR |
// SW_CLIP_FP: round-to-nearest-even, clip_fp saturates finite overflow and
// +/-inf to +/-0x77 = 240, lane order preserved) and one 256-byte store
// (PCK_32_TO_8). Sim-twin pinned special values: NaN -> 0x7F, +inf -> 0x77,
// -inf -> 0xF7, 1e30 -> 0x77, and the scale multiply normalizes -0 to +0
// (code 0x00). The index space is flattened to nbk * n_tok with the k-block
// fastest so consecutive items stream contiguous K; K not a multiple of 256
// pads with 0 on load and the tensor unit clips the store, so no tail
// predicate is needed. Scale 0 (or a non-finite scale) yields q = 0 via the
// guarded reciprocal (the same rule quantize_q8_1 uses).
//
// The multiply by reciprocal(scale) is the quantizer's arithmetic: the sim
// twin pins the codes against the host RNE reference on scales/powers where
// the reciprocal is exact and uses the h1403 tolerance band elsewhere.

#include "sync_gaudi2.h"

#define FP8_QUANT_KBLOCK 256

void main(tensor x, tensor x_scale, tensor a, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K  = get_dim_size(x, 0);
    const int nbk = (K + FP8_QUANT_KBLOCK - 1) / FP8_QUANT_KBLOCK;

    const int5    z   = { 0, 0, 0, 0, 0 };
    const float64 xs  = v_f32_ld_g(gen_addr(z, x_scale));
    const float64 inv = v_f32_sel_eq_f32_b(xs, (float64) 0, (float64) 0, v_reciprocal_f32(xs));

    // h1403 (W8): the flattened index is e = c*nbk + b (k-block fastest); the
    // per-item division/modulo is hoisted to one division per partition and
    // the loop carries (b, c) incrementally.
    int b = start[0] % nbk;
    int c = start[0] / nbk;
    for (int e = start[0]; e < end[0]; ++e)
    {
        const int k0 = b * FP8_QUANT_KBLOCK;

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
