// mul_f32_gaudi2.c — elementwise multiply, f32, with a row-broadcast operand
// (catalogue D7).
//
//   a   : {K, rows} f32
//   b   : {K, rows} f32 (same shape)  or  {K} f32 (broadcast over rows)
//   out : {K, rows} f32        out = a * b
//
// Index space: dim0 = rows, one work point per row; K is the 64-lane loop.
// The broadcast form is the model-norm weight (`ggml_mul(norm, w)` where w is
// {ne0}), the same-shape form is SWIGLU (`ggml_silu(gate) * up`).
//
// `b`'s descriptor decides the form: gaudi_tensor_view trims a {K} tensor to
// rank 1, so dim1 == 0 means "the same row for every work point". Loads past K
// pad with 0; the final store is predicated so a row's tail never spills into
// the next row.

#include "sync_gaudi2.h"

void main(tensor a, tensor b, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K   = get_dim_size(out, 0);
    const int bc1 = get_dim_size(b, 1);  // 0/1 = row-broadcast operand

    for (int row = start[0]; row < end[0]; ++row)
    {
        for (int k = 0; k < K; k += 64)
        {
            const int5    pa = {k, row, 0, 0, 0};
            const int5    pb = {k, bc1 <= 1 ? 0 : row, 0, 0, 0};
#if defined(MUL_OP_ADD)
            const float64 y  = v_f32_add_b(v_f32_ld_tnsr_b(pa, a), v_f32_ld_tnsr_b(pb, b));
#else
            const float64 y  = v_f32_mul_b(v_f32_ld_tnsr_b(pa, a), v_f32_ld_tnsr_b(pb, b));
#endif

            const int left = K - k;
            if (left >= 64)
            {
                v_f32_st_tnsr(pa, out, y);
            }
            else
            {
                v_f32_st_tnsr_partial(pa, out, y, left - 1, 0);
            }
        }
    }

}
