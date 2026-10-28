// swiglu_f32_gaudi2.c — fused SwiGLU, f32 (catalogue D7).
//
// out[row, :] = silu(a[row, :]) * b[row, :],  silu(x) = x * sigmoid(x)
//
//   a, b : {K, rows} f32 (ggml_swiglu_split's two sources: gate, up)
//   out  : {K, rows} f32
//
// Index space: dim0 = rows; K is the 64-lane loop. `v_sigmoid_f32` is a
// special-function intrinsic, so one element costs 1 sigmoid + 2 multiplies.
//
// Why this op matters beyond its own cost: the FFN is
// [gate/up MUL_MATs] -> SWIGLU -> [down MUL_MAT], and while SWIGLU was on the
// CPU the scheduler paid a device->host->device copy of the 2*K*rows gate/up
// panel per layer, in addition to the split itself (measured: 164 -> 100
// splits once MUL/RMS_NORM landed; SWIGLU removes one more per layer).
//
// Tails: the final chunk is stored predicated so a row's tail never spills into
// the next row; loads past K are padded with 0 and never stored.

#include "sync_gaudi2.h"

void main(tensor a, tensor b, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K = get_dim_size(out, 0);

    for (int row = start[0]; row < end[0]; ++row)
    {
        for (int k = 0; k < K; k += 64)
        {
            const int5    p  = {k, row, 0, 0, 0};
            const float64 ga = v_f32_ld_tnsr_b(p, a);
            const float64 up = v_f32_ld_tnsr_b(p, b);
            // silu(gate) * up
            const float64 y  = v_f32_mul_b(v_f32_mul_b(ga, v_sigmoid_f32(ga)), up);

            const int left = K - k;
            if (left >= 64)
            {
                v_f32_st_tnsr(p, out, y);
            }
            else
            {
                v_f32_st_tnsr_partial(p, out, y, left - 1, 0);
            }
        }
    }

    sync_publish(word);  // S11: announce this partition
}
