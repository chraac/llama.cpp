// copy_f32_gaudi2.c — flat f32 copy, dst = src (qwen3.5 hybrid delta-net).
//
//   in  : {N} f32 (flattened)
//   out : {N} f32
//
// Both operands are dense over the same element count (the claim checks
// ggml_is_contiguous on each side), so the copy is one 64-lane block per work
// item whatever the tensors' ranks.
//
// Index space: dim0 = ceil(N / 64) instances — add_f32's geometry.
//
// Why it exists: GGML_OP_CPY writes the delta-net's new recurrent state back
// into its cache (3 MB per SSM layer, 49 layers on the 27B). Unclaimed it is a
// host split, so the state crosses PCIe twice per layer; claimed it stays on
// the device next to the GATED_DELT that produced it and the GET_ROWS that
// feeds the next layer.

#include "sync_gaudi2.h"

void main(tensor in, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int N = get_dim_size(in, 0);

    for (int i = start[0] * 64; i < end[0] * 64; i += 64)
    {
        const int5 c    = {i, 0, 0, 0, 0};
        const int  left = N - i;
        const float64 v = v_f32_ld_tnsr_b(c, in);
        if (left >= 64)
        {
            v_f32_st_tnsr(c, out, v);
        }
        else
        {
            v_f32_st_tnsr_partial(c, out, v, left - 1, 0);
        }
    }

    sync_publish(word);  // S11: announce this partition
}
