// copy_f32_gaudi2.c — f32 copy, dst = src (qwen3.5 hybrid delta-net).
//
//   in  : {N0, N1, N2} f32 (dense or explicitly strided)
//   out : {N0, N1, N2} f32
//
// Two forms share the body:
//   - flat: N0 = the whole element count, N1 = N2 = 1 (the delta-net's 3 MB
//     recurrent-state write-back);
//   - conv: N0 = conv_kernel_size-1, N1 = conv_channels, N2 = n_seqs (the
//     conv-state update, whose source view has a padded row stride).
//
// Index space: dim0 = ceil(N0 / 64) instances, dim1 = N1, dim2 = N2 — one
// 64-lane block along dim0 per work item. The descriptor clips a load at
// dims[0], so a short dim0 reads padding for the tail lanes and no work item
// ever reads or writes past the declared extents.
//
// Why it exists: GGML_OP_CPY writes the delta-net's new recurrent state back
// into its cache (3 MB per SSM layer, 49 layers on the 27B). Unclaimed it is a
// host split, so the state crosses PCIe twice per layer; claimed it stays on
// the device next to the GATED_DELT that produced it and the GET_ROWS that
// feeds the next layer. At `-nkvo 0` the conv-state update has the same
// constraint (its destination is a view of the device-resident cache).

// h1441: the attention-gate strided copy reuses this body; the host twin
// (tests/test-gaudi-h1441-twin.cpp) compiles this same source with the
// intrinsics swapped under GAUDI_H1441_HOST_TWIN. The TPC build takes the
// sync_gaudi2.h branch; the preprocessed source is unchanged.
#if defined(GAUDI_H1441_HOST_TWIN)
#include "../tests/h1441-host-twin-shim.h"
#else
#include "sync_gaudi2.h"
#endif

void main(tensor in, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int N0 = get_dim_size(in, 0);

    for (int i2 = start[2]; i2 < end[2]; i2++)
    {
        for (int i1 = start[1]; i1 < end[1]; i1++)
        {
            for (int i0 = start[0]; i0 < end[0]; i0++)
            {
                const int  base = i0 * 64;
                const int5 c    = {base, i1, i2, 0, 0};
                const int  left = N0 - base;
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
        }
    }

}
