// add_f32_gaudi2.c — elementwise ADD, f32 (H2 walking skeleton).
//
// Index space: dim0 = ceil(N / 64) instances, one float64 (64-lane) vector
// each — matching the glue's indexSpaceGeometry. OOB lanes on the tail
// instance are clamped by the tensor unit (same contract the official
// Habana_Custom_Kernel add kernel relies on), so no tail special-casing.
//
// Structure follows kernels/include/add_f32.h from
// github.com/HabanaAI/Habana_Custom_Kernel (Apache-2.0), simplified for our
// 1-D same-shape claim: no width/height/batch unrolling, single dim.

#include "sync_gaudi2.h"

void main(tensor input0, tensor input1, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int step = 64;  // float64 lanes

    for (int i = start[0] * step; i < end[0] * step; i += step)
    {
        const int5 coords = {i, 0, 0, 0, 0};
        v_f32_st_tnsr(coords, output,
                      v_f32_add_b(v_f32_ld_tnsr_b(coords, input0),
                                  v_f32_ld_tnsr_b(coords, input1)));
    }

    sync_publish(word);  // S11: announce this partition
}
