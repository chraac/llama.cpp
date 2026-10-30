// scale_f32_gaudi2.c — dst = src * scalar, f32 (qwen3.5 hybrid decode).
//
//   in  : {N} f32 (flattened)
//   s   : {1} f32 (GGML_OP_SCALE's factor, from op_params)
//   out : {N} f32
//
// Index space: dim0 = ceil(N / 64) instances, one float64 (64-lane) vector
// each — the same geometry as add_f32/mul_f32.
//
// Why it exists: the delta-net (SSM) tower applies a per-layer scale to q and
// to the recurrent state. On the CPU each one is a one-op split between two
// device segments; on a qwen35-27B decode token the `CPY+GET_ROWS+SCALE` split
// alone measured 246 us x 48 layers (h10-notes). SCALE is also the first op
// that aborts a `-nkvo 0` run (the recurrent cache lands in a device buffer),
// so claiming it is a prerequisite for the device-KV experiments.
//
// In-place (`ggml_scale_inplace`) is safe: each 64-lane chunk is loaded before
// the store that overwrites it, and no work item reads another's lanes.

#include "sync_gaudi2.h"

void main(tensor in, tensor s, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    // the factor is a session-cached 4-byte device word (gaudi_scalar_f32);
    // LD_G replicates the scalar global load across the lanes
    const int5    z  = {0, 0, 0, 0, 0};
    const float64 sc = v_f32_ld_g(gen_addr(z, s));

    for (int i = start[0] * 64; i < end[0] * 64; i += 64)
    {
        const int5 c = {i, 0, 0, 0, 0};
        v_f32_st_tnsr(c, out, v_f32_mul_b(v_f32_ld_tnsr_b(c, in), sc));
    }

    sync_publish(word);  // S11: announce this partition
}
