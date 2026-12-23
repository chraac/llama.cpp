// concat_f32_gaudi2.c — GGML_OP_CONCAT along dim 0, f32 (h54).
//
//   in  : a {N0, N1, N2, N3} f32, b {N1b, N1, N2, N3} f32 (dim0 contiguous;
//         explicit element strides on dims 1..3 only)
//   out : {N0 + N1b, N1, N2, N3} f32, freshly allocated and contiguous
//
// dst[d, i1, i2, i3] = a[d, ...]              for d < N0
//                      b[d - N0, ...]         otherwise
//
// Scope: the claim admits only dim0-contiguous sources (nb[0] == 4). The
// tensor unit does not walk a non-unit dim0 stride (card-measured "63 of 64
// k-terms read back 0", kernels/gemv_lanes_gaudi2.c:11-15; the K5 repack rule
// in gaudi-ops.cpp:50-52), so the delta tower's `ggml_transpose(qkv_mixed)`
// source — dim0 stride = the whole 10 240-wide row (40 960 B) — cannot be read
// by a 64-lane run along tokens and is deliberately NOT claimed (h54 sim: it
// read dense garbage). That form stays on the CPU until a shuffle-based
// transpose kernel exists (h54 Option 3).
//
// Dims 1..3 keep explicit element strides so a padded row stride (the
// conv-state view) copies correctly.
//
// Index space: dim0 = N1, dim1 = N2, dim2 = N3 — one work item per row. The
// kernel walks each row as two independent 64-lane runs (a then b), so a block
// never straddles the N0 boundary and no lane merge is needed. Sources are
// clipped at their own dim0 extent (short rows read padding), and the last
// block of a run is a partial store.

// h1443: the narrow decode-only CONCAT claim reuses this body; the host twin
// (tests/test-gaudi-concat-twin.cpp) compiles this same source with the
// intrinsics swapped under GAUDI_H1441_HOST_TWIN (the shared h1441 shim).
#if defined(GAUDI_H1441_HOST_TWIN)
#include "../tests/h1441-host-twin-shim.h"
#else
#include "sync_gaudi2.h"
#endif

void main(tensor a, tensor b, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int n0 = get_dim_size(a, 0);
    const int n1 = get_dim_size(b, 0);

    for (int i3 = start[2]; i3 < end[2]; i3++)
    {
        for (int i2 = start[1]; i2 < end[1]; i2++)
        {
            for (int i1 = start[0]; i1 < end[0]; i1++)
            {
                // a's run starts at dst[0]
                for (int d = 0; d < n0; d += 64)
                {
                    const int5    c    = {d, i1, i2, i3, 0};
                    const int     left = n0 - d;
                    const float64 v    = v_f32_ld_tnsr_b(c, a);
                    if (left >= 64)
                    {
                        v_f32_st_tnsr(c, out, v);
                    }
                    else
                    {
                        v_f32_st_tnsr_partial(c, out, v, left - 1, 0);
                    }
                }

                // b's run starts at dst[N0]
                for (int d = 0; d < n1; d += 64)
                {
                    const int5    sc   = {d, i1, i2, i3, 0};
                    const int5    dc   = {n0 + d, i1, i2, i3, 0};
                    const int     left = n1 - d;
                    const float64 v    = v_f32_ld_tnsr_b(sc, b);
                    if (left >= 64)
                    {
                        v_f32_st_tnsr(dc, out, v);
                    }
                    else
                    {
                        v_f32_st_tnsr_partial(dc, out, v, left - 1, 0);
                    }
                }
            }
        }
    }

}
