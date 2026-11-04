// concat_f32_gaudi2.c — GGML_OP_CONCAT along dim 0, f32 (h54).
//
//   in  : a {N0, N1, N2, N3} f32, b {N1b, N1, N2, N3} f32 (arbitrary element
//         strides on every axis; N1..N3 must agree)
//   out : {N0 + N1b, N1, N2, N3} f32, freshly allocated and contiguous
//
// dst[d, i1, i2, i3] = a[d, ...]              for d < N0
//                      b[d - N0, ...]         otherwise
//
// The 27B's delta tower feeds `ggml_transpose(qkv_mixed)` as `b`: its dim0
// stride is the whole 10 240-wide row (40 960 B), and its dim1 stride is one
// element. ggml calls that tensor contiguous at n_tok == 1 only because
// ggml_is_contiguous_m_n skips the nb[0] check when ne0 == blck_size; a flat
// copy kernel would pass decode and silently mis-read prefill. Both operands
// are therefore declared with explicit element strides and the copy is a
// strided dim-0 row interleave, never a flat stream.
//
// Index space: dim0 = N1, dim1 = N2, dim2 = N3 — one work item per row. The
// kernel walks each row as two independent 64-lane runs (a then b), so a block
// never straddles the N0 boundary and no lane merge is needed. Sources are
// clipped at their own dim0 extent (short rows read padding), and the last
// block of a run is a partial store.

#include "sync_gaudi2.h"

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
