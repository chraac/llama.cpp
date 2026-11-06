// gemv_f32_tok_gaudi2.c — f32 GEMV with a token (column) tile (h73 item 0).
//
// Same operands, index space and arithmetic as `gemv_f32`, but the loop nest
// is transposed inside the work item: the shipped body is
//
//     for (row) for (c) for (k += 64) { 2 loads; 1 MAC; store }
//
// and `wc = {k, row}` does not depend on `c`, so the launcher (which partitions
// only dim0) makes one work item re-issue the whole weight plane per column.
// At m=4096 / k=14336 the plane is 234.9 MB and n=512 streams ~120.3 GB of
// weight loads (h71 ladder: 112.7 ms, 0.53 TFLOPS). Here K2_TOK columns advance
// together: one weight load feeds K2_TOK MACs, each with its own activation
// load and its own accumulator. T=4 issues ~1/T of the weight bytes.
//
// f32 has no unpack, no scale plane and no x2-MAC pairing, so the tile is the
// simplest in the family: one v_f32_ld_tnsr_b per column, one shared weight
// load, T accumulators, T reduces and T stores per k step. The register budget
// is (T + 1) float64 vectors (4+1 at T=4), far inside the 40-entry VRF.
//
// Dispatch: only when there are at least K2_TOK columns (n_tok >= 2 shipped
// gate). The last tile may be short: dead lanes clamp their activation column
// onto the last real one (in-range re-read) and are skipped at the store, so
// nothing is read past the activation or written past the output.
//
// Index space: dim0 = N output rows (one row per work item, unchanged from the
// shipped body), dim1 = n columns. The tile steps dim1 by K2_TOK; the tile
// count is ceil(n / K2_TOK) trips of the c0 loop.
//
// K is read from the weight descriptor (dim0); the shipped body does the same.
// The store uses v_f32_st_tnsr_partial, which clips dim0 (row) only (K20) —
// the column tail must be predicated here.

#ifndef K2_TOK
#define K2_TOK 4
#endif

#include "sync_gaudi2.h"

#if K2_TOK != 2 && K2_TOK != 4
#error "K2_TOK must be 2 or 4"
#endif

void main(tensor activation, tensor weight, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K     = get_dim_size(weight, 0);
    const int c_end = end[1];

    for (int row = start[0]; row < end[0]; ++row)
    {
        for (int c0 = start[1]; c0 < c_end; c0 += K2_TOK)
        {
            // Column indices of this tile. Dead lanes re-read the last real
            // column (in-range) and are masked off at the store instead.
            const int col0 = c0;
            const int col1 = (c0 + 1 < c_end) ? (c0 + 1) : (c_end - 1);
#if K2_TOK >= 4
            const int col2 = (c0 + 2 < c_end) ? (c0 + 2) : (c_end - 1);
            const int col3 = (c0 + 3 < c_end) ? (c0 + 3) : (c_end - 1);
#endif

            // one f64 accumulator set per column, carried across the k loop
            float64 acc0 = 0.0f;
            float64 acc1 = 0.0f;
#if K2_TOK >= 4
            float64 acc2 = 0.0f;
            float64 acc3 = 0.0f;
#endif

            for (int k = 0; k < K; k += 64)
            {
                // One weight vector for the whole tile: this load is what the
                // shipped body re-issues per column.
                const int5    wc = {k, row, 0, 0, 0};
                const float64 w  = v_f32_ld_tnsr_b(wc, weight);

                const int5 ac0 = {k, col0, 0, 0, 0};
                acc0 = v_f32_mac_b(v_f32_ld_tnsr_b(ac0, activation), w, acc0);

                const int5 ac1 = {k, col1, 0, 0, 0};
                acc1 = v_f32_mac_b(v_f32_ld_tnsr_b(ac1, activation), w, acc1);
#if K2_TOK >= 4
                const int5 ac2 = {k, col2, 0, 0, 0};
                acc2 = v_f32_mac_b(v_f32_ld_tnsr_b(ac2, activation), w, acc2);

                const int5 ac3 = {k, col3, 0, 0, 0};
                acc3 = v_f32_mac_b(v_f32_ld_tnsr_b(ac3, activation), w, acc3);
#endif
            }

            // Tail predicate on columns (the last tile may be short); the row
            // tail is clipped by the output descriptor (K20).
#define TOK_STORE(t, cs, acc)                                                 \
    if (c0 + (t) < c_end) {                                                   \
        const int5 oc = {row, cs, 0, 0, 0};                                   \
        v_f32_st_tnsr_partial(oc, output, v_f32_reduce_add(acc), 0, 0);       \
    }
            TOK_STORE(0, col0, acc0)
            TOK_STORE(1, col1, acc1)
#if K2_TOK >= 4
            TOK_STORE(2, col2, acc2)
            TOK_STORE(3, col3, acc3)
#endif
#undef TOK_STORE
        }
    }

}
