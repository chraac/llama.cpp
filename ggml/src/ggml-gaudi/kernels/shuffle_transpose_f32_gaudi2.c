// shuffle_transpose_f32_gaudi2.c — f32 transpose, 16x16 register tiles (h57
// item 0, pre-card gate).
//
//   src : {N, M} f32  M rows x N cols, row-major (dim0 = N columns contiguous)
//   dst : {M, N} f32  N rows x M cols, row-major (dim0 = M rows contiguous)
//
//   dst[c][r] = src[r][c]
//
// Why registers: the tensor unit lanes over dim0 only and does NOT walk a
// non-unit dim0 stride (h54 card proof, "63 of 64 lanes read 0" —
// gemv_lanes_gaudi2.c:11-15; the K5 repack rule, gaudi-ops.cpp:50-52), so a
// transposed view cannot be read. dim1..4 strides ARE honoured, but a column of
// a row-major matrix is not expressible as a dim0 lane run either. The transpose
// therefore happens in the VRF, on 16x16 tiles:
//
//   * one 64-lane load per source row, at coordinate (c0, r0 + i). Lanes 0..15
//     hold that row's tile columns c0..c0+15; the tensor unit pads lanes past
//     dims[0] (pad_probe) so a right-edge tile is safe. Groups 1..3 hold the
//     following 48 columns and are unused here.
//   * for every output row j (= source column c0 + j), one shuffle per source
//     row with direction
//         d = 0x80 | (j & 7) | ((j & 8) ? 0x20 : 0)
//     broadcasts element j inside EACH 16-lane group. That is the measured f32
//     SHUFFLE encoding: the direction byte lives at BYTE offset 4*l and the
//     source lane is (l & ~15) | (bit5 ? 8 : 0) | (dir & 7), i.e. group-relative
//     (shuf_probe_test.cpp:52-57). Group 0 of the shuffled vector is then
//     src[r0+i][c0+j] in all 16 lanes.
//   * v_f32_sel_eq_u32_b(lane, i, shuffled, acc) keeps that value only in lane
//     i (sel returns its "true" operand c on the matching lane). After
//     i = 0..15, lanes 0..15 hold src[r0+0..15][c0+j], which is dst row c0+j,
//     columns r0..r0+15.
//   * the store is partial (`wm` lanes) so a bottom/right partial tile never
//     writes past the destination's declared columns.
//
// Cost: 16 loads + 16 partial stores + 512 VPU ops per full tile = ~2
// ops/element; the 16 source-row registers are the live set (40-entry VRF).
// The compile gate requires zero st_l_v (a VLM spill is sim-invisible).
//
// Layout of the multiply-tile grid: the kernel walks every tile of the declared
// matrix. Item 1 (CONCAT) may re-tile it over the index space when the glue
// registration lands; the tile math below is index-space independent on purpose
// so the pre-card sim proves the shuffle encoding alone.

#include "sync_gaudi2.h"

#define TILE 16

void main(tensor src, tensor dst, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int N = get_dim_size(src, 0);  // source columns (dst rows)
    const int M = get_dim_size(src, 1);  // source rows    (dst columns)

    const uint64 lane = read_lane_id_4b_b();

    for (int c0 = 0; c0 < N; c0 += TILE)
    {
        // Output rows c0..c0+15 exist only up to N.
        const int wn = (N - c0 < TILE) ? (N - c0) : TILE;

        for (int r0 = 0; r0 < M; r0 += TILE)
        {
            // Output columns r0..r0+15 exist only up to M.
            const int wm = (M - r0 < TILE) ? (M - r0) : TILE;

            // 16 source rows; lanes 0..15 = columns c0..c0+15. Rows past M are
            // clamped (their lanes are never stored), so no load leaves the
            // tensor.
            float64 rows[TILE];
            #pragma unroll
            for (int i = 0; i < TILE; i++)
            {
                const int rr = (r0 + i < M) ? (r0 + i) : (M - 1);
                rows[i] = v_f32_ld_tnsr_b((int5) {c0, rr, 0, 0, 0}, src);
            }

            for (int j = 0; j < wn; j++)
            {
                // broadcast source column j inside every 16-lane group
                const int      d   = 0x80 | (j & 7) | ((j & 8) << 2);
                const uchar256 dir = (uchar256) d;

                // lane 0 is right straight from row 0's shuffle; the remaining
                // lanes are replaced in turn by their own row's shuffle
                float64 acc = v_f32_shuffle_b(rows[0], dir, 0, (float64) 0.0f);
                #pragma unroll
                for (int i = 1; i < TILE; i++)
                {
                    const float64 sh = v_f32_shuffle_b(rows[i], dir, 0, (float64) 0.0f);
                    acc = v_f32_sel_eq_u32_b(lane, (uint64) i, sh, acc);
                }

                // store only the columns that exist (padded lanes must not write)
                v_f32_st_tnsr_partial((int5) {r0, c0 + j, 0, 0, 0}, dst, acc, wm - 1, 0);
            }
        }
    }

}
