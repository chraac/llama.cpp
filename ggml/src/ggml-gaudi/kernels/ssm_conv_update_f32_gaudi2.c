// SPDX-License-Identifier: Apache-2.0
//
// ssm_conv_update_f32_gaudi2.c — decode single-token depthwise causal conv
// update, f32, d_conv == 4, one sequence slot (h1479 L3).
//
// Derived from GaudiRT kernels/conv1d/causal_conv1d_update.c
// (Copyright 2026 GaudiRT contributors, Apache-2.0). The GaudiRT header, the
// NOTICE entry and this change note ship with the file; see NOTICE in
// ggml/src/ggml-gaudi/.
//
// CHANGE NOTE (what differs from the GaudiRT body):
//   * f32 data and state with 64-lane vectors (ggml's delta tower is f32);
//     GaudiRT's body is BF16/128-lane with two f32 halves.
//   * the window comes from the graph's concatenated conv input
//     (GGML_OP_CONCAT output, ggml {4, ch} f32 flattened: element (k, c) at
//     k + 4c), not from the state cache, and the conv weight is the ggml
//     {4, ch} f32 layout flattened. Both are read as contiguous 1-D vectors:
//     one 64-lane load at {4*c} holds 16 channels x 4 taps (lane 4j + k =
//     channel c + j, tap k), and the same 16-way layout is the shuffle tile.
//   * lane walk vs strides: a 64-lane ld_tnsr / st_tnsr ALWAYS walks
//     contiguous elements from the coordinate base (measured on the card:
//     lane l reads element base + l; a descriptor stride only scales the
//     coordinate offset), so a "lane = channel" strided view is not possible.
//     The body therefore stays on contiguous descriptors and transposes in
//     registers with v_f32_shuffle_b.
//   * SHUFFLES under the card's f32 rule. Measured on the card (h1479 probe
//     decode_shuffle_rule.py, 199 tables x 20 outputs = 3980 values, 0
//     mismatches): lane l takes its own direction byte o = dir[4*l]; if bit 7
//     is clear it takes the income (0 here); otherwise a = o & 7, the half bit
//     h is bit 5 of the direction byte of a SECOND lane g = (l & ~7) | a,
//     and source = (l & ~15) | (h << 3) | a. A map whose lanes share the low
//     3 bits but need different h is therefore NOT expressible in one
//     shuffle. The 4-tap butterfly (pair exchange l^1, l^2) IS one shuffle
//     each (same h for all lanes of a group), but the compaction of the four
//     channel dots (lane 4j -> lane j, i.e. [0,4,8,12]) and the shifted-state
//     gather (window elements [1,2,3] of each 4-lane group into 3 consecutive
//     lanes per channel) are not. Each is done as the SUM of TWO shuffles with
//     disjoint enabled lanes (inactive slots have bit 7 = 0 -> income 0):
//       O = shuf(P2, dir_cA) + shuf(P2, dir_cB)   lanes 0..3  = dot_0..dot_3
//       N = shuf(V, dir_snA) + shuf(V, dir_snB)   lanes 0..11 = [1,2,3,5,6,7,
//                                                              9,10,11,13,14,15]
//     Lanes outside those ranges are not guaranteed and never stored (the
//     partial stores write at most n <= 4 output lanes and 3n <= 12 state
//     lanes). The six 256-byte direction vectors (r1, r2, cA, cB, snA, snB)
//     are built on the host (gaudi-conv-update-dirs.h) and uploaded once as
//     the 1536-byte dir_tab operand.
//   * the persistent conv-state cache row stays {3, ch} f32; this kernel is
//     its WRITER only, shifting it to [h1, h2, x] in place (slot 0 = the
//     addressed row, one sequence). The graph's own conv-state store (the
//     simple CPY, or the rollback SET_ROWS) still executes normally and
//     writes the same bytes, so no graph node is elided and a graph whose
//     conv weight or consumer does not qualify is completely unaffected.
//   * one sequence: the state view already addresses the active sequence's
//     cache row, so the slot index is the constant 0 (GaudiRT's dynamic
//     state_indices / pad_slot_id / num_slots guards are dropped, and the
//     state_indices operand shrinks away).
//   * no bias operand and no SiLU: ggml's SSM_CONV has no bias, and the
//     tower's SiLU is its own op kept on the host behind the exactness gate.
//   * explicit coherence pair: cache_invalidate(SW_D) at each work item's
//     start (the window buffer and the weight plane can be stale lines in
//     this TPC's data cache from an earlier launch) and cache_flush() at its
//     end (the next token's launches read the state back). This is the h1478
//     store-then-load coherence trap; the sim models coherent memory and
//     cannot see it.
//   * 5 op operands + the 3 sync records = 8 of the 12 GAUDI_MAX_TENSORS
//     slots (the hardware descriptor has 16, 3 of them the sync words).
//
// Operands (positional, the launcher's descriptor):
//   v        {4*ch}    f32, dense   the concatenated window [h0,h1,h2,x] per
//                         channel: element (c, k) at 4*c + k (GGML_OP_CONCAT
//                         dst, ggml {4, ch})
//   weight   {4*ch}    f32, dense   conv weight, ggml layout {4, ch} flattened
//   dir_tab  {1536}    u8  (es 1)   six 256-B f32 shuffle direction vectors:
//                         [0]=r1, [256]=r2, [512]=cA, [768]=cB, [1024]=snA,
//                         [1280]=snB (gaudi-conv-update-dirs.h)
//   out      {ch}      f32, dense   conv output (GGML_OP_SSM_CONV dst)
//   state_wr {3*ch}    f32, dense   the conv-state row view (write target;
//                         in-place shift to [h1, h2, x]: slot s of channel c
//                         at 3*c + s)
//   mailbox, dep_idx, word  the launcher's sync tail (kernels/sync_gaudi2.h)
//
// Index space: dim0 = ceil(ch / 64). One work item owns up to 64 channels in
// 16 four-channel blocks c = c0 + 4q. n = min(4, ch - c); lanes n..63 of a
// load are either padding or belong to channels outside the graph's tensor
// (the load returns 0 past dim0) and are never stored: the output store is
// partial with last = n - 1 and the state store with last = 3n - 1.
//
// Math (per channel c, taps k = 0..3):
//   out[c]               = ((h0*w0 + h1*w1) + (h2*w2 + x*w3))
//   state_new[3c + 0..2] = h1, h2, x
// The association above is the butterfly's bit-for-bit order; the reference
// association of ggml-cpu is (((0 + p0) + p1) + p2) + p3 and stays inside the
// shipped conv body's twin tolerance (1e-6*|want| + 1e-5).
//
// The host twin (tests/test-gaudi-ssm-conv-update-twin.cpp) compiles this
// source under tests/h1441-host-twin-shim.h (which models the card shuffle
// rule) with the card tables from gaudi-conv-update-dirs.h, -ffp-contract=off.

#if defined(GAUDI_H1441_HOST_TWIN)
// the host twin's coherence pair (cache_invalidate/cache_flush no-ops) is
// opt-in in the shared shim so other twins keep their own helpers
#    ifndef GAUDI_H1441_HOST_TWIN_CACHE_OPS
#        define GAUDI_H1441_HOST_TWIN_CACHE_OPS 1
#    endif
#include "../tests/h1441-host-twin-shim.h"
#else
#include "sync_gaudi2.h"
#endif

void main(tensor v, tensor weight, tensor dir_tab, tensor out, tensor state_wr,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    // direction vectors, loaded once: v_i8_ld_tnsr_b lane l = byte l of dir_tab,
    // so the shuffle reads lane l's direction byte at b[4*l]
    const uchar256 dir_r1  = (uchar256) v_i8_ld_tnsr_b((int5) {0, 0, 0, 0, 0}, dir_tab);
    const uchar256 dir_r2  = (uchar256) v_i8_ld_tnsr_b((int5) {256, 0, 0, 0, 0}, dir_tab);
    const uchar256 dir_cA  = (uchar256) v_i8_ld_tnsr_b((int5) {512, 0, 0, 0, 0}, dir_tab);
    const uchar256 dir_cB  = (uchar256) v_i8_ld_tnsr_b((int5) {768, 0, 0, 0, 0}, dir_tab);
    const uchar256 dir_snA = (uchar256) v_i8_ld_tnsr_b((int5) {1024, 0, 0, 0, 0}, dir_tab);
    const uchar256 dir_snB = (uchar256) v_i8_ld_tnsr_b((int5) {1280, 0, 0, 0, 0}, dir_tab);

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int ch = get_dim_size(out, 0);

    for (int item = start[0]; item < end[0]; ++item)
    {
        const int c0 = item * 64;

        // coherence: drop any window/weight line this TPC cached earlier
        cache_invalidate(SW_D);

        for (int q = 0; q < 16; ++q)
        {
            const int c = c0 + q * 4;
            if (c >= ch)
            {
                break;
            }
            const int n          = (ch - c < 4) ? (ch - c) : 4;  // channels in this block
            const int last_out   = n - 1;
            const int last_state = 3 * n - 1;

            // contiguous load: lane 4j + k = (channel c + j, tap k); lanes
            // past the tensor's dim0 (4*ch) read padding 0
            const float64 V = v_f32_ld_tnsr_b((int5) {4 * c, 0, 0, 0, 0}, v);
            const float64 W = v_f32_ld_tnsr_b((int5) {4 * c, 0, 0, 0, 0}, weight);
            const float64 P = v_f32_mul_b(V, W);

            // 4-tap butterfly: r1 exchanges tap pairs (l^1), r2 the pair sums
            // (l^2); after P2 every lane 4j..4j+3 holds the dot of channel c+j
            const float64 P1 = v_f32_add_b(P, v_f32_shuffle_b(P, dir_r1, 0, (float64) 0.0f));
            const float64 P2 = v_f32_add_b(P1, v_f32_shuffle_b(P1, dir_r2, 0, (float64) 0.0f));

            // compaction lane 4j -> lane j as two disjoint-lane shuffles (the
            // card's half-select bit is read from another lane's byte, so
            // [0,4,8,12] is not a single shuffle); lanes 0..3 = dots of
            // channels c..c+3
            const float64 O = v_f32_add_b(v_f32_shuffle_b(P2, dir_cA, 0, (float64) 0.0f),
                                          v_f32_shuffle_b(P2, dir_cB, 0, (float64) 0.0f));
            v_f32_st_tnsr_partial((int5) {c, 0, 0, 0, 0}, out, O, last_out, 0);

            // shifted state [h1, h2, x] per channel = window elements
            // [1,2,3] of each 4-lane group, gathered to lanes 0..3n-1 as 3
            // consecutive slots per channel (again two disjoint-lane shuffles)
            const float64 N = v_f32_add_b(v_f32_shuffle_b(V, dir_snA, 0, (float64) 0.0f),
                                          v_f32_shuffle_b(V, dir_snB, 0, (float64) 0.0f));
            v_f32_st_tnsr_partial((int5) {3 * c, 0, 0, 0, 0}, state_wr, N, last_state, 0);
        }

        // coherence: push the shifted state out before the next launch reads it
        cache_flush();
    }
}
