// copy_packed_f32_sqz0probe_gaudi2.c — CANDIDATE for the production packed copy.
//
// A/B control: the shipped body
//   <dev>/ggml/src/ggml-gaudi/kernels/copy_packed_f32_gaudi2.c
// (view-based packed conv-state copy, h299; 86 words, 15-cycle hot loop,
//  slot bound 6 (2.50x), 0 VLM, 0 spills). That body is left untouched and
// stays recoverable at f0ba13b4f; it is the control arm.
//
// This body is the h341 exact form. Against that control, exactly THREE edits:
//   1. `reset_sqz_cntr(0, 0);` is hoisted OUT of the `i0` body into the `i2`
//      preheader — ONE reset per invocation, not per item (h325's per-item
//      position is the dead-store form);
//   2. the store coordinates are the CONSTANT partition base
//      `{start[0]*48, i1, i2}` instead of `{i0*48, i1, i2}` — the SQZ counter
//      advances the address by 48 per item, so the base must be loop-invariant;
//   3. the store passes squeeze-counter 0 (not 1).
// Item rank r = i0 - start[0] therefore writes at 48*start[0] + 48*r: the
// counter's read-and-advance supplies the r term. All four vendor SQZ examples
// reset the counter before the store; the shipped control never initialises
// counter 1.
//
// Card-proven at the production shape (h341): 0/30720 element mismatches,
// 42.64 us against the current-stride 160.27 us (3.76x), sentinel arm 0.
// Pre-card gate (h341): 89 words / 0 B VLM / slot bound 5; `mov SQZ_CNTR0_LO/HI`
// in the preheader before the first `loop`; 0 `st_l_v`.
//
//   src : conv_snap / conv_state_last, the view of the concat output that
//         starts ONE ELEMENT in (a->data == parent->data + 4 B, from the
//         model's s_idx = T = 1), flat extent from that base = 4*C-1 f32
//   dst : the dense {3*C, 1, S} cache row (per-sequence stride 3*C)
//
//   conv_input[4c + 1 + k] -> dst[3c + k], k = 0,1,2
//   (delta-net-base.cpp build_conv_state: the qwen35 path; bailingmoe3's 3-D
//   {3,C,S} cache view has a different per-sequence stride and is NOT admitted
//   by the dispatcher gate)
//
// View-relative element of lane l at coordinate X = X + l
// (== conv_input[1 + X + l]). Kept taps are conv_input[e] with e mod 4 in
// {1,2,3}; e = 1+X+l and 4|X, so keep l mod 4 in {0,1,2}
//   ->  DROP lane&3 == 3 (the next channel's x_proj row).
// One 64-lane contiguous load (16 channels x 4 taps) + one squeeze store of
// the 48 kept lanes to 48 consecutive destination elements. 640 items at
// C = 10240.
//
// CRITICAL: the mask and the base are a PAIR. h293's first prototype used the
// conv_x base with (lane & 3) != 0; it passed a synthetic sim and CORRUPTED
// the card. The view base (+4 B) with (lane & 3) != 3 is the faithful form.
// This body is only valid for the DECODE shape: the concat's dim0 must be 4
// (K1 = 3 plus one token), which the dispatcher gates on nb1 == 4 * es and
// the view offset == es. Prefill (T > 1) stays on the current-strided arm.

#include "sync_gaudi2.h"

void main(tensor src, tensor dst, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    // loop-invariant: keep lanes 0,1,2 (mod 4); drop lane 3 (x_proj row)
    const int64   lane = (int64) read_lane_id_4b_b();
    const int64   lm   = v_i32_and_b(lane, 3);
    const bool256 keep = from_bool64(v_i32_cmp_neq_b(lm, 3, 0, to_bool64((bool256) 0), 1, 0));

    // ONE reset per invocation (h341): the SQZ counter is the write pointer that
    // advances the constant partition base below, so it starts at 0 here — not
    // per item (the h325 position).
    reset_sqz_cntr(0, 0);

    for (int i2 = start[2]; i2 < end[2]; i2++)
    {
        for (int i1 = start[1]; i1 < end[1]; i1++)
        {
            for (int i0 = start[0]; i0 < end[0]; i0++)
            {
                const float64 v = v_f32_ld_tnsr_b((int5) {i0 * 64, i1, i2, 0, 0}, src);
                // constant partition base: item rank r = i0 - start[0] is supplied
                // by the counter's advance (+48 per item), never by i0 here.
                v_f32_st_tnsr_sqz((int5) {start[0] * 48, i1, i2, 0, 0}, dst, 0, v, 0, keep);
            }
        }
    }
}
