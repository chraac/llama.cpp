// gemv_f16_gaudi2.c — GEMV decode kernel, f16 weights.
//
// dst[row] = sum_k x[k] * w[k, row]
//   x : {K, 1} f32 activation
//   w : {K, N} f16 weights, FCD-first
//   o : {N, 1} f32 output
//
// Same row-per-work-point structure as gemv_f32/bf16_gaudi2.c. The f16 weight
// rows load as half128 (128 lanes/instruction, `ld_tnsr unpack`) and convert
// to two linear float64 halves via convert_half128_to_float128(SW_LINEAR) --
// the .tpcasm shows `convert.f16 all_lanes target_type=fp32 rhne`, i.e. an
// exact IEEE f16 -> f32 widening, so the result is numerically identical to
// the f32 kernel on the same values. (The intrinsics guide does not list the
// f16 load/convert; tpc-clang accepts them -- verified by compiling and by
// disassembling the probe.)
//
// The v_bf16/v_f16 MAC upgrades (mul_acc32, 128/256 MACs per instruction) are
// deliberately not used here: they need a bf16/f16 ACTIVATION, and test_mul_mat
// compares against an f32-activation reference at 1e-7 NMSE (h4-notes §10).
//
// Tail when K % 128 != 0: OOB lanes clamp to pad (0) on load; the k+64
// half-load past K converts pad zeros harmlessly.

#include "sync_gaudi2.h"

void main(tensor activation, tensor weight, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K = get_dim_size(weight, 0);

    for (int row = start[0]; row < end[0]; ++row)
    {
        float64 accumulator = 0.0f;

        for (int k = 0; k < K; k += 128)
        {
            const int5 wc = {k, row, 0, 0, 0};
            const float128 w = convert_half128_to_float128(v_f16_ld_tnsr_b(wc, weight), SW_LINEAR);

            const int5 ac_lo = {k, 0, 0, 0, 0};
            const int5 ac_hi = {k + 64, 0, 0, 0, 0};
            accumulator = v_f32_mac_b(v_f32_ld_tnsr_b(ac_lo, activation), w.v1, accumulator);
            accumulator = v_f32_mac_b(v_f32_ld_tnsr_b(ac_hi, activation), w.v2, accumulator);
        }

        const int5 oc = {row, 0, 0, 0, 0};
        v_f32_st_tnsr_partial(oc, output, v_f32_reduce_add(accumulator), 0, 0);
    }

    sync_publish(word);  // S11: announce this partition
}
