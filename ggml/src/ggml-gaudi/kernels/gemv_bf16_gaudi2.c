// gemv_bf16_gaudi2.c — GEMV decode kernel, bf16 weights (H2).
//
// dst[row] = sum_k x[k] * w[k, row]
//   x : {K, 1} f32 activation
//   w : {K, N} bf16 weights, FCD-first
//   o : {N, 1} f32 output
//
// Same row-per-work-point structure as gemv_f32_gaudi2.c. The bf16 weight
// rows load as bfloat128 (128 lanes/instruction — the BW term) and convert to
// two linear float64 halves via convert_bfloat128_to_float128(SW_LINEAR);
// the MAC then runs on the f32 engine (float64 accumulator, f32 reduce).
// This is the 1Cat-proven bf16 GEMV shape (deepseek_v41_control_gemv_rrms_
// bf16_gaudi2.c, Apache-2.0): correctness-first, identical numerics to the
// f32 kernel after the (exact) bf16 -> f32 upconvert.
//
// The v_bf16_mul_acc32 upgrade (128 MACs/instr) is deliberately deferred to
// H4 perf work — it needs the float128 accumulator/reduce dance and buys
// throughput, not correctness.
//
// Tail when K % 128 != 0: OOB lanes clamp to pad (0) on load; the
// k+64 half-load past K converts pad zeros harmlessly.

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
            const float128 w =
                convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(wc, weight), SW_LINEAR);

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
