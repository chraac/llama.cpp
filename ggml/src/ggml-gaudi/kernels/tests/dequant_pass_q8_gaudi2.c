// dequant_pass_q8_gaudi2.c — h570 probe: Q8_0 repacked plane -> f16 {N,K}.
//
// TEST PROBE (paired with dequant_pass_gaudi2). Same harness, same output
// layout -- the MME B operand {N, K}, dim 0 (N) fastest -- but a Q8_0 input:
//   w_q : {K*N}  int8, element (row r, k) at byte k*N + r  (N fastest)
//   w_d : {N, K/32} f16, d per (row, 32-element sub-block)
//   out : {N, K} f16, out[r,k] = w_d[r,k/32] * (int8) w_q[r,k]
//
// Q8_0 has no per-block min (unlike q4_K), so the value is a single multiply.
// Bytes in = K*N + N*(K/32)*2 = 89,128,960 + 5,570,560 = 94,699,520 B = 90.31
// MiB; out = 170 MiB; total 260.3 MiB. At 576 GB/s that is 474 us -- the plan's
// Item 2. The falsifier: Q8_0 within 10 % of q4_K => the pass is purely
// bandwidth-bound and the Q8_0/q4_K split's case is decode-side only; Q8_0
// > 20 % slower => the split costs prefill.

#include "sync_gaudi2.h"

void main(tensor w_q, tensor w_d, tensor output,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);  // padded rows (== N)
    const int B  = get_dim_size(w_d, 1);  // sub-blocks (K/32)

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * 256;

        for (int b = start[1]; b < end[1]; ++b)
        {
            const int5 sd0 = {row0,       b, 0, 0, 0};
            const int5 sd1 = {row0 + 128, b, 0, 0, 0};
            const float128 dsc_lo = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
            const float128 dsc_hi = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

            for (int j = 0; j < 32; ++j)
            {
                const int k    = b * 32 + j;
                const int5 k_wp = {k * NP + row0, 0, 0, 0, 0};
                const char256 j_q = v_i8_ld_tnsr_b(k_wp, w_q);

                const float256 fq = v_convert_i8_to_f32_all_b(j_q);

                float128 qa; qa.v1 = fq.v1; qa.v2 = fq.v2;  // rows 0..127
                float128 qb; qb.v1 = fq.v3; qb.v2 = fq.v4;  // rows 128..255

                const float128 ya = v_f32_mul_x2_b(qa, dsc_lo.v1, dsc_lo.v2);
                const float128 yb = v_f32_mul_x2_b(qb, dsc_hi.v1, dsc_hi.v2);

                v_f16_st_tnsr((int5) {row0,       k, 0, 0, 0}, output, convert_float128_to_half128(ya, SW_LINEAR));
                v_f16_st_tnsr((int5) {row0 + 128, k, 0, 0, 0}, output, convert_float128_to_half128(yb, SW_LINEAR));
            }
        }
    }
}
