// bf16_probe_gaudi2.c — pin the 128-lane bf16 path (K29-M0).
//
//   a, b, c : {128} f16   operands and the income, staged as f16 because that
//                         is what the FA kernel actually loads (K/V and the
//                         mask are f16 on the card); the test only stages
//                         values f16 holds exactly
//   kv      : {64, 2} f16 a descriptor-pad probe: one 128-lane load at a
//                         dims[0] = 64 tensor. Lanes 64..127 are either the
//                         second row (affine walk into dim1) or the pad value
//                         (dim0 clipping, K20's measured behaviour)
//
//   o_prod  : {128} f32   bf16 products, zero income (the MUL form)
//   o_acc   : {128} f32   the MAC form accumulated onto the income
//   o_rnd   : {128} f32   operand A after a `v_convert_f32_to_bf16_all_b`
//                         round trip (that conversion's rounding mode)
//   o_rnd2  : {128} f32   the same through `convert_float128_to_bfloat128`
//   o_kv    : {128} f32   the raw 128-lane f16 load, converted straight to f32
//
// One ELF, four independent arms, because every question is a different
// pattern from the same two instructions. What this pins (h17 K29-M0):
//
//   1. Is `v_bf16_mul_acc32_b` 128 *independent* products (lane i = a[i]*b[i]),
//      or does it pair lanes (l += a[l+64]*b[l+64])? The whole row-pair form
//      (F1) is only expressible if lanes are independent.
//   2. Does the third operand accumulate (`income + a*b`) or overwrite?
//   3. What does `v_convert_f32_to_bf16_all_b` do to a value bf16 cannot hold —
//      is it round-to-nearest-even?
//   4. Does a 128-lane `v_f16_ld_tnsr_b` at a dims[0] = 64 descriptor read the
//      next row into the high half, or the descriptor's pad value?
//
// Print-only on the test side (the x2_probe convention): the numbers are the
// spec the K29 bodies are written against.

#include "sync_gaudi2.h"

void main(tensor a, tensor b, tensor c, tensor kv,
          tensor o_prod, tensor o_acc, tensor o_rnd, tensor o_rnd2, tensor o_kv,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 z = {0, 0, 0, 0, 0};

    // the shipped operand path: 128 f16 lanes -> f32 -> bf16
    const float128 fa = convert_half128_to_float128(v_f16_ld_tnsr_b(z, a), SW_LINEAR);
    const float128 fb = convert_half128_to_float128(v_f16_ld_tnsr_b(z, b), SW_LINEAR);
    const float128 fc = convert_half128_to_float128(v_f16_ld_tnsr_b(z, c), SW_LINEAR);

    // float128 is a pair of float64 (64-lane f32 vectors) — the toolchain
    // reports 'struct _float64_pair_t' — so a zero is built member-wise.
    float128 fz;
    fz.v1 = v_f32_sub_b(fa.v1, fa.v1);  // exact zero for a finite operand
    fz.v2 = fz.v1;

    const bfloat128 ba = v_convert_f32_to_bf16_all_b(fa);
    const bfloat128 bb = v_convert_f32_to_bf16_all_b(fb);

    // Q1 + Q2: the multiply form's 4th argument is the predicate-false value,
    // NOT an accumulator (measured: passing 100 gives 1), so accumulation is
    // the MAC intrinsic.
    //   v_bf16_mul_acc32_b(bfloat128 a, bfloat128 b, int switches, float128 income) -> float128
    //   v_bf16_mac_acc32_b(bfloat128 a, bfloat128 b, float128 accumulator, int switches) -> float128
    const float128 prod = v_bf16_mul_acc32_b(ba, bb, 0, fz);
    const float128 acc  = v_bf16_mac_acc32_b(ba, bb, fc, 0);

    v_f32_st_tnsr((int5) { 0, 0, 0, 0, 0}, o_prod, prod.v1);
    v_f32_st_tnsr((int5) {64, 0, 0, 0, 0}, o_prod, prod.v2);
    v_f32_st_tnsr((int5) { 0, 0, 0, 0, 0}, o_acc,  acc.v1);
    v_f32_st_tnsr((int5) {64, 0, 0, 0, 0}, o_acc,  acc.v2);

    // Q3: what the operand round trip leaves behind — both conversion
    // intrinsics, because they may not share a rounding mode
    const float128 rnd = convert_bfloat128_to_float128(ba, SW_LINEAR);
    v_f32_st_tnsr((int5) { 0, 0, 0, 0, 0}, o_rnd, rnd.v1);
    v_f32_st_tnsr((int5) {64, 0, 0, 0, 0}, o_rnd, rnd.v2);

    const bfloat128 b2   = convert_float128_to_bfloat128(fa, SW_LINEAR);
    const float128 rnd2  = convert_bfloat128_to_float128(b2, SW_LINEAR);
    v_f32_st_tnsr((int5) { 0, 0, 0, 0, 0}, o_rnd2, rnd2.v1);
    v_f32_st_tnsr((int5) {64, 0, 0, 0, 0}, o_rnd2, rnd2.v2);

    // Q4: a 128-lane load whose descriptor says the row is only 64 wide
    const float128 kvf = convert_half128_to_float128(v_f16_ld_tnsr_b(z, kv), SW_LINEAR);
    v_f32_st_tnsr((int5) { 0, 0, 0, 0, 0}, o_kv, kvf.v1);
    v_f32_st_tnsr((int5) {64, 0, 0, 0, 0}, o_kv, kvf.v2);

    sync_publish(word);  // S11: announce this partition
}
