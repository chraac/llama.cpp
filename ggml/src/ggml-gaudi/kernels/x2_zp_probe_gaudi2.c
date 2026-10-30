// x2_zp_probe_gaudi2.c — pin what `v_i8_mac_x2_zp_b`'s zero point does.
//
// The Q4_0 diet wants the Q4_0 zero point (8) moved out of the nibble unpack
// and into the MAC, which saves 32 `add.i8` per 32-element block. That is only
// correct if the zp operand applies to the *weight* operand (b/d), not the
// activation (a/c) — the instruction's operand semantics are not in the public
// intrinsics guide.
//
// ONE instruction with zp = 8:
//
//   int256 acc = v_i8_mac_x2_zp_b(A, B, C, D, 8, 0)
//
// The rung stages patterns that separate "no zp", "zp on a/c" and "zp on b/d",
// then one-hot patterns that name the lane map. The int32 accumulator is
// widened to f32 so the readback names lane by lane which positions fed it.
//
//   a, b, c, d : {256} int8   staged patterns
//   out        : {256} f32    out[l] = the products that fed lane l

void main(tensor a, tensor b, tensor c, tensor d, tensor out)
{
    const int5 z = {0, 0, 0, 0, 0};

    const char256 A = v_i8_ld_tnsr_b(z, a);
    const char256 B = v_i8_ld_tnsr_b(z, b);
    const char256 C = v_i8_ld_tnsr_b(z, c);
    const char256 D = v_i8_ld_tnsr_b(z, d);

    int256 acc = {0, 0, 0, 0};
    acc = v_i8_mac_x2_zp_b(A, B, C, D, 8, acc);

    const float256 f = convert_int256_to_float256(acc, SW_LINEAR);
    v_f32_st_tnsr((int5) {  0, 0, 0, 0, 0}, out, f.v1);
    v_f32_st_tnsr((int5) { 64, 0, 0, 0, 0}, out, f.v2);
    v_f32_st_tnsr((int5) {128, 0, 0, 0, 0}, out, f.v3);
    v_f32_st_tnsr((int5) {192, 0, 0, 0, 0}, out, f.v4);
}
