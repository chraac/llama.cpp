// imac_probe_gaudi2.c — v_i8_mac_x2_acc16_b semantics probe (Q8_0 groundwork).
//
// Not a GEMV kernel: it runs ONE integer MAC on staged patterns and stores the
// int16 accumulators so the rung can decode
//   * how many products land in each accumulator lane (all-ones -> the count),
//   * which input lanes feed which accumulator lane (a[i] = i, b = 1),
//   * overflow behaviour (127*127*4 > INT16_MAX).
//
// The compiler emits `mac.i8 x2 acc_i16 D0, A, B, C, D`: four char256 operands
// (1024 int8) into two short128 halves (256 int16 lanes), i.e. 4 products per
// lane. The operand-to-lane mapping is undocumented, hence this probe.
//
//   a : {512} int8   pattern  (element i = i & 0x7f)
//   b : {512} int8   ones
//   o : {256} int16  accumulators: lanes 0..127 = acc.v1, 128..255 = acc.v2
//
// C/D load a's and b's second 256-element window (offset 128), so a lane's
// four products are A[j1]*B[j1] + C[j2]*D[j2] with j1/j2 revealed by the
// readback whenever B/D are 1.

void main(tensor a, tensor b, tensor output)
{
    const int5 c0    = {0, 0, 0, 0, 0};
    const int5 c128  = {128, 0, 0, 0, 0};

    const char256 A = v_i8_ld_tnsr_b(c0, a);
    const char256 B = v_i8_ld_tnsr_b(c0, b);
    const char256 C = v_i8_ld_tnsr_b(c128, a);
    const char256 D = v_i8_ld_tnsr_b(c128, b);

    short128_pair_t acc = {0};
    acc = v_i8_mac_x2_acc16_b(A, B, C, D, acc);

    v_i16_st_tnsr(c0, output, acc.v1);
    v_i16_st_tnsr(c128, output, acc.v2);
}
