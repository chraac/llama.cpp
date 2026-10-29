// x2_probe_gaudi2.c — pin the operand -> lane map of `v_i8_mac_x2_b` (K12).
//
//   a, b, c, d : {256} int8   staged patterns
//   out        : {256} f32    out[l] = the two products that fed lane l
//
// ONE instruction: `int256 acc = v_i8_mac_x2_b(a, b, c, d, 0)`. The int32
// accumulator is widened to f32 (probe values stay small) so the readback names
// lane by lane which operand positions contributed. The planned Q8_0 diet needs
// a k-pair layout -- the same weight row at two adjacent k in one 256-byte
// window, accumulated in int32 so a whole 32-element block chains with ONE
// widen instead of eight -- and whether that layout is expressible depends
// entirely on this map: which position of each operand a lane reads, and
// whether the C/D window feeds an independent product or the other lane half.
//
// The gemv kernel currently relies on `mac.i8`'s measured deinterleave
// (lane = 128*(p&1) + (p>>1), h4-oracle-notes §11) and the row-interleaved
// repack that inverts it. This probe decides whether x2 keeps it.

#include "sync_gaudi2.h"

void main(tensor a, tensor b, tensor c, tensor d, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 z = {0, 0, 0, 0, 0};

    const char256 A = v_i8_ld_tnsr_b(z, a);
    const char256 B = v_i8_ld_tnsr_b(z, b);
    const char256 C = v_i8_ld_tnsr_b(z, c);
    const char256 D = v_i8_ld_tnsr_b(z, d);

    int256 acc = {0, 0, 0, 0};
    acc = v_i8_mac_x2_b(A, B, C, D, acc);

    const float256 f = convert_int256_to_float256(acc, SW_LINEAR);
    v_f32_st_tnsr((int5) {  0, 0, 0, 0, 0}, out, f.v1);
    v_f32_st_tnsr((int5) { 64, 0, 0, 0, 0}, out, f.v2);
    v_f32_st_tnsr((int5) {128, 0, 0, 0, 0}, out, f.v3);
    v_f32_st_tnsr((int5) {192, 0, 0, 0, 0}, out, f.v4);

    sync_publish(word);  // S11: announce this partition
}
