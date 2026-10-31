// ld_probe_gaudi2.c — how a global SCALAR load fills a VRF, and what a
// vector-type cast does to it (K28', h19).
//
// K28' needed a 256-byte operand that repeats a 32-bit word: the x2 MAC reads
// every operand at position 4*row + chunk (measured, x2_probe_test), so a
// 64-row item whose four chunks own four different k-blocks must feed chunk c
// from positions 4*row+c. One load would have to replicate the 4-byte word
// across the register.
//
// The guide says a scalar load into a VRF broadcasts "the same value" but not
// at what granularity, and a C cast between vector types of different widths
// may be a numeric conversion rather than a bit reinterpretation. This probe
// answers both with arithmetic-free stores (no cast on the i32/i16 arms):
//
//   x    : {256} i8   x[i] = i
//   o32  : {64}  i32  v_i32_ld_g(&x[8])      -> the value every 32-bit lane sees
//   o16  : {128} i16  v_i16_ld_g(&x[8])      -> ... every 16-bit lane
//   o8   : {256} i8   v_i8_ld_g (&x[8])
//   o32c : {256} i8   (char256) v_i32_ld_g(&x[8])   <- what a kernel can write
//
// Reading it: 0x0B0A0908 in o32 would mean the 4-byte word broadcasts per
// 32-bit lane; 0x00000908 in o16 a 2-byte pattern; 8 everywhere a byte-only
// broadcast. o32c separates "the load is narrow" from "the cast truncates": if
// o32 holds the word and o32c is all 8s, the cast is a numeric conversion, not
// a bit reinterpretation.
//
// MEASURED 2026-10-31 (sim, `sim-ld_probe`): i32 lanes 0x08080808, i16 lanes
// 0x0808, i8 bytes 8 — **every global scalar load broadcasts ONE BYTE**,
// whatever its declared width, and the wide->byte cast is byte 8 again. So this
// ISA has no packed broadcast: an operand whose bytes must repeat every 4
// (what a 64-row split item needs, see the K28' record) cannot be built in one
// instruction, which is what falsifies K28'.

#include "sync_gaudi2.h"

void main(tensor x, tensor o32, tensor o16, tensor o8, tensor o32c,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 z  = {0, 0, 0, 0, 0};
    const int5 p8 = {8, 0, 0, 0, 0};

    const int64    w32 = v_i32_ld_g(gen_addr(p8, x));
    const short128 w16 = v_i16_ld_g(gen_addr(p8, x));

    v_i32_st_tnsr(z, o32, w32);
    v_i16_st_tnsr(z, o16, w16);
    v_i8_st_tnsr(z, o8,  v_i8_ld_g(gen_addr(p8, x)));
    v_i8_st_tnsr(z, o32c, (char256) w32);

    sync_publish(word);  // S11: announce this partition
}
