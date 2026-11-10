// bc_probe_gaudi2.c — h155/W-A: can the q8_0 decode GEMV's byte-broadcast
// operand be minted cheaper than one `ld_g` per activation byte?
//
// The shipped body (`gemv_q8_0_k2probe`, Q8_ACT_BC) spends one global scalar
// load per activation byte. h19 (ld_probe) measured that such a load
// broadcasts ONE BYTE into all 256 lanes — but h19 declared the input tensor
// i8, and the descriptor's element size is a runtime field (gaudi_tensor_view
// sets it from ggml_type_size; element_size_type accepts 1, 2, 4, 8 B) that
// was never exercised. That is the one untested degree of freedom:
//
//   E0  declare the input i32 (4 B elements) and load with v_i32_ld_g.
//       * packed:     i32 lanes read the whole word (e.g. 0x8B0A0908) and the
//                     (char256) view repeats its four bytes -> a 4-byte packed
//                     broadcast EXISTS and the wide->byte cast is a bit
//                     reinterpretation.
//       * byte-only:  lanes read one replicated byte (0x08080808) -> no
//                     packed load; the construction family dies.
//       The shift arms (>>8/16/24 & 0xFF, char-stored) resolve cast semantics
//       on a deliberately non-uniform word.
//   E1  the mint chain, only meaningful if E0 is packed: one load gives
//       [b0 b1 b2 b3] repeating; a constant-direction i8 SHUFFLE (0x80|j in
//       every lane) gathers b_j from the lane's own 64-lane group. With
//       64 g + j the pattern index is j (64 g % 4 == 0), so m_j[l] == b_j for
//       all 256 lanes. This probe emits it and measures its word cost.
//
//   x32   : {64} i32  word 0 = 0x8B0A0908 (bytes 08 09 0A 8B; 0x8B >= 0x80)
//   x8    : {256} i8  x8[i] = i (the h19 control)
//   o32   : {64} i32  v_i32_ld_g(x32 @0), no cast
//   o8c   : {256} i8  (char256) of the same value
//   o8s1..o8s3 : {256} i8  (char256)((w >> 8j) & 0xFF), j = 1, 2, 3
//   o8ctl : {256} i8  v_i8_ld_g(x8 @8) — the shipped-path control (expect 8s)
//   m0..m3: {256} i8  shuffle(o8c, 0x80|j) — the mint chain
//
// One work item. Not dispatched by any ggml op.

#include "sync_gaudi2.h"

void main(tensor x32, tensor x8,
          tensor o32, tensor o8c, tensor o8s1, tensor o8s2, tensor o8s3,
          tensor o8ctl, tensor m0, tensor m1, tensor m2, tensor m3,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word

    const int5 z  = {0, 0, 0, 0, 0};
    const int5 p8 = {8, 0, 0, 0, 0};

    // E0: one wide load off a 4-byte-element descriptor.
    const int64 w = v_i32_ld_g(gen_addr(z, x32));

    v_i32_st_tnsr(z, o32, w);

    // cast semantics on a non-uniform word: reinterpret vs numeric conversion
    const char256 wc = (char256) w;
    v_i8_st_tnsr(z, o8c, wc);
    v_i8_st_tnsr(z, o8s1, (char256) v_i32_and_b(v_i32_shr_b(w, 8),  0xFF));
    v_i8_st_tnsr(z, o8s2, (char256) v_i32_and_b(v_i32_shr_b(w, 16), 0xFF));
    v_i8_st_tnsr(z, o8s3, (char256) v_i32_and_b(v_i32_shr_b(w, 24), 0xFF));

    // shipped-path control: an i8-declared descriptor, byte 8
    v_i8_st_tnsr(z, o8ctl, v_i8_ld_g(gen_addr(p8, x8)));

    // E1: the mint chain — constant direction 0x80|j in every lane
    const uchar256 dir0 = (uchar256) 0x80;
    const uchar256 dir1 = (uchar256) 0x81;
    const uchar256 dir2 = (uchar256) 0x82;
    const uchar256 dir3 = (uchar256) 0x83;
    v_i8_st_tnsr(z, m0, v_i8_shuffle_b(wc, dir0, 0, (char256) 0));
    v_i8_st_tnsr(z, m1, v_i8_shuffle_b(wc, dir1, 0, (char256) 0));
    v_i8_st_tnsr(z, m2, v_i8_shuffle_b(wc, dir2, 0, (char256) 0));
    v_i8_st_tnsr(z, m3, v_i8_shuffle_b(wc, dir3, 0, (char256) 0));
}
