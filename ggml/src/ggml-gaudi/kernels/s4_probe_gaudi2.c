// s4_probe_gaudi2.c — the three primitives K28's split-4 kernel rests on, run
// in the simulator so the card is not the first place they are trusted:
//
//   1. read_lane_id_1b_b() returns the element index (0..255), not a
//      within-group id (the FA tile only ever used the 4-byte form).
//   2. v_i8_shuffle_b with direction 0x80|idx is an absolute 256-byte gather
//      for the i8 form (K18 pinned it for u8 in the MXFP4 decoder).
//   3. A direction built as 0x80|(lane_id>>6) gives each 64-lane group its own
//      source byte — the K28 per-group activation broadcast.
//
//   x   : {256} i8   the shuffle source (the "activation line")
//   dir : {256} u8   a host-supplied direction table (0x80|g per group)
//   o_def  : {256} i8  shuffle(x, dir)
//   o_lid  : {256} i8  lane_id
//   o_auto : {256} i8  shuffle(x, 0x80|(lane_id>>6))
//
// With x[i] = i, the expected o_def and o_auto are x[l>>6] = l>>6, and
// o_lid[l] = l.

#include "sync_gaudi2.h"

void main(tensor x, tensor dir, tensor o_def, tensor o_lid, tensor o_auto,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 z = {0, 0, 0, 0, 0};

    const char256  v     = v_i8_ld_tnsr_b(z, x);
    const uchar256 d     = v_u8_ld_tnsr_b(z, dir);
    const uchar256 lid   = read_lane_id_1b_b();
    const uchar256 dauto = v_u8_or_b(v_u8_shr_b(lid, 6), 0x80);

    v_i8_st_tnsr(z, o_def,  v_i8_shuffle_b(v, d, 0, (char256) 0));
    v_i8_st_tnsr(z, o_lid,  (char256) lid);
    v_i8_st_tnsr(z, o_auto, v_i8_shuffle_b(v, dauto, 0, (char256) 0));

}
