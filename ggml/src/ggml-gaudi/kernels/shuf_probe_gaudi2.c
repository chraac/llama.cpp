// shuf_probe_gaudi2.c — pin the f32 SHUFFLE direction encoding.
//
//   x   : {64}  f32  the shuffled vector
//   dir : {256} u8   the direction operand (documented as: bits 0-4 source
//                    element, bit 5 source group, bit 6 reserved, bit 7
//                    shuffle-enable)
//   out : {64}  f32  out[l] = x[dir selects]
//
// The rope kernel needs a pair exchange (out[l] = x[l^1]) and the shipped
// documentation does not match the observed behaviour, so this probe runs the
// hardware's (or simulator's) own answer out as data. `tools/shuf_probe.py`
// prints the mapping for a set of direction tables.

#include "sync_gaudi2.h"

void main(tensor x, tensor dir, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready
    const float64  a = v_f32_ld_tnsr_b((int5) {0, 0, 0, 0, 0}, x);
    const uchar256 d = v_u8_ld_tnsr_b((int5) {0, 0, 0, 0, 0}, dir);
    const float64  r = v_f32_shuffle_b(a, d, 0, (float64) 0);

    v_f32_st_tnsr((int5) {0, 0, 0, 0, 0}, out, r);

    sync_publish(word);  // S11: announce this partition
}
