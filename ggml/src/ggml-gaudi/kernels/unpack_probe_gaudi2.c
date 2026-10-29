// unpack_probe_gaudi2.c — pin what `SW_UNPACK | SW_UNPCK_4_TO_8` actually does
// on a load (K17).
//
//   in  : {512} int8   packed nibble bytes, staged by the test
//   out : {256} int8   the raw bytes the load produced
//
// K17 is the payload-per-instruction diet for the 4-bit kernels: today the
// Q4_0/MXFP4 GEMV unpacks a 256-row weight window in software with five vector
// ops per load (`and`, `sub`, and again through `shr`), and the dtype
// experiments (2026-10-29) showed the loop is bound by instructions per weight
// *element*, not bytes -- Q4_0 and Q8_0 run at the same t/s. So the unpack is
// the lever.
//
// `tpc-clang 2.7.33` does accept the switch (probed by compiling one load with
// each spelling: SW_UNPACK and SW_UNPCK_4_TO_8 exist, SW_UNPCK does not), but
// the headers declare nothing, so the *semantics* have to be measured before
// any kernel or repack is written against them. Two things are unknown and both
// decide whether this is a drop-in or a layout rewrite:
//
//   1. where the two nibbles of a source byte land (interleaved lo,hi per byte,
//      or the low half then the high half), and
//   2. how many source bytes a 256-lane result consumes (2 bytes per input byte
//      implies 128 -- i.e. 128 rows per load instead of today's 256).
//
// The test stages lo = p & 0xF and hi = 15 - (p & 0xF) so those two cases are
// distinguishable from the output alone. This kernel is a probe, not an op.

#include "sync_gaudi2.h"

void main(tensor in, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 z = {0, 0, 0, 0, 0};

#if defined(UNPACK_CTRL)
    const char256 v = v_i8_ld_tnsr_b(z, in);  // control: no unpack switch
#else
    const char256 v = v_i8_ld_tnsr_b(z, in, SW_UNPACK | SW_UNPCK_4_TO_8);
#endif

    v_i8_st_tnsr(z, out, v);

    sync_publish(word);  // S11: announce this partition
}
