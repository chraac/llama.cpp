// gemv_q4_0_blk128shuf_xp_fqd_gaudi2.c -- h1349 Item 1: the fused quantizer +
// GEMV probe body built with FQ_DUMP_PLANE, which writes pass 1's plane (the
// B x 1024 B it stored in the TPC's local memory) to a fourth input tensor.
//
// Its own ELF under its own name, so the default build of the fused body is
// untouched. A named probe, never selected by a shipped dispatch; the fixture's
// fqd arm loads it by name.
#define FQ_DUMP_PLANE 1
// The body is included from the tree: the kernel loop compiles a copy of this
// file only, so the path resolves through the -I the loop adds for this kernel
// (CMakeLists.txt, k_extra_flags). The object does not track the fused body's
// source as a dependency; rebuild the tree after changing it.
#include "kernels/gemv_q4_0_blk128shuf_xp_fq_gaudi2.c"
