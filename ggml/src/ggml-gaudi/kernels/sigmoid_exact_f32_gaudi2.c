// sigmoid_exact_f32_gaudi2.c — h1440: bit-exact f32 sigmoid, one elementwise
// pass, 64 lanes per item.
//
//   in  : {N} f32 (flattened)
//   out : {N} f32
//
// y = 1.f / (1.f + expf(-x)) bit-identical to ggml-cpu unary-ops.cpp
// op_sigmoid with glibc 2.39 x86-64 expf (the AVX2+FMA IFUNC variant: the
// Arm optimized-routines table algorithm replayed in triple-f32 arithmetic).
// The body lives in sigmoid_exact.h as ggml_sigmoid_exact_bits_f32(), lane-wise
// and branch-free, returning the u32 bit pattern so other kernel bodies (h1441)
// can include it directly.
//
// Index space: dim0 = ceil(N / 64) instances, one float64 (64-lane) vector
// each — add_f32's geometry and unary_f32_gaudi2.c's loop.
//
// Build note (h1440 Item 1): compile with -mllvm -enable-misched=false (the
// same per-kernel-flag mechanism gdn_block_f32 uses). At plain -O2
// tpc-clang 2.7.33's machine scheduler inflates the live range of the
// materialised constants and spills 768 B VLM (3 slots, 40 VRF); with
// -enable-misched=false the same source is 36 VRF / 0 VLM spill / 0 SLM,
// 0 VLM instructions (the exact-bit-pattern result adds a few ops: .text
// 0xc3e0 = 50,144 B).
//
// Exact-store note: the TPC f32 vector unit flushes subnormal arithmetic
// results to zero and canonicalises NaN results, while its load/store pipes
// are bit-preserving. The body therefore computes the exact f32 bit pattern
// (ggml_sigmoid_exact_bits_f32; subnormal results are assembled as their
// integer mantissa, NaN as quiet(-x)) and stores it with v_u32_st_tnsr. No
// launcher or descriptor change is needed: a TPC tensor descriptor carries
// only the 4-byte element size, so the same flat descriptor serves the u32
// store.

#include "sync_gaudi2.h"
#include "sigmoid_exact.h"

void main(tensor in, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    for (int i = start[0] * 64; i < end[0] * 64; i += 64)
    {
        const int5 c = {i, 0, 0, 0, 0};
        const float64 x = v_f32_ld_tnsr_b(c, in);
        v_u32_st_tnsr(c, out, ggml_sigmoid_exact_bits_f32(x));
    }
}
