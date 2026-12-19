// mme_epilogue_probe.h -- h1402 Item 2: test-only TPC epilogue probe body.
//
// Shared source for the kernels/tests/mme_epilogue_*_gaudi2.c probe ELFs.
// It measures the per-output-channel scale epilogue on the MME's C layout:
//
//   src : C {N, M}   N = output channels (dim0, contiguous), M = tokens
//                    (element (n, m) at byte (m*N + n) * bpe, the exact layout
//                    desc_cast_f16_to_f32_strip reads from the MME C plane)
//   dst : f32 {N, M} same layout (the ggml f32 MUL_MAT output [N, M])
//
// One 128-channel block (two 64-lane f32 vectors) per work item, index space
// {N/128, M}; N must be a multiple of 128.
//
// Compile-time selects (set by the wrapper .c file):
//   MME_EPI_SRC   0 = C bf16 (2 B), 1 = C f32 (4 B)
//   MME_EPI_SCALE 0 = plain widen, C -> f32 dst
//                 1 = dst[n,m] = (C[n,m] * w_scale[n]) * x_scale
//                     with per-output-channel w_scale [N] f32 and scalar
//                     x_scale (a {1} f32 tensor)
//                 2 = dst[n,m] = (C[n,m] * w_scale) * x_scale with scalar
//                     w_scale and scalar x_scale
//
// The multiply order is (C * w_scale) * x_scale; the host reference in the
// sim twin and the card rung reproduces it bit-for-bit. Probe ELF only:
// loaded by name from the widen_scale_probe rung; no glue blob, no dispatch.

#include "sync_gaudi2.h"

#if MME_EPI_SCALE == 0
void main(tensor src, tensor dst, tensor mailbox, tensor dep_idx, tensor word)
#else
void main(tensor src, tensor w_scale, tensor x_scale, tensor dst,
          tensor mailbox, tensor dep_idx, tensor word)
#endif
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

#if MME_EPI_SCALE == 2
    // scalar w_scale and scalar x_scale, replicated across the lanes (LD_G)
    const int5    z  = {0, 0, 0, 0, 0};
    const float64 ws = v_f32_ld_g(gen_addr(z, w_scale));
    const float64 xs = v_f32_ld_g(gen_addr(z, x_scale));
#elif MME_EPI_SCALE == 1
    // scalar x_scale, replicated across the lanes (LD_G)
    const int5    z  = {0, 0, 0, 0, 0};
    const float64 xs = v_f32_ld_g(gen_addr(z, x_scale));
#endif

    for (int m = start[1]; m < end[1]; ++m)
    {
        for (int b = start[0]; b < end[0]; ++b)
        {
            const int n0 = b * 128;
            float64   lo = 0.0f;
            float64   hi = 0.0f;
#if MME_EPI_SRC == 0
            {
                // 128-lane bf16 load -> two linear 64-lane f32 halves (v1, v2)
                const float128 v = convert_bfloat128_to_float128(
                    v_bf16_ld_tnsr_b((int5) {n0, m, 0, 0, 0}, src), SW_LINEAR);
                lo = v.v1;
                hi = v.v2;
            }
#else
            {
                lo = v_f32_ld_tnsr_b((int5) {n0, m, 0, 0, 0}, src);
                hi = v_f32_ld_tnsr_b((int5) {n0 + 64, m, 0, 0, 0}, src);
            }
#endif
#if MME_EPI_SCALE == 1
            {
                // per-output-channel scale: w_scale[n] for the two 64-lane halves
                const float64 ws1 = v_f32_ld_tnsr_b((int5) {n0, 0, 0, 0, 0}, w_scale);
                const float64 ws2 = v_f32_ld_tnsr_b((int5) {n0 + 64, 0, 0, 0, 0}, w_scale);
                lo = v_f32_mul_b(v_f32_mul_b(lo, ws1), xs);
                hi = v_f32_mul_b(v_f32_mul_b(hi, ws2), xs);
            }
#elif MME_EPI_SCALE == 2
            {
                lo = v_f32_mul_b(v_f32_mul_b(lo, ws), xs);
                hi = v_f32_mul_b(v_f32_mul_b(hi, ws), xs);
            }
#endif
            v_f32_st_tnsr((int5) {n0, m, 0, 0, 0}, dst, lo);
            v_f32_st_tnsr((int5) {n0 + 64, m, 0, 0, 0}, dst, hi);
        }
    }
}
