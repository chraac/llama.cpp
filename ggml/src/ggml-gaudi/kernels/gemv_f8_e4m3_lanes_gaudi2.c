// gemv_f8_e4m3_lanes_gaudi2.c — h1404: GEMV decode kernel, FP8 E4M3 (Gaudi2
// fp8_143) weights, lanes over rows (N-fastest plane).
//
//   dst[row, c] = (sum_k decode_fp8_143(w[row, k]) * decode_fp8_143(x[k, c]))
//                 * ((w_scale[row] * row_mult[row]) * x_scale)
//
//   x_q      : {K, n} fp8_143 bytes, K contiguous per token (the h1403
//              activation plane layout)
//   w_q      : {NP, K} fp8_143 bytes, N-fastest in the fp8 MAC's 4-way
//              row-interleaved order: output row r is at byte k*NP + blk*256
//              + P(r), P(r) = 4*(r%64) + r/64, blk = r/256; NP = rows padded
//              to a 256 multiple. (Probe-measured: mac.f8_143 acc_fp32 result
//              field j, lane i is input lane 4*i+j; with the plane reordered,
//              field j is the contiguous 64-row chunk row0+64*j..+63 and the
//              four f32 scale/store loads below stay in natural row order.)
//   w_scale  : {N} or {1} f32  weight scale (per-output-channel or scalar)
//   row_mult : {N} f32         h1403 rule-A row factor (1.0 or 2.0)
//   x_scale  : {1} f32         activation scale (or 1.0 when none)
//   dst      : {N, n} f32      the ggml f32 MUL_MAT output
//
// Work item: ONE 256-row block (index-space dim0 = NP/256), looping every
// token of the block (dim1 = n). Per k the body issues one 256-lane fp8 load
// across the rows (`v_f8_ld_tnsr_b` at coordinate (row0, k) of the {NP, K}
// plane: 256 B = 256 weights), one global byte broadcast of the token's
// activation byte (`v_f8_ld_g`, 1 B replicated to all 256 lanes — the
// ld_probe-measured byte broadcast), and one fp8 MAC into an f32 accumulator
// (`v_f8_mac_acc32_b` -> mac.f8_143 acc_fp32 A0, V, V: 256 MACs, one f32
// partial per row). The 256 f32 accumulators live in one ARF register
// (A0 = [V0,V1,V2,V3], 4 VRF regs).
//
// K loop: unrolled by 8 into four accumulators (a0..a3, k % 4) so the fp8
// MAC chain is not serialized on one accumulator; the tail (< 8) runs in the
// 1-accumulator loop (k order preserved). The four accumulators are summed as
// ((a0 + a1) + (a2 + a3)) per 64-row quad after the loop. With fp8_143
// operands every product is exact in f32 (4-bit significands), so the result
// is a deterministic sum of exact products in this order; the sim twin and
// the card reference reproduce the same order bit-for-bit.
//
// Per-row scale: ((w_scale * row_mult) * x_scale) is loaded once per (item,
// token) — four 64-lane f32 weight-scale loads (or the scalar hold), four
// row_mult loads, one scalar x_scale — and applied once per row after the K
// loop, so the K loop carries no scale arithmetic.
//
// Weight-plane layout choice (h1404 Item 0): N-fastest (rows contiguous at
// fixed k). 256 rows share ONE activation byte per k, so the activation read
// traffic is K * ceil(N/256) bytes (0.35 MB for 17408x5120 at n=1) instead of
// N * K (89 MB) for a K-contiguous row body, and the fp32 dot needs no
// cross-lane reduction. The 256-byte vector load is the primitive the shipped
// Q4_0 lanes body uses (`v_i8_ld_tnsr_b` on flat bytes). Rows past N on the
// last block read the plane's pad rows (zero) and the stores are clipped by
// the output descriptor's dims[0] (K20).

#include "sync_gaudi2.h"

#define F8_GEMV_ROWS 256

// one k step: 256-row fp8 weight load + broadcast activation byte + fp8 MAC
#define F8_GEMV_KSTEP(j, acc)                                                                    \
    do                                                                                           \
    {                                                                                            \
        const minifloat256 jw = v_f8_ld_tnsr_b((int5) { row0, k + (j), 0, 0, 0 }, w_q);         \
        const minifloat256 jx = v_f8_ld_g(gen_addr((int5) { k + (j), c, 0, 0, 0 }, x_q));       \
        acc = v_f8_mac_acc32_b(jw, jx, acc, 0, 1, 0);                                            \
    } while (0)

void main(tensor x_q, tensor w_q, tensor w_scale, tensor row_mult, tensor x_scale, tensor output,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int K  = get_dim_size(x_q, 0);
    const int wd = get_dim_size(w_scale, 0);
    const bool wsc = (wd == 1);

    const int5    z  = { 0, 0, 0, 0, 0 };
    const float64 xs = v_f32_ld_g(gen_addr(z, x_scale));
    float64       ws0 = (float64) 0;
    if (wsc)
    {
        ws0 = v_f32_ld_g(gen_addr(z, w_scale));
    }

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * F8_GEMV_ROWS;

        for (int c = start[1]; c < end[1]; ++c)
        {
            float256 a0 = { 0 };
            float256 a1 = { 0 };
            float256 a2 = { 0 };
            float256 a3 = { 0 };

            int k = 0;
            for (; k + 7 < K; k += 8)
            {
                F8_GEMV_KSTEP(0, a0);
                F8_GEMV_KSTEP(1, a1);
                F8_GEMV_KSTEP(2, a2);
                F8_GEMV_KSTEP(3, a3);
                F8_GEMV_KSTEP(4, a0);
                F8_GEMV_KSTEP(5, a1);
                F8_GEMV_KSTEP(6, a2);
                F8_GEMV_KSTEP(7, a3);
            }
            for (; k < K; ++k)
            {
                F8_GEMV_KSTEP(0, a0);
            }

            const float64 p0 = v_f32_add_b(v_f32_add_b(a0.v1, a1.v1), v_f32_add_b(a2.v1, a3.v1));
            const float64 p1 = v_f32_add_b(v_f32_add_b(a0.v2, a1.v2), v_f32_add_b(a2.v2, a3.v2));
            const float64 p2 = v_f32_add_b(v_f32_add_b(a0.v3, a1.v3), v_f32_add_b(a2.v3, a3.v3));
            const float64 p3 = v_f32_add_b(v_f32_add_b(a0.v4, a1.v4), v_f32_add_b(a2.v4, a3.v4));

            float64 ws0_l, ws1_l, ws2_l, ws3_l;
            if (wsc)
            {
                // scalar weight scale: every lane uses ws0 (the epilogue's form)
                ws0_l = ws0;
                ws1_l = ws0;
                ws2_l = ws0;
                ws3_l = ws0;
            }
            else
            {
                ws0_l = v_f32_ld_tnsr_b((int5) { row0, 0, 0, 0, 0 }, w_scale);
                ws1_l = v_f32_ld_tnsr_b((int5) { row0 + 64, 0, 0, 0, 0 }, w_scale);
                ws2_l = v_f32_ld_tnsr_b((int5) { row0 + 128, 0, 0, 0, 0 }, w_scale);
                ws3_l = v_f32_ld_tnsr_b((int5) { row0 + 192, 0, 0, 0, 0 }, w_scale);
            }
            const float64 rm0 = v_f32_ld_tnsr_b((int5) { row0, 0, 0, 0, 0 }, row_mult);
            const float64 rm1 = v_f32_ld_tnsr_b((int5) { row0 + 64, 0, 0, 0, 0 }, row_mult);
            const float64 rm2 = v_f32_ld_tnsr_b((int5) { row0 + 128, 0, 0, 0, 0 }, row_mult);
            const float64 rm3 = v_f32_ld_tnsr_b((int5) { row0 + 192, 0, 0, 0, 0 }, row_mult);

            // hoisted per-row combined scale: (w_scale * row_mult) * x_scale
            const float64 s0 = v_f32_mul_b(v_f32_mul_b(ws0_l, rm0), xs);
            const float64 s1 = v_f32_mul_b(v_f32_mul_b(ws1_l, rm1), xs);
            const float64 s2 = v_f32_mul_b(v_f32_mul_b(ws2_l, rm2), xs);
            const float64 s3 = v_f32_mul_b(v_f32_mul_b(ws3_l, rm3), xs);

            v_f32_st_tnsr((int5) { row0, c, 0, 0, 0 }, output, v_f32_mul_b(p0, s0));
            v_f32_st_tnsr((int5) { row0 + 64, c, 0, 0, 0 }, output, v_f32_mul_b(p1, s1));
            v_f32_st_tnsr((int5) { row0 + 128, c, 0, 0, 0 }, output, v_f32_mul_b(p2, s2));
            v_f32_st_tnsr((int5) { row0 + 192, c, 0, 0, 0 }, output, v_f32_mul_b(p3, s3));
        }
    }
}
