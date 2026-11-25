// gemv_q4_0_zp_gaudi2.c — the shipped Q4_0 lanes kernel with the zero point
// moved out of the unpack and into the MAC.
//
// The nibble unpack spends two `add.i8` per packed byte (32 per 32-element
// block) subtracting the Q4_0 zero point 8 from every weight. `v_i8_mac_x2_zp_b`
// does that in the MAC itself, so those 32 ops disappear and the loop's VPU
// slot drops 111 -> 81:
//
//   emitted words / 32-element block   138 -> 125   (tpcasm_slots.py)
//   VPU slot                           111 -> 81
//   Load slot                           96 -> 101   (Load becomes the binder)
//
// The repack is unchanged and the accumulator is still int32: the MAC computes
// (w + zp) * x in hardware, so the block sum is unchanged, max 32 * 8 * 63 =
// 16128.
//
// MEASURED on the card (gaudi-bringup x2_zp_probe, 2026-10-30): the zp operand
// applies to the SECOND operand of each pair — b/d, the weights — which is what
// this kernel needs, and the hidden operation is an ADD: passing zp=8 produced
// a*(b+8) (a=1,b=9 -> 17; a=9,b=1 -> 81; both pairs -> 34). The Q4_0 zero point
// is (w - 8), so this kernel passes **-8**. The x2 lane map is unchanged
// (one-hot a[0..3] -> lanes 0/64/128/192, the same 4*(L&63)+2*(L>>7)+((L>>6)&1)
// repack), so the existing weight repack needs no change.
//
// Selected with GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_zp.
//
// ---------------------------------------------------------------------------
// (shipped kernel's own notes follow)
//
// gemv_q4_0_lanes_gaudi2.c — GEMV, Q4_0 weights, integer dot (N2 / D1).
//
// dst[row, c] = sum_k x_q[k, c] * d_x[k/32, c] * (q_w[row,k] - 8) * d_w[row, k/32]
//
//   x_q : {K, n}        int8 quantized activation (symmetric, |q| <= 63)
//   x_d : {K/32, n}     f32 activation scale per 32-block, per column
//   w_q : {K/2, N}      packed qs bytes, N-FASTEST and row-INTERLEAVED
//   w_d : {N, K/32}     fp16 weight scale per (row, 32-block)
//   out : {N, n}        f32
//
// n is the batch/token axis (K16), index-space dim1: n = 1 is decode, n > 1
// prefill, and one launch covers every column. The weight planes are shared
// across columns; only the activation and output addresses move.
//
// Same machinery as the Q8_0 kernel: rows live in the 256 MAC lanes, K is the
// software loop, and the x2 MAC (`v_i8_mac_x2_b`) deinterleaves its operands
// four ways -- lane L takes position 4*(L&63) + 2*((L>>7)&1) + ((L>>6)&1)
// (measured, kernels/tests/x2_probe_test.cpp) -- so the host repack stores row r
// at that position and the accumulator comes out in natural row order. The
// single-operand `mac.i8` map (2L / 2(L-128)+1) is a different one: Q8_0, Q4_0
// and MXFP4 all use the x2 map now, so all three repacks share a formula.
// w_d is NOT interleaved.
//
// The one layout trap: ggml's block_q4_0 qs[j] carries element j in the LOW
// nibble and element j+16 in the HIGH nibble (dequantize_row_q4_0 order), so
// the two weights in one byte are 16 apart, NOT adjacent. The repack copies
// the byte verbatim, and here the low nibble therefore pairs with
// x_q[k0+j] while the high nibble pairs with x_q[k0+j+16] -- which is exactly
// the x2 form's two operand pairs: broadcast x[k0+j] against the unpacked low
// nibbles, then x[k0+j+16] against the high ones, at the same byte position.
//
// Accumulator: Q4_0 weights are in [-8, 7] and the activation quantizer emits
// 7-bit values, so the whole 32-element block chains in int32
// (32 * 8 * 63 = 16128, and the x2 form has no int16 lane to overflow).
// One `convert_int256_to_float256` per block, and 16 MACs instead of 32.
// The nibble unpack costs and/shift/and/sub per loaded byte; if it turns out
// to be shorter with a zero-point MAC, that is a perf follow-up, not a
// correctness one.
//
// Index space: dim0 = NP/256 row blocks, dim1 = n columns (the repack pads
// rows to 256). The real row count comes from the output descriptor and the
// tail store is predicated on it, so the last block never writes past the
// caller's buffer.

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);    // padded rows (repack multiple of 256)
    const int B  = get_dim_size(w_d, 1);    // dim1 = 32-element scale blocks

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * 256;


        for (int c = start[1]; c < end[1]; ++c)
        {
            float64 acc0 = 0.0f;  // rows row0 +   0 ..  63
            float64 acc1 = 0.0f;  // rows row0 +  64 .. 127
            float64 acc2 = 0.0f;  // rows row0 + 128 .. 191
            float64 acc3 = 0.0f;  // rows row0 + 192 .. 255

            for (int b = 0; b < B; ++b)
            {
                const int k0 = b * 32;
                const int m0 = b * 16;  // first packed byte of this 32-element block

                // per-row weight scale for this block (two 128-lane f16 loads)
                const int5 sd0 = {row0, b, 0, 0, 0};
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

                // fold this column's activation block scale in once
                const int5    xb = {b, c, 0, 0, 0};
                const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));

#if ABL_CHAINS == 4
                int256 ia0 = {0, 0, 0, 0};
                int256 ia1 = {0, 0, 0, 0};
                int256 ia2 = {0, 0, 0, 0};
                int256 ia3 = {0, 0, 0, 0};
#elif ABL_CHAINS == 2
                int256 ia0 = {0, 0, 0, 0};
                int256 ia1 = {0, 0, 0, 0};
#else
                int256 ia = {0, 0, 0, 0};
#endif
#if ABL_WTS
                const int5    pk_a = {m0 * NP + row0, 0, 0, 0, 0};
                const char256 s_pk = v_i8_ld_tnsr_b(pk_a, w_q);
#endif
#if ABL_ACT
                const int5    ab_a = {k0, c, 0, 0, 0};
                const char256 s_ab = v_i8_ld_g(gen_addr(ab_a, x_q));
#endif
                int5 xi_lo = {k0,      c, 0, 0, 0};
                int5 xi_hi = {k0 + 16, c, 0, 0, 0};

                // K2 (measured, h4-notes §25.1): the 16 j iterations are written
                // out instead of rolled. Rolled, tpc-clang overlaps nothing
                // across iterations — the emitted j loop is 20 words for 256 B
                // of payload, 7 of them pure nop latency fill. Fully unrolled
                // the same 16 iterations emit 140 words in total (8.75/j), the
                // block goes 348 -> 140 words, and the card measures 358.7 ->
                // 265.5 us at m=4096/n=1/k=14336 (1.35x), 69.1 -> 45.1 ms at
                // n=512 (1.53x). `#pragma unroll`/`#pragma unroll 16` only gets
                // tpc-clang to unroll by 8, which is both 126 words and *slower*
                // (270 us), so the explicit sequence is what ships. A source
                // rolling window (1Cat's `pending` registers, §24.1) on top of
                // this measured nothing extra: depth 1/2/4 = 265.5/265.7/268.4.
                // The loop body is a macro only to keep the 16 steps readable.
// 2026-11-11 ablation ladder on the zp body. ABL_WTS: the weight tensor load
// collapses to one per block (load-path class). ABL_ACT: the two activation
// broadcasts collapse to one per block (broadcast class). ABL_UNP: the nibble
// unpack becomes passthrough (the unpack class - the runtime price of K52's
// statically-bounded 16 %). ABL_MAC: the zp x2 MAC becomes a 1-product MAC +
// 2 ands (all operands live). All wrong arithmetic; NOSCHECK; perf-only.
#ifndef ABL_WTS
#define ABL_WTS 0
#endif
#ifndef ABL_ACT
#define ABL_ACT 0
#endif
#ifndef ABL_UNP
#define ABL_UNP 0
#endif
#ifndef ABL_MAC
#define ABL_MAC 0
#endif
// h160: accumulator-chain splits (the K2_NC pattern, ported to the zp body).
// ABL_CHAINS=2/4 interleave the 16 unrolled j steps across 2/4 int256
// accumulators and merge them with exact adds before the convert. Each chain
// covers <= 16 MACs of <= 32*8*63 = 4032 per lane, and int->f32 is exact to
// 2^24, so the merge is bit-identical to the single chain (same argument as
// gemv_q8_0_k2probe_gaudi2.c's K2_NC). This is a CORRECT body, unlike the
// ABL_WTS/ACT/UNP/MAC arms.
#ifndef ABL_CHAINS
#define ABL_CHAINS 1
#endif
#if ABL_CHAINS != 1 && ABL_CHAINS != 2 && ABL_CHAINS != 4
#error "ABL_CHAINS must be 1, 2 or 4"
#endif

#if ABL_WTS
#define ABL_WTS_LD s_pk
#else
#define ABL_WTS_LD v_i8_ld_tnsr_b(j_wp, w_q)
#endif
#if ABL_ACT
#define ABL_ACT_LD(a) s_ab
#else
#define ABL_ACT_LD(a) v_i8_ld_g(gen_addr(a, x_q))
#endif
#if ABL_UNP
#define ABL_UNP_LO(p) (p)
#define ABL_UNP_HI(p) (p)
#else
#define ABL_UNP_LO(p) v_i8_and_b((p), 0x0F)
#define ABL_UNP_HI(p) v_i8_and_b(v_i8_shr_b((p), 4), 0x0F)
#endif
#if ABL_MAC
#undef ABL_MAC  // h911: redefined per ablation region
#define ABL_MAC(xl, lo, xh, hi, acc) v_i8_mac_b(v_i8_and_b(xl, xh), v_i8_and_b(lo, hi), acc)
#else
#undef ABL_MAC  // h911: redefined per ablation region
#define ABL_MAC(xl, lo, xh, hi, acc) v_i8_mac_x2_zp_b(xl, lo, xh, hi, -8, acc)
#endif

#define Q4_0_J_STEP(jj, iac)                                                  \
    {                                                                         \
        /* flat 1-D byte address: m*NP + row0, one byte per row */            \
        const int5   j_wp __attribute__((unused)) = {(m0 + (jj)) * NP + row0, 0, 0, 0, 0};            \
        const char256 j_packed = ABL_WTS_LD; \
        const char256 j_wlo = ABL_UNP_LO(j_packed); \
        const char256 j_whi = ABL_UNP_HI(j_packed); \
        const char256 j_xl  = ABL_ACT_LD(xi_lo); \
        const char256 j_xh  = ABL_ACT_LD(xi_hi); \
        /* K21: walk the activation index instead of rebuilding it per j */      \
        xi_lo[0] += 1;                                                        \
        xi_hi[0] += 1;                                                        \
        iac = ABL_MAC(j_xl, j_wlo, j_xh, j_whi, iac);                         \
    }
#if ABL_CHAINS == 4
                Q4_0_J_STEP(0,  ia0) Q4_0_J_STEP(1,  ia1) Q4_0_J_STEP(2,  ia2) Q4_0_J_STEP(3,  ia3)
                Q4_0_J_STEP(4,  ia0) Q4_0_J_STEP(5,  ia1) Q4_0_J_STEP(6,  ia2) Q4_0_J_STEP(7,  ia3)
                Q4_0_J_STEP(8,  ia0) Q4_0_J_STEP(9,  ia1) Q4_0_J_STEP(10, ia2) Q4_0_J_STEP(11, ia3)
                Q4_0_J_STEP(12, ia0) Q4_0_J_STEP(13, ia1) Q4_0_J_STEP(14, ia2) Q4_0_J_STEP(15, ia3)
#elif ABL_CHAINS == 2
                Q4_0_J_STEP(0,  ia0) Q4_0_J_STEP(1,  ia1) Q4_0_J_STEP(2,  ia0) Q4_0_J_STEP(3,  ia1)
                Q4_0_J_STEP(4,  ia0) Q4_0_J_STEP(5,  ia1) Q4_0_J_STEP(6,  ia0) Q4_0_J_STEP(7,  ia1)
                Q4_0_J_STEP(8,  ia0) Q4_0_J_STEP(9,  ia1) Q4_0_J_STEP(10, ia0) Q4_0_J_STEP(11, ia1)
                Q4_0_J_STEP(12, ia0) Q4_0_J_STEP(13, ia1) Q4_0_J_STEP(14, ia0) Q4_0_J_STEP(15, ia1)
#else
                Q4_0_J_STEP(0,  ia)  Q4_0_J_STEP(1,  ia)  Q4_0_J_STEP(2,  ia)  Q4_0_J_STEP(3,  ia)
                Q4_0_J_STEP(4,  ia)  Q4_0_J_STEP(5,  ia)  Q4_0_J_STEP(6,  ia)  Q4_0_J_STEP(7,  ia)
                Q4_0_J_STEP(8,  ia)  Q4_0_J_STEP(9,  ia)  Q4_0_J_STEP(10, ia)  Q4_0_J_STEP(11, ia)
                Q4_0_J_STEP(12, ia)  Q4_0_J_STEP(13, ia)  Q4_0_J_STEP(14, ia)  Q4_0_J_STEP(15, ia)
#endif
#undef Q4_0_J_STEP

#if ABL_CHAINS == 4
                // exact 4-way merge (each chain <= 4 MACs of <= 32*8*63)
                const float256 c0 = convert_int256_to_float256(ia0, SW_LINEAR);
                const float256 c1 = convert_int256_to_float256(ia1, SW_LINEAR);
                const float256 c2 = convert_int256_to_float256(ia2, SW_LINEAR);
                const float256 c3 = convert_int256_to_float256(ia3, SW_LINEAR);
                const float256 bs = {
                    v_f32_add_b(v_f32_add_b(c0.v1, c1.v1), v_f32_add_b(c2.v1, c3.v1)),
                    v_f32_add_b(v_f32_add_b(c0.v2, c1.v2), v_f32_add_b(c2.v2, c3.v2)),
                    v_f32_add_b(v_f32_add_b(c0.v3, c1.v3), v_f32_add_b(c2.v3, c3.v3)),
                    v_f32_add_b(v_f32_add_b(c0.v4, c1.v4), v_f32_add_b(c2.v4, c3.v4)) };
#elif ABL_CHAINS == 2
                // exact 2-way merge (each chain <= 8 MACs of <= 32*8*63 =
                // 16128; int->f32 is exact to 2^24, so the add reproduces the
                // single-chain convert bit-for-bit)
                const float256 b0 = convert_int256_to_float256(ia0, SW_LINEAR);
                const float256 b1 = convert_int256_to_float256(ia1, SW_LINEAR);
                const float256 bs = { v_f32_add_b(b0.v1, b1.v1), v_f32_add_b(b0.v2, b1.v2),
                                      v_f32_add_b(b0.v3, b1.v3), v_f32_add_b(b0.v4, b1.v4) };
#else
                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);
#endif

                // row scale x activation scale, once per 32-element block
                acc0 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs, acc0);
                acc1 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs, acc1);
                acc2 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs, acc2);
                acc3 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs, acc3);
            }

            // Tail predicate: the repack pads rows to a 256 multiple, so the last
            // block can run past the real N. Whole 64-lane chunks while they fit,
            // a partial chunk on the tail — never past the buffer.
            const int5 o0 = {row0, c, 0, 0, 0};
            const int5 o1 = {row0 + 64, c, 0, 0, 0};
            const int5 o2 = {row0 + 128, c, 0, 0, 0};
            const int5 o3 = {row0 + 192, c, 0, 0, 0};

            // K20 (measured, gaudi-bringup pad_probe): the tensor unit *clips*
            // stores to the descriptor's dims[0], and the output descriptor
            // always carries the real N. So a full 64-lane store is safe in
            // every block -- the predicated partial stores this used to need
            // are gone, and so is the arithmetic that computed `left*`.
            v_f32_st_tnsr(o0, output, acc0);
            v_f32_st_tnsr(o1, output, acc1);
            v_f32_st_tnsr(o2, output, acc2);
            v_f32_st_tnsr(o3, output, acc3);
        }
    }

}
