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
            // The accumulators as register pairs: rows 0..63 / 64..127 and
            // 128..191 / 192..255. h209: mul.f32 x2 / mac.f32 x2 (next block)
            // work on a pair, so the epilogue is 4 ops per block, not 8.
            float128 acc_lo; acc_lo.v1 = 0.0f; acc_lo.v2 = 0.0f;
            float128 acc_hi; acc_hi.v1 = 0.0f; acc_hi.v2 = 0.0f;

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

#if Q4_0_CHAIN2
                // h222 Item -1: two independent int256 chains, 8 j-steps each.
                // The shipped body is ONE 16-deep MAC dependency chain; h160
                // closed this split pre-card at 40 VRF / 10 496 B VLM, but the
                // epilogue has since lost 4 live float64 (h209) and 32 VPU ops
                // (h221). If it now fits, it buys 2-way ILP for one edit.
                int256 ia0 = {0, 0, 0, 0};
                int256 ia1 = {0, 0, 0, 0};
#else
                int256 ia = {0, 0, 0, 0};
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
#define Q4_0_J_STEP(jj, ACC)                                                  \
    {                                                                         \
        /* flat 1-D byte address: m*NP + row0, one byte per row */            \
        const int5   j_wp = {(m0 + (jj)) * NP + row0, 0, 0, 0, 0};            \
        const char256 j_packed = v_i8_ld_tnsr_b(j_wp, w_q); /* 256 rows at byte m0+jj */ \
        /* h221 (measured: 424.48 -> 416.81 us, -1.81 %, spot-check 0/8): one \
           `convert.u4 all_lanes target_type=uint8` splits the register into \
           all-low-nibbles (.v1) and all-high-nibbles (.v2) -- exactly this    \
           body's two planes, and layout-preserving (no repack change).        \
           Replaces and+shr+and: 3 VPU ops -> 1, 32 fewer per block, so the    \
           loop goes 98 -> 96 cycle-words and VPU 78 -> 45 (SPU now binds).*/  \
        const uchar512 j_u4 = v_convert_u4_to_u8_all_b((uchar256) j_packed, 0, (uchar512) {0}, 1, 0); \
        const char256 j_wlo = (char256) j_u4.v1;  /* element k0+jj     */     \
        const char256 j_whi = (char256) j_u4.v2;  /* element k0+jj+16  */     \
        const char256 j_xl  = v_i8_ld_g(gen_addr(xi_lo, x_q)); /* q_x[k0+jj] */ \
        const char256 j_xh  = v_i8_ld_g(gen_addr(xi_hi, x_q)); /* q_x[k0+jj+16] */ \
        /* K21: walk the activation index instead of rebuilding it per j */      \
        xi_lo[0] += 1;                                                        \
        xi_hi[0] += 1;                                                        \
        ACC = v_i8_mac_x2_zp_b(j_xl, j_wlo, j_xh, j_whi, -8, ACC);             \
    }
#if Q4_0_CHAIN2
                Q4_0_J_STEP(0, ia0)  Q4_0_J_STEP(1, ia1)  Q4_0_J_STEP(2, ia0)  Q4_0_J_STEP(3, ia1)
                Q4_0_J_STEP(4, ia0)  Q4_0_J_STEP(5, ia1)  Q4_0_J_STEP(6, ia0)  Q4_0_J_STEP(7, ia1)
                Q4_0_J_STEP(8, ia0)  Q4_0_J_STEP(9, ia1)  Q4_0_J_STEP(10, ia0) Q4_0_J_STEP(11, ia1)
                Q4_0_J_STEP(12, ia0) Q4_0_J_STEP(13, ia1) Q4_0_J_STEP(14, ia0) Q4_0_J_STEP(15, ia1)
#else
                Q4_0_J_STEP(0, ia)  Q4_0_J_STEP(1, ia)  Q4_0_J_STEP(2, ia)  Q4_0_J_STEP(3, ia)
                Q4_0_J_STEP(4, ia)  Q4_0_J_STEP(5, ia)  Q4_0_J_STEP(6, ia)  Q4_0_J_STEP(7, ia)
                Q4_0_J_STEP(8, ia)  Q4_0_J_STEP(9, ia)  Q4_0_J_STEP(10, ia) Q4_0_J_STEP(11, ia)
                Q4_0_J_STEP(12, ia) Q4_0_J_STEP(13, ia) Q4_0_J_STEP(14, ia) Q4_0_J_STEP(15, ia)
#endif
#undef Q4_0_J_STEP

#if Q4_0_CHAIN2
                int256 ias;
                ias.v1 = v_i32_add_b(ia0.v1, ia1.v1);
                ias.v2 = v_i32_add_b(ia0.v2, ia1.v2);
                ias.v3 = v_i32_add_b(ia0.v3, ia1.v3);
                ias.v4 = v_i32_add_b(ia0.v4, ia1.v4);
                const float256 bs = convert_int256_to_float256(ias, SW_LINEAR);
#else
                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);
#endif

                // row scale x activation scale, once per 32-element block.
                // h209 (measured: 431.36 -> 424.54 us, -1.58 %, spot-check
                // 0/8): the x2 forms take a scalar PAIR, one per 64-lane half,
                // so 2 mul.f32 x2 + 2 mac.f32 x2 replace 4 mul.f32 + 4
                // mac.f32 -- same arithmetic, no reassociation, no repack
                // movs. The loop goes 100 -> 98 cycle-words (VPU 81 -> 78).
                float128 bs_lo; bs_lo.v1 = bs.v1; bs_lo.v2 = bs.v2;
                float128 bs_hi; bs_hi.v1 = bs.v3; bs_hi.v2 = bs.v4;
                acc_lo = v_f32_mac_x2_b(v_f32_mul_x2_b(bs_lo, wl.v1, wl.v2), xs, xs, acc_lo);
                acc_hi = v_f32_mac_x2_b(v_f32_mul_x2_b(bs_hi, wh.v1, wh.v2), xs, xs, acc_hi);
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
            v_f32_st_tnsr(o0, output, acc_lo.v1);
            v_f32_st_tnsr(o1, output, acc_lo.v2);
            v_f32_st_tnsr(o2, output, acc_hi.v1);
            v_f32_st_tnsr(o3, output, acc_hi.v2);
        }
    }

}
