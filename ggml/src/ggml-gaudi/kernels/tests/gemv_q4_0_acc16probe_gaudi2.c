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

#ifndef ACC16_UQ
#define ACC16_UQ 16
#endif

// h208: the FAIR accumulator-width A/B. ACC16_ZP=1 folds the Q4_0 zero point
// into the int16 MAC (v_i8_mac_x2_zp_acc16_b, the same operand the shipped
// int32 zp body passes as -8) and keeps the nibbles raw, removing the
// 2 * add.i8 per j-step the h204 probe paid for explicit subs. Default 0
// keeps the h204 body byte-identical (the control). No u16: the zp shifts
// the weight operand from [-8,7] to [0,15], ~2x the product magnitude.
#ifndef ACC16_ZP
#define ACC16_ZP 0
#endif
// h208 ablation: 0 full, 1 mac-only, 2 skeleton (see the step helpers).
#ifndef ACC16_ABL
#define ACC16_ABL 0
#endif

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
            float64 acc0 __attribute__((unused)) = 0.0f;  // rows row0 +   0 ..  63
            float64 acc1 __attribute__((unused)) = 0.0f;  // rows row0 +  64 .. 127
            float64 acc2 __attribute__((unused)) = 0.0f;  // rows row0 + 128 .. 191
            float64 acc3 __attribute__((unused)) = 0.0f;  // rows row0 + 192 .. 255

            for (int b = 0; b < B; ++b)
            {
                const int k0 = b * 32;
                const int m0 = b * 16;  // first packed byte of this 32-element block

                // per-row weight scale for this block (two 128-lane f16 loads)
                const int5 sd0 = {row0, b, 0, 0, 0};
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};
                const float128 wl __attribute__((unused)) = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                const float128 wh __attribute__((unused)) = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

                // fold this column's activation block scale in once
                const int5    xb = {b, c, 0, 0, 0};
                const float64 xs __attribute__((unused)) = v_f32_ld_g(gen_addr(xb, x_d));

                short256 ia0 = {0, 0};
                short256 ia1 = {0, 0};
                char256  qacc __attribute__((unused)) = {0};  // h208 ABL=2 skeleton accumulator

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
                // h208: shared step helpers. A preprocessor directive cannot
                // live inside a backslash-continued macro, so each knob is a
                // small helper macro and Q4_0_J_STEP is defined once.
                // ACC16_ABL: 0 = full, 1 = mac-only (no widen/merge/scale),
                // 2 = skeleton (no MAC: a cheap char accumulate). 1/2 are
                // wrong-arithmetic timing arms by design; the driver sets
                // GAUDI_Q4X_NOSCHECK for them.
#if ACC16_ZP
#define ACC16_PREP(packed, lo, hi)                                             \
        const char256 lo = v_i8_and_b(packed, 0x0F);                           \
        const char256 hi = v_i8_and_b(v_i8_shr_b(packed, 4), 0x0F);
#define ACC16_MAC(xl, lo, xh, hi, acc) v_i8_mac_x2_zp_acc16_b(xl, lo, xh, hi, -8, acc)
#else
#define ACC16_PREP(packed, lo, hi)                                             \
        const char256 lo = v_i8_sub_b(v_i8_and_b(packed, 0x0F), 8);            \
        const char256 hi = v_i8_sub_b(v_i8_and_b(v_i8_shr_b(packed, 4), 0x0F), 8);
#define ACC16_MAC(xl, lo, xh, hi, acc) v_i8_mac_x2_acc16_b(xl, lo, xh, hi, acc)
#endif
#if ACC16_ABL == 2
#define ACC16_ACC(xl, lo, xh, hi, acc)                                         \
        ((void) (acc), (qacc = v_i8_add_b(qacc, v_i8_add_b(v_i8_add_b(lo, hi), v_i8_add_b(xl, xh)))))
#else
#define ACC16_ACC(xl, lo, xh, hi, acc) ((acc) = ACC16_MAC(xl, lo, xh, hi, acc))
#endif
#define Q4_0_J_STEP(jj, iac)                                                   \
    {                                                                         \
        /* flat 1-D byte address: m*NP + row0, one byte per row */            \
        const int5   j_wp = {(m0 + (jj)) * NP + row0, 0, 0, 0, 0};            \
        const char256 j_packed = v_i8_ld_tnsr_b(j_wp, w_q); /* 256 rows at byte m0+jj */ \
        ACC16_PREP(j_packed, j_wlo, j_whi)                                    \
        const char256 j_xl = v_i8_ld_g(gen_addr(xi_lo, x_q)); /* q_x[k0+jj] */ \
        const char256 j_xh = v_i8_ld_g(gen_addr(xi_hi, x_q)); /* q_x[k0+jj+16] */ \
        /* K21: walk the activation index instead of rebuilding it per j */      \
        xi_lo[0] += 1;                                                        \
        xi_hi[0] += 1;                                                        \
        ACC16_ACC(j_xl, j_wlo, j_xh, j_whi, iac);                             \
    }
                for (int jg = 0; jg < 16; jg += ACC16_UQ)
                {
                    Q4_0_J_STEP(jg + 0, ia0)
                    Q4_0_J_STEP(jg + 1, ia1)
#if ACC16_UQ >= 4
                    Q4_0_J_STEP(jg + 2, ia0)
                    Q4_0_J_STEP(jg + 3, ia1)
#endif
#if ACC16_UQ >= 8
                    Q4_0_J_STEP(jg + 4, ia0)
                    Q4_0_J_STEP(jg + 5, ia1)
                    Q4_0_J_STEP(jg + 6, ia0)
                    Q4_0_J_STEP(jg + 7, ia1)
#endif
#if ACC16_UQ >= 16
                    Q4_0_J_STEP(jg + 8, ia0)
                    Q4_0_J_STEP(jg + 9, ia1)
                    Q4_0_J_STEP(jg + 10, ia0)
                    Q4_0_J_STEP(jg + 11, ia1)
                    Q4_0_J_STEP(jg + 12, ia0)
                    Q4_0_J_STEP(jg + 13, ia1)
                    Q4_0_J_STEP(jg + 14, ia0)
                    Q4_0_J_STEP(jg + 15, ia1)
#endif
                }
#undef Q4_0_J_STEP

#if ACC16_ABL == 0
                // h204: the acc16 x2 MAC's accumulator lanes are already in
                // natural row order -- lane = 128*(p&1) + (p>>1) over the
                // operand byte p (h4-notes §11, measured on silicon) -- so the
                // WEIGHT REPACK carries the map and the two j-half
                // accumulators add lane-wise. The float256 quarters are rows
                // 0-63 / 64-127 / 128-191 / 192-255: merge as the identity.
                //
                // h223 CORRECTION (2026-11-13): this 2-way map did NOT
                // reproduce on the 512-row blk128 body. An emulator fit against
                // two card runs places logical row r at operand positions
                // 4r, 4r+1 (stride 4; a 256-position chunk covers 64 rows), the
                // int32 x2 family, and the 2-way form failed the spot-check
                // 7/8. This body's own repack is built for the 2-way map, so it
                // is evidence only for that plane. Before reusing this comment
                // for a new geometry, re-derive the map on the fixture.
                const float256 b0 = convert_short256_to_float256(ia0, SW_LINEAR);
                const float256 b1 = convert_short256_to_float256(ia1, SW_LINEAR);
                const float256 bs = { v_f32_add_b(b0.v1, b1.v1), v_f32_add_b(b0.v2, b1.v2),
                                      v_f32_add_b(b0.v3, b1.v3), v_f32_add_b(b0.v4, b1.v4) };

                // row scale x activation scale, once per 32-element block
                acc0 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs, acc0);
                acc1 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs, acc1);
                acc2 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs, acc2);
                acc3 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs, acc3);
#elif ACC16_ABL == 1
                // Timing-only: keep the MAC chains live on the last block (the
                // accumulators are block-local, so the stores must sit here).
                if (b == B - 1) {
                    const int5 oa = {row0, c, 0, 0, 0};
                    const int5 ob = {row0 + 128, c, 0, 0, 0};
                    v_i16_st_tnsr(oa, output, ia0.v1);
                    v_i16_st_tnsr(ob, output, ia0.v2);
                    v_i16_st_tnsr(oa, output, ia1.v1);
                    v_i16_st_tnsr(ob, output, ia1.v2);
                }
#elif ACC16_ABL == 2
                // Timing-only: keep the load/nibble skeleton live on the last block.
                if (b == B - 1) {
                    const int5 oa = {row0, c, 0, 0, 0};
                    const int5 ob = {row0 + 64, c, 0, 0, 0};
                    const int5 oc = {row0 + 128, c, 0, 0, 0};
                    const int5 od = {row0 + 192, c, 0, 0, 0};
                    v_i8_st_tnsr(oa, output, qacc);
                    v_i8_st_tnsr(ob, output, qacc);
                    v_i8_st_tnsr(oc, output, qacc);
                    v_i8_st_tnsr(od, output, qacc);
                }
#endif
            }

#if ACC16_ABL == 0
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
#endif
        }
    }

}
