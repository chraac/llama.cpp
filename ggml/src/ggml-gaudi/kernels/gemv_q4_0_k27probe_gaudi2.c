// gemv_q4_0_k27probe_gaudi2.c -- K27 latency probes on the shipped Q4_0 decode
// kernel (zero point + index walk). Two builds:
//
//   -DUSE_SW_PD   the weight load carries SW_PD (prefetch disable) -- a
//                 diagnostic for whether the hardware prefetcher already covers
//                 our 4 KB j-to-j stride. Costs nothing; if time moves, it is.
//   -DPF_DIST=N   explicit prefetch(SW_L2) of the line N blocks (N*16 j) ahead,
//                 guarded so the tail blocks do not prefetch past the plane.
//                 One register-free Load-slot word + one address op per line.
//
// Selected with GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_pdpd / ggml_gemv_q4_0_pf4.
//
// ---------------------------------------------------------------------------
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
    sync_wait(mailbox, dep_idx);  // S11: deps ready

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

#ifdef PF_DIST
                const bool pf_ok = (b + (PF_DIST) < B);
#endif
                int256 ia = {0, 0, 0, 0};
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
// The high-nibble mask is only needed because `v_i8_shr_b` is arithmetic;
// `v_u8_shr_b` is logical, so the mask can go (MXFP4's decoder already does
// this). -DLOGICAL_SHR builds that form.
#ifdef LOGICAL_SHR
#define Q4_0_WLO(p)  v_i8_and_b(p, 0x0F)
#define Q4_0_WHI(p)  ((char256) v_u8_shr_b((uchar256) (p), 4))
#else
#define Q4_0_WLO(p)  v_i8_and_b(p, 0x0F)
#define Q4_0_WHI(p)  v_i8_and_b(v_i8_shr_b(p, 4), 0x0F)
#endif

// K27 probe switches, as helper macros: a preprocessor directive cannot live
// inside the backslash-continued Q4_0_J_STEP body.
#ifdef USE_SW_PD
#define Q4_0_WQ(p)  v_i8_ld_tnsr_b(p, w_q, SW_PD)   /* HW prefetcher off (diagnostic) */
#define Q4_0_PF(jj)                                 /* nothing */
#elif defined(PF_DIST)
#define Q4_0_WQ(p)  v_i8_ld_tnsr_b(p, w_q)
#define Q4_0_PF(jj)                                                         const int5 j_pf = {(m0 + (PF_DIST) * 16 + (jj)) * NP + row0, 0, 0, 0, 0};     prefetch(gen_addr(j_pf, w_q), SW_L2, pf_ok);
#else
#define Q4_0_WQ(p)  v_i8_ld_tnsr_b(p, w_q)
#define Q4_0_PF(jj)
#endif

#define Q4_0_J_STEP(jj)                                                       \
    {                                                                         \
        /* flat 1-D byte address: m*NP + row0, one byte per row */            \
        const int5   j_wp = {(m0 + (jj)) * NP + row0, 0, 0, 0, 0};            \
        Q4_0_PF(jj) \
        const char256 j_packed = Q4_0_WQ(j_wp); /* 256 rows at byte m0+jj */  \
        /* low nibble = element k0+jj, high nibble = element k0+jj+16.         \
           Mask AFTER the shift so an arithmetic shift is harmless. */        \
        const char256 j_wlo = Q4_0_WLO(j_packed);                             \
        const char256 j_whi = Q4_0_WHI(j_packed);                             \
        const char256 j_xl  = v_i8_ld_g(gen_addr(xi_lo, x_q)); /* q_x[k0+jj] */ \
        const char256 j_xh  = v_i8_ld_g(gen_addr(xi_hi, x_q)); /* q_x[k0+jj+16] */ \
        /* K21: walk the activation index instead of rebuilding it per j */      \
        xi_lo[0] += 1;                                                        \
        xi_hi[0] += 1;                                                        \
        ia = v_i8_mac_x2_zp_b(j_xl, j_wlo, j_xh, j_whi, -8, ia);                     \
    }
                Q4_0_J_STEP(0)  Q4_0_J_STEP(1)  Q4_0_J_STEP(2)  Q4_0_J_STEP(3)
                Q4_0_J_STEP(4)  Q4_0_J_STEP(5)  Q4_0_J_STEP(6)  Q4_0_J_STEP(7)
                Q4_0_J_STEP(8)  Q4_0_J_STEP(9)  Q4_0_J_STEP(10) Q4_0_J_STEP(11)
                Q4_0_J_STEP(12) Q4_0_J_STEP(13) Q4_0_J_STEP(14) Q4_0_J_STEP(15)
#undef Q4_0_J_STEP

                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);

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

    sync_publish(word);  // S11: announce this partition
}
