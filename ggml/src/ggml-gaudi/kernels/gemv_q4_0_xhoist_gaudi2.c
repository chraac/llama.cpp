// gemv_q4_0_xhoist_gaudi2.c — K14 upper-bound probe on the *unrolled* kernel.
//
// The shipped kernel with the two per-j activation broadcasts hoisted out of the
// 16 j steps and reused for all of them. **Wrong arithmetic by design** — no
// pair of loads can cover 32 different k — so this is the ceiling for "remove
// the broadcast", not a candidate kernel (same construction as the Q8_0 K14
// falsifier, h4-notes §23.1).
//
// Why re-take it: K14 was falsified at 1.16x on the ROLLED loop, where the
// broadcasts were 2 of ~22 instructions. After K2 the q4_0 block is 140 emitted
// words with the Load slot at 79 % occupancy, i.e. the broadcasts are now a
// large share of the *binding* resource, so the verdict may have moved (§25).
//
// Selected with GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_xhoist.

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);    // padded rows (repack multiple of 256)
    const int N  = get_dim_size(output, 0); // real rows to write
    const int B  = get_dim_size(w_d, 1);    // dim1 = 32-element scale blocks

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * 256;

        // Remaining real rows in this block (constant over columns).
        const int left0 = N - row0;
        const int left1 = left0 - 64;
        const int left2 = left1 - 64;
        const int left3 = left2 - 64;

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

                int256 ia = {0, 0, 0, 0};

                // K14 upper bound: the j=0 broadcasts, reused 16 times
                const int5    xh_lo = {k0, c, 0, 0, 0};
                const int5    xh_hi = {k0 + 16, c, 0, 0, 0};
                const char256 xhoist_l = v_i8_ld_g(gen_addr(xh_lo, x_q));
                const char256 xhoist_h = v_i8_ld_g(gen_addr(xh_hi, x_q));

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
#define Q4_0_J_STEP(jj)                                                       \
    {                                                                         \
        /* flat 1-D byte address: m*NP + row0, one byte per row */            \
        const int5   j_wp = {(m0 + (jj)) * NP + row0, 0, 0, 0, 0};            \
        const char256 j_packed = v_i8_ld_tnsr_b(j_wp, w_q); /* 256 rows at byte m0+jj */ \
        /* low nibble = element k0+jj, high nibble = element k0+jj+16.         \
           Mask AFTER the shift so an arithmetic shift is harmless. */        \
        const char256 j_wlo = v_i8_sub_b(v_i8_and_b(j_packed, 0x0F), 8);      \
        const char256 j_whi = v_i8_sub_b(v_i8_and_b(v_i8_shr_b(j_packed, 4), 0x0F), 8); \
        const char256 j_xl  = xhoist_l;  /* hoisted: wrong by design */       \
        const char256 j_xh  = xhoist_h;                                       \
        ia = v_i8_mac_x2_b(j_xl, j_wlo, j_xh, j_whi, ia);                     \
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

            if (left0 >= 64)
            {
                v_f32_st_tnsr(o0, output, acc0);
            }
            else if (left0 > 0)
            {
                v_f32_st_tnsr_partial(o0, output, acc0, left0 - 1, 0);
            }
            if (left1 >= 64)
            {
                v_f32_st_tnsr(o1, output, acc1);
            }
            else if (left1 > 0)
            {
                v_f32_st_tnsr_partial(o1, output, acc1, left1 - 1, 0);
            }
            if (left2 >= 64)
            {
                v_f32_st_tnsr(o2, output, acc2);
            }
            else if (left2 > 0)
            {
                v_f32_st_tnsr_partial(o2, output, acc2, left2 - 1, 0);
            }
            if (left3 >= 64)
            {
                v_f32_st_tnsr(o3, output, acc3);
            }
            else if (left3 > 0)
            {
                v_f32_st_tnsr_partial(o3, output, acc3, left3 - 1, 0);
            }
        }
    }

    sync_publish(word);  // S11: announce this partition
}
