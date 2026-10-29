// gemv_q4_0_k2probe_gaudi2.c — K2 (software pipelining) probe for the Q4_0
// lanes kernel.
//
// Same operands, same index space, same arithmetic as `gemv_q4_0_lanes`; the
// only change is the j loop's shape. The shipped loop loads its three operands
// and consumes them in the same iteration, so tpc-clang has nothing to
// interleave and fills the load->MAC distance with nops: 20 emitted words for
// 256 B of payload, 7 of them pure nop, and the loop costs 1.55-1.75x per
// emitted word compared with the two loops we know sit at the pipe
// (h4-oracle-notes §25). 1Cat's production recipe (§24.1) is the fix: keep the
// next K2_PIPE iterations' loads in registers and issue them *before* the
// current iteration's unpack/MAC, i.e. the schedule is written in source
// because tpc-clang will not build it.
//
// The j loop is fully unrolled (16 iterations) so the rolling window is
// expressed with constant slot indices and the tail needs no predicate: loads
// j+1..j+K2_PIPE are simply not issued for the last K2_PIPE steps.
//
// Results are bit-identical to the shipped kernel: the int32 accumulator sees
// the same 16 products per lane, and the only reordering is across independent
// loads (int32 addition is exact, so even a permuted MAC order would agree).
//
// Not dispatched by default. GGML_GAUDI_Q4_KERNEL selects a variant for A/B
// through the real path; the loader maps `ggml_<name>` to `kernels/<name>_gaudi2.o`,
// so ggml_gemv_q4_0_k2_pipe4 -> gemv_q4_0_k2_pipe4_gaudi2.o.
//
// K2_PIPE = 1 is the control: same fully unrolled loop, no prefetch (isolates
// "unrolled" from "pipelined").
//
// Index space: dim0 = NP/256 row blocks, dim1 = n columns. The repack pads rows
// to 256 and the tail store is predicated on the real row count.

#include "sync_gaudi2.h"

#ifndef K2_PIPE
#define K2_PIPE 4
#endif

#if K2_PIPE != 0 && K2_PIPE != 1 && K2_PIPE != 2 && K2_PIPE != 4
#error "K2_PIPE must be 0 (pragma-hint form), 1, 2 or 4"
#endif

// Issue iteration jj's three loads into the named window slots.
#define K2_LOAD(na, nb, nc, jj)                                             \
    {                                                                        \
        const int5 k2_w = {(m0 + (jj)) * NP + row0, 0, 0, 0, 0};             \
        na = v_i8_ld_tnsr_b(k2_w, w_q);                                      \
        const int5 k2_a = {k0 + (jj), c, 0, 0, 0};                           \
        nb = v_i8_ld_g(gen_addr(k2_a, x_q));                                 \
        const int5 k2_b = {k0 + (jj) + 16, c, 0, 0, 0};                      \
        nc = v_i8_ld_g(gen_addr(k2_b, x_q));                                 \
    }

// Unpack one window slot and fold it into the int32 accumulator. Identical
// expression order to the shipped kernel: low nibble pairs with x[k0+j], high
// nibble with x[k0+j+16] (ggml's block_q4_0 layout).
#define K2_MAC(na, nb, nc)                                                  \
    ia = v_i8_mac_x2_b(nb,                                                   \
                       v_i8_sub_b(v_i8_and_b(na, 0x0F), 8),                  \
                       nc,                                                   \
                       v_i8_sub_b(v_i8_and_b(v_i8_shr_b(na, 4), 0x0F), 8),   \
                       ia);

#define K2_STEP(s, jn) K2_MAC(pw##s, xl##s, xh##s) K2_LOAD(pw##s, xl##s, xh##s, jn)
#define K2_DRAIN(s) K2_MAC(pw##s, xl##s, xh##s)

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

        const int left0 = N - row0;
        const int left1 = left0 - 64;
        const int left2 = left1 - 64;
        const int left3 = left2 - 64;

        for (int c = start[1]; c < end[1]; ++c)
        {
            float64 acc0 = 0.0f;
            float64 acc1 = 0.0f;
            float64 acc2 = 0.0f;
            float64 acc3 = 0.0f;

            for (int b = 0; b < B; ++b)
            {
                const int k0 = b * 32;
                const int m0 = b * 16;

                const int5 sd0 = {row0, b, 0, 0, 0};
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

                const int5    xb = {b, c, 0, 0, 0};
                const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));

                int256 ia = {0, 0, 0, 0};

#if K2_PIPE == 0
                // K2_PIPE=0: the shipped loop verbatim plus a full-unroll hint.
                // Decides whether the win needs the hand-written form at all.
                // A bare `#pragma unroll` makes tpc-clang pick 8; the count is
                // explicit so the emitted shape is reproducible.
#pragma unroll 16
                for (int j = 0; j < 16; ++j)
                {
                    const int5   wp = {(m0 + j) * NP + row0, 0, 0, 0, 0};
                    const char256 packed = v_i8_ld_tnsr_b(wp, w_q);

                    const char256 wlo = v_i8_sub_b(v_i8_and_b(packed, 0x0F), 8);
                    const char256 whi = v_i8_sub_b(v_i8_and_b(v_i8_shr_b(packed, 4), 0x0F), 8);

                    const int5 xlo = {k0 + j, c, 0, 0, 0};
                    const int5 xhi = {k0 + j + 16, c, 0, 0, 0};
                    const char256 xl = v_i8_ld_g(gen_addr(xlo, x_q));
                    const char256 xh = v_i8_ld_g(gen_addr(xhi, x_q));

                    ia = v_i8_mac_x2_b(xl, wlo, xh, whi, ia);
                }
#else
                // rolling window: K2_PIPE slots, one iteration each.
                // Step j consumes slot (j % K2_PIPE) and, while j+K2_PIPE < 16,
                // immediately refills that slot with iteration j+K2_PIPE's
                // loads -- the load is issued before the unpack/MAC that would
                // otherwise wait on it. The last K2_PIPE steps drain.
                char256 pw0, xl0, xh0;
                K2_LOAD(pw0, xl0, xh0, 0);
#if K2_PIPE == 1
                K2_STEP(0, 1)  K2_STEP(0, 2)  K2_STEP(0, 3)  K2_STEP(0, 4)
                K2_STEP(0, 5)  K2_STEP(0, 6)  K2_STEP(0, 7)  K2_STEP(0, 8)
                K2_STEP(0, 9)  K2_STEP(0, 10) K2_STEP(0, 11) K2_STEP(0, 12)
                K2_STEP(0, 13) K2_STEP(0, 14) K2_STEP(0, 15)
                K2_DRAIN(0)
#elif K2_PIPE == 2
                char256 pw1, xl1, xh1;
                K2_LOAD(pw1, xl1, xh1, 1);
                K2_STEP(0, 2)  K2_STEP(1, 3)  K2_STEP(0, 4)  K2_STEP(1, 5)
                K2_STEP(0, 6)  K2_STEP(1, 7)  K2_STEP(0, 8)  K2_STEP(1, 9)
                K2_STEP(0, 10) K2_STEP(1, 11) K2_STEP(0, 12) K2_STEP(1, 13)
                K2_STEP(0, 14) K2_STEP(1, 15)
                K2_DRAIN(0)
                K2_DRAIN(1)
#else
                char256 pw1, xl1, xh1;
                char256 pw2, xl2, xh2;
                char256 pw3, xl3, xh3;
                K2_LOAD(pw1, xl1, xh1, 1);
                K2_LOAD(pw2, xl2, xh2, 2);
                K2_LOAD(pw3, xl3, xh3, 3);
                K2_STEP(0, 4)  K2_STEP(1, 5)  K2_STEP(2, 6)  K2_STEP(3, 7)
                K2_STEP(0, 8)  K2_STEP(1, 9)  K2_STEP(2, 10) K2_STEP(3, 11)
                K2_STEP(0, 12) K2_STEP(1, 13) K2_STEP(2, 14) K2_STEP(3, 15)
                K2_DRAIN(0)
                K2_DRAIN(1)
                K2_DRAIN(2)
                K2_DRAIN(3)
#endif
#endif  // K2_PIPE == 0

                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);

                acc0 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs, acc0);
                acc1 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs, acc1);
                acc2 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs, acc2);
                acc3 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs, acc3);
            }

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
