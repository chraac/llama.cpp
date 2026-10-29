// gemv_q8_0_k14probe_gaudi2.c — the K14 falsifier: is the Q8 GEMV load-bound
// or MAC-chain-bound?
//
// The T6/T7 probes (h4-notes §23) put our GEMV kernels at ~215M iterations/s,
// which is the same rate the two-load TRIAD shape runs at, and concluded that
// the per-k activation broadcast is half the load pipe. That conclusion has a
// rival explanation the probes cannot separate: the x2 MAC accumulates into ONE
// int256, so the 16 MACs of a 32-element block form a serial dependency chain --
// the loop may be running at MAC *latency*, exactly like the first T6 draft
// (43 GB/s) ran at load latency.
//
// This kernel is the shipped gemv_q8_0_lanes with one change per build, driven
// by `gaudi-bringup q8_perf` (GAUDI_Q8_KERNEL):
//
//   -DK14_XHOIST   the two activation broadcasts are hoisted out of the j loop
//                  and reused for all 16 j (WRONG ARITHMETIC -- there is no way
//                  to broadcast x[k] for 32 different k from two loads; this is
//                  the *upper bound* for removing the broadcast, i.e. what K14
//                  could be worth at best)
//   -DK14_SPLIT    two independent int256 accumulators, j parity alternating,
//                  summed with v_i32_add_b before the widen (CORRECT arithmetic;
//                  halves the MAC dependency chain)
//
// Both set      -> the combination, i.e. "neither loads nor chain".
// Neither set   -> the shipped loop, for a same-binary baseline.
//
// Not a ggml op: never dispatched, never in the glue, rung-only.

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);
    const int N  = get_dim_size(output, 0);
    const int B  = get_dim_size(w_d, 1);

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * 256;

        for (int c = start[1]; c < end[1]; ++c)
        {
            float64 acc0 = 0.0f;
            float64 acc1 = 0.0f;
            float64 acc2 = 0.0f;
            float64 acc3 = 0.0f;

            for (int b = 0; b < B; ++b)
            {
                const int k0 = b * 32;

                const int5 sd0 = {row0, b, 0, 0, 0};
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

                const int5    xb = {b, c, 0, 0, 0};
                const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));

#if defined(K14_SPLIT)
                int256 ia0 = {0, 0, 0, 0};
                int256 ia1 = {0, 0, 0, 0};
#else
                int256 ia = {0, 0, 0, 0};
#endif

#if defined(K14_XHOIST)
                // perf-only: one broadcast per block instead of two per j
                const char256 xh0 = v_i8_ld_g(gen_addr((int5) {k0, c, 0, 0, 0}, x_q));
                const char256 xh1 = v_i8_ld_g(gen_addr((int5) {k0 + 1, c, 0, 0, 0}, x_q));
#endif

                for (int j = 0; j < 16; ++j)
                {
                    const int  ka = k0 + 2 * j;
                    const int  kb = ka + 1;
                    const int5 wa = {ka * NP + row0, 0, 0, 0, 0};
                    const int5 wc = {kb * NP + row0, 0, 0, 0, 0};
#if defined(K14_XHOIST)
                    const char256 xv0 = xh0;
                    const char256 xv1 = xh1;
#else
                    const int5    xa  = {ka, c, 0, 0, 0};
                    const int5    xc  = {kb, c, 0, 0, 0};
                    const char256 xv0 = v_i8_ld_g(gen_addr(xa, x_q));
                    const char256 xv1 = v_i8_ld_g(gen_addr(xc, x_q));
#endif
                    const char256 wv0 = v_i8_ld_tnsr_b(wa, w_q);
                    const char256 wv1 = v_i8_ld_tnsr_b(wc, w_q);
#if defined(K14_SPLIT)
                    if (j & 1)
                    {
                        ia1 = v_i8_mac_x2_b(xv0, wv0, xv1, wv1, ia1);
                    }
                    else
                    {
                        ia0 = v_i8_mac_x2_b(xv0, wv0, xv1, wv1, ia0);
                    }
#else
                    ia = v_i8_mac_x2_b(xv0, wv0, xv1, wv1, ia);
#endif
                }

#if defined(K14_SPLIT)
                // int256 is 4 x 64-lane vectors, and v_i32_add_b takes one of
                // those, so the halves are summed per chunk
                int256 ias;
                ias.v1 = v_i32_add_b(ia0.v1, ia1.v1);
                ias.v2 = v_i32_add_b(ia0.v2, ia1.v2);
                ias.v3 = v_i32_add_b(ia0.v3, ia1.v3);
                ias.v4 = v_i32_add_b(ia0.v4, ia1.v4);
                const float256 bs = convert_int256_to_float256(ias, SW_LINEAR);
#else
                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);
#endif
                acc0 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs, acc0);
                acc1 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs, acc1);
                acc2 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs, acc2);
                acc3 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs, acc3);
            }

            const int5 o0 = {row0, c, 0, 0, 0};
            const int5 o1 = {row0 + 64, c, 0, 0, 0};
            const int5 o2 = {row0 + 128, c, 0, 0, 0};
            const int5 o3 = {row0 + 192, c, 0, 0, 0};
            if (row0 + 64 <= N)
            {
                v_f32_st_tnsr(o0, output, acc0);
            }
            if (row0 + 128 <= N)
            {
                v_f32_st_tnsr(o1, output, acc1);
            }
            if (row0 + 192 <= N)
            {
                v_f32_st_tnsr(o2, output, acc2);
            }
            if (row0 + 256 <= N)
            {
                v_f32_st_tnsr(o3, output, acc3);
            }
        }
    }
}
