// gemv_q8_0_splitk_gaudi2.c — K22 probe: split-K for the quantized GEMV.
//
// The parallelism problem in one sentence: rows live in the 256 MAC lanes, so
// one work item covers 256 rows and a decode GEMV of N rows has only N/256
// items. At N=4096 that is 16 items for 12-24 TPCs, and the measured curve
// (h4-notes §23.1) shows the kernel runs at 311 GB/s there against 576 GB/s at
// 256 items -- it is item-starved, not load- or MAC-limited.
//
// Split-K is the standard answer for the same shape in CUDA/OCL/Vulkan (a small
// M over a large K), and it maps here as: work item = (row block, k slice), so
// the item count becomes (N/256) * SP_S. Each item accumulates its slice and
// writes a partial; a reduce sums the SP_S partials into the output. The weights
// are still streamed exactly once in total, so GB/s stays comparable.
//
//   x_q : {K, n}      int8 activation (as gemv_q8_0_lanes)
//   x_d : {K/32, n}   f32 activation block scales
//   w_q : {K, NP}     packed weights (same 4-way repack)
//   w_d : {NP, K/32}  fp16 weight block scales
//   out : {N, SP_S}   f32 PARTIALS: out[row, s] = sum over slice s's k range
//
// The partial plane is written, never reduced, by this kernel: the probe
// measures the kernel's own gain from the extra items, and the reduce is a
// separate (cheap) pass -- `N * SP_S` f32, e.g. 64 KB at N=4096/S=4.
//
// Index space: dim0 = (N/256) * SP_S, dim1 = n columns. Item i -> row block
// i / SP_S, slice i % SP_S, so a partition (which takes a contiguous dim0 range)
// works on one row block's slices together -- the same 256-row window read S
// times at different k, which is what keeps the scales and the repack shared.
//
// SP_S is a compile-time constant (one ELF per value), rung-only: not a ggml op.

#ifndef SPLITK_S
#define SPLITK_S 4
#endif

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);    // padded rows
    const int N  = get_dim_size(output, 0); // real rows
    const int B  = get_dim_size(w_d, 1);    // 32-element scale blocks

    for (int it = start[0]; it < end[0]; ++it)
    {
        const int rb   = it / SPLITK_S;
        const int s    = it % SPLITK_S;
        const int row0 = rb * 256;

        // this slice's 32-block range; B need not divide evenly, and every
        // boundary is a 32-block boundary so the per-block scales stay exact
        const int b0 = (s * B) / SPLITK_S;
        const int b1 = ((s + 1) * B) / SPLITK_S;

        for (int c = start[1]; c < end[1]; ++c)
        {
            float64 acc0 = 0.0f;
            float64 acc1 = 0.0f;
            float64 acc2 = 0.0f;
            float64 acc3 = 0.0f;

            for (int b = b0; b < b1; ++b)
            {
                const int k0 = b * 32;

                const int5 sd0 = {row0, b, 0, 0, 0};
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

                const int5    xb = {b, c, 0, 0, 0};
                const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));

                int256 ia = {0, 0, 0, 0};

                for (int j = 0; j < 16; ++j)
                {
                    const int  ka = k0 + 2 * j;
                    const int  kb = ka + 1;
                    const int5 xa = {ka, c, 0, 0, 0};
                    const int5 xc = {kb, c, 0, 0, 0};
                    const int5 wa = {ka * NP + row0, 0, 0, 0, 0};
                    const int5 wc = {kb * NP + row0, 0, 0, 0, 0};
                    const char256 xv0 = v_i8_ld_g(gen_addr(xa, x_q));
                    const char256 wv0 = v_i8_ld_tnsr_b(wa, w_q);
                    const char256 xv1 = v_i8_ld_g(gen_addr(xc, x_q));
                    const char256 wv1 = v_i8_ld_tnsr_b(wc, w_q);
                    ia = v_i8_mac_x2_b(xv0, wv0, xv1, wv1, ia);
                }

                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);
                acc0 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs, acc0);
                acc1 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs, acc1);
                acc2 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs, acc2);
                acc3 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs, acc3);
            }

            // partials at (row, s): the tensor is {N, SPLITK_S}, so the store
            // index carries the slice in dim1
            const int5 o0 = {row0, s, 0, 0, 0};
            const int5 o1 = {row0 + 64, s, 0, 0, 0};
            const int5 o2 = {row0 + 128, s, 0, 0, 0};
            const int5 o3 = {row0 + 192, s, 0, 0, 0};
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
