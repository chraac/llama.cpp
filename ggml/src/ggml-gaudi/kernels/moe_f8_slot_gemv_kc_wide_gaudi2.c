// moe_f8_slot_gemv_kc_wide_gaudi2.c — h1455: wider work item for the fused
// device-routed MoE FP8 decode GEMV (h1450 route C, K-contiguous MME expert
// plane). Same ABI, tensor layouts and arithmetic order as
// moe_f8_slot_gemv_kc_gaudi2.c.
//
// Differences from the baseline body (moe_f8_slot_gemv_kc_gaudi2.c):
//   * one work item owns WIDE_ROWS consecutive output rows of ONE routing
//     slot (rows row0 .. row0 + WIDE_ROWS - 1) instead of a single row;
//     index space dim0 = n_used * ceil(N / WIDE_ROWS), item it -> slot =
//     it / ngroups, row0 = (it % ngroups) * WIDE_ROWS;
//   * the K loop issues WIDE_KUNROLL chunks for every row plus the shared
//     activation chunks before the fp8 MACs, so WIDE_KUNROLL * WIDE_ROWS
//     weight loads (and WIDE_KUNROLL activation loads, shared across the
//     rows) are in flight per iteration instead of two loads per chunk;
//   * the activation chunk is read once per WIDE_ROWS rows instead of once
//     per row; ids is read once per item.
//
// Arithmetic is bit-identical to the baseline for every (row, slot) output:
// each row keeps ONE 256-lane accumulator and applies the chunks in the same
// increasing k order (main loop in WIDE_KUNROLL-chunk groups, then the
// remaining chunks one at a time); the 4x64 fields are combined
// ((v1+v2)+(v3+v4)) and reduced with one v_f32_reduce_add; the scale is
// ((w_scale * row_mult) * x_scale) and one p * s multiply per row.
//
// Skipped slots (e < 0 or e >= n_as) write +0.0 to every valid row of the
// item, exactly like the baseline writes +0.0 to each row.
//
// Row tails (N not a multiple of WIDE_ROWS): the last group of a slot takes
// the per-row tail path, which runs the baseline single-row body. At the real
// decode shapes N is a multiple of WIDE_ROWS, so only the wide path runs.

#if defined(GAUDI_H1441_HOST_TWIN)
#include "../tests/h1441-host-twin-shim.h"
#else
#include "sync_gaudi2.h"
#endif

#define F8_SLOT_KC_CHUNK 256
#define WIDE_ROWS 4
#define WIDE_KUNROLL 2

// One row's epilogue: combine the four 64-lane accumulator fields, reduce,
// apply ((w_scale * row_mult) * x_scale), store one f32 into dst[row, slot].
#define WIDE_EPILOGUE(ROW, ACC)                                                                  \
    do                                                                                           \
    {                                                                                            \
        const float64 q01 = v_f32_add_b((ACC).v1, (ACC).v2);                                     \
        const float64 q23 = v_f32_add_b((ACC).v3, (ACC).v4);                                     \
        const float64 p   = v_f32_reduce_add(v_f32_add_b(q01, q23));                             \
        float64       ws;                                                                        \
        if (wsc)                                                                                 \
        {                                                                                        \
            ws = v_f32_ld_g(gen_addr((int5) { 0, wsp ? e : 0, 0, 0, 0 }, w_scale));              \
        }                                                                                        \
        else                                                                                     \
        {                                                                                        \
            ws = v_f32_ld_g(gen_addr((int5) { row0 + (ROW), e, 0, 0, 0 }, w_scale));             \
        }                                                                                        \
        const float64 rm = v_f32_ld_g(gen_addr((int5) { row0 + (ROW), e, 0, 0, 0 }, row_mult));   \
        const float64 xs = v_f32_ld_g(gen_addr((int5) { xsc ? 0 : col, 0, 0, 0, 0 }, x_scale));   \
        const float64 s  = v_f32_mul_b(v_f32_mul_b(ws, rm), xs);                                 \
        v_f32_st_tnsr_partial((int5) { row0 + (ROW), slot, 0, 0, 0 }, dst, v_f32_mul_b(p, s), 0, 0); \
    } while (0)

void main(tensor x_q, tensor w_q, tensor w_scale, tensor row_mult, tensor x_scale, tensor ids, tensor dst,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int  K      = get_dim_size(x_q, 0);
    const int  b_rows = get_dim_size(x_q, 1);
    const int  N      = get_dim_size(dst, 0);
    const int  n_as   = get_dim_size(w_q, 2);
    const int  wd     = get_dim_size(w_scale, 0);
    const bool wsc    = (wd == 1);
    const bool wsp    = wsc && (get_dim_size(w_scale, 1) > 1);
    const bool xsc    = (get_dim_size(x_scale, 0) == 1);
    const int  ngroups = (N + WIDE_ROWS - 1) / WIDE_ROWS;

    int it    = start[0];
    int slot  = it / ngroups;
    int group = it % ngroups;
    int row0  = group * WIDE_ROWS;
    int col   = slot % b_rows;

    for (; it < end[0]; ++it)
    {
        const int e = s_i32_ld_g(gen_addr((int5) { slot, 0, 0, 0, 0 }, ids));

        if (e < 0 || e >= n_as)
        {
            const float64 zero = (float64) 0;
            for (int r = 0; r < WIDE_ROWS && row0 + r < N; ++r)
            {
                v_f32_st_tnsr_partial((int5) { row0 + r, slot, 0, 0, 0 }, dst, zero, 0, 0);
            }
        }
        else if (row0 + WIDE_ROWS <= N)
        {
            float256 a0 = { 0 };
            float256 a1 = { 0 };
            float256 a2 = { 0 };
            float256 a3 = { 0 };

            int k = 0;
            for (; k + F8_SLOT_KC_CHUNK * WIDE_KUNROLL <= K; k += F8_SLOT_KC_CHUNK * WIDE_KUNROLL)
            {
                const int k0 = k;
                const int k1 = k + F8_SLOT_KC_CHUNK;

                const minifloat256 x0 = v_f8_ld_tnsr_b((int5) { k0, col, 0, 0, 0 }, x_q);
                const minifloat256 x1 = v_f8_ld_tnsr_b((int5) { k1, col, 0, 0, 0 }, x_q);
                const minifloat256 w00 = v_f8_ld_tnsr_b((int5) { k0, row0 + 0, e, 0, 0 }, w_q);
                const minifloat256 w01 = v_f8_ld_tnsr_b((int5) { k0, row0 + 1, e, 0, 0 }, w_q);
                const minifloat256 w02 = v_f8_ld_tnsr_b((int5) { k0, row0 + 2, e, 0, 0 }, w_q);
                const minifloat256 w03 = v_f8_ld_tnsr_b((int5) { k0, row0 + 3, e, 0, 0 }, w_q);
                const minifloat256 w10 = v_f8_ld_tnsr_b((int5) { k1, row0 + 0, e, 0, 0 }, w_q);
                const minifloat256 w11 = v_f8_ld_tnsr_b((int5) { k1, row0 + 1, e, 0, 0 }, w_q);
                const minifloat256 w12 = v_f8_ld_tnsr_b((int5) { k1, row0 + 2, e, 0, 0 }, w_q);
                const minifloat256 w13 = v_f8_ld_tnsr_b((int5) { k1, row0 + 3, e, 0, 0 }, w_q);

                a0 = v_f8_mac_acc32_b(w00, x0, a0, 0, 1, 0);
                a1 = v_f8_mac_acc32_b(w01, x0, a1, 0, 1, 0);
                a2 = v_f8_mac_acc32_b(w02, x0, a2, 0, 1, 0);
                a3 = v_f8_mac_acc32_b(w03, x0, a3, 0, 1, 0);
                a0 = v_f8_mac_acc32_b(w10, x1, a0, 0, 1, 0);
                a1 = v_f8_mac_acc32_b(w11, x1, a1, 0, 1, 0);
                a2 = v_f8_mac_acc32_b(w12, x1, a2, 0, 1, 0);
                a3 = v_f8_mac_acc32_b(w13, x1, a3, 0, 1, 0);
            }
            for (; k < K; k += F8_SLOT_KC_CHUNK)
            {
                const minifloat256 x0 = v_f8_ld_tnsr_b((int5) { k, col, 0, 0, 0 }, x_q);
                const minifloat256 w00 = v_f8_ld_tnsr_b((int5) { k, row0 + 0, e, 0, 0 }, w_q);
                const minifloat256 w01 = v_f8_ld_tnsr_b((int5) { k, row0 + 1, e, 0, 0 }, w_q);
                const minifloat256 w02 = v_f8_ld_tnsr_b((int5) { k, row0 + 2, e, 0, 0 }, w_q);
                const minifloat256 w03 = v_f8_ld_tnsr_b((int5) { k, row0 + 3, e, 0, 0 }, w_q);

                a0 = v_f8_mac_acc32_b(w00, x0, a0, 0, 1, 0);
                a1 = v_f8_mac_acc32_b(w01, x0, a1, 0, 1, 0);
                a2 = v_f8_mac_acc32_b(w02, x0, a2, 0, 1, 0);
                a3 = v_f8_mac_acc32_b(w03, x0, a3, 0, 1, 0);
            }

            WIDE_EPILOGUE(0, a0);
            WIDE_EPILOGUE(1, a1);
            WIDE_EPILOGUE(2, a2);
            WIDE_EPILOGUE(3, a3);
        }
        else
        {
            // row tail (N not a multiple of WIDE_ROWS): per-row baseline body
            for (int r = 0; r < WIDE_ROWS && row0 + r < N; ++r)
            {
                float256 a = { 0 };
                for (int k = 0; k < K; k += F8_SLOT_KC_CHUNK)
                {
                    const minifloat256 jw = v_f8_ld_tnsr_b((int5) { k, row0 + r, e, 0, 0 }, w_q);
                    const minifloat256 jx = v_f8_ld_tnsr_b((int5) { k, col, 0, 0, 0 }, x_q);
                    a                     = v_f8_mac_acc32_b(jw, jx, a, 0, 1, 0);
                }
                WIDE_EPILOGUE(r, a);
            }
        }

        row0 += WIDE_ROWS;
        if (row0 >= N)
        {
            row0 = 0;
            ++slot;
            col = slot % b_rows;
        }
    }
}
