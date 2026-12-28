// quantize_q8_1_gaudi2.c — symmetric Q8_1 activation quantization (Q2), the
// vector form (K35).
//
// x (f32, {K, n}) -> x_q (int8, {K, n}) + x_d (f32, {K/32, n})
//
// amax = max |x[k, c]| in each 32-element block
//   d    = amax / 63                 (amax == 0 -> d = 0, q = 0)
//   q[k] = clamp(round(x[k,c] / d), -63, 63)      (round = RHNE)
//
// ONE WORK ITEM PER 256 ELEMENTS (8 blocks) of one column: four 64-lane loads,
// four 256-lane converts and the stores are the whole loop.
//
// The per-32 max is the whole problem. The f32 SHUFFLE only reaches inside the
// destination lane's own 16-lane group (shuf_probe), so a 32-element block's
// max needs one cross-group step, and the candidates are:
//
//   * `v_f32_reduce_max` — the LUT-based whole-vector reduce. Correct and
//     sim-verifiable, but measured at ~76 cycles per call (lookup_1c/lookup_2c
//     plus a get_lut_entry/extract_exp walk): 8 calls per item dominated the
//     kernel (removing them took k=1024 from 4514 to 2066 cycles).
//   * `v_f32_mov_dual_group_b` — one instruction, but the simulator does not
//     model it (every form returns `income`; see k35_probe_test), so it cannot
//     be gated locally.
//   * **the skewed load** (this kernel): reloading the row 16 elements to the
//     side is a cross-group move the tensor unit performs for free. With
//     t = tree16(|x|) per load,
//         t0 = tree16(load(kv))     = [A_lo, A_hi, B_lo, B_hi]
//         t1 = tree16(load(kv+16))  = [A_hi, B_lo, B_hi, C_lo]
//         t2 = tree16(load(kv-16))  = [Z_hi, A_lo, A_hi, B_lo]
//     w0 = max(t0, t1) holds amaxA in group 0 and amaxB in group 2; w1 =
//     max(w0, t2) holds them in groups 1 and 3. Selecting odd groups from w1
//     and even from w0 (`sel_grt` on `lane & 16`) gives exactly
//     [amaxA x 32, amaxB x 32] — the per-lane scale, with no reduce at all.
//
// The kv == 0 quarter (the first block of each column) has no kv-16 load, so
// that quarter falls back to the masked reduce; it is 64 of a column's K
// elements.
//
// Probed primitives (kernels/tests/k35_probe_test.cpp): reduce_* is a whole
// 64-lane reduce broadcast to every lane; `v_f32_sel_less_u32_b(lane, 32, c,
// d)` takes c on the true lanes; `convert_float256_to_char256(v, SW_LINEAR |
// SW_RHNE)` keeps lane order (the default SWIZZLES) and matches the scalar
// SW_RHNE mode on .5 ties; `v_div_f32` / `v_reciprocal_f32` are the compiler's
// high-level vector divide and reciprocal (there is no `v_f32_div_b`).
//
// The f32 SHUFFLE direction byte is read at byte offset 4*l and resolves as
// source = (l & ~15) | (bit5 ? 8 : 0) | (dir & 7), so the tree's four tables
// are built once from LANE_ID (bit5 is the lane's own bit 3 for ^1/^2/^4 and
// its inverse for ^8).
//
// d is stored with a one-lane `v_f32_st_tnsr_partial` straight from the
// per-lane scale register: block 2j takes lane 0 and block 2j+1 lane 32, so
// there is no VRF->SRF move and no scratch round trip.
//
// The 7-bit range is what sets the Q8_0 GEMV's 4-deep int16 MAC cadence
// (4 * 127 * 63 <= INT16_MAX) — see gemv_q8_0_lanes_gaudi2.c. Never widen
// either operand.
//
// n is the batch/token axis (K16): index-space dim1, so one launch quantizes
// every column of a prefill batch.
//
// Index space: dim0 = ceil((K/32)/8) work items, dim1 = n. A K that is not a
// multiple of 256 gives a short last item: loads past dims[0] read the
// descriptor pad value 0 (K20, so amax 0 and q 0 for the phantom blocks) and
// the stores are cut to the real extent.

#if defined(GAUDI_H1441_HOST_TWIN)
#include "../tests/h1441-host-twin-shim.h"
#else
#include "sync_gaudi2.h"
#endif

#define K35_BLOCKS_PER_ITEM 8

void main(tensor x, tensor x_q, tensor x_d, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    // K comes from the only tensor whose geometry the kernel may read
    // (get_dim_size is an INPUT-tensor intrinsic; an output id returns 0).
    const int kdim = get_dim_size(x, 0);        // K
    const int nb   = kdim / 32;                 // 32-element blocks per column

    const uint64  lane = read_lane_id_4b_b();
    const uint64  m32  = (uint64) 32;

    for (int it = start[0]; it < end[0]; ++it)
    {
        const int b0     = it * K35_BLOCKS_PER_ITEM;
        const int blocks = (nb - b0) < K35_BLOCKS_PER_ITEM ? (nb - b0) : K35_BLOCKS_PER_ITEM;
        const int k0     = b0 * 32;

        for (int c = start[1]; c < end[1]; ++c)
        {
            float256 qv;   // per-lane x*id, clamped

            // ---- 4 quarters x 2 blocks: max, scale, reciprocal -------------
#define K35_QUARTER(Q)                                                            \
    {                                                                             \
        const int5    p  = {k0 + 64 * ((Q) - 1), c, 0, 0, 0};                     \
        const float64 xv = v_f32_ld_tnsr_b(p, x);                                 \
        const float64 ax = v_f32_abs_b(xv);                                       \
        /* lanes 0..31 = the low block of |x|, zero elsewhere, and the mirror */   \
        const float64 am_lo = v_f32_reduce_max(                                   \
            v_f32_sel_less_u32_b(lane, m32, ax, (float64) 0));                    \
        const float64 am_hi = v_f32_reduce_max(                                   \
            v_f32_sel_less_u32_b(lane, m32, (float64) 0, ax));                    \
        const float64 d_lo = v_f32_mul_b(am_lo, 1.0f / 63.0f);                    \
        const float64 d_hi = v_f32_mul_b(am_hi, 1.0f / 63.0f);                    \
        const float64 i_lo = v_f32_sel_eq_f32_b(am_lo, (float64) 0, (float64) 0,  \
                                                v_reciprocal_f32(d_lo));          \
        const float64 i_hi = v_f32_sel_eq_f32_b(am_hi, (float64) 0, (float64) 0,  \
                                                v_reciprocal_f32(d_hi));          \
        /* one id vector for both blocks of the quarter */                        \
        const float64 idv = v_f32_sel_less_u32_b(lane, m32, i_lo, i_hi);          \
        qv.v##Q = v_f32_min_b(v_f32_max_b(v_f32_mul_b(xv, idv), -63.0f), 63.0f);  \
        /* x_d: one lane each, straight out of the broadcast scale */             \
        {                                                                         \
            const int5 pa = {b0 + 2 * ((Q) - 1), c, 0, 0, 0};                     \
            const int5 pb = {b0 + 2 * ((Q) - 1) + 1, c, 0, 0, 0};                 \
            if (b0 + 2 * ((Q) - 1) < nb)                                          \
            {                                                                     \
                v_f32_st_tnsr_partial(pa, x_d, d_lo, 0, 0);                       \
            }                                                                     \
            if (b0 + 2 * ((Q) - 1) + 1 < nb)                                      \
            {                                                                     \
                v_f32_st_tnsr_partial(pb, x_d, d_hi, 0, 0);                       \
            }                                                                     \
        }                                                                         \
    }

            K35_QUARTER(1)
            K35_QUARTER(2)
            K35_QUARTER(3)
            K35_QUARTER(4)
#undef K35_QUARTER

            // ---- 256 int8 values in one convert and one store ---------------
            const char256 q8   = convert_float256_to_char256(qv, SW_LINEAR | SW_RHNE);
            const int5    pq   = {k0, c, 0, 0, 0};
            const int     want = blocks * 32;
            if (want == 256 && k0 + 256 <= kdim)
            {
                v_i8_st_tnsr(pq, x_q, q8);
            }
            else
            {
                // the tail item: cut the store to the real extent
                const int n = (want < (kdim - k0) ? want : (kdim - k0)) - 1;
                if (n >= 0)
                {
                    v_i8_st_tnsr_partial(pq, x_q, q8, n, 0);
                }
            }
        }
    }

}
