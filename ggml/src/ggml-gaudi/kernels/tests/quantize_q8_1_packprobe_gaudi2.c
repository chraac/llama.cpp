// quantize_q8_1_packprobe_gaudi2.c -- the h270 PACK probe copy. PACK=0 must
// reproduce the shipped census (762 words / 2 loops); PACK=1 is dispatched by
// gaudi-ops (as ggml_quantize_q8_1_pack) only when the blk128 seam is named.
//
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
#include "../../tests/h1441-host-twin-shim.h"
#else
#include "sync_gaudi2.h"
#endif

// ---- h270 ablation: does the packed plane fit INSIDE the quantizer? -------
// The blk128 GEMV is 9.7-18.0 % faster at every 27B decode shape, but the
// separate ggml_i8_pack_blk128 launch costs one extra host enqueue per GEMV
// (368/token x ~20 us ~= 7.4 ms), which is the whole end-to-end loss.
// PACK=1 makes THIS kernel also write the packed plane, so the dispatch count
// stays at one. The body is fill-bound (409 of 762 words empty), so the extra
// ops may hide -- the real risk is the register file: 39 of 40 VRF already,
// and the direction vectors must be built rather than held.
// PACK=0 is the shipped body and must reproduce 762 words / 2 loops.
#ifndef PACK
#define PACK 0
#endif

// h1234: XD_IN_PLANE=1 writes the block's f32 scale (the exact bits stored to
// x_d) into the 16 dead positions of every packed plane vector -- f32 element 2
// of every 64-byte group of all four 256-B vectors of the block (bytes 8..11,
// 72..75, 136..139, 200..203). The xp GEMV body (gemv_q4_0_blk128shuf_xp)
// broadcasts that value with one v_f32_shuffle_b instead of the per-block
// v_f32_ld_g scalar load. The i8 gather every blk128 reader uses sources only
// bytes 0..7 of each 64-byte group, so the 16 positions are dead to it.
// XD_IN_PLANE=0 (the shipped PACK=1 control) must stay byte-for-byte the
// current body.
#ifndef XD_IN_PLANE
#define XD_IN_PLANE 0
#endif

#define K35_BLOCKS_PER_ITEM 8

void main(tensor x, tensor x_q, tensor x_d, tensor x_pack, tensor mailbox, tensor dep_idx, tensor word)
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

#if XD_IN_PLANE
// collect the quarter's two block scales into dt lanes 2*(Q-1), 2*(Q-1)+1
// (group 0); the pack block replicates group 0 over the other three.
#define XP_COLLECT(Q, DLO, DHI)                                                   \
    dt = v_f32_sel_eq_u32_b(lane, (uint64) (2 * ((Q) - 1)), (DLO), dt);           \
    dt = v_f32_sel_eq_u32_b(lane, (uint64) (2 * ((Q) - 1) + 1), (DHI), dt)
#else
#define XP_COLLECT(Q, DLO, DHI)
#endif

    for (int it = start[0]; it < end[0]; ++it)
    {
        const int b0     = it * K35_BLOCKS_PER_ITEM;
        const int blocks = (nb - b0) < K35_BLOCKS_PER_ITEM ? (nb - b0) : K35_BLOCKS_PER_ITEM;
        const int k0     = b0 * 32;

        for (int c = start[1]; c < end[1]; ++c)
        {
            float256 qv;   // per-lane x*id, clamped
#if XD_IN_PLANE
            // lanes 0..7 collect the eight block scales; group 0 is replicated
            // over the four 64-byte groups after the convert.
            float64 dt = (float64) 0;
#endif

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
        XP_COLLECT(Q, d_lo, d_hi);                                                \
    }

            K35_QUARTER(1)
            K35_QUARTER(2)
            K35_QUARTER(3)
            K35_QUARTER(4)
#undef K35_QUARTER

            // ---- 256 int8 values in one convert and one store ---------------
            const char256 q8   = convert_float256_to_char256(qv, SW_LINEAR | SW_RHNE);
#if PACK
#if XD_IN_PLANE
            {
                // Same four 256-B vectors per block as the shipped pack, plus
                // the block's scale (already stored to x_d above) in the dead
                // bytes 8..11 of every 64-byte group. The code shuffle still
                // fills all 256 B; keep07 splices the scale in.
                const int pbase = b0 * 1024;
                const uchar256 lane8 = read_lane_id_1b_b();
                const uchar256 dir0 = v_u8_or_b(v_u8_and_b(lane8, 0x07), 0x80);
                // keep07: 0xFF at byte offsets 0..7 inside every 64-byte group,
                // 0 at 8..63. t = lane & 0x38 is 0 there and >= 8 elsewhere;
                // t | (0 - t) has bit 7 set iff t != 0, so ((t|(0-t)) >> 7) - 1
                // is 0xFF for t == 0 and 0 otherwise (constant shifts only).
                const uchar256 t38    = v_u8_and_b(lane8, 0x38);
                const uchar256 t_nz   = v_u8_or_b(t38, (uchar256) v_u8_sub_b((uchar256) 0, t38));
                const char256  keep07 = (char256) v_u8_sub_b(
                    v_u8_shr_b(t_nz, 7), (uchar256) 1);
                const char256  dead07 = v_i8_xor_b(keep07, (char256) -1);
                // dt holds the eight scales in group 0; the f32 shuffle is
                // group-relative, so replicate group 0 over the other three.
                // Use the i8 ALL form (card-verified by the shipped pack h269);
                // the chained f32 mov_dual_group_b is sim-unmodelled and was
                // NOT trustworthy on the card (h1234 G1: m=16 q4_0 n=1 read
                // unstuffed bytes as the scale -> NaN).
                dt = (float64) v_i8_mov_dual_group_all_b(
                    (char256) dt, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), (char256) 0);
                // block k's scale: dt already carries the table in every
                // 16-lane group. The element index must be GROUP-RELATIVE
                // (l & 15): lane id is the 0..255 byte lane, so the global f32
                // index would set bit 5 for groups 2/3. The explicit dead07
                // mask (NOT a shuffle half-bit trick) zeroes whatever the
                // pattern has in bytes 0..7, so the code bytes are never ORed.
#define XP_SP(K)                                                                    \
    v_i8_and_b((char256) v_f32_shuffle_b(dt,                                        \
        v_u8_add_b(v_u8_and_b(v_u8_shr_b(lane8, 2), (uchar256) 0x0f),               \
                   (uchar256) (0x90 + (K) - 2)), 0, (float64) 0), dead07)
#define XP_STORE(BASE, SRC, DOFF, SP)                                               \
    {                                                                               \
        const uchar256 d0 = v_u8_add_b(dir0, (DOFF));                               \
        _Pragma("clang loop unroll(disable)")                                       \
        for (int j = 0; j < 4; ++j)                                                 \
        {                                                                           \
            const int5 pv = {pbase + (BASE) + j * 256, c, 0, 0, 0};                 \
            v_i8_st_tnsr(pv, x_pack,                                                \
                v_i8_or_b(v_i8_and_b(v_i8_shuffle_b(SRC,                            \
                    v_u8_add_b(d0, (uchar256) (8 * j)), 0, (char256) 0), keep07),   \
                    (SP)));                                                         \
        }                                                                           \
    }
                const char256 src0 = v_i8_mov_dual_group_all_b(
                    (char256) q8, 0xffffffff, 0, 0, 0, 0,
                    MkWrA(3, 3, 3, 3), (char256) 0);
                if (b0 + 0 < nb) { const char256 sp = XP_SP(0); XP_STORE(0,    src0, 0,  sp); }
                if (b0 + 1 < nb) { const char256 sp = XP_SP(1); XP_STORE(1024, src0, 32, sp); }
                const char256 src1 = v_i8_mov_dual_group_all_b(
                    (char256) q8, 0xffffffff, 1, 1, 1, 1,
                    MkWrA(3, 3, 3, 3), (char256) 0);
                if (b0 + 2 < nb) { const char256 sp = XP_SP(2); XP_STORE(2048, src1, 0,  sp); }
                if (b0 + 3 < nb) { const char256 sp = XP_SP(3); XP_STORE(3072, src1, 32, sp); }
                const char256 src2 = v_i8_mov_dual_group_all_b(
                    (char256) q8, 0xffffffff, 2, 2, 2, 2,
                    MkWrA(3, 3, 3, 3), (char256) 0);
                if (b0 + 4 < nb) { const char256 sp = XP_SP(4); XP_STORE(4096, src2, 0,  sp); }
                if (b0 + 5 < nb) { const char256 sp = XP_SP(5); XP_STORE(5120, src2, 32, sp); }
                const char256 src3 = v_i8_mov_dual_group_all_b(
                    (char256) q8, 0xffffffff, 3, 3, 3, 3,
                    MkWrA(3, 3, 3, 3), (char256) 0);
                if (b0 + 6 < nb) { const char256 sp = XP_SP(6); XP_STORE(6144, src3, 0,  sp); }
                if (b0 + 7 < nb) { const char256 sp = XP_SP(7); XP_STORE(7168, src3, 32, sp); }
#undef XP_STORE
#undef XP_SP
            }
#else
            {
                // The packed plane: block b's four 256-B vectors are its code
                // bytes [8j .. 8j+7] replicated 32x. An i8 shuffle only reads
                // inside the destination lane's own 64-lane group, so first
                // replicate the group carrying block b (g = b >> 1) into all
                // four groups -- one mov_dg.all per group -- then shuffle
                // with dir = 0x80 | (lane & 7) | 8j | 32*(b & 1).
                // The group selector must be an immediate (a runtime one
                // crashes tpc-clang 2.7.33), so the four groups and their two
                // blocks are unrolled; the j loop stays rolled to keep the
                // index-register live set down.
                const int pbase = b0 * 1024;
                const uchar256 dir0 = v_u8_or_b(v_u8_and_b(read_lane_id_1b_b(), 0x07), 0x80);
                const char256 src0 = v_i8_mov_dual_group_all_b(
                    (char256) q8, 0xffffffff, 0, 0, 0, 0,
                    MkWrA(3, 3, 3, 3), (char256) 0);
                if (b0 + 0 < nb)
                {
                    const uchar256 d0 = v_u8_add_b(dir0, 0);
                    #pragma clang loop unroll(disable)
                    for (int j = 0; j < 4; ++j)
                    {
                        const int5 pv = {pbase + 0 + j * 256, c, 0, 0, 0};
                        v_i8_st_tnsr(pv, x_pack, v_i8_shuffle_b(
                            src0, v_u8_add_b(d0, (uchar256) (8 * j)), 0, (char256) 0));
                    }
                }
                if (b0 + 1 < nb)
                {
                    const uchar256 d0 = v_u8_add_b(dir0, 32);
                    #pragma clang loop unroll(disable)
                    for (int j = 0; j < 4; ++j)
                    {
                        const int5 pv = {pbase + 1024 + j * 256, c, 0, 0, 0};
                        v_i8_st_tnsr(pv, x_pack, v_i8_shuffle_b(
                            src0, v_u8_add_b(d0, (uchar256) (8 * j)), 0, (char256) 0));
                    }
                }
                const char256 src1 = v_i8_mov_dual_group_all_b(
                    (char256) q8, 0xffffffff, 1, 1, 1, 1,
                    MkWrA(3, 3, 3, 3), (char256) 0);
                if (b0 + 2 < nb)
                {
                    const uchar256 d0 = v_u8_add_b(dir0, 0);
                    #pragma clang loop unroll(disable)
                    for (int j = 0; j < 4; ++j)
                    {
                        const int5 pv = {pbase + 2048 + j * 256, c, 0, 0, 0};
                        v_i8_st_tnsr(pv, x_pack, v_i8_shuffle_b(
                            src1, v_u8_add_b(d0, (uchar256) (8 * j)), 0, (char256) 0));
                    }
                }
                if (b0 + 3 < nb)
                {
                    const uchar256 d0 = v_u8_add_b(dir0, 32);
                    #pragma clang loop unroll(disable)
                    for (int j = 0; j < 4; ++j)
                    {
                        const int5 pv = {pbase + 3072 + j * 256, c, 0, 0, 0};
                        v_i8_st_tnsr(pv, x_pack, v_i8_shuffle_b(
                            src1, v_u8_add_b(d0, (uchar256) (8 * j)), 0, (char256) 0));
                    }
                }
                const char256 src2 = v_i8_mov_dual_group_all_b(
                    (char256) q8, 0xffffffff, 2, 2, 2, 2,
                    MkWrA(3, 3, 3, 3), (char256) 0);
                if (b0 + 4 < nb)
                {
                    const uchar256 d0 = v_u8_add_b(dir0, 0);
                    #pragma clang loop unroll(disable)
                    for (int j = 0; j < 4; ++j)
                    {
                        const int5 pv = {pbase + 4096 + j * 256, c, 0, 0, 0};
                        v_i8_st_tnsr(pv, x_pack, v_i8_shuffle_b(
                            src2, v_u8_add_b(d0, (uchar256) (8 * j)), 0, (char256) 0));
                    }
                }
                if (b0 + 5 < nb)
                {
                    const uchar256 d0 = v_u8_add_b(dir0, 32);
                    #pragma clang loop unroll(disable)
                    for (int j = 0; j < 4; ++j)
                    {
                        const int5 pv = {pbase + 5120 + j * 256, c, 0, 0, 0};
                        v_i8_st_tnsr(pv, x_pack, v_i8_shuffle_b(
                            src2, v_u8_add_b(d0, (uchar256) (8 * j)), 0, (char256) 0));
                    }
                }
                const char256 src3 = v_i8_mov_dual_group_all_b(
                    (char256) q8, 0xffffffff, 3, 3, 3, 3,
                    MkWrA(3, 3, 3, 3), (char256) 0);
                if (b0 + 6 < nb)
                {
                    const uchar256 d0 = v_u8_add_b(dir0, 0);
                    #pragma clang loop unroll(disable)
                    for (int j = 0; j < 4; ++j)
                    {
                        const int5 pv = {pbase + 6144 + j * 256, c, 0, 0, 0};
                        v_i8_st_tnsr(pv, x_pack, v_i8_shuffle_b(
                            src3, v_u8_add_b(d0, (uchar256) (8 * j)), 0, (char256) 0));
                    }
                }
                if (b0 + 7 < nb)
                {
                    const uchar256 d0 = v_u8_add_b(dir0, 32);
                    #pragma clang loop unroll(disable)
                    for (int j = 0; j < 4; ++j)
                    {
                        const int5 pv = {pbase + 7168 + j * 256, c, 0, 0, 0};
                        v_i8_st_tnsr(pv, x_pack, v_i8_shuffle_b(
                            src3, v_u8_add_b(d0, (uchar256) (8 * j)), 0, (char256) 0));
                    }
                }
            }
#endif  // XD_IN_PLANE
#endif  // PACK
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
