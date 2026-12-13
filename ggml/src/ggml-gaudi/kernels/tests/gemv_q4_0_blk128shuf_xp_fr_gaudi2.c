// gemv_q4_0_blk128shuf_xp_fr_gaudi2.c — h1352: the h1350 fused quantizer +
// GEMV probe body with pass 1 HAND-PIPELINED, the register-relief winner of
// the h1352 gate. Same operands, same scratch plane, same pass 2.
//
// WHY (h1351, h1352, measured on the compiler's own output): pass 1 is
// latency-bound. One 32-element block is one dependency chain (load, masked
// reduce, scale, LUT reciprocal, clamp, convert, pack, mov_dg.all, four
// stores) and consecutive iterations do not overlap: 230 cycle-words for 82
// VPU ops. Two chains in one loop body interleave to 125.5 words per block
// but spill 1,024 B of VLM. Pipelined by hand, one block per iteration with
// stage A (load, reduce, scale, reciprocal) of block b+1 issued in the
// iteration that runs stage B (clamp, convert, pack, mov_dg.all, four stores)
// of block b, the loop fits the register file (0 B spilled, 41 printed VRF)
// at 148 words per block.
//
// THE LOOP: a prologue runs stage A of block 0. Each iteration runs stage A
// of block b+1 and stage B of block b and carries xv, d and id. In the last
// iteration stage A's result is discarded; its load is at offset K, which
// reads the next column's first elements or the descriptor pad (K20).
// The convert's three unused quarters carry v1 rather than zero, so no zero
// register is live; mov_dg.all overwrites them with group 0.
//
// The shipped pair is two dispatches: ggml_quantize_q8_1_pack_xp (f32 -> q8
// codes, the per-32 scale, and the packed activation plane with the scale in
// the plane's dead bytes) and ggml_gemv_q4_0_blk128shuf_xp (the reader). This
// body takes the f32 activation directly. On this route the dispatch that
// wrote the plane does not exist: every work item quantizes the column once
// into its own region of a scratch tensor, then runs the shipped reader's nest
// on that region.
//
// WHY A SCRATCH TENSOR (h1348, h1349, measured): one work item addresses 80 KB
// of vector local memory (tpc-clang's MAX_VLM), the plane needs 164 KB at
// K = 5120 and 548 KB at K = 17408, and the form chunked over K with its
// partial accumulators parked in local memory spills 1,280 B at 41 VRF. The
// reader already loads the plane from memory with tensor loads, so a scratch
// plane leaves pass 2 the shipped reader verbatim, at its own register count.
// The redundancy is the local-memory form's: once per work item.
//
// CONTRACT (the producer's code, kernels/tests/quantize_q8_1_packprobe_gaudi2.c
// at -DPACK=1 -DXD_IN_PLANE=1; bit-exactness against its outputs is a gate):
//   per 32-element block: amax = max |x|; d = amax / 63 (an all-zero block
//   gives d = 0 and q = 0); q = clamp(RHNE(x / d), -63, 63).
//   packed plane, per block: four 256-B vectors; byte l of vector j carries
//   q[8j + (l & 7)] (32 replicas of each k), and the block's f32 scale sits in
//   bytes 8..11, 72..75, 136..139, 200..203 of every vector (the xp format,
//   which the reader's one-shuffle broadcast reads).
//
// STORE -> LOAD (h39, measured on the card; kernels/gdn_block_f32_gaudi2.c):
// `st_tnsr -> ld_tnsr` is not ordered on this part -- the data cache is per
// TPC and its own stores do not invalidate resident lines. Between the passes
// this body does the vendor's explicit fence after a vector store a later read
// depends on (kernels/signal_fence_gaudi2.c, h1317 Item 12d), the flush after
// the stores and the invalidate before the loads: three operations, once per
// work item.
//
// WHAT IS THE SHIPPED READER'S, BYTE FOR BYTE: the index space (dim0 = 512-row
// items, dim1 = columns), the lane map, the four dir vectors, the c0 loop's
// chunk pairs and MACs, the scale broadcast, the fold, the epilogue and the
// stores (kernels/gemv_q4_0_blk128shuf_xp_gaudi2.c).
//
// OPERANDS (positional; the launcher appends mailbox, dep_idx, word):
//   x   : {K, n}                  f32 activation, the quantizer's input
//   w_q : {w_pad*K/2}             blk128-packed qs bytes, 512-row items (flat)
//   w_d : {w_pad, nb}             fp16 weight scale per (row, 32-block)
//   pl  : {items*B*1024, n} u8    the scratch plane; the work item whose first
//                                 row block is start[0] owns bytes
//                                 [start[0]*B*1024, (start[0]+1)*B*1024)
//   out : {N, n}                  f32, one element per output row per column
//
// STATUS: a named probe body (own ELF, no glue, no sim test; the stage_probe
// rung's fr arm loads it by name). It is never selected by a shipped dispatch.

#include "sync_gaudi2.h"

void main(tensor x, tensor w_q, tensor w_d, tensor pl, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int B = get_dim_size(w_d, 1);  // dim1 = 32-element scale blocks

    // h1349: the producer's masked reduce keys on the 64-lane id.
    const uint64 lane = read_lane_id_4b_b();
    const uint64 m32  = (uint64) 32;

    // Real index vectors (the shipped reader's). The i8 shuffle gather is
    // group-relative (source = 64*(l>>6) + (dir&0x7f)), so the dir low bits
    // are the k offset 0..7 inside the 8-k vector.
    //   ia_lo: even 0x80 (k4cc)   odd 0x82 (k4cc+2)
    //   ia_hi: even 0x81 (4cc+1)  odd 0x83 (4cc+3)
    // pk0 is the PACK direction: byte l of a plane vector = q[8j + (l & 7)].
    const uchar256 lid   = read_lane_id_1b_b();
    const uchar256 qoff  = (uchar256) v_i8_shl_b((char256) v_u8_and_b(lid, 0x01), 1);  // 0 or 2 by lane parity
    const uchar256 ia_lo = v_u8_or_b(qoff, 0x80);
    const uchar256 ia_hi = v_u8_or_b(qoff, 0x81);
    const uchar256 pk0   = v_u8_or_b(v_u8_and_b(lid, 0x07), 0x80);
    // keep07: 0xFF at byte offsets 0..7 inside every 64-byte group, 0 at 8..63
    // (the producer's derivation); dead07 is its complement
    const uchar256 t38   = v_u8_and_b(lid, 0x38);
    const uchar256 t_nz  = v_u8_or_b(t38, (uchar256) v_u8_sub_b((uchar256) 0, t38));
    const char256 keep07 = (char256) v_u8_sub_b(v_u8_shr_b(t_nz, 7), (uchar256) 1);
    const char256 dead07 = v_i8_xor_b(keep07, (char256) -1);

    // this work item's region of the scratch plane: B x 1024 B
    const int region = start[0] * B * 1024;

    // ---- pass 1: the column's blocks, quantized once into the region ------
#define FS_STORE4(XA, SRC, DIR, SP)                                                                                    \
    v_i8_st_tnsr((int5) { (XA), c, 0, 0, 0 }, pl,                                                                        \
                 v_i8_or_b(v_i8_and_b(v_i8_shuffle_b((SRC), (DIR), 0, (char256) 0), keep07), (SP)));                     \
    v_i8_st_tnsr((int5) { (XA) + 256, c, 0, 0, 0 }, pl,                                                                  \
                 v_i8_or_b(v_i8_and_b(v_i8_shuffle_b((SRC), v_u8_add_b((DIR), (uchar256) 8), 0, (char256) 0), keep07), (SP)));  \
    v_i8_st_tnsr((int5) { (XA) + 512, c, 0, 0, 0 }, pl,                                                                  \
                 v_i8_or_b(v_i8_and_b(v_i8_shuffle_b((SRC), v_u8_add_b((DIR), (uchar256) 16), 0, (char256) 0), keep07), (SP))); \
    v_i8_st_tnsr((int5) { (XA) + 768, c, 0, 0, 0 }, pl,                                                                  \
                 v_i8_or_b(v_i8_and_b(v_i8_shuffle_b((SRC), v_u8_add_b((DIR), (uchar256) 24), 0, (char256) 0), keep07), (SP)));

    for (int c = start[1]; c < end[1]; ++c)
    {
        // h1352 R4: stage A (load, masked reduce, scale, reciprocal) of block
        // b+1 is issued in the iteration that runs stage B (clamp, convert,
        // pack, mov_dg.all, four stores) of block b. One block per iteration;
        // the carried values are xv, d, id.
        float64 xv_n, d_n, id_n;
        {
            const float64 xv = v_f32_ld_tnsr_b((int5) { 0, c, 0, 0, 0 }, x);
            const float64 a  = v_f32_reduce_max(v_f32_sel_less_u32_b(lane, m32, v_f32_abs_b(xv), (float64) 0));
            const float64 d  = v_f32_mul_b(a, 1.0f / 63.0f);
            xv_n = xv;
            d_n  = d;
            id_n = v_f32_sel_eq_f32_b(a, (float64) 0, (float64) 0, v_reciprocal_f32(d));
        }
        for (int b = 0; b < B; ++b)
        {
            // stage A of block b+1. In the last iteration its result is
            // discarded; that load is at offset K, which reads the next
            // column's first elements or the descriptor pad (K20).
            const float64 xv_x = v_f32_ld_tnsr_b((int5) { (b + 1) * 32, c, 0, 0, 0 }, x);
            const float64 a_x  = v_f32_reduce_max(v_f32_sel_less_u32_b(lane, m32, v_f32_abs_b(xv_x), (float64) 0));
            const float64 d_x  = v_f32_mul_b(a_x, 1.0f / 63.0f);
            const float64 id_x = v_f32_sel_eq_f32_b(a_x, (float64) 0, (float64) 0, v_reciprocal_f32(d_x));

            // stage B of block b
            float256 qv;
            qv.v1 = v_f32_min_b(v_f32_max_b(v_f32_mul_b(xv_n, id_n), -63.0f), 63.0f);
            qv.v2 = qv.v1;
            qv.v3 = qv.v1;
            qv.v4 = qv.v1;
            const char256 q8  = convert_float256_to_char256(qv, SW_LINEAR | SW_RHNE);
            const char256 src = v_i8_mov_dual_group_all_b(q8, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), (char256) 0);
            const char256 sp  = v_i8_and_b((char256) d_n, dead07);
            FS_STORE4(region + b * 1024, src, pk0, sp)

            xv_n = xv_x;
            d_n  = d_x;
            id_n = id_x;
        }
    }
#undef FS_STORE4

    // pass 1's stores -> pass 2's loads: the vendor's fence (the vector store
    // is complete before what follows), the flush, the invalidate. The
    // invalidate is what a REPEATED launch needs: the previous launch's plane
    // is resident in this TPC's cache, and a store does not update a line
    // that is already resident (h39).
    aso(SW_INC | SW_VPU);
    aso(SW_DEC | SW_SPU);
    cache_flush();
    cache_invalidate(SW_D);

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0  = rb * 512;
        const int wbase = rb * B * 8192;

        for (int c = start[1]; c < end[1]; ++c)
        {
            float128 acc0;
            acc0.v1 = 0.0f;
            acc0.v2 = 0.0f;
            float128 acc1;
            acc1.v1 = 0.0f;
            acc1.v2 = 0.0f;
            float128 acc2;
            acc2.v1 = 0.0f;
            acc2.v2 = 0.0f;
            float128 acc3;
            acc3.v1 = 0.0f;
            acc3.v2 = 0.0f;

            for (int b = 0; b < B; ++b)
            {
                short256 ia0;
                ia0.v1 = 0;
                ia0.v2 = 0;
                short256 ia1;
                ia1.v1 = 0;
                ia1.v2 = 0;
                short256 ia2;
                ia2.v1 = 0;
                ia2.v2 = 0;
                short256 ia3;
                ia3.v1 = 0;
                ia3.v2 = 0;

                const int wb  = wbase + b * 8192;
                // the plane is shared by every row block of this work item: one
                // 1024-B (4 x 256-B) vector group per 32-k block, in the region.
                const int xpb = region + b * 1024;

                // ONE weight cursor walked 256 B per chunk; the row block is a
                // constant addend, so four block cursors do not stay live.
                int5 wc = { wb, 0, 0, 0, 0 };
                int5 xc = { xpb, c, 0, 0, 0 };

                // wright's shape: the counted loop is the c0 group (4 chunks x
                // 4 row blocks = 16 chunk-MACs); fold + epilogue run once per
                // 32-k group, OUTSIDE it.
                float64 xs_b = 0.0f;
#pragma unroll 1
                for (int c0 = 0; c0 < 2; ++c0)
                {
                    const char256 xv0 = v_i8_ld_tnsr_b(xc, pl);
                    xc[0] += 256;
                    // h1232 formB (branch-free): the block scale rides as exact
                    // f32 bits in the dead bytes 8..11 of every packed-activation
                    // vector (the i8 shuffle sources only bytes 0..7 of each
                    // 64-lane group). One VPU shuffle replaces the scalar ld_g.
                    xs_b              = v_f32_shuffle_b((float64) xv0, (uchar256) (0x80 | 2), 0, (float64) xv0);
                    const char256 xv1 = v_i8_ld_tnsr_b(xc, pl);
                    xc[0] += 256;

                    // chunk pair computed immediately before its MAC so only
                    // two chunk operands are live at a time (holding all 8
                    // across the four MACs was the 512 B VLM spill's peak).
#define BLK128_C(LO, HI)                                                                                             \
    {                                                                                                                \
        const int5 ix0 = { wc[0], 0, 0, 0, 0 };                                                                      \
        const int5 ix1 = { wc[0] + 2048, 0, 0, 0, 0 };                                                               \
        const int5 ix2 = { wc[0] + 4096, 0, 0, 0, 0 };                                                               \
        const int5 ix3 = { wc[0] + 6144, 0, 0, 0, 0 };                                                               \
        wc[0] += 256;                                                                                                \
        const uchar512 u0 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix0, w_q), 0, (uchar512){ 0 }, 1, 0); \
        const uchar512 u1 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix1, w_q), 0, (uchar512){ 0 }, 1, 0); \
        const uchar512 u2 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix2, w_q), 0, (uchar512){ 0 }, 1, 0); \
        const uchar512 u3 = v_convert_u4_to_u8_all_b((uchar256) v_i8_ld_tnsr_b(ix3, w_q), 0, (uchar512){ 0 }, 1, 0); \
        ia0               = v_i8_mac_x2_zp_acc16_b(LO, (char256) u0.v1, HI, (char256) u0.v2, -8, ia0);               \
        ia1               = v_i8_mac_x2_zp_acc16_b(LO, (char256) u1.v1, HI, (char256) u1.v2, -8, ia1);               \
        ia2               = v_i8_mac_x2_zp_acc16_b(LO, (char256) u2.v1, HI, (char256) u2.v2, -8, ia2);               \
        ia3               = v_i8_mac_x2_zp_acc16_b(LO, (char256) u3.v1, HI, (char256) u3.v2, -8, ia3);               \
    }
                    const uchar256 ib_lo_ = v_u8_or_b(ia_lo, 0x04);
                    const uchar256 ib_hi_ = v_u8_or_b(ia_hi, 0x04);
                    {
                        const char256 lo = v_i8_shuffle_b(xv0, ia_lo, 0, (char256) 0);
                        const char256 hi = v_i8_shuffle_b(xv0, ia_hi, 0, (char256) 0);
                        BLK128_C(lo, hi)
                    }
                    {
                        const char256 lo = v_i8_shuffle_b(xv0, ib_lo_, 0, (char256) 0);
                        const char256 hi = v_i8_shuffle_b(xv0, ib_hi_, 0, (char256) 0);
                        BLK128_C(lo, hi)
                    }
                    {
                        const char256 lo = v_i8_shuffle_b(xv1, ia_lo, 0, (char256) 0);
                        const char256 hi = v_i8_shuffle_b(xv1, ia_hi, 0, (char256) 0);
                        BLK128_C(lo, hi)
                    }
                    {
                        const char256 lo = v_i8_shuffle_b(xv1, ib_lo_, 0, (char256) 0);
                        const char256 hi = v_i8_shuffle_b(xv1, ib_hi_, 0, (char256) 0);
                        BLK128_C(lo, hi)
                    }
#undef BLK128_C
                }

                // the plane carries the scale (see PLANE CONTRACT); the last
                // c0 iteration's broadcast is the block's value.
                const float64 xs = xs_b;

                // h238: SW_LINEAR, not the default swizzle. The default
                // convert de-interleaves; SW_LINEAR keeps fold lane r -> f
                // lane r, so row r <- fold lane r.
                const float128 f0 = convert_short128_to_float128((short128) (ia0.v1 + ia0.v2), SW_LINEAR);
                const float128 f1 = convert_short128_to_float128((short128) (ia1.v1 + ia1.v2), SW_LINEAR);
                const float128 f2 = convert_short128_to_float128((short128) (ia2.v1 + ia2.v2), SW_LINEAR);
                const float128 f3 = convert_short128_to_float128((short128) (ia3.v1 + ia3.v2), SW_LINEAR);

                // one row scale f16 load per block, consumed immediately
#define BLK128_EPI(F, ROWOFF, ACC)                                                            \
    {                                                                                         \
        const int5     sd = { row0 + (ROWOFF), b, 0, 0, 0 };                                  \
        const float128 wv = convert_half128_to_float128(v_f16_ld_tnsr_b(sd, w_d), SW_LINEAR); \
        ACC               = v_f32_mac_x2_b(v_f32_mul_x2_b((F), wv.v1, wv.v2), xs, xs, ACC);   \
    }
                BLK128_EPI(f0, 0, acc0)
                BLK128_EPI(f1, 128, acc1)
                BLK128_EPI(f2, 256, acc2)
                BLK128_EPI(f3, 384, acc3)
#undef BLK128_EPI
            }

            const int5 o0 = { row0, c, 0, 0, 0 };
            const int5 o1 = { row0 + 64, c, 0, 0, 0 };
            const int5 o2 = { row0 + 128, c, 0, 0, 0 };
            const int5 o3 = { row0 + 192, c, 0, 0, 0 };
            const int5 o4 = { row0 + 256, c, 0, 0, 0 };
            const int5 o5 = { row0 + 320, c, 0, 0, 0 };
            const int5 o6 = { row0 + 384, c, 0, 0, 0 };
            const int5 o7 = { row0 + 448, c, 0, 0, 0 };

            v_f32_st_tnsr(o0, output, acc0.v1);
            v_f32_st_tnsr(o1, output, acc0.v2);
            v_f32_st_tnsr(o2, output, acc1.v1);
            v_f32_st_tnsr(o3, output, acc1.v2);
            v_f32_st_tnsr(o4, output, acc2.v1);
            v_f32_st_tnsr(o5, output, acc2.v2);
            v_f32_st_tnsr(o6, output, acc3.v1);
            v_f32_st_tnsr(o7, output, acc3.v2);
        }
    }
}
