// gemv_q4_0_blk128shuf_xp_fq_gaudi2.c — h1345: the fused quantizer + GEMV
// probe body for the q4_0 blk128 decode route (the gate's body, shape C: the
// column is quantized once per work item into local memory, then the shipped
// reader's nest runs on that plane).
//
// The shipped pair is two dispatches: ggml_quantize_q8_1_pack_xp (f32 -> q8
// codes, the per-32 scale, and the packed activation plane with the scale in
// the plane's dead bytes) and ggml_gemv_q4_0_blk128shuf_xp (the reader). This
// body takes the f32 activation directly. The plane is never written to
// memory and the dispatch that wrote it does not exist on this route.
//
// WHY THIS SHAPE (h1345, measured on the built artifacts): every form that
// puts the quantizer's math inside the reader's block loop spills VLM -- the
// xp loop already uses 39 of the 40 general VRF registers, and the block math
// needs the codes, the scale and their temporaries live across the c0 loop
// (3328 B with the four plane vectors held, 1024 B with two built inside the
// loop, 10240 B when the math is split per half). Hoisting the math into a
// first pass over the column costs no registers in the reader's loop: it is
// the shipped loop with two local-memory loads where it had two tensor loads.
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
// LOCAL MEMORY: pass 1 leaves FQ_PLANE_BASE + B x 1024 B in the TPC's vector
// local memory -- 164 KB at K = 5120, 548 KB at K = 17408, both over the
// 80 KB the card holds (h1348); it fits up to K = 2048 (69.6 KB). That is deliberate, not a spill
// (the compiler reports 0 B spilled), and its size is NOT verified on the
// card.
//
// WHAT IS THE SHIPPED READER'S, BYTE FOR BYTE: the index space (dim0 = 512-row
// items, dim1 = columns), the lane map, the four dir vectors, the c0 loop's
// chunk pairs and MACs, the scale broadcast, the fold, the epilogue and the
// stores (kernels/gemv_q4_0_blk128shuf_xp_gaudi2.c).
//
// OPERANDS (positional; the launcher appends mailbox, dep_idx, word):
//   x   : {K, n}    f32 activation, the quantizer's input
//   w_q : {w_pad*K/2} blk128-packed qs bytes, 512-row items (flat)
//   w_d : {w_pad, nb} fp16 weight scale per (row, 32-block)
//   out : {N, n}    f32, one element per output row per column
//
// STATUS: a named probe body (own ELF, no glue, no sim test, no fixture
// drives it yet). It is never selected by a shipped dispatch.

#include "sync_gaudi2.h"

// h1348: the plane starts above the first 256 B of local memory, which the
// LUT reciprocal clobbers (measured with vlm_size_probe: the vector at
// offset 0 reads back as a constant, every other vector is exact).
#define FQ_PLANE_BASE 4096

#ifdef FQ_DUMP_PLANE
// h1349: the write-back variant takes the plane as a fourth input, after w_d.
void main(tensor x, tensor w_q, tensor w_d, tensor dbg, tensor output, tensor mailbox, tensor dep_idx, tensor word)
#else
void main(tensor x, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
#endif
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

    // ---- pass 1: the column's blocks, quantized once into local memory --
    // B x 1024 B: 160 KB at K = 5120, 544 KB at K = 17408.
    for (int c = start[1]; c < end[1]; ++c)
    {
        for (int b = 0; b < B; ++b)
        {
            const float64 xv = v_f32_ld_tnsr_b((int5) { b * 32, c, 0, 0, 0 }, x);
            // h1349: the block max is the producer's masked reduce over the low
            // 32 lanes (block b), broadcast to every lane. The constant-direction
            // tree it replaces read one fixed element per 16-lane group (0x88,
            // 0x84, 0x82, 0x81 -> 0, 4, 2, 1), so it reduced 4 lanes, not 16, and
            // every block was scaled by a partial max.
            const float64 a  = v_f32_reduce_max(
                v_f32_sel_less_u32_b(lane, m32, v_f32_abs_b(xv), (float64) 0));
            const float64 d  = v_f32_mul_b(a, 1.0f / 63.0f);
            const float64 id = v_f32_sel_eq_f32_b(a, (float64) 0, (float64) 0, v_reciprocal_f32(d));
            float256 qv;
            qv.v1 = v_f32_min_b(v_f32_max_b(v_f32_mul_b(xv, id), -63.0f), 63.0f);
            qv.v2 = (float64) 0;
            qv.v3 = (float64) 0;
            qv.v4 = (float64) 0;
            const char256 q8  = convert_float256_to_char256(qv, SW_LINEAR | SW_RHNE);
            const char256 src = v_i8_mov_dual_group_all_b(q8, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), (char256) 0);
            // the xp plane format: the codes in bytes 0..7 of every 64-byte
            // group, the block's f32 scale in bytes 8..11 (the reader
            // broadcasts it with one shuffle)
            const char256 sp = v_i8_and_b((char256) d, dead07);
            const int     xa = FQ_PLANE_BASE + b * 1024;
            v_i8_st_l_v(xa, v_i8_or_b(v_i8_and_b(v_i8_shuffle_b(src, pk0, 0, (char256) 0), keep07), sp));
            v_i8_st_l_v(xa + 256, v_i8_or_b(v_i8_and_b(v_i8_shuffle_b(src, v_u8_add_b(pk0, (uchar256) 8), 0, (char256) 0), keep07), sp));
            v_i8_st_l_v(xa + 512, v_i8_or_b(v_i8_and_b(v_i8_shuffle_b(src, v_u8_add_b(pk0, (uchar256) 16), 0, (char256) 0), keep07), sp));
            v_i8_st_l_v(xa + 768, v_i8_or_b(v_i8_and_b(v_i8_shuffle_b(src, v_u8_add_b(pk0, (uchar256) 24), 0, (char256) 0), keep07), sp));
        }
    }

#ifdef FQ_DUMP_PLANE
    // h1349 Item 1: write pass 1's plane back, block by block, in the layout the
    // producer's x_pack holds ({B * 1024, n} u8). Every work item writes the same
    // bytes.
    for (int c = start[1]; c < end[1]; ++c)
    {
        for (int b = 0; b < B; ++b)
        {
            const int xa = FQ_PLANE_BASE + b * 1024;
            for (int j = 0; j < 4; ++j)
            {
                v_i8_st_tnsr((int5) { b * 1024 + j * 256, c, 0, 0, 0 }, dbg, v_i8_ld_l_v_b(xa + j * 256));
            }
        }
    }
#endif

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

                const int wb = wbase + b * 8192;

                // ONE weight cursor walked 256 B per chunk; the row block is a
                // constant addend, so four block cursors do not stay live.
                int5 wc = { wb, 0, 0, 0, 0 };

                // wright's shape: the counted loop is the c0 group (4 chunks x
                // 4 row blocks = 16 chunk-MACs); fold + epilogue run once per
                // 32-k group, OUTSIDE it.
                float64 xs_b = 0.0f;
#pragma unroll 1
                for (int c0 = 0; c0 < 2; ++c0)
                {
                    // the plane vectors the shipped reader loads from x_q; here
                    // from local memory, where pass 1 left the column's blocks
                    const int      xa  = FQ_PLANE_BASE + b * 1024 + 512 * c0;
                    const char256  xv0 = v_i8_ld_l_v_b(xa);
                    const char256  xv1 = v_i8_ld_l_v_b(xa + 256);
                    // the shipped reader's in-plane scale broadcast
                    xs_b              = v_f32_shuffle_b((float64) xv0, (uchar256) (0x80 | 2), 0, (float64) xv0);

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

                // the block's activation scale, in a register (the shipped
                // reader broadcasts it from the plane's dead bytes)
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
