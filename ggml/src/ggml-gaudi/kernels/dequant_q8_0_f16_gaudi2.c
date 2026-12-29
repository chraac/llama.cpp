// dequant_q8_0_f16_gaudi2.c — Q8_0 natural plane (the decode Q8_0 GEMV's own
// w_q / w_d planes) -> f16 MME `ab` B strip.
//
// The source is the Q8_0 NATURAL PLANE only (q8_0_repack_host /
// q8_repack_ensure): no second repack, no Q8-only plane, no change to the
// plane the GEMV reads.
//
//   w_q : {bytes} i8    natural Q8_0 q plane. For k = b*32 + kk and the
//                       256-row block blk = row/256:
//                         byte k*n_pad + blk*256 + pos
//                       holds the weight of row
//                         blk*256 + (pos>>2) + 64*(pos&1) + 128*((pos>>1)&1)
//                       where pos = 4*(loc&63) + 2*((loc>>7)&1) + ((loc>>6)&1)
//                       and loc = row % 256 (the inverse of the x2 MAC's
//                       operand de-interleave; the GEMV reads the same bytes
//                       with v_i8_ld_tnsr_b + v_i8_mac_x2_b: lane L reads
//                       position p(L) = 4*(L&63) + 2*((L>>7)&1) + ((L>>6)&1),
//                       which is row L).
//   w_d : {n_pad, nb} f16  dst_d[b*n_pad + row], nb = K/32 (natural row order).
//   output : {rows, K} f16 strip in the MME `ab` B layout: dim0 = rows fastest,
//                       element (r, k) at base + (r + k*rows)*2 (p.w = {n, k}).
//
// Both source tensors are handed over with their VA shifted to the strip:
// w_q + row0 bytes (a 256-row block's byte offset is its row offset) and
// w_d + row0 f16 elements, so the kernel addresses strip-local rows. row0 must
// be a 256-row multiple (the strip contract's 512) and rows a 128-row multiple.
//
// BODY. The 256-row q window is read once per k and serves both 128-row output
// halves. The body has the Q4 dequant shape:
//   natural half128 codes H -> convert_half128_to_float128(H, SW_LINEAR)
//   natural half128 scale D -> convert_half128_to_float128(D, SW_LINEAR)
//   v_f32_mul_b x2 -> convert_float128_to_half128(y, SW_LINEAR | SW_RHNE)
//   sign fix from H and D -> one 256-B store.
// Because H, D and the output are all in the same (linear) lane order, the
// tpc-eliminate-redundant-linearity pass cancels the linearity: the two
// widenings become one plain swizzled convert each and the narrowing becomes a
// single D-source convert.f32 -> f16 (no pack.f16, no mov_dg). Q4's assembly
// shows exactly this shape.
//
// DE-INTERLEAVE BEFORE THE MULTIPLY. The natural plane stores the 256 rows of
// one k as a 256-byte window; within each group of 4 bytes p = 4q + 2*b7 + b6
// the rows are q, q+64, q+128, q+192 (byte position p holds row (p>>2) +
// 64*(p&1) + 128*((p>>1)&1)). Splitting the window into its 128 even bytes
// followed by its 128 odd bytes (chunk' = [chunk[0,2,...,254],
// chunk[1,3,...,255]]) makes v_convert_i8_to_f16_all_b(chunk') return
// natural-order half128s
//   hn.v1 lane i = chunk'[2i]   = row i        (i = 0..127)
//   hn.v2 lane i = chunk'[2i+1] = row 128 + i  (i = 0..127)
// (for i < 64 the byte is chunk[4i] / chunk[4i+2]; for i >= 64 it is
// chunk[4(i-64)+1] / chunk[4(i-64)+3]). Those feed the Q4-shaped multiply with
// the natural-order scales dl/dh loaded by the same (row_local, b) coordinate
// pair.
//
// Gaudi2 has no half128 even/odd lane compaction switch (PACK reads the every-
// second valid lanes and writes densely into a selected 16-lane group; the
// mov_dg_b family with a runtime control value is a later core), so the
// de-interleave is done before the f16 convert in the byte domain:
//   DIR    = 0x80 | ((lid & 63) | 1)        even lane 2q -> byte 2q+1 of its
//                                            own 64-byte dual group
//                                            (odd output lanes discarded)
//   eb     = compact_even(chunk)            even bytes 0..127
//   odd    = v_i8_shuffle_b(chunk, DIR)
//   ob     = compact_even(odd)              odd  bytes 0..127
//   chunk' = eb with ob.DG0 -> DG2, ob.DG1 -> DG3 (two full dual-group copies)
//   compact_even(v): v_i8_pack_b G0, v_i8_pack_b G1, v_i8_mov_dual_group_pack_b
//                    SW_PACK21  (result in lanes 0..127)
// The sign mask comes directly from the natural-order code half128 (H & MP),
// so no float128 code reconversion exists at all.
//
// K LOOP. `_Pragma("clang loop unroll_count(2)")` so two 256-byte window loads
// are in flight while the previous pair is decoded (the rolled loop did not
// pipeline; Q4's `unroll_count(2)` was its proven depth and `unroll_count(4)`
// hit VRF 41 + a 2560-B VLM spill). Both loops have even trip counts (paired
// 16 k, unpaired 32 k).
//
// ONE Q8 WINDOW, ONE READ. The index space is (rows/128) * nb flat, b-major
// (b = it / row_blocks, rb = it % row_blocks; row_blocks = output dim0 / 128),
// as in the Q4 dequant body. Two consecutive 128-row entries (rb even, rb odd)
// name the two halves of ONE 256-row window; they SPLIT the 32 k of block b
// instead of each doing half the rows: entry rb even owns k local 0..15 and
// rb odd owns k local 16..31, both write the block's 128-row halves (r = 0..127
// and r = 128..255). Every k window and every output element is touched once
// (the d scales are loaded by both entries, doubling only the d reads). An
// unpaired last 128-row block (row_blocks odd) runs all 32 k on its first 128
// rows. The index space, item count and descriptor match the Q4 strip form.
//
// VALUE CONTRACT (ggml dequantize_row_q8_0 order): w = q * d, q the signed
// int8 lane, d the block's f16 scale widened to IEEE f32, multiplied once in
// IEEE f32 and rounded once to f16 (round-to-nearest-even), with the IEEE sign
// bit restored on zero products (the TPC f32 multiply returns +0 for
// negative*0). The exact product needs no more than 18 significand bits, so
// the f32 multiply is exact and this equals dequantize_row_q8_0 followed by
// ggml_fp32_to_fp16 bit for bit. The sign fix is the Q4 dequant body's:
// ((H & P) & 0x80) + ((D & P) & 0x80) wraps to the XOR of the two sign bits
// in the f16 high byte; H is the natural-order half128 of the int8 codes, D
// the loaded f16 scale half128 (its sign mask is hoisted out of the k loop).

#include "sync_gaudi2.h"

// One contiguous 128-row half, Q4 dequant shape. H is the natural-order
// half128 of int8 codes (rows 0..127 or 128..255), D the matching natural-order
// f16 scale half128, DS the hoisted high-byte sign mask (D & MP).
#define STORE_HALF(H, D, DS, ROW, K)                                           \
    {                                                                          \
        const float128 fh_ = convert_half128_to_float128((H), SW_LINEAR);      \
        const float128 fd_ = convert_half128_to_float128((D), SW_LINEAR);      \
        float128 y_;                                                           \
        y_.v1 = v_f32_mul_b(fh_.v1, fd_.v1);                                   \
        y_.v2 = v_f32_mul_b(fh_.v2, fd_.v2);                                   \
        half128 o_ = convert_float128_to_half128(y_, SW_LINEAR | SW_RHNE);     \
        const uchar256 hs_ = v_u8_and_b((uchar256) (H), MP);                   \
        o_ = (half128) v_u8_or_b(v_u8_and_b((uchar256) o_, SIGN_CLR),          \
                                 v_u8_add_b(hs_, (DS)));                       \
        v_f16_st_tnsr((int5) {(ROW), (K), 0, 0, 0}, output, o_);               \
    }

void main(tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int nb  = get_dim_size(w_d, 1);          // 32-element blocks (K/32)
    const int NP  = get_dim_size(w_d, 0);          // n_pad: q plane k stride
    const int nrb = get_dim_size(output, 0) >> 7;  // 128-row blocks in the strip

    const uchar256 lid = read_lane_id_1b_b();
    // P = 0xFF on the high (odd) byte of every f16 lane, 0 elsewhere.
    const uchar256 bit0 = v_u8_and_b(lid, (uchar256) 1);
    const uchar256 P    = v_u8_sub_b((uchar256) 0, bit0);
    const uchar256 MP   = v_u8_and_b(P, (uchar256) 0x80);
    const uchar256 SIGN_CLR =
        v_u8_or_b(v_u8_sub_b((uchar256) 0xFF, P), v_u8_and_b(P, (uchar256) 0x7F));
    // Even lane 2q reads byte 2q+1 of its own 64-byte dual group.
    const uchar256 DIR = v_u8_or_b(v_u8_and_b(lid, (uchar256) 0x3F), (uchar256) 0x81);

    for (int it = start[0]; it < end[0]; ++it)
    {
        const int rb   = it % nrb;
        const int b    = it / nrb;
        const int k_half = rb & 1;
        const bool paired = (k_half != 0) || (rb + 1 < nrb);
        const int  row_local = (rb >> 1) * 256;
        const int  q_blk     = (rb >> 1) * 256;
        const int  k_blk     = b * 32;

        const half128  dl  = v_f16_ld_tnsr_b((int5) {row_local, b, 0, 0, 0}, w_d);
        const uchar256 dsl = v_u8_and_b((uchar256) dl, MP);

        if (paired)
        {
            const int kk0 = (k_half != 0) ? 16 : 0;
            const half128  dh  = v_f16_ld_tnsr_b((int5) {row_local + 128, b, 0, 0, 0}, w_d);
            const uchar256 dsh = v_u8_and_b((uchar256) dh, MP);

            _Pragma("clang loop unroll_count(2)")
            for (int j = 0; j < 16; ++j)
            {
                const int k = k_blk + kk0 + j;
                const char256 chunk =
                    v_i8_ld_tnsr_b((int5) {k * NP + q_blk, 0, 0, 0, 0}, w_q);

                const char256 e0 = v_i8_pack_b(chunk, SW_GROUP_0 | SW_STRIDE_2, (char256) 0);
                const char256 e1 = v_i8_pack_b(chunk, SW_GROUP_1 | SW_STRIDE_2, e0);
                const char256 eb = v_i8_mov_dual_group_pack_b(e1, SW_PACK21, (char256) 0);
                const char256 odd = v_i8_shuffle_b(chunk, DIR, 0, (char256) 0);
                const char256 o0 = v_i8_pack_b(odd, SW_GROUP_0 | SW_STRIDE_2, (char256) 0);
                const char256 o1 = v_i8_pack_b(odd, SW_GROUP_1 | SW_STRIDE_2, o0);
                const char256 ob = v_i8_mov_dual_group_pack_b(o1, SW_PACK21, (char256) 0);
                char256 c2 = v_i8_mov_dual_group_b(ob, 0xFFFFFFFFu, 0, 2, MkWr(1, 1), eb);
                c2 = v_i8_mov_dual_group_b(ob, 0xFFFFFFFFu, 1, 3, MkWr(1, 1), c2);
                const half256 hn = v_convert_i8_to_f16_all_b(c2);

                STORE_HALF(hn.v1, dl, dsl, row_local, k)
                STORE_HALF(hn.v2, dh, dsh, row_local + 128, k)
            }
        }
        else
        {
            _Pragma("clang loop unroll_count(2)")
            for (int j = 0; j < 32; ++j)
            {
                const int k = k_blk + j;
                const char256 chunk =
                    v_i8_ld_tnsr_b((int5) {k * NP + q_blk, 0, 0, 0, 0}, w_q);

                const char256 e0 = v_i8_pack_b(chunk, SW_GROUP_0 | SW_STRIDE_2, (char256) 0);
                const char256 e1 = v_i8_pack_b(chunk, SW_GROUP_1 | SW_STRIDE_2, e0);
                const char256 eb = v_i8_mov_dual_group_pack_b(e1, SW_PACK21, (char256) 0);
                const char256 odd = v_i8_shuffle_b(chunk, DIR, 0, (char256) 0);
                const char256 o0 = v_i8_pack_b(odd, SW_GROUP_0 | SW_STRIDE_2, (char256) 0);
                const char256 o1 = v_i8_pack_b(odd, SW_GROUP_1 | SW_STRIDE_2, o0);
                const char256 ob = v_i8_mov_dual_group_pack_b(o1, SW_PACK21, (char256) 0);
                char256 c2 = v_i8_mov_dual_group_b(ob, 0xFFFFFFFFu, 0, 2, MkWr(1, 1), eb);
                c2 = v_i8_mov_dual_group_b(ob, 0xFFFFFFFFu, 1, 3, MkWr(1, 1), c2);
                const half256 hn = v_convert_i8_to_f16_all_b(c2);

                STORE_HALF(hn.v1, dl, dsl, row_local, k)
            }
        }
    }
}
