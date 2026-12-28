// dequant_q8_0_f16_gaudi2.c — h1472 Item 0: Q8_0 natural plane (the decode
// Q8_0 GEMV's own w_q / w_d planes) -> f16 MME `ab` B strip.
//
// BRING-UP PROBE body for the h1472 Q8_0 on-the-fly strip route. The source is
// the Q8_0 NATURAL PLANE only (q8_0_repack_host / q8_repack_ensure): no second
// repack, no Q8-only plane, no change to the plane the GEMV reads.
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
// THE 128-ROW READ OF THE STRIDED BYTES. Inside a 256-row block the natural
// plane stores the 256 rows of one k as a 256-byte window; within each group
// of 4 bytes p = 4q + 2*b7 + b6 the rows are q, q+64, q+128, q+192. A 256-byte
// tensor load is the smallest byte load, so the kernel reads the full 256-row
// window once per k and serves BOTH 128-row output halves from it:
//   v_convert_i8_to_f16_all_b(chunk) splits even byte lanes into h.v1 and odd
//   into h.v2. With the window layout above:
//     h.v1 lane i = window[2i]   = row      (i>>1) + 128*(i&1)  (0..63 / 128..191)
//     h.v2 lane i = window[2i+1] = row 64 + (i>>1) + 128*(i&1)  (64..127 / 192..255)
//   The SWIZZLED (default, options = 0) half128 -> float128 convert is the
//   exact inverse on those expanded lanes (fold lane 2j -> f.v1[j], 2j+1 ->
//   f.v2[j]):
//     qa = convert(h.v1, 0): .v1 = rows 0..63,   .v2 = rows 128..191
//     qb = convert(h.v2, 0): .v1 = rows 64..127, .v2 = rows 192..255
//   The two w_d loads widened with SW_LINEAR are fdl (v1 rows 0..63, v2 rows
//   64..127) and fdh (v1 rows 128..191, v2 rows 192..255). Two x2 multiplies
//   pair every quarter with its own scale:
//     m = v_f32_mul_x2_b(qa, fdl.v1, fdh.v1)  -> .v1 rows 0..63,  .v2 128..191
//     n = v_f32_mul_x2_b(qb, fdl.v2, fdh.v2)  -> .v1 rows 64..127, .v2 192..255
//   and {m.v1, n.v1} / {m.v2, n.v2} are the contiguous 128-row float128s
//   (rows 0..127 / 128..255) that SW_LINEAR float128 -> half128 packs into one
//   256-B store each.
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
// in the f16 high byte; H here is the natural-order float128 of the integer
// codes converted back to half128 with SW_LINEAR, D the loaded f16 scale
// half128 (its sign mask is hoisted out of the k loop).

#include "sync_gaudi2.h"

// Store one contiguous 128-row half: QF is the natural-order float128 of the
// 128 signed int8 codes (v1 = rows 0..63, v2 = 64..127), Y the matching f32
// products, DS the hoisted high-byte sign mask of the f16 scales. Round once
// to f16 RHNE, restore sign(q) XOR sign(d) on every lane, store the column.
#define STORE_HALF(QF, Y, DS, ROW, K)                                          \
    {                                                                          \
        half128 o_ = convert_float128_to_half128((Y), SW_LINEAR | SW_RHNE);    \
        const half128 qh_ = convert_float128_to_half128((QF), SW_LINEAR);      \
        const uchar256 hs_ = v_u8_and_b((uchar256) qh_, MP);                   \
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

    for (int it = start[0]; it < end[0]; ++it)
    {
        const int rb   = it % nrb;
        const int b    = it / nrb;
        const int k_half = rb & 1;
        // rb odd always has its even partner; rb even has a partner unless it
        // is the unpaired last 128-row block of an odd-row_blocks strip.
        const bool paired = (k_half != 0) || (rb + 1 < nrb);
        const int  kk0    = (paired && k_half != 0) ? 16 : 0;
        const int  kk1    = paired ? (k_half != 0 ? 32 : 16) : 32;
        const bool do_hi  = paired;
        const int  row_local = (rb >> 1) * 256;  // 256-row window's strip-local row
        const int  q_blk     = (rb >> 1) * 256;  // its byte offset in the q window
        const int  k_blk     = b * 32;

        const half128  dl  = v_f16_ld_tnsr_b((int5) {row_local, b, 0, 0, 0}, w_d);
        const float128 fdl = convert_half128_to_float128(dl, SW_LINEAR);
        const uchar256 dsl = v_u8_and_b((uchar256) dl, MP);
        half128  dh;
        float128 fdh;
        uchar256 dsh;
        if (do_hi)
        {
            dh  = v_f16_ld_tnsr_b((int5) {row_local + 128, b, 0, 0, 0}, w_d);
            fdh = convert_half128_to_float128(dh, SW_LINEAR);
            dsh = v_u8_and_b((uchar256) dh, MP);
        }

        for (int kk = kk0; kk < kk1; ++kk)
        {
            const int k = k_blk + kk;
            const char256 chunk =
                v_i8_ld_tnsr_b((int5) {k * NP + q_blk, 0, 0, 0, 0}, w_q);
            const half256 h = v_convert_i8_to_f16_all_b(chunk);

            // Swizzled widening: qa = {rows 0..63, rows 128..191},
            // qb = {rows 64..127, rows 192..255}.
            const float128 qa = convert_half128_to_float128(h.v1, 0);
            const float128 qb = convert_half128_to_float128(h.v2, 0);
            float128 qlo;
            qlo.v1 = qa.v1;
            qlo.v2 = qb.v1;
            if (do_hi)
            {
                // m = {rows 0..63, 128..191}, n = {rows 64..127, 192..255};
                // reassemble into the two contiguous 128-row products.
                const float128 m = v_f32_mul_x2_b(qa, fdl.v1, fdh.v1);
                const float128 n = v_f32_mul_x2_b(qb, fdl.v2, fdh.v2);
                float128 ylo;
                ylo.v1 = m.v1;
                ylo.v2 = n.v1;
                STORE_HALF(qlo, ylo, dsl, row_local, k)
                float128 yhi;
                yhi.v1 = m.v2;
                yhi.v2 = n.v2;
                float128 qhi;
                qhi.v1 = qa.v2;
                qhi.v2 = qb.v2;
                STORE_HALF(qhi, yhi, dsh, row_local + 128, k)
            }
            else
            {
                float128 ylo;
                ylo.v1 = v_f32_mul_b(qa.v1, fdl.v1);  // rows 0..63
                ylo.v2 = v_f32_mul_b(qb.v1, fdl.v2);  // rows 64..127
                STORE_HALF(qlo, ylo, dsl, row_local, k)
            }
        }
    }
}
