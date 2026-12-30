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
// BODY (h1477 mac-permutation r2, the product body). The 256-row q window is
// read once per k and serves both 128-row output halves. The x2 integer MAC
// does the de-interleave instead of a byte shuffle: with an all-ones
// activation, a zero second pair and a zero start,
//   lane L = 1 * window[p(L)] = row L's signed weight as an exact int32
// (v_i8_mac_x2_b). convert_int256_to_float256 gives the exact f32 value,
// v_f32_mul_x2_b scales it by the widened f16 scale half128, and
// convert_float128_to_half128(y, SW_LINEAR | SW_RHNE) narrows once to f16 and
// stores one 256-B half. No de-interleave, no byte-trick convert, no sign
// fix. 25 VRF, no spills.
//
// K LOOP. `_Pragma("clang loop unroll_count(4)")` on both loops (paired 16 k,
// unpaired 32 k; both trip counts are multiples of 4) so four 256-byte
// window loads are in flight while the previous group is decoded.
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
// VALUE CONTRACT. On every non-zero value the result is bit-identical to
// ggml's dequantize_row_q8_0 followed by ggml_fp32_to_fp16: the signed int8
// lane widened to f32, multiplied once by the block's f16 scale widened to
// IEEE f32, and rounded once to f16 (round-to-nearest-even). The exact product
// needs at most 18 significand bits, so the f32 multiply is exact, including
// results that round to f16 +-Inf (e.g. 127 * 65504) and to f16 subnormals;
// NaN and Inf outputs match the reference bit for bit.
//
// The deviation from the reference is ONE-DIRECTIONAL and only in the sign of
// exact zero: the reference's -0.0 (0x8000) on an exact-zero product with a
// negative scale becomes +0.0 (0x0000), because the TPC f32 multiply returns
// +0 for a negative times zero. No non-zero value changes in any bit, and the
// kernel never produces -0.0 where the reference has +0.0. On the 27B Q8 full
// plane the -0.0 -> +0.0 count is 3,583,764 of 89,128,960 elements; +0 and -0
// compute the same in the MME. Accepted by the user on 2026-12-29.
//
// Why non-zero products are unaffected: r2 equals r1 (the same MAC-permutation
// body with an f32 sign-mask restore for -0.0; bit-exact on the card at three
// shapes, 0 mismatches) on every non-zero product, because r1's sign restore
// leaves a non-zero product's sign unchanged; the two bodies differ only where
// the product is exactly zero and the TPC multiply flushed the sign. The
// smallest non-zero product is 2^-24, a normal f32, so the TPC's flush of f32
// subnormals does not apply to the multiply; subnormal f16 results come only
// from the final rounding, the same path r4 uses.

#include "sync_gaudi2.h"

// One contiguous 128-row half: QF the natural-order float128 of the 128
// integer codes, FD the matching widened f32 scales.
#define STORE_HALF(QF, FD, ROW, K)                                             \
    {                                                                          \
        const float128 y_ = v_f32_mul_x2_b((QF), (FD).v1, (FD).v2);            \
        const half128 o_ = convert_float128_to_half128(y_, SW_LINEAR | SW_RHNE); \
        v_f16_st_tnsr((int5) {(ROW), (K), 0, 0, 0}, output, o_);               \
    }

void main(tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP  = get_dim_size(w_d, 0);          // n_pad: q plane k stride
    const int nrb = get_dim_size(output, 0) >> 7;  // 128-row blocks in the strip

    // MAC operands: all-ones activation, zero second pair, zero start.
    const char256 ones = (char256) 1;
    const char256 zeros = (char256) 0;
    const int256 zero_acc = {0, 0, 0, 0};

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
        const float128 fdl = convert_half128_to_float128(dl, SW_LINEAR);

        if (paired)
        {
            const int kk0 = (k_half != 0) ? 16 : 0;
            const half128  dh  = v_f16_ld_tnsr_b((int5) {row_local + 128, b, 0, 0, 0}, w_d);
            const float128 fdh = convert_half128_to_float128(dh, SW_LINEAR);

            _Pragma("clang loop unroll_count(4)")
            for (int j = 0; j < 16; ++j)
            {
                const int k = k_blk + kk0 + j;
                const char256 chunk =
                    v_i8_ld_tnsr_b((int5) {k * NP + q_blk, 0, 0, 0, 0}, w_q);

                // Lane L = window[p(L)] * 1: rows 0..255 in chunks v1..v4.
                const int256 ia = v_i8_mac_x2_b(ones, chunk, zeros, zeros, zero_acc);
                const float256 qf = convert_int256_to_float256(ia, SW_LINEAR);

                float128 qlo;
                qlo.v1 = qf.v1;  // rows 0..63
                qlo.v2 = qf.v2;  // rows 64..127
                float128 qhi;
                qhi.v1 = qf.v3;  // rows 128..191
                qhi.v2 = qf.v4;  // rows 192..255

                STORE_HALF(qlo, fdl, row_local, k)
                STORE_HALF(qhi, fdh, row_local + 128, k)
            }
        }
        else
        {
            _Pragma("clang loop unroll_count(4)")
            for (int j = 0; j < 32; ++j)
            {
                const int k = k_blk + j;
                const char256 chunk =
                    v_i8_ld_tnsr_b((int5) {k * NP + q_blk, 0, 0, 0, 0}, w_q);

                const int256 ia = v_i8_mac_x2_b(ones, chunk, zeros, zeros, zero_acc);
                const float256 qf = convert_int256_to_float256(ia, SW_LINEAR);

                float128 qlo;
                qlo.v1 = qf.v1;
                qlo.v2 = qf.v2;

                STORE_HALF(qlo, fdl, row_local, k)
            }
        }
    }
}
