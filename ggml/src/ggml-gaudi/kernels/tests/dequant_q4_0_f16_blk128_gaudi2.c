// dequant_q4_0_f16_blk128_gaudi2.c — h1364 item 0: Q4_0 blk128 repacked planes
// (the decode GEMV's own weight planes) -> f16 strip.
//
// BRING-UP PROBE body for the h1364 on-the-fly strip route, migrated from the
// original-GGUF-layout body (dequant_q4_0_f16_gaudi2.c) to READ THE REPACKED
// PLANES the decode body already keeps on the device, so the strip route can
// reuse that memory instead of a 170 MiB f16 copy per weight.
//
//   w_q : {bytes} u8    blk128shuf q plane.  Per (512-row item, 32-k block b,
//                       128-row block bi, cc 0..7) a 256-B chunk:
//                         byte 2r   = code(k = 4cc)     | code(k = 4cc + 1) << 4
//                         byte 2r+1 = code(k = 4cc + 2) | code(k = 4cc + 3) << 4
//                       for row r = 0..127 of the block (q4_0_blk128_repack_host).
//                       Flat byte index: item*nb*8192 + b*8192 + bi*2048 + cc*256.
//   w_d : {n_pad, nb} f16  the blk128shuf d plane (dst_d[b*n_pad + row]), nb =
//                       K/32.  A 128-lane load at {row, b} is block b's f16
//                       delta for rows row..row+127.
//   output : {rows, K} f16  strip in the MME `ab` B layout: dim0 = rows
//                       fastest, element (r, k) at base + (r + k*rows)*2 (the
//                       shape the h556 goldens emit, p.w = {n, k}).  The
//                       repacked plane produces exactly this orientation: one
//                       128-lane store per k is a contiguous 256-B run.
//
// BOTH source tensors are handed over with their VA already shifted to the
// strip's first 512-row item (w_q: + item0*nb*8192 bytes; w_d: + row0 f16
// elements), so the kernel addresses strip-local rows: row0 must be a 512-row
// multiple and rows a 128-row multiple.
//
// LANE ARITHMETIC.  v_convert_i8_to_f16_all_b(c) maps byte lane 2i of a
// char256 to h.v1 lane i and lane 2i+1 to h.v2 lane i.  With the chunk's byte
// 2r / 2r+1 layout above:
//   low-nibble decode  -> h.v1 = k 4cc     over rows 0..127
//                         h.v2 = k 4cc + 2 over rows 0..127
//   high-nibble decode -> h.v1 = k 4cc + 1 over rows 0..127
//                         h.v2 = k 4cc + 3 over rows 0..127
// so every output vector is 128 rows for one k, scaled lane-wise by the row's
// delta (the delta vector is a plain 128-lane f16 load of w_d).
//
// NO SCALAR LOADS.  The original-layout body re-read each block's f16 delta
// with two v_i8_ld_g scalar broadcast loads (the per-block scalar load the
// blk128 epilogue measured at ~70 ns/block, h1220/h1230 — eliminated there,
// never reformatted).  Here every input is a contiguous 256-B tensor load of
// the repacked plane; there is no v_i8_ld_g and no gather shuffle.
//
// VALUE CONTRACT (ggml dequantize_row_q4_0 order): code - 8, times the block's
// f16 delta in IEEE f32, rounded once to f16 (RHNE), with the IEEE sign bit
// restored on zero products (the TPC f32 multiply returns +0 for negative*0).
// The product of two f16 values is exact in f32, so this equals ggml's
// dequantize_row_q4_0 + ggml_fp32_to_fp16 bit for bit.
//
// Index space: dim0 = row_blocks * nb, flat; item = it / nb (row block,
// rb-major so a TPC's run walks b sequentially through the q plane),
// b = it % nb.

#include "sync_gaudi2.h"

// Convert a half128 of exact integer codes and a half128 of per-row f16
// scales to f32, multiply, round back to f16 (round-to-nearest-even), and
// restore the IEEE sign bit on zero products.
#define SCALE16(H, D, OUT)                                                     \
    {                                                                          \
        const float128 fh_ = convert_half128_to_float128((H), SW_LINEAR);      \
        const float128 fd_ = convert_half128_to_float128((D), SW_LINEAR);      \
        float128 y_;                                                           \
        y_.v1 = v_f32_mul_b(fh_.v1, fd_.v1);                                   \
        y_.v2 = v_f32_mul_b(fh_.v2, fd_.v2);                                   \
        (OUT) = convert_float128_to_half128(y_, SW_LINEAR | SW_RHNE);          \
        const uchar256 hs_ = v_u8_and_b(v_u8_and_b((uchar256) (H), P),         \
                                        (uchar256) 0x80);                      \
        const uchar256 ds_ = v_u8_and_b(v_u8_and_b((uchar256) (D), P),         \
                                        (uchar256) 0x80);                      \
        const uchar256 rb_ = (uchar256) (OUT);                                 \
        (OUT) = (half128) v_u8_or_b(v_u8_and_b(rb_, SIGN_CLR),                 \
                                    v_u8_add_b(hs_, ds_));                      \
    }

void main(tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int nb = get_dim_size(w_d, 1);  // 32-element blocks per row (K/32)

    const uchar256 lid = read_lane_id_1b_b();

    // byte-position parity (also the code-lane parity): P = 0xFF on odd lanes
    const uchar256 bit0 = v_u8_and_b(lid, (uchar256) 1);
    const uchar256 P    = v_u8_sub_b((uchar256) 0, bit0);
    const uchar256 SIGN_CLR = v_u8_or_b(
        v_u8_sub_b((uchar256) 0xFF, P), v_u8_and_b(P, (uchar256) 0x7F));

    for (int it = start[0]; it < end[0]; ++it)
    {
        const int rb        = it / nb;          // row block within the strip
        const int b         = it - rb * nb;     // 32-element block
        const int item      = rb >> 2;          // 512-row item within the strip
        const int bi        = rb & 3;           // 128-row block within the item
        const int row_local = rb * 128;
        const int q_blk     = item * nb * 8192 + bi * 2048 + b * 8192;
        const int k_blk     = b * 32;

        // one 128-lane f16 load: this row block's delta for block b
        const half128 d = v_f16_ld_tnsr_b((int5) {row_local, b, 0, 0, 0}, w_d);

        _Pragma("clang loop unroll(disable)")
        for (int cc = 0; cc < 8; ++cc)
        {
            // one contiguous 256-B tensor load: 128 rows x 2 packed bytes
            const uchar256 chunk = v_u8_ld_tnsr_b((int5) {q_blk + cc * 256, 0, 0, 0, 0}, w_q);
            const int k0 = k_blk + cc * 4;

            const uchar256 code_lo = v_u8_and_b(chunk, (uchar256) 0x0F);
            const half256 h_lo =
                v_convert_i8_to_f16_all_b(v_i8_sub_b((char256) code_lo, 8));
            half128 o0;
            SCALE16(h_lo.v1, d, o0)
            v_f16_st_tnsr((int5) {row_local, k0, 0, 0, 0}, output, o0);
            half128 o2;
            SCALE16(h_lo.v2, d, o2)
            v_f16_st_tnsr((int5) {row_local, k0 + 2, 0, 0, 0}, output, o2);

            const uchar256 code_hi = v_u8_shr_b(chunk, 4);
            const half256 h_hi =
                v_convert_i8_to_f16_all_b(v_i8_sub_b((char256) code_hi, 8));
            half128 o1;
            SCALE16(h_hi.v1, d, o1)
            v_f16_st_tnsr((int5) {row_local, k0 + 1, 0, 0, 0}, output, o1);
            half128 o3;
            SCALE16(h_hi.v2, d, o3)
            v_f16_st_tnsr((int5) {row_local, k0 + 3, 0, 0, 0}, output, o3);
        }
    }
}
