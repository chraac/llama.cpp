// dequant_q4_0_f16_blk128_dhoist_gaudi2.c — hoisted-delta A/B variant of the
// shipped dequant_q4_0_f16_blk128_gaudi2.c (h1364 repacked-plane Q4_0 -> f16
// strip body).
//
// TEST PROBE. Same tensors, lane arithmetic and value contract as the shipped
// body; the ONLY change is that the per-item f16 delta D is converted to f32
// (fd) and its IEEE sign mask (ds) is extracted ONCE per work item, outside
// the cc loop, instead of on every SCALE16 call (4 calls per 256-B chunk x 8
// chunks = 32x per item). The shipped body redoes both from the same `d` on
// every call.
//
// Value contract unchanged and bit-for-bit: code - 8, times the block's f16
// delta in IEEE f32, rounded once to f16 (RHNE), with the IEEE sign bit
// restored on zero products (the TPC f32 multiply returns +0 for negative*0).
// The sign restore is ((H & P) & 0x80) + (ds), where ds = ((D & P) & 0x80) is
// hoisted; the H half is still per-k because H differs per k.
//
// Input/output layout, software-pipelined item loop and unroll choice are the
// shipped body's (see dequant_q4_0_f16_blk128_gaudi2.c for the full contract).
// Probe ELF only: loaded by name from the dequant_q4_0_f16_blk128 rung or the
// kxn_strip rung (GAUDI_DQ4B_KERNEL / GAUDI_KXN_DQ_KERNEL); no glue blob, no
// dispatch name.

#include "sync_gaudi2.h"

// Convert a half128 of exact integer codes and a half128 of per-row f16
// scales (already converted to f32 in FD) to f32, multiply, round back to f16
// (round-to-nearest-even), and restore the IEEE sign bit on zero products.
// DS is the hoisted sign mask of the same delta D: ((D & P) & 0x80).
#define SCALE16(H, FD, DS, OUT)                                                \
    {                                                                          \
        const float128 fh_ = convert_half128_to_float128((H), SW_LINEAR);      \
        float128 y_;                                                           \
        y_.v1 = v_f32_mul_b(fh_.v1, (FD).v1);                                  \
        y_.v2 = v_f32_mul_b(fh_.v2, (FD).v2);                                  \
        (OUT) = convert_float128_to_half128(y_, SW_LINEAR | SW_RHNE);          \
        const uchar256 hs_ = v_u8_and_b(v_u8_and_b((uchar256) (H), P),         \
                                        (uchar256) 0x80);                      \
        const uchar256 rb_ = (uchar256) (OUT);                                 \
        (OUT) = (half128) v_u8_or_b(v_u8_and_b(rb_, SIGN_CLR),                 \
                                    v_u8_add_b(hs_, (DS)));                    \
    }

// One 256-B chunk: 128 rows x 2 packed bytes = 4 consecutive k (CC*4 + q).
#define DECODE_STORE(CH, CC)                                                   \
    {                                                                          \
        const uchar256 chunk_ = (CH);                                          \
        const int     k0_     = k_blk + (CC) * 4;                              \
        const uchar256 code_lo_ = v_u8_and_b(chunk_, (uchar256) 0x0F);         \
        const half256  h_lo_ =                                                 \
            v_convert_i8_to_f16_all_b(v_i8_sub_b((char256) code_lo_, 8));      \
        half128 o0_;                                                           \
        SCALE16(h_lo_.v1, fd, ds, o0_)                                         \
        v_f16_st_tnsr((int5) {row_local, k0_, 0, 0, 0}, output, o0_);          \
        half128 o2_;                                                           \
        SCALE16(h_lo_.v2, fd, ds, o2_)                                         \
        v_f16_st_tnsr((int5) {row_local, k0_ + 2, 0, 0, 0}, output, o2_);      \
        const uchar256 code_hi_ = v_u8_shr_b(chunk_, 4);                       \
        const half256  h_hi_ =                                                 \
            v_convert_i8_to_f16_all_b(v_i8_sub_b((char256) code_hi_, 8));      \
        half128 o1_;                                                           \
        SCALE16(h_hi_.v1, fd, ds, o1_)                                         \
        v_f16_st_tnsr((int5) {row_local, k0_ + 1, 0, 0, 0}, output, o1_);      \
        half128 o3_;                                                           \
        SCALE16(h_hi_.v2, fd, ds, o3_)                                         \
        v_f16_st_tnsr((int5) {row_local, k0_ + 3, 0, 0, 0}, output, o3_);      \
    }

void main(tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int nb   = get_dim_size(w_d, 1);        // 32-element blocks per row (K/32)
    const int nrb  = get_dim_size(output, 0) >> 7; // 128-row blocks in the strip

    const uchar256 lid = read_lane_id_1b_b();

    // byte-position parity (also the code-lane parity): P = 0xFF on odd lanes
    const uchar256 bit0 = v_u8_and_b(lid, (uchar256) 1);
    const uchar256 P    = v_u8_sub_b((uchar256) 0, bit0);
    const uchar256 SIGN_CLR = v_u8_or_b(
        v_u8_sub_b((uchar256) 0xFF, P), v_u8_and_b(P, (uchar256) 0x7F));

    // Software-pipelined item loop: each item's w_d delta load is issued one
    // item ahead, so its latency overlaps the previous item's decode instead
    // of stalling at every item start (clang does not pipeline the outer loop:
    // the v2 asm issued ld_tnsr V4 then converted it two bundles later).
    int rb = start[0] % nrb;
    int b  = start[0] / nrb;
    half128 d = v_f16_ld_tnsr_b((int5) {rb * 128, b, 0, 0, 0}, w_d);
    for (int it = start[0]; it < end[0]; ++it)
    {
        const int item      = rb >> 2;          // 512-row item within the strip
        const int bi        = rb & 3;           // 128-row block within the item
        const int row_local = rb * 128;
        const int q_blk     = item * nb * 8192 + bi * 2048 + b * 8192;
        const int k_blk     = b * 32;

        // next item's coordinates (b-major: rb + 1, wrapping to the next b);
        // the last item reloads its own delta (harmless, keeps the load
        // unconditional)
        int rbn = rb + 1;
        int bn  = b;
        if (rbn == nrb) {
            rbn = 0;
            bn  = b + 1;
        }
        if (it + 1 >= end[0]) {
            rbn = rb;
            bn  = b;
        }
        const half128 d_next = v_f16_ld_tnsr_b((int5) {rbn * 128, bn, 0, 0, 0}, w_d);

        // h1398: hoist the current item's delta conversion and sign mask out
        // of the cc loop (the shipped body recomputes both on every SCALE16).
        const float128 fd = convert_half128_to_float128(d, SW_LINEAR);
        const uchar256 ds = v_u8_and_b(v_u8_and_b((uchar256) d, P),
                                       (uchar256) 0x80);

        // two chunks per iteration so two chunk loads are in flight; 4
        // (unroll_count(4)) hit VRF 41 + a 2560-B VLM spill (over budget).
        _Pragma("clang loop unroll_count(2)")
        for (int cc = 0; cc < 8; ++cc)
        {
            const uchar256 chunk =
                v_u8_ld_tnsr_b((int5) {q_blk + cc * 256, 0, 0, 0, 0}, w_q);
            DECODE_STORE(chunk, cc)
        }
        d  = d_next;
        rb = rbn;
        b  = bn;
    }
}
