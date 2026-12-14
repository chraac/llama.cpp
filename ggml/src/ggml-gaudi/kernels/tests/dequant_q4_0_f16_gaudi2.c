// dequant_q4_0_f16_gaudi2.c — h1363: original GGUF Q4_0 strip -> f16 plane.
//
// BRING-UP PROBE body for the h1363 on-the-fly dequant route: the MME reads
// the produced f16 strip as its B operand (the `abt` plan, w_transposed:
// N rows, fcd = K, i.e. linear [rows][K] with K contiguous).
//
//   src : {row_bytes, rows} u8   ORIGINAL ggml Q4_0 layout, row-major.
//                                row_bytes = (K/32) * 18; each 32-weight block
//                                is block_q4_0 { f16 d; u8 qs[16] }.
//   dst : {K, rows} f16          output strip, [rows][K] with K contiguous:
//                                element (k, row) is at dst + row*K + k.
//
// The call site owns row0 / strip placement: it passes the source base at
// row0's first block and the destination base at the plane's dst + row0*K
// elements (the launcher's tensor descriptor scalar fields carry the base
// addresses, the per-row byte count and the row count).  The kernel writes
// rows 0..rows-1 relative to its dst base.
//
// VALUE CONTRACT (ggml dequantize_row_q4_0 order): for block b of a row,
//   x[32b + j]      = (qs[j] & 0x0F) - 8   * d
//   x[32b + j + 16] = (qs[j] >>   4) - 8   * d
// d is the block's f16 scale.  The product of two f16 values is exact in f32
// (11+11 significand bits fit in f32's 24), so an IEEE f32 multiply followed
// by one round-to-nearest-even to f16 equals ggml's dequant product.
//
// LANE ARITHMETIC (measured in the sim census):
//   * `v_convert_i8_to_f16_all_b(c)` maps c lane 2i -> h.v1 lane i and c lane
//     2i+1 -> h.v2 lane i (2-way de-interleave).  For a 256-element (8-block)
//     chunk the code vector is laid out as: group g = c lanes 64g..64g+63 has
//       even lanes: block g's 32 elements   -> h.v1 lanes 32g..32g+31
//       odd  lanes: block g+4's 32 elements -> h.v2 lanes 32g..32g+31
//     within group g, local lane r = 2w + p has qs index j = (r>>1)&15, low
//     nibble when r < 32 and high nibble when r >= 32.
//   * A block's 16 qs bytes are gathered by ONE 256-B load whose window for
//     block b's target group g = b&3 starts at the block's first byte:
//     load at C + 18b - 64*(b&3), shuffle with dir = 0x80 | (2 + j), which is
//     < 32 (the simulated shuffle's lower-range form), then mask to the lanes
//     (group g, parity p = b>>2).  All 8 blocks of a chunk cost 8 loads and 8
//     shuffles; the union of the 8 masked results is the code vector.
//   * The main loop starts at block 8 (C = 144, so C - 138 = 6 >= 0).  The
//     first 8 blocks use the 2-block path: block A and block B each get their
//     own load at their own first byte and the two shuffles are merged by
//     even/odd lane parity (h.v1/h.v2 lanes 0..31); two 32-lane partial
//     stores place them.  One rolled loop drives pair, main and single paths
//     so each tensor access has a single coordinate template (0 SLM spill).
//   * Scales: a 16-bit f16 is two little-endian bytes; its low/high byte is
//     placed on even/odd byte lanes of a half128 and the vector is bit-cast.
//     The multiply is done in f32 and rounded back to f16 (the TPC f16
//     multiply flushes subnormal results to zero).  The TPC f32 multiply
//     returns +0 for negative*0, so the IEEE sign bit sign(H) XOR sign(D) is
//     restored on every output lane.
//
// Index space: dim0 = rows (one work item per row), dim1 = 1.

#include "sync_gaudi2.h"

// 256-lane byte-wise nibble decode: low nibble on lanes with bit5 == 0
// (local lane r < 32), high nibble on r >= 32.
#define NIBBLE_DECODE(GTH, M, NM)                                              \
    ((uchar256) v_u8_or_b(                                                     \
        v_u8_and_b(v_u8_and_b((GTH), (uchar256) 0x0F), (NM)),                  \
        v_u8_and_b(v_u8_and_b(v_u8_shr_b((GTH), 4), (uchar256) 0x0F), (M))))

// group-relative i8 shuffle gather
#define LOAD_SHUF(RAW, DIR)                                                    \
    ((uchar256) v_i8_shuffle_b((char256) (RAW), (DIR), 0, (char256) 0))

// equality mask: 0xFF where the byte is zero, 0 elsewhere
#define EQV(DIFF)                                                              \
    v_u8_sub_b(                                                                \
        v_u8_shr_b(                                                            \
            v_u8_or_b((DIFF), v_u8_sub_b((uchar256) 0, (DIFF))), 7),           \
        (uchar256) 1)

// Broadcast one block's f16 delta (stored little-endian at BYTEOFF) into a
// half128: even byte lanes get the low byte, odd byte lanes the high byte,
// then reinterpret the 256-byte vector as 128 f16 lanes.
#define DBROADCAST(BYTEOFF, ROW, DV)                                           \
    {                                                                          \
        const char256 dlo =                                                    \
            v_i8_ld_g(gen_addr((int5) {(BYTEOFF), (ROW), 0, 0, 0}, src));      \
        const char256 dhi =                                                    \
            v_i8_ld_g(gen_addr((int5) {(BYTEOFF) + 1, (ROW), 0, 0, 0}, src));  \
        const uchar256 db = v_u8_or_b(v_u8_and_b((uchar256) dlo, nmP),         \
                                      v_u8_and_b((uchar256) dhi, P));          \
        (DV) = (half128) db;                                                   \
    }

// Per-block deltas for 4 consecutive blocks (byte offset BYTEOFF of block 0):
// byte group g (64 bytes = 32 f16 lanes) gets block g's delta.  Rolled so the
// two scalar-load sites and their coordinate template are shared by all 4.
#define DVEC4(BYTEOFF, ROW, DV)                                                \
    {                                                                          \
        uchar256 db_ = (uchar256) 0;                                           \
        _Pragma("clang loop unroll(disable)")                                  \
        for (int t_ = 0; t_ < 4; ++t_)                                         \
        {                                                                      \
            const int off_ = (BYTEOFF) + 18 * t_;                              \
            const char256 l_ =                                                 \
                v_i8_ld_g(gen_addr((int5) {off_, (ROW), 0, 0, 0}, src));       \
            const char256 h_ =                                                 \
                v_i8_ld_g(gen_addr((int5) {off_ + 1, (ROW), 0, 0, 0}, src));   \
            const uchar256 mt_ =                                               \
                EQV(v_u8_sub_b(grp, (uchar256) t_));                 \
            const uchar256 lo_ =                                               \
                v_u8_and_b(v_u8_and_b((uchar256) l_, mt_), nmP);               \
            const uchar256 hi_ =                                               \
                v_u8_and_b(v_u8_and_b((uchar256) h_, mt_), P);                 \
            db_ = v_u8_or_b(db_, v_u8_or_b(lo_, hi_));                         \
        }                                                                      \
        (DV) = (half128) db_;                                                  \
    }

// Convert a half128 of exact integer codes and a half128 of per-block f16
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

// One 2-block / 64-element path (blocks BB, BB+1).
#define PAIR_PATH(BB, ROW, K0)                                                 \
    {                                                                          \
        const int BB_ = (BB);                                                  \
        const int ROW_ = (ROW);                                                \
        const int K0_ = (K0);                                                  \
        const uchar256 rawA =                                                  \
            v_u8_ld_tnsr_b((int5) {BB_ * 18, ROW_, 0, 0, 0}, src);             \
        const uchar256 rawB =                                                  \
            v_u8_ld_tnsr_b((int5) {BB_ * 18 + 18, ROW_, 0, 0, 0}, src);        \
        const uchar256 shA = LOAD_SHUF(rawA, dir);                             \
        const uchar256 shB = LOAD_SHUF(rawB, dir);                             \
        const uchar256 gth = v_u8_or_b(v_u8_and_b(shA, nmP),                   \
                                       v_u8_and_b(shB, P));                    \
        const uchar256 code = NIBBLE_DECODE(gth, m_hi, nm_hi);                 \
        const char256 qv = v_i8_sub_b((char256) code, 8);                      \
        const half256 hv = v_convert_i8_to_f16_all_b(qv);                      \
        half128 dA;                                                            \
        half128 dB;                                                            \
        DBROADCAST(BB_ * 18, ROW_, dA)                                         \
        DBROADCAST(BB_ * 18 + 18, ROW_, dB)                                    \
        half128 rA;                                                            \
        half128 rB;                                                            \
        SCALE16(hv.v1, dA, rA)                                                 \
        SCALE16(hv.v2, dB, rB)                                                 \
        v_f16_st_tnsr_partial((int5) {K0_, ROW_, 0, 0, 0}, dst, rA, 31, 0);    \
        v_f16_st_tnsr_partial((int5) {K0_ + 32, ROW_, 0, 0, 0}, dst, rB, 31, 0); \
    }

// One 8-block / 256-element main chunk (BB >= 8).  The 8 gathers are one
// rolled loop, so there is a single 256-B load coordinate template.
#define MAIN256(BB, ROW)                                                       \
    {                                                                          \
        const int BB_ = (BB);                                                  \
        const int ROW_ = (ROW);                                                \
        const int C_  = BB_ * 18;                                              \
        const int K0_ = BB_ * 32;                                              \
        uchar256 gth_ = (uchar256) 0;                                          \
        _Pragma("clang loop unroll(disable)")                                  \
        for (int t_ = 0; t_ < 8; ++t_)                                         \
        {                                                                      \
            const uchar256 raw_ = v_u8_ld_tnsr_b(                              \
                (int5) {C_ + 18 * t_ - 64 * (t_ & 3), ROW_, 0, 0, 0}, src);    \
            const uchar256 sh_ = LOAD_SHUF(raw_, dir);                         \
            const uchar256 mg_ =                                               \
                EQV(v_u8_sub_b(grp, (uchar256) (t_ & 3)));           \
            const uchar256 mp_ =                                               \
                EQV(v_u8_sub_b(bit0, (uchar256) (t_ >> 2)));         \
            gth_ = v_u8_or_b(gth_, v_u8_and_b(sh_, v_u8_and_b(mg_, mp_)));      \
        }                                                                      \
        const uchar256 code = NIBBLE_DECODE(gth_, m_hi, nm_hi);                \
        const char256 qv = v_i8_sub_b((char256) code, 8);                      \
        const half256 hv = v_convert_i8_to_f16_all_b(qv);                      \
        half128 d0;                                                            \
        half128 d1;                                                            \
        DVEC4(C_, ROW_, d0)                                                    \
        DVEC4(C_ + 72, ROW_, d1)                                               \
        half128 r0;                                                            \
        half128 r1;                                                            \
        SCALE16(hv.v1, d0, r0)                                                 \
        SCALE16(hv.v2, d1, r1)                                                 \
        v_f16_st_tnsr((int5) {K0_, ROW_, 0, 0, 0}, dst, r0);                   \
        v_f16_st_tnsr((int5) {K0_ + 128, ROW_, 0, 0, 0}, dst, r1);             \
    }

void main(tensor src, tensor dst, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int row_bytes = get_dim_size(src, 0);
    const int n_rows    = get_dim_size(src, 1);
    const int B         = row_bytes / 18;  // 32-element blocks per row
    const int r_end     = end[0] < n_rows ? end[0] : n_rows;

    const uchar256 lid = read_lane_id_1b_b();

    // ---- lane constants ------------------------------------------------
    // byte-position parity (also the code-lane parity): P = 0xFF on odd lanes
    const uchar256 bit0 = v_u8_and_b(lid, (uchar256) 1);
    const uchar256 P    = v_u8_sub_b((uchar256) 0, bit0);
    const uchar256 nmP  = v_u8_sub_b((uchar256) 0xFF, P);
    const uchar256 SIGN_CLR = v_u8_or_b(
        nmP, v_u8_and_b(P, (uchar256) 0x7F));

    // nibble pick: bit5 (local lane < 32 -> low, >= 32 -> high)
    const uchar256 bit5 = v_u8_and_b(v_u8_shr_b(lid, 5), (uchar256) 1);
    const uchar256 m_hi = v_u8_sub_b((uchar256) 0, bit5);
    const uchar256 nm_hi = v_u8_sub_b((uchar256) 0xFF, m_hi);

    // 64-lane group index and the qs-byte shuffle direction (< 32)
    const uchar256 grp = v_u8_shr_b(lid, 6);
    const uchar256 j = v_u8_and_b(v_u8_shr_b(lid, 1), (uchar256) 15);
    const uchar256 dir = (uchar256) v_u8_or_b(
        (uchar256) 0x80, v_u8_add_b(j, (uchar256) 2));

    for (int r = start[0]; r < r_end; ++r)
    {
        int b = 0;
        _Pragma("clang loop unroll(disable)")
        while (b < B)
        {
            if (b >= 8 && b + 8 <= B)
            {
                MAIN256(b, r)
                b += 8;
            }
            else if (b + 2 <= B)
            {
                PAIR_PATH(b, r, b * 32)
                b += 2;
            }
            else
            {
                const int5 P0 = {b * 18, r, 0, 0, 0};
                const uchar256 raw = v_u8_ld_tnsr_b(P0, src);
                const uchar256 gth = LOAD_SHUF(raw, dir);
                const uchar256 code = NIBBLE_DECODE(gth, m_hi, nm_hi);
                const char256 qv = v_i8_sub_b((char256) code, 8);
                const half256 hv = v_convert_i8_to_f16_all_b(qv);
                half128 dA;
                DBROADCAST(b * 18, r, dA)
                half128 rA;
                SCALE16(hv.v1, dA, rA)
                v_f16_st_tnsr_partial((int5) {b * 32, r, 0, 0, 0}, dst, rA, 31, 0);
                b += 1;
            }
        }
    }
}
