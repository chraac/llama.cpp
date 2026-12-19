// tests/test-gaudi-q8-repack.cpp — host-side pin for the Q8_0 weight layout
// (q8_0-plan.md Q1/Q3 contract).
//
// The int8 GEMV kernel reads:
//   w_q: byte k*N + blk*256 + p  == weight q of row blk*256 + (p>>1) + 128*(p&1)
//   w_d: element b*N + row       == that row's block-b fp16 scale
// because `mac.i8` deinterleaves its operands (measured lane map
// lane = 128*(p&1) + (p>>1), h4-oracle-notes §11) while the scales are
// multiplied lane-wise in natural row order.
//
// This test builds real Q8_0 blocks with ggml's own quantizer and checks the
// permutation byte for byte, without a device — the fastest way to catch the
// one mistake this plan says is most likely (getting the interleave backwards,
// or interleaving w_d too).

#include "gaudi-ops.h"
#include "gaudi-moe-id.h"

#include "ggml.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

// the ggml Q8_0 block, spelled out rather than included from a private header
struct q8_0_block {
    uint16_t d;        // fp16 scale
    int8_t   qs[32];   // quantized values
};
static_assert(sizeof(q8_0_block) == 34, "Q8_0 block layout");

// build a row-contiguous Q8_0 tensor the way ggml does
std::vector<uint8_t> make_q8_0(uint32_t k, uint32_t n) {
    const uint32_t nb = k / 32;

    std::vector<float> src((size_t) k * n);
    for (uint32_t row = 0; row < n; row++) {
        for (uint32_t i = 0; i < k; i++) {
            // deterministic, row- and k-dependent, with sign changes
            src[(size_t) row * k + i] = std::sin(0.017f * (float) (row * 13 + i * 7)) * (1.0f + (float) (i % 5));
        }
    }

    std::vector<uint8_t> dst((size_t) n * nb * 34);
    const size_t         written = ggml_quantize_chunk(GGML_TYPE_Q8_0, src.data(), dst.data(), 0, n, k, nullptr);
    EXPECT_EQ(written, dst.size());
    return dst;
}

const q8_0_block * block_at(const std::vector<uint8_t> & src, uint32_t nb, uint32_t row, uint32_t b) {
    return (const q8_0_block *) (src.data() + ((size_t) row * nb + b) * 34);
}

// the inverse of the kernel's measured x2 lane map: accumulator lane L reads
// weight-window byte 4*(L&63) + 2*((L>>7)&1) + ((L>>6)&1)
uint32_t pos_of_row(uint32_t loc) {
    return 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
}

// ... and the row a window byte carries
uint32_t row_of_position(uint32_t loc) {
    return (loc >> 2) + 64 * ((loc >> 1) & 1) + 128 * (loc & 1);
}

void check_repack(uint32_t k, uint32_t n) {
    const uint32_t nb    = k / 32;
    const uint32_t n_pad = (n + 255) / 256 * 256;

    const std::vector<uint8_t> src = make_q8_0(k, n);

    // a caller-owned tail (rows [n, n_pad)) starts zeroed, like the dispatch
    std::vector<int8_t>   dst_q((size_t) n_pad * k, 0);
    std::vector<uint16_t> dst_d((size_t) n_pad * nb, 0);
    ggml::gaudi::q8_0_repack_host(src.data(), k, n, n_pad, dst_q.data(), dst_d.data());

    for (uint32_t row = 0; row < n; row++) {
        const uint32_t blk = row / 256;
        const uint32_t loc = row % 256;
        const uint32_t pos = pos_of_row(loc);
        for (uint32_t b = 0; b < nb; b++) {
            const q8_0_block * blk_src = block_at(src, nb, row, b);
            for (uint32_t kk = 0; kk < 32; kk++) {
                ASSERT_EQ(dst_q[(size_t) (b * 32 + kk) * n_pad + blk * 256 + pos], blk_src->qs[kk])
                    << "row " << row << " block " << b << " k " << kk;
            }
            ASSERT_EQ(dst_d[(size_t) b * n_pad + row], blk_src->d) << "row " << row << " block " << b;
        }
    }

    // every byte a padded row could have written must still be zero: the
    // kernel reads those rows and must find nothing (their outputs are
    // discarded by the tail predicate)
    for (uint32_t row = n; row < n_pad; row++) {
        const uint32_t blk = row / 256;
        const uint32_t loc = row % 256;
        const uint32_t pos = pos_of_row(loc);
        for (uint32_t kk = 0; kk < k; kk++) {
            ASSERT_EQ(dst_q[(size_t) kk * n_pad + blk * 256 + pos], 0) << "padded row " << row << " k " << kk;
        }
        for (uint32_t b = 0; b < nb; b++) {
            ASSERT_EQ(dst_d[(size_t) b * n_pad + row], 0) << "padded row " << row << " block " << b;
        }
    }
}

}  // namespace

// one 256-row block, a single K block; the smallest shape the kernel takes
TEST(GaudiQ8Repack, OneBlockOneKBlock) { check_repack(32, 256); }

// two row blocks and two K blocks: the row/position mapping repeats per block,
// the K plane stride is the full padded N
TEST(GaudiQ8Repack, TwoBlocksTwoKBlocks) { check_repack(64, 512); }

// a decode-shaped weight (N=4096, K=1024) — the shape the Q8_0 perf rung uses
TEST(GaudiQ8Repack, DecodeShape) { check_repack(1024, 4096); }

// a row count that is not a 256 multiple: the tail rows pad and stay zero
TEST(GaudiQ8Repack, PaddedTail) { check_repack(64, 300); }

// one row: the whole 256-lane block is padding except lane 0
TEST(GaudiQ8Repack, SingleRow) { check_repack(32, 1); }

// every position in the block is written exactly once — a duplicated position
// would leave a row unpinned to its lane, which passes a small spot-check
TEST(GaudiQ8Repack, PositionPermutationIsBijective) {
    std::vector<int> seen(256, 0);
    for (uint32_t loc = 0; loc < 256; loc++) {
        const uint32_t row = row_of_position(loc);
        ASSERT_LT(row, 256u);
        seen[row]++;
    }
    for (uint32_t row = 0; row < 256; row++) {
        ASSERT_EQ(seen[row], 1) << "row " << row;
    }
}

// ---- Q4_0 (h4-next-plan N2) ------------------------------------------------

namespace {

// ggml's Q4_0 block, spelled out: fp16 scale + 16 packed bytes (32 values).
struct q4_0_block {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(q4_0_block) == 18, "Q4_0 block layout");

std::vector<uint8_t> make_q4_0(uint32_t k, uint32_t n) {
    const uint32_t nb = k / 32;

    std::vector<float> src((size_t) k * n);
    for (uint32_t row = 0; row < n; row++) {
        for (uint32_t i = 0; i < k; i++) {
            src[(size_t) row * k + i] = std::sin(0.017f * (float) (row * 13 + i * 7)) * (1.0f + (float) (i % 5));
        }
    }

    std::vector<uint8_t> dst((size_t) n * nb * 18);
    const size_t         written = ggml_quantize_chunk(GGML_TYPE_Q4_0, src.data(), dst.data(), 0, n, k, nullptr);
    EXPECT_EQ(written, dst.size());
    return dst;
}

const q4_0_block * q4_block_at(const std::vector<uint8_t> & src, uint32_t nb, uint32_t row, uint32_t b) {
    return (const q4_0_block *) (src.data() + ((size_t) row * nb + b) * 18);
}

void check_repack_q4(uint32_t k, uint32_t n) {
    const uint32_t nb    = k / 32;
    const uint32_t n_pad = (n + 255) / 256 * 256;

    const std::vector<uint8_t> src = make_q4_0(k, n);

    // one packed byte per (row, 2 weights): (K/2) x N_pad
    std::vector<uint8_t>  dst_q((size_t) n_pad * (k / 2), 0);
    std::vector<uint16_t> dst_d((size_t) n_pad * nb, 0);
    ggml::gaudi::q4_0_repack_host(src.data(), k, n, n_pad, dst_q.data(), dst_d.data());

    for (uint32_t row = 0; row < n; row++) {
        const uint32_t blk = row / 256;
        const uint32_t loc = row % 256;
        const uint32_t pos = pos_of_row(loc);
        for (uint32_t b = 0; b < nb; b++) {
            const q4_0_block * blk_src = q4_block_at(src, nb, row, b);
            for (uint32_t j = 0; j < 16; j++) {
                ASSERT_EQ(dst_q[(size_t) (b * 16 + j) * n_pad + blk * 256 + pos], blk_src->qs[j])
                    << "row " << row << " block " << b << " j " << j;
            }
            ASSERT_EQ(dst_d[(size_t) b * n_pad + row], blk_src->d) << "row " << row << " block " << b;
        }
    }

    for (uint32_t row = n; row < n_pad; row++) {
        const uint32_t blk = row / 256;
        const uint32_t loc = row % 256;
        const uint32_t pos = pos_of_row(loc);
        for (uint32_t m = 0; m < k / 2; m++) {
            ASSERT_EQ(dst_q[(size_t) m * n_pad + blk * 256 + pos], 0) << "padded row " << row << " m " << m;
        }
        for (uint32_t b = 0; b < nb; b++) {
            ASSERT_EQ(dst_d[(size_t) b * n_pad + row], 0) << "padded row " << row << " block " << b;
        }
    }
}

}  // namespace

// h223: the 128-row-block plane. Rebuild every logical k of every row from the
// packed plane through the kernel's own path -- position 2r / 2r+1 -> lanes
// r / 128+r, folded -- and compare with ggml's dequantizer. This is the byte
// contract the blk128 body reads; a layout bug here is what the card spot-check
// would otherwise report as a lane-map bug (h204).
static void check_repack_q4_blk128(uint32_t k, uint32_t n) {
    const uint32_t nb    = k / 32;
    const uint32_t n_pad = (n + 511) / 512 * 512;

    const std::vector<uint8_t> src = make_q4_0(k, n);

    std::vector<uint8_t>  dst_q((size_t) n_pad * (k / 2), 0);
    std::vector<uint16_t> dst_d((size_t) n_pad * nb, 0);
    ggml::gaudi::q4_0_blk128_repack_host(src.data(), k, n, n_pad, dst_q.data(), dst_d.data());

    std::vector<float> ref(k);
    const ggml_type_traits * tr = ggml_get_type_traits(GGML_TYPE_Q4_0);
    ASSERT_NE(tr, nullptr);
    ASSERT_NE(tr->to_float, nullptr);

    for (uint32_t row = 0; row < n; row++) {
        const uint32_t item = row / 512;
        const uint32_t loc  = row % 512;
        const uint32_t bi   = loc / 128;
        const uint32_t r    = loc % 128;

        tr->to_float(src.data() + (size_t) row * nb * 18, ref.data(), k);

        for (uint32_t b = 0; b < nb; b++) {
            const float d = ggml_fp16_to_fp32((ggml_fp16_t) dst_d[(size_t) b * n_pad + row]);
            ASSERT_EQ(d, ggml_fp16_to_fp32(q4_block_at(src, nb, row, b)->d))
                << "row " << row << " block " << b;
            const size_t base = (size_t) item * (nb * 8192) + (size_t) b * 8192 + (size_t) bi * 2048;
            for (uint32_t cc = 0; cc < 8; cc++) {
                const size_t  off = base + (size_t) cc * 256 + 2 * r;
                const uint8_t ev  = dst_q[off];      // position 2r   (lane r)
                const uint8_t od  = dst_q[off + 1];  // position 2r+1  (lane 128+r)
                EXPECT_FLOAT_EQ((float) ((int) (ev & 0x0F) - 8) * d, ref[b * 32 + 4 * cc + 0]);
                EXPECT_FLOAT_EQ((float) ((int) (ev >> 4) - 8) * d, ref[b * 32 + 4 * cc + 1]);
                EXPECT_FLOAT_EQ((float) ((int) (od & 0x0F) - 8) * d, ref[b * 32 + 4 * cc + 2]);
                EXPECT_FLOAT_EQ((float) ((int) (od >> 4) - 8) * d, ref[b * 32 + 4 * cc + 3]);
            }
        }
    }

    // rows [n, n_pad) must stay zero (the caller zero-fills the padded tail).
    // The plane's flat layout is item-based, so the padded rows' slots must be
    // addressed through it -- not as row-major m*n_pad+row, which would alias
    // slots already written for rows < n and report a false failure.
    for (uint32_t row = n; row < n_pad; row++) {
        const uint32_t item = row / 512;
        const uint32_t loc  = row % 512;
        const uint32_t bi   = loc / 128;
        const uint32_t r    = loc % 128;
        for (uint32_t b = 0; b < nb; b++) {
            const size_t base = (size_t) item * (nb * 8192) + (size_t) b * 8192 + (size_t) bi * 2048;
            for (uint32_t cc = 0; cc < 8; cc++) {
                const size_t off = base + (size_t) cc * 256 + 2 * r;
                ASSERT_EQ(dst_q[off], 0) << "padded row " << row << " block " << b << " cc " << cc;
                ASSERT_EQ(dst_q[off + 1], 0) << "padded row " << row << " block " << b << " cc " << cc;
            }
            ASSERT_EQ(dst_d[(size_t) b * n_pad + row], 0) << "padded row " << row << " block " << b;
        }
    }
}

// The kernel pairs the LOW nibble with element j and the HIGH nibble with
// element j+16. Rebuild row 0 from the packed plane and compare with ggml's
// own dequantizer: reading a byte as adjacent elements (the "even/odd"
// assumption) fails this, because each value would be paired with a different
// scale/position.
TEST(GaudiQ4Repack, NibblePairingMatchesGgml) {
    const uint32_t k = 64, n = 256, nb = 2, n_pad = 256;

    const std::vector<uint8_t> src = make_q4_0(k, n);
    std::vector<uint8_t>       dst_q((size_t) n_pad * (k / 2), 0);
    std::vector<uint16_t>      dst_d((size_t) n_pad * nb, 0);
    ggml::gaudi::q4_0_repack_host(src.data(), k, n, n_pad, dst_q.data(), dst_d.data());

    std::vector<float> ref(k);
    const ggml_type_traits * tr = ggml_get_type_traits(GGML_TYPE_Q4_0);
    ASSERT_NE(tr, nullptr);
    ASSERT_NE(tr->to_float, nullptr);
    tr->to_float(src.data(), ref.data(), k);  // row 0

    std::vector<float> got(k);
    for (uint32_t b = 0; b < nb; b++) {
        const float d = ggml_fp16_to_fp32((ggml_fp16_t) dst_d[(size_t) b * n_pad + 0]);
        for (uint32_t j = 0; j < 16; j++) {
            const uint8_t byte = dst_q[(size_t) (b * 16 + j) * n_pad + 0];
            got[b * 32 + j]      = (float) ((int) (byte & 0x0F) - 8) * d;
            got[b * 32 + j + 16] = (float) ((int) (byte >> 4) - 8) * d;
        }
    }
    for (uint32_t i = 0; i < k; i++) {
        EXPECT_FLOAT_EQ(got[i], ref[i]) << "element " << i;
    }
}

TEST(GaudiQ4Repack, OneBlockOneKBlock) { check_repack_q4(32, 256); }
TEST(GaudiQ4Repack, TwoBlocksTwoKBlocks) { check_repack_q4(64, 512); }
TEST(GaudiQ4Repack, DecodeShape) { check_repack_q4(1024, 4096); }
TEST(GaudiQ4Repack, PaddedTail) { check_repack_q4(64, 300); }
TEST(GaudiQ4Repack, SingleRow) { check_repack_q4(32, 1); }

// h223: the 128-row-block plane round-trips every logical k against ggml.
TEST(GaudiQ4Blk128Repack, OneItemOneKBlock) { check_repack_q4_blk128(32, 512); }
TEST(GaudiQ4Blk128Repack, TwoItemsTwoKBlocks) { check_repack_q4_blk128(64, 1024); }
TEST(GaudiQ4Blk128Repack, DecodeShape) { check_repack_q4_blk128(1024, 4096); }
TEST(GaudiQ4Blk128Repack, PaddedTail) { check_repack_q4_blk128(64, 600); }
TEST(GaudiQ4Blk128Repack, SingleRowWideItem) { check_repack_q4_blk128(32, 1); }

// ---- MXFP4 (K19) ----------------------------------------------------------

namespace {

// the E2M1 doubled table, spelled out (ggml kvalues_fp4)
const int8_t k_e2m1_lut[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

void check_repack_mxfp4(uint32_t k, uint32_t n) {
    const uint32_t nb    = k / 32;
    const uint32_t n_pad = (n + 255) / 256 * 256;

    std::vector<float> src((size_t) k * n);
    for (uint32_t row = 0; row < n; row++) {
        for (uint32_t i = 0; i < k; i++) {
            src[(size_t) row * k + i] =
                std::sin(0.021f * (float) (row * 11 + i * 5)) * (0.5f + (float) (i % 7));
        }
    }

    // row-contiguous ggml MXFP4: 17-byte blocks {uint8_t e; uint8_t qs[16]}
    std::vector<uint8_t> blocks((size_t) n * nb * 17);
    const size_t written = ggml_quantize_chunk(GGML_TYPE_MXFP4, src.data(), blocks.data(), 0, n, k, nullptr);
    ASSERT_EQ(written, blocks.size());

    std::vector<uint8_t> dst_q((size_t) n_pad * (k / 2), 0);
    std::vector<float>   dst_d((size_t) n_pad * nb, 0.0f);
    ggml::gaudi::mxfp4_repack_host(blocks.data(), k, n, n_pad, dst_q.data(), dst_d.data());

    // reference: ggml's own dequantizer for the whole tensor
    std::vector<float> ref((size_t) k * n);
    const ggml_type_traits * tr = ggml_get_type_traits(GGML_TYPE_MXFP4);
    ASSERT_NE(tr, nullptr);
    ASSERT_NE(tr->to_float, nullptr);
    tr->to_float(blocks.data(), ref.data(), (int64_t) k * n);

    // rebuild every element from the repacked planes
    for (uint32_t row = 0; row < n; row++) {
        const uint32_t blk = row / 256;
        const uint32_t loc = row % 256;
        const uint32_t pos = pos_of_row(loc);
        for (uint32_t b = 0; b < nb; b++) {
            const float d = dst_d[(size_t) b * n_pad + row];
            for (uint32_t j = 0; j < 16; j++) {
                const uint8_t byte = dst_q[(size_t) (b * 16 + j) * n_pad + blk * 256 + pos];
                const float   lo   = (float) k_e2m1_lut[byte & 0x0F] * d;
                const float   hi   = (float) k_e2m1_lut[byte >> 4] * d;
                const size_t  at   = (size_t) row * k + b * 32;
                ASSERT_EQ(lo, ref[at + j]) << "row " << row << " block " << b << " j " << j;
                ASSERT_EQ(hi, ref[at + j + 16]) << "row " << row << " block " << b << " j " << j;
            }
        }
    }
}

}  // namespace

TEST(GaudiMxfp4Repack, OneBlockOneKBlock) { check_repack_mxfp4(32, 256); }
TEST(GaudiMxfp4Repack, TwoBlocksTwoKBlocks) { check_repack_mxfp4(64, 512); }
TEST(GaudiMxfp4Repack, DecodeShape) { check_repack_mxfp4(1024, 4096); }
TEST(GaudiMxfp4Repack, PaddedTail) { check_repack_mxfp4(64, 300); }
TEST(GaudiMxfp4Repack, SingleRow) { check_repack_mxfp4(32, 1); }

// ---- Q6_K (D1) ------------------------------------------------------------

namespace {

// rebuild every element from the repacked planes and compare with ggml's own
// dequantizer. The one numeric difference is that the repack stores d * scale
// rounded to fp16 (2^-11 relative per 16-element sub-block), so the comparison
// is a relative-tolerance one rather than the exact equality Q8_0 gets.
void check_repack_q6_k(uint32_t k, uint32_t n) {
    ASSERT_EQ(k % 256, 0u);
    const uint32_t nsb   = k / 16;
    const uint32_t n_pad = (n + 255) / 256 * 256;

    std::vector<float> src((size_t) k * n);
    for (uint32_t row = 0; row < n; row++) {
        for (uint32_t i = 0; i < k; i++) {
            src[(size_t) row * k + i] =
                std::sin(0.013f * (float) (row * 17 + i * 11)) * (0.5f + (float) (i % 9));
        }
    }

    // row-contiguous ggml Q6_K: 210-byte blocks (QK_K = 256 elements)
    std::vector<uint8_t> blocks((size_t) n * (k / 256) * 210);
    const size_t written = ggml_quantize_chunk(GGML_TYPE_Q6_K, src.data(), blocks.data(), 0, n, k, nullptr);
    ASSERT_EQ(written, blocks.size());

    std::vector<int8_t>   dst_q((size_t) n_pad * k, 0);
    std::vector<uint16_t> dst_d((size_t) n_pad * nsb, 0);
    ggml::gaudi::q6_k_repack_host(blocks.data(), k, n, n_pad, dst_q.data(), dst_d.data());

    std::vector<float> ref((size_t) k * n);
    const ggml_type_traits * tr = ggml_get_type_traits(GGML_TYPE_Q6_K);
    ASSERT_NE(tr, nullptr);
    ASSERT_NE(tr->to_float, nullptr);
    tr->to_float(blocks.data(), ref.data(), (int64_t) k * n);

    for (uint32_t row = 0; row < n; row++) {
        const uint32_t blk = row / 256;
        const uint32_t loc = row % 256;
        const uint32_t pos = pos_of_row(loc);
        for (uint32_t sb = 0; sb < nsb; sb++) {
            const float d = ggml_fp16_to_fp32((ggml_fp16_t) dst_d[(size_t) sb * n_pad + row]);
            for (uint32_t kk = 0; kk < 16; kk++) {
                const int8_t  q    = dst_q[(size_t) (sb * 16 + kk) * n_pad + blk * 256 + pos];
                const size_t  at   = (size_t) row * k + sb * 16 + kk;
                const float   want = ref[at];
                ASSERT_LE(std::fabs((float) ((int) q - 32) * d - want), 1e-3f * std::fabs(want) + 1e-6f)
                    << "row " << row << " sub-block " << sb << " kk " << kk;
            }
        }
    }

    // padded rows carry nothing: zero weights, zero scales
    for (uint32_t row = n; row < n_pad; row++) {
        const uint32_t blk = row / 256;
        const uint32_t loc = row % 256;
        const uint32_t pos = pos_of_row(loc);
        for (uint32_t m = 0; m < k; m++) {
            ASSERT_EQ(dst_q[(size_t) m * n_pad + blk * 256 + pos], 0) << "padded row " << row;
        }
        for (uint32_t sb = 0; sb < nsb; sb++) {
            ASSERT_EQ(dst_d[(size_t) sb * n_pad + row], 0) << "padded row " << row << " sub-block " << sb;
        }
    }
}

}  // namespace

TEST(GaudiQ6KRepack, OneBlockOneSuperBlock) { check_repack_q6_k(256, 256); }
TEST(GaudiQ6KRepack, TwoBlocksTwoSuperBlocks) { check_repack_q6_k(512, 512); }
TEST(GaudiQ6KRepack, DecodeShape) { check_repack_q6_k(1024, 4096); }
TEST(GaudiQ6KRepack, PaddedTail) { check_repack_q6_k(256, 300); }
TEST(GaudiQ6KRepack, SingleRow) { check_repack_q6_k(256, 1); }

// ---- Q4_K (D1, h23) -------------------------------------------------------

namespace {

// Q4_K is affine: every element is `d*sc6*q - dmin*m6` with q a raw 4-bit code.
// The repack stores the two fp16 products per (row, sub-block), so rebuilding
// from the planes and comparing with ggml's own dequantizer checks the whole
// chain at once: the 6-bit scale/min unpack (get_scale_min_k4's interleaved
// layout), the nibble re-pairing to (j, j+16) inside a sub-block, the row
// interleave and the fp16 rounding of both products.
void check_repack_q4_k(uint32_t k, uint32_t n) {
    ASSERT_EQ(k % 256, 0u);
    const uint32_t nsb   = k / 32;
    const uint32_t n_pad = (n + 255) / 256 * 256;

    std::vector<float> src((size_t) k * n);
    for (uint32_t row = 0; row < n; row++) {
        for (uint32_t i = 0; i < k; i++) {
            src[(size_t) row * k + i] =
                std::sin(0.017f * (float) (row * 13 + i * 7)) * (0.5f + (float) (i % 5));
        }
    }

    // row-contiguous ggml Q4_K: 144-byte super-blocks (QK_K = 256 elements)
    std::vector<uint8_t> blocks((size_t) n * (k / 256) * 144);
    const size_t written = ggml_quantize_chunk(GGML_TYPE_Q4_K, src.data(), blocks.data(), 0, n, k,
                                               nullptr);
    ASSERT_EQ(written, blocks.size());

    std::vector<uint8_t>  dst_q((size_t) n_pad * (k / 2), 0);
    std::vector<uint16_t> dst_d((size_t) n_pad * nsb, 0);
    std::vector<uint16_t> dst_m((size_t) n_pad * nsb, 0);
    ggml::gaudi::q4_k_repack_host(blocks.data(), k, n, n_pad, dst_q.data(), dst_d.data(),
                                  dst_m.data());

    std::vector<float> ref((size_t) k * n);
    const ggml_type_traits * tr = ggml_get_type_traits(GGML_TYPE_Q4_K);
    ASSERT_NE(tr, nullptr);
    ASSERT_NE(tr->to_float, nullptr);
    tr->to_float(blocks.data(), ref.data(), (int64_t) k * n);

    for (uint32_t row = 0; row < n; row++) {
        const uint32_t blk = row / 256;
        const uint32_t loc = row % 256;
        const uint32_t pos = pos_of_row(loc);
        for (uint32_t s = 0; s < nsb; s++) {
            const float d = ggml_fp16_to_fp32((ggml_fp16_t) dst_d[(size_t) s * n_pad + row]);
            const float m = ggml_fp16_to_fp32((ggml_fp16_t) dst_m[(size_t) s * n_pad + row]);
            for (uint32_t j = 0; j < 16; j++) {
                const uint8_t byte = dst_q[(size_t) (s * 16 + j) * n_pad + blk * 256 + pos];
                // both f16 products are rounded (2^-11 relative each), so the
                // tolerance is scaled by the sub-block's own magnitude — this
                // type's dequant can cross zero, where a relative test fails
                const float tol = 2e-3f * (std::fabs(d) * 15.0f + std::fabs(m)) + 1e-6f;
                for (int half = 0; half < 2; ++half) {
                    const uint32_t q    = half ? (byte >> 4) : (byte & 0x0F);
                    const uint32_t kk   = s * 32 + j + 16 * half;
                    const float    got  = d * (float) q - m;
                    const float    want = ref[(size_t) row * k + kk];
                    ASSERT_LE(std::fabs(got - want), tol)
                        << "row " << row << " sub-block " << s << " kk " << kk;
                }
            }
        }
    }

    // padded rows carry nothing: zero bytes, zero scales and zero mins
    for (uint32_t row = n; row < n_pad; row++) {
        const uint32_t blk = row / 256;
        const uint32_t loc = row % 256;
        const uint32_t pos = pos_of_row(loc);
        for (uint32_t mcol = 0; mcol < k / 2; mcol++) {
            ASSERT_EQ(dst_q[(size_t) mcol * n_pad + blk * 256 + pos], 0) << "padded row " << row;
        }
        for (uint32_t s = 0; s < nsb; s++) {
            ASSERT_EQ(dst_d[(size_t) s * n_pad + row], 0) << "padded row " << row;
            ASSERT_EQ(dst_m[(size_t) s * n_pad + row], 0) << "padded row " << row;
        }
    }
}

}  // namespace

TEST(GaudiQ4KRepack, OneBlockOneSuperBlock) { check_repack_q4_k(256, 256); }
TEST(GaudiQ4KRepack, TwoBlocksTwoSuperBlocks) { check_repack_q4_k(512, 512); }
TEST(GaudiQ4KRepack, DecodeShape) { check_repack_q4_k(1024, 4096); }
TEST(GaudiQ4KRepack, PaddedTail) { check_repack_q4_k(256, 300); }
TEST(GaudiQ4KRepack, SingleRow) { check_repack_q4_k(256, 1); }
TEST(GaudiQ4KRepack, NonMultipleOfSuperBlockRows) { check_repack_q4_k(768, 40); }

// ---- Q5_K (K37, h25) ------------------------------------------------------

namespace {

// Q5_K is Q4_K's affine split with 5-bit codes: every element is
// `d*sc6*q - dmin*m6` with q in [0,31]. The 12-byte scale/min packing is
// get_scale_min_k4's, shared with Q4_K, but the code plane is one byte per
// element and the fifth bit comes from qh — the part a byte-verbatim copy
// would lose, so this test is the re-pairing's only local oracle.
void check_repack_q5_k(uint32_t k, uint32_t n) {
    ASSERT_EQ(k % 256, 0u);
    const uint32_t nsb   = k / 32;
    const uint32_t n_pad = (n + 255) / 256 * 256;

    std::vector<float> src((size_t) k * n);
    for (uint32_t row = 0; row < n; row++) {
        for (uint32_t i = 0; i < k; i++) {
            src[(size_t) row * k + i] =
                std::sin(0.017f * (float) (row * 13 + i * 7)) * (0.5f + (float) (i % 5));
        }
    }

    // row-contiguous ggml Q5_K: 176-byte super-blocks (QK_K = 256 elements)
    std::vector<uint8_t> blocks((size_t) n * (k / 256) * 176);
    const size_t written = ggml_quantize_chunk(GGML_TYPE_Q5_K, src.data(), blocks.data(), 0, n, k,
                                               nullptr);
    ASSERT_EQ(written, blocks.size());

    std::vector<uint8_t>  dst_q((size_t) n_pad * k, 0);  // one byte per element
    std::vector<uint16_t> dst_d((size_t) n_pad * nsb, 0);
    std::vector<uint16_t> dst_m((size_t) n_pad * nsb, 0);
    ggml::gaudi::q5_k_repack_host(blocks.data(), k, n, n_pad, dst_q.data(), dst_d.data(),
                                  dst_m.data());

    std::vector<float> ref((size_t) k * n);
    const ggml_type_traits * tr = ggml_get_type_traits(GGML_TYPE_Q5_K);
    ASSERT_NE(tr, nullptr);
    ASSERT_NE(tr->to_float, nullptr);
    tr->to_float(blocks.data(), ref.data(), (int64_t) k * n);

    for (uint32_t row = 0; row < n; row++) {
        const uint32_t blk = row / 256;
        const uint32_t loc = row % 256;
        const uint32_t pos = pos_of_row(loc);
        for (uint32_t s = 0; s < nsb; s++) {
            const float d = ggml_fp16_to_fp32((ggml_fp16_t) dst_d[(size_t) s * n_pad + row]);
            const float m = ggml_fp16_to_fp32((ggml_fp16_t) dst_m[(size_t) s * n_pad + row]);
            for (uint32_t j = 0; j < 32; j++) {
                const uint8_t code = dst_q[(size_t) (s * 32 + j) * n_pad + blk * 256 + pos];
                const uint32_t kk  = s * 32 + j;
                const float    got = d * (float) code - m;
                const float    want = ref[(size_t) row * k + kk];
                const float    tol  = 2e-3f * (std::fabs(d) * 31.0f + std::fabs(m)) + 1e-6f;
                ASSERT_LE(std::fabs(got - want), tol)
                    << "row " << row << " sub-block " << s << " kk " << kk;
            }
        }
    }

    // padded rows carry nothing
    for (uint32_t row = n; row < n_pad; row++) {
        const uint32_t blk = row / 256;
        const uint32_t loc = row % 256;
        const uint32_t pos = pos_of_row(loc);
        for (uint32_t kcol = 0; kcol < k; kcol++) {
            ASSERT_EQ(dst_q[(size_t) kcol * n_pad + blk * 256 + pos], 0) << "padded row " << row;
        }
        for (uint32_t s = 0; s < nsb; s++) {
            ASSERT_EQ(dst_d[(size_t) s * n_pad + row], 0) << "padded row " << row;
            ASSERT_EQ(dst_m[(size_t) s * n_pad + row], 0) << "padded row " << row;
        }
    }
}

}  // namespace

TEST(GaudiQ5KRepack, OneBlockOneSuperBlock) { check_repack_q5_k(256, 256); }
TEST(GaudiQ5KRepack, TwoBlocksTwoSuperBlocks) { check_repack_q5_k(512, 512); }
TEST(GaudiQ5KRepack, DecodeShape) { check_repack_q5_k(1024, 4096); }
TEST(GaudiQ5KRepack, PaddedTail) { check_repack_q5_k(256, 300); }
TEST(GaudiQ5KRepack, SingleRow) { check_repack_q5_k(256, 1); }
TEST(GaudiQ5KRepack, NonMultipleOfSuperBlockRows) { check_repack_q5_k(768, 40); }

// ---- IQ4_XS (K38, h25) ----------------------------------------------------

namespace {

// IQ4_XS's packed plane is Q4_0's verbatim; the scale is the SIGNED
// `d * (ls - 32)` from the 6-bit scales_h/scales_l split, and the value comes
// from kvalues_iq4nl. Rebuilding from the two planes and comparing with ggml's
// dequantizer pins all three at once — including that a negative scale is not
// clamped.
void check_repack_iq4_xs(uint32_t k, uint32_t n) {
    ASSERT_EQ(k % 256, 0u);
    const uint32_t nsb   = k / 32;
    const uint32_t n_pad = (n + 255) / 256 * 256;

    std::vector<float> src((size_t) k * n);
    for (uint32_t row = 0; row < n; row++) {
        for (uint32_t i = 0; i < k; i++) {
            src[(size_t) row * k + i] =
                std::sin(0.017f * (float) (row * 13 + i * 7)) * (0.5f + (float) (i % 5));
        }
    }

    // row-contiguous ggml IQ4_XS: 136-byte super-blocks (QK_K = 256 elements)
    std::vector<uint8_t> blocks((size_t) n * (k / 256) * 136);
    const size_t written = ggml_quantize_chunk(GGML_TYPE_IQ4_XS, src.data(), blocks.data(), 0, n, k,
                                               nullptr);
    ASSERT_EQ(written, blocks.size());

    std::vector<uint8_t> dst_q((size_t) n_pad * (k / 2), 0);
    std::vector<float>   dst_d((size_t) n_pad * nsb, 0.0f);
    ggml::gaudi::iq4_xs_repack_host(blocks.data(), k, n, n_pad, dst_q.data(), dst_d.data());

    std::vector<float> ref((size_t) k * n);
    const ggml_type_traits * tr = ggml_get_type_traits(GGML_TYPE_IQ4_XS);
    ASSERT_NE(tr, nullptr);
    ASSERT_NE(tr->to_float, nullptr);
    tr->to_float(blocks.data(), ref.data(), (int64_t) k * n);

    static const int8_t kvalues[16] = { -127, -104, -83, -65, -49, -35, -22, -10,
                                        1,    13,   25,   38,  53,  69,  89,  113 };

    for (uint32_t row = 0; row < n; row++) {
        const uint32_t blk = row / 256;
        const uint32_t loc = row % 256;
        const uint32_t pos = pos_of_row(loc);
        for (uint32_t s = 0; s < nsb; s++) {
            const float dl = dst_d[(size_t) s * n_pad + row];
            for (uint32_t j = 0; j < 16; j++) {
                const uint8_t byte = dst_q[(size_t) (s * 16 + j) * n_pad + blk * 256 + pos];
                for (int half = 0; half < 2; ++half) {
                    const uint32_t nib  = half ? (byte >> 4) : (byte & 0x0F);
                    const uint32_t kk   = s * 32 + j + 16 * half;
                    const float    got  = dl * (float) kvalues[nib];
                    const float    want = ref[(size_t) row * k + kk];
                    ASSERT_LE(std::fabs(got - want), std::fabs(dl) * 1e-3f + 1e-6f)
                        << "row " << row << " sub-block " << s << " kk " << kk;
                }
            }
        }
    }

    // padded rows carry nothing
    for (uint32_t row = n; row < n_pad; row++) {
        const uint32_t blk = row / 256;
        const uint32_t loc = row % 256;
        const uint32_t pos = pos_of_row(loc);
        for (uint32_t mcol = 0; mcol < k / 2; mcol++) {
            ASSERT_EQ(dst_q[(size_t) mcol * n_pad + blk * 256 + pos], 0) << "padded row " << row;
        }
        for (uint32_t s = 0; s < nsb; s++) {
            ASSERT_EQ(dst_d[(size_t) s * n_pad + row], 0.0f) << "padded row " << row;
        }
    }
}

}  // namespace

TEST(GaudiIQ4XSRepack, OneBlockOneSuperBlock) { check_repack_iq4_xs(256, 256); }
TEST(GaudiIQ4XSRepack, TwoBlocksTwoSuperBlocks) { check_repack_iq4_xs(512, 512); }
TEST(GaudiIQ4XSRepack, DecodeShape) { check_repack_iq4_xs(1024, 4096); }
TEST(GaudiIQ4XSRepack, PaddedTail) { check_repack_iq4_xs(256, 300); }
TEST(GaudiIQ4XSRepack, SingleRow) { check_repack_iq4_xs(256, 1); }
TEST(GaudiIQ4XSRepack, NonMultipleOfSuperBlockRows) { check_repack_iq4_xs(768, 40); }
// ---------------------------------------------------------------------------
// h1408 Item 0: per-expert repack of a 3-D quantized expert weight.
// The expert e slice (offset e*expert_stride, where expert_stride is the
// tensor's nb[2] and may carry m_v padding) must repack byte-identically to
// the dense 2-D repack of that slice; a wrong expert index / ignored m_v
// padding must differ (plants).
// ---------------------------------------------------------------------------
namespace {

std::vector<uint8_t> bytes_fixture(size_t nbytes, uint32_t seed) {
    std::vector<uint8_t> b(nbytes);
    uint32_t             x = seed * 2654435761u + 0x9E3779B9u;
    for (size_t i = 0; i < nbytes; ++i) {
        x = x * 1664525u + 1013904223u;
        b[i] = (uint8_t) (x >> 16);
    }
    return b;
}

bool repack_2d_direct(ggml_type t, const uint8_t * slice, uint32_t k, uint32_t n, uint32_t n_pad,
                      std::vector<uint8_t> & wq, std::vector<uint8_t> & wd, std::vector<uint8_t> & wm) {
    ggml::gaudi::moe::expert_repack_spec spec;
    if (!ggml::gaudi::moe::expert_repack_spec_of(t, k, n, &spec) || spec.n_pad != n_pad) {
        return false;
    }
    wq.assign(spec.wq_bytes, 0);
    wd.assign(spec.wd_bytes, 0);
    wm.assign(spec.wm_bytes, 0);
    switch (t) {
        case GGML_TYPE_Q8_0:
            ggml::gaudi::q8_0_repack_host(slice, k, n, n_pad, reinterpret_cast<int8_t *>(wq.data()),
                                          reinterpret_cast<uint16_t *>(wd.data()));
            break;
        case GGML_TYPE_Q4_0:
            ggml::gaudi::q4_0_repack_host(slice, k, n, n_pad, wq.data(),
                                          reinterpret_cast<uint16_t *>(wd.data()));
            break;
        case GGML_TYPE_Q6_K:
            ggml::gaudi::q6_k_repack_host(slice, k, n, n_pad, reinterpret_cast<int8_t *>(wq.data()),
                                          reinterpret_cast<uint16_t *>(wd.data()));
            break;
        case GGML_TYPE_Q4_K:
            ggml::gaudi::q4_k_repack_host(slice, k, n, n_pad, wq.data(),
                                          reinterpret_cast<uint16_t *>(wd.data()),
                                          reinterpret_cast<uint16_t *>(wm.data()));
            break;
        case GGML_TYPE_Q5_K:
            ggml::gaudi::q5_k_repack_host(slice, k, n, n_pad, wq.data(),
                                          reinterpret_cast<uint16_t *>(wd.data()),
                                          reinterpret_cast<uint16_t *>(wm.data()));
            break;
        case GGML_TYPE_IQ4_XS:
            ggml::gaudi::iq4_xs_repack_host(slice, k, n, n_pad, wq.data(), reinterpret_cast<float *>(wd.data()));
            break;
        case GGML_TYPE_MXFP4:
            ggml::gaudi::mxfp4_repack_host(slice, k, n, n_pad, wq.data(), reinterpret_cast<float *>(wd.data()));
            break;
        default:
            return false;
    }
    return true;
}

void check_moe_expert_repack(ggml_type t, uint32_t k, uint32_t n, uint32_t n_expert) {
    ggml::gaudi::moe::expert_repack_spec spec;
    ASSERT_TRUE(ggml::gaudi::moe::expert_repack_spec_of(t, k, n, &spec)) << ggml_type_name(t);

    // m_v-style padding between expert slices: the stride is nb[2], larger
    // than the slice bytes; the padding holds a sentinel that must never be
    // read.
    const size_t         pad    = 96;
    const size_t         stride = spec.src_bytes + pad;
    const size_t         total  = (size_t) (n_expert - 1) * stride + spec.src_bytes + pad;
    std::vector<uint8_t> base(total, 0xAA);
    for (uint32_t e = 0; e < n_expert; ++e) {
        const std::vector<uint8_t> slice = bytes_fixture(spec.src_bytes, 1000u + e);
        std::memcpy(base.data() + (size_t) e * stride, slice.data(), spec.src_bytes);
    }

    for (uint32_t e = 0; e < n_expert; ++e) {
        std::vector<uint8_t> wq, wd, wm;
        uint32_t             n_pad = 0;
        ASSERT_TRUE(ggml::gaudi::moe_expert_repack_host(t, base.data(), stride, e, k, n, wq, wd, wm, n_pad))
            << ggml_type_name(t) << " e=" << e;
        EXPECT_EQ(n_pad, spec.n_pad);
        EXPECT_EQ(wq.size(), spec.wq_bytes);
        EXPECT_EQ(wd.size(), spec.wd_bytes);
        EXPECT_EQ(wm.size(), spec.wm_bytes);

        std::vector<uint8_t> rq, rd, rm;
        ASSERT_TRUE(repack_2d_direct(t, base.data() + (size_t) e * stride, k, n, spec.n_pad, rq, rd, rm));
        EXPECT_EQ(wq, rq) << ggml_type_name(t) << " e=" << e << " w_q";
        EXPECT_EQ(wd, rd) << ggml_type_name(t) << " e=" << e << " w_d";
        EXPECT_EQ(wm, rm) << ggml_type_name(t) << " e=" << e << " w_m";

        // Planted fault 1: wrong expert index (e+1) yields different planes.
        if (n_expert > 1) {
            const uint32_t       other = (e + 1) % n_expert;
            std::vector<uint8_t> oq, od, om;
            uint32_t             on_pad = 0;
            ASSERT_TRUE(ggml::gaudi::moe_expert_repack_host(t, base.data(), stride, other, k, n, oq, od, om,
                                                           on_pad));
            const bool differs = oq != wq || od != wd || om != wm;
            EXPECT_TRUE(differs) << ggml_type_name(t) << " planted wrong-expert not detected";
        }
        // Planted fault 2: ignoring the m_v padding (stride = slice bytes)
        // reads a shifted slice for e >= 1.
        if (e >= 1) {
            std::vector<uint8_t> sq, sd, sm;
            uint32_t             sn_pad = 0;
            ASSERT_TRUE(ggml::gaudi::moe_expert_repack_host(t, base.data(), spec.src_bytes, e, k, n, sq, sd, sm,
                                                           sn_pad));
            const bool differs = sq != wq || sd != wd || sm != wm;
            EXPECT_TRUE(differs) << ggml_type_name(t) << " planted ignored-m_v-stride not detected e=" << e;
        }
    }
}

}  // namespace

TEST(GaudiMoeExpertRepack, Q4_0MatchesDenseSliceAndPlants) { check_moe_expert_repack(GGML_TYPE_Q4_0, 64, 300, 4); }
TEST(GaudiMoeExpertRepack, Q4_0ModelShape) { check_moe_expert_repack(GGML_TYPE_Q4_0, 2048, 512, 2); }
TEST(GaudiMoeExpertRepack, Q8_0MatchesDenseSliceAndPlants) { check_moe_expert_repack(GGML_TYPE_Q8_0, 64, 260, 3); }
TEST(GaudiMoeExpertRepack, Q6_KMatchesDenseSliceAndPlants) { check_moe_expert_repack(GGML_TYPE_Q6_K, 256, 260, 3); }
TEST(GaudiMoeExpertRepack, Q4_KMatchesDenseSliceAndPlants) { check_moe_expert_repack(GGML_TYPE_Q4_K, 256, 260, 3); }
TEST(GaudiMoeExpertRepack, Q5_KMatchesDenseSliceAndPlants) { check_moe_expert_repack(GGML_TYPE_Q5_K, 256, 260, 3); }
TEST(GaudiMoeExpertRepack, IQ4_XSMatchesDenseSliceAndPlants) { check_moe_expert_repack(GGML_TYPE_IQ4_XS, 256, 260, 3); }
TEST(GaudiMoeExpertRepack, MXFP4MatchesDenseSliceAndPlants) { check_moe_expert_repack(GGML_TYPE_MXFP4, 64, 260, 3); }
