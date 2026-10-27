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

// the inverse of the kernel's measured lane map: position p inside a 256-byte
// weight window carries row p/2 + 128*(p&1)
uint32_t row_of_position(uint32_t loc) {
    return (loc >> 1) + 128 * (loc & 1);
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
        const uint32_t pos = loc < 128 ? 2 * loc : 2 * (loc - 128) + 1;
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
        const uint32_t pos = loc < 128 ? 2 * loc : 2 * (loc - 128) + 1;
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
