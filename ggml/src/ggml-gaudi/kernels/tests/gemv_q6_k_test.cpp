// kernels/tests/gemv_q6_k_test.cpp — sim golden-value test for
// gemv_q6_k_lanes (D1).
//
// The fixture builds the REPACKED planes exactly as the host repack does:
// within each 256-row block row r sits at byte position
// 4*(r&63) + 2*((r>>7)&1) + ((r>>6)&1) (the x2 MAC's measured lane map, pinned
// by gemv_q8_0_test's canary), the weight byte is q - 32, and the scale plane
// carries one fp16 per (row, 16-element sub-block) already folded with the
// super-block half. What this test adds over Q8_0's is the *scale granularity*:
// every 16 elements own a scale, so a kernel that paired k with k+16 (the Q4_0
// form) or widened once per 32 elements would read the wrong scale.
//
// Scales are exact fp16 values (0.5 / 1.0 / 1.5), so device and reference see
// identical weights; the only tolerance needed is f32 accumulation over
// sub-blocks. The activation scale stays on the quantizer's 32-element grid,
// i.e. one scale per two sub-blocks -- a mismatch there would show up in the
// odd sub-blocks of every 32.

#include <algorithm>
#include <cmath>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q6_K;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q6_K_TOK2;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q6_K_HOIST;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q6_K_TOK4;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q6_K_TOK4_DIET;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;
using ggml::gaudi::simtest::sim_act_slack_bytes;

namespace {

uint16_t f16_bits_0_5() { return 0x3800; }  // 0.5
uint16_t f16_bits_1_0() { return 0x3C00; }  // 1.0
uint16_t f16_bits_1_5() { return 0x3E00; }  // 1.5

float f16_value(uint32_t i) {
    switch (i % 3) {
        case 0: return 0.5f;
        case 1: return 1.0f;
        default: return 1.5f;
    }
}

uint16_t f16_bits_for_value(uint32_t i) {
    switch (i % 3) {
        case 0: return f16_bits_0_5();
        case 1: return f16_bits_1_0();
        default: return f16_bits_1_5();
    }
}

// weight-window byte that the x2 MAC deinterleaves back to accumulator lane
// `loc`: lane L <- 4*(L&63) + 2*((L>>7)&1) + ((L>>6)&1)
uint64_t pos_of_row(uint64_t loc) {
    return 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
}

// K43 item 2: the same fixture covers gemv_q6_k_lanes_tok2, the token-tiled
// prefill kernel. Same operands and index space; only the loop nest differs
// (2 columns share one weight load pair). The odd-nc cases put the last tile
// in its short form (one dead lane clamped onto c_end-1), which is the part
// the untiled cases cannot exercise.
void run_q6_k_case(uint64_t k, uint64_t n, uint64_t nc = 1,
                   uint32_t kernel = GGML_GAUDI2_KERNEL_GEMV_Q6_K) {
    ASSERT_EQ(k % 256, 0u);
    const uint64_t nb    = k / 32;
    const uint64_t nsb   = k / 16;
    const uint64_t n_pad = (n + 255) / 256 * 256;

    SimTensor xq_t({k, nc}, tpc_lib_api::DATA_I8, sim_act_slack_bytes());
    SimTensor xd_t({nb, nc}, tpc_lib_api::DATA_F32);
    SimTensor wq_t({k * n_pad}, tpc_lib_api::DATA_I8);
    SimTensor wd_t({n_pad, nsb}, tpc_lib_api::DATA_F16);
    SimTensor o_t({n, nc}, tpc_lib_api::DATA_F32);

    // activation: 7-bit signed, varying per element and per column
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t kk = 0; kk < k; kk++) {
            xq_t.i8()[c * k + kk] = (int8_t) (((kk * 7 + 11 + c * 5) % 61) - 30);
        }
        for (uint64_t b = 0; b < nb; b++) {
            xd_t.f32()[c * nb + b] = f16_value(b + c + 1);
        }
    }

    // weights: raw 6-bit codes 0..63 per (row, k), as the Q6_K repack stores
    // them; the kernel's MAC supplies the -32 zero point
    std::vector<int> qw((size_t) k * n);
    for (uint64_t row = 0; row < n; row++) {
        for (uint64_t kk = 0; kk < k; kk++) {
            qw[(size_t) row * k + kk] = (int) ((row * 3 + kk * 5) % 64);
        }
    }

    for (uint64_t row = 0; row < n; row++) {
        const uint64_t blk = row / 256;
        const uint64_t loc = row % 256;
        const uint64_t pos = pos_of_row(loc);
        for (uint64_t sb = 0; sb < nsb; sb++) {
            // w_d: one scale per (row, 16-element sub-block), natural row order
            wd_t.f16()[sb * n_pad + row] = f16_bits_for_value(row + sb);
            for (uint64_t kk = 0; kk < 16; kk++) {
                wq_t.i8()[(size_t) (sb * 16 + kk) * n_pad + blk * 256 + pos] =
                    (int8_t) qw[(size_t) row * k + sb * 16 + kk];
            }
        }
    }

    // reference: the integer dot per sub-block, then that sub-block's scale
    // and the 32-element activation scale it sits in
    std::vector<double> ref(n * nc, 0.0);
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t row = 0; row < n; row++) {
            double acc = 0.0;
            for (uint64_t sb = 0; sb < nsb; sb++) {
                int32_t isum = 0;
                for (uint64_t kk = 0; kk < 16; kk++) {
                    isum += (qw[(size_t) row * k + sb * 16 + kk] - 32) *
                            (int) xq_t.i8()[c * k + sb * 16 + kk];
                }
                acc += (double) isum * (double) f16_value(row + sb) * (double) xd_t.f32()[c * nb + sb / 2];
            }
            ref[c * n + row] = acc;
        }
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 4;
    h.load_tensor(&h.in_defs.inputTensors[0], xq_t);
    h.load_tensor(&h.in_defs.inputTensors[1], xd_t);
    h.load_tensor(&h.in_defs.inputTensors[2], wq_t);
    h.load_tensor(&h.in_defs.inputTensors[3], wd_t);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o_t);

    ASSERT_EQ(h.instantiate(kernel), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { xq_t.descriptor(), xd_t.descriptor(), wq_t.descriptor(),
                                                  wd_t.descriptor(), o_t.descriptor() };
    h.run(descs);

    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t row = 0; row < n; row++) {
            EXPECT_NEAR(o_t.f32()[c * n + row], ref[c * n + row],
                        1e-5 * std::fabs(ref[c * n + row]) + 1e-2)
                << "column " << c << " row " << row;
        }
    }
}

}  // namespace

TEST(GemvQ6_KGaudi2, K256N256)     { run_q6_k_case(256, 256); }
TEST(GemvQ6_KGaudi2, K512N512)     { run_q6_k_case(512, 512); }
// tail: N is not a 256 multiple, so the last block's stores run past the real N
TEST(GemvQ6_KGaudi2, K256N300Tail) { run_q6_k_case(256, 300); }
// K16: batch axis — distinct activation columns, output {N, n}
TEST(GemvQ6_KGaudi2, K256N300T3)   { run_q6_k_case(256, 300, 3); }
TEST(GemvQ6_KGaudi2, K512N512T5)   { run_q6_k_case(512, 512, 5); }
// several super-blocks, so the sub-block index crosses 16
TEST(GemvQ6_KGaudi2, K1024N256T2)  { run_q6_k_case(1024, 256, 2); }
// K43 item 2: the 2-column tile, odd nc so the last tile is short
TEST(GemvQ6_KGaudi2, Tok2K256N300T5) {
    run_q6_k_case(256, 300, 5, GGML_GAUDI2_KERNEL_GEMV_Q6_K_TOK2);
}
TEST(GemvQ6_KGaudi2, Tok2K512N512T7) {
    run_q6_k_case(512, 512, 7, GGML_GAUDI2_KERNEL_GEMV_Q6_K_TOK2);
}
// h79: the decode body with the K21 walkers hoisted out of the `h` loop. A pure
// reorder, so these are an exactness check, not a tolerance: any mismatch is a
// bug in the hoist, not numeric noise.
TEST(GemvQ6_KGaudi2, HoistK256N300T5) {
    run_q6_k_case(256, 300, 5, GGML_GAUDI2_KERNEL_GEMV_Q6_K_HOIST);
}
TEST(GemvQ6_KGaudi2, HoistK512N512T7) {
    run_q6_k_case(512, 512, 7, GGML_GAUDI2_KERNEL_GEMV_Q6_K_HOIST);
}
// h85: the 4-column prefill body (the shipped n_tok >= 4 default) had NO sim
// oracle before this. Running it against the CPU reference gives the diet a
// control and proves the tile body itself; odd nc=5 and nc=7 land a short last
// tile (the dead-lane clamp the untiled cases cannot exercise).
TEST(GemvQ6_KGaudi2, Tok4K256N300T5) {
    run_q6_k_case(256, 300, 5, GGML_GAUDI2_KERNEL_GEMV_Q6_K_TOK4);
}
TEST(GemvQ6_KGaudi2, Tok4K512N512T7) {
    run_q6_k_case(512, 512, 7, GGML_GAUDI2_KERNEL_GEMV_Q6_K_TOK4);
}
// h85: the same 4-column body with the K21 weight-index walker
// (-DK2_IDXWALK=1). A pure index diet, so the cases are exactness checks
// against the CPU reference -- any mismatch is a walker bug, not numeric noise.
TEST(GemvQ6_KGaudi2, Tok4DietK256N300T5) {
    run_q6_k_case(256, 300, 5, GGML_GAUDI2_KERNEL_GEMV_Q6_K_TOK4_DIET);
}
TEST(GemvQ6_KGaudi2, Tok4DietK512N512T7) {
    run_q6_k_case(512, 512, 7, GGML_GAUDI2_KERNEL_GEMV_Q6_K_TOK4_DIET);
}
