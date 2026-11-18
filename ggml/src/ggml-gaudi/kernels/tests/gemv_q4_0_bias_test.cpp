// kernels/tests/gemv_q4_0_bias_test.cpp — sim golden-value test for
// gemv_q4_0_bias_gaudi2 (h481), the Q4_0 GEMV with a bias epilogue.
//
// The fixture builds the REPACKED planes exactly as the host does (row
// interleave within 256-row blocks, one packed byte per (row, 2 weights)) and
// the kernel's documented nibble pairing is used for the reference:
//   low nibble  -> element k0+j
//   high nibble -> element k0+j+16
//
// The only difference from gemv_q4_0_test.cpp is the fifth operand: a 1-D f32
// bias plane added AFTER the accumulator, in the two-launch chain's order
// (fl(acc) first, then + b). The reference therefore computes the same block
// sum and adds the same f32 bias element; the test fails if the epilogue add
// is missing, misplaced by a row, or applied before the scales.
//
// Scales are exact fp16 values (0.5 / 1.0 / 1.5), so the reference and the
// device see identical weights; the only tolerance needed is f32 accumulation
// over the K/32 blocks.

#include <algorithm>
#include <cmath>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_BIAS;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;
using ggml::gaudi::simtest::sim_act_slack_bytes;

namespace {

// fp16 bit patterns for the three exact scales the fixture uses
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

void run_bias_case(uint64_t k, uint64_t n, uint64_t nc = 1) {
    ASSERT_EQ(k % 32, 0u);
    const uint64_t nb    = k / 32;
    const uint64_t n_pad = (n + 255) / 256 * 256;

    SimTensor xq_t({k, nc}, tpc_lib_api::DATA_I8, sim_act_slack_bytes());
    SimTensor xd_t({nb, nc}, tpc_lib_api::DATA_F32);
    SimTensor wq_t({(k / 2) * n_pad}, tpc_lib_api::DATA_I8);
    SimTensor wd_t({n_pad, nb}, tpc_lib_api::DATA_F16);
    SimTensor bias_t({n}, tpc_lib_api::DATA_F32);
    SimTensor o_t({n, nc}, tpc_lib_api::DATA_F32);

    // activation: 7-bit signed, varies per element AND per column (K16 — a
    // fixture with identical columns would hide an off-by-one column offset)
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t kk = 0; kk < k; kk++) {
            xq_t.i8()[c * k + kk] = (int8_t) (((kk * 7 + 11 + c * 5) % 61) - 30);
        }
        for (uint64_t b = 0; b < nb; b++) {
            xd_t.f32()[c * nb + b] = f16_value(b + c + 1);
        }
    }

    // the bias plane: nonzero, sign-varying, and never a whole-tensor constant,
    // so a missing add, a shifted row or a per-column leak all show up
    for (uint64_t row = 0; row < n; row++) {
        bias_t.f32()[row] = (float) ((int) (row % 9) - 4) * 0.375f;
    }

    // weights per (row, k) in the Q4_0 signed range [-8, 7]; scales exact fp16
    std::vector<int> qw((size_t) k * n);
    for (uint64_t row = 0; row < n; row++) {
        for (uint64_t kk = 0; kk < k; kk++) {
            qw[(size_t) row * k + kk] = (int) (((row * 3 + kk * 5) % 16) - 8);
        }
    }

    for (uint64_t row = 0; row < n; row++) {
        const uint64_t blk = row / 256;
        const uint64_t loc = row % 256;
        const uint64_t pos = 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
        for (uint64_t b = 0; b < nb; b++) {
            // w_d: natural row order, block-major
            wd_t.bf16()[b * n_pad + row] = f16_bits_for_value(row + b);
            for (uint64_t j = 0; j < 16; j++) {
                const int qlo = qw[(size_t) row * k + b * 32 + j];
                const int qhi = qw[(size_t) row * k + b * 32 + j + 16];
                const uint8_t byte = (uint8_t) (((qhi + 8) << 4) | (qlo + 8));
                wq_t.i8()[(size_t) (b * 16 + j) * n_pad + blk * 256 + pos] = (int8_t) byte;
            }
        }
    }

    // reference: same integer sums, the block scales in double, then the same
    // f32 bias element the ADD would add (acc first, bias second)
    std::vector<double> ref(n * nc, 0.0);
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t row = 0; row < n; row++) {
            double acc = 0.0;
            for (uint64_t b = 0; b < nb; b++) {
                int32_t isum = 0;
                for (uint64_t kk = 0; kk < 32; kk++) {
                    isum += qw[(size_t) row * k + b * 32 + kk] * (int) xq_t.i8()[c * k + b * 32 + kk];
                }
                acc += (double) isum * (double) f16_value(row + b) * (double) xd_t.f32()[c * nb + b];
            }
            ref[c * n + row] = acc + (double) bias_t.f32()[row];
        }
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 5;
    h.load_tensor(&h.in_defs.inputTensors[0], xq_t);
    h.load_tensor(&h.in_defs.inputTensors[1], xd_t);
    h.load_tensor(&h.in_defs.inputTensors[2], wq_t);
    h.load_tensor(&h.in_defs.inputTensors[3], wd_t);
    h.load_tensor(&h.in_defs.inputTensors[4], bias_t);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o_t);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GEMV_Q4_0_BIAS), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { xq_t.descriptor(), xd_t.descriptor(), wq_t.descriptor(),
                                                  wd_t.descriptor(), bias_t.descriptor(), o_t.descriptor() };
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

TEST(GemvQ4_0BiasGaudi2, K32N48)  { run_bias_case(32, 48); }
// tail: N is not a 256 multiple, so the last block's stores (and the padded
// bias lanes) are predicated
TEST(GemvQ4_0BiasGaudi2, K96N300Tail) { run_bias_case(96, 300); }
// K16: batch axis — distinct activation columns, output {N, n}
TEST(GemvQ4_0BiasGaudi2, K64N300T3)   { run_bias_case(64, 300, 3); }
// the h481 production shape (ssm_alpha): m=48, k=5120, one column
TEST(GemvQ4_0BiasGaudi2, K5120N48)    { run_bias_case(5120, 48); }
