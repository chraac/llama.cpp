// kernels/tests/gemv_q8_0_test.cpp — sim golden-value test for
// gemv_q8_0_lanes_gaudi2 (K8a; sim coverage added with K16).
//
// The fixture builds the REPACKED planes exactly as the host does: within each
// 256-row block row r sits at byte position 2r (r < 128) / 2(r-128)+1, and the
// per-block scales stay in natural row order. The kernel's int16 lanes chain
// FOUR products before widening (4 * 127 * 63 <= INT16_MAX); the fixture keeps
// |q_w| <= 60 and |q_x| <= 60, so the chain never wraps and the reference can
// be the plain integer dot.
//
// Scales are exact fp16 values (0.5 / 1.0 / 1.5), so device and reference see
// identical weights; the only tolerance needed is f32 accumulation over blocks.

#include <algorithm>
#include <cmath>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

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

void run_q8_case(uint64_t k, uint64_t n, uint64_t nc = 1) {
    ASSERT_EQ(k % 32, 0u);
    const uint64_t nb    = k / 32;
    const uint64_t n_pad = (n + 255) / 256 * 256;

    SimTensor xq_t({k, nc}, tpc_lib_api::DATA_I8);
    SimTensor xd_t({nb, nc}, tpc_lib_api::DATA_F32);
    SimTensor wq_t({k * n_pad}, tpc_lib_api::DATA_I8);
    SimTensor wd_t({n_pad, nb}, tpc_lib_api::DATA_F16);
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

    // weights in [-60, 60] per (row, k), so a 4-deep int16 chain cannot wrap
    std::vector<int> qw((size_t) k * n);
    for (uint64_t row = 0; row < n; row++) {
        for (uint64_t kk = 0; kk < k; kk++) {
            qw[(size_t) row * k + kk] = (int) (((row * 3 + kk * 5) % 121) - 60);
        }
    }

    for (uint64_t row = 0; row < n; row++) {
        const uint64_t blk = row / 256;
        const uint64_t loc = row % 256;
        const uint64_t pos = loc < 128 ? 2 * loc : 2 * (loc - 128) + 1;
        for (uint64_t b = 0; b < nb; b++) {
            // w_d: natural row order, block-major
            wd_t.bf16()[b * n_pad + row] = f16_bits_for_value(row + b);
            for (uint64_t kk = 0; kk < 32; kk++) {
                wq_t.i8()[(size_t) (b * 32 + kk) * n_pad + blk * 256 + pos] =
                    (int8_t) qw[(size_t) row * k + b * 32 + kk];
            }
        }
    }

    // reference: the integer dot, then the block scales in double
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

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GEMV_Q8_0), tpc_lib_api::GLUE_SUCCESS);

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

TEST(GemvQ8_0Gaudi2, K32N256)     { run_q8_case(32, 256); }
TEST(GemvQ8_0Gaudi2, K64N512)     { run_q8_case(64, 512); }
// tail: N is not a 256 multiple, so the last block's stores are predicated
TEST(GemvQ8_0Gaudi2, K96N300Tail) { run_q8_case(96, 300); }
// K16: batch axis — distinct activation columns, output {N, n}
TEST(GemvQ8_0Gaudi2, K64N300T3)   { run_q8_case(64, 300, 3); }
TEST(GemvQ8_0Gaudi2, K96N512T5)   { run_q8_case(96, 512, 5); }
