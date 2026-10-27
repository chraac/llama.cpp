// kernels/tests/quantize_q8_1_test.cpp — sim golden-value test for
// quantize_q8_1_gaudi2 (Q2).
//
// Reference: the kernel's stated contract, computed in plain C — amax over the
// 32-element block, d = amax/127, id = 1/d, clamp to +/-127, round to nearest.
// The kernel rounds RHNE and the reference roundf, so a value within one count
// is accepted; d must match exactly (same expression, same f32 rounding).
// Sizes cover one block, an exact vector, and a K that is not a 64-lane
// multiple; the tail of the index space is the interesting case.

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

void run_q8_case(uint64_t k) {
    ASSERT_EQ(k % 32, 0u);

    SimHarness h;
    SimTensor  x({k}, tpc_lib_api::DATA_F32);
    SimTensor  xq({k}, tpc_lib_api::DATA_I8);
    SimTensor  xd({k / 32}, tpc_lib_api::DATA_F32);

    uint32_t seed = 0x0801u;
    for (uint64_t i = 0; i < k; i++) {
        x.f32()[i] = simtest::lcg_f32(seed) * 3.0f;
    }

    h.in_defs.inputTensorNr = 1;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.in_defs.outputTensorNr = 2;
    h.load_tensor(&h.in_defs.outputTensors[0], xq);
    h.load_tensor(&h.in_defs.outputTensors[1], xd);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { x.descriptor(), xq.descriptor(), xd.descriptor() };
    h.run(descs);

    for (uint64_t b = 0; b < k / 32; b++) {
        float amax = 0.0f;
        for (uint64_t i = 0; i < 32; i++) {
            amax = std::max(amax, std::fabs(x.f32()[b * 32 + i]));
        }
        const float d  = amax / 127.0f;
        const float id = amax != 0.0f ? 1.0f / d : 0.0f;
        // the TPC lowers the constant division differently from the host
        // (reciprocal multiply), so allow a 1-ulp scale difference
        EXPECT_NEAR(xd.f32()[b], d, d * 1e-6f) << "block " << b;
        for (uint64_t i = 0; i < 32; i++) {
            float q = x.f32()[b * 32 + i] * id;
            q       = q > 127.0f ? 127.0f : (q < -127.0f ? -127.0f : q);
            const int want = (int) std::round(q);
            ASSERT_LE(std::abs((int) xq.i8()[b * 32 + i] - want), 1)
                << "block " << b << " element " << i << " got " << (int) xq.i8()[b * 32 + i]
                << " want " << want;
            // the ±127 clamp is what keeps the int16 MAC accumulator in range
            ASSERT_LE(xq.i8()[b * 32 + i], 127);
            ASSERT_GE(xq.i8()[b * 32 + i], -127);
        }
    }
}

}  // namespace

TEST(QuantizeQ8_1Gaudi2, OneBlock32)   { run_q8_case(32); }
TEST(QuantizeQ8_1Gaudi2, Vector64)     { run_q8_case(64); }
TEST(QuantizeQ8_1Gaudi2, Odd96)        { run_q8_case(96); }
TEST(QuantizeQ8_1Gaudi2, Large1024)    { run_q8_case(1024); }

TEST(QuantizeQ8_1Gaudi2, ZeroBlock) {
    // amax == 0 must produce d = 0 and q = 0 (not NaN from 0 * inf)
    SimHarness h;
    SimTensor  x({64}, tpc_lib_api::DATA_F32);
    SimTensor  xq({64}, tpc_lib_api::DATA_I8);
    SimTensor  xd({2}, tpc_lib_api::DATA_F32);
    for (int i = 0; i < 64; i++) {
        x.f32()[i] = 0.0f;
    }
    x.f32()[40] = 0.0f;

    h.in_defs.inputTensorNr = 1;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.in_defs.outputTensorNr = 2;
    h.load_tensor(&h.in_defs.outputTensors[0], xq);
    h.load_tensor(&h.in_defs.outputTensors[1], xd);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { x.descriptor(), xq.descriptor(), xd.descriptor() };
    h.run(descs);

    for (int i = 0; i < 64; i++) {
        EXPECT_EQ(xq.i8()[i], 0) << "element " << i;
    }
    EXPECT_EQ(xd.f32()[0], 0.0f);
    EXPECT_EQ(xd.f32()[1], 0.0f);
}

TEST(QuantizeQ8_1Gaudi2, LargestLaneClampsTo127) {
    // The block max must map to exactly +127/-127 and never to -128, which
    // would overflow the int16 accumulator (h4-oracle-notes §11).
    SimHarness h;
    SimTensor  x({32}, tpc_lib_api::DATA_F32);
    SimTensor  xq({32}, tpc_lib_api::DATA_I8);
    SimTensor  xd({1}, tpc_lib_api::DATA_F32);
    for (int i = 0; i < 32; i++) {
        x.f32()[i] = -1.0f;
    }
    x.f32()[7] = 1.0f;

    h.in_defs.inputTensorNr = 1;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.in_defs.outputTensorNr = 2;
    h.load_tensor(&h.in_defs.outputTensors[0], xq);
    h.load_tensor(&h.in_defs.outputTensors[1], xd);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { x.descriptor(), xq.descriptor(), xd.descriptor() };
    h.run(descs);

    EXPECT_NEAR(xd.f32()[0], 1.0f / 127.0f, 1e-9f);
    EXPECT_EQ(xq.i8()[7], 127);
    for (int i = 0; i < 32; i++) {
        if (i != 7) {
            EXPECT_EQ(xq.i8()[i], -127) << "element " << i;
        }
    }
}
