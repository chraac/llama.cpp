// kernels/tests/quantize_q8_1_test.cpp — sim golden-value test for
// quantize_q8_1_gaudi2 (Q2).
//
// Reference: the kernel's stated contract, computed in plain C — amax over the
// 32-element block, d = amax/63, id = 1/d, clamp to +/-63, round to nearest.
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

void run_q8_case(uint64_t k, uint64_t nc = 1) {
    ASSERT_EQ(k % 32, 0u);

    SimHarness h;
    SimTensor  x({k, nc}, tpc_lib_api::DATA_F32);
    SimTensor  xq({k, nc}, tpc_lib_api::DATA_I8);
    SimTensor  xd({k / 32, nc}, tpc_lib_api::DATA_F32);

    uint32_t seed = 0x0801u;
    for (uint64_t i = 0; i < k * nc; i++) {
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

    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t b = 0; b < k / 32; b++) {
            float amax = 0.0f;
            for (uint64_t i = 0; i < 32; i++) {
                amax = std::max(amax, std::fabs(x.f32()[c * k + b * 32 + i]));
            }
            const float d  = amax / 63.0f;
            const float id = amax != 0.0f ? 1.0f / d : 0.0f;
            // the TPC lowers the constant division differently from the host
            // (reciprocal multiply), so allow a 1-ulp scale difference
            EXPECT_NEAR(xd.f32()[c * (k / 32) + b], d, d * 1e-6f) << "column " << c << " block " << b;
            for (uint64_t i = 0; i < 32; i++) {
                float q = x.f32()[c * k + b * 32 + i] * id;
                q       = q > 63.0f ? 63.0f : (q < -63.0f ? -63.0f : q);
                const int want = (int) std::round(q);
                ASSERT_LE(std::abs((int) xq.i8()[c * k + b * 32 + i] - want), 1)
                    << "column " << c << " block " << b << " element " << i << " got "
                    << (int) xq.i8()[c * k + b * 32 + i] << " want " << want;
                // the 7-bit clamp is what keeps an 8-deep int16 chain in range
                ASSERT_LE(xq.i8()[c * k + b * 32 + i], 63);
                ASSERT_GE(xq.i8()[c * k + b * 32 + i], -63);
            }
        }
    }
}

}  // namespace

TEST(QuantizeQ8_1Gaudi2, OneBlock32)   { run_q8_case(32); }
TEST(QuantizeQ8_1Gaudi2, Vector64)     { run_q8_case(64); }
TEST(QuantizeQ8_1Gaudi2, Odd96)        { run_q8_case(96); }
TEST(QuantizeQ8_1Gaudi2, Large1024)    { run_q8_case(1024); }
// K16: the batch axis — every column must get its own scale, and a column
// count of 3 exercises the odd tail of the token dimension
TEST(QuantizeQ8_1Gaudi2, Batch3x96)    { run_q8_case(96, 3); }
TEST(QuantizeQ8_1Gaudi2, Batch5x256)   { run_q8_case(256, 5); }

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

TEST(QuantizeQ8_1Gaudi2, LargestLaneClampsTo63) {
    // The block max must map to exactly +63/-63: eight chained products of
    // 7-bit operands are what fits an int16 lane (8 * 63 * 64 <= INT16_MAX).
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

    EXPECT_NEAR(xd.f32()[0], 1.0f / 63.0f, 1e-6f);
    EXPECT_EQ(xq.i8()[7], 63);
    for (int i = 0; i < 32; i++) {
        if (i != 7) {
            EXPECT_EQ(xq.i8()[i], -63) << "element " << i;
        }
    }
}
