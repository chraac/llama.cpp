// kernels/tests/quantize_q8_1s_test.cpp — sim test for quantize_q8_1s (D1,
// h23), the Q4_K companion quantizer.
//
// Same q/d contract as quantize_q8_1 (amax/63 over the 32-element block, clamp
// to +/-63, RHNE round), plus a third output: the sum of the QUANTIZED values.
// The sum must equal the sum of the kernel's own x_q output exactly — the Q4_K
// GEMV's affine min term is only right if the correction uses the same int8
// operand the MAC multiplied.

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1S;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

void run_case(uint64_t k, uint64_t nc = 1) {
    ASSERT_EQ(k % 32, 0u);

    SimHarness h;
    SimTensor  x({k, nc}, tpc_lib_api::DATA_F32);
    SimTensor  xq({k, nc}, tpc_lib_api::DATA_I8);
    SimTensor  xd({k / 32, nc}, tpc_lib_api::DATA_F32);
    SimTensor  xs({k / 32, nc}, tpc_lib_api::DATA_F32);

    uint32_t seed = 0x0a01u;
    for (uint64_t i = 0; i < k * nc; i++) {
        x.f32()[i] = simtest::lcg_f32(seed) * 3.0f;
    }

    h.in_defs.inputTensorNr = 1;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.in_defs.outputTensorNr = 3;
    h.load_tensor(&h.in_defs.outputTensors[0], xq);
    h.load_tensor(&h.in_defs.outputTensors[1], xd);
    h.load_tensor(&h.in_defs.outputTensors[2], xs);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1S), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { x.descriptor(), xq.descriptor(), xd.descriptor(),
                                                  xs.descriptor() };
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
            EXPECT_NEAR(xd.f32()[c * (k / 32) + b], d, d * 1e-6f) << "column " << c << " block " << b;

            int want_sum = 0;
            for (uint64_t i = 0; i < 32; i++) {
                float q = x.f32()[c * k + b * 32 + i] * id;
                q       = q > 63.0f ? 63.0f : (q < -63.0f ? -63.0f : q);
                const int want = (int) std::round(q);
                const int got  = (int) xq.i8()[c * k + b * 32 + i];
                ASSERT_LE(std::abs(got - want), 1)
                    << "column " << c << " block " << b << " element " << i;
                // the correction must read back the kernel's own operand
                want_sum += got;
            }
            ASSERT_EQ(xs.f32()[c * (k / 32) + b], (float) want_sum)
                << "column " << c << " block " << b;
        }
    }
}

}  // namespace

TEST(QuantizeQ8_1sGaudi2, OneBlock32)  { run_case(32); }
TEST(QuantizeQ8_1sGaudi2, Vector64)    { run_case(64); }
TEST(QuantizeQ8_1sGaudi2, Odd96)       { run_case(96); }
TEST(QuantizeQ8_1sGaudi2, Large1024)   { run_case(1024); }
TEST(QuantizeQ8_1sGaudi2, Batch3x96)   { run_case(96, 3); }
TEST(QuantizeQ8_1sGaudi2, Batch5x256)  { run_case(256, 5); }

TEST(QuantizeQ8_1sGaudi2, ZeroBlock) {
    // amax == 0 -> d = 0, q = 0 and the sum is 0 (not NaN)
    SimHarness h;
    SimTensor  x({64}, tpc_lib_api::DATA_F32);
    SimTensor  xq({64}, tpc_lib_api::DATA_I8);
    SimTensor  xd({2}, tpc_lib_api::DATA_F32);
    SimTensor  xs({2}, tpc_lib_api::DATA_F32);
    for (int i = 0; i < 64; i++) {
        x.f32()[i] = 0.0f;
    }

    h.in_defs.inputTensorNr = 1;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.in_defs.outputTensorNr = 3;
    h.load_tensor(&h.in_defs.outputTensors[0], xq);
    h.load_tensor(&h.in_defs.outputTensors[1], xd);
    h.load_tensor(&h.in_defs.outputTensors[2], xs);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1S), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { x.descriptor(), xq.descriptor(), xd.descriptor(),
                                                  xs.descriptor() };
    h.run(descs);

    for (int i = 0; i < 64; i++) {
        EXPECT_EQ(xq.i8()[i], 0) << "element " << i;
    }
    EXPECT_EQ(xd.f32()[0], 0.0f);
    EXPECT_EQ(xd.f32()[1], 0.0f);
    EXPECT_EQ(xs.f32()[0], 0.0f);
    EXPECT_EQ(xs.f32()[1], 0.0f);
}
