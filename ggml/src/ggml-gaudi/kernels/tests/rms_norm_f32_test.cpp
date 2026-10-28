// kernels/tests/rms_norm_f32_test.cpp — sim golden-value test for
// rms_norm_f32_gaudi2 (D7).
//
// out[row, :] = x[row, :] * 1/sqrt(mean(x[row, :]^2) + eps)
// Reference in double: the kernel reduces in f32 lanes and applies rsqrt from
// the special-function unit, so tolerance is rel 1e-4 / abs 1e-6. K covers
// exact 64-lane multiples and tails; eps covers a normal model value and 0.

#include <cmath>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_RMS_NORM_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

void run_rms_case(uint64_t k, uint64_t rows, float eps) {
    SimTensor x({k, rows}, tpc_lib_api::DATA_F32);
    SimTensor e({1}, tpc_lib_api::DATA_F32);
    SimTensor o({k, rows}, tpc_lib_api::DATA_F32);
    e.f32()[0] = eps;

    uint32_t seed = 0x524D5331u;
    for (uint64_t i = 0; i < k * rows; i++) {
        x.f32()[i] = simtest::lcg_f32(seed) * 3.0f;
    }

    // reference in double
    std::vector<double> ref(k * rows);
    for (uint64_t row = 0; row < rows; row++) {
        double sum = 0.0;
        for (uint64_t i = 0; i < k; i++) {
            const double v = x.f32()[row * k + i];
            sum += v * v;
        }
        const double scale = 1.0 / std::sqrt(sum / (double) k + (double) eps);
        for (uint64_t i = 0; i < k; i++) {
            ref[row * k + i] = (double) x.f32()[row * k + i] * scale;
        }
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], e);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_RMS_NORM_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { x.descriptor(), e.descriptor(), o.descriptor() };
    h.run(descs);

    for (uint64_t row = 0; row < rows; row++) {
        for (uint64_t i = 0; i < k; i++) {
            const double want = ref[row * k + i];
            ASSERT_NEAR(o.f32()[row * k + i], want, 1e-4 * std::fabs(want) + 1e-6)
                << "row " << row << " elem " << i;
        }
    }
}

}  // namespace

TEST(RmsNormF32Gaudi2, K64R5)      { run_rms_case(64, 5, 1e-6f); }
TEST(RmsNormF32Gaudi2, K2048R3)    { run_rms_case(2048, 3, 1e-5f); }
// K not a 64 multiple: the sum must ignore the padded lanes and the store its tail
TEST(RmsNormF32Gaudi2, K257R3Tail) { run_rms_case(257, 3, 1e-6f); }
TEST(RmsNormF32Gaudi2, K96R1Eps0)  { run_rms_case(96, 1, 0.0f); }

// a zero row must stay zero (0 * rsqrt(eps) is 0, not NaN)
TEST(RmsNormF32Gaudi2, ZeroRow) {
    const uint64_t k = 64, rows = 2;
    SimTensor x({k, rows}, tpc_lib_api::DATA_F32);
    SimTensor e({1}, tpc_lib_api::DATA_F32);
    SimTensor o({k, rows}, tpc_lib_api::DATA_F32);
    e.f32()[0] = 1e-6f;
    for (uint64_t i = 0; i < k; i++) {
        x.f32()[k + i] = 1.0f;  // row 1 all ones, row 0 all zeros
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], e);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);
    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_RMS_NORM_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { x.descriptor(), e.descriptor(), o.descriptor() };
    h.run(descs);

    for (uint64_t i = 0; i < k; i++) {
        EXPECT_EQ(o.f32()[i], 0.0f) << "elem " << i;
        EXPECT_NEAR(o.f32()[k + i], 1.0f, 1e-3f) << "elem " << i;
    }
}
