// kernels/tests/swiglu_f32_test.cpp — sim golden-value test for
// swiglu_f32_gaudi2 (D7).
//
// out = silu(a) * b, silu(x) = x * sigmoid(x). Reference in double. K covers
// 64-lane multiples and tails; the values span the sigmoid's saturated and
// linear regions.

#include <cmath>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_SWIGLU_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

void run_swiglu_case(uint64_t k, uint64_t rows, float scale) {
    SimTensor a({k, rows}, tpc_lib_api::DATA_F32);
    SimTensor b({k, rows}, tpc_lib_api::DATA_F32);
    SimTensor o({k, rows}, tpc_lib_api::DATA_F32);

    uint32_t seed = 0x53574931u;
    for (uint64_t i = 0; i < k * rows; i++) {
        a.f32()[i] = simtest::lcg_f32(seed) * scale;
        b.f32()[i] = simtest::lcg_f32(seed);
    }

    std::vector<double> ref(k * rows);
    for (uint64_t i = 0; i < k * rows; i++) {
        const double g = a.f32()[i];
        ref[i]         = (g / (1.0 + std::exp(-g))) * (double) b.f32()[i];
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], a);
    h.load_tensor(&h.in_defs.inputTensors[1], b);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_SWIGLU_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { a.descriptor(), b.descriptor(), o.descriptor() };
    h.run(descs);

    for (uint64_t i = 0; i < k * rows; i++) {
        ASSERT_NEAR(o.f32()[i], ref[i], 1e-4 * std::fabs(ref[i]) + 1e-6) << "elem " << i;
    }
}

}  // namespace

TEST(SwigluF32Gaudi2, K64R5)       { run_swiglu_case(64, 5, 3.0f); }
// tails: K is not a 64 multiple, so the last chunk is stored predicated
TEST(SwigluF32Gaudi2, K257R3Tail)  { run_swiglu_case(257, 3, 3.0f); }
// a wide range pushes the sigmoid into both saturation regions
TEST(SwigluF32Gaudi2, K128R4Wide)  { run_swiglu_case(128, 4, 12.0f); }
TEST(SwigluF32Gaudi2, SingleRow)   { run_swiglu_case(96, 1, 1.0f); }
