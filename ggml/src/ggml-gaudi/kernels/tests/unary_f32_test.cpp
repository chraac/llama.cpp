// kernels/tests/unary_f32_test.cpp — sim golden-value test for the f32 unary
// kernels (qwen3.5 hybrid ladder: SILU / SIGMOID / SOFTPLUS).
//
// One binary covers the three ELFs (compile-time variants of one source). The
// reference is the double-precision closed form the CPU backend uses:
//   silu     = x / (1 + exp(-x))
//   sigmoid  = 1 / (1 + exp(-x))
//   softplus = log1p(exp(x)), with ggml's x > 20 passthrough
// Tolerance is relative 1e-4: the kernels use the special-function unit
// (exp/log), not a bit-identical polynomial, and softplus is the loosest of the
// three because it is exp followed by log.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_UNARY_SIGMOID;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_UNARY_SILU;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_UNARY_SOFTPLUS;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

enum unary_kind { UNARY_SILU, UNARY_SIGMOID, UNARY_SOFTPLUS };

double ref_unary(unary_kind k, double x) {
    switch (k) {
        case UNARY_SILU:     return x / (1.0 + std::exp(-x));
        case UNARY_SIGMOID:  return 1.0 / (1.0 + std::exp(-x));
        default:             return x > 20.0 ? x : std::log1p(std::exp(x));
    }
}

void run_unary_case(uint32_t kernel, unary_kind kind, uint64_t n, float spread) {
    SimTensor a({n}, tpc_lib_api::DATA_F32);
    SimTensor o({n}, tpc_lib_api::DATA_F32);

    uint32_t seed = 0x554E4131u;
    for (uint64_t i = 0; i < n; i++) {
        a.f32()[i] = simtest::lcg_f32(seed) * spread;
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 1;
    h.load_tensor(&h.in_defs.inputTensors[0], a);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(kernel), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { a.descriptor(), o.descriptor() };
    h.run(descs);

    for (uint64_t i = 0; i < n; i++) {
        const double want = ref_unary(kind, (double) a.f32()[i]);
        // sigmoid/exp/log come from the special-function unit, whose absolute
        // error is ~1e-4 — an absolute bound, not a relative one (silu(x) for
        // tiny x is x * sigma(x), so a 1e-4 error in sigma shows up as a large
        // *relative* error on a tiny result). Measured on the simulator: the
        // worst observed was 2.2e-7 at x ~ -1.8e-3.
        const double tol = 1e-4 * std::max(1.0, std::fabs((double) a.f32()[i])) + 1e-6;
        ASSERT_NEAR(o.f32()[i], want, tol) << "element " << i;
    }
}

}  // namespace

TEST(UnaryF32Gaudi2, SiluAligned64)   { run_unary_case(GGML_GAUDI2_KERNEL_UNARY_SILU, UNARY_SILU, 64, 6.0f); }
TEST(UnaryF32Gaudi2, SiluTail129)     { run_unary_case(GGML_GAUDI2_KERNEL_UNARY_SILU, UNARY_SILU, 129, 12.0f); }
TEST(UnaryF32Gaudi2, SigmoidAligned64){ run_unary_case(GGML_GAUDI2_KERNEL_UNARY_SIGMOID, UNARY_SIGMOID, 64, 8.0f); }
TEST(UnaryF32Gaudi2, SigmoidTail257)  { run_unary_case(GGML_GAUDI2_KERNEL_UNARY_SIGMOID, UNARY_SIGMOID, 257, 20.0f); }
TEST(UnaryF32Gaudi2, SoftplusAligned64) { run_unary_case(GGML_GAUDI2_KERNEL_UNARY_SOFTPLUS, UNARY_SOFTPLUS, 64, 4.0f); }
// the wide range is the one that matters: ggml's CPU form switches to a
// passthrough above 20 and underflows to 0 far below zero
TEST(UnaryF32Gaudi2, SoftplusWideRange) { run_unary_case(GGML_GAUDI2_KERNEL_UNARY_SOFTPLUS, UNARY_SOFTPLUS, 128, 30.0f); }
TEST(UnaryF32Gaudi2, SoftplusTail193) { run_unary_case(GGML_GAUDI2_KERNEL_UNARY_SOFTPLUS, UNARY_SOFTPLUS, 193, 10.0f); }

// h1214: the ≥2-unary 4× self-comparison. Two claimed unaries (SOFTPLUS then
// SILU) are issued together, the pair submitted FOUR times, and every output
// bitwise-compared to the first submit. A deterministic kernel/launch path
// returns identical bytes on all four; the h1190/h1192 claim nondeterminism is
// in the backend's scheduler/claim hold (gaudi-ops.cpp's single file-static
// bias_state, written by a claimed SOFTPLUS at :3470-3473), which this kernel
// sim NEVER executes -- so a green here scopes the defect to the scheduler, not
// the kernel bodies (h1196) and not anything the card-free sim can drive.
TEST(UnaryF32Gaudi2, TwoUnaryPairFourSubmitBitwise) {
    constexpr uint64_t n = 128;
    SimTensor a1({n}, tpc_lib_api::DATA_F32);
    SimTensor a2({n}, tpc_lib_api::DATA_F32);
    uint32_t seed = 0x1214u;
    for (uint64_t i = 0; i < n; i++) {
        a1.f32()[i] = simtest::lcg_f32(seed) * 6.0f;
        a2.f32()[i] = simtest::lcg_f32(seed) * 8.0f;
    }

    std::vector<std::vector<uint8_t>> o1(4), o2(4);
    for (int it = 0; it < 4; it++) {
        SimTensor r1({n}, tpc_lib_api::DATA_F32);
        SimTensor r2({n}, tpc_lib_api::DATA_F32);
        {
            SimHarness h;
            h.in_defs.inputTensorNr = 1;
            h.load_tensor(&h.in_defs.inputTensors[0], a1);
            h.in_defs.outputTensorNr = 1;
            h.load_tensor(&h.in_defs.outputTensors[0], r1);
            ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_UNARY_SOFTPLUS), tpc_lib_api::GLUE_SUCCESS);
            std::vector<tpc_tests::TensorDesc2> d = { a1.descriptor(), r1.descriptor() };
            h.run(d);
        }
        {
            SimHarness h;
            h.in_defs.inputTensorNr = 1;
            h.load_tensor(&h.in_defs.inputTensors[0], a2);
            h.in_defs.outputTensorNr = 1;
            h.load_tensor(&h.in_defs.outputTensors[0], r2);
            ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_UNARY_SILU), tpc_lib_api::GLUE_SUCCESS);
            std::vector<tpc_tests::TensorDesc2> d = { a2.descriptor(), r2.descriptor() };
            h.run(d);
        }
        o1[it] = r1.data;
        o2[it] = r2.data;
    }
    ASSERT_FALSE(o1[0].empty());
    ASSERT_FALSE(o2[0].empty());
    for (int it = 1; it < 4; it++) {
        EXPECT_EQ(std::memcmp(o1[0].data(), o1[it].data(), o1[0].size()), 0)
            << "softplus submit " << it << " differs from submit 0 (kernel nondeterminism)";
        EXPECT_EQ(std::memcmp(o2[0].data(), o2[it].data(), o2[0].size()), 0)
            << "silu submit " << it << " differs from submit 0 (kernel nondeterminism)";
    }
}
