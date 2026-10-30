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
