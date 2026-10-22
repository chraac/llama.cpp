// kernels/tests/gemv_bf16_test.cpp — sim golden-value test for
// gemv_bf16_gaudi2. Weights bf16 {K, N}; activation f32; output f32.
//
// Reference: weights converted f32 -> bf16 (round-to-nearest-even, matching
// the tensor unit) then dot in f64. bf16 mantissa (~0.4% per weight) sets
// the tolerance: rel 2e-2 / abs 1e-3.

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_BF16;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

void run_gemv_bf16_case(uint64_t k, uint64_t n) {
    SimHarness h;

    SimTensor x({k, 1}, tpc_lib_api::DATA_F32);
    SimTensor w({k, n}, tpc_lib_api::DATA_BF16);
    SimTensor o({n, 1}, tpc_lib_api::DATA_F32);

    uint32_t seed = 0xBF16EED5u;
    for (uint64_t i = 0; i < k; i++) {
        x.f32()[i] = simtest::lcg_f32(seed);
    }
    std::vector<double> wf(k * n);
    for (uint64_t i = 0; i < k * n; i++) {
        const float v = simtest::lcg_f32(seed);
        w.bf16()[i]   = simtest::f32_to_bf16_bits(v);
        wf[i]         = (double) simtest::bf16_bits_to_f32(w.bf16()[i]);
    }

    std::vector<double> ref(n);
    for (uint64_t row = 0; row < n; row++) {
        double acc = 0.0;
        for (uint64_t kk = 0; kk < k; kk++) {
            acc += (double) x.f32()[kk] * wf[kk + row * k];
        }
        ref[row] = acc;
    }

    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], w);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GEMV_BF16), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = {x.descriptor(), w.descriptor(), o.descriptor()};
    h.run(descs);

    for (uint64_t row = 0; row < n; row++) {
        const double got = o.f32()[row];
        ASSERT_NEAR(got, ref[row], 2e-2 * std::fabs(ref[row]) + 1e-3) << "row " << row;
    }
}

}  // namespace

TEST(GemvBf16Gaudi2, K64N1)    { run_gemv_bf16_case(64, 1); }
TEST(GemvBf16Gaudi2, K65Tail)  { run_gemv_bf16_case(65, 1); }
TEST(GemvBf16Gaudi2, K128N4)   { run_gemv_bf16_case(128, 4); }
TEST(GemvBf16Gaudi2, K129Tail) { run_gemv_bf16_case(129, 3); }
TEST(GemvBf16Gaudi2, K1000N8)  { run_gemv_bf16_case(1000, 8); }

// bf16-exact weights must match exact arithmetic: powers of two convert
// losslessly, so the outputs are exact
TEST(GemvBf16Gaudi2, ExactBf16Weights) {
    SimHarness h;

    const uint64_t k = 128, n = 2;
    SimTensor x({k, 1}, tpc_lib_api::DATA_F32);
    SimTensor w({k, n}, tpc_lib_api::DATA_BF16);
    SimTensor o({n, 1}, tpc_lib_api::DATA_F32);

    for (uint64_t i = 0; i < k; i++) {
        x.f32()[i] = 1.0f;  // exact
    }
    for (uint64_t i = 0; i < k; i++) {
        w.bf16()[i]     = simtest::f32_to_bf16_bits(0.5f);   // row 0: exact
        w.bf16()[k + i] = simtest::f32_to_bf16_bits(-2.0f);  // row 1: exact
    }

    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], w);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GEMV_BF16), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = {x.descriptor(), w.descriptor(), o.descriptor()};
    h.run(descs);

    EXPECT_EQ(o.f32()[0], 64.0f);    // 128 * 1.0 * 0.5
    EXPECT_EQ(o.f32()[1], -256.0f);  // 128 * 1.0 * -2.0
}
