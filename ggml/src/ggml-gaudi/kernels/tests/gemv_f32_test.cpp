// kernels/tests/gemv_f32_test.cpp — sim golden-value test for
// gemv_f32_gaudi2. dst[row] = sum_k x[k] * w[k, row]; w is {K, N} FCD-first.
//
// Reference: CPU f64 dot (accumulation-order-free); the kernel accumulates
// in f32 lanes, so tolerance is rel 1e-4 / abs 1e-5. K cases cover aligned
// and tail (K % 64 != 0) reductions.

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

void run_gemv_case(uint64_t k, uint64_t n, uint64_t nc = 1) {
    SimHarness h;

    SimTensor x({k, nc}, tpc_lib_api::DATA_F32);  // activation, one column per token
    SimTensor w({k, n}, tpc_lib_api::DATA_F32);   // weights, FCD-first
    SimTensor o({n, nc}, tpc_lib_api::DATA_F32);  // output

    uint32_t seed = 0x6E11F32u;
    for (uint64_t i = 0; i < k * nc; i++) {
        x.f32()[i] = simtest::lcg_f32(seed);
    }
    for (uint64_t i = 0; i < k * n; i++) {
        w.f32()[i] = simtest::lcg_f32(seed);
    }

    // reference in f64
    std::vector<double> ref(n * nc);
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t row = 0; row < n; row++) {
            double acc = 0.0;
            for (uint64_t kk = 0; kk < k; kk++) {
                acc += (double) x.f32()[c * k + kk] * (double) w.f32()[kk + row * k];
            }
            ref[c * n + row] = acc;
        }
    }

    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], w);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GEMV_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = {x.descriptor(), w.descriptor(), o.descriptor()};
    h.run(descs);

    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t row = 0; row < n; row++) {
            const double got = o.f32()[c * n + row];
            ASSERT_NEAR(got, ref[c * n + row], 1e-4 * std::fabs(ref[c * n + row]) + 1e-5)
                << "column " << c << " row " << row;
        }
    }
}

}  // namespace

TEST(GemvF32Gaudi2, K64N1)     { run_gemv_case(64, 1); }
TEST(GemvF32Gaudi2, K65Tail)   { run_gemv_case(65, 1); }
TEST(GemvF32Gaudi2, K128N4)    { run_gemv_case(128, 4); }
TEST(GemvF32Gaudi2, K257Tail)  { run_gemv_case(257, 3); }
TEST(GemvF32Gaudi2, K1000N8)   { run_gemv_case(1000, 8); }
// K16: the token axis — distinct activations per column, output {N, n}
TEST(GemvF32Gaudi2, K128N5T4)  { run_gemv_case(128, 5, 4); }
TEST(GemvF32Gaudi2, K257N3T7)  { run_gemv_case(257, 3, 7); }

// all-zero and max-magnitude edge rows (design-notes §9.4)
TEST(GemvF32Gaudi2, EdgeRows) {
    SimHarness h;

    const uint64_t k = 64, n = 3;
    SimTensor x({k, 1}, tpc_lib_api::DATA_F32);
    SimTensor w({k, n}, tpc_lib_api::DATA_F32);
    SimTensor o({n, 1}, tpc_lib_api::DATA_F32);

    for (uint64_t i = 0; i < k; i++) {
        x.f32()[i] = (float) (i % 7) - 3.0f;
    }
    for (uint64_t i = 0; i < k; i++) {
        w.f32()[i] = 0.0f;                       // row 0: zeros
    }
    for (uint64_t i = 0; i < k; i++) {
        w.f32()[k + i] = 1e30f * ((i & 1) ? 1.0f : -1.0f);  // row 1: large magnitude
    }
    for (uint64_t i = 0; i < k; i++) {
        w.f32()[2 * k + i] = 1.0f;               // row 2: ones
    }

    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], w);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GEMV_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = {x.descriptor(), w.descriptor(), o.descriptor()};
    h.run(descs);

    EXPECT_EQ(o.f32()[0], 0.0f);  // zeros row
    // large-magnitude row stays finite: |x| <= 3, sum of 64 terms ~ 1e32 < f32 max
    double large = 0.0;
    for (uint64_t i = 0; i < k; i++) {
        large += (double) x.f32()[i] * (double) w.f32()[k + i];
    }
    ASSERT_NEAR(o.f32()[1], large, 1e24 * std::fabs(large) + 1e24);
    double ones = 0.0;
    for (uint64_t i = 0; i < k; i++) {
        ones += x.f32()[i];
    }
    ASSERT_NEAR(o.f32()[2], ones, 1e-3);
}
