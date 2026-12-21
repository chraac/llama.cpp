// kernels/tests/gemv_f32_test.cpp — sim golden-value test for
// gemv_f32_gaudi2. dst[row] = sum_k x[k] * w[k, row]; w is {K, N} FCD-first.
//
// Reference: CPU f64 dot (accumulation-order-free); the kernel accumulates
// in f32 lanes, so tolerance is rel 1e-4 / abs 1e-5. K cases cover aligned
// and tail (K % 64 != 0) reductions.

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F32;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F32_TOK2;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F32_TOK4;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F32_R2;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F32_R4;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F32_R6;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

void run_gemv_case(uint64_t k, uint64_t n, uint64_t nc = 1,
                   uint32_t kernel = GGML_GAUDI2_KERNEL_GEMV_F32) {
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

    ASSERT_EQ(h.instantiate(kernel), tpc_lib_api::GLUE_SUCCESS);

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
// Step 1: rows-per-item bodies keep the token-column loop.
TEST(GemvF32Gaudi2, R2K128N13T1) { run_gemv_case(128, 13, 1, GGML_GAUDI2_KERNEL_GEMV_F32_R2); }
TEST(GemvF32Gaudi2, R4K129N7T3)  { run_gemv_case(129, 7, 3, GGML_GAUDI2_KERNEL_GEMV_F32_R4); }
TEST(GemvF32Gaudi2, R6K64N13T2)  { run_gemv_case(64, 13, 2, GGML_GAUDI2_KERNEL_GEMV_F32_R6); }

// h73 item 0: the token tile (K2_TOK output columns share one weight load).
// The index space stays in column units ({N rows, n columns}); the kernel only
// changes its own c0 step. nc set covers a short last tile for every residue
// class at T=4 ({1,3,4,5}: 1 = single short tile, 3 = exactly one short tile,
// 4 = one full tile, 5 = one full + one short) and T=2 ({1,2,3}).
TEST(GemvF32Gaudi2, Tok4N5T1)   { run_gemv_case(128, 5, 1, GGML_GAUDI2_KERNEL_GEMV_F32_TOK4); }
TEST(GemvF32Gaudi2, Tok4N5T3)   { run_gemv_case(128, 5, 3, GGML_GAUDI2_KERNEL_GEMV_F32_TOK4); }
TEST(GemvF32Gaudi2, Tok4N5T4)   { run_gemv_case(128, 5, 4, GGML_GAUDI2_KERNEL_GEMV_F32_TOK4); }
TEST(GemvF32Gaudi2, Tok4N5T5)   { run_gemv_case(128, 5, 5, GGML_GAUDI2_KERNEL_GEMV_F32_TOK4); }
// K tail under the tile: 257 % 64 != 0, and the column tail at the same time
TEST(GemvF32Gaudi2, Tok4N3T7Tail) { run_gemv_case(257, 3, 7, GGML_GAUDI2_KERNEL_GEMV_F32_TOK4); }
// production shape class: k = 4096 / width 1, four columns
TEST(GemvF32Gaudi2, Tok4K4096N1T4) { run_gemv_case(4096, 1, 4, GGML_GAUDI2_KERNEL_GEMV_F32_TOK4); }
TEST(GemvF32Gaudi2, Tok2N5T1)   { run_gemv_case(128, 5, 1, GGML_GAUDI2_KERNEL_GEMV_F32_TOK2); }
TEST(GemvF32Gaudi2, Tok2N5T2)   { run_gemv_case(128, 5, 2, GGML_GAUDI2_KERNEL_GEMV_F32_TOK2); }
TEST(GemvF32Gaudi2, Tok2N5T3)   { run_gemv_case(128, 5, 3, GGML_GAUDI2_KERNEL_GEMV_F32_TOK2); }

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
