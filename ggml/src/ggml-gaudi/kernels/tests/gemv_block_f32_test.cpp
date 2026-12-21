// kernels/tests/gemv_block_f32_test.cpp — sim golden-value test for the
// block-GEMV variants (H4 Phase 2 / K1): gemv_block_f32_gaudi2.c built per R
// as gemv_f32_r{2,4,8,16}. Same math as gemv_f32 (dst[row] = sum_k x[k] *
// w[k,row], FCD-first weights); the block form adds R rows per work item and
// predicated tail rows — cases cover N % R != 0 and N == 1 (the forced 2-D
// weight descriptor) plus K tails.

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F32_R2;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F32_R4;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F32_R6;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F32_R8;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F32_R16;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

uint32_t kernel_enum(uint32_t r) {
    switch (r) {
        case 2:  return GGML_GAUDI2_KERNEL_GEMV_F32_R2;
        case 4:  return GGML_GAUDI2_KERNEL_GEMV_F32_R4;
        case 6:  return GGML_GAUDI2_KERNEL_GEMV_F32_R6;
        case 8:  return GGML_GAUDI2_KERNEL_GEMV_F32_R8;
        default: return GGML_GAUDI2_KERNEL_GEMV_F32_R16;
    }
}

void run_block_case(uint32_t r, uint64_t k, uint64_t n) {
    SimHarness h;

    SimTensor x({k, 1}, tpc_lib_api::DATA_F32);   // activation
    SimTensor w({k, n}, tpc_lib_api::DATA_F32);   // weights, FCD-first
    SimTensor o({n, 1}, tpc_lib_api::DATA_F32);   // output

    uint32_t seed = 0xB10CF32u;
    for (uint64_t i = 0; i < k; i++) {
        x.f32()[i] = simtest::lcg_f32(seed);
    }
    for (uint64_t i = 0; i < k * n; i++) {
        w.f32()[i] = simtest::lcg_f32(seed);
    }

    // reference in f64 (accumulation-order-free)
    std::vector<double> ref(n);
    for (uint64_t row = 0; row < n; row++) {
        double acc = 0.0;
        for (uint64_t kk = 0; kk < k; kk++) {
            acc += (double) x.f32()[kk] * (double) w.f32()[kk + row * k];
        }
        ref[row] = acc;
    }

    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], w);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(kernel_enum(r)), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = {x.descriptor(), w.descriptor(), o.descriptor()};
    h.run(descs);

    for (uint64_t row = 0; row < n; row++) {
        const double got = o.f32()[row];
        ASSERT_NEAR(got, ref[row], 1e-4 * std::fabs(ref[row]) + 1e-5)
            << "R" << r << " row " << row;
    }
}

}  // namespace

// plan Phase 2: sim tests for R = 2/4/8(16) including N not divisible by R
TEST(GemvBlockF32Gaudi2, R2K64N5)    { run_block_case(2, 64, 5); }
TEST(GemvBlockF32Gaudi2, R2K256N4)   { run_block_case(2, 256, 4); }
TEST(GemvBlockF32Gaudi2, R4K64N1)    { run_block_case(4, 64, 1); }    // forced 2-D weight, tail = 1 row
TEST(GemvBlockF32Gaudi2, R4K256N9)   { run_block_case(4, 256, 9); }
TEST(GemvBlockF32Gaudi2, R4K65N3)    { run_block_case(4, 65, 3); }    // K tail + N tail
TEST(GemvBlockF32Gaudi2, R6K128N13)  { run_block_case(6, 128, 13); }  // row tail
TEST(GemvBlockF32Gaudi2, R6K257N25)  { run_block_case(6, 257, 25); }  // K + row tail
TEST(GemvBlockF32Gaudi2, R8K128N16)  { run_block_case(8, 128, 16); }
TEST(GemvBlockF32Gaudi2, R8K1000N17) { run_block_case(8, 1000, 17); }
TEST(GemvBlockF32Gaudi2, R16K128N33) { run_block_case(16, 128, 33); }
