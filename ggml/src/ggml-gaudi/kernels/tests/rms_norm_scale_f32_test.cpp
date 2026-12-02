// kernels/tests/rms_norm_scale_f32_test.cpp — h1245 sim OUTPUT test for
// rms_norm_scale_f32_gaudi2 (h889/L8; DEFAULT ON since h892): the shipped
// rms_norm body plus the per-channel weight multiply in its epilogue.
//
//   out[row, k] = (x[row, k] * rsqrt(mean(x[row, :]^2) + eps)) * w[k]
//
//   x {K, rows} f32, w {K} f32 (rank-1, broadcast over rows), eps {1} f32,
//   out {K, rows} f32; one work point per row.
//
// The body was glue-registered (id 70) with NO named sim test -- h1130 and
// every later census listed it "glue only" while it ran 865 launcher entries
// in the 27B decode sample. Two INDEPENDENT oracles:
//   1. a double-precision CPU reference (rel 1e-4 / abs 1e-6: the kernel
//      reduces in f32 lanes and takes rsqrt from the special-function unit);
//   2. the shipped TWO-LAUNCH chain on the same sim -- ggml_rms_norm_f32, then
//      ggml_mul_f32 with the rank-1 weight -- BITWISE: the body's contract is
//      the chain's exact f32 roundings (rms_norm_scale_f32_gaudi2.c's header).
//
// The rows carry distinct magnitudes and w is per-channel, so a body that
// read another row's reduction, or w[0] for every channel, fails both.
//
// BITE HOOK (SIM_PLANT_REF=1): the pinned quantity is the PER-ROW norm scale.
// The reference is planted to apply row r+1's scale to row r (every case has
// rows >= 2 and the rows' scales are asserted distinct first, so the plant
// cannot be vacuous); the comparator must FAIL, naming the row.
// (The plan text says "vs rms_norm_f32 x scale_f32"; the shipped chain's
// second launch is the row-broadcast mul_f32 -- scale_f32 is the scalar {1}
// form -- so mul_f32 is the chain simulated here.)

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_MUL_F32;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_RMS_NORM_F32;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_RMS_NORM_SCALE_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

bool plant_ref() {
    const char * p = getenv("SIM_PLANT_REF");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0;
}

struct Norm {
    uint64_t           k, rows;
    float              eps;
    SimTensor          x, w, e;
    std::vector<double> row_scale;  // rsqrt(mean + eps) per row, in double
    std::vector<double> ref;        // the true reference, row-major {rows, k}

    Norm(uint64_t k_, uint64_t rows_, float eps_, uint32_t seed)
        : k(k_), rows(rows_), eps(eps_), x({k_, rows_}, tpc_lib_api::DATA_F32),
          w({k_}, tpc_lib_api::DATA_F32), e({1}, tpc_lib_api::DATA_F32) {
        e.f32()[0] = eps;
        // every row its own magnitude (the plant needs distinct row scales)
        for (uint64_t row = 0; row < rows; row++) {
            for (uint64_t i = 0; i < k; i++) {
                x.f32()[row * k + i] = simtest::lcg_f32(seed) * 3.0f * (float) (1 + row);
            }
        }
        // a per-channel weight in [0.25, 1.75]: not all-equal, so a body that
        // broadcast w[0] would move every channel
        for (uint64_t i = 0; i < k; i++) {
            w.f32()[i] = 1.0f + 0.75f * simtest::lcg_f32(seed);
        }
        row_scale.assign(rows, 0.0);
        ref.assign((size_t) rows * k, 0.0);
        for (uint64_t row = 0; row < rows; row++) {
            double sum = 0.0;
            for (uint64_t i = 0; i < k; i++) {
                const double v = x.f32()[row * k + i];
                sum += v * v;
            }
            row_scale[row] = 1.0 / std::sqrt(sum / (double) k + (double) eps);
            for (uint64_t i = 0; i < k; i++) {
                ref[(size_t) row * k + i] = (double) x.f32()[row * k + i] * row_scale[row] * (double) w.f32()[i];
            }
        }
    }

    std::vector<float> run_fused() {
        SimTensor o({k, rows}, tpc_lib_api::DATA_F32);
        SimHarness h;
        h.in_defs.inputTensorNr = 3;
        h.load_tensor(&h.in_defs.inputTensors[0], x);
        h.load_tensor(&h.in_defs.inputTensors[1], w);
        h.load_tensor(&h.in_defs.inputTensors[2], e);
        h.in_defs.outputTensorNr = 1;
        h.load_tensor(&h.in_defs.outputTensors[0], o);
        // EXPECT (not ASSERT): these helpers return a value
        EXPECT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_RMS_NORM_SCALE_F32), tpc_lib_api::GLUE_SUCCESS);
        std::vector<tpc_tests::TensorDesc2> d = { x.descriptor(), w.descriptor(), e.descriptor(),
                                                  o.descriptor() };
        h.run(d);
        return std::vector<float>(o.f32(), o.f32() + (size_t) k * rows);
    }

    // the shipped two-launch chain: rms_norm_f32, then mul_f32 by the rank-1 w
    std::vector<float> run_chain() {
        SimTensor nrm({k, rows}, tpc_lib_api::DATA_F32);
        {
            SimHarness h;
            h.in_defs.inputTensorNr = 2;
            h.load_tensor(&h.in_defs.inputTensors[0], x);
            h.load_tensor(&h.in_defs.inputTensors[1], e);
            h.in_defs.outputTensorNr = 1;
            h.load_tensor(&h.in_defs.outputTensors[0], nrm);
            EXPECT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_RMS_NORM_F32), tpc_lib_api::GLUE_SUCCESS);
            std::vector<tpc_tests::TensorDesc2> d = { x.descriptor(), e.descriptor(), nrm.descriptor() };
            h.run(d);
        }
        SimTensor o({k, rows}, tpc_lib_api::DATA_F32);
        SimHarness h;
        h.in_defs.inputTensorNr = 2;
        h.load_tensor(&h.in_defs.inputTensors[0], nrm);
        h.load_tensor(&h.in_defs.inputTensors[1], w);
        h.in_defs.outputTensorNr = 1;
        h.load_tensor(&h.in_defs.outputTensors[0], o);
        EXPECT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_MUL_F32), tpc_lib_api::GLUE_SUCCESS);
        std::vector<tpc_tests::TensorDesc2> d = { nrm.descriptor(), w.descriptor(), o.descriptor() };
        h.run(d);
        return std::vector<float>(o.f32(), o.f32() + (size_t) k * rows);
    }
};

void run_case(uint64_t k, uint64_t rows, float eps) {
    ASSERT_GE(rows, 2u) << "the plant needs two rows with distinct scales";
    Norm f(k, rows, eps, 0x524D5331u);
    const std::vector<float> fused = f.run_fused();
    const std::vector<float> chain = f.run_chain();

    // 2) the fused body IS the two-launch chain, bitwise
    ASSERT_EQ(memcmp(fused.data(), chain.data(), sizeof(float) * k * rows), 0)
        << "rms_norm_scale_f32 is not bitwise rms_norm_f32 -> mul_f32";

    // 1) the double reference (planted: row r+1's scale applied to row r)
    const bool plant = plant_ref();
    if (plant) {
        for (uint64_t row = 0; row + 1 < rows; row++) {
            ASSERT_GT(std::fabs(f.row_scale[row + 1] - f.row_scale[row]),
                      1e-3 * std::fabs(f.row_scale[row]))
                << "rows " << row << " and " << (row + 1) << " share a scale: the plant is vacuous";
        }
    }
    for (uint64_t row = 0; row < rows; row++) {
        const uint64_t scale_row = plant ? (row + 1) % rows : row;
        for (uint64_t i = 0; i < k; i++) {
            const double want = (double) f.x.f32()[row * k + i] * f.row_scale[scale_row] * (double) f.w.f32()[i];
            ASSERT_NEAR(fused[row * k + i], want, 1e-4 * std::fabs(want) + 1e-6)
                << "row " << row << " elem " << i << " (compared with row " << scale_row << "'s scale)";
        }
    }
}

}  // namespace

TEST(RmsNormScaleF32Gaudi2, K2048R3) { run_case(2048, 3, 1e-5f); }
// K not a 64 multiple: the sum ignores the padded lanes and the store its tail
TEST(RmsNormScaleF32Gaudi2, K257R3Tail) { run_case(257, 3, 1e-6f); }
// the 27B's norm width (5120 = 80 chunks), two rows
TEST(RmsNormScaleF32Gaudi2, K5120R2) { run_case(5120, 2, 1e-6f); }
// eps 0
TEST(RmsNormScaleF32Gaudi2, K96R2Eps0) { run_case(96, 2, 0.0f); }

// a zero row stays zero (0 * rsqrt(eps) * w is 0, not NaN) and an all-ones
// row is w * rsqrt(1 + eps)
TEST(RmsNormScaleF32Gaudi2, ZeroRow) {
    const uint64_t k = 64, rows = 2;
    Norm f(k, rows, 1e-6f, 0x524D5332u);
    for (uint64_t i = 0; i < k; i++) {
        f.x.f32()[i]     = 0.0f;  // row 0
        f.x.f32()[k + i] = 1.0f;  // row 1
    }
    const std::vector<float> out = f.run_fused();
    const double s = 1.0 / std::sqrt(1.0 + (double) f.eps);
    for (uint64_t i = 0; i < k; i++) {
        EXPECT_EQ(out[i], 0.0f) << "zero row elem " << i;
        EXPECT_NEAR(out[k + i], s * (double) f.w.f32()[i], 1e-4) << "ones row elem " << i;
    }
}
