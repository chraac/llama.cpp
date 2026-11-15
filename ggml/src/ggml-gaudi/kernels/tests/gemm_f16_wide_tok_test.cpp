// kernels/tests/gemm_f16_wide_tok_test.cpp - h133 sim golden-value test for
// gemm_f16_wide_tok_gaudi2 (the f16 token-tile prefill GEMM).
//
//   activation {K, nc} f16, weight {N, K} f16 N-fastest (the host repack
//   layout: dim0 = the 128-lane row axis), output {N, nc} f32.
//
// The reference reads both operands back from their f16 bit patterns and
// accumulates in double; the kernel accumulates f32 per lane over K, so the
// tolerance is the f32 accumulation error, not a conversion loss (the inputs
// are exact f16 values by construction).
//
// Cases cover: one row block / one column tile, several of each, an odd K
// (the k loop is unbounded on K), and a column-varying fixture (identical
// columns would hide a column-offset bug).

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMM_F16_WIDE_TOK;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;
using ggml::gaudi::simtest::sim_act_slack_bytes;

namespace {

// The 16-bit LD_TNSR "unpack" order (measured by the LaneMap case): within each
// 128-row block, low lane j reads element 2j and high lane j reads 2j+1. The
// host repack writes logical row j at element 2j and row 64+j at element 2j+1,
// so the kernel's two 64-lane stores land on contiguous output rows. Stage the
// fixture through the same permutation.
uint64_t elem_of_row(uint64_t row) {
    const uint64_t rb = (row / 128) * 128;
    const uint64_t j  = row % 128;
    return (j < 64) ? (rb + 2 * j) : (rb + 2 * (j - 64) + 1);
}

void run_gemm_case(uint64_t k, uint64_t n, uint64_t nc) {
    SimHarness h;

    SimTensor x({k, nc}, tpc_lib_api::DATA_F16, sim_act_slack_bytes());
    SimTensor w({n, k}, tpc_lib_api::DATA_F16);  // N-fastest, dim0 = rows
    SimTensor o({n, nc}, tpc_lib_api::DATA_F32);

    uint32_t seed = 0xF16A11C5u;
    std::vector<double> xv(k * nc);
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t kk = 0; kk < k; kk++) {
            // 0.5 * an LCG value is exactly representable in f16's mantissa
            const float v = 0.5f * simtest::lcg_f32(seed);
            x.f16()[c * k + kk] = simtest::f32_to_f16_bits(v);
            xv[c * k + kk]      = (double) simtest::f16_bits_to_f32(x.f16()[c * k + kk]);
        }
    }

    std::vector<double> wv((size_t) n * k);
    for (uint64_t row = 0; row < n; row++) {
        for (uint64_t kk = 0; kk < k; kk++) {
            const float v = 0.5f * simtest::lcg_f32(seed) + (float) ((row + kk) % 7) * 0.125f;
            // SimTensor is FCD-first: element (row, kk) lives at row + kk*n
            w.f16()[(size_t) elem_of_row(row) + (size_t) kk * n] = simtest::f32_to_f16_bits(v);
            wv[(size_t) row + (size_t) kk * n]                  =
                (double) simtest::f16_bits_to_f32(w.f16()[(size_t) elem_of_row(row) + (size_t) kk * n]);
        }
    }

    std::vector<double> ref((size_t) n * nc);
    for (uint64_t row = 0; row < n; row++) {
        for (uint64_t c = 0; c < nc; c++) {
            double acc = 0.0;
            for (uint64_t kk = 0; kk < k; kk++) {
                acc += wv[(size_t) row + (size_t) kk * n] * xv[c * k + kk];
            }
            ref[(size_t) row + (size_t) c * n] = acc;
        }
    }

    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], w);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GEMM_F16_WIDE_TOK), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = {x.descriptor(), w.descriptor(), o.descriptor()};
    h.run(descs);

    for (uint64_t row = 0; row < n; row++) {
        for (uint64_t c = 0; c < nc; c++) {
            const double got = o.f32()[(size_t) row + (size_t) c * n];
            ASSERT_NEAR(got, ref[(size_t) row + (size_t) c * n],
                        1e-3 * std::fabs(ref[(size_t) row + (size_t) c * n]) + 1e-4)
                << "row " << row << " col " << c;
        }
    }
}

}  // namespace

// one row block, one column tile
TEST(GemmF16WideTokGaudi2, K64N128C8) { run_gemm_case(64, 128, 8); }
// two row blocks, two column tiles
TEST(GemmF16WideTokGaudi2, K96N256C16) { run_gemm_case(96, 256, 16); }
// three row blocks, one column tile
TEST(GemmF16WideTokGaudi2, K128N384C8) { run_gemm_case(128, 384, 8); }
// an odd K (the loop is not block-quantized) and three column tiles
TEST(GemmF16WideTokGaudi2, K257N128C24) { run_gemm_case(257, 128, 24); }

// exact powers of two: f16 conversion is lossless and f32 accumulation over
// 64 terms of 0.5 is exact -> a bitwise expectation, not a tolerance
TEST(GemmF16WideTokGaudi2, ExactWeights) {
    SimHarness h;

    const uint64_t k = 64, n = 128, nc = 8;
    SimTensor x({k, nc}, tpc_lib_api::DATA_F16, sim_act_slack_bytes());
    SimTensor w({n, k}, tpc_lib_api::DATA_F16);
    SimTensor o({n, nc}, tpc_lib_api::DATA_F32);

    for (uint64_t i = 0; i < k * nc; i++) {
        x.f16()[i] = simtest::f32_to_f16_bits(1.0f);
    }
    for (uint64_t row = 0; row < n; row++) {
        const float v = (row % 2 == 0) ? 0.5f : -2.0f;
        for (uint64_t kk = 0; kk < k; kk++) {
            w.f16()[(size_t) elem_of_row(row) + (size_t) kk * n] = simtest::f32_to_f16_bits(v);
        }
    }

    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], w);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GEMM_F16_WIDE_TOK), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = {x.descriptor(), w.descriptor(), o.descriptor()};
    h.run(descs);

    for (uint64_t row = 0; row < n; row++) {
        const float want = (row % 2 == 0) ? 32.0f : -128.0f;  // 64 * 1.0 * v
        for (uint64_t c = 0; c < nc; c++) {
            EXPECT_EQ(o.f32()[(size_t) row + (size_t) c * n], want) << "row " << row << " col " << c;
        }
    }
}

// Lane-map diagnostic: x = 1, w(row, kk) = row. out(row, c) = K * row, so the
// printed vector is the weight load's lane -> row map (any permutation shows).
TEST(GemmF16WideTokGaudi2, LaneMap) {
    SimHarness h;
    const uint64_t k = 64, n = 128, nc = 8;
    SimTensor x({k, nc}, tpc_lib_api::DATA_F16, sim_act_slack_bytes());
    SimTensor w({n, k}, tpc_lib_api::DATA_F16);
    SimTensor o({n, nc}, tpc_lib_api::DATA_F32);

    for (uint64_t i = 0; i < k * nc; i++) {
        x.f16()[i] = simtest::f32_to_f16_bits(1.0f);
    }
    for (uint64_t row = 0; row < n; row++) {
        for (uint64_t kk = 0; kk < k; kk++) {
            w.f16()[(size_t) elem_of_row(row) + (size_t) kk * n] = simtest::f32_to_f16_bits((float) row);
        }
    }

    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], w);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);
    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GEMM_F16_WIDE_TOK), tpc_lib_api::GLUE_SUCCESS);
    std::vector<tpc_tests::TensorDesc2> descs = {x.descriptor(), w.descriptor(), o.descriptor()};
    h.run(descs);

    printf("[h133] lane map lo:");
    for (uint64_t r = 0; r < 8; r++) printf(" %g", (double) (o.f32()[r] / 64.0f));
    printf("\n[h133] lane map hi:");
    for (uint64_t r = 64; r < 72; r++) printf(" %g", (double) (o.f32()[r] / 64.0f));
    printf("\n[h133] col1 lo:");
    for (uint64_t r = 0; r < 8; r++) printf(" %g", (double) (o.f32()[r + n] / 64.0f));
    printf("\n");
}
