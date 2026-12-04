// kernels/tests/gemv_q4_0_bias_splp_test.cpp — h1260 executing-OUTPUT twin for
// gemv_q4_0_bias_splp_gaudi2, the shipped Q4_0 GEMV whose epilogue is the exact
// log1p softplus times a per-row scale (the delta-net gate GEMV, h1216 default
// ON):
//
//   y[row, c] = softplus_log1p(acc[row, c] + bias[row]) * scale[row]
//
// Oracles:
//   1. a CPU integer-dot reference over the SAME repacked Q4_0 plane (the
//      documented low->k0+j / high->k0+j+16 pairing) accumulating the block
//      scales in double, then the softplus epilogue -- a body that dropped the
//      bias, applied the scale before the softplus, or mis-indexed a row fails;
//   2. REGISTRATION: the body's OWN glue id (91) instantiates a non-empty blob
//      byte-distinct from the plain bias body gemv_q4_0_bias (h79).
//
// BITE HOOK (SIM_PLANT_REF=1): the reference feeds the softplus the NEXT row's
// bias (the documented "swap the softplus argument"); the biases alternate
// -6/+6 so the argument shift is 12 and every comparator FAILs. The blob arm's
// distinctness assertion is inverted so it also fails.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_BIAS;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_BIAS_SPLP;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;
using ggml::gaudi::simtest::sim_act_slack_bytes;

namespace {

bool plant_ref() {
    const char * p = getenv("SIM_PLANT_REF");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0;
}

uint16_t f16_bits_for_value(uint32_t i) {
    switch (i % 3) {
        case 0: return 0x3800;  // 0.5
        case 1: return 0x3C00;  // 1.0
        default: return 0x3E00; // 1.5
    }
}
float f16_value(uint32_t i) {
    switch (i % 3) {
        case 0: return 0.5f;
        case 1: return 1.0f;
        default: return 1.5f;
    }
}

// the body's documented log1p softplus, in double
double softplus_log1p(double x) {
    const double t = std::exp(-std::fabs(x));
    return std::max(x, 0.0) + std::log1p(t);
}

struct Q4 {
    uint64_t k, n, nc, nb, n_pad;
    SimTensor xq_t, xd_t, wq_t, wd_t, bias_t, scale_t, o_t;
    std::vector<int> qw;

    Q4(uint64_t k_, uint64_t n_, uint64_t nc_)
        : k(k_), n(n_), nc(nc_), nb(k_ / 32), n_pad((n_ + 255) / 256 * 256),
          xq_t({k_, nc_}, tpc_lib_api::DATA_I8, sim_act_slack_bytes()),
          xd_t({nb, nc_}, tpc_lib_api::DATA_F32), wq_t({(k_ / 2) * n_pad}, tpc_lib_api::DATA_I8),
          wd_t({n_pad, nb}, tpc_lib_api::DATA_F16), bias_t({n_}, tpc_lib_api::DATA_F32),
          scale_t({n_}, tpc_lib_api::DATA_F32), o_t({n_, nc_}, tpc_lib_api::DATA_F32) {
        for (uint64_t c = 0; c < nc; c++) {
            for (uint64_t kk = 0; kk < k; kk++) {
                xq_t.i8()[c * k + kk] = (int8_t) (((kk * 7 + 11 + c * 5) % 7) - 3);  // small, exact
            }
            for (uint64_t b = 0; b < nb; b++) {
                xd_t.f32()[c * nb + b] = f16_value(b + c + 1);
            }
        }
        qw.assign((size_t) k * n, 0);
        for (uint64_t row = 0; row < n; row++) {
            for (uint64_t kk = 0; kk < k; kk++) {
                qw[(size_t) row * k + kk] = (int) (((row * 3 + kk * 5) % 7) - 3);    // [-3,3]
            }
        }
        for (uint64_t row = 0; row < n; row++) {
            const uint64_t blk = row / 256;
            const uint64_t loc = row % 256;
            const uint64_t pos = 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
            for (uint64_t b = 0; b < nb; b++) {
                wd_t.bf16()[b * n_pad + row] = f16_bits_for_value(row + b);
                for (uint64_t j = 0; j < 16; j++) {
                    const int qlo = qw[(size_t) row * k + b * 32 + j];
                    const int qhi = qw[(size_t) row * k + b * 32 + j + 16];
                    const uint8_t byte = (uint8_t) (((qhi + 8) << 4) | (qlo + 8));
                    wq_t.i8()[(size_t) (b * 16 + j) * n_pad + blk * 256 + pos] = (int8_t) byte;
                }
            }
        }
        // bias alternates -6/+6 so the planted swap shifts the softplus argument
        // by 12; scale stays positive and row-varying.
        for (uint64_t row = 0; row < n; row++) {
            bias_t.f32()[row] = (row & 1) ? 6.0f : -6.0f;
            scale_t.f32()[row] = 0.5f + (float) (row % 3) * 0.25f;
        }
    }

    std::vector<float> run(uint32_t id) {
        std::fill(o_t.f32(), o_t.f32() + (size_t) n * nc, -777.0f);
        SimHarness h;
        h.in_defs.inputTensorNr = 6;
        h.load_tensor(&h.in_defs.inputTensors[0], xq_t);
        h.load_tensor(&h.in_defs.inputTensors[1], xd_t);
        h.load_tensor(&h.in_defs.inputTensors[2], wq_t);
        h.load_tensor(&h.in_defs.inputTensors[3], wd_t);
        h.load_tensor(&h.in_defs.inputTensors[4], bias_t);
        h.load_tensor(&h.in_defs.inputTensors[5], scale_t);
        h.in_defs.outputTensorNr = 1;
        h.load_tensor(&h.in_defs.outputTensors[0], o_t);
        EXPECT_EQ(h.instantiate(id), tpc_lib_api::GLUE_SUCCESS) << "instantiate id " << id;
        std::vector<tpc_tests::TensorDesc2> d = { xq_t.descriptor(), xd_t.descriptor(), wq_t.descriptor(),
                                                  wd_t.descriptor(), bias_t.descriptor(), scale_t.descriptor(),
                                                  o_t.descriptor() };
        h.run(d);
        return std::vector<float>(o_t.f32(), o_t.f32() + (size_t) n * nc);
    }

    // the CPU acc (double) for one (column, row). Non-const: SimTensor's
    // element accessors are non-const (h1245's chain_ref note).
    double acc(uint64_t c, uint64_t row) {
        double a = 0.0;
        for (uint64_t b = 0; b < nb; b++) {
            int32_t isum = 0;
            for (uint64_t kk = 0; kk < 32; kk++) {
                isum += qw[(size_t) row * k + b * 32 + kk] * (int) xq_t.i8()[(size_t) c * k + b * 32 + kk];
            }
            a += (double) isum * (double) f16_value(row + b) * (double) xd_t.f32()[c * nb + b];
        }
        return a;
    }
};

void run_splp_case(uint64_t k, uint64_t n, uint64_t nc = 1) {
    ASSERT_EQ(k % 32, 0u);
    Q4 f(k, n, nc);
    const std::vector<float> got = f.run(GGML_GAUDI2_KERNEL_GEMV_Q4_0_BIAS_SPLP);
    const bool plant = plant_ref();
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t row = 0; row < n; row++) {
            ASSERT_NE(got[c * n + row], -777.0f) << "output column " << c << " row " << row << " unwritten";
            const uint64_t b_row = plant ? ((row + 1) % n) : row;
            const double   x     = f.acc(c, row) + (double) f.bias_t.f32()[b_row];
            const double   want  = softplus_log1p(x) * (double) f.scale_t.f32()[row];
            EXPECT_NEAR((double) got[c * n + row], want, 1e-4 * std::fabs(want) + 1e-2)
                << "column " << c << " row " << row;
        }
    }
}

std::vector<unsigned char> blob_of(uint32_t id) {
    SimHarness h;
    SimTensor xq({64, 1}, tpc_lib_api::DATA_I8);
    SimTensor xd({2, 1}, tpc_lib_api::DATA_F32);
    SimTensor wq({(64 / 2) * 256}, tpc_lib_api::DATA_I8);
    SimTensor wd({256, 2}, tpc_lib_api::DATA_F16);
    SimTensor bias({64}, tpc_lib_api::DATA_F32);
    SimTensor scale({64}, tpc_lib_api::DATA_F32);
    SimTensor o({64, 1}, tpc_lib_api::DATA_F32);
    h.in_defs.inputTensorNr = (id == GGML_GAUDI2_KERNEL_GEMV_Q4_0_BIAS_SPLP) ? 6 : 5;
    h.load_tensor(&h.in_defs.inputTensors[0], xq);
    h.load_tensor(&h.in_defs.inputTensors[1], xd);
    h.load_tensor(&h.in_defs.inputTensors[2], wq);
    h.load_tensor(&h.in_defs.inputTensors[3], wd);
    h.load_tensor(&h.in_defs.inputTensors[4], bias);
    if (id == GGML_GAUDI2_KERNEL_GEMV_Q4_0_BIAS_SPLP) {
        h.load_tensor(&h.in_defs.inputTensors[5], scale);
    }
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);
    EXPECT_EQ(h.instantiate(id), tpc_lib_api::GLUE_SUCCESS) << "instantiate id " << id;
    const unsigned char * base = (const unsigned char *) h.out_defs.kernel.kernelElf;
    return std::vector<unsigned char>(base, base + h.out_defs.kernel.elfSize);
}

}  // namespace

TEST(GemvQ4_0BiasSplpGaudi2, K32N256) { run_splp_case(32, 256); }
TEST(GemvQ4_0BiasSplpGaudi2, K64N300Tail) { run_splp_case(64, 300); }
TEST(GemvQ4_0BiasSplpGaudi2, K64N300T3) { run_splp_case(64, 300, 3); }

TEST(GemvQ4_0BiasSplpGaudi2, BlobDistinctFromBias) {
    const std::vector<unsigned char> a   = blob_of(GGML_GAUDI2_KERNEL_GEMV_Q4_0_BIAS_SPLP);
    const std::vector<unsigned char> ref = blob_of(GGML_GAUDI2_KERNEL_GEMV_Q4_0_BIAS);
    ASSERT_FALSE(a.empty()) << "empty splp blob (a refused instantiate)";
    ASSERT_FALSE(ref.empty()) << "empty bias reference blob";
    ASSERT_GT(a.size(), 64u);
    if (plant_ref()) {
        EXPECT_TRUE(a == ref) << "PLANT: the splp and bias blobs should be identical";
    } else {
        EXPECT_FALSE(a == ref) << "the splp blob is the plain bias body's (h79)";
    }
}
