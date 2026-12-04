// kernels/tests/ssm_conv_f32_test.cpp — h1260 executing-OUTPUT twin for
// ssm_conv_f32_gaudi2, the shipped depthwise 1-D SSM conv (GGML_OP_SSM_CONV,
// d_conv == 4) the delta tower runs at decode:
//
//   sx  {d_conv-1+n_t, d_inner, n_s} f32   (the conv-state | qkv concat)
//   w   {d_conv, d_inner}            f32   (the depthwise conv weight)
//   dst {d_inner, n_t, n_s}          f32
//   dst[c, t, s] = sum_{k=0..3} sx[t + k, c, s] * w[k, c]
//
// Oracles:
//   1. a CPU convolution over the same f32 buffers (independent of the body's
//      16x16 register transpose and shuffle gather) -> a body that dropped a
//      tap, transposed the wrong axis, or skipped a channel block fails;
//   2. a non-vacuity check: every destination element must have been written
//      (a -777 sentinel), and the body's OWN glue id (92) instantiates a
//      non-empty blob > 64 B (a refused instantiate fails loudly).
//
// BITE HOOK (SIM_PLANT_REF=1): the reference reverses the tap order
// (sx[t + 3 - k]) while the values vary with time, so every comparator FAILs.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_SSM_CONV_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

bool plant_ref() {
    const char * p = getenv("SIM_PLANT_REF");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0;
}

void run_ssm_case(uint64_t d_inner, uint64_t n_t, uint64_t n_s) {
    const uint64_t ncs = n_t + 3;  // d_conv - 1 + n_t
    SimTensor sx_t({ncs, d_inner, n_s}, tpc_lib_api::DATA_F32);
    SimTensor w_t({4, d_inner}, tpc_lib_api::DATA_F32);
    SimTensor o_t({d_inner, n_t, n_s}, tpc_lib_api::DATA_F32);

    for (uint64_t i = 0; i < ncs * d_inner * n_s; i++) {
        sx_t.f32()[i] = (float) ((int) ((i * 7 + 3) % 13) - 6) * 0.25f;
    }
    for (uint64_t i = 0; i < 4 * d_inner; i++) {
        w_t.f32()[i] = (float) ((int) ((i * 5 + 1) % 9) - 4) * 0.5f;
    }
    std::fill(o_t.f32(), o_t.f32() + d_inner * n_t * n_s, -777.0f);

    SimHarness h;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], sx_t);
    h.load_tensor(&h.in_defs.inputTensors[1], w_t);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o_t);
    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_SSM_CONV_F32), tpc_lib_api::GLUE_SUCCESS);
    std::vector<tpc_tests::TensorDesc2> d = { sx_t.descriptor(), w_t.descriptor(), o_t.descriptor() };
    h.run(d);

    const bool plant = plant_ref();
    for (uint64_t s = 0; s < n_s; s++) {
        for (uint64_t c = 0; c < d_inner; c++) {
            for (uint64_t t = 0; t < n_t; t++) {
                double want = 0.0;
                for (uint64_t k = 0; k < 4; k++) {
                    const uint64_t tap = plant ? (3 - k) : k;
                    want += (double) sx_t.f32()[(t + tap) + c * ncs + s * ncs * d_inner] *
                            (double) w_t.f32()[k + c * 4];
                }
                const float got = o_t.f32()[c + t * d_inner + s * d_inner * n_t];
                ASSERT_NE(got, -777.0f) << "dst channel " << c << " time " << t << " seq " << s << " unwritten";
                EXPECT_NEAR((double) got, want, 1e-6 * std::fabs(want) + 1e-5)
                    << "channel " << c << " time " << t << " seq " << s;
            }
        }
    }
}

}  // namespace

TEST(SsmConvF32Gaudi2, C16T4S1) { run_ssm_case(16, 4, 1); }
TEST(SsmConvF32Gaudi2, C16T8S2) { run_ssm_case(16, 8, 2); }
TEST(SsmConvF32Gaudi2, C12T6S1Tail) { run_ssm_case(12, 6, 1); }

TEST(SsmConvF32Gaudi2, BlobNonEmpty) {
    SimHarness h;
    SimTensor sx({7, 16, 1}, tpc_lib_api::DATA_F32);
    SimTensor w({4, 16}, tpc_lib_api::DATA_F32);
    SimTensor o({16, 4, 1}, tpc_lib_api::DATA_F32);
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], sx);
    h.load_tensor(&h.in_defs.inputTensors[1], w);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);
    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_SSM_CONV_F32), tpc_lib_api::GLUE_SUCCESS);
    ASSERT_GT(h.out_defs.kernel.elfSize, 64u) << "implausibly small embedded ELF (a refused instantiate)";
}
