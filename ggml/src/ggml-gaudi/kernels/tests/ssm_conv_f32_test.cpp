// kernels/tests/ssm_conv_f32_test.cpp — sim golden-value test for
// ssm_conv_f32_gaudi2 (h54).
//
// The kernel vectorizes over channels by declaring the operands as transposed
// views (conv_x {DH, NCS, NS} strides {NCS, 1, NCS*DH}, weight {DH, DC}
// strides {DC, 1}), so the harness descriptors must carry those strides too.
// The reference is the CPU loop exactly: ascending taps, float accumulator
// (ggml-cpu/ops.cpp's ssm_conv). d_conv is generic — 3/4/7/9 are all covered,
// plus a channel count that is not a 64-lane multiple (partial store) and the
// n_t == 1 decode shape.

#include <cmath>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_SSM_CONV_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

void run_ssm_conv_case(uint64_t dc, uint64_t dh, uint64_t nt, uint64_t ns) {
    const uint64_t ncs = dc - 1 + nt;

    // buffers use the ggml layouts; the descriptors below are the transposed
    // channel-lane views the dispatch builds
    SimTensor x({dh, ncs, ns}, tpc_lib_api::DATA_F32);  // real layout {NCS, DH, NS}
    SimTensor w({dh, dc}, tpc_lib_api::DATA_F32);       // real layout {DC, DH}
    SimTensor out({dh, nt, ns}, tpc_lib_api::DATA_F32);

    auto x_at = [&](uint64_t k, uint64_t ch, uint64_t s) -> size_t {
        return (size_t) k + (size_t) ch * ncs + (size_t) s * ncs * dh;
    };
    auto w_at = [&](uint64_t k, uint64_t ch) -> size_t {
        return (size_t) k + (size_t) ch * dc;
    };
    auto o_at = [&](uint64_t ch, uint64_t t, uint64_t s) -> size_t {
        return (size_t) ch + (size_t) t * dh + (size_t) s * dh * nt;
    };

    uint32_t seed = 0x53534D43u;  // "SSMC"
    for (uint64_t s = 0; s < ns; s++) {
        for (uint64_t ch = 0; ch < dh; ch++) {
            for (uint64_t k = 0; k < ncs; k++) {
                x.f32()[x_at(k, ch, s)] = 8.0f * simtest::lcg_f32(seed);
            }
            for (uint64_t k = 0; k < dc; k++) {
                w.f32()[w_at(k, ch)] = simtest::lcg_f32(seed);
            }
        }
    }
    for (auto & v : out.data) {
        v = 0;
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], w);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], out);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_SSM_CONV_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { x.descriptor(), w.descriptor(), out.descriptor() };
    // conv_x viewed as {DH, NCS, NS} with element strides {NCS, 1, NCS*DH}
    descs[0].dimDescriptors[0].stride = (uint32_t) ncs;
    descs[0].dimDescriptors[1].stride = 1;
    // weight viewed as {DH, DC} with element strides {DC, 1}
    descs[1].dimDescriptors[0].stride = (uint32_t) dc;
    descs[1].dimDescriptors[1].stride = 1;
    h.run(descs);

    for (uint64_t s = 0; s < ns; s++) {
        for (uint64_t t = 0; t < nt; t++) {
            for (uint64_t ch = 0; ch < dh; ch++) {
                float sumf = 0.0f;  // the CPU reference's float accumulator
                for (uint64_t k = 0; k < dc; k++) {
                    sumf += x.f32()[x_at(k + t, ch, s)] * w.f32()[w_at(k, ch)];
                }
                const double got = out.f32()[o_at(ch, t, s)];
                ASSERT_NEAR(got, sumf, 1e-4 * std::fabs((double) sumf) + 1e-5)
                    << "s " << s << " t " << t << " ch " << ch;
            }
        }
    }
}

}  // namespace

// model decode shape: d_conv 4, one token, one sequence, 10240 channels is too
// big for the sim — the lane/tap structure is what matters
TEST(SsmConvF32Gaudi2, Taps4Decode) { run_ssm_conv_case(4, 128, 1, 1); }
// the other d_conv values the op gate registers (3 / 7 / 9)
TEST(SsmConvF32Gaudi2, Taps3Decode) { run_ssm_conv_case(3, 64, 1, 1); }
TEST(SsmConvF32Gaudi2, Taps7Prefill) { run_ssm_conv_case(7, 64, 5, 1); }
TEST(SsmConvF32Gaudi2, Taps9Prefill) { run_ssm_conv_case(9, 128, 4, 1); }
// channel count past dims[0]: the last 64-lane block stores partially
TEST(SsmConvF32Gaudi2, TailChannels) { run_ssm_conv_case(4, 100, 2, 1); }
// multiple sequences (index-space dim2 steps)
TEST(SsmConvF32Gaudi2, MultiSeq) { run_ssm_conv_case(5, 64, 3, 3); }
