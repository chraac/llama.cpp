// kernels/tests/copy_f32_test.cpp — sim golden-value test for copy_f32_gaudi2.
//
// The copy must reproduce the source exactly, including a tail block that is
// not a 64-lane multiple, and must not write past the output.

#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_COPY_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

void run_copy_case(uint64_t n) {
    SimTensor in({n}, tpc_lib_api::DATA_F32);
    SimTensor out({n + 64}, tpc_lib_api::DATA_F32);  // slack proves no over-write

    uint32_t seed = 0x434F5059u;
    for (uint64_t i = 0; i < n; i++) {
        in.f32()[i] = 8.0f * simtest::lcg_f32(seed);
    }
    for (auto & v : out.data) {
        v = 0;
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 1;
    h.load_tensor(&h.in_defs.inputTensors[0], in);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], out);
    // the kernel stores {n}: keep the slack out of the declared output extent
    h.in_defs.outputTensors[0].geometry.maxSizes[0] = n;

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_COPY_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { in.descriptor(), out.descriptor() };
    descs[1].dimDescriptors[0].size = (uint32_t) n;
    h.run(descs);

    for (uint64_t i = 0; i < n; i++) {
        ASSERT_EQ(out.f32()[i], in.f32()[i]) << "elem " << i;
    }
    for (uint64_t i = n; i < n + 64; i++) {
        ASSERT_EQ(out.f32()[i], 0.0f) << "slack elem " << i;
    }
}

}  // namespace

TEST(CopyF32Gaudi2, SingleBlock64) { run_copy_case(64); }
TEST(CopyF32Gaudi2, Wide256) { run_copy_case(256); }
// not a 64-lane multiple: the last block stores partially
TEST(CopyF32Gaudi2, Tail100) { run_copy_case(100); }
TEST(CopyF32Gaudi2, OneElement) { run_copy_case(1); }
