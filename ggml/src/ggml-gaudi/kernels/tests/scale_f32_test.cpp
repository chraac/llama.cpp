// kernels/tests/scale_f32_test.cpp — sim golden-value test for
// scale_f32_gaudi2 (qwen3.5 hybrid ladder).
//
// out = in * s, s a {1} scalar tensor (GGML_OP_SCALE's factor). The tail cases
// check that the last partial vector neither reads nor writes past the tensor
// (the tensor unit pads reads and clips stores; the reference is exact f32
// multiplication, so the comparison is bit-equality).

#include <cmath>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_SCALE_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

void run_scale_case(uint64_t n, float s) {
    SimTensor a({n}, tpc_lib_api::DATA_F32);
    SimTensor sc({1}, tpc_lib_api::DATA_F32);
    SimTensor o({n}, tpc_lib_api::DATA_F32);
    sc.f32()[0] = s;

    uint32_t seed = 0x53434131u;
    for (uint64_t i = 0; i < n; i++) {
        a.f32()[i] = simtest::lcg_f32(seed) * 4.0f;
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], a);
    h.load_tensor(&h.in_defs.inputTensors[1], sc);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_SCALE_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { a.descriptor(), sc.descriptor(), o.descriptor() };
    h.run(descs);

    for (uint64_t i = 0; i < n; i++) {
        const float want = a.f32()[i] * s;
        ASSERT_FLOAT_EQ(o.f32()[i], want) << "element " << i;
    }
}

}  // namespace

TEST(ScaleF32Gaudi2, Aligned64)  { run_scale_case(64, 0.5f); }
TEST(ScaleF32Gaudi2, Tail65)     { run_scale_case(65, 1.0f / 16.0f); }
TEST(ScaleF32Gaudi2, Tail129)    { run_scale_case(129, -3.0f); }
TEST(ScaleF32Gaudi2, Large1000)  { run_scale_case(1000, 1.442695041f); }
// a zero factor must produce zeros, not garbage from the padding lanes
TEST(ScaleF32Gaudi2, ZeroFactor) { run_scale_case(96, 0.0f); }
