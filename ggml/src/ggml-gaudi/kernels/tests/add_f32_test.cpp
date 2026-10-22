// kernels/tests/add_f32_test.cpp — sim golden-value test for add_f32_gaudi2.
//
// Reference: plain CPU c[i] = a[i] + b[i]; f32 add is exact, so the
// comparison is bitwise. Sizes cover vector-aligned (64) and tail cases —
// the tail instance's OOB lanes rely on the tensor unit's pad clamp.

#include <limits>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_ADD_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

void run_add_case(uint64_t n) {
    SimHarness h;

    SimTensor a({n}, tpc_lib_api::DATA_F32);
    SimTensor b({n}, tpc_lib_api::DATA_F32);
    SimTensor o({n}, tpc_lib_api::DATA_F32);

    uint32_t seed = 0xA0D0F32u;  // fixed — reproducible runs
    for (uint64_t i = 0; i < n; i++) {
        a.f32()[i] = simtest::lcg_f32(seed);
        b.f32()[i] = simtest::lcg_f32(seed);
    }

    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], a);
    h.load_tensor(&h.in_defs.inputTensors[1], b);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_ADD_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = {a.descriptor(), b.descriptor(), o.descriptor()};
    h.run(descs);

    for (uint64_t i = 0; i < n; i++) {
        ASSERT_EQ(o.f32()[i], a.f32()[i] + b.f32()[i]) << "element " << i;
    }
}

}  // namespace

TEST(AddF32Gaudi2, Aligned64)      { run_add_case(64); }
TEST(AddF32Gaudi2, Tail65)         { run_add_case(65); }
TEST(AddF32Gaudi2, Tail129)        { run_add_case(129); }
TEST(AddF32Gaudi2, Large1000)      { run_add_case(1000); }
TEST(AddF32Gaudi2, EdgeValues) {
    // hand-picked edge blocks (design-notes §9.4): zeros, max-magnitude,
    // alternating signs, inf/nan propagation
    SimHarness h;

    SimTensor a({8}, tpc_lib_api::DATA_F32);
    SimTensor b({8}, tpc_lib_api::DATA_F32);
    SimTensor o({8}, tpc_lib_api::DATA_F32);

    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float av[8] = {0.0f, 0.0f, 3.4e38f, -3.4e38f, 1.0f, -1.0f, 1.0f, inf};
    const float bv[8] = {0.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, inf, -inf};
    memcpy(a.f32(), av, sizeof(av));
    memcpy(b.f32(), bv, sizeof(bv));

    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], a);
    h.load_tensor(&h.in_defs.inputTensors[1], b);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_ADD_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = {a.descriptor(), b.descriptor(), o.descriptor()};
    h.run(descs);

    for (int i = 0; i < 6; i++) {
        ASSERT_EQ(o.f32()[i], av[i] + bv[i]) << "element " << i;
    }
    EXPECT_EQ(o.f32()[6], inf);        // 1 + inf = inf
    EXPECT_TRUE(std::isnan(o.f32()[7]));  // inf + -inf = NaN
}
