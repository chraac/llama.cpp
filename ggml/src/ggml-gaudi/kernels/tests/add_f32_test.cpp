// kernels/tests/add_f32_test.cpp — sim golden-value test for add_f32_gaudi2.
//
// Reference: plain CPU c[i] = a[i] + b[i]; f32 add is exact, so the
// comparison is bitwise. Sizes cover vector-aligned (64) and tail cases.
// The tail cases do NOT rely on a tensor-unit pad clamp: h64 measured the
// card writing past its output (48 * 192 B) and the `% 64` predicate exists
// because of it, so the tail body's own partial store is what is checked
// here (h115/D16).

#include <limits>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_ADD_F32;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_ADD_F32_TAIL;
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

// h115/D16: the tail-predicated body. Same geometry as the dense one
// (index_space[0] = ceil(n/64) whole groups), but the last group is stored
// through v_f32_st_tnsr_partial, so the lanes past n are never written.
static void run_tail_case(uint64_t n, uint64_t alloc) {
    ASSERT_GE(alloc, n);
    SimHarness h;

    SimTensor a({n}, tpc_lib_api::DATA_F32);
    SimTensor b({n}, tpc_lib_api::DATA_F32);
    // the output allocation is larger than the op, so the lanes the store must
    // not touch hold a sentinel the check can see
    SimTensor o({alloc}, tpc_lib_api::DATA_F32);

    const float sentinel = -1.0f / 3.0f;
    for (uint64_t i = n; i < alloc; i++) {
        o.f32()[i] = sentinel;
    }

    uint32_t seed = 0x7A11F32u;
    for (uint64_t i = 0; i < n; i++) {
        a.f32()[i] = simtest::lcg_f32(seed);
        b.f32()[i] = simtest::lcg_f32(seed);
    }

    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], a);
    h.load_tensor(&h.in_defs.inputTensors[1], b);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_ADD_F32_TAIL), tpc_lib_api::GLUE_SUCCESS);

    // the glue validates equal dim0 extents; the output descriptor therefore
    // declares n even though its host allocation is `alloc`
    tpc_tests::TensorDesc2 od = o.descriptor();
    od.dimDescriptors[0].size = (uint32_t) n;
    std::vector<tpc_tests::TensorDesc2> descs = {a.descriptor(), b.descriptor(), od};
    h.run(descs);

    for (uint64_t i = 0; i < n; i++) {
        ASSERT_EQ(o.f32()[i], a.f32()[i] + b.f32()[i]) << "element " << i;
    }
    for (uint64_t i = n; i < alloc; i++) {
        // the tail store must stop at n; a full 64-lane store would land here
        ASSERT_EQ(o.f32()[i], sentinel) << "lane " << i << " past n=" << n << " was written";
    }
}

TEST(AddF32TailGaudi2, Tail48)   { run_tail_case(48, 64); }
TEST(AddF32TailGaudi2, Tail65)   { run_tail_case(65, 128); }
TEST(AddF32TailGaudi2, Tail129)  { run_tail_case(129, 192); }

// a multiple of 64 must take the dense full-vector path and stay exact
TEST(AddF32TailGaudi2, Aligned64) {
    SimHarness h;
    SimTensor a({64}, tpc_lib_api::DATA_F32);
    SimTensor b({64}, tpc_lib_api::DATA_F32);
    SimTensor o({64}, tpc_lib_api::DATA_F32);

    uint32_t seed = 0x00FF00FFu;
    for (uint64_t i = 0; i < 64; i++) {
        a.f32()[i] = simtest::lcg_f32(seed);
        b.f32()[i] = simtest::lcg_f32(seed);
    }

    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], a);
    h.load_tensor(&h.in_defs.inputTensors[1], b);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_ADD_F32_TAIL), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = {a.descriptor(), b.descriptor(), o.descriptor()};
    h.run(descs);

    for (uint64_t i = 0; i < 64; i++) {
        ASSERT_EQ(o.f32()[i], a.f32()[i] + b.f32()[i]) << "element " << i;
    }
}
