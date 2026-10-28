// kernels/tests/mul_f32_test.cpp — sim golden-value test for mul_f32_gaudi2
// (D7).
//
// out = a * b, with b either the same shape (SWIGLU's `silu(gate) * up`) or
// rank-1 {K} broadcast over rows (the model-norm weight). K tails exercise the
// predicated store; the broadcast case is the one a naive flat kernel gets
// wrong (it would run past the K-long operand into the next row).

#include <cmath>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_MUL_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

void run_mul_case(uint64_t k, uint64_t rows, bool broadcast) {
    SimTensor a({k, rows}, tpc_lib_api::DATA_F32);
    SimTensor b = broadcast ? SimTensor({k}, tpc_lib_api::DATA_F32) : SimTensor({k, rows}, tpc_lib_api::DATA_F32);
    SimTensor o({k, rows}, tpc_lib_api::DATA_F32);

    uint32_t seed = 0x4D554C31u;
    for (uint64_t i = 0; i < k * rows; i++) {
        a.f32()[i] = simtest::lcg_f32(seed) * 2.0f;
    }
    const uint64_t nb = broadcast ? k : k * rows;
    for (uint64_t i = 0; i < nb; i++) {
        b.f32()[i] = simtest::lcg_f32(seed);
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], a);
    h.load_tensor(&h.in_defs.inputTensors[1], b);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_MUL_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { a.descriptor(), b.descriptor(), o.descriptor() };
    h.run(descs);

    for (uint64_t row = 0; row < rows; row++) {
        for (uint64_t i = 0; i < k; i++) {
            const float want = a.f32()[row * k + i] * b.f32()[broadcast ? i : row * k + i];
            ASSERT_FLOAT_EQ(o.f32()[row * k + i], want) << "row " << row << " elem " << i;
        }
    }
}

}  // namespace

TEST(MulF32Gaudi2, SameShape64x5)      { run_mul_case(64, 5, false); }
TEST(MulF32Gaudi2, SameShapeTail257x3) { run_mul_case(257, 3, false); }
TEST(MulF32Gaudi2, Broadcast64x5)      { run_mul_case(64, 5, true); }
// K is not a 64 multiple: the last chunk must not spill into the next row
TEST(MulF32Gaudi2, BroadcastTail257)   { run_mul_case(257, 3, true); }
TEST(MulF32Gaudi2, BroadcastSingleRow) { run_mul_case(96, 1, true); }
