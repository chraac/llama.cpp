// kernels/tests/set_rows_f32_test.cpp — sim golden-value test for
// set_rows_f32_gaudi2 (P1b).
//
// Same contract as the f16 variant, no conversion: an f32 cache write must be
// bit-exact, and rows outside the index list must not move.

#include <cstring>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_SET_ROWS_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

void run_set_rows_case(uint64_t nc, uint64_t nr, uint64_t n_kv) {
    SimTensor src({nc, nr}, tpc_lib_api::DATA_F32);
    SimTensor idx({2 * nr}, tpc_lib_api::DATA_I32);
    SimTensor dst({nc, n_kv}, tpc_lib_api::DATA_F32);

    uint32_t seed = 0x53465233u;
    for (uint64_t i = 0; i < nc * nr; i++) {
        src.f32()[i] = 4.0f * simtest::lcg_f32(seed);
    }
    std::vector<int64_t> rows(nr);
    for (uint64_t t = 0; t < nr; t++) {
        rows[t] = (int64_t) ((t * 5 + 2) % n_kv);
        idx.i32()[2 * t]     = (int32_t) rows[t];
        idx.i32()[2 * t + 1] = 0;
    }
    const float sentinel = 1234.5f;
    for (uint64_t i = 0; i < nc * n_kv; i++) {
        dst.f32()[i] = sentinel;
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], src);
    h.load_tensor(&h.in_defs.inputTensors[1], idx);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], dst);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_SET_ROWS_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { src.descriptor(), idx.descriptor(), dst.descriptor() };
    h.run(descs);

    for (uint64_t t = 0; t < nr; t++) {
        for (uint64_t c = 0; c < nc; c++) {
            ASSERT_EQ(dst.f32()[rows[t] * nc + c], src.f32()[t * nc + c]) << "row " << rows[t] << " col " << c;
        }
    }
    for (uint64_t row = 0; row < n_kv; row++) {
        bool written = false;
        for (uint64_t t = 0; t < nr; t++) {
            written = written || (uint64_t) rows[t] == row;
        }
        if (written) {
            continue;
        }
        for (uint64_t c = 0; c < nc; c++) {
            ASSERT_EQ(dst.f32()[row * nc + c], sentinel) << "clobbered row " << row << " col " << c;
        }
    }
}

}  // namespace

TEST(SetRowsF32Gaudi2, Decode)     { run_set_rows_case(512, 1, 64); }
TEST(SetRowsF32Gaudi2, Prefill)    { run_set_rows_case(256, 16, 32); }
TEST(SetRowsF32Gaudi2, TailWidth)  { run_set_rows_case(192, 4, 16); }
