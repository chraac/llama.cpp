// kernels/tests/get_rows_f32_test.cpp — sim golden-value test for
// get_rows_f32_gaudi2 (h20).
//
// The gather must reproduce whole table rows exactly, pick the row the index
// names (including duplicates and the last row), and leave the rest of the
// output untouched. Widths cover a single 64-lane block, a whole multiple, and
// a tail block that is neither.

#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GET_ROWS_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

void run_get_rows_case(uint64_t nc, uint64_t nr, uint64_t n_rows) {
    SimTensor table({nc, n_rows}, tpc_lib_api::DATA_F32);
    SimTensor idx({nr}, tpc_lib_api::DATA_I32);
    SimTensor dst({nc, nr + 3}, tpc_lib_api::DATA_F32);  // slack rows prove no over-write

    uint32_t seed = 0x47523031u;
    for (uint64_t i = 0; i < nc * n_rows; i++) {
        table.f32()[i] = 8.0f * simtest::lcg_f32(seed);
    }

    std::vector<uint32_t> rows(nr);
    for (uint64_t t = 0; t < nr; t++) {
        // includes a duplicate and the last table row
        rows[t] = (uint32_t) ((t * 7 + 1) % n_rows);
        idx.i32()[t] = (int32_t) rows[t];
    }
    if (nr > 1) {
        rows[nr - 1] = (uint32_t) n_rows - 1;
        idx.i32()[nr - 1] = (int32_t) rows[nr - 1];
    }

    const float sentinel = -777.0f;
    for (size_t i = 0; i < dst.data.size() / sizeof(float); i++) {
        dst.f32()[i] = sentinel;
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], table);
    h.load_tensor(&h.in_defs.inputTensors[1], idx);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], dst);
    // the kernel stores {nc, nr}: declare that view (the buffer is the larger
    // allocation, so a stray write past the last row lands on the slack above)
    h.in_defs.outputTensors[0].geometry.maxSizes[1] = nr;

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GET_ROWS_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { table.descriptor(), idx.descriptor(), dst.descriptor() };
    descs[2].dimDescriptors[1].size = (uint32_t) nr;
    h.run(descs);

    for (uint64_t t = 0; t < nr; t++) {
        for (uint64_t c = 0; c < nc; c++) {
            ASSERT_EQ(dst.f32()[t * nc + c], table.f32()[(size_t) rows[t] * nc + c])
                << "out row " << t << " <- table row " << rows[t] << " col " << c;
        }
    }
    for (uint64_t t = nr; t < nr + 3; t++) {
        for (uint64_t c = 0; c < nc; c++) {
            ASSERT_EQ(dst.f32()[t * nc + c], sentinel) << "slack row " << t << " col " << c;
        }
    }
}

// A table that is a view with a PADDED row stride (test-backend-ops' `vs0`
// case): dim0 is the row width, dim1's stride is wider, so the kernel must read
// through the descriptor stride rather than assume dense rows.
TEST(GetRowsF32Gaudi2, PaddedTableStride) {
    const uint64_t nc = 64, nr = 3, n_rows = 4, pad = 5;
    const uint64_t stride = nc + pad;  // elements per padded table row

    SimTensor table({stride, n_rows}, tpc_lib_api::DATA_F32);
    SimTensor idx({nr}, tpc_lib_api::DATA_I32);
    SimTensor dst({nc, nr}, tpc_lib_api::DATA_F32);

    uint32_t seed = 0x47504244u;
    for (uint64_t i = 0; i < stride * n_rows; i++) {
        table.f32()[i] = 8.0f * simtest::lcg_f32(seed);
    }
    const uint32_t rows[3] = { 2, 0, 3 };
    for (uint64_t t = 0; t < nr; t++) {
        idx.i32()[t] = (int32_t) rows[t];
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], table);
    h.load_tensor(&h.in_defs.inputTensors[1], idx);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], dst);
    // the table's logical width is nc; its row stride stays `stride`
    h.in_defs.inputTensors[0].geometry.maxSizes[0] = nc;

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GET_ROWS_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { table.descriptor(), idx.descriptor(), dst.descriptor() };
    descs[0].dimDescriptors[0].size   = (uint32_t) nc;
    descs[0].dimDescriptors[1].stride = (uint32_t) stride;
    h.run(descs);

    for (uint64_t t = 0; t < nr; t++) {
        for (uint64_t c = 0; c < nc; c++) {
            ASSERT_EQ(dst.f32()[t * nc + c], table.f32()[(size_t) rows[t] * stride + c])
                << "out row " << t << " <- table row " << rows[t] << " col " << c;
        }
    }
}

}  // namespace

TEST(GetRowsF32Gaudi2, SingleRow64) { run_get_rows_case(64, 1, 4); }
TEST(GetRowsF32Gaudi2, Wide128) { run_get_rows_case(128, 3, 8); }
// width not a multiple of 64: the last block stores partially
TEST(GetRowsF32Gaudi2, TailWidth100) { run_get_rows_case(100, 5, 6); }
// narrow row: a single partial block
TEST(GetRowsF32Gaudi2, Narrow40) { run_get_rows_case(40, 2, 3); }
