// kernels/tests/concat_f32_test.cpp — sim golden-value test for
// concat_f32_gaudi2 (h54).
//
// The dim-0 interleave must reproduce both sources exactly, and the load-
// bearing case is the delta tower's transposed source 1: its logical dims are
// {n_tok, channels} while every element of a logical row sits `d1` elements
// apart. A kernel that assumed contiguous rows would pass a decode-shaped
// (n_tok == 1) case and corrupt prefill, so the transposed form is tested with
// n_tok == 1 and n_tok > 1, plus a padded-stride source 0 and a 64-lane tail.

#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_CONCAT_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

// n0/n1: dim-0 extents of the two sources; d1/d2: the higher axes.
// transposed_b: b is the delta tower's ggml_transpose(qkv) view (logical
//               {n1, d1, d2}, element strides {d1, 1, d1*n1}).
// pad_a:        extra elements per source-0 row (the op gate's padded views).
void run_concat_case(uint64_t n0, uint64_t n1, uint64_t d1, uint64_t d2, bool transposed_b,
                     uint64_t pad_a) {
    const uint64_t nd       = n0 + n1;
    const uint64_t stride_a = n0 + pad_a;

    SimTensor a({stride_a, d1, d2}, tpc_lib_api::DATA_F32);
    SimTensor b({n1, d1, d2}, tpc_lib_api::DATA_F32);  // see the stride override below
    SimTensor out({nd, d1, d2}, tpc_lib_api::DATA_F32);

    // a[logical i0, i1, i2] = i0 + i1*stride_a + i2*stride_a*d1
    auto a_at = [&](uint64_t i0, uint64_t i1, uint64_t i2) -> size_t {
        return (size_t) i0 + (size_t) i1 * stride_a + (size_t) i2 * stride_a * d1;
    };
    // b: transposed logical {n1, d1, d2}: element (i0, i1, i2) at
    // i0*d1 + i1 + i2*d1*n1 (the delta tower's ggml_transpose(qkv) view)
    auto b_at = [&](uint64_t i0, uint64_t i1, uint64_t i2) -> size_t {
        return transposed_b ? (size_t) i0 * d1 + (size_t) i1 + (size_t) i2 * d1 * n1
                            : (size_t) i0 + (size_t) i1 * n1 + (size_t) i2 * n1 * d1;
    };
    auto o_at = [&](uint64_t i0, uint64_t i1, uint64_t i2) -> size_t {
        return (size_t) i0 + (size_t) i1 * nd + (size_t) i2 * nd * d1;
    };

    uint32_t seed = 0x434F4E43u;  // "CONC"
    for (uint64_t i2 = 0; i2 < d2; i2++) {
        for (uint64_t i1 = 0; i1 < d1; i1++) {
            for (uint64_t i0 = 0; i0 < n0; i0++) {
                a.f32()[a_at(i0, i1, i2)] = 8.0f * simtest::lcg_f32(seed);
            }
            for (uint64_t i0 = 0; i0 < n1; i0++) {
                b.f32()[b_at(i0, i1, i2)] = 8.0f * simtest::lcg_f32(seed);
            }
        }
    }
    const float sentinel = -777.0f;
    for (size_t i = 0; i < out.data.size() / sizeof(float); i++) {
        out.f32()[i] = sentinel;
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], a);
    h.load_tensor(&h.in_defs.inputTensors[1], b);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], out);
    // logical dims: a {n0, d1, d2} (a's buffer may have a padded row stride);
    // b and out are already declared with their logical extents
    h.in_defs.inputTensors[0].geometry.maxSizes[0] = n0;

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_CONCAT_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { a.descriptor(), b.descriptor(), out.descriptor() };
    // a: logical width n0, row stride stride_a
    descs[0].dimDescriptors[0].size   = (uint32_t) n0;
    descs[0].dimDescriptors[1].stride = (uint32_t) stride_a;
    if (transposed_b) {
        // b: swap the logical dims 0/1 so a lane block walks tokens at stride d1
        descs[1].dimDescriptors[0].stride = (uint32_t) d1;
        descs[1].dimDescriptors[1].stride = 1;
    }
    h.run(descs);

    for (uint64_t i2 = 0; i2 < d2; i2++) {
        for (uint64_t i1 = 0; i1 < d1; i1++) {
            for (uint64_t i0 = 0; i0 < n0; i0++) {
                ASSERT_EQ(out.f32()[o_at(i0, i1, i2)], a.f32()[a_at(i0, i1, i2)])
                    << "a elem (" << i0 << "," << i1 << "," << i2 << ")";
            }
            for (uint64_t i0 = 0; i0 < n1; i0++) {
                ASSERT_EQ(out.f32()[o_at(n0 + i0, i1, i2)], b.f32()[b_at(i0, i1, i2)])
                    << "b elem (" << i0 << "," << i1 << "," << i2 << ")";
            }
        }
    }
}

}  // namespace

// model-shaped decode: conv_kernel-1 = 3, one token, transposed qkv source
TEST(ConcatF32Gaudi2, TransposedSrc1OneToken) { run_concat_case(3, 1, 8, 1, true, 0); }
// same tensor at prefill: n_tok > 1 is the case the contiguity loophole hides
TEST(ConcatF32Gaudi2, TransposedSrc1Prefill) { run_concat_case(3, 5, 8, 1, true, 0); }
// transposed source with two sequences (3-D)
TEST(ConcatF32Gaudi2, TransposedSrc1MultiPlane) { run_concat_case(3, 7, 10, 2, true, 0); }
// transposed source long enough to need a second (partial) 64-lane block
TEST(ConcatF32Gaudi2, TransposedSrc1Wide) { run_concat_case(3, 70, 8, 1, true, 0); }
// dense source 1 (the MTP concat's form)
TEST(ConcatF32Gaudi2, DenseDim0) { run_concat_case(3, 5, 8, 1, false, 0); }
// padded source-0 row stride (the op gate's `v & 1` views)
TEST(ConcatF32Gaudi2, PaddedSrc0) { run_concat_case(5, 4, 6, 1, false, 3); }
// both runs wider than one 64-lane block and a non-64-aligned boundary
TEST(ConcatF32Gaudi2, WideRows) { run_concat_case(100, 70, 8, 1, false, 0); }
