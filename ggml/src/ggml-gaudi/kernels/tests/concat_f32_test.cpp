// kernels/tests/concat_f32_test.cpp — sim golden-value test for
// concat_f32_gaudi2 (h54).
//
// The dim-0 interleave must reproduce both sources exactly for the forms the
// claim admits: both sources contiguous along dim0 (nb[0] == 4), any padding
// on the higher axis strides, and a 64-lane tail.
//
// NOT tested because the claim rejects it: the delta tower's
// `ggml_transpose(qkv)` source (logical {n_tok, channels} with dim0 stride =
// the whole channel row). The TPC tensor unit does not walk a non-unit dim0
// stride — card-measured "63 of 64 k-terms read back 0"
// (kernels/gemv_lanes_gaudi2.c:11-15), the K5 repack rule in
// gaudi-ops.cpp:50-52 — and the h54 sim reproduced it byte-for-byte: a 64-lane
// token run read dense garbage (element 0 right, element 1 wrong). That form
// stays on the CPU until a shuffle-based transpose kernel exists (h54
// Option 3); the transposed cases here were removed together with the claim.

#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_CONCAT_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

// n0/n1: dim-0 extents of the two sources; d1/d2: the higher axes.
// pad_a: extra elements per source-0 row (the op gate's padded views).
void run_concat_case(uint64_t n0, uint64_t n1, uint64_t d1, uint64_t d2, uint64_t pad_a) {
    const uint64_t nd       = n0 + n1;
    const uint64_t stride_a = n0 + pad_a;

    SimTensor a({stride_a, d1, d2}, tpc_lib_api::DATA_F32);
    SimTensor b({n1, d1, d2}, tpc_lib_api::DATA_F32);
    SimTensor out({nd, d1, d2}, tpc_lib_api::DATA_F32);

    // a[logical i0, i1, i2] = i0 + i1*stride_a + i2*stride_a*d1
    auto a_at = [&](uint64_t i0, uint64_t i1, uint64_t i2) -> size_t {
        return (size_t) i0 + (size_t) i1 * stride_a + (size_t) i2 * stride_a * d1;
    };
    auto b_at = [&](uint64_t i0, uint64_t i1, uint64_t i2) -> size_t {
        return (size_t) i0 + (size_t) i1 * n1 + (size_t) i2 * n1 * d1;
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
    // logical dims: a {n0, d1, d2} — its buffer may have a padded row stride
    h.in_defs.inputTensors[0].geometry.maxSizes[0] = n0;

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_CONCAT_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { a.descriptor(), b.descriptor(), out.descriptor() };
    // a: logical width n0, row stride stride_a (dim0 stays contiguous)
    descs[0].dimDescriptors[0].size   = (uint32_t) n0;
    descs[0].dimDescriptors[1].stride = (uint32_t) stride_a;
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

// dense source 1 (the MTP concat's form)
TEST(ConcatF32Gaudi2, DenseDim0) { run_concat_case(3, 5, 8, 1, 0); }
// padded source-0 row stride (the op gate's `v & 1` views)
TEST(ConcatF32Gaudi2, PaddedSrc0) { run_concat_case(5, 4, 6, 1, 3); }
// both runs wider than one 64-lane block and a non-64-aligned boundary
TEST(ConcatF32Gaudi2, WideRows) { run_concat_case(100, 70, 8, 1, 0); }
