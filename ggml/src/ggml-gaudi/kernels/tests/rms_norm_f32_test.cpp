// kernels/tests/rms_norm_f32_test.cpp — sim golden-value test for
// rms_norm_f32_gaudi2 (D7) and its strided twin (h192).
//
// out[row, :] = x[row, :] * 1/sqrt(mean(x[row, :]^2) + eps)
// Reference in double: the kernel reduces in f32 lanes and applies rsqrt from
// the special-function unit, so tolerance is rel 1e-4 / abs 1e-6. K covers
// exact 64-lane multiples and tails; eps covers a normal model value and 0.
//
// The h192 strided cases launch GGML_GAUDI2_KERNEL_RMS_NORM_F32_STRIDED with a
// 2-axis {ne1, ne2} index space and explicit element strides on dims 1-2
// (dims of the delta q/k conv views and the full-attn Q view). They also
// assert the strided instantiate hands back a DIFFERENT ELF than the dense
// one — h79's lesson was a hard-coded shipped blob making its sim cases prove
// nothing.

#include <cmath>
#include <cstring>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_RMS_NORM_F32;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_RMS_NORM_F32_STRIDED;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

void run_rms_case(uint64_t k, uint64_t rows, float eps) {
    SimTensor x({k, rows}, tpc_lib_api::DATA_F32);
    SimTensor e({1}, tpc_lib_api::DATA_F32);
    SimTensor o({k, rows}, tpc_lib_api::DATA_F32);
    e.f32()[0] = eps;

    uint32_t seed = 0x524D5331u;
    for (uint64_t i = 0; i < k * rows; i++) {
        x.f32()[i] = simtest::lcg_f32(seed) * 3.0f;
    }

    // reference in double
    std::vector<double> ref(k * rows);
    for (uint64_t row = 0; row < rows; row++) {
        double sum = 0.0;
        for (uint64_t i = 0; i < k; i++) {
            const double v = x.f32()[row * k + i];
            sum += v * v;
        }
        const double scale = 1.0 / std::sqrt(sum / (double) k + (double) eps);
        for (uint64_t i = 0; i < k; i++) {
            ref[row * k + i] = (double) x.f32()[row * k + i] * scale;
        }
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], e);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_RMS_NORM_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { x.descriptor(), e.descriptor(), o.descriptor() };
    h.run(descs);

    for (uint64_t row = 0; row < rows; row++) {
        for (uint64_t i = 0; i < k; i++) {
            const double want = ref[row * k + i];
            ASSERT_NEAR(o.f32()[row * k + i], want, 1e-4 * std::fabs(want) + 1e-6)
                << "row " << row << " elem " << i;
        }
    }
}

// h192: the strided body. Logical dims {k, ne1, ne2}; the input view walks
// dim1 with element stride s1 and dim2 with s2 (the shim's descriptor patch,
// concat_f32_test.cpp's pattern). The physical buffer is filled with a huge
// sentinel first, so a kernel that ignores a stride reads the holes and its
// row mean explodes -> the case fails loudly instead of near-matching.
void run_rms_strided_case(uint64_t k, uint64_t ne1, uint64_t ne2, uint64_t s1, uint64_t s2, float eps) {
    const uint64_t logical = k * ne1 * ne2;
    const uint64_t span    = (ne2 - 1) * s2 + (ne1 - 1) * s1 + k;
    const uint64_t phys    = span > logical ? span : logical;

    SimTensor x({k, ne1, ne2}, tpc_lib_api::DATA_F32);
    x.data.resize((size_t) phys * sizeof(float), 0);
    SimTensor e({1}, tpc_lib_api::DATA_F32);
    SimTensor o({k, ne1, ne2}, tpc_lib_api::DATA_F32);
    e.f32()[0] = eps;

    // holes get a sentinel no valid row can plausibly contain
    for (uint64_t i = 0; i < phys; i++) {
        x.f32()[i] = 1.0e6f;
    }
    uint32_t seed = 0x52534D53u;  // "RSMS"
    for (uint64_t t = 0; t < ne2; t++) {
        for (uint64_t h = 0; h < ne1; h++) {
            const uint64_t row = h * s1 + t * s2;
            for (uint64_t i = 0; i < k; i++) {
                x.f32()[row + i] = simtest::lcg_f32(seed) * 3.0f;
            }
        }
    }

    // reference: the double loop indexed by the same stride map
    std::vector<double> ref(logical);
    for (uint64_t t = 0; t < ne2; t++) {
        for (uint64_t h = 0; h < ne1; h++) {
            const uint64_t row = h * s1 + t * s2;
            double         sum = 0.0;
            for (uint64_t i = 0; i < k; i++) {
                const double v = x.f32()[row + i];
                sum += v * v;
            }
            const double scale = 1.0 / std::sqrt(sum / (double) k + (double) eps);
            for (uint64_t i = 0; i < k; i++) {
                ref[((t * ne1) + h) * k + i] = (double) x.f32()[row + i] * scale;
            }
        }
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], e);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_RMS_NORM_F32_STRIDED), tpc_lib_api::GLUE_SUCCESS);
    const unsigned strided_size = h.out_defs.kernel.elfSize;
    std::vector<uint8_t> strided_elf((uint8_t *) h.out_defs.kernel.kernelElf,
                                     (uint8_t *) h.out_defs.kernel.kernelElf + strided_size);

    // h79: prove the strided id does NOT hand back the shipped dense blob. The
    // dense instantiate accepts the same 3-D operand (it reads dims 0-1 only).
    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_RMS_NORM_F32), tpc_lib_api::GLUE_SUCCESS);
    const unsigned dense_size = h.out_defs.kernel.elfSize;
    const unsigned cmp_bytes  = dense_size < strided_size ? dense_size : strided_size;
    EXPECT_TRUE(dense_size != strided_size ||
                memcmp(strided_elf.data(), h.out_defs.kernel.kernelElf, cmp_bytes) != 0)
        << "strided and dense instantiates handed back the same ELF (h79 trap)";

    // copy_elf treats `elfSize` as the CALLER'S BUFFER CAPACITY and then sets
    // it to the copied ELF's size (entry_points.cpp); the dense instantiate
    // above shrank it to the dense ELF. Restore the harness buffer's capacity
    // before re-instantiating, or the strided ELF (larger) returns
    // GLUE_INSUFFICIENT_ELF_BUFFER (18) -- a test-sequencing issue, not a
    // kernel/glue defect. SimHarness::instantiate does not reset it.
    h.out_defs.kernel.elfSize = (unsigned) SimHarness::ISA_BUF_SIZE;
    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_RMS_NORM_F32_STRIDED), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { x.descriptor(), e.descriptor(), o.descriptor() };
    // the view: dim0 dense, dims 1-2 at the explicit element strides
    descs[0].dimDescriptors[1].stride = (uint32_t) s1;
    descs[0].dimDescriptors[2].stride = (uint32_t) s2;
    h.run(descs);

    for (uint64_t t = 0; t < ne2; t++) {
        for (uint64_t h = 0; h < ne1; h++) {
            for (uint64_t i = 0; i < k; i++) {
                const uint64_t idx  = ((t * ne1) + h) * k + i;
                const double   want = ref[idx];
                ASSERT_NEAR(o.f32()[idx], want, 1e-4 * std::fabs(want) + 1e-6)
                    << "h " << h << " t " << t << " elem " << i;
            }
        }
    }
}

}  // namespace

TEST(RmsNormF32Gaudi2, K64R5)      { run_rms_case(64, 5, 1e-6f); }
TEST(RmsNormF32Gaudi2, K2048R3)    { run_rms_case(2048, 3, 1e-5f); }
// K not a 64 multiple: the sum must ignore the padded lanes and the store its tail
TEST(RmsNormF32Gaudi2, K257R3Tail) { run_rms_case(257, 3, 1e-6f); }
TEST(RmsNormF32Gaudi2, K96R1Eps0)  { run_rms_case(96, 1, 0.0f); }

// a zero row must stay zero (0 * rsqrt(eps) is 0, not NaN)
TEST(RmsNormF32Gaudi2, ZeroRow) {
    const uint64_t k = 64, rows = 2;
    SimTensor x({k, rows}, tpc_lib_api::DATA_F32);
    SimTensor e({1}, tpc_lib_api::DATA_F32);
    SimTensor o({k, rows}, tpc_lib_api::DATA_F32);
    e.f32()[0] = 1e-6f;
    for (uint64_t i = 0; i < k; i++) {
        x.f32()[k + i] = 1.0f;  // row 1 all ones, row 0 all zeros
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], e);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);
    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_RMS_NORM_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { x.descriptor(), e.descriptor(), o.descriptor() };
    h.run(descs);

    for (uint64_t i = 0; i < k; i++) {
        EXPECT_EQ(o.f32()[i], 0.0f) << "elem " << i;
        EXPECT_NEAR(o.f32()[k + i], 1.0f, 1e-3f) << "elem " << i;
    }
}

// ---- h192: the strided views the prefill graph actually builds ------------
// (a) the delta q/k conv view: {128, 16, 32}, dim1 dense, dim2 padded by the
//     k+v halves (nb1 = 512 B, nb2 = 40 960 B).
TEST(RmsNormF32StridedGaudi2, DeltaQkView) {
    run_rms_strided_case(128, 16, 32, 128, 10240, 1e-6f);
}
// (b) the full-attn Q view: {256, 24, 32}, dim1 padded 2x by the Q/gate
//     interleave (nb1 = 2 048 B), dim2 dense at that width.
TEST(RmsNormF32StridedGaudi2, AttnQView) {
    run_rms_strided_case(256, 24, 32, 512, 12288, 1e-5f);
}
// (c) BOTH higher axes gapped (a synthetic view): {64, 8, 4} at {1, 128, 512}
TEST(RmsNormF32StridedGaudi2, Dim1AndDim2Gap) {
    run_rms_strided_case(64, 8, 4, 128, 512, 1e-6f);
}

