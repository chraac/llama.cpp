// kernels/tests/gemv_f16a_test.cpp — h1260 executing-OUTPUT twin for
// gemv_f16a_gaudi2, the shipped 16-bit-ACTIVATION wide GEMV (K15): both the
// activation and the weights are f16 and the dot runs on v_f16_mac_acc32_b.
//
//   out[row] = sum_k a[k] * w[k, row]     a {K,1} f16, w {K,N} f16, out {N} f32
//
// Oracles:
//   1. a CPU dot over the EXACT stored f16 bits -> a dropped/doubled term or a
//      wrong row fails;
//   2. REGISTRATION: the body's OWN glue id (90) instantiates a non-empty blob
//      byte-distinct from the f32-activation gemv_f16 body (h79).
//
// BITE HOOK (SIM_PLANT_REF=1): the reference shifts each row's weight codes by
// one k index (values vary with k), so every comparator FAILs; the blob arm's
// distinctness assertion is inverted so it also fails.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F16;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F16A;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F16A_R2;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F16A_R6;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

bool plant_ref() {
    const char * p = getenv("SIM_PLANT_REF");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0;
}

float act_val(uint64_t i) { return (float) ((int) (i % 7) - 3) * 0.5f; }
float wgt_val(uint64_t i, uint64_t row) { return (float) ((int) ((i * 3 + row) % 9) - 4) * 0.25f; }

void run_f16a_case(uint64_t k, uint64_t n, uint32_t kernel = GGML_GAUDI2_KERNEL_GEMV_F16A) {
    ASSERT_EQ(k % 128, 0u) << "the body's k loop steps by 128";
    SimTensor a_t({k, 1}, tpc_lib_api::DATA_F16);
    SimTensor w_t({k, n}, tpc_lib_api::DATA_F16);
    SimTensor o_t({n, 1}, tpc_lib_api::DATA_F32);
    for (uint64_t i = 0; i < k; i++) {
        a_t.f16()[i] = simtest::f32_to_f16_bits(act_val(i));
    }
    for (uint64_t row = 0; row < n; row++) {
        for (uint64_t i = 0; i < k; i++) {
            w_t.f16()[i + row * k] = simtest::f32_to_f16_bits(wgt_val(i, row));
        }
    }
    std::fill(o_t.f32(), o_t.f32() + n, -777.0f);

    SimHarness h;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], a_t);
    h.load_tensor(&h.in_defs.inputTensors[1], w_t);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o_t);
    ASSERT_EQ(h.instantiate(kernel), tpc_lib_api::GLUE_SUCCESS);
    std::vector<tpc_tests::TensorDesc2> d = { a_t.descriptor(), w_t.descriptor(), o_t.descriptor() };
    h.run(d);

    const bool plant = plant_ref();
    for (uint64_t row = 0; row < n; row++) {
        double want = 0.0;
        for (uint64_t i = 0; i < k; i++) {
            const uint64_t src = plant ? ((i + 1) % k) : i;
            want += (double) simtest::f16_bits_to_f32(a_t.f16()[i]) *
                    (double) simtest::f16_bits_to_f32(w_t.f16()[src + row * k]);
        }
        ASSERT_NE(o_t.f32()[row], -777.0f) << "output row " << row << " unwritten";
        EXPECT_NEAR((double) o_t.f32()[row], want, 1e-5 * std::fabs(want) + 1e-4)
            << "row " << row;
    }
}

std::vector<unsigned char> blob_of(uint32_t id, bool f16_act) {
    SimHarness h;
    SimTensor a_t({128, 1}, f16_act ? tpc_lib_api::DATA_F16 : tpc_lib_api::DATA_F32);
    SimTensor w_t({128, 64}, tpc_lib_api::DATA_F16);
    SimTensor o_t({64, 1}, tpc_lib_api::DATA_F32);
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], a_t);
    h.load_tensor(&h.in_defs.inputTensors[1], w_t);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o_t);
    EXPECT_EQ(h.instantiate(id), tpc_lib_api::GLUE_SUCCESS) << "instantiate id " << id;
    const unsigned char * base = (const unsigned char *) h.out_defs.kernel.kernelElf;
    return std::vector<unsigned char>(base, base + h.out_defs.kernel.elfSize);
}

}  // namespace

TEST(GemvF16aGaudi2, K128N64) { run_f16a_case(128, 64); }
TEST(GemvF16aGaudi2, K256N256) { run_f16a_case(256, 256); }
// Step 1: the r2 / r6 rows-per-item bodies (ceil(N/R) items, row tails).
TEST(GemvF16aGaudi2, R2K128N13) { run_f16a_case(128, 13, GGML_GAUDI2_KERNEL_GEMV_F16A_R2); }
TEST(GemvF16aGaudi2, R6K128N13) { run_f16a_case(128, 13, GGML_GAUDI2_KERNEL_GEMV_F16A_R6); }
TEST(GemvF16aGaudi2, R6K256N1)  { run_f16a_case(256, 1, GGML_GAUDI2_KERNEL_GEMV_F16A_R6); }

TEST(GemvF16aGaudi2, BlobDistinctFromF16) {
    const std::vector<unsigned char> a   = blob_of(GGML_GAUDI2_KERNEL_GEMV_F16A, true);
    const std::vector<unsigned char> ref = blob_of(GGML_GAUDI2_KERNEL_GEMV_F16, false);
    ASSERT_FALSE(a.empty()) << "empty f16a blob (a refused instantiate)";
    ASSERT_FALSE(ref.empty()) << "empty f16 reference blob";
    ASSERT_GT(a.size(), 64u);
    if (plant_ref()) {
        EXPECT_TRUE(a == ref) << "PLANT: the f16a and f16 blobs should be identical";
    } else {
        EXPECT_FALSE(a == ref) << "the f16a blob is the f16 body's (h79)";
    }
}
