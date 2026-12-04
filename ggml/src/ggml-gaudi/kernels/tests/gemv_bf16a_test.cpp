// kernels/tests/gemv_bf16a_test.cpp — h1260 executing-OUTPUT twin for
// gemv_bf16a_gaudi2, the shipped 16-bit-ACTIVATION wide GEMV (K3): both the
// activation and the weights are bf16 and the dot runs on v_bf16_mac_acc32_b.
//
//   out[row] = sum_k a[k] * w[k, row]     a {K,1} bf16, w {K,N} bf16, out {N} f32
//
// Oracles:
//   1. a CPU dot over the EXACT stored bf16 bits (the reference decodes the same
//      16-bit operands the body reads) -> a body that dropped/doubled a term or
//      read the wrong row fails;
//   2. REGISTRATION: the body's OWN glue id (89) instantiates a non-empty blob
//      that is byte-distinct from the f32-activation gemv_bf16 body (h79).
//
// BITE HOOK (SIM_PLANT_REF=1): the reference shifts each row's weight codes by
// one k index; the values vary with k, so every comparator FAILs. The blob arm's
// distinctness assertion is inverted so it also fails. Unset restores the truth.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_BF16;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_BF16A;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

bool plant_ref() {
    const char * p = getenv("SIM_PLANT_REF");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0;
}

// exact-in-bf16 values (multiples of 1/8): products stay exact in f32, so only
// the accumulation order contributes to the tolerance.
float act_val(uint64_t i) { return (float) ((int) (i % 7) - 3) * 0.5f; }
float wgt_val(uint64_t i, uint64_t row) { return (float) ((int) ((i * 3 + row) % 9) - 4) * 0.25f; }

void run_bf16a_case(uint64_t k, uint64_t n) {
    ASSERT_EQ(k % 128, 0u) << "the body's k loop steps by 128";
    SimTensor a_t({k, 1}, tpc_lib_api::DATA_BF16);
    SimTensor w_t({k, n}, tpc_lib_api::DATA_BF16);
    SimTensor o_t({n, 1}, tpc_lib_api::DATA_F32);
    for (uint64_t i = 0; i < k; i++) {
        a_t.bf16()[i] = simtest::f32_to_bf16_bits(act_val(i));
    }
    for (uint64_t row = 0; row < n; row++) {
        for (uint64_t i = 0; i < k; i++) {
            w_t.bf16()[i + row * k] = simtest::f32_to_bf16_bits(wgt_val(i, row));
        }
    }
    std::fill(o_t.f32(), o_t.f32() + n, -777.0f);

    SimHarness h;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], a_t);
    h.load_tensor(&h.in_defs.inputTensors[1], w_t);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o_t);
    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GEMV_BF16A), tpc_lib_api::GLUE_SUCCESS);
    std::vector<tpc_tests::TensorDesc2> d = { a_t.descriptor(), w_t.descriptor(), o_t.descriptor() };
    h.run(d);

    const bool plant = plant_ref();
    for (uint64_t row = 0; row < n; row++) {
        double want = 0.0;
        for (uint64_t i = 0; i < k; i++) {
            const uint64_t src = plant ? ((i + 1) % k) : i;
            want += (double) simtest::bf16_bits_to_f32(a_t.bf16()[i]) *
                    (double) simtest::bf16_bits_to_f32(w_t.bf16()[src + row * k]);
        }
        ASSERT_NE(o_t.f32()[row], -777.0f) << "output row " << row << " unwritten";
        EXPECT_NEAR((double) o_t.f32()[row], want, 1e-5 * std::fabs(want) + 1e-4)
            << "row " << row;
    }
}

std::vector<unsigned char> blob_of(uint32_t id, bool bf16_act) {
    SimHarness h;
    SimTensor a_t({128, 1}, bf16_act ? tpc_lib_api::DATA_BF16 : tpc_lib_api::DATA_F32);
    SimTensor w_t({128, 64}, tpc_lib_api::DATA_BF16);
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

TEST(GemvBf16aGaudi2, K128N64) { run_bf16a_case(128, 64); }
TEST(GemvBf16aGaudi2, K256N256) { run_bf16a_case(256, 256); }

// REGISTRATION: own blob non-empty, > 64 B, byte-distinct from gemv_bf16 (which
// takes a f32 activation, so it is a different ELF).
TEST(GemvBf16aGaudi2, BlobDistinctFromBf16) {
    const std::vector<unsigned char> a   = blob_of(GGML_GAUDI2_KERNEL_GEMV_BF16A, true);
    const std::vector<unsigned char> ref = blob_of(GGML_GAUDI2_KERNEL_GEMV_BF16, false);
    ASSERT_FALSE(a.empty()) << "empty bf16a blob (a refused instantiate)";
    ASSERT_FALSE(ref.empty()) << "empty bf16 reference blob";
    ASSERT_GT(a.size(), 64u);
    if (plant_ref()) {
        EXPECT_TRUE(a == ref) << "PLANT: the bf16a and bf16 blobs should be identical";
    } else {
        EXPECT_FALSE(a == ref) << "the bf16a blob is the bf16 body's (h79)";
    }
}
