// kernels/tests/gemv_bf16a_variants_test.cpp — h1422 executing-output sim twin
// for the BF16 decode GEMV body family:
//
//   gemv_bf16a_r2 / _r4 / _r6      rows-per-item bodies (branch-free full item
//                                  + guarded partial tail), index space ceil(N/R)
//   gemv_bf16a_r2g / _r4g          the guarded-only snapshot twins
//   gemv_bf16a_k2                  one-row K-unroll-2 control (N items)
//
// Every body has the shipped gemv_bf16a operand contract: activation {K,1}
// bf16, weight {K,N} bf16 FCD-first, output {N,1} f32, dot on
// v_bf16_mac_acc32_b with float128 accumulators. The reference is a CPU dot
// over the exact stored bf16 bits (same bf16 activation the body reads).
//
// Shapes cover the row tails (N not a multiple of R, including N = 1) and the
// K tail (K = 384: for k2 the 256-k step's second half starts past K and must
// load the descriptor pad 0).
//
// BITE HOOK (SIM_PLANT_REF=1): the reference shifts each row's weight codes by
// one k index; the values vary with k, so every comparator FAILs and the
// process exits non-zero (the builder's h1260 plant loop requires it).

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using namespace ggml::gaudi::glue;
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

struct variant {
    uint32_t    id;
    const char * tag;
    uint32_t    rows;
};

const variant k_variants[] = {
    { GGML_GAUDI2_KERNEL_GEMV_BF16A, "bf16a", 1 },
    { GGML_GAUDI2_KERNEL_GEMV_BF16A_R2, "bf16a_r2", 2 },
    { GGML_GAUDI2_KERNEL_GEMV_BF16A_R4, "bf16a_r4", 4 },
    { GGML_GAUDI2_KERNEL_GEMV_BF16A_R6, "bf16a_r6", 6 },
    { GGML_GAUDI2_KERNEL_GEMV_BF16A_R2G, "bf16a_r2g", 2 },
    { GGML_GAUDI2_KERNEL_GEMV_BF16A_R4G, "bf16a_r4g", 4 },
    { GGML_GAUDI2_KERNEL_GEMV_BF16A_K2, "bf16a_k2", 1 },
};

void run_case(const variant & v, uint64_t k, uint64_t n) {
    SimTensor a_t({ k, 1 }, tpc_lib_api::DATA_BF16);
    SimTensor w_t({ k, n }, tpc_lib_api::DATA_BF16);
    SimTensor o_t({ n, 1 }, tpc_lib_api::DATA_F32);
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
    ASSERT_EQ(h.instantiate(v.id), tpc_lib_api::GLUE_SUCCESS) << v.tag;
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
        ASSERT_NE(o_t.f32()[row], -777.0f) << v.tag << " row " << row << " unwritten";
        EXPECT_NEAR((double) o_t.f32()[row], want, 1e-5 * std::fabs(want) + 1e-4)
            << v.tag << " k=" << k << " n=" << n << " row " << row;
    }
    if (plant) {
        printf("[SIM_PLANT_REF=1] reference is planted (%s k=%llu n=%llu)\n", v.tag,
               (unsigned long long) k, (unsigned long long) n);
    }
}

std::vector<unsigned char> blob_of(uint32_t id) {
    SimHarness h;
    SimTensor a_t({ 128, 1 }, tpc_lib_api::DATA_BF16);
    SimTensor w_t({ 128, 64 }, tpc_lib_api::DATA_BF16);
    SimTensor o_t({ 64, 1 }, tpc_lib_api::DATA_F32);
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

TEST(GemvBf16aVariantsGaudi2, SmallShapeAllBodies) {
    for (const variant & v : k_variants) {
        run_case(v, 128, 13);  // row tail for r2/r4/r6 (13 = R*q + r)
    }
}

TEST(GemvBf16aVariantsGaudi2, KTailAndRowTailAllBodies) {
    for (const variant & v : k_variants) {
        run_case(v, 384, 7);   // K % 256 == 128 (k2 pad tail), N = 7 row tail
    }
}

TEST(GemvBf16aVariantsGaudi2, SingleRowAllBodies) {
    for (const variant & v : k_variants) {
        run_case(v, 256, 1);   // N = 1: every r-body's tail item skips all extra rows
    }
}

// REGISTRATION: own blob non-empty, > 64 B, byte-distinct from the shipped
// gemv_bf16a blob (h79: a twin that shares the shipped blob proves nothing).
TEST(GemvBf16aVariantsGaudi2, BlobsDistinctFromBf16a) {
    const std::vector<unsigned char> base = blob_of(GGML_GAUDI2_KERNEL_GEMV_BF16A);
    ASSERT_FALSE(base.empty()) << "empty bf16a blob";
    ASSERT_GT(base.size(), 64u);
    for (const variant & v : k_variants) {
        if (v.rows == 1 && strcmp(v.tag, "bf16a") == 0) {
            continue;
        }
        const std::vector<unsigned char> b = blob_of(v.id);
        ASSERT_FALSE(b.empty()) << "empty blob " << v.tag;
        ASSERT_GT(b.size(), 64u) << v.tag;
        if (plant_ref()) {
            EXPECT_TRUE(b == base) << "PLANT: " << v.tag << " blob should equal bf16a";
        } else {
            EXPECT_FALSE(b == base) << v.tag << " blob is the shipped bf16a body (h79)";
        }
    }
}
