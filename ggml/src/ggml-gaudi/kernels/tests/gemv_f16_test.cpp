// kernels/tests/gemv_f16_test.cpp — sim golden-value test for gemv_f16_gaudi2.
// Weights f16 {K, N}; activation f32; output f32.
//
// Mirrors gemv_bf16_test.cpp with f16 weights. The body is
// gemv_f16_gaudi2.c: the f16 weight row loads as half128 (128 lanes per
// `ld_tnsr unpack`) and widens with convert_half128_to_float128(SW_LINEAR),
// while the f32 activation is loaded linearly. h133 measured that the 128-lane
// 16-bit tensor load DE-INTERLEAVES: low lane j = element 2j, high lane j =
// element 2j+1. If that mapping is present in this body the lane-wise product
// pairs w[2j] with x[j], so a per-k impulse cannot reproduce w[k0].
//
// The Pairing* cases test exactly that: x = e_k0 and w[k,row] = (k+1)(row+1),
// so a permutation is visible (constant weights would sum to the same value).
// A failure means the narrow f16 body is wrong; it is the GGML_GAUDI_WIDE_ACT=0
// A/B control, not the shipped default.
//
// Expected verdict: Pairing* FAIL on the current body if the de-interleave is
// present — the failure message prints the value the de-interleaved pairing
// would produce. ExactF16Weights is permutation-blind and expected to PASS.
//
// Tolerance: the random mirror converts f16 (10-bit mantissa) and keeps the
// same rel 2e-2 / abs 1e-3 as gemv_bf16_test.cpp. The Pairing* expected values
// are integers <= 2048 (exact in f16) with one nonzero product, so they use a
// tighter rel 1e-5 / abs 1e-3.
//
// GGML_GAUDI2_KERNEL_GEMV_F16 is added to glue/entry_points.hpp by the h139
// registration lane; until then this file does not compile, by design.

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F16;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F16_R2;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

void run_gemv_f16_case(uint64_t k, uint64_t n, uint32_t kernel = GGML_GAUDI2_KERNEL_GEMV_F16) {
    SimHarness h;

    SimTensor x({k, 1}, tpc_lib_api::DATA_F32);
    SimTensor w({k, n}, tpc_lib_api::DATA_F16);
    SimTensor o({n, 1}, tpc_lib_api::DATA_F32);

    uint32_t seed = 0xF16EED5u;
    for (uint64_t i = 0; i < k; i++) {
        x.f32()[i] = simtest::lcg_f32(seed);
    }
    std::vector<double> wf(k * n);
    for (uint64_t i = 0; i < k * n; i++) {
        const float v = simtest::lcg_f32(seed);
        w.f16()[i]     = simtest::f32_to_f16_bits(v);
        wf[i]          = (double) simtest::f16_bits_to_f32(w.f16()[i]);
    }

    std::vector<double> ref(n);
    for (uint64_t row = 0; row < n; row++) {
        double acc = 0.0;
        for (uint64_t kk = 0; kk < k; kk++) {
            acc += (double) x.f32()[kk] * wf[kk + row * k];
        }
        ref[row] = acc;
    }

    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], w);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(kernel), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = {x.descriptor(), w.descriptor(), o.descriptor()};
    h.run(descs);

    for (uint64_t row = 0; row < n; row++) {
        const double got = o.f32()[row];
        ASSERT_NEAR(got, ref[row], 2e-2 * std::fabs(ref[row]) + 1e-3) << "row " << row;
    }
}

// h140 item 2: per-k impulse oracle for the narrow (f32-activation) f16 body.
// Same construction as the bf16 Pairing* cases: w[k,row] = (k+1)(row+1) makes
// the h133 de-interleave (low lane j = element 2j, high lane j = 2j+1) visible;
// k0=127 maps to itself and is the non-discriminating anchor.
static void run_gemv_f16_pairing_case(uint64_t k, uint64_t n, uint64_t k0) {
    SimHarness h;

    SimTensor x({k, 1}, tpc_lib_api::DATA_F32);
    SimTensor w({k, n}, tpc_lib_api::DATA_F16);
    SimTensor o({n, 1}, tpc_lib_api::DATA_F32);

    for (uint64_t i = 0; i < k; i++) {
        x.f32()[i] = (i == k0) ? 1.0f : 0.0f;  // e_k0, exact
    }
    std::vector<double> wf(k * n);
    for (uint64_t row = 0; row < n; row++) {
        for (uint64_t i = 0; i < k; i++) {
            const float v = (float) (i + 1) * (float) (row + 1);
            w.f16()[i + row * k] = simtest::f32_to_f16_bits(v);
            wf[i + row * k]      = (double) simtest::f16_bits_to_f32(w.f16()[i + row * k]);
        }
    }

    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], w);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GEMV_F16), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = {x.descriptor(), w.descriptor(), o.descriptor()};
    h.run(descs);

    // what the de-interleaved pairing would produce, for the failure message
    const uint64_t kb    = (k0 / 128) * 128;
    const uint64_t local = k0 - kb;
    const uint64_t wi    = local < 64 ? kb + 2 * local : kb + 2 * (local - 64) + 1;
    const double   wsub  = wi < k ? wf[wi] : 0.0;

    for (uint64_t row = 0; row < n; row++) {
        const double ref = wf[k0 + row * k];
        const double got = o.f32()[row];
        EXPECT_NEAR(got, ref, 1e-5 * std::fabs(ref) + 1e-3)
            << "k0 " << k0 << " row " << row
            << " (contiguous pairing expects " << ref
            << ", de-interleaved pairing would give " << (wi < k ? wsub * (double) (row + 1) : 0.0)
            << ")";
    }
}

}  // namespace

TEST(GemvF16Gaudi2, K64N1)    { run_gemv_f16_case(64, 1); }
TEST(GemvF16Gaudi2, K65Tail)  { run_gemv_f16_case(65, 1); }
TEST(GemvF16Gaudi2, K128N4)   { run_gemv_f16_case(128, 4); }
TEST(GemvF16Gaudi2, K129Tail) { run_gemv_f16_case(129, 3); }
TEST(GemvF16Gaudi2, K1000N8)  { run_gemv_f16_case(1000, 8); }
// Step 1: the r2 rows-per-item body (same f16 widening; ceil(N/2) items).
TEST(GemvF16Gaudi2, R2K128N13) { run_gemv_f16_case(128, 13, GGML_GAUDI2_KERNEL_GEMV_F16_R2); }
TEST(GemvF16Gaudi2, R2K257N3)  { run_gemv_f16_case(257, 3, GGML_GAUDI2_KERNEL_GEMV_F16_R2); }
TEST(GemvF16Gaudi2, R2K64N1)   { run_gemv_f16_case(64, 1, GGML_GAUDI2_KERNEL_GEMV_F16_R2); }

TEST(GemvF16Gaudi2, PairingK128N1) {
    for (uint64_t k0 : {1ull, 2ull, 3ull, 63ull, 64ull, 65ull, 127ull}) {
        run_gemv_f16_pairing_case(128, 1, k0);
    }
}
TEST(GemvF16Gaudi2, PairingK128N4) {
    for (uint64_t k0 : {1ull, 64ull, 127ull}) {
        run_gemv_f16_pairing_case(128, 4, k0);
    }
}
TEST(GemvF16Gaudi2, PairingK1000TailN1) {
    for (uint64_t k0 : {1ull, 64ull, 127ull, 999ull}) {
        run_gemv_f16_pairing_case(1000, 1, k0);
    }
}

// f16-exact weights must match exact arithmetic: powers of two convert
// losslessly, so the outputs are exact. Constant rows make this case blind to
// the lane permutation -- it is the control for the f16 widening itself.
TEST(GemvF16Gaudi2, ExactF16Weights) {
    SimHarness h;

    const uint64_t k = 128, n = 2;
    SimTensor x({k, 1}, tpc_lib_api::DATA_F32);
    SimTensor w({k, n}, tpc_lib_api::DATA_F16);
    SimTensor o({n, 1}, tpc_lib_api::DATA_F32);

    for (uint64_t i = 0; i < k; i++) {
        x.f32()[i] = 1.0f;  // exact
    }
    for (uint64_t i = 0; i < k; i++) {
        w.f16()[i]     = simtest::f32_to_f16_bits(0.5f);   // row 0: exact
        w.f16()[k + i] = simtest::f32_to_f16_bits(-2.0f);  // row 1: exact
    }

    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], w);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GEMV_F16), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = {x.descriptor(), w.descriptor(), o.descriptor()};
    h.run(descs);

    EXPECT_EQ(o.f32()[0], 64.0f);    // 128 * 1.0 * 0.5
    EXPECT_EQ(o.f32()[1], -256.0f);  // 128 * 1.0 * -2.0
}
