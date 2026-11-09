// kernels/tests/gemv_bf16_test.cpp — sim golden-value test for
// gemv_bf16_gaudi2. Weights bf16 {K, N}; activation f32; output f32.
//
// Reference: weights converted f32 -> bf16 (round-to-nearest-even, matching
// the tensor unit) then dot in f64. bf16 mantissa (~0.4% per weight) sets
// the tolerance: rel 2e-2 / abs 1e-3.

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_BF16;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

void run_gemv_bf16_case(uint64_t k, uint64_t n) {
    SimHarness h;

    SimTensor x({k, 1}, tpc_lib_api::DATA_F32);
    SimTensor w({k, n}, tpc_lib_api::DATA_BF16);
    SimTensor o({n, 1}, tpc_lib_api::DATA_F32);

    uint32_t seed = 0xBF16EED5u;
    for (uint64_t i = 0; i < k; i++) {
        x.f32()[i] = simtest::lcg_f32(seed);
    }
    std::vector<double> wf(k * n);
    for (uint64_t i = 0; i < k * n; i++) {
        const float v = simtest::lcg_f32(seed);
        w.bf16()[i]   = simtest::f32_to_bf16_bits(v);
        wf[i]         = (double) simtest::bf16_bits_to_f32(w.bf16()[i]);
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

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GEMV_BF16), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = {x.descriptor(), w.descriptor(), o.descriptor()};
    h.run(descs);

    for (uint64_t row = 0; row < n; row++) {
        const double got = o.f32()[row];
        ASSERT_NEAR(got, ref[row], 2e-2 * std::fabs(ref[row]) + 1e-3) << "row " << row;
    }
}

}  // namespace

TEST(GemvBf16Gaudi2, K64N1)    { run_gemv_bf16_case(64, 1); }
TEST(GemvBf16Gaudi2, K65Tail)  { run_gemv_bf16_case(65, 1); }
TEST(GemvBf16Gaudi2, K128N4)   { run_gemv_bf16_case(128, 4); }
TEST(GemvBf16Gaudi2, K129Tail) { run_gemv_bf16_case(129, 3); }
TEST(GemvBf16Gaudi2, K1000N8)  { run_gemv_bf16_case(1000, 8); }

// h137 item 0: per-k impulse oracle for the narrow (f32-activation) upconvert
// body. The 128-lane 16-bit weight load de-interleaves -- low lane j is
// element 2j, high lane j is element 2j+1 (h133 LaneMap, dev ce59a1e00) -- but
// this body pairs it with a CONTIGUOUS f32 activation, so the lane-wise
// product should read w[2*j] and w[2*j+1] where the correct dot needs w[j].
//
// The weight must VARY with k: with w == 1 anywhere a pure permutation still
// sums to 1.0 and the oracle is vacuous. w[k,row] = (k+1)*(row+1) makes a
// permutation visible (k0=0 is the one non-discriminating anchor -- element 0
// maps to lane 0 under both layouts).
//
// A failure here means the narrow body is wrong; it is the GGML_GAUDI_WIDE_ACT=0
// A/B control, not the shipped default (the wide path casts the activation to
// 16 bits, so both operands receive the same permutation).
static void run_gemv_bf16_pairing_case(uint64_t k, uint64_t n, uint64_t k0) {
    SimHarness h;

    SimTensor x({k, 1}, tpc_lib_api::DATA_F32);
    SimTensor w({k, n}, tpc_lib_api::DATA_BF16);
    SimTensor o({n, 1}, tpc_lib_api::DATA_F32);

    for (uint64_t i = 0; i < k; i++) {
        x.f32()[i] = (i == k0) ? 1.0f : 0.0f;  // e_k0, exact
    }
    std::vector<double> wf(k * n);
    for (uint64_t row = 0; row < n; row++) {
        for (uint64_t i = 0; i < k; i++) {
            const float v = (float) (i + 1) * (float) (row + 1);
            w.bf16()[i + row * k] = simtest::f32_to_bf16_bits(v);
            wf[i + row * k]       = (double) simtest::bf16_bits_to_f32(w.bf16()[i + row * k]);
        }
    }

    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], w);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GEMV_BF16), tpc_lib_api::GLUE_SUCCESS);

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
        EXPECT_NEAR(got, ref, 2e-2 * std::fabs(ref) + 1e-3)
            << "k0 " << k0 << " row " << row
            << " (contiguous pairing expects " << ref
            << ", de-interleaved pairing would give " << (wi < k ? wsub * (double) (row + 1) : 0.0)
            << ")";
    }
}

TEST(GemvBf16Gaudi2, PairingK128N1) {
    for (uint64_t k0 : {1ull, 2ull, 3ull, 63ull, 64ull, 65ull, 127ull}) {
        run_gemv_bf16_pairing_case(128, 1, k0);
    }
}
TEST(GemvBf16Gaudi2, PairingK128N4) {
    for (uint64_t k0 : {1ull, 64ull, 127ull}) {
        run_gemv_bf16_pairing_case(128, 4, k0);
    }
}
TEST(GemvBf16Gaudi2, PairingK1000TailN1) {
    for (uint64_t k0 : {1ull, 64ull, 127ull, 999ull}) {
        run_gemv_bf16_pairing_case(1000, 1, k0);
    }
}

// bf16-exact weights must match exact arithmetic: powers of two convert
// losslessly, so the outputs are exact
TEST(GemvBf16Gaudi2, ExactBf16Weights) {
    SimHarness h;

    const uint64_t k = 128, n = 2;
    SimTensor x({k, 1}, tpc_lib_api::DATA_F32);
    SimTensor w({k, n}, tpc_lib_api::DATA_BF16);
    SimTensor o({n, 1}, tpc_lib_api::DATA_F32);

    for (uint64_t i = 0; i < k; i++) {
        x.f32()[i] = 1.0f;  // exact
    }
    for (uint64_t i = 0; i < k; i++) {
        w.bf16()[i]     = simtest::f32_to_bf16_bits(0.5f);   // row 0: exact
        w.bf16()[k + i] = simtest::f32_to_bf16_bits(-2.0f);  // row 1: exact
    }

    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], w);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GEMV_BF16), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = {x.descriptor(), w.descriptor(), o.descriptor()};
    h.run(descs);

    EXPECT_EQ(o.f32()[0], 64.0f);    // 128 * 1.0 * 0.5
    EXPECT_EQ(o.f32()[1], -256.0f);  // 128 * 1.0 * -2.0
}
