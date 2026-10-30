// kernels/tests/flash_attn_ext_f32_test.cpp — sim golden-value test for
// flash_attn_ext_f32_gaudi2 (P1c).
//
// Decode flash attention: out[h] = softmax_r(scale*q[h].k[hk,r] + mask[r]) . v[hk,r]
// over f16 K/V with an f16 mask, in f32 throughout. Reference in double.
//
// The cases mirror what llama's decode graph produces: GQA (32 q heads over 8
// KV heads), head_dim 64, a causal-style mask (a prefix of -inf rows plus
// ordinary values), a fully unmasked plane, and an all-masked head (S == 0 ->
// out 0). K/V are described stride-01 like the permuted cache view the
// dispatcher passes, so the test also pins that addressing.

#include <cmath>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_FATTN_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

struct fa_case {
    int   dk;        // head dim (64, 128 or 256)
    int   nhk;       // KV heads
    int   gqa;       // q heads per KV head
    int   nkv;       // KV rows
    float scale;
    int   masked;    // this many leading rows are -inf
};

void run_fa_case(const fa_case & c) {
    const int nq = c.nhk * c.gqa;

    SimTensor q({(uint64_t) c.dk, 1, (uint64_t) nq}, tpc_lib_api::DATA_F32);
    SimTensor k({(uint64_t) c.dk, (uint64_t) c.nhk, (uint64_t) c.nkv}, tpc_lib_api::DATA_F16);
    SimTensor v({(uint64_t) c.dk, (uint64_t) c.nhk, (uint64_t) c.nkv}, tpc_lib_api::DATA_F16);
    SimTensor m({(uint64_t) c.nkv, 1, 1, 1}, tpc_lib_api::DATA_F16);
    SimTensor sc({1}, tpc_lib_api::DATA_F32);
    SimTensor o({(uint64_t) c.dk, (uint64_t) nq, 1}, tpc_lib_api::DATA_F32);

    uint32_t seed = 0x4641544eu;
    for (int i = 0; i < c.dk * nq; i++) {
        q.f32()[i] = simtest::lcg_f32(seed);
    }
    for (int i = 0; i < c.dk * c.nhk * c.nkv; i++) {
        k.f16()[i] = simtest::f32_to_f16_bits(simtest::lcg_f32(seed));
        v.f16()[i] = simtest::f32_to_f16_bits(simtest::lcg_f32(seed));
    }
    for (int r = 0; r < c.nkv; r++) {
        m.f16()[r] = r < c.masked ? simtest::f32_to_f16_bits(-INFINITY)
                                  : simtest::f32_to_f16_bits(0.1f * (float) (r % 5));
    }
    sc.f32()[0] = c.scale;

    // reference (double): same online softmax, exact K/V as read (f16 values)
    std::vector<double> ref((size_t) c.dk * nq);
    for (int h = 0; h < nq; h++) {
        const int hk = h / c.gqa;
        double    M = -1e30, S = 0.0;
        std::vector<double> acc((size_t) c.dk, 0.0);
        for (int r = 0; r < c.nkv; r++) {
            const double mv = simtest::f16_bits_to_f32(m.f16()[r]);
            double       dot = 0.0;
            for (int e = 0; e < c.dk; e++) {
                dot += (double) q.f32()[e + h * c.dk] *
                       (double) simtest::f16_bits_to_f32(k.f16()[e + (r * c.nhk + hk) * c.dk]);
            }
            const double s  = dot * (double) c.scale + mv;
            const double Mn = std::max(M, std::max(s, -1e30));
            const double a  = std::exp(M - Mn);
            const double p  = std::exp(s - Mn);
            for (int e = 0; e < c.dk; e++) {
                acc[e] = acc[e] * a + p * (double) simtest::f16_bits_to_f32(v.f16()[e + (r * c.nhk + hk) * c.dk]);
            }
            S = S * a + p;
            M = Mn;
        }
        const double s_inv = S > 0.0 ? 1.0 / S : 0.0;
        for (int e = 0; e < c.dk; e++) {
            ref[e + h * c.dk] = acc[e] * s_inv;
        }
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 5;
    h.load_tensor(&h.in_defs.inputTensors[0], q);
    h.load_tensor(&h.in_defs.inputTensors[1], k);
    h.load_tensor(&h.in_defs.inputTensors[2], v);
    h.load_tensor(&h.in_defs.inputTensors[3], m);
    h.load_tensor(&h.in_defs.inputTensors[4], sc);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_FATTN_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { q.descriptor(), k.descriptor(), v.descriptor(),
                                                  m.descriptor(), sc.descriptor(), o.descriptor() };
    h.run(descs);

    for (int i = 0; i < c.dk * nq; i++) {
        ASSERT_NEAR(o.f32()[i], ref[i], 2e-4 * std::fabs(ref[i]) + 1e-6) << "elem " << i;
    }
}

}  // namespace

// Llama-3.2-1B decode: 32 q heads over 8 KV heads, head_dim 64, causal mask
TEST(FattnF32Gaudi2, GqaCausal) {
    run_fa_case({ 64, 8, 4, 48, 0.125f, 16 });
}

// full context, fully unmasked
TEST(FattnF32Gaudi2, GqaFull) {
    run_fa_case({ 64, 8, 4, 128, 0.125f, 0 });
}

// multi-head (no GQA) and a KV length that is not a multiple of the mask chunk
TEST(FattnF32Gaudi2, MultiHeadTail) {
    run_fa_case({ 64, 4, 1, 70, 0.07f, 5 });
}

// a single unmasked row
TEST(FattnF32Gaudi2, SingleRow) {
    run_fa_case({ 64, 2, 2, 1, 1.0f, 0 });
}

// every row masked: S == 0, the output must be 0 (not NaN)
TEST(FattnF32Gaudi2, AllMasked) {
    run_fa_case({ 64, 2, 2, 8, 1.0f, 8 });
}

// head_dim 128 (Llama-3.x-3B class): two 64-lane chunks per row, GQA 4x
TEST(FattnF32Gaudi2, Gqa128) {
    run_fa_case({ 128, 4, 4, 96, 0.088f, 16 });
}

// head_dim 256, odd KV length (qwen35's key_length/value_length 256): four
// chunks per row and a mask chunk that ends mid-plane
TEST(FattnF32Gaudi2, Gqa256) {
    run_fa_case({ 256, 4, 6, 70, 0.0625f, 5 });
}

// head_dim 256 on a single row
TEST(FattnF32Gaudi2, SingleRow256) {
    run_fa_case({ 256, 2, 2, 1, 1.0f, 0 });
}

// one KV head shared by every q head (test-backend-ops' nh == 1 family: the
// dispatcher used to trim the head axis away before swapping, so the kernel
// divided by NHK == 0)
TEST(FattnF32Gaudi2, SingleKvHead) {
    run_fa_case({ 64, 1, 8, 70, 0.125f, 5 });
}

TEST(FattnF32Gaudi2, SingleKvHead256) {
    run_fa_case({ 256, 1, 8, 70, 0.0625f, 5 });
}
