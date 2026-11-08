// kernels/tests/flash_attn_ext_f32_test.cpp — sim golden-value test for
// flash_attn_ext_f32_gaudi2 (P1c decode, D8 prefill).
//
// Flash attention: out[t, h] = softmax_r(scale*q[t, h].k[hk, r] + mask[t, r]) . v[hk, r]
// over f16 K/V with an f16 mask, in f32 throughout. Reference in double.
//
// The cases mirror what llama's graphs produce: GQA (32 q heads over 8 KV
// heads), head_dim 64 / 128 / 256, a causal-style mask (a prefix of -inf rows
// plus ordinary values, and — for prefill — a moving causal frontier per q
// token), an all-masked head (S == 0 -> out 0), and one query token per work
// item vs a full prefill tile. K/V are described stride-01 like the permuted
// cache view the dispatcher passes, so the test also pins that addressing.

#include <cmath>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_FATTN_F32;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_FATTN_F32_CEPHES;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_FATTN_F32_CHAINS2;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

struct fa_case {
    int   dk;        // head dim (64, 128 or 256)
    int   nhk;       // KV heads
    int   gqa;       // q heads per KV head
    int   nkv;       // KV rows
    int   ntok;      // q tokens
    float scale;
    int   masked;    // this many leading rows are -inf
    bool  causal;    // prefill: token t also masks rows past its own position
};

void run_fa_case(const fa_case & c, uint32_t kernel = GGML_GAUDI2_KERNEL_FATTN_F32) {
    const int nq  = c.nhk * c.gqa;
    SimTensor q({(uint64_t) c.dk, (uint64_t) c.ntok, (uint64_t) nq}, tpc_lib_api::DATA_F32);
    SimTensor k({(uint64_t) c.dk, (uint64_t) c.nhk, (uint64_t) c.nkv}, tpc_lib_api::DATA_F16);
    SimTensor v({(uint64_t) c.dk, (uint64_t) c.nhk, (uint64_t) c.nkv}, tpc_lib_api::DATA_F16);
    // the mask carries one row per q token — the only shape the dispatcher
    // declares (a broadcast token axis would need a stride-0 descriptor)
    SimTensor m({(uint64_t) c.nkv, (uint64_t) c.ntok}, tpc_lib_api::DATA_F16);
    SimTensor sc({1}, tpc_lib_api::DATA_F32);
    SimTensor o({(uint64_t) c.dk, (uint64_t) c.ntok, (uint64_t) nq}, tpc_lib_api::DATA_F32);

    uint32_t seed = 0x4641544eu;
    for (int i = 0; i < c.dk * c.ntok * nq; i++) {
        q.f32()[i] = simtest::lcg_f32(seed);
    }
    for (int i = 0; i < c.dk * c.nhk * c.nkv; i++) {
        k.f16()[i] = simtest::f32_to_f16_bits(simtest::lcg_f32(seed));
        v.f16()[i] = simtest::f32_to_f16_bits(simtest::lcg_f32(seed));
    }

    // The causal frontier sits where llama's prefill mask puts it: the token
    // batch is the last `ntok` rows of the KV axis, and token t sees up to
    // (nkv - ntok + t).
    auto mask_val = [&](int r, int t) -> float {
        const bool future = c.causal && r > c.nkv - c.ntok + t;
        if (r < c.masked || future) {
            return -INFINITY;
        }
        return 0.1f * (float) (r % 5);
    };
    for (int t = 0; t < c.ntok; t++) {
        for (int r = 0; r < c.nkv; r++) {
            m.f16()[r + t * c.nkv] = simtest::f32_to_f16_bits(mask_val(r, t));
        }
    }
    sc.f32()[0] = c.scale;

    // reference (double): same online softmax, exact K/V as read (f16 values)
    std::vector<double> ref((size_t) c.dk * c.ntok * nq);
    for (int h = 0; h < nq; h++) {
        const int hk = h / c.gqa;
        for (int t = 0; t < c.ntok; t++) {
            double M = -1e30, S = 0.0;
            std::vector<double> acc((size_t) c.dk, 0.0);
            for (int r = 0; r < c.nkv; r++) {
                const double mv = simtest::f16_bits_to_f32(m.f16()[r + t * c.nkv]);
                double       dot = 0.0;
                for (int e = 0; e < c.dk; e++) {
                    dot += (double) q.f32()[e + t * c.dk + h * c.dk * c.ntok] *
                           (double) simtest::f16_bits_to_f32(k.f16()[e + (r * c.nhk + hk) * c.dk]);
                }
                const double s  = dot * (double) c.scale + mv;
                const double Mn = std::max(M, std::max(s, -1e30));
                const double a  = std::exp(M - Mn);
                const double p  = std::exp(s - Mn);
                for (int e = 0; e < c.dk; e++) {
                    acc[e] = acc[e] * a +
                             p * (double) simtest::f16_bits_to_f32(v.f16()[e + (r * c.nhk + hk) * c.dk]);
                }
                S = S * a + p;
                M = Mn;
            }
            const double s_inv = S > 0.0 ? 1.0 / S : 0.0;
            for (int e = 0; e < c.dk; e++) {
                ref[e + t * c.dk + h * c.dk * c.ntok] = acc[e] * s_inv;
            }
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

    ASSERT_EQ(h.instantiate(kernel), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { q.descriptor(), k.descriptor(), v.descriptor(),
                                                  m.descriptor(), sc.descriptor(), o.descriptor() };
    h.run(descs);

    for (int i = 0; i < c.dk * c.ntok * nq; i++) {
        ASSERT_NEAR(o.f32()[i], ref[i], 2e-4 * std::fabs(ref[i]) + 1e-6) << "elem " << i;
    }
}

// convenience: the decode cases have one token and one mask row
fa_case decode(int dk, int nhk, int gqa, int nkv, float scale, int masked) {
    return fa_case{ dk, nhk, gqa, nkv, 1, scale, masked, false };
}

}  // namespace

// Llama-3.2-1B decode: 32 q heads over 8 KV heads, head_dim 64, causal mask
TEST(FattnF32Gaudi2, GqaCausal) {
    run_fa_case(decode(64, 8, 4, 48, 0.125f, 16));
}

// full context, fully unmasked
TEST(FattnF32Gaudi2, GqaFull) {
    run_fa_case(decode(64, 8, 4, 128, 0.125f, 0));
}

// multi-head (no GQA) and a KV length that is not a multiple of the mask chunk
TEST(FattnF32Gaudi2, MultiHeadTail) {
    run_fa_case(decode(64, 4, 1, 70, 0.07f, 5));
}

// a single unmasked row
TEST(FattnF32Gaudi2, SingleRow) {
    run_fa_case(decode(64, 2, 2, 1, 1.0f, 0));
}

// every row masked: S == 0, the output must be 0 (not NaN)
TEST(FattnF32Gaudi2, AllMasked) {
    run_fa_case(decode(64, 2, 2, 8, 1.0f, 8));
}

// head_dim 128 (Llama-3.x-3B class): two 64-lane chunks per row, GQA 4x
TEST(FattnF32Gaudi2, Gqa128) {
    run_fa_case(decode(128, 4, 4, 96, 0.088f, 16));
}

// head_dim 256, odd KV length (qwen35's key_length/value_length 256): four
// chunks per row and a mask chunk that ends mid-plane
TEST(FattnF32Gaudi2, Gqa256) {
    run_fa_case(decode(256, 4, 6, 70, 0.0625f, 5));
}

// head_dim 256 on a single row
TEST(FattnF32Gaudi2, SingleRow256) {
    run_fa_case(decode(256, 2, 2, 1, 1.0f, 0));
}

// one KV head shared by every q head (test-backend-ops' nh == 1 family: the
// dispatcher used to trim the head axis away before swapping, so the kernel
// divided by NHK == 0)
TEST(FattnF32Gaudi2, SingleKvHead) {
    run_fa_case(decode(64, 1, 8, 70, 0.125f, 5));
}

TEST(FattnF32Gaudi2, SingleKvHead256) {
    run_fa_case(decode(256, 1, 8, 70, 0.0625f, 5));
}

// ---- D8 prefill: n_tok > 1, one work item per (head, token) ----

// 16-token prefill on the 1B shape with a causal frontier and a full mask
TEST(FattnF32Gaudi2, PrefillGqa) {
    run_fa_case({ 64, 8, 4, 48, 16, 0.125f, 0, true });
}

// many q heads per KV head, a masked prefix and no causal frontier
TEST(FattnF32Gaudi2, PrefillGqa8) {
    run_fa_case({ 64, 2, 8, 32, 8, 0.125f, 4, false });
}

// odd token and KV counts, head_dim 128, causal frontier
TEST(FattnF32Gaudi2, Prefill128) {
    run_fa_case({ 128, 2, 2, 40, 13, 0.088f, 0, true });
}

// head_dim 256 with GQA 3 and a causal frontier that starts mid-plane
TEST(FattnF32Gaudi2, Prefill256) {
    run_fa_case({ 256, 2, 3, 70, 9, 0.0625f, 5, true });
}

// every token fully masked: S == 0 for the whole prefill
TEST(FattnF32Gaudi2, PrefillAllMasked) {
    run_fa_case({ 64, 2, 2, 8, 4, 1.0f, 8, false });
}

// ---- h109 / K50 stage (a): the Cephes exp + decay-select body -------------
//
// Same cases, its own blob. The instantiate path is parameterized, so this
// cannot silently prove the shipped body (the h83 fall-through lesson). The
// dk64 `ntok > 1` cases exercise the UNCHANGED prefill tile body, which is the
// A/A control: this ELF must keep computing them exactly.
TEST(FattnF32Cephes, GqaCausal) {
    run_fa_case(decode(64, 8, 4, 48, 0.125f, 16), GGML_GAUDI2_KERNEL_FATTN_F32_CEPHES);
}

TEST(FattnF32Cephes, GqaFull) {
    run_fa_case(decode(64, 8, 4, 128, 0.125f, 0), GGML_GAUDI2_KERNEL_FATTN_F32_CEPHES);
}

// every row masked: the Cephes underflow select must keep exp(-inf) == 0 so
// S stays 0 and the store guard writes 0 (not NaN)
TEST(FattnF32Cephes, AllMasked) {
    run_fa_case(decode(64, 2, 2, 8, 1.0f, 8), GGML_GAUDI2_KERNEL_FATTN_F32_CEPHES);
}

TEST(FattnF32Cephes, Gqa128) {
    run_fa_case(decode(128, 4, 4, 96, 0.088f, 16), GGML_GAUDI2_KERNEL_FATTN_F32_CEPHES);
}

TEST(FattnF32Cephes, Gqa256) {
    run_fa_case(decode(256, 4, 6, 70, 0.0625f, 5), GGML_GAUDI2_KERNEL_FATTN_F32_CEPHES);
}

TEST(FattnF32Cephes, PrefillGqa) {
    run_fa_case({ 64, 8, 4, 48, 16, 0.125f, 0, true }, GGML_GAUDI2_KERNEL_FATTN_F32_CEPHES);
}

TEST(FattnF32Cephes, Prefill128) {
    run_fa_case({ 128, 2, 2, 40, 13, 0.088f, 0, true }, GGML_GAUDI2_KERNEL_FATTN_F32_CEPHES);
}

TEST(FattnF32Cephes, Prefill256) {
    run_fa_case({ 256, 2, 3, 70, 9, 0.0625f, 5, true }, GGML_GAUDI2_KERNEL_FATTN_F32_CEPHES);
}

TEST(FattnF32Cephes, PrefillAllMasked) {
    run_fa_case({ 64, 2, 2, 8, 4, 1.0f, 8, false }, GGML_GAUDI2_KERNEL_FATTN_F32_CEPHES);
}

// ---- h113 / K50 stage (b): the 2-chain tile body at decode ------------------
//
// The dk64 decode cases with an even gqa run the TILE body (two q heads of one
// KV group per work item, shared max, clamped fast exp, S > 1e-20 store guard);
// an odd gqa must fall back to the single-chain Cephes body inside the same
// ELF. dk128/256 and prefill use the bodies they always did. Every case is
// checked against the same double reference, so a body swap cannot pass.
TEST(FattnF32Chains2, GqaCausal) {
    run_fa_case(decode(64, 8, 4, 48, 0.125f, 16), GGML_GAUDI2_KERNEL_FATTN_F32_CHAINS2);
}

TEST(FattnF32Chains2, GqaFull) {
    run_fa_case(decode(64, 8, 4, 128, 0.125f, 0), GGML_GAUDI2_KERNEL_FATTN_F32_CHAINS2);
}

// 27B-style gqa 6 (also even): the 2-chain body
TEST(FattnF32Chains2, Gqa6) {
    run_fa_case(decode(64, 4, 6, 50, 0.125f, 3), GGML_GAUDI2_KERNEL_FATTN_F32_CHAINS2);
}

// 3B-style gqa 3: the tile is not selectable and must fall back to the
// single-chain body in the same ELF
TEST(FattnF32Chains2, Gqa3Fallback) {
    run_fa_case(decode(64, 4, 3, 50, 0.125f, 0), GGML_GAUDI2_KERNEL_FATTN_F32_CHAINS2);
}

// 144 q heads over 24 KV heads (gqa 6) at one token: the main e2e shape
TEST(FattnF32Chains2, Gqa6Wide) {
    run_fa_case(decode(64, 4, 6, 33, 0.088f, 5), GGML_GAUDI2_KERNEL_FATTN_F32_CHAINS2);
}

// every row masked: the tile's S > 1e-20 guard must still write 0
TEST(FattnF32Chains2, AllMasked) {
    run_fa_case(decode(64, 2, 4, 8, 1.0f, 8), GGML_GAUDI2_KERNEL_FATTN_F32_CHAINS2);
}

TEST(FattnF32Chains2, Gqa128) {
    run_fa_case(decode(128, 4, 4, 96, 0.088f, 16), GGML_GAUDI2_KERNEL_FATTN_F32_CHAINS2);
}

TEST(FattnF32Chains2, Gqa256) {
    run_fa_case(decode(256, 4, 6, 70, 0.0625f, 5), GGML_GAUDI2_KERNEL_FATTN_F32_CHAINS2);
}

// prefill: the same tile body, and the A/A control that it still computes
TEST(FattnF32Chains2, PrefillGqa) {
    run_fa_case({ 64, 8, 4, 48, 16, 0.125f, 0, true }, GGML_GAUDI2_KERNEL_FATTN_F32_CHAINS2);
}

TEST(FattnF32Chains2, PrefillAllMasked) {
    run_fa_case({ 64, 2, 2, 8, 4, 1.0f, 8, false }, GGML_GAUDI2_KERNEL_FATTN_F32_CHAINS2);
}
