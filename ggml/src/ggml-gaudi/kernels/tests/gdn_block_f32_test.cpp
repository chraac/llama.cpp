// kernels/tests/gdn_block_f32_test.cpp — sim golden-value test for
// gdn_block_f32_gaudi2 (h36/h39): the fused gated-delta-net block.
//
// gdn_block_f32 owns the recurrence that gated_delta_net_f32 computes, PLUS the
// SCALE applied to its pre-normed q/k rows: the graph's rms_norm has already run
// and this kernel multiplies q and k by invn (the SCALE op's 1/sqrt(n) factor),
// then applies rsqrt(SV) at the output. There is no in-kernel norm. So the
// reference is the gated_delta_net recurrence with k_eff = k*invn and
// q_eff = q*invn:
//
//   per head h, token t (sequential; token t reads the state t-1 wrote):
//     eg   = exp(gate[0,h,t]);  bet = beta[0,h,t]
//     mka_j = sum_i S[i][j]*eg * k_eff[i]        (decayed-state key dot)
//     mqa_j = sum_i S[i][j]*eg * q_eff[i]        (decayed-state query dot)
//     da_j  = (v[j,h,t] - mka_j) * bet
//     S'[i][j] = S[i][j]*eg + k_eff[i]*da_j       (state, s_in layout M[j][i])
//     kq    = sum_i k_eff[i]*q_eff[i]
//     attn[j,h,t] = (da_j*kq + mqa_j) * (1/sqrt(SV))
//
// The state plane is {S_v,S_v,H} with M[j][i] = S[i][j]; attn is the flat
// {S_v*H*T} plane the launch builds (the kernel's partial store honours only
// dim0). invn is a distinct value (0.75) from rsqrt(SV), so a kernel that used
// the wrong one for the q/k scale is caught.
//
// BITE HOOK: with SIM_PLANT_REF set the reference is deliberately wrong
// (want*2 + 1) and the comparators must FAIL, naming the kernel. Unset restores
// the true reference — the bite is provable in ONE build.

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GDN_BLOCK_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

bool plant_ref() {
    const char * p = getenv("SIM_PLANT_REF");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0;
}

void run_gdn_block_case(uint64_t sv, uint64_t hq, uint64_t hk, uint64_t hv, uint64_t nt) {
    ASSERT_EQ(sv % 64, 0u);
    ASSERT_LE(sv, 128u);

    SimTensor q({sv, hq, nt}, tpc_lib_api::DATA_F32);
    SimTensor k({sv, hk, nt}, tpc_lib_api::DATA_F32);
    SimTensor v({sv, hv, nt}, tpc_lib_api::DATA_F32);
    SimTensor beta({1, hv, nt}, tpc_lib_api::DATA_F32);
    SimTensor gate({1, hv, nt}, tpc_lib_api::DATA_F32);
    SimTensor s_in({sv, sv, hv}, tpc_lib_api::DATA_F32);
    SimTensor invn({1}, tpc_lib_api::DATA_F32);
    SimTensor attn({sv * hv * nt, 1, 1, 1}, tpc_lib_api::DATA_F32);
    SimTensor s_out({sv, sv, hv}, tpc_lib_api::DATA_F32);

    uint32_t seed = 0x47444E42u;
    for (size_t i = 0; i < q.data.size() / sizeof(float); i++) {
        q.f32()[i] = 0.5f * simtest::lcg_f32(seed);
    }
    for (size_t i = 0; i < k.data.size() / sizeof(float); i++) {
        k.f32()[i] = 0.5f * simtest::lcg_f32(seed);
    }
    for (size_t i = 0; i < v.data.size() / sizeof(float); i++) {
        v.f32()[i] = 2.0f * simtest::lcg_f32(seed);
    }
    for (uint64_t i = 0; i < hv * nt; i++) {
        gate.f32()[i] = -0.5f * (float) (i % 4);  // exp(g) in (0, 1]
        beta.f32()[i] = 0.25f + 0.75f * (float) (i % 3) / 2.0f;
    }
    for (size_t i = 0; i < s_in.data.size() / sizeof(float); i++) {
        s_in.f32()[i] = 1.5f * simtest::lcg_f32(seed);
    }
    const double invn_v = 0.75;  // distinct from rsqrt(SV) = 1/sqrt(sv)
    invn.f32()[0]       = (float) invn_v;

    // reference over a dense [i + j*sv + head*sv*sv] state (M[j][i] = S[i][j])
    std::vector<double> st(sv * sv * hv);
    for (uint64_t i = 0; i < sv * sv * hv; i++) {
        st[i] = s_in.f32()[i];
    }
    std::vector<double> ref_attn(sv * hv * nt);
    const double       inv_sqrt = 1.0 / std::sqrt((double) sv);

    for (uint64_t head = 0; head < hv; head++) {
        const uint64_t qh = head % hq;
        const uint64_t kh = head % hk;
        for (uint64_t t = 0; t < nt; t++) {
            const double eg = std::exp((double) gate.f32()[head + t * hv]);
            const double bt = beta.f32()[head + t * hv];

            const float * krow = k.f32() + (kh + t * hk) * sv;
            const float * qrow = q.f32() + (qh + t * hq) * sv;
            const float * vrow = v.f32() + (head + t * hv) * sv;

            std::vector<double> da(sv), mqa(sv);
            for (uint64_t j = 0; j < sv; j++) {
                double mka = 0.0, mq = 0.0;
                for (uint64_t i = 0; i < sv; i++) {
                    const double sd = st[head * sv * sv + j * sv + i] * eg;
                    mka += sd * ((double) krow[i] * invn_v);
                    mq += sd * ((double) qrow[i] * invn_v);
                }
                da[j]  = ((double) vrow[j] - mka) * bt;
                mqa[j] = mq;
            }
            double kq = 0.0;
            for (uint64_t i = 0; i < sv; i++) {
                kq += ((double) krow[i] * invn_v) * ((double) qrow[i] * invn_v);
            }
            for (uint64_t j = 0; j < sv; j++) {
                for (uint64_t i = 0; i < sv; i++) {
                    const double ke = (double) krow[i] * invn_v;
                    st[head * sv * sv + j * sv + i] =
                        st[head * sv * sv + j * sv + i] * eg + ke * da[j];
                }
                ref_attn[j + (head + t * hv) * sv] = (da[j] * kq + mqa[j]) * inv_sqrt;
            }
        }
    }

    SimHarness harness;
    harness.in_defs.inputTensorNr = 7;
    harness.load_tensor(&harness.in_defs.inputTensors[0], q);
    harness.load_tensor(&harness.in_defs.inputTensors[1], k);
    harness.load_tensor(&harness.in_defs.inputTensors[2], v);
    harness.load_tensor(&harness.in_defs.inputTensors[3], beta);
    harness.load_tensor(&harness.in_defs.inputTensors[4], gate);
    harness.load_tensor(&harness.in_defs.inputTensors[5], s_in);
    harness.load_tensor(&harness.in_defs.inputTensors[6], invn);
    harness.in_defs.outputTensorNr = 2;
    harness.load_tensor(&harness.in_defs.outputTensors[0], attn);
    harness.load_tensor(&harness.in_defs.outputTensors[1], s_out);

    ASSERT_EQ(harness.instantiate(GGML_GAUDI2_KERNEL_GDN_BLOCK_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = {
        q.descriptor(), k.descriptor(), v.descriptor(), beta.descriptor(), gate.descriptor(),
        s_in.descriptor(), invn.descriptor(), attn.descriptor(), s_out.descriptor(),
    };
    harness.run(descs);

    const bool plant = plant_ref();
    for (uint64_t head = 0; head < hv; head++) {
        for (uint64_t t = 0; t < nt; t++) {
            for (uint64_t j = 0; j < sv; j++) {
                const double want = plant ? ref_attn[j + (head + t * hv) * sv] * 2.0 + 1.0
                                          : ref_attn[j + (head + t * hv) * sv];
                const double got  = attn.f32()[j + (head + t * hv) * sv];
                ASSERT_NEAR(got, want, 1e-4 * std::fabs(want) + 1e-5)
                    << "gdn_block_f32 attn head " << head << " token " << t << " row " << j;
            }
        }
        for (uint64_t i = 0; i < sv * sv; i++) {
            const double want = plant ? st[head * sv * sv + i] * 2.0 + 1.0
                                      : st[head * sv * sv + i];
            const double got  = s_out.f32()[head * sv * sv + i];
            ASSERT_NEAR(got, want, 1e-4 * std::fabs(want) + 1e-5)
                << "gdn_block_f32 state head " << head << " elem " << i;
        }
    }
}

}  // namespace

// the 27B shape: 128-wide state, 4 q/k heads
TEST(GdnBlockF32Gaudi2, Decode128)         { run_gdn_block_case(128, 4, 4, 4, 1); }
// head group of one: q/k rows shared by every v head
TEST(GdnBlockF32Gaudi2, Decode128GroupOne) { run_gdn_block_case(128, 1, 1, 2, 1); }
// tokens chain through the state (t > 0 reads what t-1 wrote)
TEST(GdnBlockF32Gaudi2, TwoTokens)         { run_gdn_block_case(128, 4, 4, 4, 2); }
// 64-wide state: the second 64-lane half is clamped padding (row block = 8)
TEST(GdnBlockF32Gaudi2, Decode64)          { run_gdn_block_case(64, 2, 2, 2, 1); }
