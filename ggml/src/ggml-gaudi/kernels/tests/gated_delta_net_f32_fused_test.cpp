// kernels/tests/gated_delta_net_f32_fused_test.cpp — h1269 executing-OUTPUT twin
// for gated_delta_net_f32_fused_gaudi2, the fused GDN block body the block
// dispatch picks (h401/h392; GGML_GAUDI_GDN_KERNEL=ggml_gated_delta_net_f32_fused,
// gaudi-ops.cpp gdn_blk_desc).
//
// Operand order (positional, the block's descriptor):
//   q {S_v,H_q,T} RAW, k {S_v,H_k,T} RAW, v {S_v,H,T}, beta {1,H,T},
//   gate {1,H,T}, s_in {S_v,S_v,H}, invn {1}; out attn {S_v*H*T} flat, s_out.
//
// The body folds the graph's two SCALEs into itself: q and k are multiplied by
// invn = 1/sqrt(S_v) before the recurrence. The reference is the base test's
// double recurrence with q_eff = q_raw * invn and k_eff = k_raw * invn, chained
// over tokens (2 row blocks per head, rows independent).
//
// Oracles:
//   1. that reference (rel 1e-4 / abs 1e-5) -- a body that dropped a delta
//      term, mis-scaled q/k, or read beta/gate in the wrong order fails;
//   2. REGISTRATION: own glue id (95) instantiates a non-empty blob
//      byte-distinct from the block tower gdn_block_f32 (id 43).
//
// BITE HOOK (SIM_PLANT_REF=1): the reference DROPS the state update for row 0
// of every head/token (one delta term); the state and attn diverge, so every
// comparator FAILs. The blob arm's distinctness assertion is inverted.

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GATED_DELTA_NET_F32_FUSED;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GDN_BLOCK_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

bool plant_ref() {
    const char * p = getenv("SIM_PLANT_REF");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0;
}

constexpr uint64_t qkv_pad = 24;  // a view's rows are wider than SV on the card

void run_fused_case(uint64_t sv, uint64_t hq, uint64_t hk, uint64_t h, uint64_t nt, bool padded) {
    const uint64_t pad = padded ? qkv_pad : 0;
    const uint64_t qstride = sv + pad;

    SimTensor q({qstride, hq, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor k({qstride, hk, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor v({qstride, h, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor beta({1, h, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor gate({1, h, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor s_in({sv, sv, h, 1}, tpc_lib_api::DATA_F32);
    SimTensor invn({1, 1, 1, 1}, tpc_lib_api::DATA_F32);
    SimTensor attn({sv * h * nt, 1, 1, 1}, tpc_lib_api::DATA_F32);
    SimTensor s_out({sv, sv, h, 1}, tpc_lib_api::DATA_F32);

    const float invn_f = 1.0f / std::sqrt((float) sv);
    invn.f32()[0] = invn_f;

    uint32_t seed = 0x46555344u;
    for (uint64_t i = 0; i < q.data.size() / sizeof(float); i++) {
        q.f32()[i] = 0.5f * simtest::lcg_f32(seed);
    }
    for (uint64_t i = 0; i < k.data.size() / sizeof(float); i++) {
        k.f32()[i] = 0.5f * simtest::lcg_f32(seed);
    }
    for (uint64_t i = 0; i < v.data.size() / sizeof(float); i++) {
        v.f32()[i] = 2.0f * simtest::lcg_f32(seed);
    }
    for (uint64_t i = 0; i < h * nt; i++) {
        gate.f32()[i] = -0.5f * (float) (i % 4);  // exp(gate) in (0, 1]
        beta.f32()[i] = 0.25f + 0.75f * (float) (i % 3) / 2.0f;
    }
    for (uint64_t i = 0; i < sv * sv * h; i++) {
        s_in.f32()[i] = 1.5f * simtest::lcg_f32(seed);
    }

    // reference, in place over a dense [i + j*sv + head*sv*sv] state
    std::vector<double> st(sv * sv * h);
    for (uint64_t i = 0; i < sv * sv * h; i++) {
        st[i] = s_in.f32()[i];
    }
    std::vector<double> ref_attn(sv * h * nt);

    const bool   plant    = plant_ref();
    const double inv_sqrt = 1.0 / std::sqrt((double) sv);
    for (uint64_t head = 0; head < h; head++) {
        const uint64_t qh = head % hq;
        const uint64_t kh = head % hk;
        for (uint64_t t = 0; t < nt; t++) {
            const double eg = std::exp((double) gate.f32()[head + t * h]);
            const double bt = beta.f32()[head + t * h];

            for (uint64_t i = 0; i < sv * sv; i++) {
                st[head * sv * sv + i] *= eg;
            }

            // the body applies the graph's SCALE factor to the raw q/k
            const float * krow = k.f32() + (kh + t * hk) * qstride;
            const float * qrow = q.f32() + (qh + t * hq) * qstride;
            const float * vrow = v.f32() + (head + t * h) * qstride;

            std::vector<double> d(sv);
            for (uint64_t j = 0; j < sv; j++) {
                double dot = 0.0;
                for (uint64_t i = 0; i < sv; i++) {
                    dot += st[head * sv * sv + j * sv + i] *
                           ((double) krow[i] * (double) invn_f);
                }
                d[j] = ((double) vrow[j] - dot) * bt;
                if (plant && j == 0) {
                    continue;  // drop one delta term (the state update)
                }
                for (uint64_t i = 0; i < sv; i++) {
                    st[head * sv * sv + j * sv + i] +=
                        ((double) krow[i] * (double) invn_f) * d[j];
                }
            }
            for (uint64_t j = 0; j < sv; j++) {
                double dot = 0.0;
                for (uint64_t i = 0; i < sv; i++) {
                    dot += st[head * sv * sv + j * sv + i] *
                           ((double) qrow[i] * (double) invn_f);
                }
                ref_attn[j + (head + t * h) * sv] = dot * inv_sqrt;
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

    harness.in_defs.inputTensors[0].geometry.maxSizes[0] = sv;
    harness.in_defs.inputTensors[1].geometry.maxSizes[0] = sv;
    harness.in_defs.inputTensors[2].geometry.maxSizes[0] = sv;

    ASSERT_EQ(harness.instantiate(GGML_GAUDI2_KERNEL_GATED_DELTA_NET_F32_FUSED),
              tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = {
        q.descriptor(), k.descriptor(), v.descriptor(), beta.descriptor(), gate.descriptor(),
        s_in.descriptor(), invn.descriptor(), attn.descriptor(), s_out.descriptor(),
    };
    descs[0].dimDescriptors[0].size = (uint32_t) sv;
    descs[1].dimDescriptors[0].size = (uint32_t) sv;
    descs[2].dimDescriptors[0].size = (uint32_t) sv;
    harness.run(descs);

    for (uint64_t head = 0; head < h; head++) {
        for (uint64_t t = 0; t < nt; t++) {
            for (uint64_t j = 0; j < sv; j++) {
                const double want = ref_attn[j + (head + t * h) * sv];
                const double got  = attn.f32()[j + (head + t * h) * sv];
                ASSERT_NEAR(got, want, 1e-4 * std::fabs(want) + 1e-5)
                    << "attn head " << head << " token " << t << " row " << j;
            }
        }
        for (uint64_t i = 0; i < sv * sv; i++) {
            const double want = st[head * sv * sv + i];
            const double got  = s_out.f32()[head * sv * sv + i];
            ASSERT_NEAR(got, want, 1e-4 * std::fabs(want) + 1e-5)
                << "state head " << head << " elem " << i;
        }
    }
}

std::vector<unsigned char> blob_of(uint32_t id) {
    constexpr uint64_t sv = 64, h = 4, nt = 1;
    SimTensor q({sv, 1, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor k({sv, 1, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor v({sv, h, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor beta({1, h, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor gate({1, h, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor s_in({sv, sv, h, 1}, tpc_lib_api::DATA_F32);
    SimTensor invn({1, 1, 1, 1}, tpc_lib_api::DATA_F32);
    SimTensor attn({sv * h * nt, 1, 1, 1}, tpc_lib_api::DATA_F32);
    SimTensor s_out({sv, sv, h, 1}, tpc_lib_api::DATA_F32);
    SimHarness hh;
    hh.in_defs.inputTensorNr = 7;
    hh.load_tensor(&hh.in_defs.inputTensors[0], q);
    hh.load_tensor(&hh.in_defs.inputTensors[1], k);
    hh.load_tensor(&hh.in_defs.inputTensors[2], v);
    hh.load_tensor(&hh.in_defs.inputTensors[3], beta);
    hh.load_tensor(&hh.in_defs.inputTensors[4], gate);
    hh.load_tensor(&hh.in_defs.inputTensors[5], s_in);
    hh.load_tensor(&hh.in_defs.inputTensors[6], invn);
    hh.in_defs.outputTensorNr = 2;
    hh.load_tensor(&hh.in_defs.outputTensors[0], attn);
    hh.load_tensor(&hh.in_defs.outputTensors[1], s_out);
    EXPECT_EQ(hh.instantiate(id), tpc_lib_api::GLUE_SUCCESS) << "instantiate id " << id;
    const unsigned char * base = (const unsigned char *) hh.out_defs.kernel.kernelElf;
    return std::vector<unsigned char>(base, base + hh.out_defs.kernel.elfSize);
}

}  // namespace

TEST(GatedDeltaNetF32FusedGaudi2, Decode64) { run_fused_case(64, 1, 1, 4, 1, false); }
TEST(GatedDeltaNetF32FusedGaudi2, TwoTokens128) { run_fused_case(128, 4, 4, 6, 2, false); }
TEST(GatedDeltaNetF32FusedGaudi2, PaddedRows) { run_fused_case(128, 2, 2, 4, 2, true); }

TEST(GatedDeltaNetF32FusedGaudi2, BlobDistinctFromBlock) {
    const std::vector<unsigned char> a   = blob_of(GGML_GAUDI2_KERNEL_GATED_DELTA_NET_F32_FUSED);
    const std::vector<unsigned char> ref = blob_of(GGML_GAUDI2_KERNEL_GDN_BLOCK_F32);
    ASSERT_FALSE(a.empty()) << "empty fused blob (a refused instantiate)";
    ASSERT_FALSE(ref.empty()) << "empty block reference blob";
    ASSERT_GT(a.size(), 64u);
    if (plant_ref()) {
        EXPECT_TRUE(a == ref) << "PLANT: the fused and block GDN blobs should be identical";
    } else {
        EXPECT_FALSE(a == ref) << "the fused blob is the block tower body's";
    }
}
