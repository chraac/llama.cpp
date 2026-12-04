// kernels/tests/gated_delta_net_f32_rb16_test.cpp — h1269 executing-OUTPUT twin
// for gated_delta_net_f32_rb16_gaudi2, the 27B delta tower's register-blocked
// body (16 row blocks per head, GGML_GAUDI_GDN_KERNEL=ggml_gated_delta_net_f32_rb16).
//
// The reference is gated_delta_net_f32_test.cpp's double recurrence, chained
// over tokens. The row split does not change the arithmetic (rows are
// independent), so the same oracle pins the 16-block body:
//
//   S    *= exp(g[h,t])                (S stored transposed: M[j][i] = S[i][j])
//   d[j]  = (v[j,t] - M[j] . k[h,t]) * beta[h,t]
//   M[j] += d[j] * k[h,t]
//   out[j,h,t] = (M[j] . q[h,t]) / sqrt(S_v)
//
// Oracles:
//   1. that reference, in double, against the body's f32 lanes (rel 1e-4 /
//      abs 1e-5) -- a body that mis-split the rows, dropped the decay, or read
//      the wrong operand fails;
//   2. REGISTRATION: own glue id (94) instantiates a non-empty blob
//      byte-distinct from the shipped gated_delta_net_f32 body (id 33).
//
// BITE HOOK (SIM_PLANT_REF=1): the reference swaps the decay (g) and state
// (beta) operands per (head, token); their values differ, so the whole chain
// diverges and every comparator FAILs. The blob arm's distinctness assertion is
// inverted so it also fails. Unset restores.

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GATED_DELTA_NET_F32;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GATED_DELTA_NET_F32_RB16;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

bool plant_ref() {
    const char * p = getenv("SIM_PLANT_REF");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0;
}

// row stride in elements for a {SV, heads, tokens} operand
constexpr uint64_t qkv_pad = 24;  // a view's rows are wider than SV on the card

void run_rb16_case(uint64_t sv, uint64_t hq, uint64_t hk, uint64_t h, uint64_t nt, bool padded) {
    const uint64_t pad = padded ? qkv_pad : 0;
    const uint64_t qstride = sv + pad;

    SimTensor q({qstride, hq, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor k({qstride, hk, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor v({qstride, h, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor g({1, h, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor beta({1, h, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor s_in({sv, sv, h, 1}, tpc_lib_api::DATA_F32);
    SimTensor attn({sv * h * nt, 1, 1, 1}, tpc_lib_api::DATA_F32);
    SimTensor s_out({sv, sv, h, 1}, tpc_lib_api::DATA_F32);

    uint32_t seed = 0x52423136u;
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
        g.f32()[i] = -0.5f * (float) (i % 4);  // exp(g) in (0, 1]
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
            const uint64_t f  = head + t * h;
            const double   gv = plant ? (double) beta.f32()[f] : (double) g.f32()[f];
            const double   bv = plant ? (double) g.f32()[f] : (double) beta.f32()[f];
            const double   eg = std::exp(gv);

            for (uint64_t i = 0; i < sv * sv; i++) {
                st[head * sv * sv + i] *= eg;
            }

            const float * krow = k.f32() + (kh + t * hk) * qstride;
            const float * qrow = q.f32() + (qh + t * hq) * qstride;
            const float * vrow = v.f32() + (head + t * h) * qstride;

            std::vector<double> d(sv);
            for (uint64_t j = 0; j < sv; j++) {
                double dot = 0.0;
                for (uint64_t i = 0; i < sv; i++) {
                    dot += st[head * sv * sv + j * sv + i] * (double) krow[i];
                }
                d[j] = ((double) vrow[j] - dot) * bv;
                for (uint64_t i = 0; i < sv; i++) {
                    st[head * sv * sv + j * sv + i] += (double) krow[i] * d[j];
                }
            }
            for (uint64_t j = 0; j < sv; j++) {
                double dot = 0.0;
                for (uint64_t i = 0; i < sv; i++) {
                    dot += st[head * sv * sv + j * sv + i] * (double) qrow[i];
                }
                ref_attn[j + (head + t * h) * sv] = dot * inv_sqrt;
            }
        }
    }

    SimHarness harness;
    harness.in_defs.inputTensorNr = 6;
    harness.load_tensor(&harness.in_defs.inputTensors[0], q);
    harness.load_tensor(&harness.in_defs.inputTensors[1], k);
    harness.load_tensor(&harness.in_defs.inputTensors[2], v);
    harness.load_tensor(&harness.in_defs.inputTensors[3], g);
    harness.load_tensor(&harness.in_defs.inputTensors[4], beta);
    harness.load_tensor(&harness.in_defs.inputTensors[5], s_in);
    harness.in_defs.outputTensorNr = 2;
    harness.load_tensor(&harness.in_defs.outputTensors[0], attn);
    harness.load_tensor(&harness.in_defs.outputTensors[1], s_out);

    harness.in_defs.inputTensors[0].geometry.maxSizes[0] = sv;
    harness.in_defs.inputTensors[1].geometry.maxSizes[0] = sv;
    harness.in_defs.inputTensors[2].geometry.maxSizes[0] = sv;

    ASSERT_EQ(harness.instantiate(GGML_GAUDI2_KERNEL_GATED_DELTA_NET_F32_RB16),
              tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = {
        q.descriptor(), k.descriptor(), v.descriptor(), g.descriptor(), beta.descriptor(),
        s_in.descriptor(), attn.descriptor(), s_out.descriptor(),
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
    SimTensor g({1, h, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor beta({1, h, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor s_in({sv, sv, h, 1}, tpc_lib_api::DATA_F32);
    SimTensor attn({sv * h * nt, 1, 1, 1}, tpc_lib_api::DATA_F32);
    SimTensor s_out({sv, sv, h, 1}, tpc_lib_api::DATA_F32);
    SimHarness hh;
    hh.in_defs.inputTensorNr = 6;
    hh.load_tensor(&hh.in_defs.inputTensors[0], q);
    hh.load_tensor(&hh.in_defs.inputTensors[1], k);
    hh.load_tensor(&hh.in_defs.inputTensors[2], v);
    hh.load_tensor(&hh.in_defs.inputTensors[3], g);
    hh.load_tensor(&hh.in_defs.inputTensors[4], beta);
    hh.load_tensor(&hh.in_defs.inputTensors[5], s_in);
    hh.in_defs.outputTensorNr = 2;
    hh.load_tensor(&hh.in_defs.outputTensors[0], attn);
    hh.load_tensor(&hh.in_defs.outputTensors[1], s_out);
    EXPECT_EQ(hh.instantiate(id), tpc_lib_api::GLUE_SUCCESS) << "instantiate id " << id;
    const unsigned char * base = (const unsigned char *) hh.out_defs.kernel.kernelElf;
    return std::vector<unsigned char>(base, base + hh.out_defs.kernel.elfSize);
}

}  // namespace

TEST(GatedDeltaNetF32Rb16Gaudi2, Decode64) { run_rb16_case(64, 1, 1, 4, 1, false); }
TEST(GatedDeltaNetF32Rb16Gaudi2, TwoTokens128) { run_rb16_case(128, 4, 4, 6, 2, false); }
TEST(GatedDeltaNetF32Rb16Gaudi2, PaddedRows) { run_rb16_case(128, 2, 2, 4, 2, true); }

TEST(GatedDeltaNetF32Rb16Gaudi2, BlobDistinctFromShipped) {
    const std::vector<unsigned char> a   = blob_of(GGML_GAUDI2_KERNEL_GATED_DELTA_NET_F32_RB16);
    const std::vector<unsigned char> ref = blob_of(GGML_GAUDI2_KERNEL_GATED_DELTA_NET_F32);
    ASSERT_FALSE(a.empty()) << "empty rb16 blob (a refused instantiate)";
    ASSERT_FALSE(ref.empty()) << "empty shipped reference blob";
    ASSERT_GT(a.size(), 64u);
    if (plant_ref()) {
        EXPECT_TRUE(a == ref) << "PLANT: the rb16 and shipped delta blobs should be identical";
    } else {
        EXPECT_FALSE(a == ref) << "the rb16 blob is the shipped delta body's";
    }
}
