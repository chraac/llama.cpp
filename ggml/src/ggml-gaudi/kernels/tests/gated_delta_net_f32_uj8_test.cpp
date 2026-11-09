// kernels/tests/gated_delta_net_f32_uj8_test.cpp — sim golden-value test for
// gated_delta_net_f32_uj8_gaudi2 (h139).
//
// This is a byte-for-byte mirror of gated_delta_net_f32_test.cpp: same four
// cases, same CPU reference and tolerance, same descriptors -- only the kernel
// enum differs. Its job is twofold:
//   * prove the unroll-8 body is numerically identical to the shipped 2-row
//     body (the two binaries must both pass the same reference);
//   * let the sim's printed cycle lines be compared directly. h21 measured the
//     unroll-8 form at 327,810 cycles vs 371,206 for the shipped body on this
//     index space (11.8 % fewer).
//
// The kernel must reproduce the CPU reference (state plane updated in place per
// token: decay, delta rule, output dot), chain tokens through the new state,
// use head h % H_q of q/k for a query/key group narrower than v's heads, and
// read the operand rows through their descriptor strides (they are views of the
// conv output with padded rows on the card).
//
// Reference in double; the kernel reduces in f32 lanes, so tolerance is
// rel 1e-4 / abs 1e-5.

#include <cmath>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GATED_DELTA_NET_F32_UJ8;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

// row stride in elements for a {SV, heads, tokens} operand
constexpr uint64_t qkv_pad = 24;  // a view's rows are wider than SV on the card

void run_gdn_case(uint64_t sv, uint64_t hq, uint64_t hk, uint64_t h, uint64_t nt, bool padded) {
    const uint64_t pad = padded ? qkv_pad : 0;
    const uint64_t qstride = sv + pad;  // elements between adjacent head rows

    SimTensor q({qstride, hq, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor k({qstride, hk, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor v({qstride, h, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor g({1, h, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor beta({1, h, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor s_in({sv, sv, h, 1}, tpc_lib_api::DATA_F32);
    // h41: attn is a flat plane -- the kernel's scalar store honours only dim0
    // of its address, so the descriptor production builds is {sv*h*nt}
    SimTensor attn({sv * h * nt, 1, 1, 1}, tpc_lib_api::DATA_F32);
    SimTensor s_out({sv, sv, h, 1}, tpc_lib_api::DATA_F32);

    uint32_t seed = 0x47444E31u;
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

    const double inv_sqrt = 1.0 / std::sqrt((double) sv);
    for (uint64_t head = 0; head < h; head++) {
        const uint64_t qh = head % hq;
        const uint64_t kh = head % hk;
        for (uint64_t t = 0; t < nt; t++) {
            const double eg = std::exp((double) g.f32()[head + t * h]);
            const double bt = beta.f32()[head + t * h];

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
                d[j] = ((double) vrow[j] - dot) * bt;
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

    // the operand rows are SV wide; their head/token strides stay padded
    harness.in_defs.inputTensors[0].geometry.maxSizes[0] = sv;
    harness.in_defs.inputTensors[1].geometry.maxSizes[0] = sv;
    harness.in_defs.inputTensors[2].geometry.maxSizes[0] = sv;

    ASSERT_EQ(harness.instantiate(GGML_GAUDI2_KERNEL_GATED_DELTA_NET_F32_UJ8), tpc_lib_api::GLUE_SUCCESS);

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

}  // namespace

// the 27B shape: 128-wide state, 16 q/k heads feeding 48 v heads
TEST(GatedDeltaNetF32Uj8Gaudi2, Decode128) { run_gdn_case(128, 16, 16, 48, 1, false); }
// head group of one: q/k rows are shared by every v head
TEST(GatedDeltaNetF32Uj8Gaudi2, Decode64Broadcast) { run_gdn_case(64, 1, 1, 4, 1, false); }
// tokens chain through the state (t > 0 reads what t-1 wrote)
TEST(GatedDeltaNetF32Uj8Gaudi2, TwoTokens) { run_gdn_case(128, 4, 4, 6, 2, false); }
// padded operand rows: the views of the conv output do not pack heads densely
TEST(GatedDeltaNetF32Uj8Gaudi2, PaddedRows) { run_gdn_case(128, 2, 2, 4, 2, true); }
