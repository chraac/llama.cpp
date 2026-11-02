// kernels/tests/gdn_block_f32_test.cpp — sim golden-value test for
// gdn_block_f32_gaudi2.
//
// The block is the whole qwen3.5 delta-net tower in one launch: it reads the
// tower's RAW projections and computes sigmoid(beta), softplus(alpha+dt)*a,
// the q/k L2 factor, the gated delta recurrence and both writes. The shipped
// dispatch feeds it the PRE-NORMED q/k (the RMS_NORM stays on the CPU for the
// strided conv view) with epsn < 0, so the kernel applies only the SCALE
// factor -- that is the form tested here.
//
// Reference in double; the kernel reduces in f32 lanes, so tolerance is
// rel 1e-4 / abs 1e-5.

#include <cmath>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GDN_BLOCK_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

constexpr uint64_t qkv_pad = 24;  // a conv-output view's rows are wider than SV

void run_block_case(uint64_t sv, uint64_t hq, uint64_t hk, uint64_t h, uint64_t nt, bool padded) {
    const uint64_t pad      = padded ? qkv_pad : 0;
    const uint64_t qstride  = sv + pad;
    const double   eps      = 1e-5;
    const double   inv_n    = 1.0 / std::sqrt((double) sv);
    const double   inv_sqrt = inv_n;

    // raw conv-output views
    SimTensor q_raw({qstride, hq, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor k_raw({qstride, hk, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor v({qstride, h, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor beta_raw({1, h, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor alpha({h, nt, 1, 1}, tpc_lib_api::DATA_F32);
    SimTensor dt({h, 1, 1, 1}, tpc_lib_api::DATA_F32);
    SimTensor amul({h, 1, 1, 1}, tpc_lib_api::DATA_F32);
    SimTensor s_in({sv, sv, h, 1}, tpc_lib_api::DATA_F32);
    SimTensor epsn({1}, tpc_lib_api::DATA_F32);
    SimTensor invn({1}, tpc_lib_api::DATA_F32);
    SimTensor attn({sv, h, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor s_out({sv, sv, h, 1}, tpc_lib_api::DATA_F32);

    uint32_t seed = 0x47444E42u;
    for (size_t i = 0; i < q_raw.data.size() / sizeof(float); i++) {
        q_raw.f32()[i] = 0.5f * simtest::lcg_f32(seed);
    }
    for (size_t i = 0; i < k_raw.data.size() / sizeof(float); i++) {
        k_raw.f32()[i] = 0.5f * simtest::lcg_f32(seed);
    }
    for (size_t i = 0; i < v.data.size() / sizeof(float); i++) {
        v.f32()[i] = 2.0f * simtest::lcg_f32(seed);
    }
    for (uint64_t i = 0; i < h * nt; i++) {
        beta_raw.f32()[i] = 2.0f * simtest::lcg_f32(seed);
        alpha.f32()[i]    = 1.0f * simtest::lcg_f32(seed);
    }
    for (uint64_t i = 0; i < h; i++) {
        dt.f32()[i]   = -1.0f - 0.25f * (float) (i % 3);
        amul.f32()[i] = -0.5f - 0.1f * (float) i;
    }
    for (uint64_t i = 0; i < sv * sv * h; i++) {
        s_in.f32()[i] = 1.5f * simtest::lcg_f32(seed);
    }

    // ---- host side of the tower: the CPU RMS_NORM (+ the SCALE the kernel
    //      applies itself). q_pre/k_pre are what the dispatch binds.
    auto build_pre = [&](SimTensor & raw, uint64_t heads, SimTensor & pre) {
        for (uint64_t hh = 0; hh < heads; hh++) {
            for (uint64_t t = 0; t < nt; t++) {
                float * row = raw.f32() + (hh + t * heads) * qstride;
                double  ssq = 0.0;
                for (uint64_t i = 0; i < sv; i++) {
                    ssq += (double) row[i] * (double) row[i];
                }
                const double rms = std::sqrt(ssq / (double) sv + eps / (double) sv);
                float * out      = pre.f32() + (hh + t * heads) * qstride;
                for (uint64_t i = 0; i < sv; i++) {
                    out[i] = (float) ((double) row[i] / rms);
                }
            }
        }
    };
    SimTensor q_pre({qstride, hq, nt, 1}, tpc_lib_api::DATA_F32);
    SimTensor k_pre({qstride, hk, nt, 1}, tpc_lib_api::DATA_F32);
    build_pre(q_raw, hq, q_pre);
    build_pre(k_raw, hk, k_pre);

    epsn.f32()[0] = -1.0f;          // pre-normed form: no norm inside the block
    invn.f32()[0] = (float) inv_n;  // the SCALE factor it still applies

    // ---- reference -----------------------------------------------------
    std::vector<double> st(sv * sv * h);
    for (uint64_t i = 0; i < sv * sv * h; i++) {
        st[i] = s_in.f32()[i];
    }
    std::vector<double> ref_attn(sv * h * nt);

    for (uint64_t head = 0; head < h; head++) {
        const uint64_t qh = head % hq;
        const uint64_t kh = head % hk;
        for (uint64_t t = 0; t < nt; t++) {
            const double alb = (double) alpha.f32()[head + t * h] + (double) dt.f32()[head];
            const double sp  = alb > 0 ? alb + std::log1p(std::exp(-alb))
                                       : std::log1p(std::exp(alb));
            const double eg  = std::exp(sp * (double) amul.f32()[head]);
            const double bt  = 1.0 / (1.0 + std::exp(-(double) beta_raw.f32()[head + t * h]));

            for (uint64_t i = 0; i < sv * sv; i++) {
                st[head * sv * sv + i] *= eg;
            }

            const float * krow = k_pre.f32() + (kh + t * hk) * qstride;
            const float * qrow = q_pre.f32() + (qh + t * hq) * qstride;
            const float * vrow = v.f32() + (head + t * h) * qstride;

            std::vector<double> d(sv);
            for (uint64_t j = 0; j < sv; j++) {
                double dot = 0.0;
                for (uint64_t i = 0; i < sv; i++) {
                    dot += st[head * sv * sv + j * sv + i] * ((double) krow[i] * inv_n);
                }
                d[j] = ((double) vrow[j] - dot) * bt;
                for (uint64_t i = 0; i < sv; i++) {
                    st[head * sv * sv + j * sv + i] += ((double) krow[i] * inv_n) * d[j];
                }
            }
            for (uint64_t j = 0; j < sv; j++) {
                double dot = 0.0;
                for (uint64_t i = 0; i < sv; i++) {
                    dot += st[head * sv * sv + j * sv + i] * ((double) qrow[i] * inv_n);
                }
                ref_attn[j + (head + t * h) * sv] = dot * inv_sqrt;
            }
        }
    }

    SimHarness harness;
    harness.in_defs.inputTensorNr = 10;
    harness.load_tensor(&harness.in_defs.inputTensors[0], q_pre);
    harness.load_tensor(&harness.in_defs.inputTensors[1], k_pre);
    harness.load_tensor(&harness.in_defs.inputTensors[2], v);
    harness.load_tensor(&harness.in_defs.inputTensors[3], beta_raw);
    harness.load_tensor(&harness.in_defs.inputTensors[4], alpha);
    harness.load_tensor(&harness.in_defs.inputTensors[5], dt);
    harness.load_tensor(&harness.in_defs.inputTensors[6], amul);
    harness.load_tensor(&harness.in_defs.inputTensors[7], s_in);
    harness.load_tensor(&harness.in_defs.inputTensors[8], epsn);
    harness.load_tensor(&harness.in_defs.inputTensors[9], invn);
    harness.in_defs.outputTensorNr = 2;
    harness.load_tensor(&harness.in_defs.outputTensors[0], attn);
    harness.load_tensor(&harness.in_defs.outputTensors[1], s_out);

    // the operand rows are SV wide; their head/token strides stay padded
    harness.in_defs.inputTensors[0].geometry.maxSizes[0] = sv;
    harness.in_defs.inputTensors[1].geometry.maxSizes[0] = sv;
    harness.in_defs.inputTensors[2].geometry.maxSizes[0] = sv;

    ASSERT_EQ(harness.instantiate(GGML_GAUDI2_KERNEL_GDN_BLOCK_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = {
        q_pre.descriptor(), k_pre.descriptor(), v.descriptor(),  beta_raw.descriptor(),
        alpha.descriptor(), dt.descriptor(),    amul.descriptor(), s_in.descriptor(),
        epsn.descriptor(),  invn.descriptor(),  attn.descriptor(), s_out.descriptor(),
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

// the 27B shape: 128-wide state, a q/k head group narrower than v's heads
TEST(GdnBlockF32Gaudi2, Decode128) { run_block_case(128, 4, 4, 6, 1, false); }
// 64-wide state, head group of one
TEST(GdnBlockF32Gaudi2, Decode64Broadcast) { run_block_case(64, 1, 1, 4, 1, false); }
// tokens chain through the state (t > 0 reads what t-1 wrote)
TEST(GdnBlockF32Gaudi2, TwoTokens) { run_block_case(128, 4, 4, 6, 2, false); }
// a prefill-length chain: the state must survive every intermediate token
TEST(GdnBlockF32Gaudi2, FourTokens) { run_block_case(128, 4, 4, 6, 4, false); }
TEST(GdnBlockF32Gaudi2, SevenTokens) { run_block_case(128, 4, 4, 6, 7, false); }
// padded operand rows: the views of the conv output do not pack heads densely
TEST(GdnBlockF32Gaudi2, PaddedRows) { run_block_case(128, 2, 2, 4, 2, true); }
