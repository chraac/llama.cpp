// kernels/tests/dsv4_hc_post_f32_test.cpp — h1441: sim twin for the fused
// hyper-connection combine (kernels/dsv4_hc_post_f32_gaudi2.c).
//
//   out[e, h, t] = residual[e, h, t] + x[e, t] * post[h, t]
// with the CPU's two roundings (vmulss then vaddss, not FMA):
// ggml-cpu/ops.cpp:11873/11881.  The reference is the C expression
// `float sum = xv * pv; sum += rv;` compiled in this target with
// -ffp-contract=off.  The bit-exact kernel reproduces the SSE operand order:
// mulss/addss take the left operand as destination, so with two NaN operands
// the left one's quiet payload wins (x*post: x; sum: prod); 0*inf and
// inf-inf give 0xffc00000.  The input set includes normal, subnormal (inputs
// and outputs), +-0, +-inf, quiet/signaling NaNs and exact cancellations.
// Cases: deployed decode (2048 x hc 4 x 1), prefill nt 3, a 64-lane tail
// (130 x hc 2 x 2), a specials-rich 64 x 16 x 1 table and 64 directed
// special-value triples.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_DSV4_HC_POST_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

bool same_bits(float a, float b) {
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}

float from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

const uint32_t k_specials[] = {
    0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x00400000u, 0x80400000u,
    0x007fffffu, 0x807fffffu, 0x00800000u, 0x80800000u, 0x3f800000u, 0xbf800000u,
    0x3f800001u, 0xbf800001u, 0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u,
    0x7fc00000u, 0xffc00000u, 0x7fc00001u, 0xffc00001u, 0x7fc00002u, 0xffc00002u,
    0x7f800001u, 0xff800001u, 0x7f800002u, 0xff800002u,
};

void make_special_rich(size_t n, std::vector<float> & v, uint32_t seed) {
    v.resize(n);
    uint32_t     s         = seed;
    uint32_t     exp_cycle = 0;
    const size_t ns        = sizeof(k_specials) / sizeof(k_specials[0]);
    for (size_t i = 0; i < n; i++) {
        if (i < ns) {
            v[i] = from_bits(k_specials[i]);
        } else if ((i % 11) == 0) {
            v[i] = from_bits(k_specials[(i / 11 + seed) % ns]);
        } else if ((i % 11) == 1) {
            s         = s * 1664525u + 1013904223u;
            const uint32_t mant = (s >> 8) & 0x7fffffu;
            v[i] = from_bits(((s >> 31) << 31) | mant);  // subnormals, random sign
        } else {
            s = s * 1664525u + 1013904223u;
            const uint32_t r = s;
            uint32_t       exp;
            if (exp_cycle < 256u) {
                exp = exp_cycle;  // every biased exponent 0..255
            } else if (((r >> 16) & 15u) < 8u) {
                exp = (r >> 24) % 123u;  // near zero: |v| < 2^-4
            } else {
                exp = (r >> 24) & 0xffu;  // full range (1e-6..1e3 and tiny included)
            }
            exp_cycle++;
            const uint32_t sgn = (r >> 31) << 31;
            v[i]               = from_bits(sgn | (exp << 23) | (r & 0x7fffffu));
        }
    }
}

void run_case_data(uint64_t ne, uint64_t hc, uint64_t nt, const char * tag, const std::vector<float> & xv,
                   const std::vector<float> & pv, const std::vector<float> & rv) {
    SimTensor x({ne, nt}, tpc_lib_api::DATA_F32);
    SimTensor post({hc, nt}, tpc_lib_api::DATA_F32);
    SimTensor residual({ne, hc, nt}, tpc_lib_api::DATA_F32);
    SimTensor out({ne, hc, nt}, tpc_lib_api::DATA_F32);

    for (size_t i = 0; i < xv.size(); i++) {
        x.f32()[i] = xv[i];
    }
    for (size_t i = 0; i < pv.size(); i++) {
        post.f32()[i] = pv[i];
    }
    for (size_t i = 0; i < rv.size(); i++) {
        residual.f32()[i] = rv[i];
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 3;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], post);
    h.load_tensor(&h.in_defs.inputTensors[2], residual);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], out);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_DSV4_HC_POST_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { x.descriptor(), post.descriptor(), residual.descriptor(),
                                                 out.descriptor() };
    h.run(descs);

    size_t mism = 0, m_norm = 0, m_sub = 0, m_nan = 0;
    for (uint64_t t = 0; t < nt; t++) {
        for (uint64_t hh = 0; hh < hc; hh++) {
            for (uint64_t e = 0; e < ne; e++) {
                const uint64_t oi = e + hh * ne + t * ne * hc;
                const float    xv_ = x.f32()[e + t * ne];
                const float    pv_ = post.f32()[hh + t * hc];
                const float    rv_ = residual.f32()[oi];
                float          sum = xv_ * pv_;
                sum += rv_;
                if (same_bits(out.f32()[oi], sum)) {
                    continue;
                }
                if (mism < 4) {
                    printf("[hc_post sim] %s ne=%llu hc=%llu nt=%llu e=%llu h=%llu t=%llu x=%08x p=%08x r=%08x got=%08x want=%08x\n",
                           tag, (unsigned long long) ne, (unsigned long long) hc, (unsigned long long) nt,
                           (unsigned long long) e, (unsigned long long) hh, (unsigned long long) t,
                           *(uint32_t *) &xv_, *(uint32_t *) &pv_, *(uint32_t *) &rv_,
                           *(uint32_t *) &out.f32()[oi], *(uint32_t *) &sum);
                }
                const uint32_t wb = *(uint32_t *) &sum;
                if ((wb & 0x7f800000u) == 0x7f800000u && (wb & 0x7fffffu) != 0) {
                    m_nan++;
                } else if ((wb & 0x7f800000u) == 0 && (wb & 0x7fffffu) != 0) {
                    m_sub++;
                } else {
                    m_norm++;
                }
                mism++;
            }
        }
    }
    printf("[hc_post sim] %s ne=%llu hc=%llu nt=%llu mismatches=%zu (normal=%zu subnormal=%zu nan=%zu)\n",
           tag, (unsigned long long) ne, (unsigned long long) hc, (unsigned long long) nt, mism, m_norm, m_sub, m_nan);
    ASSERT_EQ(mism, 0u) << tag;
}

void run_case(uint64_t ne, uint64_t hc, uint64_t nt, uint32_t seed) {
    std::vector<float> xv, pv, rv;
    make_special_rich((size_t) (ne * nt), xv, seed ^ 0x11u);
    make_special_rich((size_t) (hc * nt), pv, seed ^ 0x22u);
    make_special_rich((size_t) (ne * hc * nt), rv, seed ^ 0x33u);
    run_case_data(ne, hc, nt, "rich", xv, pv, rv);
}

}  // namespace

TEST(Dsv4HcPostF32Gaudi2, Decode2048x4x1) { run_case(2048, 4, 1, 0x1441A1u); }
TEST(Dsv4HcPostF32Gaudi2, Prefill2048x4x3) { run_case(2048, 4, 3, 0x1441A2u); }
TEST(Dsv4HcPostF32Gaudi2, Tail130x2x2) { run_case(130, 2, 2, 0x1441A3u); }
TEST(Dsv4HcPostF32Gaudi2, SpecialsTable64x16x1) { run_case(64, 16, 1, 0x1441A4u); }

TEST(Dsv4HcPostF32Gaudi2, DirectedSpecialCases) {
    // ne = 64, hc = 1, nt = 1: one 64-lane vector per run, once per special
    // scalar `post`, with x/residual cycling through the special class list
    // (normal, subnormal in/out, +-0, +-inf, quiet/signaling NaNs). This
    // covers both-NaN operand orders, 0*inf, inf-inf and exact cancellations.
    const uint32_t sp[] = { 0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x00400000u,
                            0x007fffffu, 0x00800000u, 0x3c318000u, 0x358637bdu, 0x3f800000u,
                            0xbf800000u, 0x3f800001u, 0x447a0000u, 0x7f7fffffu, 0x7f800000u,
                            0xff800000u, 0x7fc00001u, 0x7fc00002u, 0x7f800001u, 0x7f800002u };
    const int ns = (int) (sizeof(sp) / sizeof(sp[0]));
    std::vector<float> xv(64), rv(64);
    for (int i = 0; i < 64; i++) {
        xv[i] = from_bits(sp[(i % ns)]);
        rv[i] = from_bits(sp[(i * 7 + 9) % ns]);
    }
    // explicit lanes: subnormal product/residual combinations and cancellation
    xv[0] = from_bits(0x00800000u); rv[0] = from_bits(0x00000000u);
    xv[1] = from_bits(0x00400000u); rv[1] = from_bits(0x00000000u);
    xv[2] = from_bits(0x00000001u); rv[2] = from_bits(0x00000002u);
    xv[3] = from_bits(0x3f800000u); rv[3] = from_bits(0xbf800000u);
    xv[4] = from_bits(0x80000000u); rv[4] = from_bits(0x80000000u);
    for (int k = 0; k < ns; k++) {
        std::vector<float> pv(1, from_bits(sp[k]));
        run_case_data(64, 1, 1, "directed", xv, pv, rv);
    }
}
