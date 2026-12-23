// kernels/tests/scale_f32_exact_test.cpp — h1443: sim twin for the bit-exact
// scalar multiply (kernels/scale_f32_exact_gaudi2.c).
//
//   out[i] = a[i] * s      (a {N} f32, s {1} f32, the GGML_OP_SCALE form)
// The ggml-cpu reference (ggml/src/ggml-cpu/ops.cpp ggml_vec_scale_f32) is one
// IEEE RNE f32 multiply per element; the reference expression here is the C
// `a[i] * s` compiled in this target with -ffp-contract=off. The scalar s is
// finite (the model forms use 0.25 = 1/hc = 1/kpool), so a NaN input has a
// single NaN operand and its quieted payload is fixed; every lane is compared
// bitwise with NO carve-out.
//
// The input set covers normal, subnormal (in and out: s = 0.25 makes every
// |a| < 2^-124 flush to +-0 in a plain TPC f32 multiply, which is why the
// shipped scale body is not bit-exact), +-0, +-inf, quiet and signaling NaN
// values, over the two admitted model widths (2048 mixed / 128 pooled) and
// tail widths that exercise v_u32_st_tnsr_partial.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_SCALE_F32_EXACT;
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
    0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x00000002u,
    0x00400000u, 0x80400000u, 0x007fffffu, 0x807fffffu,
    0x00800000u, 0x80800000u, 0x00800001u, 0x80800001u,
    0x3f800000u, 0xbf800000u, 0x3f800001u, 0xbf800001u, 0x40000000u, 0xc0000000u,
    0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u,
    0x7fc00000u, 0xffc00000u, 0x7fc00001u, 0xffc00001u, 0x7fc00002u, 0xffc00002u,
    0x7f800001u, 0xff800001u, 0x7f800002u, 0xff800002u,
};

void make_inputs(size_t n, std::vector<float> & a, uint32_t seed) {
    a.resize(n);
    uint32_t       s         = seed;
    uint32_t       exp_cycle = 0;
    const size_t   ns        = sizeof(k_specials) / sizeof(k_specials[0]);
    for (size_t i = 0; i < n; i++) {
        if (i < ns) {
            a[i] = from_bits(k_specials[i]);
        } else if ((i % 11) == 0) {
            a[i] = from_bits(k_specials[(i / 11 + seed) % ns]);
        } else if ((i % 11) == 1) {
            s         = s * 1664525u + 1013904223u;
            const uint32_t mant = (s >> 8) & 0x7fffffu;
            a[i] = from_bits(((s >> 31) << 31) | mant);  // subnormal magnitudes/random sign
        } else {
            s = s * 1664525u + 1013904223u;
            const uint32_t r = s;
            uint32_t       exp;
            if (exp_cycle < 256u) {
                exp = exp_cycle;  // every biased exponent 0..255
            } else if (((r >> 16) & 15u) < 8u) {
                exp = (r >> 24) % 123u;  // near zero: |a| < 2^-4
            } else {
                exp = (r >> 24) & 0xffu;  // full range
            }
            exp_cycle++;
            const uint32_t sgn = (r >> 31) << 31;
            a[i]               = from_bits(sgn | (exp << 23) | (r & 0x7fffffu));
        }
    }
}

void run_case(uint64_t n, uint32_t s_bits, uint32_t seed) {
    const float s_scalar = from_bits(s_bits);

    SimTensor in({n}, tpc_lib_api::DATA_F32);
    SimTensor s({1}, tpc_lib_api::DATA_F32);
    SimTensor out({n}, tpc_lib_api::DATA_F32);

    std::vector<float> av;
    make_inputs((size_t) n, av, seed);
    for (uint64_t i = 0; i < n; i++) {
        in.f32()[i] = av[(size_t) i];
    }
    s.f32()[0] = s_scalar;

    SimHarness h;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], in);
    h.load_tensor(&h.in_defs.inputTensors[1], s);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], out);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_SCALE_F32_EXACT), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { in.descriptor(), s.descriptor(), out.descriptor() };
    h.run(descs);

    const float ss   = s.f32()[0];
    size_t      mism = 0;
    for (uint64_t i = 0; i < n; i++) {
        const float want = in.f32()[i] * ss;
        if (!same_bits(out.f32()[i], want)) {
            if (mism < 4) {
                printf("[scale_f32_exact sim] n=%llu s=%08x a=0x%08x got=0x%08x want=0x%08x\n",
                       (unsigned long long) n, s_bits, *(uint32_t *) &in.f32()[i], *(uint32_t *) &out.f32()[i],
                       *(uint32_t *) &want);
            }
            mism++;
        }
    }
    printf("[scale_f32_exact sim] n=%llu s=0x%08x mismatches=%zu\n", (unsigned long long) n, s_bits, mism);
    ASSERT_EQ(mism, 0u) << "n=" << n << " s=0x" << std::hex << s_bits;
}

void run_case_count(uint64_t n, uint32_t s_bits, uint32_t seed) {
    ASSERT_EQ(n % 64, 0u) << "a full-width form";
    run_case(n, s_bits, seed);
}

}  // namespace

TEST(ScaleF32ExactGaudi2, ModelForms) {
    run_case_count(2048, 0x3e800000u, 0x1443A1u);  // mixed form {2048,1} x 0.25
    run_case_count(128, 0x3e800000u, 0x1443A2u);   // pooled-key form {128,1} x 0.25
}

TEST(ScaleF32ExactGaudi2, ScaleVariants) {
    run_case_count(2048, 0xbe800000u, 0x1443B1u);  // -0.25
    run_case_count(2048, 0x3f800000u, 0x1443B1u);  // 1.0
    run_case_count(2048, 0xbf800000u, 0x1443B1u);  // -1.0
    run_case_count(2048, 0x40000000u, 0x1443B1u);  // 2.0
    run_case_count(128, 0x00000001u, 0x1443B2u);   // min subnormal scalar
    run_case_count(128, 0x007fffffu, 0x1443B2u);   // max subnormal scalar
    run_case_count(128, 0x00800000u, 0x1443B2u);   // min normal scalar
    run_case_count(2048, 0x7f7fffffu, 0x1443B3u);  // FLT_MAX: overflow cases
    run_case_count(2048, 0x7f800000u, 0x1443B3u);  // +inf: 0*inf -> 0xffc00000
    run_case_count(2048, 0xff800000u, 0x1443B3u);  // -inf
}

TEST(ScaleF32ExactGaudi2, Tails) {
    run_case(1, 0x3e800000u, 0x1443C1u);
    run_case(63, 0x3e800000u, 0x1443C2u);
    run_case(65, 0x3e800000u, 0x1443C3u);
    run_case(130, 0x3e800000u, 0x1443C4u);
    run_case(257, 0x3e800000u, 0x1443C5u);
}
