// kernels/tests/sigmoid_exact_f32_test.cpp — h1440: sim twin for the bit-exact
// f32 sigmoid (kernels/sigmoid_exact_f32_gaudi2.c + sigmoid_exact.h).
//
// y = 1.f / (1.f + expf(-x)) bit-identical to the CPU reference
// (ggml-cpu/unary-ops.cpp op_sigmoid with glibc 2.39 expf, x86-64 AVX2+FMA),
// for EVERY input in the set: normal results, subnormal results (x in the
// ~(-88.7228, -87.3365) band), +-0, +-inf, NaN (the CPU result for a NaN input
// x is quiet(-x) = sign-flipped payload with quiet bit 0x00400000 set; x86 SSE
// propagates the -x NaN operand through expf, 1+ and 1/), subnormal inputs and
// the +-88.72 / +-103.97 edges.  The test runs the ELF in the TPC simulator at
// the deployed element counts (8192 hc_gate, 4096 z gate, 32 beta gate) and
// tail widths (64, 65, 257).
//
// The libtpcsim f32 vector unit flushes subnormal arithmetic results to zero
// and canonicalises NaN results to 0x7fffffff, while the tensor-unit loads
// and stores are bit-preserving (v_f32/v_u32 load/store keep every bit).  The
// control below was re-run with the SHIPPED mul_f32 ELF (tpc-clang 2.7.33,
// -march=gaudi2 -O2, simulator 1.24.2) and is the reason the sigmoid body
// computes its result bits explicitly (subnormal mantissa as an integer, NaN
// as quiet(-x)) and stores through v_u32_st_tnsr:
//
//   a=0x00800000 b=0x3f000000  CPU=0x00400000  sim=0x00000000  (subnormal out)
//   a=0x00400000 b=0x40000000  CPU=0x00800000  sim=0x00000000  (subnormal in)
//   a=0x3f000000 b=0x00800000  CPU=0x00400000  sim=0x00000000  (subnormal out)
//   a=0x7fc00000 b=0x3f800000  CPU=0x7fc00000  sim=0x7fffffff  (NaN canonical)
//   a=0x7f800001 b=0x3f800000  CPU=0x7fc00001  sim=0x7fffffff  (sNaN canonical)
//   a=0x3f800000 b=0xbf800000  CPU=0xbf800000  sim=0xbf800000  (normal control)
//
// Intrinsic semantics pinned in the simulator with small probe kernels (the
// host twin shim must match these):
//   v_f32_nearbyint_b SW_RD   : 2.5->2, -2.5->-3, 1.5->1, -1.5->-2, 0.5->0,
//                               -0.5->-1, -0.03125->-1, 3.7->3, -3.7->-4
//   v_f32_nearbyint_b SW_RHNE : 2.5->2, -2.5->-2, 1.5->2, -1.5->-2, 0.5->0,
//                               -0.5->-0, 3.7->4, -3.7->-4
//   v_f32_extract_exp_b(x, 0) : unbiased floor(log2) for normal values
//                               (2.5->1, 1.5->0, 0.5->-1, -0.03125->-5);
//                               zero/subnormal->-127; inf/NaN->128
//     with SW_BIASED (sw=1)   : the biased exponent (normal: 127/128/126/122;
//                               zero/subnormal->0; inf/NaN->255)
//   v_f32_sel_{less,grt,eq}_f32_b(a, b, c, d) = (a <op> b) ? c : d, with any
//     NaN comparison false (so NaN selects d).
// A host shim that ignored the NEARBYINT SW_RD switch (using round-to-nearest
// for sig_round53/sig_rn24's floor) reads kd = -1 as qexp = 0, i.e. table
// index -1, and mismatches on small |x| (e.g. x=0x3c318000).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_SIGMOID_EXACT_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

float from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

bool same_bits(float a, float b) {
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}

const uint32_t k_specials[] = {
    0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007fffffu, 0x807fffffu,
    0x00800000u, 0x80800000u, 0x7f800000u, 0xff800000u,
    0x7fc00000u, 0xffc00000u, 0x7fc00001u, 0xffc00001u, 0x7fc12345u, 0xffc12345u,
    0x7f800001u, 0xff800001u, 0x7f800123u, 0xff800123u,
    0x42b17217u, 0x42b17218u, 0x42b17219u, 0xc2b17217u, 0xc2b17218u, 0xc2b17219u,
    0x42cff1b4u, 0x42cff1b5u, 0x42cff1b6u, 0xc2cff1b4u, 0xc2cff1b5u, 0xc2cff1b6u,
};

// Input set: the special table, the subnormal-result band around -88, and
// random values that sweep EVERY biased exponent 0..255 (255 = inf/NaN bit
// patterns included), with extra density near zero (biased exponent 0..122,
// |x| < 2^-4) so the model's common gate magnitudes and the subnormal inputs
// are covered. The larger shapes (4096/8192) contain more than 256 random
// slots, so every biased exponent appears in each of them.
std::vector<float> make_input(uint64_t n, uint32_t seed) {
    std::vector<float> v((size_t) n);
    uint32_t           s         = seed;
    uint32_t           exp_cycle = 0;
    const uint64_t     ns        = sizeof(k_specials) / sizeof(k_specials[0]);
    for (uint64_t i = 0; i < n; i++) {
        if (i < ns) {
            v[(size_t) i] = from_bits(k_specials[i]);
        } else if ((i % 13) == 0) {
            v[(size_t) i] = from_bits(k_specials[(i / 13 + seed) % ns]);
        } else if ((i % 13) == 1) {
            // the subnormal-result band around -88 (+- a few ulps in the mantissa)
            s = s * 1664525u + 1013904223u;
            const uint32_t mant = (s >> 8) % 0x40000u;
            v[(size_t) i]      = from_bits(0xc2b00000u | mant);
        } else {
            s = s * 1664525u + 1013904223u;
            const uint32_t r   = s;
            uint32_t       exp;
            if (exp_cycle < 256u) {
                exp = exp_cycle;  // every biased exponent 0..255
            } else if (((r >> 16) & 15u) < 8u) {
                exp = (r >> 24) % 123u;  // extra density near zero, |x| < 2^-4
            } else {
                exp = (r >> 24) & 0xffu;  // full range, including 255
            }
            exp_cycle++;
            const uint32_t sgn = (r >> 31) << 31;
            v[(size_t) i]      = from_bits(sgn | (exp << 23) | (r & 0x7fffffu));
        }
    }
    return v;
}

void run_case(uint64_t n, uint32_t seed) {
    SimTensor a({n}, tpc_lib_api::DATA_F32);
    SimTensor o({n}, tpc_lib_api::DATA_F32);

    const std::vector<float> inv = make_input(n, seed);
    for (uint64_t i = 0; i < n; i++) {
        a.f32()[i] = inv[(size_t) i];
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 1;
    h.load_tensor(&h.in_defs.inputTensors[0], a);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_SIGMOID_EXACT_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { a.descriptor(), o.descriptor() };
    h.run(descs);

    size_t mism = 0, m_norm = 0, m_sub = 0, m_nan = 0;
    for (uint64_t i = 0; i < n; i++) {
        const float x    = a.f32()[i];
        const float want = 1.0f / (1.0f + expf(-x));
        if (same_bits(o.f32()[i], want)) {
            continue;
        }
        if (mism < 4) {
            printf("[sigmoid_exact sim] n=%llu x=0x%08x got=0x%08x want=0x%08x\n", (unsigned long long) n,
                   *(uint32_t *) &x, *(uint32_t *) &o.f32()[i], *(uint32_t *) &want);
        }
        const uint32_t wb = *(uint32_t *) &want;
        if ((wb & 0x7f800000u) == 0x7f800000u && (wb & 0x7fffffu) != 0) {
            m_nan++;
        } else if ((wb & 0x7f800000u) == 0 && (wb & 0x7fffffu) != 0) {
            m_sub++;
        } else {
            m_norm++;
        }
        mism++;
    }
    printf("[sigmoid_exact sim] n=%llu mismatches=%zu (normal=%zu subnormal=%zu nan=%zu)\n", (unsigned long long) n,
           mism, m_norm, m_sub, m_nan);
    ASSERT_EQ(mism, 0u) << "n=" << n;
}

}  // namespace

TEST(SigmoidExactF32Gaudi2, BetaWidth32) { run_case(32, 0x5140A001u); }
TEST(SigmoidExactF32Gaudi2, Aligned64) { run_case(64, 0x5140A002u); }
TEST(SigmoidExactF32Gaudi2, Tail65) { run_case(65, 0x5140A003u); }
TEST(SigmoidExactF32Gaudi2, Tail257) { run_case(257, 0x5140A004u); }
TEST(SigmoidExactF32Gaudi2, ZGate4096) { run_case(4096, 0x5140A005u); }
TEST(SigmoidExactF32Gaudi2, HcGate8192) { run_case(8192, 0x5140A006u); }
