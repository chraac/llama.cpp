// kernels/tests/mul_f32_scalar_bcast_test.cpp — h1441: sim twin for the
// scalar-broadcast multiply (kernels/mul_f32_scalar_bcast_gaudi2.c).
//
//   out[i] = a[i] * b[0]   (a {N} f32, b {1} f32)
// the ggml-cpu binary-ops.cpp:17/26-48 form.  The reference is the C
// expression `a[i] * b` compiled in this target with -ffp-contract=off; the
// kernel reproduces its SSE semantics bitwise (0*inf -> 0xffc00000, the x86
// default NaN; one NaN operand -> that operand quieted).  With TWO NaN
// operands the payload is whichever operand the compiled multiply takes
// first: x86 mulss returns the destination operand's NaN and a commutative
// multiply leaves that order to the compiler (this target's reference took
// the scalar b, another build of the same source took a[i]; the kernel takes
// a[i]).  The C reference therefore does not fix the payload in that case,
// and only NaN-ness is asserted there; every other case is bitwise.  The
// input set
// includes normal, subnormal (in and out), +-0, +-inf, quiet and signaling
// NaN values as both a and the scalar b, over the shared-gate width (2048),
// the PLE gate flattening (8192), and tail widths (257, 32).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_MUL_F32_SCALAR_BCAST;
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
                exp = (r >> 24) & 0xffu;  // full range (covers 1e-6..1e3 and tiny)
            }
            exp_cycle++;
            const uint32_t sgn = (r >> 31) << 31;
            a[i]               = from_bits(sgn | (exp << 23) | (r & 0x7fffffu));
        }
    }
}

void run_case(uint64_t n, uint32_t b_bits, uint32_t seed) {
    const float b_scalar = from_bits(b_bits);

    SimTensor a({n}, tpc_lib_api::DATA_F32);
    SimTensor b({1}, tpc_lib_api::DATA_F32);
    SimTensor out({n}, tpc_lib_api::DATA_F32);

    std::vector<float> av;
    make_inputs((size_t) n, av, seed);
    for (uint64_t i = 0; i < n; i++) {
        a.f32()[i] = av[(size_t) i];
    }
    b.f32()[0] = b_scalar;

    SimHarness h;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], a);
    h.load_tensor(&h.in_defs.inputTensors[1], b);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], out);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_MUL_F32_SCALAR_BCAST), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { a.descriptor(), b.descriptor(), out.descriptor() };
    h.run(descs);

    const float sb   = b.f32()[0];
    size_t      mism = 0;
    for (uint64_t i = 0; i < n; i++) {
        const float want    = a.f32()[i] * sb;
        const bool  both_nan = std::isnan(a.f32()[i]) && std::isnan(sb);
        const bool  ok      = both_nan ? std::isnan(out.f32()[i]) : same_bits(out.f32()[i], want);
        if (!ok) {
            if (mism < 4) {
                printf("[mul_scalar_bcast sim] n=%llu b=%08x a=0x%08x got=0x%08x want=0x%08x\n", (unsigned long long) n,
                       b_bits, *(uint32_t *) &a.f32()[i], *(uint32_t *) &out.f32()[i], *(uint32_t *) &want);
            }
            mism++;
        }
    }
    printf("[mul_scalar_bcast sim] n=%llu b=0x%08x mismatches=%zu\n", (unsigned long long) n, b_bits, mism);
    ASSERT_EQ(mism, 0u) << "n=" << n << " b=0x" << std::hex << b_bits;
}

}  // namespace

TEST(MulF32ScalarBcastGaudi2, SharedGate2048) {
    run_case(2048, 0x3f000000u, 0x1441B1u);  // b = 0.5: subnormal products on tiny a
    run_case(2048, 0xbf800000u, 0x1441B1u);  // b = -1
    run_case(2048, 0x00400000u, 0x1441B1u);  // b subnormal
    run_case(2048, 0x00000001u, 0x1441B1u);  // b = min subnormal
    run_case(2048, 0x00800000u, 0x1441B1u);  // b = min normal
}
TEST(MulF32ScalarBcastGaudi2, PleGate8192) {
    run_case(8192, 0x3e800000u, 0x1441B2u);  // b = 0.25
    run_case(8192, 0x7f7fffffu, 0x1441B2u);  // b = FLT_MAX: overflow cases
}
TEST(MulF32ScalarBcastGaudi2, Tail257) { run_case(257, 0x3f000000u, 0x1441B3u); }
TEST(MulF32ScalarBcastGaudi2, Tail32) { run_case(32, 0x3f000000u, 0x1441B4u); }
TEST(MulF32ScalarBcastGaudi2, NanAndInfScalar) {
    run_case(128, 0x7fc00002u, 0x1441B5u);  // qNaN scalar (both-NaN: scalar wins)
    run_case(128, 0x7f800002u, 0x1441B5u);  // sNaN scalar
    run_case(128, 0x7f800000u, 0x1441B5u);  // +inf: 0 * inf -> 0xffc00000
    run_case(128, 0x00000000u, 0x1441B5u);  // +0 scalar
    run_case(128, 0xff800000u, 0x1441B5u);  // -inf scalar
    run_case(128, 0x3f800001u, 0x1441B5u);  // 1 + 1 ulp
}
