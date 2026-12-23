// kernels/tests/mul_f32_dim0_bcast_test.cpp — h1443: sim twin for the
// dim0-broadcast multiply (kernels/mul_f32_dim0_bcast_gaudi2.c).
//
//   out[i, j] = a[i, j] * b[0, j]   (a {n, k} f32, b {1, k} f32)
// the ggml-cpu binary-ops.cpp:17/26-48 form with src1 {1, k} repeated over
// dim0. The reference is the C expression `a[i + j*n] * b[j]` compiled in
// this target with -ffp-contract=off; the kernel reproduces its SSE
// semantics bitwise (0*inf -> 0xffc00000, the x86 default NaN; one NaN
// operand -> that operand quieted). With TWO NaN operands the payload is
// whichever operand the compiled multiply takes first: x86 mulss/mulps
// returns the destination operand's NaN and a commutative multiply leaves
// that order to the compiler (and the vectorising reference may differ from
// the scalar kernel), so both-NaN pairs are asserted as NaN-ness only; every
// other case is bitwise. The input set includes normal, subnormal (in and
// out), +-0, +-inf, quiet and signaling NaN values as both a and b, over the
// deployed MoE shape {2048, 8}, the hyper-connection {2048, 4} shape and
// tail widths.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_MUL_F32_DIM0_BCAST;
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
    0x7fc00000u, 0xffc00000u, 0x7fc00001u, 0xffc00001u, 0x7fc00002u, 0xffc00003u,
    0x7f800001u, 0xff800001u, 0x7f800002u, 0xff800002u,
};

void make_inputs(size_t n, std::vector<float> & a, uint32_t seed) {
    a.resize(n);
    uint32_t     s         = seed;
    uint32_t     exp_cycle = 0;
    const size_t ns        = sizeof(k_specials) / sizeof(k_specials[0]);
    for (size_t i = 0; i < n; i++) {
        if (i < ns) {
            a[i] = from_bits(k_specials[i]);
        } else if ((i % 11) == 0) {
            a[i] = from_bits(k_specials[(i / 11 + seed) % ns]);
        } else if ((i % 11) == 1) {
            s                  = s * 1664525u + 1013904223u;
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

void run_case(uint64_t n, uint64_t k, const std::vector<uint32_t> & b_bits, uint32_t seed) {
    SimTensor a({n, k}, tpc_lib_api::DATA_F32);
    SimTensor b({1, k}, tpc_lib_api::DATA_F32);
    SimTensor out({n, k}, tpc_lib_api::DATA_F32);

    std::vector<float> av;
    make_inputs((size_t) (n * k), av, seed);
    std::vector<float> bv(k);
    for (uint64_t j = 0; j < k; j++) {
        bv[(size_t) j] = from_bits(b_bits[(size_t) (j % b_bits.size())]);
    }
    for (uint64_t i = 0; i < n * k; i++) {
        a.f32()[i] = av[(size_t) i];
    }
    for (uint64_t j = 0; j < k; j++) {
        b.f32()[j] = bv[(size_t) j];
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], a);
    h.load_tensor(&h.in_defs.inputTensors[1], b);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], out);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_MUL_F32_DIM0_BCAST), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { a.descriptor(), b.descriptor(), out.descriptor() };
    h.run(descs);

    size_t mism = 0, nan_both = 0;
    for (uint64_t j = 0; j < k; j++) {
        const float sb = b.f32()[j];
        for (uint64_t i = 0; i < n; i++) {
            const size_t idx     = (size_t) (j * n + i);
            const float  want    = a.f32()[idx] * sb;
            const bool   both_nan = std::isnan(a.f32()[idx]) && std::isnan(sb);
            if (both_nan) {
                nan_both++;
            }
            const bool ok = both_nan ? std::isnan(out.f32()[idx]) : same_bits(out.f32()[idx], want);
            if (!ok) {
                if (mism < 4) {
                    printf("[mul_dim0_bcast sim] n=%llu k=%llu j=%llu i=%llu b=%08x a=0x%08x got=0x%08x want=0x%08x\n",
                           (unsigned long long) n, (unsigned long long) k, (unsigned long long) j,
                           (unsigned long long) i, b_bits[(size_t) (j % b_bits.size())],
                           *(uint32_t *) &a.f32()[idx], *(uint32_t *) &out.f32()[idx], *(uint32_t *) &want);
                }
                mism++;
            }
        }
    }
    printf("[mul_dim0_bcast sim] n=%llu k=%llu mismatches=%zu nan_both=%zu\n", (unsigned long long) n,
           (unsigned long long) k, mism, nan_both);
    ASSERT_EQ(mism, 0u) << "n=" << n << " k=" << k;
}

std::vector<uint32_t> uniform_b(uint32_t b) {
    return std::vector<uint32_t>(8, b);
}

std::vector<uint32_t> mixed_b() {
    const size_t      ns = sizeof(k_specials) / sizeof(k_specials[0]);
    std::vector<uint32_t> v(8);
    for (size_t j = 0; j < v.size(); j++) {
        v[j] = k_specials[(j * 5 + 3) % ns];
    }
    return v;
}

}  // namespace

TEST(MulF32Dim0BcastGaudi2, MoE2048x8) {
    run_case(2048, 8, mixed_b(), 0x1443B1u);
    run_case(2048, 8, uniform_b(0x3f000000u), 0x1443B2u);  // b = 0.5: subnormal products on tiny a
    run_case(2048, 8, uniform_b(0xbf800000u), 0x1443B3u);  // b = -1
    run_case(2048, 8, uniform_b(0x00400000u), 0x1443B4u);  // b subnormal
    run_case(2048, 8, uniform_b(0x00000001u), 0x1443B5u);  // b = min subnormal
    run_case(2048, 8, uniform_b(0x00800000u), 0x1443B6u);  // b = min normal
    run_case(2048, 8, uniform_b(0x7f7fffffu), 0x1443B7u);  // b = FLT_MAX: overflow cases
}
TEST(MulF32Dim0BcastGaudi2, NanAndInfColumns) {
    run_case(128, 8, uniform_b(0x7fc00002u), 0x1443C1u);  // qNaN b
    run_case(128, 8, uniform_b(0x7f800002u), 0x1443C2u);  // sNaN b
    run_case(128, 8, uniform_b(0x7f800000u), 0x1443C3u);  // +inf: 0 * inf -> 0xffc00000
    run_case(128, 8, uniform_b(0x00000000u), 0x1443C4u);  // +0 b
    run_case(128, 8, uniform_b(0xff800000u), 0x1443C5u);  // -inf b
    run_case(128, 8, uniform_b(0x3f800001u), 0x1443C6u);  // 1 + 1 ulp
}
TEST(MulF32Dim0BcastGaudi2, TailWidths) {
    run_case(2050, 8, mixed_b(), 0x1443D1u);  // dim0 tail store (2 lanes past 32 blocks)
    run_case(32, 8, mixed_b(), 0x1443D2u);    // single partial block
    run_case(130, 4, mixed_b(), 0x1443D3u);   // the hc-combine k=4 width
    run_case(257, 3, mixed_b(), 0x1443D4u);   // tail over an odd k
}
