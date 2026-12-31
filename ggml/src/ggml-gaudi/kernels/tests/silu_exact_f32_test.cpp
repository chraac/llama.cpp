// kernels/tests/silu_exact_f32_test.cpp — h1485: sim twin for the bit-exact
// f32 SiLU (kernels/silu_exact_f32_gaudi2.c + silu_exact.h).
//
// y = x / (1.f + exp(-x)) bit-identical to the ggml-cpu AVX2+FMA vec.h body
// the CPU backend runs on a dense f32 SILU in the card build
// (GGML_NATIVE=OFF -> -mavx2 -mfma, AVX-512 off):
//   ggml-cpu/vec.cpp:495-505 ggml_vec_silu_f32 (AVX2 branch)
//   ggml-cpu/vec.h:1300-1344 ggml_v_expf(__m256)
//   ggml-cpu/vec.h:1316-1324 ggml_v_silu(__m256)
// The reference below is the scalar replica of that exact operation sequence
// (std::fmaf for the FMA intrinsics, plain IEEE add/sub/mul/div), compiled in
// this target with -ffp-contract=off. It was cross-checked bitwise against
// the real AVX2 intrinsics on 11,585,840 inputs (h1485 scratch
// formula_check.cpp), and the TPC flush model against it on 114,287,042
// inputs (flush_check.cpp), both 0 mismatches.
//
// Every element is compared bitwise with NO carve-out: normal results,
// subnormal results, +-0, +-inf, NaNs (the result is quiet(x), payload and
// sign preserved; x86 divps src1 = x), subnormal inputs, tiny inputs
// (~1e-30), the |x| up to +-80 production range, the 88.7 / 103.97 exp edges,
// and a 256-exponent sweep. The libtpcsim f32 vector unit flushes subnormal
// operands/results and canonicalises NaN results (see the sigmoid_exact_f32
// sim twin's mul_f32 control): the body's flush-model insensitivity is what
// this test exercises on the simulator; the card cell
// tests/test-gaudi-silu-exact.cpp compares against ggml-cpu's own SILU.
//
// Widths: the 27B conv row 10240, aligned 64 and tail widths through
// v_u32_st_tnsr_partial (32, 65, 257).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_SILU_EXACT_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

float from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint32_t to_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

bool same_bits(float a, float b) {
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}

// Scalar replica of ggml-cpu vec.h ggml_v_silu / ggml_v_expf (AVX2+FMA),
// same operation order and rounding points. -ffp-contract=off in this target.
uint32_t avx2_ref_silu_bits(uint32_t xb) {
    const float x     = from_bits(xb);
    const float zero  = 0.0f;
    const float one   = 1.0f;
    const float neg_x = zero - x;                              // subps(0, x)
    const float r     = 0x1.8p23f;
    const float z     = std::fmaf(neg_x, 0x1.715476p+0f, r);   // fmadd
    const float n     = z - r;
    const float inner = std::fmaf(-n, 0x1.62e4p-1f, neg_x);    // fnmadd
    const float b     = std::fmaf(-n, 0x1.7f7d1cp-20f, inner); // fnmadd
    const uint32_t e  = to_bits(z) << 23;
    const float k     = from_bits(e + 0x3f800000u);
    const float u     = b * b;
    const float p2    = std::fmaf(0x1.0e4020p-7f, b, 0x1.573e2ep-5f);
    const float p1    = std::fmaf(0x1.555e66p-3f, b, 0x1.fffdb6p-2f);
    const float p3    = std::fmaf(p2, u, p1);
    const float p4    = 0x1.ffffecp-1f * b;
    const float j     = std::fmaf(p3, u, p4);
    const float fast  = std::fmaf(j, k, k);

    const uint32_t nb  = to_bits(n);
    const uint32_t abn = nb & 0x7fffffffu;
    const bool c = abn > 0x42fc0000u && abn <= 0x7f800000u;  // |n| > 126, ordered
    const bool d = abn > 0x43400000u && abn <= 0x7f800000u;  // |n| > 192, ordered
    const bool le0 = nb == 0u || (nb >= 0x80000000u && nb <= 0xff800000u);
    const uint32_t g   = le0 ? 0x82000000u : 0u;
    const float s1     = from_bits(g + 0x7f000000u);
    const float s2     = from_bits(e - g);
    const float slow_c = std::fmaf(s2, j, s2) * s1;
    const float expv   = d ? (s1 * s1) : (c ? slow_c : fast);
    const float s      = one + expv;
    return to_bits(x / s);
}

const uint32_t k_specials[] = {
    0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x00000002u,
    0x00400000u, 0x80400000u, 0x007fffffu, 0x807fffffu,
    0x00800000u, 0x80800000u, 0x00800001u, 0x80800001u,
    0x3f800000u, 0xbf800000u, 0x40000000u, 0xc0000000u,
    0x3e800000u, 0xbe800000u, 0x33800000u, 0xb3800000u,  // +-2^-24
    0x33000000u, 0xb3000000u,                              // +-2^-25
    0x3eb504f3u, 0xbeb504f3u,                              // ~0.3466
    0x0d000000u, 0x8d000000u, 0x0da24260u, 0x8da24260u,  // ~1e-30
    0x42a00000u, 0xc2a00000u,                              // +-80
    0x42b17217u, 0x42b17218u, 0x42b17219u,
    0xc2b17217u, 0xc2b17218u, 0xc2b17219u,
    0x42cff1b4u, 0x42cff1b5u, 0x42cff1b6u,
    0xc2cff1b4u, 0xc2cff1b5u, 0xc2cff1b6u,
    0x7f7fffffu, 0xff7fffffu,
    0x7f800000u, 0xff800000u,
    0x7fc00000u, 0xffc00000u, 0x7fc00001u, 0xffc00001u, 0x7fc12345u, 0xffc12345u,
    0x7f800001u, 0xff800001u, 0x7f800123u, 0xff800123u,
};

// Input set: the special table, subnormals, tiny ~1e-30 values, +-80
// outliers, and random values sweeping EVERY biased exponent 0..255 (255 =
// inf/NaN patterns included) with extra density near zero (|x| < 2^-4) and in
// the saturating tails. The 10240 shape contains more than 256 random slots,
// so every biased exponent appears in it.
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
            s = s * 1664525u + 1013904223u;
            // subnormal x (random mantissa and sign)
            v[(size_t) i] = from_bits(((s >> 31) << 31) | (s & 0x7fffffu));
        } else if ((i % 13) == 2) {
            s = s * 1664525u + 1013904223u;
            // tiny normal ~1e-30 .. 1e-38 (biased exponent 30..63)
            const uint32_t exp = 30u + ((s >> 8) % 34u);
            v[(size_t) i]      = from_bits(((s >> 31) << 31) | (exp << 23) | ((s >> 7) & 0x7fffffu));
        } else {
            s = s * 1664525u + 1013904223u;
            const uint32_t r   = s;
            uint32_t       exp;
            if (exp_cycle < 256u) {
                exp = exp_cycle;  // every biased exponent 0..255
            } else if (((r >> 16) & 15u) < 8u) {
                exp = (r >> 24) % 123u;  // near zero: |x| < 2^-4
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

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_SILU_EXACT_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { a.descriptor(), o.descriptor() };
    h.run(descs);

    size_t mism = 0;
    for (uint64_t i = 0; i < n; i++) {
        const uint32_t xb = *(uint32_t *) &a.f32()[i];
        const float    wantf = from_bits(avx2_ref_silu_bits(xb));
        if (same_bits(o.f32()[i], wantf)) {
            continue;
        }
        if (mism < 4) {
            printf("[silu_exact sim] n=%llu x=0x%08x got=0x%08x want=0x%08x\n", (unsigned long long) n,
                   xb, *(uint32_t *) &o.f32()[i], *(uint32_t *) &wantf);
        }
        mism++;
    }
    printf("[silu_exact sim] n=%llu mismatches=%zu\n", (unsigned long long) n, mism);
    ASSERT_EQ(mism, 0u) << "n=" << n;
}

}  // namespace

TEST(SiluExactF32Gaudi2, ConvRow10240) { run_case(10240, 0x5148A001u); }
TEST(SiluExactF32Gaudi2, Aligned64) { run_case(64, 0x5148A002u); }
TEST(SiluExactF32Gaudi2, Tail32) { run_case(32, 0x5148A003u); }
TEST(SiluExactF32Gaudi2, Tail65) { run_case(65, 0x5148A004u); }
TEST(SiluExactF32Gaudi2, Tail257) { run_case(257, 0x5148A005u); }
