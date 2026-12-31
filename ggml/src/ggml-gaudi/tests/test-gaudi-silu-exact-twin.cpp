/*
 * Copyright (c) 2023-2026 The ggml authors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

// test-gaudi-silu-exact-twin.cpp — h1485: host twin for the bit-exact SiLU
// body (kernels/silu_exact_f32_gaudi2.c + silu_exact.h).
//
// The KERNEL SOURCE is compiled on the host with the TPC intrinsics swapped
// for the scalar 64-lane loops in tests/h1441-host-twin-shim.h (same source,
// same index space / descriptor walk / partial tail store) under
// -ffp-contract=off. Every element's bits are compared against a scalar
// replica of the ggml-cpu AVX2+FMA body the CPU backend runs on a dense f32
// SILU in the card build (GGML_NATIVE=OFF -> -mavx2 -mfma, AVX-512 off):
//
//   ggml/src/ggml-cpu/vec.cpp:495-505 ggml_vec_silu_f32 (AVX2 branch)
//   ggml/src/ggml-cpu/vec.h:1300-1344 ggml_v_expf(__m256)
//   ggml/src/ggml-cpu/vec.h:1316-1324 ggml_v_silu(__m256)
//
// The replica below uses std::fmaf for the FMA intrinsics and plain IEEE
// single ops for add/sub/mul/div, i.e. the same operation order; it was
// cross-checked bitwise against the real AVX2 intrinsics code on 11,585,840
// inputs (scratch run_logs/gaudi/device/h1485_silu/formula_check.cpp) and the
// TPC flush model against it on 114,287,042 inputs (flush_check.cpp), both 0
// mismatches.
//
// Sets: (1) the production 10240-element row distribution (heavy-tailed
// normal + outliers, |x| up to 80, tiny ~1e-30, subnormals, exact +-0),
// (2) a deterministic 256-exponent sweep + the special table (NaNs with
// payloads, +-inf, subnormal edges, the 88.7 / 104 exp edges, FLT_MAX),
// (3) dense subnormal / exponent / k*ln2 / slow-path (87..105) / small
// threshold (2^-25..2^-24, 0.3466) sweeps, (4) tail widths through the
// partial store. Host-only: no card, no backend.

#include "h1441-host-twin-shim.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define GAUDI_H1441_HOST_TWIN 1

#define main silu_exact_main
#include "../kernels/silu_exact_f32_gaudi2.c"
#undef main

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

// Scalar replica of ggml-cpu vec.h ggml_v_silu / ggml_v_expf (AVX2+FMA).
// Operation order and every rounding point mirror the intrinsics; the TU is
// built with -ffp-contract=off so no extra contraction is possible and the
// explicit std::fmaf calls are the only FMAs.
uint32_t avx2_ref_silu_bits(uint32_t xb) {
    const float x      = from_bits(xb);
    const float zero   = 0.0f;
    const float one    = 1.0f;
    const float neg_x  = zero - x;                              // subps(0, x)
    const float r      = 0x1.8p23f;
    const float z      = std::fmaf(neg_x, 0x1.715476p+0f, r);   // fmadd
    const float n      = z - r;
    const float inner  = std::fmaf(-n, 0x1.62e4p-1f, neg_x);    // fnmadd
    const float b      = std::fmaf(-n, 0x1.7f7d1cp-20f, inner); // fnmadd
    const uint32_t e   = to_bits(z) << 23;
    const float k      = from_bits(e + 0x3f800000u);
    const float u      = b * b;
    const float p2     = std::fmaf(0x1.0e4020p-7f, b, 0x1.573e2ep-5f);
    const float p1     = std::fmaf(0x1.555e66p-3f, b, 0x1.fffdb6p-2f);
    const float p3     = std::fmaf(p2, u, p1);
    const float p4     = 0x1.ffffecp-1f * b;
    const float j      = std::fmaf(p3, u, p4);
    const float fast   = std::fmaf(j, k, k);

    const uint32_t nb  = to_bits(n);
    const uint32_t abn = nb & 0x7fffffffu;
    const bool c = abn > 0x42fc0000u && abn <= 0x7f800000u;  // |n| > 126, ordered
    const bool d = abn > 0x43400000u && abn <= 0x7f800000u;  // |n| > 192, ordered
    const bool le0 = nb == 0u || (nb >= 0x80000000u && nb <= 0xff800000u);
    const uint32_t g  = le0 ? 0x82000000u : 0u;
    const float s1    = from_bits(g + 0x7f000000u);
    const float s2    = from_bits(e - g);
    const float slow_c = std::fmaf(s2, j, s2) * s1;
    const float expv   = d ? (s1 * s1) : (c ? slow_c : fast);
    const float s      = one + expv;
    return to_bits(x / s);  // divps(x, s): src1 = x wins on two NaNs
}

const uint32_t k_specials[] = {
    0x00000000u, 0x80000000u,  // +-0
    0x00000001u, 0x80000001u,  // min subnormal
    0x00000002u, 0x00400000u, 0x80400000u, 0x007fffffu, 0x807fffffu,
    0x00800000u, 0x80800000u, 0x00800001u,  // min normal
    0x3f800000u, 0xbf800000u, 0x40000000u, 0xc0000000u,
    0x3e800000u, 0xbe800000u, 0x3a800000u, 0xba800000u,  // 2^-11
    0x33800000u, 0xb3800000u,  // 2^-24 (the 1+exp rounding boundary)
    0x33000000u, 0xb3000000u,  // 2^-25
    0x3eb504f3u, 0xbeb504f3u,  // ~0.3466 = 0.5/log2(e) region
    0x0d000000u, 0x8d000000u,  // ~1e-30
    0x0da24260u, 0x8da24260u,  // 1e-30
    0x42b17217u, 0x42b17218u, 0x42b17219u,  // ln(FLT_MAX) neighbours
    0xc2b17217u, 0xc2b17218u, 0xc2b17219u,
    0x42cff1b4u, 0x42cff1b5u, 0x42cff1b6u,  // 103.97 overflow edge
    0xc2cff1b4u, 0xc2cff1b5u, 0xc2cff1b6u,
    0x42a00000u, 0xc2a00000u,  // +-80
    0x7f7fffffu, 0xff7fffffu,  // FLT_MAX
    0x7f800000u, 0xff800000u,  // +-inf
    0x7fc00000u, 0xffc00000u, 0x7fc00001u, 0xffc00001u, 0x7fc12345u, 0xffc12345u,
    0x7f800001u, 0xff800001u, 0x7f800123u, 0xff800123u,  // sNaN
    0x4b800000u, 0xcb800000u,  // +-2^24
};

constexpr size_t k_nsp = sizeof(k_specials) / sizeof(k_specials[0]);

// Real-like production row: mostly normal-scale activations from a heavy
// tailed generator (Box-Muller with a log-normal tail), with injected
// outliers +-80, exact +-0, subnormals, tiny ~1e-30, and the saturating
// ranges; the tail also holds the special table.
std::vector<float> make_production_row(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    uint32_t           s = seed;
    auto               rnd = [&]() -> uint32_t {
        s = s * 1664525u + 1013904223u;
        return s;
    };
    for (size_t i = 0; i < n; i++) {
        const uint32_t r = rnd();
        const uint32_t k = r % 20u;
        if (i < k_nsp) {
            v[i] = from_bits(k_specials[i]);
            continue;
        }
        if (k == 0) {
            v[i] = from_bits(k_specials[(r >> 8) % k_nsp]);
        } else if (k <= 2) {
            // subnormal (random mantissa and sign)
            v[i] = from_bits(((r >> 31) << 31) | (r & 0x007fffffu));
        } else if (k == 3) {
            // tiny ~1e-30 .. 1e-38 (normal exponent 30..63)
            const uint32_t exp = 30u + ((r >> 8) % 34u);
            v[i] = from_bits(((r >> 31) << 31) | (exp << 23) | ((r >> 7) & 0x7fffffu));
        } else if (k <= 5) {
            // outliers up to +-80
            const float mag = 8.0f + (float) ((r >> 8) % 7200u) * 0.01f;
            v[i] = ((r >> 31) & 1u) ? -mag : mag;
        } else if (k <= 7) {
            // exact +-0 and +-1
            v[i] = (((r >> 8) % 4u) == 0) ? 0.0f : (((r >> 8) % 4u) == 1) ? -0.0f :
                   (((r >> 8) % 4u) == 2) ? 1.0f : -1.0f;
        } else {
            // heavy-tailed normal via sum of uniforms and a log-normal scale
            float acc = 0.0f;
            for (int q = 0; q < 12; q++) {
                acc += (float) (rnd() >> 8) * (1.0f / 16777216.0f) - 0.5f;
            }
            const float tail = 1.0f + 0.5f * (float) ((r >> 16) % 16u);
            const float u    = acc * 3.5f * tail;
            // squash the rare wild tail into the saturated tail region
            const float x = u > 60.0f ? 60.0f + (u - 60.0f) : u < -60.0f ? -60.0f - (u + 60.0f) : u;
            v[i] = x;
        }
    }
    return v;
}

std::vector<float> make_exponent_sweep(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    uint32_t           s = seed;
    for (size_t i = 0; i < n; i++) {
        if (i < k_nsp) {
            v[i] = from_bits(k_specials[i]);
            continue;
        }
        s = s * 1664525u + 1013904223u;
        const uint32_t r = s;
        if (i < k_nsp + 512u) {
            // every biased exponent 0..255, both signs, mantissa from the rng
            const uint32_t idx = (uint32_t) (i - k_nsp);
            const uint32_t exp = idx >> 1;
            const uint32_t sgn = (idx & 1u) << 31;
            v[i] = from_bits(sgn | (exp << 23) | ((r >> 9) & 0x7fffffu));
        } else {
            const uint32_t sgn = (r >> 31) << 31;
            const uint32_t exp = (r >> 23) & 0xffu;
            v[i] = from_bits(sgn | (exp << 23) | (r & 0x7fffffu));
        }
    }
    return v;
}

void run_vec(std::vector<float> in, size_t & compared, size_t & mismatches, size_t & nan_both) {
    const int n = (int) in.size();
    std::vector<float> out((size_t) n, -12345.0f);

    h1441_host_tensor ti = { in.data(), { n, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };
    h1441_host_tensor to = { out.data(), { n, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };

    const int off[5] = { 0, 0, 0, 0, 0 };
    const int sz[5]  = { (n + 63) / 64, 1, 1, 1, 1 };
    h1441_host::set_index_space(off, sz);
    silu_exact_main(&ti, &to, nullptr, nullptr, nullptr);

    for (int i = 0; i < n; i++) {
        const uint32_t xb   = to_bits(in[(size_t) i]);
        const uint32_t want = avx2_ref_silu_bits(xb);
        const uint32_t got  = to_bits(out[(size_t) i]);
        compared++;
        const bool both_nan = ((got & 0x7fffffffu) > 0x7f800000u) && ((want & 0x7fffffffu) > 0x7f800000u);
        if (got != want) {
            if (both_nan) {
                nan_both++;
            } else {
                if (mismatches < 8) {
                    printf("[h1485-twin] MISMATCH i=%d x=0x%08x got=0x%08x want=0x%08x\n", i, xb, got, want);
                }
                mismatches++;
            }
        }
    }
}

TEST(GaudiSiluExactTwin, ProductionRow) {
    size_t compared = 0, mismatches = 0, nan_both = 0;
    run_vec(make_production_row(10240, 0x14850001u), compared, mismatches, nan_both);
    printf("[h1485-twin] production row compared=%zu mismatches=%zu nan_both=%zu\n", compared, mismatches, nan_both);
    // quiet(x) carries the input payload and sign, so even NaNs must match
    // bitwise; keep the count exact (no carve-out).
    EXPECT_EQ(nan_both, 0u);
    EXPECT_EQ(mismatches, 0u);
    EXPECT_EQ(compared, (size_t) 10240);
}

TEST(GaudiSiluExactTwin, ExponentSweepAndSpecials) {
    size_t compared = 0, mismatches = 0, nan_both = 0;
    run_vec(make_exponent_sweep(10240, 0x14850002u), compared, mismatches, nan_both);
    printf("[h1485-twin] exponent sweep compared=%zu mismatches=%zu nan_both=%zu\n", compared, mismatches, nan_both);
    EXPECT_EQ(nan_both, 0u);
    EXPECT_EQ(mismatches, 0u);
    EXPECT_EQ(compared, (size_t) 10240);
}

TEST(GaudiSiluExactTwin, DenseBands) {
    // deterministic edge sweep over the bands where the exp chain changes
    // regime: every k*ln2 boundary (n = round(-x log2 e)), the 87..105 slow
    // path and overflow region, the subnormal band, the tiny threshold and
    // 0.3466 (z = r boundary), plus sampled every-exponent mantissas.
    std::vector<float> v;
    v.reserve(4 * 10240 + 4096);
    const uint32_t sp[] = { 0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
                            0x007fffffu, 0x807fffffu, 0x00800000u, 0x80800000u };
    for (int pass = 0; pass < 4; pass++) {
        for (size_t i = 0; i < 10240; i++) {
            const size_t g = (size_t) pass * 10240 + i;
            uint32_t     b = 0;
            uint32_t     h = (uint32_t) g * 2654435761u + 0x14850003u;
            if (g < sizeof(sp) / sizeof(sp[0])) {
                b = sp[g];
            } else if (pass == 0) {
                // k*ln2 boundaries for k in -220..220, +- both signs, +-8 ulp
                const int    k  = (int) (g % 441u) - 220;
                const float  xc = (float) (k * 0.6931471805599453);
                const int    o  = (int) ((g / 441u) % 17u) - 8;
                b = to_bits(xc) + (uint32_t) o;
                if ((g / (441u * 17u)) & 1u) {
                    b ^= 0x80000000u;
                }
            } else if (pass == 1) {
                // x in [86, 105] finely (slow path + overflow edge), both signs
                const uint32_t lo = to_bits(86.0f);
                const uint32_t hi = to_bits(105.0f);
                const uint32_t r  = lo + (h % (hi - lo + 1u));
                b = (h & 0x80000000u) ? (r | 0x80000000u) : r;
            } else if (pass == 2) {
                // subnormal x and tiny normal x
                b = (h & 0x80000000u) | (h % 0x01000000u);
            } else {
                // x in [2^-26, 0.36] densely (the s = 2 -> 1+j threshold and
                // the z = r boundary at 0.34657)
                const uint32_t lo = to_bits(0x1p-26f);
                const uint32_t hi = to_bits(0.36f);
                const uint32_t r  = lo + (h % (hi - lo + 1u));
                b = (h & 0x80000000u) ? (r | 0x80000000u) : r;
            }
            v.push_back(from_bits(b));
        }
    }
    size_t compared = 0, mismatches = 0, nan_both = 0;
    run_vec(v, compared, mismatches, nan_both);
    printf("[h1485-twin] dense bands compared=%zu mismatches=%zu nan_both=%zu\n", compared, mismatches, nan_both);
    EXPECT_EQ(nan_both, 0u);
    EXPECT_EQ(mismatches, 0u);
}

TEST(GaudiSiluExactTwin, TailWidths) {
    const int widths[] = { 1, 2, 63, 64, 65, 127, 129, 255, 257, 10239, 10240, 10241 };
    size_t    compared = 0, mismatches = 0, nan_both = 0;
    for (int n : widths) {
        std::vector<float> v = make_exponent_sweep((size_t) n, 0x14850004u ^ (uint32_t) n);
        // canary guard: the partial store must not write past n
        std::vector<float> out((size_t) n + 64, -777.0f);
        h1441_host_tensor  ti = { v.data(), { n, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };
        h1441_host_tensor  to = { out.data(), { n, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };
        const int          off[5] = { 0, 0, 0, 0, 0 };
        const int          sz[5]  = { (n + 63) / 64, 1, 1, 1, 1 };
        h1441_host::set_index_space(off, sz);
        silu_exact_main(&ti, &to, nullptr, nullptr, nullptr);
        for (int i = 0; i < n; i++) {
            const uint32_t want = avx2_ref_silu_bits(to_bits(v[(size_t) i]));
            const uint32_t got  = to_bits(out[(size_t) i]);
            compared++;
            if (got != want) {
                mismatches++;
            }
        }
        for (int i = n; i < n + 64; i++) {
            if (to_bits(out[(size_t) i]) != to_bits(-777.0f)) {
                mismatches++;
            }
        }
    }
    printf("[h1485-twin] tail widths compared=%zu mismatches=%zu\n", compared, mismatches);
    EXPECT_EQ(mismatches, 0u);
    EXPECT_EQ(nan_both, 0u);
}

}  // namespace
