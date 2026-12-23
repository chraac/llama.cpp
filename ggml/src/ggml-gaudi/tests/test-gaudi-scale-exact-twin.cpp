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

// test-gaudi-scale-exact-twin.cpp — h1443: host twin for the exact SCALE
// body (kernels/scale_f32_exact_gaudi2.c).
//
// The KERNEL SOURCE is compiled on the host with the TPC intrinsics swapped
// for the scalar 64-lane loops in tests/h1441-host-twin-shim.h (the same
// source, same index-space and descriptor walk). The TU is built with
// -ffp-contract=off, and every element's bits are compared against the C++
// reference expression `a[i] * s` (ggml-cpu's one-multiply scale semantics).
//
// Cases: the two admitted model forms (mixed {2048,1} and pooled {128,1}) at
// s = 0.25 = 1/hc = 1/kpool with subnormal products on tiny inputs, a set of
// other finite scales (including subnormal and FLT_MAX scalars, +-inf), and
// tail widths exercising v_u32_st_tnsr_partial. Inputs cover every biased
// exponent, subnormals, +-0, +-inf, quiet and signaling NaNs. This runs on
// the host (no card); the card exactness run is test-gaudi-scale-decode.

#include "h1441-host-twin-shim.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define GAUDI_H1441_HOST_TWIN 1

#define main h1443_scale_exact_main
#include "../kernels/scale_f32_exact_gaudi2.c"
#undef main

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
    0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x00000002u,
    0x00400000u, 0x80400000u, 0x007fffffu, 0x807fffffu,
    0x00800000u, 0x80800000u, 0x00800001u, 0x80800001u,
    0x3f800000u, 0xbf800000u, 0x3f800001u, 0xbf800001u, 0x40000000u, 0xc0000000u,
    0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u,
    0x7fc00000u, 0xffc00000u, 0x7fc00001u, 0xffc00001u, 0x7fc00002u, 0xffc00002u,
    0x7f800001u, 0xff800001u, 0x7f800002u, 0xff800002u,
};

std::vector<float> make_input(size_t n, uint32_t seed) {
    std::vector<float> a(n);
    uint32_t           s         = seed;
    uint32_t           exp_cycle = 0;
    const size_t       ns        = sizeof(k_specials) / sizeof(k_specials[0]);
    for (size_t i = 0; i < n; i++) {
        if (i < ns) {
            a[i] = from_bits(k_specials[i]);
        } else if ((i % 11) == 0) {
            a[i] = from_bits(k_specials[(i / 11 + seed) % ns]);
        } else if ((i % 11) == 1) {
            s         = s * 1664525u + 1013904223u;
            const uint32_t mant = (s >> 8) & 0x7fffffu;
            a[i] = from_bits(((s >> 31) << 31) | mant);
        } else {
            s = s * 1664525u + 1013904223u;
            const uint32_t r = s;
            uint32_t       exp;
            if (exp_cycle < 256u) {
                exp = exp_cycle;
            } else if (((r >> 16) & 15u) < 8u) {
                exp = (r >> 24) % 123u;
            } else {
                exp = (r >> 24) & 0xffu;
            }
            exp_cycle++;
            const uint32_t sgn = (r >> 31) << 31;
            a[i]               = from_bits(sgn | (exp << 23) | (r & 0x7fffffu));
        }
    }
    return a;
}

void run_scale_case(int n, uint32_t s_bits, uint32_t seed, size_t & compared, size_t & mismatches) {
    const float              s = from_bits(s_bits);
    std::vector<float>       a = make_input((size_t) n, seed);
    std::vector<float>       out((size_t) n, 0.0f);

    h1441_host_tensor ti = { a.data(), { n, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };
    h1441_host_tensor ts = { (float *) &s, { 1, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };
    h1441_host_tensor to = { out.data(), { n, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };

    const int off[5] = { 0, 0, 0, 0, 0 };
    const int sz[5]  = { (n + 63) / 64, 1, 1, 1, 1 };
    h1441_host::set_index_space(off, sz);
    h1443_scale_exact_main(&ti, &ts, &to, nullptr, nullptr, nullptr);

    for (int i = 0; i < n; i++) {
        // the ggml-cpu op: one f32 multiply per element
        const float want = a[(size_t) i] * s;
        compared++;
        if (!same_bits(out[(size_t) i], want)) {
            mismatches++;
        }
    }
}

TEST(GaudiScaleExactTwin, ModelFormsAndSubnormalProducts) {
    size_t compared = 0, mismatches = 0;
    // mixed {2048,1} and pooled {128,1} at 1/hc = 1/kpool = 0.25: tiny inputs
    // produce subnormal products, which the plain TPC f32 multiply flushes.
    run_scale_case(2048, 0x3e800000u, 0x1443A1u, compared, mismatches);
    run_scale_case(128, 0x3e800000u, 0x1443A2u, compared, mismatches);
    printf("[h1443-twin] scale_exact model forms compared=%zu mismatches=%zu\n", compared, mismatches);
    EXPECT_EQ(mismatches, 0u);
    EXPECT_EQ(compared, (size_t) 2048 + 128);
}

TEST(GaudiScaleExactTwin, ScaleVariantsAndTails) {
    size_t compared = 0, mismatches = 0;
    run_scale_case(2048, 0xbe800000u, 0x1443B1u, compared, mismatches);  // -0.25
    run_scale_case(2048, 0x3f800000u, 0x1443B1u, compared, mismatches);  // 1.0
    run_scale_case(2048, 0xbf800000u, 0x1443B1u, compared, mismatches);  // -1.0
    run_scale_case(2048, 0x40000000u, 0x1443B1u, compared, mismatches);  // 2.0
    run_scale_case(128, 0x00000001u, 0x1443B2u, compared, mismatches);   // min subnormal
    run_scale_case(128, 0x007fffffu, 0x1443B2u, compared, mismatches);   // max subnormal
    run_scale_case(128, 0x00800000u, 0x1443B2u, compared, mismatches);   // min normal
    run_scale_case(2048, 0x7f7fffffu, 0x1443B3u, compared, mismatches);  // FLT_MAX
    run_scale_case(2048, 0x7f800000u, 0x1443B3u, compared, mismatches);  // +inf
    run_scale_case(2048, 0xff800000u, 0x1443B3u, compared, mismatches);  // -inf
    run_scale_case(1, 0x3e800000u, 0x1443C1u, compared, mismatches);
    run_scale_case(63, 0x3e800000u, 0x1443C2u, compared, mismatches);
    run_scale_case(65, 0x3e800000u, 0x1443C3u, compared, mismatches);
    run_scale_case(130, 0x3e800000u, 0x1443C4u, compared, mismatches);
    run_scale_case(257, 0x3e800000u, 0x1443C5u, compared, mismatches);
    printf("[h1443-twin] scale_exact variants+tails compared=%zu mismatches=%zu\n", compared, mismatches);
    EXPECT_EQ(mismatches, 0u);
    EXPECT_EQ(compared, (size_t) (7 * 2048 + 3 * 128 + 1 + 63 + 65 + 130 + 257));
}

}  // namespace
