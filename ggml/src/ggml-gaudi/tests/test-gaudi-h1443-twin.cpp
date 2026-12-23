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
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

// test-gaudi-h1443-twin.cpp — h1443: host twin for the dim0-broadcast multiply
// (kernels/mul_f32_dim0_bcast_gaudi2.c).
//
// The KERNEL SOURCE itself is compiled on the host with the TPC intrinsics
// swapped for the scalar 64-lane loops in h1441-host-twin-shim.h (same source
// as the kernel, same index-space / descriptor walk). Built with
// -ffp-contract=off (IEEE RNE, one rounding per op); compares every element's
// bits against the ggml-cpu reference expression:
//
//   out[i, j] = a[i, j] * b[0, j]   (binary-ops.cpp:17/26-48, src1 {1,k})
//
// at the deployed MoE shape {2048, 8}, the hc-combine {2048, 4} shape and
// two dim0-tail shapes. Both-NaN operand pairs are compared as NaN only: the
// payload is whichever operand the compiled multiply takes first, and a
// vectorised reference can choose differently from the scalar kernel (see the
// h1441 twin note). Every other result is bitwise.
//
// Host-only; not a substitute for the card exactness test test-gaudi-mul-dim0.

#include "h1441-host-twin-shim.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define GAUDI_H1441_HOST_TWIN 1

#define main h1443_mul_dim0_main
#include "../kernels/mul_f32_dim0_bcast_gaudi2.c"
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

bool same_result(float got, float want, size_t & nan_both) {
    if (std::isnan(got) && std::isnan(want)) {
        nan_both++;
        return true;
    }
    return same_bits(got, want);
}

const uint32_t k_specials[] = {
    0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u, 0x40000000u, 0xc0000000u,
    0x3f000000u, 0x3fc00000u, 0x7f7fffffu, 0xff7fffffu, 0x00800000u, 0x80800000u,
    0x00000001u, 0x80000001u, 0x00000002u, 0x00400000u, 0x7f800000u, 0xff800000u,
    0x7fc00000u, 0xffc00000u, 0x7f800001u, 0xff800001u, 0x3eaaaaabu, 0xbeaaaaabu,
    0x4b000001u, 0xcb000001u, 0x34000000u, 0x0d000000u,
};

std::vector<float> make_input(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    uint32_t           s  = seed;
    uint32_t           ec = 0;
    const size_t       ns = sizeof(k_specials) / sizeof(k_specials[0]);
    for (size_t i = 0; i < n; i++) {
        if (i < ns) {
            v[i] = from_bits(k_specials[i]);
        } else if ((i % 13) == 0) {
            v[i] = from_bits(k_specials[(i / 13 + seed) % ns]);
        } else if ((i % 13) == 1) {
            s          = s * 1664525u + 1013904223u;
            const uint32_t mant = (s >> 8) & 0x7fffffu;
            v[i]       = from_bits(((s >> 31) << 31) | mant);  // subnormal
        } else {
            s = s * 1664525u + 1013904223u;
            const uint32_t r = s;
            uint32_t       exp;
            if (ec < 256u) {
                exp = ec;
            } else if (((r >> 16) & 15u) < 8u) {
                exp = (r >> 24) % 123u;
            } else {
                exp = (r >> 24) & 0xffu;
            }
            ec++;
            const uint32_t sgn = (r >> 31) << 31;
            v[i]               = from_bits(sgn | (exp << 23) | (r & 0x7fffffu));
        }
    }
    return v;
}

void run_case(int n, int k, uint32_t seed, size_t & compared, size_t & mismatches, size_t & nan_both) {
    std::vector<float> a = make_input((size_t) n * (size_t) k, seed);
    std::vector<float> b((size_t) k);
    const size_t       ns = sizeof(k_specials) / sizeof(k_specials[0]);
    for (int j = 0; j < k; j++) {
        b[(size_t) j] = from_bits(k_specials[(size_t) (j * 7 + 1) % ns]);
    }
    std::vector<float> out((size_t) n * (size_t) k, 0.0f);

    h1441_host_tensor ta = { a.data(), { n, k, 0, 0, 0 }, { 1, n, 0, 0, 0 } };
    h1441_host_tensor tb = { b.data(), { 1, k, 0, 0, 0 }, { 1, 1, 0, 0, 0 } };
    h1441_host_tensor to = { out.data(), { n, k, 0, 0, 0 }, { 1, n, 0, 0, 0 } };

    const int off[5] = { 0, 0, 0, 0, 0 };
    const int sz[5]  = { (n + 63) / 64, k, 1, 1, 1 };
    h1441_host::set_index_space(off, sz);
    h1443_mul_dim0_main(&ta, &tb, &to, nullptr, nullptr, nullptr);

    for (int j = 0; j < k; j++) {
        for (int i = 0; i < n; i++) {
            const size_t idx  = (size_t) j * (size_t) n + (size_t) i;
            const float  want = a[idx] * b[(size_t) j];
            compared++;
            if (!same_result(out[idx], want, nan_both)) {
                mismatches++;
            }
        }
    }
}

TEST(GaudiH1443Twin, MulDim0BcastMoEAndTails) {
    size_t compared = 0, mismatches = 0, nan_both = 0;
    run_case(2048, 8, 0x1443A1u, compared, mismatches, nan_both);  // deployed MoE {2048, 8}
    run_case(2048, 4, 0x1443A2u, compared, mismatches, nan_both);  // hc-combine width {2048, 4}
    run_case(2050, 8, 0x1443A3u, compared, mismatches, nan_both);  // dim0 tail
    run_case(32, 3, 0x1443A4u, compared, mismatches, nan_both);    // single partial block
    printf("[h1443-twin] mul_dim0 compared=%zu (bitwise, NaN-as-class=%zu) mismatches=%zu\n", compared, nan_both,
           mismatches);
    EXPECT_EQ(mismatches, 0u);
    EXPECT_EQ(compared, (size_t) 2048 * 8 + (size_t) 2048 * 4 + (size_t) 2050 * 8 + (size_t) 32 * 3);
}

}  // namespace
