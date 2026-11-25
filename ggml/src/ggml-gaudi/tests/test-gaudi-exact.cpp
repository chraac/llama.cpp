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

// test-gaudi-exact.cpp — h890 item 0: the comparator's plants.
//
// Pure host code: no card, no backend, no ggml. It exists because a gate that
// has never failed is not a gate -- each case plants a defect the real rung
// must be able to see, and the refusals are cases where a *vacuous* PASS would
// otherwise be reported.

#include "gaudi-exact.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace {

// A non-constant f32 vector the plant can perturb.
std::vector<float> sample(size_t n) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; i++) {
        v[i] = (float) ((i * 37 + 11) % 101) * 0.125f - 6.0f;
    }
    return v;
}

}  // namespace

TEST(GaudiExact, IdenticalIsZero) {
    const auto v = sample(64);
    const auto r = gaudi_exact_compare(v.data(), v.data(), v.size() * sizeof(float));
    ASSERT_FALSE(r.refused) << r.why;
    EXPECT_EQ(r.n_diff, 0u);
    EXPECT_EQ(r.max_ulp, 0u);
    EXPECT_TRUE(gaudi_exact_equal(r));
}

TEST(GaudiExact, OneFlippedWordIsLocated) {
    auto a = sample(64);
    auto b = a;
    const size_t at = 17;
    b[at] = a[at] + 1.0f;
    const auto r = gaudi_exact_compare(a.data(), b.data(), a.size() * sizeof(float));
    ASSERT_FALSE(r.refused) << r.why;
    EXPECT_EQ(r.n_diff, 1u);
    EXPECT_EQ(r.first_diff, at);      // the index is the deliverable
    EXPECT_FALSE(gaudi_exact_equal(r));
}

TEST(GaudiExact, MantissaLsbIsOneUlp) {
    auto a = sample(64);
    auto b = a;
    const size_t at = 5;
    uint32_t bits = 0;
    std::memcpy(&bits, &a[at], sizeof bits);
    bits ^= 1u;  // lowest mantissa bit
    std::memcpy(&b[at], &bits, sizeof bits);
    const auto r = gaudi_exact_compare(a.data(), b.data(), a.size() * sizeof(float));
    ASSERT_FALSE(r.refused) << r.why;
    EXPECT_EQ(r.n_diff, 1u);
    EXPECT_EQ(r.max_ulp, 1u);
}

TEST(GaudiExact, SignZeroIsClassified) {
    auto a = sample(64);
    auto b = a;
    a[3] = 0.0f;
    b[3] = -0.0f;
    const auto r = gaudi_exact_compare(a.data(), b.data(), a.size() * sizeof(float));
    ASSERT_FALSE(r.refused) << r.why;
    EXPECT_EQ(r.n_diff, 1u);
    EXPECT_EQ(r.sign_zero, 1u);       // not a numeric difference, but not equal bits
    EXPECT_EQ(r.max_ulp, 0u);
}

TEST(GaudiExact, EmptyIsRefused) {
    EXPECT_TRUE(gaudi_exact_compare(nullptr, nullptr, 0).refused);
    float one = 1.0f;
    EXPECT_TRUE(gaudi_exact_compare(&one, &one, 0).refused);
}

TEST(GaudiExact, ConstantIsRefused) {
    // The trap this file exists for: an unwritten device buffer reads as zeros,
    // and two of them compare equal. That must never read as PASS.
    std::vector<float> z(64, 0.0f);
    const auto r = gaudi_exact_compare(z.data(), z.data(), z.size() * sizeof(float));
    EXPECT_TRUE(r.refused);
    EXPECT_STREQ(r.why, "both buffers constant");
    EXPECT_FALSE(gaudi_exact_equal(r));
}

TEST(GaudiExact, OneConstantIsRefused) {
    auto a = sample(64);
    std::vector<float> c(64, 3.25f);
    const auto r = gaudi_exact_compare(a.data(), c.data(), a.size() * sizeof(float));
    EXPECT_TRUE(r.refused);
}

TEST(GaudiExact, NanPayloadDifferIsNotANumber) {
    auto a = sample(64);
    auto b = a;
    a[9] = std::numeric_limits<float>::quiet_NaN();
    b[9] = std::numeric_limits<float>::quiet_NaN();
    uint32_t bits = 0;
    std::memcpy(&bits, &b[9], sizeof bits);
    bits ^= 0x1u;  // a different NaN payload
    std::memcpy(&b[9], &bits, sizeof bits);
    const auto r = gaudi_exact_compare(a.data(), b.data(), a.size() * sizeof(float));
    ASSERT_FALSE(r.refused) << r.why;
    EXPECT_EQ(r.n_diff, 1u);
    EXPECT_EQ(r.nan_both, 1u);        // counted as payload-only, not as a ULP
}

TEST(GaudiExact, UngappedBytesAreRefused) {
    const auto v = sample(16);
    const auto r = gaudi_exact_compare(v.data(), v.data(), v.size() * sizeof(float) - 1);
    EXPECT_TRUE(r.refused);
    EXPECT_STREQ(r.why, "not word-aligned");
}
