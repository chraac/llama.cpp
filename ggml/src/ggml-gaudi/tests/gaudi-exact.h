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

// gaudi-exact.h — the device-vs-device comparator the project does not have
// (h890, plan h879).
//
// Why it exists: text is a *coarse* oracle (it hides a logit shift that does
// not move an argmax), and test-backend-ops compares against a tolerance, not
// for equality. Every "is this path exact?" question in the L campaign has
// therefore been answered by construction or by prose. This is the smallest
// thing that decides "these two buffers hold the same words", with the failure
// modes a *plant* can exercise -- because a gate that has never failed is not
// a gate.
//
// Two refusals are deliberate and are the point of the whole file:
//   * an empty buffer                    -- two empty dumps compare equal;
//   * a CONSTANT buffer on either side   -- an unwritten device buffer reads as
//     zeros, and "identical" is then a property of the allocator, not the kernel
//     (this is exactly the trap l8_gate1 hit: "the battery has no RMS_NORM->MUL
//     case; two empty outputs compare equal").
// A caller that legitimately has a constant result must pass a non-constant
// sentinel word or use a different check; the refusal is the feature.

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

struct exact_result {
    size_t       n_words    = 0;
    size_t       n_diff     = 0;       // words whose bits differ
    size_t       first_diff = SIZE_MAX;  // index of the first differing word
    uint32_t     max_ulp    = 0;       // worst finite distance, in ULPs
    size_t       nan_both   = 0;       // both non-finite, bits differ (payload/sign)
    size_t       sign_zero  = 0;       // +0.0 vs -0.0
    bool         refused    = false;
    const char * why        = "";
};

// Order-preserving integer map for f32, so the distance between two finite
// values is |ord(a) - ord(b)| with the sign flip handled once.
static inline int64_t gaudi_exact_ord(int32_t i) {
    return i < 0 ? (int64_t) (0x80000000u - (uint32_t) i) : (int64_t) (uint32_t) i;
}

static inline uint32_t gaudi_exact_ulp32(float a, float b) {
    int32_t ia = 0, ib = 0;
    std::memcpy(&ia, &a, sizeof ia);
    std::memcpy(&ib, &b, sizeof ib);
    const int64_t d = gaudi_exact_ord(ia) - gaudi_exact_ord(ib);
    return (uint32_t) (d < 0 ? -d : d);
}

// One comparison. `bytes` must be a multiple of 4 (the fixtures dump f32).
static inline exact_result gaudi_exact_compare(const void * a, const void * b, size_t bytes) {
    exact_result r;
    if (a == nullptr || b == nullptr) {
        r.refused = true;
        r.why     = "null buffer";
        return r;
    }
    if (bytes == 0) {
        r.refused = true;
        r.why     = "empty dump";
        return r;
    }
    if (bytes % sizeof(uint32_t) != 0) {
        r.refused = true;
        r.why     = "not word-aligned";
        return r;
    }
    const uint32_t * wa = (const uint32_t *) a;
    const uint32_t * wb = (const uint32_t *) b;
    r.n_words = bytes / sizeof(uint32_t);

    // A constant buffer on either side is refused: see the header comment.
    bool a_const = true, b_const = true;
    for (size_t i = 1; i < r.n_words; i++) {
        a_const = a_const && wa[i] == wa[0];
        b_const = b_const && wb[i] == wb[0];
    }
    if (r.n_words == 1) {
        r.refused = true;
        r.why     = "single word (constant by definition)";
        return r;
    }
    if (a_const || b_const) {
        r.refused = true;
        r.why     = a_const && b_const ? "both buffers constant" : "one buffer constant";
        return r;
    }

    for (size_t i = 0; i < r.n_words; i++) {
        if (wa[i] == wb[i]) {
            continue;
        }
        r.n_diff++;
        if (r.first_diff == SIZE_MAX) {
            r.first_diff = i;
        }
        float fa = 0.0f, fb = 0.0f;
        std::memcpy(&fa, &wa[i], sizeof fa);
        std::memcpy(&fb, &wb[i], sizeof fb);
        if (!std::isfinite(fa) || !std::isfinite(fb)) {
            r.nan_both++;
            continue;
        }
        if (fa == 0.0f && fb == 0.0f) {
            r.sign_zero++;
            continue;
        }
        const uint32_t u = gaudi_exact_ulp32(fa, fb);
        if (u > r.max_ulp) {
            r.max_ulp = u;
        }
    }
    return r;
}

// The one predicate a caller should branch on.
static inline bool gaudi_exact_equal(const exact_result & r) {
    return !r.refused && r.n_diff == 0;
}
