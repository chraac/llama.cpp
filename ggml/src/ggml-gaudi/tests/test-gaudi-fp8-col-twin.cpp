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

// tests/test-gaudi-fp8-col-twin.cpp — h1450 route C: host twin for the
// per-column dynamic FP8 activation scale pair used by the MoE down
// projection (b_rows == 8 columns):
//
//   (i)  kernels/fp8_amax_cols_f32_gaudi2.c   x {K, n_cols} -> partial {64, n_cols}
//   (ii) kernels/fp8_quant_dyn_cols_f32_gaudi2.c
//                                             x + partial -> a {K, n_cols} +
//                                             x_scale {n_cols}
//
// Both real kernel sources are compiled with the TPC intrinsics swapped for
// the scalar model in h1441-host-twin-shim.h. The references are the host
// codec in gaudi-fp8.h (encode_fp8_143) and the kernel's documented arithmetic:
// per-column amax over a column's 64 partials, scale = amax * (1/240),
// guarded reciprocal multiply, RNE + clip + fp8_bias7 convert with -0 -> 0x00
// and NaN -> 0x7F.
//
// The reciprocal is the TPC reciprocal_f32 intrinsic (the shim models 1/x);
// scales whose reciprocal is exact (amax chosen so scale is a power of two)
// are compared bitwise; every other value is kept off the fp8 rounding
// midpoints, the fp8_kernels sim twin's rule. Partials and scales are compared
// bit for bit.
//
// Cases: the real down shape (K = 512, 8 columns), gate/up's single-column
// form (K = 2048, 1 column), a K tail (K = 300, 3 columns), a tiny K (K = 40),
// an all-NaN column (amax 0 -> scale 0 -> finite values 0x00, NaN 0x7F), and
// planted faults (wrong column, wrong scale, swapped partial) which MUST be
// caught by the same comparator.
//
// Host-only: no card, no backend, no ggml tensors.

#include "h1441-host-twin-shim.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../gaudi-fp8.h"  // encode_fp8_143 (the sim twin's reference codec)

#define GAUDI_H1441_HOST_TWIN 1

#define main h1450_fp8_amax_cols_main
#include "../kernels/fp8_amax_cols_f32_gaudi2.c"
#undef main

#define main h1450_fp8_quant_dyn_cols_main
#include "../kernels/fp8_quant_dyn_cols_f32_gaudi2.c"
#undef main
#undef GAUDI_H1441_HOST_TWIN

namespace {

constexpr int kPartials = 64;

uint32_t lcg(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

float rand_signed(uint32_t & s) {
    return ((float) (lcg(s) >> 8) / (float) (1 << 24) - 0.5f) * 2.0f;
}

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

h1441_host_tensor make_f32(float * data, const std::vector<int> & dims) {
    h1441_host_tensor t = {};
    t.data              = data;
    t.elem_size         = 4;
    std::vector<int> st(dims.size(), 1);
    for (size_t i = 1; i < dims.size(); i++) {
        st[i] = st[i - 1] * dims[i - 1];
    }
    for (size_t i = 0; i < dims.size() && i < 5; i++) {
        t.dims[i]    = dims[i];
        t.strides[i] = st[i];
    }
    return t;
}

h1441_host_tensor make_u8(uint8_t * data, const std::vector<int> & dims) {
    h1441_host_tensor t = {};
    t.data              = (float *) data;  // the pointer type is only a carrier
    t.elem_size         = 1;
    std::vector<int> st(dims.size(), 1);
    for (size_t i = 1; i < dims.size(); i++) {
        st[i] = st[i - 1] * dims[i - 1];
    }
    for (size_t i = 0; i < dims.size() && i < 5; i++) {
        t.dims[i]    = dims[i];
        t.strides[i] = st[i];
    }
    return t;
}

// Run the amax_cols kernel the way the launcher partitions dim0: items are
// split across `parts` contiguous ranges (item it = col*64 + g).
void run_amax_cols(const std::vector<float> & x, int K, int n_cols, int parts, std::vector<float> & partial) {
    partial.assign((size_t) kPartials * (size_t) n_cols, -777.0f);
    const int items = kPartials * n_cols;
    if (parts < 1) {
        parts = 1;
    }
    if (parts > items) {
        parts = items;
    }
    const int rows_per = (items + parts - 1) / parts;
    h1441_host_tensor tx   = make_f32(const_cast<float *>(x.data()), { K, n_cols });
    h1441_host_tensor tpar = make_f32(partial.data(), { kPartials, n_cols });
    for (int p = 0; p < parts; p++) {
        const int base = p * rows_per;
        if (base >= items) {
            continue;
        }
        const int size   = std::min(rows_per, items - base);
        const int off[5] = { base, 0, 0, 0, 0 };
        const int sz[5]  = { size, 1, 1, 1, 1 };
        h1441_host::set_index_space(off, sz);
        h1450_fp8_amax_cols_main(&tx, &tpar, nullptr, nullptr, nullptr);
    }
}

// Run the quant_cols kernel: dim0 = nbk * n_cols (k-block fastest), split
// across `parts` contiguous ranges.
void run_quant_cols(const std::vector<float> & x, const std::vector<float> & partial, int K, int n_cols, int parts,
                    std::vector<uint8_t> & a, std::vector<float> & x_scale) {
    a.assign((size_t) K * (size_t) n_cols, 0xA5);
    x_scale.assign((size_t) n_cols, -777.0f);
    const int nbk   = (K + 255) / 256;
    const int items = nbk * n_cols;
    if (parts < 1) {
        parts = 1;
    }
    if (parts > items) {
        parts = items;
    }
    const int rows_per = (items + parts - 1) / parts;
    h1441_host_tensor tx  = make_f32(const_cast<float *>(x.data()), { K, n_cols });
    h1441_host_tensor tpa = make_f32(const_cast<float *>(partial.data()), { kPartials, n_cols });
    h1441_host_tensor ta  = make_u8(a.data(), { K, n_cols });
    h1441_host_tensor txs = make_f32(x_scale.data(), { n_cols });
    for (int p = 0; p < parts; p++) {
        const int base = p * rows_per;
        if (base >= items) {
            continue;
        }
        const int size   = std::min(rows_per, items - base);
        const int off[5] = { base, 0, 0, 0, 0 };
        const int sz[5]  = { size, 1, 1, 1, 1 };
        h1441_host::set_index_space(off, sz);
        h1450_fp8_quant_dyn_cols_main(&tx, &tpa, &ta, &txs, nullptr, nullptr, nullptr);
    }
}

// Host reference for the amax kernel: the shipped fp8_amax_f32 loop per column
// (including the overlap past each item's hi within the column, pad 0 past K).
std::vector<float> amax_cols_ref(const std::vector<float> & x, int K, int n_cols) {
    std::vector<float> out((size_t) kPartials * (size_t) n_cols, 0.0f);
    const int          chunk = ((K + 4095) / 4096) * 64;
    for (int col = 0; col < n_cols; col++) {
        for (int g = 0; g < kPartials; g++) {
            const int lo = g * chunk;
            const int hi = (lo + chunk < K) ? (lo + chunk) : K;
            float     m  = 0.0f;
            for (int i = lo; i < hi; i += 256) {
                for (int l = 0; l < 256; l++) {
                    const int idx = i + l;
                    if (idx < K) {
                        const float v = std::fabs(x[(size_t) col * K + idx]);
                        if (v > m) {
                            m = v;
                        }
                    }
                }
            }
            out[(size_t) col * kPartials + g] = m;
        }
    }
    return out;
}

// Build an activation whose per-column amax is an exact power-of-two scale
// target: column c carries a dominant value of +/-240*2^p (plus a few of the
// same magnitude) and random smaller values elsewhere.
std::vector<float> make_x(int K, int n_cols, uint32_t seed, bool nan_col, int & nan_column) {
    static const float kAmax[] = { 240.0f, 120.0f, 60.0f, 30.0f, 480.0f, 960.0f, 15.0f, 7.5f, 3.75f };
    std::vector<float> x((size_t) K * (size_t) n_cols);
    uint32_t           s = seed;
    nan_column           = -1;
    for (int c = 0; c < n_cols; c++) {
        const float amax = kAmax[(size_t) c % (sizeof(kAmax) / sizeof(kAmax[0]))];
        for (int k = 0; k < K; k++) {
            x[(size_t) c * K + k] = rand_signed(s) * amax * 0.25f;
        }
        // a few dominant values at distinct k positions (so the column max is
        // spread over several partials on larger K)
        for (int t = 0; t < 3; t++) {
            const int pos = (int) ((size_t) (t + 1) * (size_t) (K / 5 + 1) % (size_t) K);
            x[(size_t) c * K + pos] = ((t & 1) ? -1.0f : 1.0f) * amax;
        }
    }
    if (nan_col && n_cols > 1) {
        nan_column = n_cols - 1;
        for (int k = 0; k < K; k++) {
            x[(size_t) nan_column * K + k] = (k & 1) ? from_bits(0x7fc00000u) : from_bits(0x00000000u);
        }
    }
    return x;
}

struct cmp_counts {
    size_t compared   = 0;
    size_t mismatches = 0;
};

void cmp_f32(const std::vector<float> & got, const std::vector<float> & want, cmp_counts & c, const char * tag) {
    const size_t n = std::min(got.size(), want.size());
    for (size_t i = 0; i < n; i++) {
        c.compared++;
        if (to_bits(got[i]) != to_bits(want[i])) {
            if (c.mismatches < 8) {
                std::printf("[h1450-fp8cols] %s: word %zu got %.9g (0x%08x) want %.9g (0x%08x)\n", tag, i,
                            got[i], to_bits(got[i]), want[i], to_bits(want[i]));
            }
            c.mismatches++;
        }
    }
    c.compared += got.size() > n ? got.size() - n : 0;
    c.mismatches += got.size() > n ? got.size() - n : 0;
}

void cmp_cols(const std::vector<uint8_t> & got, const std::vector<uint8_t> & want, cmp_counts & c,
              const char * tag) {
    const size_t n = std::min(got.size(), want.size());
    for (size_t i = 0; i < n; i++) {
        c.compared++;
        if (got[i] != want[i]) {
            if (c.mismatches < 8) {
                std::printf("[h1450-fp8cols] %s: byte %zu got 0x%02x want 0x%02x\n", tag, i, got[i], want[i]);
            }
            c.mismatches++;
        }
    }
    c.compared += got.size() > n ? got.size() - n : 0;
    c.mismatches += got.size() > n ? got.size() - n : 0;
}

// Host reference for the quant kernel given a partial table: per-column amax
// (maxNum over the 64 partials), scale = amax * (1/240), guarded reciprocal
// multiply, convert; -0 -> 0x00, NaN -> 0x7F, saturation and RNE as
// encode_fp8_143.
void quant_cols_ref(const std::vector<float> & x, const std::vector<float> & partial, int K, int n_cols,
                    std::vector<float> & x_scale, std::vector<uint8_t> & a) {
    x_scale.assign((size_t) n_cols, 0.0f);
    a.assign((size_t) K * (size_t) n_cols, 0);
    for (int c = 0; c < n_cols; c++) {
        float amax = partial[(size_t) c * kPartials];
        for (int g = 1; g < kPartials; g++) {
            amax = std::fmax(amax, partial[(size_t) c * kPartials + g]);
        }
        const float scale = amax * (1.0f / 240.0f);
        const float inv   = (scale == 0.0f) ? 0.0f : 1.0f / scale;
        x_scale[(size_t) c] = scale;
        for (int k = 0; k < K; k++) {
            const float v  = x[(size_t) c * K + k];
            const float pv = v * inv;
            uint8_t     code;
            if (pv == 0.0f) {
                code = 0x00;  // the TPC convert normalises -0 to +0
            } else {
                code = ggml::gaudi::fp8::encode_fp8_143(pv);
            }
            a[(size_t) c * K + k] = code;
        }
    }
}

struct case_result {
    cmp_counts amax;
    cmp_counts quant;
};

case_result run_case(int K, int n_cols, int parts, uint32_t seed, bool nan_col) {
    case_result r;
    int         nan_column = -1;
    const std::vector<float> x = make_x(K, n_cols, seed, nan_col, nan_column);

    std::vector<float> partial;
    run_amax_cols(x, K, n_cols, parts, partial);
    const std::vector<float> want_partial = amax_cols_ref(x, K, n_cols);
    cmp_f32(partial, want_partial, r.amax, "amax partials");

    std::vector<uint8_t> a;
    std::vector<float>   xs;
    run_quant_cols(x, want_partial, K, n_cols, parts, a, xs);
    std::vector<float>   want_xs;
    std::vector<uint8_t> want_a;
    quant_cols_ref(x, want_partial, K, n_cols, want_xs, want_a);
    cmp_f32(xs, want_xs, r.quant, "x_scale");
    cmp_cols(a, want_a, r.quant, "quant codes");
    (void) nan_column;
    return r;
}

}  // namespace

TEST(GaudiFp8ColsTwin, DownShapeRealPerColumnAmaxAndScale) {
    // down projection: K = 512, N = 2048, b_rows = 8 columns; 512 amax items
    // and 16 quant items partitioned like the launcher (24 / 16 parts).
    {
        const case_result r = run_case(512, 8, 24, 0x1450A1u, false);
        EXPECT_EQ(r.amax.mismatches, 0u);
        EXPECT_EQ(r.amax.compared, (size_t) kPartials * 8);
        EXPECT_EQ(r.quant.mismatches, 0u);
        EXPECT_EQ(r.quant.compared, (size_t) 8 + (size_t) 512 * 8);
    }
    // one partition: every column's scale is written by its own item.
    {
        const case_result r = run_case(512, 8, 1, 0x1450A2u, false);
        EXPECT_EQ(r.amax.mismatches, 0u);
        EXPECT_EQ(r.quant.mismatches, 0u);
    }
    // a partition split that starts mid-column for several columns: the
    // b == 0 item of each column still writes exactly one scale entry.
    {
        const case_result r = run_case(512, 8, 5, 0x1450A3u, false);
        EXPECT_EQ(r.amax.mismatches, 0u);
        EXPECT_EQ(r.quant.mismatches, 0u);
    }
}

TEST(GaudiFp8ColsTwin, GateUpSingleColumnForm) {
    // the same bodies at n_cols = 1 (K = 2048): scale {1}, codes {K, 1}.
    for (int parts : { 1, 8 }) {
        const case_result r = run_case(2048, 1, parts, 0x1450B1u + (uint32_t) parts, false);
        EXPECT_EQ(r.amax.mismatches, 0u) << "parts " << parts;
        EXPECT_EQ(r.amax.compared, (size_t) kPartials);
        EXPECT_EQ(r.quant.mismatches, 0u) << "parts " << parts;
        EXPECT_EQ(r.quant.compared, (size_t) 1 + (size_t) 2048);
    }
}

TEST(GaudiFp8ColsTwin, TailAndTinyShapes) {
    // K not a multiple of 256 (tail loads bound by dims[0]) and K < 64 (partials
    // past the column are 0).
    for (int K : { 300, 40, 33 }) {
        const case_result r = run_case(K, 3, 7, 0x1450C1u + (uint32_t) K, false);
        EXPECT_EQ(r.amax.mismatches, 0u) << "K " << K;
        EXPECT_EQ(r.amax.compared, (size_t) kPartials * 3);
        EXPECT_EQ(r.quant.mismatches, 0u) << "K " << K;
        EXPECT_EQ(r.quant.compared, (size_t) 3 + (size_t) K * 3);
    }
}

TEST(GaudiFp8ColsTwin, AllNanColumnGivesZeroScale) {
    // an all-NaN/zero column: maxNum keeps 0, scale 0, guarded reciprocal 0,
    // finite values quantise to 0x00 and NaNs stay 0x7F; the other columns are
    // unaffected.
    const int      K      = 512;
    const int      n_cols = 8;
    const case_result r   = run_case(K, n_cols, 16, 0x1450D1u, true);
    EXPECT_EQ(r.amax.mismatches, 0u);
    EXPECT_EQ(r.quant.mismatches, 0u);
    // the NaN column's scale really is 0 and its codes are 0x00 / 0x7F only
    std::vector<uint8_t> a;
    std::vector<float>   xs;
    int                  nan_column = -1;
    const std::vector<float> x = make_x(K, n_cols, 0x1450D1u, true, nan_column);
    run_quant_cols(x, amax_cols_ref(x, K, n_cols), K, n_cols, 16, a, xs);
    ASSERT_EQ(nan_column, n_cols - 1);
    EXPECT_EQ(to_bits(xs[(size_t) nan_column]), 0u) << "all-NaN column scale must be +0";
    size_t n_zero = 0, n_nan = 0;
    for (int k = 0; k < K; k++) {
        const uint8_t c = a[(size_t) nan_column * K + k];
        if (c == 0x00) {
            n_zero++;
        } else if (c == 0x7F) {
            n_nan++;
        }
    }
    EXPECT_EQ(n_zero, (size_t) K / 2);
    EXPECT_EQ(n_nan, (size_t) K / 2);
}

TEST(GaudiFp8ColsTwin, PlantedFaultsMustFail) {
    // Every planted fault runs the same comparator and must report mismatches.
    const int      K      = 512;
    const int      n_cols = 8;
    int            nan_column = -1;
    const std::vector<float> x        = make_x(K, n_cols, 0x1450E1u, false, nan_column);
    const std::vector<float> partial  = amax_cols_ref(x, K, n_cols);
    std::vector<uint8_t>     a;
    std::vector<float>       xs;
    run_quant_cols(x, partial, K, n_cols, 16, a, xs);
    std::vector<float>   want_xs;
    std::vector<uint8_t> want_a;
    quant_cols_ref(x, partial, K, n_cols, want_xs, want_a);
    {
        cmp_counts c;
        cmp_cols(a, want_a, c, "control codes");
        cmp_f32(xs, want_xs, c, "control scales");
        EXPECT_EQ(c.mismatches, 0u) << "the clean comparison must pass";
    }
    // 1. wrong column: column 0's codes taken from column 1 (a kernel that
    //    read the wrong activation column).
    {
        std::vector<uint8_t> bad = want_a;
        for (int k = 0; k < K; k++) {
            bad[(size_t) 0 * K + k] = want_a[(size_t) 1 * K + k];
        }
        cmp_counts c;
        cmp_cols(a, bad, c, "planted wrong column");
        EXPECT_GT(c.mismatches, 0u) << "a wrong activation column was not caught";
    }
    // 2. shared scale: every column quantised with column 0's scale (the
    //    single-scale bug this variant exists to avoid).
    {
        std::vector<float>   bad_xs = want_xs;
        std::vector<uint8_t> bad_a  = want_a;
        const float          s0     = want_xs[0];
        const float          inv0   = 1.0f / s0;
        for (int c = 0; c < n_cols; c++) {
            bad_xs[(size_t) c] = s0;
            for (int k = 0; k < K; k++) {
                const float pv = x[(size_t) c * K + k] * inv0;
                bad_a[(size_t) c * K + k] =
                    pv == 0.0f ? 0x00 : ggml::gaudi::fp8::encode_fp8_143(pv);
            }
        }
        cmp_counts c;
        cmp_f32(xs, bad_xs, c, "planted shared scale");
        cmp_cols(a, bad_a, c, "planted shared-scale codes");
        EXPECT_GT(c.mismatches, 0u) << "a single shared scale was not caught";
    }
    // 3. wrong partial: the reference scale computed from a partial table with
    //    two entries of column 0 swapped (a kernel that indexed partials by the
    //    wrong column/lane).
    {
        std::vector<float> bad_p = partial;
        std::swap(bad_p[0], bad_p[(size_t) kPartials]);
        std::vector<float>   bad_xs;
        std::vector<uint8_t> bad_a;
        quant_cols_ref(x, bad_p, K, n_cols, bad_xs, bad_a);
        cmp_counts c;
        cmp_f32(xs, bad_xs, c, "planted wrong partial");
        EXPECT_GT(c.mismatches, 0u) << "a mis-indexed partial was not caught";
    }
}
