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

// test-gaudi-f16-copy.cpp — the host-side gate for the resident f16 copy
// (h1363): a Q4_0 / F32 / F16 weight -> the [N][K] K-contiguous f16 plane the
// MME `abt` B operand reads.
//
// Reference: ggml's own Q4_0 dequantizer reached through the ggml type traits
// (`ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float` == dequantize_row_q4_0),
// then `ggml_fp32_to_fp16` per element. Every element of the produced plane
// must match that reference bit-for-bit at the linear `[N][K]` offset
// `r*K + k`; a sentinel slack past `N*K` catches over-writes; the builder's
// returned element count is checked as well.
//
// GAUDI_F16_COPY_PLANT (read once at test start) flips bit 0 of the expected
// element (0,0) of every shape so the gate can be proven to fail. It must not
// be set in a normal run.

#include "gaudi-f16-copy.h"

#include "ggml.h"

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_set>
#include <vector>

namespace {

using ggml::gaudi::f16_plane_build_host;
using ggml::gaudi::f16_plane_build_host_q4_0;
using ggml::gaudi::f16_plane_element_index;
using ggml::gaudi::f16_plane_layout_gate;
using ggml::gaudi::f16_plane_spec;
using ggml::gaudi::f16_plane_spec_of;
using ggml::gaudi::q4_f16_load_cooldown_ms_parse;
using ggml::gaudi::q4_f16_load_mode;
using ggml::gaudi::q4_f16_load_mode_parse;

constexpr size_t kSlackElements = 256;
constexpr uint16_t kSentinel = 0xA5A5u;

// ggml's q4_0 block: fp16 delta followed by 16 bytes of nibble pairs.
struct q4_0_block {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(q4_0_block) == 18, "q4_0 block layout");

// Read once, at test start; no per-call environment access.
bool plant_expected() {
    static const bool planted = [] {
        const char * p = std::getenv("GAUDI_F16_COPY_PLANT");
        const bool on = p != nullptr && p[0] != '\0' && std::strcmp(p, "0") != 0;
        if (on) {
            std::printf("[f16-copy] GAUDI_F16_COPY_PLANT set: expected element (0,0) is corrupted per shape\n");
        }
        return on;
    }();
    return planted;
}

uint32_t lcg(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

uint64_t fnv1a(const uint8_t * p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

// Scale palette: positive, negative, subnormal and near-subnormal f16 values.
constexpr uint16_t kScales[] = {
    0x3C00, 0xBC00, 0x0001, 0x8001, 0x0400, 0x8400, 0x37FF, 0xB7FF,
    0x0003, 0x8002, 0x7BFF, 0xFBFF, 0x3555, 0xB555, 0x03FF, 0x83FF,
};

// Deterministic pseudo-random Q4_0 image. Block (0,0) is fixed to delta -1.0
// and a full 0..15 nibble ramp so every shape exercises negative scales, the
// full nibble range, and a known element pattern at linear offsets 0 and 16.
std::vector<uint8_t> make_q4_0(uint32_t n, uint32_t k) {
    const uint32_t blocks_per_row = k / 32;
    const size_t row_bytes = static_cast<size_t>(blocks_per_row) * sizeof(q4_0_block);
    std::vector<uint8_t> src(static_cast<size_t>(n) * row_bytes);
    uint32_t seed = 0x12345678u ^ (n * 131u + k);

    for (uint32_t r = 0; r < n; ++r) {
        for (uint32_t b = 0; b < blocks_per_row; ++b) {
            uint8_t * blk = src.data() + static_cast<size_t>(r) * row_bytes +
                            static_cast<size_t>(b) * sizeof(q4_0_block);
            uint16_t d;
            if (r == 0 && b == 0) {
                d = 0xBC00u;  // -1.0
            } else {
                d = kScales[(r * 7u + b * 3u + (lcg(seed) & 0xFu)) % 16u];
            }
            std::memcpy(blk, &d, sizeof(d));
            for (uint32_t j = 0; j < 16; ++j) {
                uint8_t lo, hi;
                if (r == 0 && b == 0) {
                    lo = static_cast<uint8_t>(j);          // 0..15
                    hi = static_cast<uint8_t>(15u - j);    // 15..0
                } else if (((b + r) % 5u) == 0) {
                    lo = static_cast<uint8_t>(j & 0xFu);
                    hi = static_cast<uint8_t>((15u - j) & 0xFu);
                } else {
                    const uint32_t x = lcg(seed);
                    lo = static_cast<uint8_t>((x >> 8) & 0xFu);
                    hi = static_cast<uint8_t>((x >> 16) & 0xFu);
                }
                blk[2 + j] = static_cast<uint8_t>((hi << 4) | lo);
            }
        }
    }
    return src;
}

void check_rows_distinct_q4_0(const std::vector<uint8_t> & src, uint32_t n, uint32_t k) {
    const size_t row_bytes = static_cast<size_t>(k / 32) * sizeof(q4_0_block);
    std::unordered_set<uint64_t> seen;
    seen.reserve(static_cast<size_t>(n) * 2 + 1);
    for (uint32_t r = 0; r < n; ++r) {
        const uint64_t h = fnv1a(src.data() + static_cast<size_t>(r) * row_bytes, row_bytes);
        EXPECT_TRUE(seen.insert(h).second)
            << "Q4_0 " << n << "x" << k << ": row " << r << " is not distinct";
    }
    if (n > 1 && n <= 64) {
        for (uint32_t a = 0; a < n; ++a) {
            for (uint32_t b = a + 1; b < n; ++b) {
                EXPECT_NE(std::memcmp(src.data() + static_cast<size_t>(a) * row_bytes,
                                      src.data() + static_cast<size_t>(b) * row_bytes, row_bytes),
                          0)
                    << "Q4_0 " << n << "x" << k << ": rows " << a << " and " << b << " identical";
            }
        }
    }
}

void check_q4_0_shape(uint32_t n, uint32_t k) {
    const ggml_type_traits * traits = ggml_get_type_traits(GGML_TYPE_Q4_0);
    ASSERT_NE(traits, nullptr);
    ASSERT_NE(traits->to_float, nullptr);

    const std::vector<uint8_t> src = make_q4_0(n, k);
    check_rows_distinct_q4_0(src, n, k);

    const size_t row_bytes = static_cast<size_t>(k / 32) * sizeof(q4_0_block);
    const size_t count = static_cast<size_t>(n) * k;
    std::vector<uint16_t> dst(count + kSlackElements, kSentinel);

    const size_t written = f16_plane_build_host_q4_0(src.data(), n, k, dst.data());
    ASSERT_EQ(written, count) << "Q4_0 " << n << "x" << k << ": reported element count";

    const bool plant = plant_expected();
    std::vector<float> ref_f32(k);
    uint64_t mismatches = 0;
    for (uint32_t r = 0; r < n; ++r) {
        traits->to_float(src.data() + static_cast<size_t>(r) * row_bytes,
                         ref_f32.data(), static_cast<int64_t>(k));
        for (uint32_t c = 0; c < k; ++c) {
            uint16_t want = ggml_fp32_to_fp16(ref_f32[c]);
            if (plant && r == 0 && c == 0) {
                want ^= 1u;
            }
            const uint16_t got = dst[static_cast<size_t>(r) * k + c];
            if (got != want) {
                if (mismatches < 8) {
                    std::printf("  [f16-copy] Q4_0 %ux%u row %u k %u: got 0x%04x want 0x%04x\n",
                                n, k, r, c, got, want);
                }
                ++mismatches;
            }
        }
    }

    // Deliberate linear-offset probes. Block (0,0) has d = -1 and nibble ramp:
    // element (0,0) = -1 * (0 - 8) = +8; element (0,16) = -1 * (15 - 8) = -7.
    EXPECT_EQ(dst[f16_plane_element_index(0, 0, k)], ggml_fp32_to_fp16(8.0f))
        << "Q4_0 " << n << "x" << k << ": element (0,0) at offset 0";
    EXPECT_EQ(dst[f16_plane_element_index(0, 16, k)], ggml_fp32_to_fp16(-7.0f))
        << "Q4_0 " << n << "x" << k << ": element (0,16) at offset 16";

    // And a probe on a non-first row through the full offset formula.
    const uint32_t pr = n > 1 ? 1u : 0u;
    const uint32_t pk = k > 1 ? k - 1u : 0u;
    const size_t probe_idx = f16_plane_element_index(pr, pk, k);
    EXPECT_EQ(probe_idx, static_cast<size_t>(pr) * k + pk);
    traits->to_float(src.data() + static_cast<size_t>(pr) * row_bytes,
                     ref_f32.data(), static_cast<int64_t>(k));
    EXPECT_EQ(dst[probe_idx], ggml_fp32_to_fp16(ref_f32[pk]))
        << "Q4_0 " << n << "x" << k << ": element (" << pr << "," << pk << ") at offset " << probe_idx;

    size_t slack_bad = 0;
    for (size_t i = count; i < count + kSlackElements; ++i) {
        if (dst[i] != kSentinel) {
            ++slack_bad;
        }
    }
    EXPECT_EQ(slack_bad, 0u) << "Q4_0 " << n << "x" << k << ": wrote past N*K elements";
    EXPECT_EQ(mismatches, 0u) << "Q4_0 " << n << "x" << k << ": bit-exact vs CPU reference";

    std::printf("[f16-copy] Q4_0 %ux%u: elements %llu, mismatches %llu, slack_bad %zu, reported_count %llu\n",
                n, k, static_cast<unsigned long long>(count),
                static_cast<unsigned long long>(mismatches), slack_bad,
                static_cast<unsigned long long>(written));
}

void make_view(ggml_tensor & w, ggml_type type, uint32_t n, uint32_t k, void * data) {
    std::memset(&w, 0, sizeof(w));
    w.type  = type;
    w.ne[0] = k;
    w.ne[1] = n;
    w.ne[2] = 1;
    w.ne[3] = 1;
    w.nb[0] = ggml_type_size(type);
    w.nb[1] = ggml_row_size(type, k);
    w.nb[2] = w.nb[1] * n;
    w.nb[3] = w.nb[2];
    w.data  = data;
}

void check_f32_shape(uint32_t n, uint32_t k) {
    const size_t count = static_cast<size_t>(n) * k;
    std::vector<float> src(count);
    uint32_t seed = 0xF32F3200u ^ (n * 131u + k);
    for (size_t i = 0; i < count; ++i) {
        const uint32_t x = lcg(seed);
        const int32_t v = static_cast<int32_t>(x & 0xFFFFFFu) - 0x800000;
        src[i] = static_cast<float>(v) / 1048576.0f;  // roughly [-8, 8], deterministic
    }
    for (uint32_t a = 0; a < n; ++a) {
        for (uint32_t b = a + 1; b < n; ++b) {
            EXPECT_NE(std::memcmp(&src[static_cast<size_t>(a) * k], &src[static_cast<size_t>(b) * k],
                                  static_cast<size_t>(k) * sizeof(float)),
                      0)
                << "F32 " << n << "x" << k << ": rows " << a << " and " << b << " identical";
        }
    }

    ggml_tensor w;
    make_view(w, GGML_TYPE_F32, n, k, src.data());
    f16_plane_spec spec;
    ASSERT_TRUE(f16_plane_spec_of(&w, &spec));
    ASSERT_EQ(spec.n, n);
    ASSERT_EQ(spec.k, k);

    std::vector<uint16_t> dst(count + kSlackElements, kSentinel);
    const size_t written = f16_plane_build_host(&w, spec, dst.data());
    ASSERT_EQ(written, count) << "F32 " << n << "x" << k << ": reported element count";

    const bool plant = plant_expected();
    size_t mismatches = 0;
    for (size_t i = 0; i < count; ++i) {
        uint16_t want = ggml_fp32_to_fp16(src[i]);
        if (plant && i == 0) {
            want ^= 1u;
        }
        if (dst[i] != want) {
            if (mismatches < 8) {
                std::printf("  [f16-copy] F32 %ux%u element %zu: got 0x%04x want 0x%04x\n",
                            n, k, i, dst[i], want);
            }
            ++mismatches;
        }
    }

    const uint32_t pr = n > 1 ? 1u : 0u;
    const uint32_t pk = k > 1 ? k - 1u : 0u;
    const size_t probe_idx = f16_plane_element_index(pr, pk, k);
    EXPECT_EQ(probe_idx, static_cast<size_t>(pr) * k + pk);
    EXPECT_EQ(dst[probe_idx], ggml_fp32_to_fp16(src[static_cast<size_t>(pr) * k + pk]));

    size_t slack_bad = 0;
    for (size_t i = count; i < count + kSlackElements; ++i) {
        if (dst[i] != kSentinel) {
            ++slack_bad;
        }
    }
    EXPECT_EQ(slack_bad, 0u) << "F32 " << n << "x" << k << ": wrote past N*K elements";
    EXPECT_EQ(mismatches, 0u) << "F32 " << n << "x" << k;

    std::printf("[f16-copy] F32 %ux%u: elements %llu, mismatches %zu, slack_bad %zu, reported_count %llu\n",
                n, k, static_cast<unsigned long long>(count), mismatches, slack_bad,
                static_cast<unsigned long long>(written));
}

void check_f16_shape(uint32_t n, uint32_t k) {
    const size_t count = static_cast<size_t>(n) * k;
    std::vector<uint16_t> src(count);
    uint32_t seed = 0xF16F1600u ^ (n * 131u + k);
    for (size_t i = 0; i < count; ++i) {
        src[i] = static_cast<uint16_t>(lcg(seed) >> 16);
    }
    for (uint32_t a = 0; a < n; ++a) {
        for (uint32_t b = a + 1; b < n; ++b) {
            EXPECT_NE(std::memcmp(&src[static_cast<size_t>(a) * k], &src[static_cast<size_t>(b) * k],
                                  static_cast<size_t>(k) * sizeof(uint16_t)),
                      0)
                << "F16 " << n << "x" << k << ": rows " << a << " and " << b << " identical";
        }
    }

    ggml_tensor w;
    make_view(w, GGML_TYPE_F16, n, k, src.data());
    f16_plane_spec spec;
    ASSERT_TRUE(f16_plane_spec_of(&w, &spec));
    ASSERT_EQ(spec.n, n);
    ASSERT_EQ(spec.k, k);

    std::vector<uint16_t> dst(count + kSlackElements, kSentinel);
    const size_t written = f16_plane_build_host(&w, spec, dst.data());
    ASSERT_EQ(written, count) << "F16 " << n << "x" << k << ": reported element count";

    const bool plant = plant_expected();
    size_t mismatches = 0;
    for (size_t i = 0; i < count; ++i) {
        uint16_t want = src[i];  // the F16 path is the identity image
        if (plant && i == 0) {
            want ^= 1u;
        }
        if (dst[i] != want) {
            if (mismatches < 8) {
                std::printf("  [f16-copy] F16 %ux%u element %zu: got 0x%04x want 0x%04x\n",
                            n, k, i, dst[i], want);
            }
            ++mismatches;
        }
    }

    const uint32_t pr = n > 1 ? 1u : 0u;
    const uint32_t pk = k > 1 ? k - 1u : 0u;
    const size_t probe_idx = f16_plane_element_index(pr, pk, k);
    EXPECT_EQ(probe_idx, static_cast<size_t>(pr) * k + pk);
    EXPECT_EQ(dst[probe_idx], src[static_cast<size_t>(pr) * k + pk]);

    size_t slack_bad = 0;
    for (size_t i = count; i < count + kSlackElements; ++i) {
        if (dst[i] != kSentinel) {
            ++slack_bad;
        }
    }
    EXPECT_EQ(slack_bad, 0u) << "F16 " << n << "x" << k << ": wrote past N*K elements";
    EXPECT_EQ(mismatches, 0u) << "F16 " << n << "x" << k;

    std::printf("[f16-copy] F16 %ux%u: elements %llu, mismatches %zu, slack_bad %zu, reported_count %llu\n",
                n, k, static_cast<unsigned long long>(count), mismatches, slack_bad,
                static_cast<unsigned long long>(written));
}

}  // namespace

TEST(GaudiF16Copy, LayoutGate) {
    EXPECT_TRUE(f16_plane_layout_gate());
}

TEST(GaudiF16Copy, Q4_0MatchesCpuDequant) {
    check_q4_0_shape(1, 32);
    check_q4_0_shape(3, 96);
    check_q4_0_shape(7, 160);
    check_q4_0_shape(2, 5120);
    check_q4_0_shape(17408, 5120);
}

TEST(GaudiF16Copy, F32MatchesRoundedSource) {
    check_f32_shape(1, 32);
    check_f32_shape(3, 96);
}

TEST(GaudiF16Copy, F16IsIdentity) {
    check_f16_shape(1, 32);
    check_f16_shape(3, 96);
    check_f16_shape(7, 160);
}

TEST(GaudiF16Copy, Q4_0ThreadedMatchesSerialAndDeterministic) {
    const ggml_type_traits * traits = ggml_get_type_traits(GGML_TYPE_Q4_0);
    ASSERT_NE(traits, nullptr);
    ASSERT_NE(traits->to_float, nullptr);
    ASSERT_GE(ggml::gaudi::kQ4F16PlaneMaxWorkers, 2u);

    // Both shapes are above the threading threshold; 37 rows also checks an
    // uneven split across workers. The reference is built serially row by row
    // through ggml's own to_float + ggml_fp32_to_fp16.
    const uint32_t shapes[][2] = {{64, 4096}, {37, 4096}};
    const bool plant = plant_expected();
    for (const auto & shape : shapes) {
        const uint32_t n = shape[0];
        const uint32_t k = shape[1];
        const size_t count = static_cast<size_t>(n) * k;
        ASSERT_GE(count, ggml::gaudi::kQ4F16PlaneThreadMinElements);
        const std::vector<uint8_t> src = make_q4_0(n, k);
        const size_t row_bytes = static_cast<size_t>(k / 32) * sizeof(q4_0_block);

        std::vector<uint16_t> first(count + kSlackElements, kSentinel);
        std::vector<uint16_t> second(count + kSlackElements, kSentinel);
        ASSERT_EQ(f16_plane_build_host_q4_0(src.data(), n, k, first.data()), count);
        ASSERT_EQ(f16_plane_build_host_q4_0(src.data(), n, k, second.data()), count);

        std::vector<uint16_t> serial(count, 0);
        std::vector<float> row_f32(k);
        for (uint32_t r = 0; r < n; ++r) {
            traits->to_float(src.data() + static_cast<size_t>(r) * row_bytes, row_f32.data(),
                             static_cast<int64_t>(k));
            for (uint32_t c = 0; c < k; ++c) {
                serial[static_cast<size_t>(r) * k + c] = ggml_fp32_to_fp16(row_f32[c]);
            }
        }
        if (plant) {
            serial[0] ^= 1u;
        }

        size_t mismatches_serial = 0;
        size_t mismatches_determinism = 0;
        for (size_t i = 0; i < count; ++i) {
            if (first[i] != serial[i]) {
                if (mismatches_serial < 8) {
                    std::printf("  [f16-copy] threaded Q4_0 %ux%u element %zu: got 0x%04x want 0x%04x\n",
                                n, k, i, first[i], serial[i]);
                }
                ++mismatches_serial;
            }
            if (first[i] != second[i]) {
                ++mismatches_determinism;
            }
        }
        size_t slack_bad = 0;
        for (size_t i = count; i < count + kSlackElements; ++i) {
            if (first[i] != kSentinel || second[i] != kSentinel) {
                ++slack_bad;
            }
        }
        EXPECT_EQ(mismatches_serial, 0u)
            << "Q4_0 " << n << "x" << k << ": threaded plane differs from serial reference";
        EXPECT_EQ(mismatches_determinism, 0u)
            << "Q4_0 " << n << "x" << k << ": two threaded builds differ";
        EXPECT_EQ(slack_bad, 0u) << "Q4_0 " << n << "x" << k << ": wrote past N*K elements";
        std::printf("[f16-copy] threaded vs serial Q4_0 %ux%u: elements %llu, serial_mismatches %zu, "
                    "determinism_mismatches %zu, slack_bad %zu\n",
                    n, k, static_cast<unsigned long long>(count), mismatches_serial,
                    mismatches_determinism, slack_bad);
    }
}

TEST(GaudiF16Copy, Q4_0RefusesInvalidShape) {
    uint16_t dst[16];
    for (uint16_t & v : dst) {
        v = kSentinel;
    }
    const uint8_t src[32] = {};
    EXPECT_EQ(f16_plane_build_host_q4_0(src, 1, 31, dst), 0u);
    EXPECT_EQ(f16_plane_build_host_q4_0(src, 1, 0, dst), 0u);
    EXPECT_EQ(f16_plane_build_host_q4_0(src, 0, 32, dst), 0u);
    EXPECT_EQ(f16_plane_build_host_q4_0(nullptr, 1, 32, dst), 0u);
    EXPECT_EQ(f16_plane_build_host_q4_0(src, 1, 32, nullptr), 0u);
    for (uint16_t v : dst) {
        EXPECT_EQ(v, kSentinel);
    }
}

TEST(GaudiF16Copy, TimingQ4_0_17408x5120) {
    constexpr uint32_t n = 17408;
    constexpr uint32_t k = 5120;
    const std::vector<uint8_t> src = make_q4_0(n, k);
    const size_t count = static_cast<size_t>(n) * k;
    std::vector<uint16_t> dst(count);  // pages are touched before the clock starts

    const auto t0 = std::chrono::steady_clock::now();
    const size_t written = f16_plane_build_host_q4_0(src.data(), n, k, dst.data());
    const auto t1 = std::chrono::steady_clock::now();

    ASSERT_EQ(written, count);
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    const double ns_per_element = us * 1000.0 / static_cast<double>(count);
    constexpr double kModelElements = 26.05e9;
    const double projected_s = ns_per_element * kModelElements / 1e9;

    std::printf("[f16-copy] timing Q4_0 17408x5120: %.1f us, %.3f ns/element, "
                "projected 26.05e9 elements = %.1f s (threaded builder)\n",
                us, ns_per_element, projected_s);
    if (projected_s >= 300.0) {
        std::printf("[f16-copy] WARNING: projected load %.1f s exceeds the 300 s budget\n",
                    projected_s);
    }
    EXPECT_GT(us, 0.0);
    EXPECT_LT(projected_s, 300.0) << "projected load time exceeds 300 s";
}

// h1396 P2 — GGML_GAUDI_Q4_F16_LOAD_MODE parse: unset / empty / "tpc" are the
// default; exact "host_layout" is the P2 arm; anything else is refused to the
// default (the singleton additionally warns once).
TEST(GaudiF16Copy, LoadModeKnobParse) {
    EXPECT_EQ(static_cast<int>(q4_f16_load_mode_parse(nullptr)),
              static_cast<int>(q4_f16_load_mode::tpc));
    EXPECT_EQ(static_cast<int>(q4_f16_load_mode_parse("")),
              static_cast<int>(q4_f16_load_mode::tpc));
    EXPECT_EQ(static_cast<int>(q4_f16_load_mode_parse("tpc")),
              static_cast<int>(q4_f16_load_mode::tpc));
    EXPECT_EQ(static_cast<int>(q4_f16_load_mode_parse("host_layout")),
              static_cast<int>(q4_f16_load_mode::host_layout));
    for (const char * v : { "0", "1", "host", "HOST_LAYOUT", "host_layout ", " tpc", "abt" }) {
        EXPECT_EQ(static_cast<int>(q4_f16_load_mode_parse(v)),
                  static_cast<int>(q4_f16_load_mode::tpc))
            << v;
    }
}

// h1396 P1 — GGML_GAUDI_Q4_F16_LOAD_COOLDOWN_MS parse: decimal milliseconds;
// unset / empty / "0" / non-numeric / negative / out-of-range = 0 (no sleep).
TEST(GaudiF16Copy, LoadCooldownMsParse) {
    EXPECT_EQ(q4_f16_load_cooldown_ms_parse(nullptr), 0);
    EXPECT_EQ(q4_f16_load_cooldown_ms_parse(""), 0);
    EXPECT_EQ(q4_f16_load_cooldown_ms_parse("0"), 0);
    EXPECT_EQ(q4_f16_load_cooldown_ms_parse("000"), 0);
    EXPECT_EQ(q4_f16_load_cooldown_ms_parse("-5"), 0);
    EXPECT_EQ(q4_f16_load_cooldown_ms_parse("+5"), 0);
    EXPECT_EQ(q4_f16_load_cooldown_ms_parse("abc"), 0);
    EXPECT_EQ(q4_f16_load_cooldown_ms_parse("12x"), 0);
    EXPECT_EQ(q4_f16_load_cooldown_ms_parse(" 5"), 0);
    EXPECT_EQ(q4_f16_load_cooldown_ms_parse("99999999999999999999"), 0);
    EXPECT_EQ(q4_f16_load_cooldown_ms_parse("1"), 1);
    EXPECT_EQ(q4_f16_load_cooldown_ms_parse("250"), 250);
    EXPECT_EQ(q4_f16_load_cooldown_ms_parse("007"), 7);
    EXPECT_EQ(q4_f16_load_cooldown_ms_parse("15000"), 15000);
}

// h1364b — the TPC builder's shape contract and memory sizing. The blk128
// dequant kernel stores 128-row f16 vectors, so n must be a 128 multiple and
// k a 32-block multiple; the extra device bytes are the blk128 q+d planes
// (n_pad a 512-row multiple), the same byte volume as the original Q4_0.
TEST(GaudiF16Copy, TpcBuilderContract) {
    EXPECT_TRUE(ggml::gaudi::f16_plane_tpc_eligible(17408, 5120));
    EXPECT_TRUE(ggml::gaudi::f16_plane_tpc_eligible(5120, 17408));
    EXPECT_TRUE(ggml::gaudi::f16_plane_tpc_eligible(128, 32));
    EXPECT_FALSE(ggml::gaudi::f16_plane_tpc_eligible(0, 5120));
    EXPECT_FALSE(ggml::gaudi::f16_plane_tpc_eligible(4160, 5120));  // 4160 % 128 != 0
    EXPECT_FALSE(ggml::gaudi::f16_plane_tpc_eligible(5120, 48));    // 48 % 32 != 0 (q4_0 block is 32)
    EXPECT_EQ(ggml::gaudi::f16_plane_blk128_bytes(17408, 5120),
              size_t(17408) * 2560u + size_t(17408) * 160u * 2u);
    // n not a 512 multiple pads the q/d planes to 512 rows.
    EXPECT_EQ(ggml::gaudi::f16_plane_blk128_bytes(128, 32), size_t(512) * 16u + size_t(512) * 1u * 2u);
    EXPECT_EQ(ggml::gaudi::f16_plane_blk128_bytes(4160, 5120), size_t(0));
}
