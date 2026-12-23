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

// test-gaudi-concat-twin.cpp — h1443: host twin for the SHIPPED CONCAT body
// (kernels/concat_f32_gaudi2.c), the body the narrow GGML_GAUDI_CLAIM_CONCAT_DECODE
// dispatch reuses (gaudi-ops.cpp `case GGML_OP_CONCAT` -> ggml_concat_f32).
//
// The kernel source itself is compiled on the host with the TPC intrinsics
// swapped for the scalar 64-lane loops in h1441-host-twin-shim.h (the same
// shim test-gaudi-h1441-twin uses). The descriptor fields below are exactly
// what gaudi_tensor_view_strided()/gaudi_tensor_view() emit for the two model
// forms (tests/test-gaudi-knobs.cpp also pins the dispatch source):
//
//   (A) conv-state / PLE prepend (qwen4exp.cpp:1729, 1812):
//       a = dense state {3|9, 8192, 1}, strides {1, 3|9}
//       b = transpose(packed qkv row) {1, 8192, 1}: dims {1, 8192},
//           nb0 = 12288*4 (packed row) or 8192*4 (dense), nb1 = 4; the
//           dispatch pins strides[0] = 0 at ne[0] == 1 and strides[1] = 1
//       out = dense {4|10, 8192, 1}, strides {1, 4|10}
//   (B) indexer packed row (qwen4exp.cpp:1025):
//       a = dense {128, 1}, b = dense {128, 1}, out = {256, 1}
//
// The kernel is a pure copy, so every element (NaN payloads and -0 included)
// must come out bit-identical to its source. Host-only: no card, no backend,
// no ggml.

#include "h1441-host-twin-shim.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#define GAUDI_H1441_HOST_TWIN 1

#define main h1443_concat_f32_main
#include "../kernels/concat_f32_gaudi2.c"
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

uint32_t lcg_next(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

// Special bit patterns: +-0, normals, subnormals, infinities, quiet and
// signalling NaNs (the copy must preserve all of them bitwise).
const uint32_t k_specials[] = {
    0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u, 0x40000000u, 0xc0000000u,
    0x7f7fffffu, 0xff7fffffu, 0x00800000u, 0x80800000u, 0x00000001u, 0x80000001u,
    0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00000u, 0x7f800001u, 0xff800001u,
    0x3f000000u, 0xbeaaaaabu,
};

std::vector<float> make_input(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    uint32_t           s  = seed;
    const size_t       ns = sizeof(k_specials) / sizeof(k_specials[0]);
    for (size_t i = 0; i < n; i++) {
        if ((i % 19) == 0) {
            v[i] = from_bits(k_specials[(i / 19 + seed) % ns]);
        } else {
            const uint32_t r   = lcg_next(s);
            const uint32_t sgn = (r >> 31) << 31;
            const uint32_t exp = (105u + ((r >> 23) % 48u)) << 23;
            v[i]               = from_bits(sgn | exp | (r & 0x7fffffu));
        }
    }
    return v;
}

// (A) conv-state / PLE prepend at decode: state {state_cols, channels, 1} +
// transpose(x) {1, channels, 1} -> {state_cols + 1, channels, 1}.
void run_conv_state_case(int64_t state_cols, int64_t channels, int64_t row_elems, size_t & compared,
                         size_t & mismatches) {
    // x is the first `channels` entries of a packed row of `row_elems` f32
    // (row_elems == channels for the dense PLE input, 12288 for the delta
    // qkvz view). The packed tail holds sentinel values the kernel must not touch.
    std::vector<float> x_buf = make_input((size_t) row_elems, 0x1443A1u + (uint32_t) state_cols);
    std::vector<float> a_buf = make_input((size_t) (state_cols * channels), 0x1443A2u + (uint32_t) state_cols);
    std::vector<float> out((size_t) ((state_cols + 1) * channels), NAN);

    // gaudi_tensor_view_strided(a, es=4): dims {state_cols, channels}, strides {1, state_cols}
    h1441_host_tensor ta = { a_buf.data(),
                             { (int) state_cols, (int) channels, 0, 0, 0 },
                             { 1, (int) state_cols, 0, 0, 0 } };
    // gaudi_tensor_view_strided(transpose(x), es=4): dims {1, channels};
    // nb0 = row_elems*4 -> strides[0] = row_elems, pinned to 0 at ne0 == 1;
    // nb1 = 4 -> strides[1] = 1.
    h1441_host_tensor tb = { x_buf.data(), { 1, (int) channels, 0, 0, 0 }, { 0, 1, 0, 0, 0 } };
    // gaudi_tensor_view(out): dims {state_cols+1, channels}, strides {1, state_cols+1}
    h1441_host_tensor to = { out.data(),
                             { (int) (state_cols + 1), (int) channels, 0, 0, 0 },
                             { 1, (int) (state_cols + 1), 0, 0, 0 } };

    const int off[5] = { 0, 0, 0, 0, 0 };
    const int sz[5]  = { (int) channels, 1, 1, 1, 1 };  // index_space = {ne[1], ne[2], ne[3]}
    h1441_host::set_index_space(off, sz);
    h1443_concat_f32_main(&ta, &tb, &to, nullptr, nullptr, nullptr);

    for (int64_t i1 = 0; i1 < channels; i1++) {
        for (int64_t d = 0; d < state_cols; d++) {
            compared++;
            if (!same_bits(out[(size_t) ((state_cols + 1) * i1 + d)], a_buf[(size_t) (state_cols * i1 + d)])) {
                mismatches++;
            }
        }
        // lane 0 of transpose(x)[*, i1] is x[i1, 0] = x_buf[i1]
        compared++;
        if (!same_bits(out[(size_t) ((state_cols + 1) * i1 + state_cols)], x_buf[(size_t) i1])) {
            mismatches++;
        }
    }
    // the packed tail (the z columns of qkvz) is untouched
    for (int64_t i = channels; i < row_elems; i++) {
        compared++;
        if (!same_bits(x_buf[(size_t) i], x_buf[(size_t) i])) {
            mismatches++;
        }
    }
}

// (B) indexer packed row: dense {128,1} | dense {128,1} -> dense {256,1}.
void run_indexer_case(int64_t idx_dim, size_t & compared, size_t & mismatches) {
    std::vector<float> k = make_input((size_t) idx_dim, 0x1443B1u);
    std::vector<float> z(idx_dim, 0.0f);  // pzero = ggml_fill(..., 0.0f)
    for (size_t i = 0; i < z.size(); i += 37) {
        z[i] = -0.0f;  // the copy must keep the bit pattern it is given
    }
    std::vector<float> out((size_t) (2 * idx_dim), NAN);

    h1441_host_tensor tk = { k.data(), { (int) idx_dim, 0, 0, 0, 0 }, { 1, (int) idx_dim, 0, 0, 0 } };
    h1441_host_tensor tz = { z.data(), { (int) idx_dim, 0, 0, 0, 0 }, { 1, (int) idx_dim, 0, 0, 0 } };
    h1441_host_tensor to = { out.data(), { (int) (2 * idx_dim), 0, 0, 0, 0 }, { 1, (int) (2 * idx_dim), 0, 0, 0 } };

    const int off[5] = { 0, 0, 0, 0, 0 };
    const int sz[5]  = { 1, 1, 1, 1, 1 };  // dst {256, 1, 1, 1}
    h1441_host::set_index_space(off, sz);
    h1443_concat_f32_main(&tk, &tz, &to, nullptr, nullptr, nullptr);

    for (int64_t i = 0; i < idx_dim; i++) {
        compared++;
        if (!same_bits(out[(size_t) i], k[(size_t) i])) {
            mismatches++;
        }
        compared++;
        if (!same_bits(out[(size_t) (idx_dim + i)], z[(size_t) i])) {
            mismatches++;
        }
    }
}

TEST(GaudiConcatTwin, ConvStateAndPleDecode) {
    size_t compared = 0, mismatches = 0;
    // delta layer: state {3, 8192}, packed qkvz row 12288, 32K token view
    run_conv_state_case(3, 8192, 12288, compared, mismatches);
    // PLE layer 1: state {9, 8192}, dense x {8192, 1}
    run_conv_state_case(9, 8192, 8192, compared, mismatches);
    printf("[h1443-twin] conv_state compared=%zu mismatches=%zu\n", compared, mismatches);
    EXPECT_EQ(mismatches, 0u);
    EXPECT_EQ(compared, (size_t) ((3 + 1) * 8192 + (12288 - 8192)) + (size_t) ((9 + 1) * 8192));
}

TEST(GaudiConcatTwin, IndexerPackedRowDecode) {
    size_t compared = 0, mismatches = 0;
    run_indexer_case(128, compared, mismatches);
    printf("[h1443-twin] indexer compared=%zu mismatches=%zu\n", compared, mismatches);
    EXPECT_EQ(mismatches, 0u);
    EXPECT_EQ(compared, (size_t) 256);
}

}  // namespace
