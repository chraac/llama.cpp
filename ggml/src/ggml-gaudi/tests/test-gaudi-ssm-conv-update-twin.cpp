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

// test-gaudi-ssm-conv-update-twin.cpp — h1479 L3: host twin for the decode
// conv-update body kernels/ssm_conv_update_f32_gaudi2.c.
//
// The kernel source is compiled on the host with the TPC intrinsics swapped
// for the scalar 64-lane loops in h1441-host-twin-shim.h (same source, same
// shuffle encoding, same flat descriptor walk), under -ffp-contract=off. It
// is compared against an independent host reference of the decode conv and
// the state shift on the 27B's conv shape and its tail shapes.
//
// Device form (contiguous 1-D descriptors, matches gaudi-ops.cpp's dispatch):
//   v        {4*ch}   f32  the concatenated window [h0,h1,h2,x] per channel
//                          (ggml {4, ch}: (c,k) at 4c+k) — one 64-lane load at
//                          {4*c} holds 16 channels x 4 taps (lane 4j+k = c+j, k)
//   weight   {4*ch}   f32  ggml conv weight {4, ch}
//   dir_tab  {1536}   u8   six 256-B f32 shuffle direction vectors (r1, r2,
//                          cA, cB, snA, snB) from gaudi-conv-update-dirs.h; the
//                          shim's v_f32_shuffle_b models the CARD rule, so this
//                          twin validates the card table and the two-shuffle
//                          decomposition directly
//   out      {ch}     f32  conv output, out[c] = sum_k w[k,c]*v[c,k]
//   state_wr {3*ch}   f32  conv-state row view, written [h1, h2, x] per
//                          channel (slot k of channel c at 3c+k)
// The 4-tap butterfly is two shuffles (l^1, l^2); the lane compaction and the
// state gather are each TWO disjoint-lane shuffles summed together (lanes 0..3
// and 0..3n-1 stored; partial stores last = n-1 / 3n-1 for n = min(4, ch-c)).
//
// Reference (ggml_compute_forward_ssm_conv_f32 + build_conv_state_store):
//   window = [h0, h1, h2, x] per channel
//   out[c] = ((0 + h0*w0) + h1*w1) + h2*w2 + x*w3   (double accumulated here)
//   state_new[3c + 0..2] = h1, h2, x
//
// Tolerance: the shipped conv body's twin tolerance
// (kernels/tests/ssm_conv_f32_test.cpp): 1e-6*|want| + 1e-5.
//
// BITE HOOK (SIM_PLANT_REF=1): the reference reverses the tap order, so the
// values (which vary with tap and time) fail every comparator.

// the shim's coherence no-ops are opt-in (other twins carry their own
#define GAUDI_H1441_HOST_TWIN_CACHE_OPS 1
#include "h1441-host-twin-shim.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define GAUDI_H1441_HOST_TWIN 1

#define main ssm_conv_update_main
#include "../kernels/ssm_conv_update_f32_gaudi2.c"
#undef main

// the card-rule shuffle table the backend uploads (read-only here; authored by
// the coordinator, do not edit)
#include "../gaudi-conv-update-dirs.h"

namespace {

bool plant_ref() {
    const char * p = getenv("SIM_PLANT_REF");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0;
}

std::vector<float> make_values(size_t n, uint32_t seed, float scale) {
    std::vector<float> v(n);
    uint32_t           s = seed;
    for (size_t i = 0; i < n; i++) {
        s        = s * 1664525u + 1013904223u;
        const float u = (float) ((int) ((s >> 8) % 2001) - 1000) * 0.001f;  // [-1, 1]
        v[i]     = scale * u;
    }
    return v;
}

// One decode step through the device kernel: window = [state, x] in the ggml
// {4, ch} layout; the kernel writes out and the shifted state.
void run_device_step(uint64_t ch, const std::vector<float> & win, const std::vector<float> & w,
                     std::vector<float> & out, std::vector<float> & state_new) {
    // the contiguous flat descriptors the dispatch passes; dirs is the 1536-byte
    // card-rule table (r1, r2, cA, cB, snA, snB) the backend uploads
    uint8_t           dirs[1536];
    ggml::gaudi::conv_update_dir_table(dirs);
    h1441_host_tensor tv   = { const_cast<float *>(win.data()), { (int) (4 * ch), 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 }, 4 };
    h1441_host_tensor tw   = { const_cast<float *>(w.data()), { (int) (4 * ch), 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 }, 4 };
    h1441_host_tensor tdir = { (float *) dirs, { 1536, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 }, 1 };
    h1441_host_tensor tout = { out.data(), { (int) ch, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 }, 4 };
    h1441_host_tensor twr  = { state_new.data(), { (int) (3 * ch), 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 }, 4 };

    const int items  = (int) ((ch + 63) / 64);
    const int off[5] = { 0, 0, 0, 0, 0 };
    const int sz[5]  = { items, 1, 1, 1, 1 };
    h1441_host::set_index_space(off, sz);

    ssm_conv_update_main(&tv, &tw, &tdir, &tout, &twr, nullptr, nullptr, nullptr);
}

// Independent host reference for one decode step from old state + x; returns
// the expected output and updates `state` in place to [h1, h2, x].
std::vector<double> host_step(uint64_t ch, std::vector<float> & state, const std::vector<float> & w,
                              const std::vector<float> & x) {
    const bool         plant = plant_ref();
    std::vector<double> want(ch);
    for (uint64_t c = 0; c < ch; c++) {
        double sum = 0.0;
        const double taps[4] = {
            (double) state[3 * c + 0],
            (double) state[3 * c + 1],
            (double) state[3 * c + 2],
            (double) x[c],
        };
        for (uint64_t k = 0; k < 4; k++) {
            const uint64_t tap = plant ? (3 - k) : k;
            sum += taps[tap] * (double) w[4 * c + k];
        }
        want[c] = sum;
    }
    for (uint64_t c = 0; c < ch; c++) {
        const float h1 = state[3 * c + 1];
        const float h2 = state[3 * c + 2];
        state[3 * c + 0] = h1;
        state[3 * c + 1] = h2;
        state[3 * c + 2] = x[c];
    }
    return want;
}

void run_case(uint64_t ch, uint64_t tokens) {
    std::vector<float> w         = make_values((size_t) 4 * ch, 0x51u + (uint32_t) ch, 0.8f);
    std::vector<float> state     = make_values((size_t) 3 * ch, 0x77u + (uint32_t) ch, 1.5f);
    std::vector<float> state_ref = state;

    const uint64_t items = (ch + 63) / 64;
    for (uint64_t t = 0; t < tokens; t++) {
        std::vector<float> x = make_values((size_t) ch, 0x90u + (uint32_t) (ch + t * 0x101u), 2.0f);
        // the CONCAT output the graph feeds the kernel: [h0, h1, h2, x] per channel
        std::vector<float> win((size_t) 4 * ch);
        for (uint64_t c = 0; c < ch; c++) {
            win[4 * c + 0] = state[3 * c + 0];
            win[4 * c + 1] = state[3 * c + 1];
            win[4 * c + 2] = state[3 * c + 2];
            win[4 * c + 3] = x[c];
        }
        std::vector<float> out(ch, -777.0f);  // non-vacuity sentinel
        std::vector<float> state_new((size_t) 3 * ch, -777.0f);

        run_device_step(ch, win, w, out, state_new);
        ASSERT_EQ(state.size(), state_ref.size());
        EXPECT_EQ(state.size(), (size_t) 3 * ch);

        // expected: advance the reference on its own state copy
        const std::vector<double> want = host_step(ch, state_ref, w, x);
        state = state_new;

        for (uint64_t c = 0; c < ch; c++) {
            EXPECT_NE(out[c], -777.0f) << "out channel " << c << " unwritten (item " << c / 64 << ")";
            EXPECT_NEAR((double) out[c], want[c], 1e-6 * std::fabs(want[c]) + 1e-5)
                << "out channel " << c << " token " << t << " (ch " << ch << ", items " << items << ")";
        }
        for (uint64_t c = 0; c < ch; c++) {
            for (uint64_t k = 0; k < 3; k++) {
                EXPECT_EQ(state_new[3 * c + k], state_ref[3 * c + k])
                    << "state channel " << c << " slot " << k << " token " << t
                    << " (the shift must copy the f32 bits unchanged)";
            }
        }
    }
}

}  // namespace

// The 27B's own conv shape: qwen35 ssm.conv_kernel 4, conv_channels
// ssm_d_inner + 2 * ssm_n_group * ssm_d_state = 6144 + 2*16*128 = 10240.
TEST(SsmConvUpdateF32Twin, Shape27BDecode) { run_case(10240, 1); }
TEST(SsmConvUpdateF32Twin, Shape27BThreeTokens) { run_case(10240, 3); }

// Tail shapes: channel counts that are not a multiple of the 64-channel work
// item (partial item) and a block tail inside the item (ch % 4 != 0).
TEST(SsmConvUpdateF32Twin, TailOneChannel) { run_case(1, 2); }
TEST(SsmConvUpdateF32Twin, TailThreeChannels) { run_case(3, 2); }
TEST(SsmConvUpdateF32Twin, TailTwelve) { run_case(12, 2); }
TEST(SsmConvUpdateF32Twin, Tail65OneLaneTail) { run_case(65, 2); }
TEST(SsmConvUpdateF32Twin, Tail100) { run_case(100, 2); }
TEST(SsmConvUpdateF32Twin, Tail130) { run_case(130, 2); }
TEST(SsmConvUpdateF32Twin, Tail10300) { run_case(10300, 1); }
TEST(SsmConvUpdateF32Twin, Exact64) { run_case(64, 2); }
TEST(SsmConvUpdateF32Twin, Exact128) { run_case(128, 2); }
