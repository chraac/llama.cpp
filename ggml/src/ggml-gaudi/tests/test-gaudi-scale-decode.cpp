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

// test-gaudi-scale-decode.cpp — h1443: the GGML_GAUDI_CLAIM_SCALE_DECODE knob
// gate and the bit-exact SCALE body (kernels/scale_f32_exact_gaudi2.c) on the
// card.
//
// The exact body is bit-identical to the CPU's one-multiply scale
// (ggml-cpu/ops.cpp ggml_vec_scale_f32: y[i] *= s) over every f32 input,
// including subnormal products (the plain TPC f32 multiply flushes them) and
// NaN payloads. This test drives the SHIPPED backend
// (ggml_backend_gaudi_init -> graph_compute) and checks:
//
//   1. KnobGateAndShape: default ON, `=0` off — supports_op with the knob
//      unset/"" admits the decode model forms; with "0" it refuses them; with
//      "1" it admits the two forms — the hyper-connection mix / head
//      result_norm {2048,1} and the indexer pooled-key mean {128,1} (both x
//      0.25 at decode) — and refuses prefill ({2048,2}, {128,2}), biased
//      scales (ggml_scale_bias), the {4,1} x2.0 hyper-connection combine
//      weight (h1441's own claim), other shapes ({64,1}), non-f32 and
//      non-SCALE nodes. The broad scale knob is unchanged:
//      GGML_GAUDI_CLAIM_SCALE=1 still admits {2048,1} with the decode knob
//      off (`=0`).
//   2. ExactAndDeterministic: graph_compute at {2048,1} and {128,1} with
//      s = 0.25 over random inputs plus +-0, +-inf, NaN, subnormals and tiny
//      normal values whose product with 0.25 is subnormal; bitwise equality
//      against `x * 0.25f` (0 mismatches), then 8 consecutive runs
//      bit-identical (determinism 8/8).
//   3. Kernel-load proof: the loader's INFO line names ggml_scale_f32_exact
//      and NOT ggml_scale_f32.
//
// Without a card the test GTEST_SKIPs.
//
// Card invocation (each env on one line):
//   env LD_LIBRARY_PATH=/mnt/build_gaudi GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_REQUIRE_DEVICE=1 ./test-gaudi-scale-decode

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-gaudi.h"

#include "knob_env.h"
#include "gaudi-scale-decode-gate.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kRuns = 8;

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
    return to_bits(a) == to_bits(b);
}

std::vector<std::string> g_log_lines;

void capture_log(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    (void) level;
    if (text == nullptr) {
        return;
    }
    g_log_lines.emplace_back(text);
    fputs(text, stderr);
}

const std::string * find_kernel_load(const std::string & kernel) {
    const std::string needle = "ggml-gaudi: kernel " + kernel + ":";
    for (const std::string & l : g_log_lines) {
        if (l.find(needle) != std::string::npos) {
            return &l;
        }
    }
    return nullptr;
}

const uint32_t k_specials[] = {
    0x00000000u,  // +0
    0x80000000u,  // -0
    0x7f800000u,  // +inf
    0xff800000u,  // -inf
    0x7fc00000u,  // qNaN
    0xffc00000u,  // -qNaN
    0x7fc00001u,  // qNaN payload 1
    0xffc00001u,  // -qNaN payload 1
    0x7fc12345u,  // qNaN payload 0x12345
    0x7f800001u,  // signaling NaN
    0xff800001u,  // -signaling NaN
    0x7f800123u,  // signaling NaN payload 0x123
    0xff800123u,  // -signaling NaN payload 0x123
    0x00000001u,  // smallest positive subnormal
    0x80000001u,  // smallest negative subnormal
    0x007fffffu,  // largest positive subnormal
    0x807fffffu,  // largest negative subnormal
    0x00800000u,  // min normal (x 0.25 -> subnormal)
    0x80800000u,
    0x01000000u,  // 2^-125 (x 0.25 -> subnormal)
    0x81000000u,
    0x01800000u,  // 2^-124 (x 0.25 -> min normal)
    0x7f7fffffu,  // FLT_MAX (x 0.25 finite)
    0xff7fffffu,
    0x3f800000u,  // 1
    0xbf800000u,  // -1
};

std::vector<float> make_input(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    uint32_t           s  = seed;
    const size_t       ns = sizeof(k_specials) / sizeof(k_specials[0]);
    for (size_t i = 0; i < n; i++) {
        if (i < ns) {
            v[i] = from_bits(k_specials[i]);
        } else if ((i % 13) == 0) {
            v[i] = from_bits(k_specials[(i / 13 + seed) % ns]);
        } else {
            s = s * 1664525u + 1013904223u;
            const uint32_t r   = s;
            const uint32_t sgn = (r >> 31) << 31;
            // mostly near zero so 0.25 produces subnormal products, some full range
            const uint32_t exp = (((r >> 24) & 3u) == 0u) ? ((r >> 23) % 12u) : (105u + ((r >> 23) % 48u));
            v[i]               = from_bits(sgn | (exp << 23) | (r & 0x7fffffu));
        }
    }
    return v;
}

void run_case(ggml_backend_t backend, ggml_backend_buffer_type_t buft, int64_t ne0, uint32_t seed) {
    ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 32 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, 1);
    ggml_tensor * dst = ggml_scale(ctx, src, 0.25f);
    ggml_set_name(dst, ne0 == 2048 ? "hc_mixed" : "pooled_new");
    ASSERT_EQ(dst->type, GGML_TYPE_F32);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ASSERT_NE(buf, nullptr) << ne0 << ": device tensor allocation failed";

    const size_t             n   = (size_t) ggml_nelements(src);
    const std::vector<float> inv = make_input(n, seed);
    ggml_backend_tensor_set(src, inv.data(), 0, n * sizeof(float));

    const float        poison = -65432.0f;
    std::vector<float> poisonv(n, poison);
    ggml_backend_tensor_set(dst, poisonv.data(), 0, n * sizeof(float));

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS) << ne0 << " warmup";
    ggml_backend_synchronize(backend);

    std::vector<float> first;
    for (int run = 0; run < kRuns; run++) {
        ggml_backend_tensor_set(dst, poisonv.data(), 0, n * sizeof(float));
        ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS) << ne0 << " run " << run;
        ggml_backend_synchronize(backend);
        std::vector<float> got(n);
        ggml_backend_tensor_get(dst, got.data(), 0, n * sizeof(float));

        if (run == 0) {
            size_t mism = 0;
            for (size_t i = 0; i < n; i++) {
                const float want = inv[i] * 0.25f;
                if (!same_bits(got[i], want)) {
                    if (mism < 4) {
                        printf("[H1443 SCALE] ne0=%lld mismatch i=%zu a=0x%08x got=0x%08x want=0x%08x\n",
                               (long long) ne0, i, to_bits(inv[i]), to_bits(got[i]), to_bits(want));
                    }
                    mism++;
                }
            }
            printf("[H1443 SCALE] ne0=%lld n=%zu mismatches=%zu\n", (long long) ne0, n, mism);
            fflush(stdout);
            EXPECT_EQ(mism, 0u) << ne0 << " x 0.25";
            first = got;
        } else {
            size_t diff = 0;
            for (size_t i = 0; i < n; i++) {
                if (!same_bits(got[i], first[i])) {
                    diff++;
                }
            }
            EXPECT_EQ(diff, 0u) << ne0 << ": determinism run " << run << " differs from run 0";
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

TEST(GaudiScaleDecode, KnobGateAndShape) {
    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        GTEST_SKIP() << "no gaudi device 0 (card-only test)";
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ASSERT_NE(dev, nullptr);

    ggml_init_params ip = {
        ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    // the two admitted decode forms
    ggml_tensor * mixed  = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1), 0.25f);
    ggml_tensor * pooled = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 1), 0.25f);

    // refusals: prefill, biased, the h1441 {4,1} x2.0 form, other shapes,
    // non-f32, non-SCALE
    ggml_tensor * mixed_pre  = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 2), 0.25f);
    ggml_tensor * pooled_pre = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 2), 0.25f);
    ggml_tensor * mixed_bias = ggml_scale_bias(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1), 0.25f, 1.0f);
    ggml_tensor * hc_weight  = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 1), 2.0f);
    ggml_tensor * other      = ggml_scale(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64), 0.25f);
    ggml_tensor * mixed_f16  = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 2048, 1), 0.25f);
    ggml_tensor * add_node   = ggml_add(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 1),
                                        ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 1));

    env_writer::unsetenv("GGML_GAUDI_CLAIM_SCALE_DECODE");
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, mixed)) << "knob unset";
    env_writer::setenv("GGML_GAUDI_CLAIM_SCALE_DECODE", "", 1);
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, mixed)) << "knob empty";
    env_writer::setenv("GGML_GAUDI_CLAIM_SCALE_DECODE", "0", 1);
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, mixed)) << "knob = 0";

    env_writer::setenv("GGML_GAUDI_CLAIM_SCALE_DECODE", "1", 1);
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, mixed)) << "mixed {2048,1} admitted";
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, pooled)) << "pooled {128,1} admitted";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, mixed_pre)) << "mixed prefill refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, pooled_pre)) << "pooled prefill refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, mixed_bias)) << "biased scale refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, hc_weight)) << "h1441 {4,1} x2.0 form stays with its own claim";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, other)) << "other shape refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, mixed_f16)) << "non-f32 refused";
    // ADD is a default device claim, so supports_op is true for it whatever this
    // knob says; the gate is checked on its predicate instead.
    EXPECT_STREQ(ggml::gaudi::scale_decode_claim_refusal(add_node), "not SCALE") << "non-SCALE refused";
    env_writer::setenv("GGML_GAUDI_CLAIM_SCALE_DECODE", "0", 1);

    // the broad scale knob is unchanged: it still admits the form when set,
    // even with the decode knob off.
    env_writer::setenv("GGML_GAUDI_CLAIM_SCALE", "1", 1);
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, mixed)) << "broad GGML_GAUDI_CLAIM_SCALE=1 unchanged";
    env_writer::unsetenv("GGML_GAUDI_CLAIM_SCALE");
    env_writer::unsetenv("GGML_GAUDI_CLAIM_SCALE_DECODE");

    ggml_free(ctx);
    ggml_backend_free(backend);
}

TEST(GaudiScaleDecode, ExactAndDeterministic) {
    env_writer::setenv("GGML_GAUDI_CLAIM_SCALE_DECODE", "1", 1);
    g_log_lines.clear();
    ggml_log_set(capture_log, nullptr);

    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        env_writer::unsetenv("GGML_GAUDI_CLAIM_SCALE_DECODE");
        GTEST_SKIP() << "no gaudi device 0 (card-only test)";
    }
    ggml_backend_dev_t         dev  = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = dev != nullptr ? ggml_backend_dev_buffer_type(dev) : nullptr;
    ASSERT_NE(buft, nullptr) << "no device buffer type";

    run_case(backend, buft, 2048, 0x1443D1u);  // hc_mixed / result_norm form
    run_case(backend, buft, 128, 0x1443D2u);   // indexer pooled-key form

    const std::string * load_line = find_kernel_load("ggml_scale_f32_exact");
    ASSERT_NE(load_line, nullptr) << "no kernel-load line for ggml_scale_f32_exact";
    printf("[H1443 LOAD] kernel=ggml_scale_f32_exact line=%s", load_line->c_str());
    if (load_line->empty() || load_line->back() != '\n') {
        printf("\n");
    }
    fflush(stdout);
    EXPECT_EQ(find_kernel_load("ggml_scale_f32"), nullptr)
        << "the shipped plain f32-multiply scale body was loaded while GGML_GAUDI_CLAIM_SCALE_DECODE=1";

    ggml_backend_free(backend);
    env_writer::unsetenv("GGML_GAUDI_CLAIM_SCALE_DECODE");
}

}  // namespace
