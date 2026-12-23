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

// test-gaudi-hc-post.cpp — h1441 Item 0: the GGML_GAUDI_HC_POST knob gate and
// the fused hyper-connection combine (GGML_OP_DSV4_HC_POST, comb == nullptr)
// on the card.
//
// Drives the SHIPPED backend (ggml_backend_gaudi_init -> graph_compute) at the
// deployed decode shape:
//   x {2048, 1}, residual {2048, 4, 1}, post {4, 1}  ->  dst {2048, 4, 1}
//   dst[e,h,t] = residual[e,h,t] + x[e,t] * post[h,t]
// The reference is the ggml-cpu order (ggml/src/ggml-cpu/ops.cpp:11873/11881):
// `float sum = xv * pv; sum += residual;` compiled here with -ffp-contract=off
// (the shipped ggml-cpu emits vmulss + vaddss, not FMA).
//
// Checks:
//   1. supports_op(dev, op): default ON, `=0` off — TRUE with the knob unset/
//      ""/"1", FALSE with "0", at decode AND prefill n_tokens, FALSE with
//      comb != nullptr; the tiny {4,1} x2.0 SIGMOID-fed SCALE is claimed only
//      with the same knob (and refused for factor != 2, other shapes, other
//      producers).
//   2. graph_compute: bitwise exactness of dst against the reference over
//      random and special finite inputs, then 8 consecutive runs bit-identical
//      (determinism 8/8).
//
// Without a card the test GTEST_SKIPs: the two new bodies are card-only until
// their ELFs are registered at merge (the CI stub/mock has no implementation).
//
// Card invocation:
//   env LD_LIBRARY_PATH=/mnt/build_gaudi GGML_GAUDI_LAUNCH=hlthunk \
//       GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
//       GGML_GAUDI_REQUIRE_DEVICE=1 ./test-gaudi-hc-post

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-gaudi.h"

#include "knob_env.h"

#include <gtest/gtest.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int64_t kNe = 2048;
constexpr int64_t kHc = 4;
constexpr int     kRuns = 8;

float from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

const uint32_t k_specials[] = {
    0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u, 0x40000000u, 0xc0000000u,
    0x3f000000u, 0x3eaaaaabu, 0x7f7fffffu, 0xff7fffffu, 0x00800000u, 0x80800000u,
    0x00000001u, 0x80000001u, 0x00000002u, 0x00400000u,
};

std::vector<float> make_input(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    uint32_t           s   = seed;
    const size_t       ns  = sizeof(k_specials) / sizeof(k_specials[0]);
    for (size_t i = 0; i < n; i++) {
        if ((i % 17) == 0) {
            v[i] = from_bits(k_specials[(i / 17 + seed) % ns]);
        } else {
            s = s * 1664525u + 1013904223u;
            const uint32_t r   = s;
            const uint32_t sgn = (r >> 31) << 31;
            const uint32_t exp = (105u + ((r >> 23) % 48u)) << 23;  // ~2^-22 .. ~2^25
            v[i]               = from_bits(sgn | exp | (r & 0x7fffffu));
        }
    }
    return v;
}

bool same_bits(float a, float b) {
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}

// mirrors ggml/src/ggml-cpu/ops.cpp:11873/11881 in the CPU's flat order
std::vector<float> hc_post_reference(int64_t ne, int64_t hc, int64_t nt, const std::vector<float> & x,
                                     const std::vector<float> & post, const std::vector<float> & residual) {
    std::vector<float> out((size_t) ne * hc * nt);
    const int64_t      nr = ne * hc * nt;
    for (int64_t ir = 0; ir < nr; ++ir) {
        const int64_t i0   = ir % ne;
        const int64_t idst = (ir / ne) % hc;
        const int64_t it   = ir / (ne * hc);
        const float   xv   = x[(size_t) (i0 + it * ne)];
        const float   pv   = post[(size_t) (idst + it * hc)];
        const float   rv   = residual[(size_t) (i0 + idst * ne + it * ne * hc)];
        float         sum  = xv * pv;
        sum += rv;
        out[(size_t) (i0 + idst * ne + it * ne * hc)] = sum;
    }
    return out;
}

TEST(GaudiHcPost, KnobGateAndShape) {
    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        GTEST_SKIP() << "no gaudi device 0 (card-only test)";
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ASSERT_NE(dev, nullptr);

    ggml_init_params ip = {
        ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kNe, 1);
    ggml_tensor * r  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kNe, kHc, 1);
    ggml_tensor * p  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHc, 1);
    ggml_tensor * op = ggml_dsv4_hc_post(ctx, x, r, p, nullptr);

    ggml_tensor * x8  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kNe, 8);
    ggml_tensor * r8  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kNe, kHc, 8);
    ggml_tensor * p8  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHc, 8);
    ggml_tensor * op8 = ggml_dsv4_hc_post(ctx, x8, r8, p8, nullptr);

    ggml_tensor * comb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kHc, kHc, 1);
    ggml_tensor * opc  = ggml_dsv4_hc_post(ctx, x, r, p, comb);

    // the tiny {4,1} x2.0 SCALE behind the same knob
    ggml_tensor * inject = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHc, 1);
    ggml_tensor * sig    = ggml_sigmoid(ctx, inject);
    ggml_tensor * w      = ggml_scale(ctx, sig, 2.0f);
    ggml_tensor * w3     = ggml_scale(ctx, sig, 3.0f);
    ggml_tensor * inject8 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHc, 8);
    ggml_tensor * sig8    = ggml_sigmoid(ctx, inject8);
    ggml_tensor * w8      = ggml_scale(ctx, sig8, 2.0f);

    env_writer::unsetenv("GGML_GAUDI_HC_POST");
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, op));
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, w));
    env_writer::setenv("GGML_GAUDI_HC_POST", "", 1);
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, op));
    env_writer::setenv("GGML_GAUDI_HC_POST", "0", 1);
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, op));

    env_writer::setenv("GGML_GAUDI_HC_POST", "1", 1);
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, op)) << "decode shape";
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, op8)) << "prefill n_tokens accepted";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, opc)) << "comb != nullptr refused";
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, w)) << "the {4,1} x2.0 SCALE";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, w3)) << "factor != 2.0 refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, w8)) << "non-decode SCALE shape refused";

    env_writer::unsetenv("GGML_GAUDI_HC_POST");
    ggml_free(ctx);
    ggml_backend_free(backend);
}

TEST(GaudiHcPost, ExactAndDeterministic) {
    env_writer::setenv("GGML_GAUDI_HC_POST", "1", 1);
    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        env_writer::unsetenv("GGML_GAUDI_HC_POST");
        GTEST_SKIP() << "no gaudi device 0 (card-only test)";
    }
    ggml_backend_dev_t         dev  = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = dev != nullptr ? ggml_backend_dev_buffer_type(dev) : nullptr;
    ASSERT_NE(buft, nullptr) << "no device buffer type";

    ggml_init_params ip = {
        ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kNe, 1);
    ggml_tensor * r  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kNe, kHc, 1);
    ggml_tensor * p  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHc, 1);
    ggml_tensor * op = ggml_dsv4_hc_post(ctx, x, r, p, nullptr);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ASSERT_NE(buf, nullptr) << "device tensor allocation failed";

    const std::vector<float> xv = make_input((size_t) kNe, 0x1441A1u);
    const std::vector<float> pv = make_input((size_t) kHc, 0x1441A2u);
    const std::vector<float> rv = make_input((size_t) kNe * kHc, 0x1441A3u);
    ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
    ggml_backend_tensor_set(p, pv.data(), 0, pv.size() * sizeof(float));
    ggml_backend_tensor_set(r, rv.data(), 0, rv.size() * sizeof(float));

    const size_t        n_out = (size_t) kNe * kHc;
    std::vector<float>  poison(n_out, NAN);
    ggml_backend_tensor_set(op, poison.data(), 0, n_out * sizeof(float));

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, op);

    // warmup (kernel upload / pass-cache build), not timed
    ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);

    const std::vector<float> ref = hc_post_reference(kNe, kHc, 1, xv, pv, rv);

    std::vector<float> first(n_out);
    for (int run = 0; run < kRuns; run++) {
        ggml_backend_tensor_set(op, poison.data(), 0, n_out * sizeof(float));
        ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS) << "run " << run;
        ggml_backend_synchronize(backend);
        std::vector<float> got(n_out);
        ggml_backend_tensor_get(op, got.data(), 0, n_out * sizeof(float));
        if (run == 0) {
            size_t mism = 0;
            for (size_t i = 0; i < n_out; i++) {
                if (!same_bits(got[i], ref[i])) {
                    mism++;
                }
            }
            EXPECT_EQ(mism, 0u) << "HC post exactness mismatches";
            first = got;
        } else {
            size_t diff = 0;
            for (size_t i = 0; i < n_out; i++) {
                if (!same_bits(got[i], first[i])) {
                    diff++;
                }
            }
            EXPECT_EQ(diff, 0u) << "determinism run " << run << " differs from run 0";
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    env_writer::unsetenv("GGML_GAUDI_HC_POST");
}

}  // namespace
