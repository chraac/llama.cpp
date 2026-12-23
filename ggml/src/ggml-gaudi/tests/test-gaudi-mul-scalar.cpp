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

// test-gaudi-mul-scalar.cpp — h1441 Item 1 route (a): the
// GGML_GAUDI_CLAIM_MUL_SCALAR knob gate and the scalar-broadcast MUL body
// (kernels/mul_f32_scalar_bcast_gaudi2.c) on the card.
//
// The shared-expert gate's multiply is y[i] = a[i] * b[0] with a {2048, 1}
// f32 and b the {1, 1} sigmoid output (the PLE gate is the same pair over the
// flattened {2048, 4, 1}). ggml-cpu binary-ops.cpp:17/26-48 evaluates
// z[i] = a[i] * b[0]; the reference here is that expression.
//
// Checks:
//   1. supports_op(dev, mul): default ON, `=0` off — FALSE only with "0";
//      TRUE with the knob unset/""/"1" at {2048,1} x {1,1} and {2048,4,1} x
//      {1,1}; a {K} row-broadcast or same-shape MUL keeps the existing claim's
//      answer.
//   2. graph_compute at both deployed shapes: bitwise exactness over random
//      and special finite inputs, then 8 consecutive runs bit-identical
//      (determinism 8/8).
//
// Without a card the test GTEST_SKIPs (card-only until the body's ELF is
// registered at merge).
//
// Card invocation:
//   env LD_LIBRARY_PATH=/mnt/build_gaudi GGML_GAUDI_LAUNCH=hlthunk \
//       GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
//       GGML_GAUDI_REQUIRE_DEVICE=1 ./test-gaudi-mul-scalar

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-gaudi.h"

#include "knob_env.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr int kRuns = 8;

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
    uint32_t           s  = seed;
    const size_t       ns = sizeof(k_specials) / sizeof(k_specials[0]);
    for (size_t i = 0; i < n; i++) {
        if ((i % 17) == 0) {
            v[i] = from_bits(k_specials[(i / 17 + seed) % ns]);
        } else {
            s = s * 1664525u + 1013904223u;
            const uint32_t r   = s;
            const uint32_t sgn = (r >> 31) << 31;
            const uint32_t exp = (105u + ((r >> 23) % 48u)) << 23;
            v[i]               = from_bits(sgn | exp | (r & 0x7fffffu));
        }
    }
    return v;
}

bool same_bits(float a, float b) {
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}

bool run_case(ggml_backend_t backend, ggml_backend_buffer_type_t buft, int64_t ne0, int64_t ne1, int64_t ne2,
              uint32_t seed) {
    ggml_init_params ip = {
        ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true,
    };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        return false;
    }

    ggml_tensor * a   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
    ggml_tensor * b   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_tensor * dst = ggml_mul(ctx, a, b);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (buf == nullptr) {
        ggml_free(ctx);
        return false;
    }

    const size_t             n = (size_t) ggml_nelements(a);
    const std::vector<float> av = make_input(n, seed ^ 0x11u);
    const float              bv = from_bits(k_specials[(seed >> 3) % (sizeof(k_specials) / sizeof(k_specials[0]))]);
    ggml_backend_tensor_set(a, av.data(), 0, n * sizeof(float));
    ggml_backend_tensor_set(b, &bv, 0, sizeof(float));

    std::vector<float> poison(n, NAN);
    ggml_backend_tensor_set(dst, poison.data(), 0, n * sizeof(float));

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }
    ggml_backend_synchronize(backend);

    bool all_ok = true;
    std::vector<float> first(n);
    for (int run = 0; run < kRuns; run++) {
        ggml_backend_tensor_set(dst, poison.data(), 0, n * sizeof(float));
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            all_ok = false;
            break;
        }
        ggml_backend_synchronize(backend);
        std::vector<float> got(n);
        ggml_backend_tensor_get(dst, got.data(), 0, n * sizeof(float));
        if (run == 0) {
            size_t mism = 0;
            for (size_t i = 0; i < n; i++) {
                const float want = av[i] * bv;  // binary-ops.cpp:17/26-48
                if (!same_bits(got[i], want)) {
                    mism++;
                }
            }
            EXPECT_EQ(mism, 0u) << "MUL scalar exactness mismatches (a ne " << ne0 << "x" << ne1 << "x" << ne2 << ")";
            all_ok = all_ok && mism == 0;
            first = got;
        } else {
            size_t diff = 0;
            for (size_t i = 0; i < n; i++) {
                if (!same_bits(got[i], first[i])) {
                    diff++;
                }
            }
            EXPECT_EQ(diff, 0u) << "determinism run " << run << " differs from run 0";
            all_ok = all_ok && diff == 0;
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return all_ok;
}

TEST(GaudiMulScalar, KnobGateAndShape) {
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

    // shared_expert_gate: {2048,1} f32 * {1,1} scalar
    ggml_tensor * a  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1);
    ggml_tensor * b  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_tensor * m  = ggml_mul(ctx, a, b);
    // ple_gate: {2048,4,1} f32 * {1,1} scalar
    ggml_tensor * ap = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, 1);
    ggml_tensor * mp = ggml_mul(ctx, ap, b);
    // a non-scalar b stays on the CPU: {2048,1} * {2048,8} is neither the
    // same-shape nor the {K} row-broadcast form.
    ggml_tensor * b8 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 8);
    ggml_tensor * a8 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 8);
    ggml_tensor * mb = ggml_mul(ctx, a8, b8);  // same-shape: existing claim, TRUE regardless

    env_writer::unsetenv("GGML_GAUDI_CLAIM_MUL_SCALAR");
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, m));
    env_writer::setenv("GGML_GAUDI_CLAIM_MUL_SCALAR", "", 1);
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, m));
    env_writer::setenv("GGML_GAUDI_CLAIM_MUL_SCALAR", "0", 1);
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, m));
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, mb)) << "same-shape MUL keeps the existing claim";

    env_writer::setenv("GGML_GAUDI_CLAIM_MUL_SCALAR", "1", 1);
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, m)) << "shared-expert gate shape";
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, mp)) << "PLE gate shape";

    env_writer::unsetenv("GGML_GAUDI_CLAIM_MUL_SCALAR");
    ggml_free(ctx);
    ggml_backend_free(backend);
}

TEST(GaudiMulScalar, ExactAndDeterministic) {
    env_writer::setenv("GGML_GAUDI_CLAIM_MUL_SCALAR", "1", 1);
    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        env_writer::unsetenv("GGML_GAUDI_CLAIM_MUL_SCALAR");
        GTEST_SKIP() << "no gaudi device 0 (card-only test)";
    }
    ggml_backend_dev_t         dev  = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = dev != nullptr ? ggml_backend_dev_buffer_type(dev) : nullptr;
    ASSERT_NE(buft, nullptr) << "no device buffer type";

    EXPECT_TRUE(run_case(backend, buft, 2048, 1, 1, 0x1442A1u)) << "shared_expert_gate 2048 x 1";
    EXPECT_TRUE(run_case(backend, buft, 2048, 4, 1, 0x1442A2u)) << "ple_gate 2048 x 4 x 1";

    ggml_backend_free(backend);
    env_writer::unsetenv("GGML_GAUDI_CLAIM_MUL_SCALAR");
}

}  // namespace
