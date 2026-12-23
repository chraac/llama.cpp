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

// test-gaudi-mul-dim0.cpp — h1443: the GGML_GAUDI_CLAIM_MUL_DIM0 knob gate
// and the dim0-broadcast MUL body (kernels/mul_f32_dim0_bcast_gaudi2.c) on
// the card.
//
// The MoE weighted combine's multiply is out[i, j] = a[i, j] * b[0, j] with
// a {2048, 8, 1} f32 (the down-projection MUL_MAT_ID output) and b the
// {1, 8, 1} f32 normalized router weights (src/llama-graph.cpp:2820-2822).
// ggml-cpu binary-ops.cpp:17/26-48 evaluates op_mul(a[i, j], b[0, j]); the
// reference here is that expression.
//
// Checks:
//   1. supports_op(dev, mul): default ON, `=0` off — FALSE only with "0";
//      TRUE with the knob unset/""/"1" at {2048,8,1} x {1,8,1}; FALSE for the
//      hyper-connection's {2048,4,1} x {1,4,1} and for prefill (token axis !=
//      1); a same-shape MUL keeps the existing claim's answer.
//   2. graph_compute at the deployed shape: bitwise exactness over random and
//      special finite inputs (including subnormal products), then 8
//      consecutive runs bit-identical (determinism 8/8).
//
// Without a card the test GTEST_SKIPs (card-only until the body's ELF is
// registered at merge).
//
// Card invocation:
//   env LD_LIBRARY_PATH=/mnt/build_gaudi GGML_GAUDI_LAUNCH=hlthunk \
//       GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
//       GGML_GAUDI_REQUIRE_DEVICE=1 ./test-gaudi-mul-dim0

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

// a {ne0, ne1, 1} f32 * b {1, ne1, 1} f32 -> dst {ne0, ne1, 1}
bool run_case(ggml_backend_t backend, ggml_backend_buffer_type_t buft, int64_t ne0, int64_t ne1, uint32_t seed) {
    ggml_init_params ip = {
        ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true,
    };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        return false;
    }

    ggml_tensor * a   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, 1);
    ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, ne1, 1);
    ggml_tensor * dst = ggml_mul(ctx, a, b);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (buf == nullptr) {
        ggml_free(ctx);
        return false;
    }

    const size_t             n  = (size_t) ggml_nelements(a);
    const size_t             nb = (size_t) ne1;
    const std::vector<float> av = make_input(n, seed ^ 0x11u);
    std::vector<float>       bv(nb);
    const size_t             ns = sizeof(k_specials) / sizeof(k_specials[0]);
    for (size_t j = 0; j < nb; j++) {
        bv[j] = from_bits(k_specials[(j * 5 + 3) % ns]);
    }
    ggml_backend_tensor_set(a, av.data(), 0, n * sizeof(float));
    ggml_backend_tensor_set(b, bv.data(), 0, nb * sizeof(float));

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
            for (size_t j = 0; j < nb; j++) {
                for (size_t i = 0; i < (size_t) ne0; i++) {
                    const size_t idx  = j * (size_t) ne0 + i;
                    const float  want = av[idx] * bv[j];  // binary-ops.cpp:17/26-48
                    if (!same_bits(got[idx], want)) {
                        mism++;
                    }
                }
            }
            EXPECT_EQ(mism, 0u) << "MUL dim0 exactness mismatches (a ne " << ne0 << "x" << ne1 << ")";
            all_ok = all_ok && mism == 0;
            first   = got;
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

TEST(GaudiMulDim0, KnobGateAndShape) {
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

    // MoE weighted combine: {2048,8,1} f32 * {1,8,1} f32
    ggml_tensor * a   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 8, 1);
    ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 8, 1);
    ggml_tensor * m   = ggml_mul(ctx, a, b);
    // hc-combine form: {2048,4,1} * {1,4,1}, a different family (k = 4)
    ggml_tensor * ah  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, 1);
    ggml_tensor * bh  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 4, 1);
    ggml_tensor * mh  = ggml_mul(ctx, ah, bh);
    // prefill (token axis 2): refused by the decode-only predicate
    ggml_tensor * a8  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 8, 2);
    ggml_tensor * b8  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 8, 2);
    ggml_tensor * m8  = ggml_mul(ctx, a8, b8);
    // same-shape MUL keeps the existing claim's answer
    ggml_tensor * s0  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 8);
    ggml_tensor * s1  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 8);
    ggml_tensor * ms  = ggml_mul(ctx, s0, s1);

    env_writer::unsetenv("GGML_GAUDI_CLAIM_MUL_DIM0");
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, m));
    env_writer::setenv("GGML_GAUDI_CLAIM_MUL_DIM0", "", 1);
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, m));
    env_writer::setenv("GGML_GAUDI_CLAIM_MUL_DIM0", "0", 1);
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, m));
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, ms)) << "same-shape MUL keeps the existing claim";

    env_writer::setenv("GGML_GAUDI_CLAIM_MUL_DIM0", "1", 1);
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, m)) << "MoE weighted combine shape";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, mh)) << "hc-combine k=4 stays on the CPU";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, m8)) << "prefill stays on the CPU";

    env_writer::unsetenv("GGML_GAUDI_CLAIM_MUL_DIM0");
    ggml_free(ctx);
    ggml_backend_free(backend);
}

TEST(GaudiMulDim0, ExactAndDeterministic) {
    env_writer::setenv("GGML_GAUDI_CLAIM_MUL_DIM0", "1", 1);
    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        env_writer::unsetenv("GGML_GAUDI_CLAIM_MUL_DIM0");
        GTEST_SKIP() << "no gaudi device 0 (card-only test)";
    }
    ggml_backend_dev_t         dev  = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = dev != nullptr ? ggml_backend_dev_buffer_type(dev) : nullptr;
    ASSERT_NE(buft, nullptr) << "no device buffer type";

    EXPECT_TRUE(run_case(backend, buft, 2048, 8, 0x1443A1u)) << "MoE weighted combine 2048 x 8";
    EXPECT_TRUE(run_case(backend, buft, 2048, 8, 0x1443A2u)) << "MoE weighted combine 2048 x 8 (second seed)";

    ggml_backend_free(backend);
    env_writer::unsetenv("GGML_GAUDI_CLAIM_MUL_DIM0");
}

}  // namespace
