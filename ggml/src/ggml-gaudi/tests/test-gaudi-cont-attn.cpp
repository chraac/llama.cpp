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

// test-gaudi-cont-attn.cpp — h1441 Item 2 (deviated: CONT as a strided copy,
// per the brief): the GGML_GAUDI_CLAIM_CONT_ATTN knob gate and the attention
// gate's strided 3-D -> dense 2-D CONT body (shipped kernels/copy_f32_gaudi2.c
// through an explicit-stride descriptor) on the card.
//
// Model form (src/models/qwen4exp.cpp:1336-1340):
//   gate = ggml_view_3d(Qcur_full, 256, 16, 1, 4*256*2, 4*256*2*16, 4*256);
//   gate = ggml_cont_2d(gate, 256*16, 1);
// Pure element copy: the reference is the CPU cont result
//   out[h*256 + e] = Qcur_full[256 + e + h*512].
//
// Checks:
//   1. supports_op(dev, cont): default ON, `=0` off — TRUE with the knob
//      unset/""/"1" at the decode attention form, FALSE with "0"; FALSE for
//      the Q half (offset 0), for prefill n_tokens > 1 and for the h1431 2-D
//      stream-mean form.
//   2. graph_compute: bitwise exactness over random and special bit patterns
//      (the copy must preserve every bit, NaNs included), then 8 consecutive
//      runs bit-identical (determinism 8/8).
//
// Without a card the test GTEST_SKIPs.
//
// Card invocation:
//   env LD_LIBRARY_PATH=/mnt/build_gaudi GGML_GAUDI_LAUNCH=hlthunk \
//       GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
//       GGML_GAUDI_REQUIRE_DEVICE=1 ./test-gaudi-cont-attn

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
    0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u, 0x7f7fffffu, 0xff7fffffu,
    0x00800000u, 0x80800000u, 0x00000001u, 0x80000001u, 0x7f800000u, 0xff800000u,
    0x7fc00000u, 0xffc00000u, 0x7f800001u, 0xff800001u,
};

std::vector<float> make_input(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    uint32_t           s  = seed;
    const size_t       ns = sizeof(k_specials) / sizeof(k_specials[0]);
    for (size_t i = 0; i < n; i++) {
        if ((i % 13) == 0) {
            v[i] = from_bits(k_specials[(i / 13 + seed) % ns]);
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

ggml_tensor * model_gate_cont(ggml_context * ctx, ggml_tensor * qcur_full, int64_t nt) {
    ggml_tensor * gate = ggml_view_3d(ctx, qcur_full, 256, 16, nt, 4 * 256 * 2, 4 * 256 * 2 * 16, 4 * 256);
    return ggml_cont_2d(ctx, gate, 256 * 16, nt);
}

TEST(GaudiContAttn, KnobGateAndShape) {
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

    ggml_tensor * qfull = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8192, 1);
    ggml_tensor * cont  = model_gate_cont(ctx, qfull, 1);
    ggml_tensor * qview = ggml_view_3d(ctx, qfull, 256, 16, 1, 4 * 256 * 2, 4 * 256 * 2 * 16, 0);
    ggml_tensor * qcont = ggml_cont_2d(ctx, qview, 256 * 16, 1);
    ggml_tensor * qfull8 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8192, 8);
    ggml_tensor * cont8  = model_gate_cont(ctx, qfull8, 8);
    // the h1431 stream-mean form (2-D view of a wider row, dense dim0)
    ggml_tensor * gated = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 4, 1);
    ggml_tensor * mixed = ggml_view_2d(ctx, gated, 2048, 1, 2048 * 4 * 4, 0);
    ggml_tensor * cont2 = ggml_cont(ctx, mixed);

    env_writer::unsetenv("GGML_GAUDI_CLAIM_CONT_ATTN");
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, cont));
    env_writer::setenv("GGML_GAUDI_CLAIM_CONT_ATTN", "", 1);
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, cont));
    env_writer::setenv("GGML_GAUDI_CLAIM_CONT_ATTN", "0", 1);
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, cont));

    env_writer::setenv("GGML_GAUDI_CLAIM_CONT_ATTN", "1", 1);
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, cont)) << "attention gate decode form";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, qcont)) << "Q half offset 0 refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, cont8)) << "prefill refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, cont2)) << "h1431 2-D form not admitted here";

    env_writer::unsetenv("GGML_GAUDI_CLAIM_CONT_ATTN");
    ggml_free(ctx);
    ggml_backend_free(backend);
}

TEST(GaudiContAttn, ExactAndDeterministic) {
    env_writer::setenv("GGML_GAUDI_CLAIM_CONT_ATTN", "1", 1);
    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        env_writer::unsetenv("GGML_GAUDI_CLAIM_CONT_ATTN");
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

    ggml_tensor * qfull = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8192, 1);
    ggml_tensor * cont  = model_gate_cont(ctx, qfull, 1);
    ASSERT_EQ(cont->ne[0], 4096);
    ASSERT_EQ(cont->ne[1], 1);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ASSERT_NE(buf, nullptr) << "device tensor allocation failed";

    const size_t             n_src = 8192;
    const std::vector<float> src   = make_input(n_src, 0x1443A1u);
    ggml_backend_tensor_set(qfull, src.data(), 0, n_src * sizeof(float));

    const size_t       n_out = 4096;
    std::vector<float> poison(n_out, NAN);
    ggml_backend_tensor_set(cont, poison.data(), 0, n_out * sizeof(float));

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, cont);

    ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);

    std::vector<float> first(n_out);
    for (int run = 0; run < kRuns; run++) {
        ggml_backend_tensor_set(cont, poison.data(), 0, n_out * sizeof(float));
        ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS) << "run " << run;
        ggml_backend_synchronize(backend);
        std::vector<float> got(n_out);
        ggml_backend_tensor_get(cont, got.data(), 0, n_out * sizeof(float));
        if (run == 0) {
            size_t mism = 0;
            for (int64_t h = 0; h < 16; h++) {
                for (int64_t e = 0; e < 256; e++) {
                    const size_t si = (size_t) (256 + e + h * 512);
                    const size_t di = (size_t) (h * 256 + e);
                    if (!same_bits(got[di], src[si])) {
                        mism++;
                    }
                }
            }
            EXPECT_EQ(mism, 0u) << "CONT attention-gate exactness mismatches";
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
    env_writer::unsetenv("GGML_GAUDI_CLAIM_CONT_ATTN");
}

}  // namespace
