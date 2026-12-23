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

// test-gaudi-cont-claim.cpp — h1443 (port of the h1431 candidate): the
// GGML_GAUDI_CLAIM_CONT claim, card-free (and card-safe). Drives the SHIPPED
// backend (ggml_backend_gaudi_init -> graph_compute) on the Qwen4-35B-A3B
// hyper-connection stream-mean densify (src/models/qwen4exp.cpp build_hc_mix):
//
//   gated = ggml_mul(xn, sigmoid(gate))            {2048, hc=4, nt} f32
//   gated = ggml_reshape_3d(gated, 2048, 4, nt)
//   mixed = ggml_view_2d(gated, 2048, nt, row_size* hc, 0)
//   mixed = ggml_cont(mixed)                       {2048, nt} f32
//
// What the test checks:
//   1. supports_op(dev, cont) is default ON, `=0` off: TRUE with the knob
//      unset/empty/"1", FALSE with "0";
//   2. supports_op(dev, cont) is TRUE with GGML_GAUDI_CLAIM_CONT=1 for the
//      model's decode shape (nt = 1) and FALSE for nt > 1 (decode-only) and
//      for the shapes the predicate refuses: non-f32, the attention gate's
//      3-D -> 2-D cont_2d (its own knob is pinned off for that check), the
//      QSA indexer's 128-wide pooled-key slice (which the h1431 predicate
//      admitted by form), the PLE conv permute CONT and a transposed non-dense
//      dim0;
//   3. graph_compute with the knob on copies bit for bit the CPU reference:
//      out[t*2048 + i] == gated[i + t*hc*2048] (stream 0 of each token row),
//      over fresh distinct f32 patterns for nt = 1 and nt = 3 (the nt = 3
//      case drives the dispatch directly, bypassing supports_op, to pin the
//      multi-row stride walk as well as the claimed decode shape).
//
// Without a card the backend runs on the CI stub + mock launcher
// (GGML_GAUDI_FAKE + GGML_GAUDI_STUB_COMPUTE=1), which CPU-computes
// ggml_copy_f32 from the descriptor (gaudi-launch-mock.cpp compute_copy_f32);
// if neither a card nor the stub module is present the device tests SKIP.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-gaudi.h"
#include "gaudi-cont-claim.h"

#include "knob_env.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using ggml::gaudi::cont_claim_refusal;

std::string stub_module_path() {
    if (const char * p = std::getenv("GGML_GAUDI_STUB_SO")) {
        return p;
    }
    char    buf[4096];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) {
        return "libggml-gaudi-stub.so";
    }
    buf[n] = '\0';
    std::string path(buf);
    return path.substr(0, path.find_last_of('/') + 1) + "libggml-gaudi-stub.so";
}

// The CI stub + mock launcher: a fake device over an mmap pool whose
// ggml_copy_f32 computes the copy in host memory. Set before the first
// ggml_backend_gaudi_init so the process-lifetime device probe sees it.
void arm_stub() {
    env_writer::setenv("GGML_GAUDI_FAKE", stub_module_path().c_str(), 1);
    env_writer::setenv("GGML_GAUDI_STUB_COMPUTE", "1", 1);
    env_writer::setenv("GGML_GAUDI_REQUIRE_DEVICE", "0", 1);
}

struct backend_guard {
    ggml_backend_t backend = nullptr;
    explicit backend_guard(bool stub) {
        if (stub) {
            arm_stub();
        }
        backend = ggml_backend_gaudi_init(0);
    }
    ~backend_guard() {
        if (backend != nullptr) {
            ggml_backend_free(backend);
        }
    }
};

struct ctx_guard {
    ggml_context * ctx = nullptr;
    explicit ctx_guard(size_t ntensors = 64) {
        ggml_init_params ip = {
            ggml_tensor_overhead() * ntensors + ggml_graph_overhead(), nullptr, true,
        };
        ctx = ggml_init(ip);
    }
    ~ctx_guard() {
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
    ctx_guard(const ctx_guard &)            = delete;
    ctx_guard & operator=(const ctx_guard &) = delete;
};

// The model's stream-mean densify: a 2-D {n_embd*hc, nt} MUL tensor, its
// 3-D {n_embd, hc, nt} reshape view, then the stream-0 2-D view with row
// stride row_size* hc and ggml_cont (ggml resolves the source base to the
// 2-D {n_embd*hc, nt} tensor). Returns the base and the CONT out-param.
ggml_tensor * model_stream(ggml_context * ctx, int64_t nt, int64_t hc, ggml_tensor ** base_out) {
    ggml_tensor * flat  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048 * hc, nt);
    ggml_tensor * gated = ggml_reshape_3d(ctx, flat, 2048, hc, nt);
    ggml_tensor * mixed = ggml_view_2d(ctx, gated, 2048, nt, ggml_row_size(flat->type, 2048) * hc, 0);
    if (base_out != nullptr) {
        *base_out = flat;
    }
    return ggml_cont(ctx, mixed);
}

ggml_tensor * model_cont(ggml_context * ctx, int64_t nt, int64_t hc = 4) {
    return model_stream(ctx, nt, hc, nullptr);
}

TEST(GaudiContClaim, SupportsOpKnobGateAndShape) {
    backend_guard g(/*stub*/ true);
    if (g.backend == nullptr) {
        GTEST_SKIP() << "no gaudi device 0 (no card and no stub module)";
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(g.backend);
    ASSERT_NE(dev, nullptr);

    ctx_guard     cg(128);
    ggml_context * ctx = cg.ctx;
    ASSERT_NE(ctx, nullptr);

    ggml_tensor * cont_dec = model_cont(ctx, 1);
    ggml_tensor * cont_pre = model_cont(ctx, 8);
    ASSERT_EQ(cont_dec->op, GGML_OP_CONT);
    ASSERT_EQ(cont_dec->src[0]->nb[1], (size_t) 32768);

    // The form predicate matches what supports_op consults.
    EXPECT_EQ(cont_claim_refusal(cont_dec), nullptr);
    EXPECT_STREQ(cont_claim_refusal(cont_pre), "not decode (ne1 != 1)");

    // Unset / empty / "1": admitted, default ON (`=0` off); "0": refused,
    // exactly as before the knob existed.
    env_writer::unsetenv("GGML_GAUDI_CLAIM_CONT");
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, cont_dec));
    env_writer::setenv("GGML_GAUDI_CLAIM_CONT", "", 1);
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, cont_dec));
    env_writer::setenv("GGML_GAUDI_CLAIM_CONT", "0", 1);
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, cont_dec));

    // "=1": the model's decode shape is accepted; prefill stays on the CPU.
    env_writer::setenv("GGML_GAUDI_CLAIM_CONT", "1", 1);
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, cont_dec));
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, cont_pre)) << "decode-only claim";

    // Shapes the claim does not admit stay refused even with the knob on.
    {
        ggml_tensor * f16 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 2048, 4, 1);
        ggml_tensor * m   = ggml_view_2d(ctx, f16, 2048, 1, ggml_row_size(f16->type, 2048) * 4, 0);
        ggml_tensor * c   = ggml_cont(ctx, m);
        EXPECT_FALSE(ggml_backend_dev_supports_op(dev, c)) << "non-f32 CONT";
    }
    {
        // the attention gate's 3-D -> 2-D CONT is its own claim's form (now
        // default ON), so pin GGML_GAUDI_CLAIM_CONT_ATTN off to check that
        // this predicate does not admit it.
        env_writer::setenv("GGML_GAUDI_CLAIM_CONT_ATTN", "0", 1);
        ggml_tensor * qcur = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 512, 16, 1);
        ggml_tensor * gate = ggml_view_3d(ctx, qcur, 256, 16, 1, ggml_element_size(qcur) * 256 * 2,
                                          ggml_element_size(qcur) * 256 * 2 * 16, ggml_element_size(qcur) * 256);
        ggml_tensor * c    = ggml_cont_2d(ctx, gate, 256 * 16, 1);
        EXPECT_FALSE(ggml_backend_dev_supports_op(dev, c)) << "attention gate 3-D -> 2-D CONT";
        env_writer::unsetenv("GGML_GAUDI_CLAIM_CONT_ATTN");
    }
    {
        // the QSA indexer's pooled-key slice: same form, width 128 (the h1431
        // predicate admitted this; the width gate refuses it).
        ggml_tensor * rows  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 4, 1);
        ggml_tensor * slice = ggml_view_2d(ctx, rows, 128, 1, rows->nb[2], 0);
        ggml_tensor * c     = ggml_cont(ctx, slice);
        EXPECT_EQ(cont_claim_refusal(c) != nullptr, true);
        EXPECT_FALSE(ggml_backend_dev_supports_op(dev, c)) << "indexer pooled-key slice";
    }
    {
        ggml_tensor * y4 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, 8192, 1);
        ggml_tensor * c  = ggml_cont(ctx, ggml_permute(ctx, y4, 2, 1, 0, 3));
        EXPECT_FALSE(ggml_backend_dev_supports_op(dev, c)) << "PLE conv permute CONT";
    }
    {
        ggml_tensor * base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32768);
        ggml_tensor * v    = ggml_view_2d(ctx, base, 1, 2048, 64, 0);
        ggml_tensor * c    = ggml_cont(ctx, ggml_transpose(ctx, v));
        EXPECT_FALSE(ggml_backend_dev_supports_op(dev, c)) << "transposed (non-dense dim0) CONT";
    }

    env_writer::unsetenv("GGML_GAUDI_CLAIM_CONT");
}

TEST(GaudiContClaim, ExactCopyAgainstReference) {
    env_writer::setenv("GGML_GAUDI_CLAIM_CONT", "1", 1);
    backend_guard g(/*stub*/ true);
    if (g.backend == nullptr) {
        env_writer::unsetenv("GGML_GAUDI_CLAIM_CONT");
        GTEST_SKIP() << "no gaudi device 0 (no card and no stub module)";
    }
    ggml_backend_dev_t         dev  = ggml_backend_get_device(g.backend);
    ggml_backend_buffer_type_t buft = dev != nullptr ? ggml_backend_dev_buffer_type(dev) : nullptr;
    ASSERT_NE(buft, nullptr);

    constexpr int64_t n_embd = 2048;
    constexpr int64_t hc     = 4;
    for (int64_t nt : { 1, 3 }) {
        ctx_guard     cg(32);
        ggml_context * ctx = cg.ctx;
        ASSERT_NE(ctx, nullptr);

        ggml_tensor * flat = nullptr;
        ggml_tensor * cont = model_stream(ctx, nt, hc, &flat);
        ASSERT_EQ(cont->op, GGML_OP_CONT);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        ASSERT_NE(buf, nullptr) << "device tensor allocation failed";

        const size_t       n_src = (size_t) ggml_nelements(flat);
        std::vector<float> src(n_src);
        uint32_t           seed = 0x1443C0DEu ^ (uint32_t) nt;
        for (size_t i = 0; i < n_src; i++) {
            seed   = seed * 1664525u + 1013904223u;
            src[i] = (float) (seed >> 8) * (1.0f / 16777216.0f) * 16.0f - 8.0f;
        }
        ggml_backend_tensor_set(flat, src.data(), 0, ggml_nbytes(flat));

        struct ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, cont);
        ASSERT_EQ(ggml_backend_graph_compute(g.backend, gf), GGML_STATUS_SUCCESS);

        std::vector<float> out((size_t) ggml_nelements(cont), 0.0f);
        ggml_backend_tensor_get(cont, out.data(), 0, ggml_nbytes(cont));

        // CPU reference: stream 0 of each token row, dense {n_embd, nt}.
        for (int64_t t = 0; t < nt; t++) {
            for (int64_t i = 0; i < n_embd; i++) {
                const size_t si = (size_t) t * hc * n_embd + (size_t) i;
                const size_t di = (size_t) t * n_embd + (size_t) i;
                ASSERT_EQ(std::memcmp(&out[di], &src[si], sizeof(float)), 0)
                    << "nt=" << nt << " t=" << t << " i=" << i;
            }
        }

        ggml_backend_buffer_free(buf);
    }
    env_writer::unsetenv("GGML_GAUDI_CLAIM_CONT");
}

}  // namespace
