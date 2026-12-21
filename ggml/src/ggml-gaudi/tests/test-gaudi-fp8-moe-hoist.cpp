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

// h1417 (FP8 #1) -- model-free exercise of the hoisted F8 MoE MUL_MAT_ID path.
//
// Drives the SHIPPED backend (ggml_backend_gaudi_init -> graph_compute) on a
// synthetic GGML_OP_MUL_MAT_ID with an F8_E4M3 expert weight, n_tok == 1 and
// b_rows == 1: one activation row, n_used = 8 distinct experts (8 chunks),
// dynamic amax (scale_b absent) and a per-expert scalar weight scale. The
// battery cannot reach the hoist (no test-backend-ops F8 cell has n_tok == 1),
// so this is the model-free carrier for GGML_GAUDI_FP8_MOE_HOIST=1. It lives in
// its own gtest linked against the shipped libggml-gaudi (the mulmat-shipped
// pattern): constructing the backend inside gaudi-bringup links a second copy
// of the launcher/shim alongside the library and crashes at init.
//
// Why the result proves the MME saw the finished cast: the activation is 0 or
// 240.0 (the fp8_143 max code) so the dynamic amax is 240 and x_scale is
// exactly 1; the weights are 0 or 1.0 (both exact fp8 codes with e < 15, so
// rule-A row_mult is 1) and sparse enough that every C element is a multiple
// of 240 exactly representable in bf16; the epilogue weight scales are powers
// of two. The device output must therefore equal the integer CPU reference
// exactly. The activation pattern changes every iteration, so a record whose
// MME read the one shared fp8 plane before the cast landed would consume the
// previous iteration's plane (or zeros/NaN on the first) and mismatch. 40
// iterations; any mismatch or NaN fails the test.
//
// Card run (one process per arm; the hoist knob is read once at init):
//   LD_LIBRARY_PATH=/mnt/build_gaudi GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
//   GGML_GAUDI_REQUIRE_DEVICE=1 GGML_GAUDI_PASS_CACHE=1 GGML_GAUDI_FP8_MOE_HOIST=1
//   ./test-gaudi-fp8-moe-hoist --gtest_filter='GaudiFp8MoeHoist.*'
// (add GGML_GAUDI_CLAIM_TRACE=1 for the per-record `fp8 MOE HOIST` lines;
// with GTest the PASS/FAIL printf lines and the gtest verdict interleave on
// stdout while the backend's trace/[gaudi-knobs] lines land on stderr).
// Without a card (no device 0) the test reports GTEST_SKIP.
//
// h1419 fix reproducer: a second test runs a hoisted gate-shaped op (N=512,
// K=2048, 8 chunks, b_rows=1, n_tok=1) followed by a hoist-ineligible down
// projection (N=2048, K=512, b_rows=8, n_tok=1) in the same process, 40 times.
// The gate pass arms each grouped monitor bank with the shared-cast topology
// (three entries); the down pass's cast-chain records need a fourth entry
// (mon_base + 3) on the same TPC list. Before the fix the bank was reused
// without re-arming, so the chain monitor wrote to payload address 0 (device
// AXI/PMMU fault). The fixed launcher re-arms the bank on the topology change.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-gaudi.h"

#include "gaudi-mme-fp8.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

namespace mme_fp8 = ggml::gaudi::mme::fp8;

constexpr uint32_t kN       = 512;
constexpr uint32_t kK       = 2048;
constexpr uint32_t kExperts = 16;
constexpr uint32_t kUsed    = 8;
constexpr int      kIters   = 40;

struct hoist_result {
    bool      ran        = false;
    int       iters      = 0;
    long long compared   = 0;
    long long mismatches = 0;
    long long nonfinite  = 0;
    int       bad_iters  = 0;
};

hoist_result run_fp8_moe_hoist() {
    hoist_result res;
    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        return res;  // no card: the caller skips
    }
    ggml_backend_dev_t         dev  = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = dev != nullptr ? ggml_backend_dev_buffer_type(dev) : nullptr;
    if (buft == nullptr) {
        ggml_backend_free(backend);
        return res;
    }
    res.ran = true;
    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        printf("[MOE HOIST FAIL] ggml_init failed\n");
        res.bad_iters = 1;
        ggml_backend_free(backend);
        return res;
    }
    ggml_tensor * as  = ggml_new_tensor_3d(ctx, GGML_TYPE_F8_E4M3, (int64_t) kK, (int64_t) kN, (int64_t) kExperts);
    ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, (int64_t) kK, 1, 1);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, (int64_t) kUsed, 1);
    ggml_tensor * sa  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) kExperts);
    ggml_set_name(as, "as");
    ggml_set_name(b, "b");
    ggml_set_name(ids, "ids");
    ggml_set_name(sa, "sa");
    ggml_tensor * out = ggml_mul_mat_id_ext(ctx, as, b, ids, sa, nullptr);
    if (out == nullptr || out->type != GGML_TYPE_F32 || out->ne[0] != (int64_t) kN ||
        out->ne[1] != (int64_t) kUsed || out->ne[2] != 1) {
        printf("[MOE HOIST FAIL] op shape/meta wrong\n");
        res.bad_iters = 1;
        ggml_free(ctx);
        ggml_backend_free(backend);
        return res;
    }
    ggml_set_name(out, "out");
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (buf == nullptr) {
        printf("[MOE HOIST FAIL] device tensor allocation failed\n");
        res.bad_iters = 1;
        ggml_free(ctx);
        ggml_backend_free(backend);
        return res;
    }
    // Weight: 1.0 (fp8 code 0x38, e = 7 < 15: no rule-A remap, row_mult 1)
    // at sparse positions, 0 elsewhere. Expert e / row n / k: code 1 where
    // (k + 37n + 11e) % 509 == 0 (~4 nonzero per row).
    const uint8_t        w_one = mme_fp8::encode_fp8_143(1.0f);
    std::vector<uint8_t> w((size_t) kK * kN * kExperts, 0);
    for (uint32_t e = 0; e < kExperts; e++) {
        for (uint32_t row = 0; row < kN; row++) {
            for (uint32_t k = 0; k < kK; k++) {
                if (((k + 37u * row + 11u * e) % 509u) == 0u) {
                    w[((size_t) e * kN + row) * kK + k] = w_one;
                }
            }
        }
    }
    // Per-expert scalar weight scales: powers of two (exact products).
    std::vector<float> ws(kExperts);
    for (uint32_t e = 0; e < kExperts; e++) {
        ws[e] = (e % 3u == 0u) ? 2.0f : (e % 3u == 1u) ? 1.0f : 0.5f;
    }
    // Distinct active experts (the ids grouping buckets are single-column).
    const std::vector<int32_t> idv = { 2, 3, 11, 0, 7, 15, 5, 9 };
    ggml_backend_tensor_set(as, w.data(), 0, w.size());
    ggml_backend_tensor_set(sa, ws.data(), 0, ws.size() * sizeof(float));
    ggml_backend_tensor_set(ids, idv.data(), 0, idv.size() * sizeof(int32_t));
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    std::vector<float> x((size_t) kK);
    std::vector<float> got((size_t) kN * kUsed);
    const float        act_hi = 240.0f;
    for (int it = 0; it < kIters; it++) {
        // Activation: 0 or 240 at ~3/127 of the positions; the pattern moves
        // every iteration so a stale shared plane from iteration it-1 differs.
        bool any = false;
        for (uint32_t k = 0; k < kK; k++) {
            const bool hi = ((k * 5u + (uint32_t) it * 13u + 1u) % 127u) < 3u;
            x[k]          = hi ? act_hi : 0.0f;
            any           = any || hi;
        }
        if (!any) {
            x[0] = act_hi;
        }
        ggml_backend_tensor_set(b, x.data(), 0, x.size() * sizeof(float));
        const enum ggml_status st = ggml_backend_graph_compute(backend, gf);
        if (st != GGML_STATUS_SUCCESS) {
            printf("[MOE HOIST FAIL] graph_compute iteration %d status %d\n", it, (int) st);
            res.bad_iters++;
            break;
        }
        ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
        // Exact CPU reference: out[row, slot] = ws[ids[slot]] * sum_k w_e[row,k] * x[k].
        long long it_bad = 0;
        for (uint32_t slot = 0; slot < kUsed; slot++) {
            const uint32_t e = (uint32_t) idv[slot];
            for (uint32_t row = 0; row < kN; row++) {
                const uint8_t * wrow = w.data() + ((size_t) e * kN + row) * kK;
                double          acc  = 0.0;
                for (uint32_t k = 0; k < kK; k++) {
                    if (x[k] != 0.0f && wrow[k] != 0u) {
                        acc += (double) x[k];  // weight decode is exactly 1.0
                    }
                }
                const float want = (float) (acc * (double) ws[e]);
                const float g    = got[(size_t) slot * kN + row];
                if (!std::isfinite(g)) {
                    res.nonfinite++;
                    continue;
                }
                if (g != want) {
                    if (it_bad < 2 && res.mismatches < 8) {
                        printf("[MOE HOIST BAD] it=%d slot=%u expert=%u row=%u: got %.9g want %.9g\n", it,
                               slot, e, row, (double) g, (double) want);
                    }
                    it_bad++;
                }
            }
        }
        res.compared += (long long) kN * kUsed;
        res.mismatches += it_bad;
        res.iters++;
        if (it_bad != 0 || res.nonfinite != 0) {
            res.bad_iters++;
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return res;
}

constexpr uint32_t kDownN     = 2048;
constexpr uint32_t kDownK     = 512;
constexpr uint32_t kDownBRows = 8;

struct chain_result {
    bool      ran           = false;
    int       iters         = 0;
    long long gate_compared = 0;
    long long down_compared = 0;
    long long mismatches    = 0;
    long long nonfinite     = 0;
    int       bad_iters     = 0;
};

std::vector<uint8_t> make_fp8_ones(uint32_t k, uint32_t n) {
    const uint8_t        w_one = mme_fp8::encode_fp8_143(1.0f);
    std::vector<uint8_t> w((size_t) k * n * kExperts, 0);
    for (uint32_t e = 0; e < kExperts; e++) {
        for (uint32_t row = 0; row < n; row++) {
            for (uint32_t kk = 0; kk < k; kk++) {
                if (((kk + 37u * row + 11u * e) % 509u) == 0u) {
                    w[((size_t) e * n + row) * k + kk] = w_one;
                }
            }
        }
    }
    return w;
}

chain_result run_fp8_moe_hoist_chain() {
    chain_result  res;
    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        return res;  // no card: the caller skips
    }
    ggml_backend_dev_t         dev  = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = dev != nullptr ? ggml_backend_dev_buffer_type(dev) : nullptr;
    if (buft == nullptr) {
        ggml_backend_free(backend);
        return res;
    }
    res.ran = true;
    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 32 + 2 * ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        printf("[MOE HOIST CHAIN FAIL] ggml_init failed\n");
        res.bad_iters = 1;
        ggml_backend_free(backend);
        return res;
    }
    ggml_tensor * as_g  = ggml_new_tensor_3d(ctx, GGML_TYPE_F8_E4M3, (int64_t) kK, (int64_t) kN, (int64_t) kExperts);
    ggml_tensor * b_g   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, (int64_t) kK, 1, 1);
    ggml_tensor * ids_g = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, (int64_t) kUsed, 1);
    ggml_tensor * as_d  = ggml_new_tensor_3d(ctx, GGML_TYPE_F8_E4M3, (int64_t) kDownK, (int64_t) kDownN,
                                             (int64_t) kExperts);
    ggml_tensor * b_d   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, (int64_t) kDownK, (int64_t) kDownBRows, 1);
    ggml_tensor * ids_d = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, (int64_t) kUsed, 1);
    ggml_tensor * sa    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) kExperts);
    ggml_set_name(as_g, "as_g");
    ggml_set_name(b_g, "b_g");
    ggml_set_name(ids_g, "ids_g");
    ggml_set_name(as_d, "as_d");
    ggml_set_name(b_d, "b_d");
    ggml_set_name(ids_d, "ids_d");
    ggml_set_name(sa, "sa");
    ggml_tensor * out_g = ggml_mul_mat_id_ext(ctx, as_g, b_g, ids_g, sa, nullptr);
    ggml_tensor * out_d = ggml_mul_mat_id_ext(ctx, as_d, b_d, ids_d, sa, nullptr);
    if (out_g == nullptr || out_g->type != GGML_TYPE_F32 || out_g->ne[0] != (int64_t) kN ||
        out_g->ne[1] != (int64_t) kUsed || out_g->ne[2] != 1 || out_d == nullptr ||
        out_d->type != GGML_TYPE_F32 || out_d->ne[0] != (int64_t) kDownN ||
        out_d->ne[1] != (int64_t) kUsed || out_d->ne[2] != 1) {
        printf("[MOE HOIST CHAIN FAIL] op shape/meta wrong\n");
        res.bad_iters = 1;
        ggml_free(ctx);
        ggml_backend_free(backend);
        return res;
    }
    ggml_set_name(out_g, "out_g");
    ggml_set_name(out_d, "out_d");
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (buf == nullptr) {
        printf("[MOE HOIST CHAIN FAIL] device tensor allocation failed\n");
        res.bad_iters = 1;
        ggml_free(ctx);
        ggml_backend_free(backend);
        return res;
    }
    std::vector<uint8_t> w_g = make_fp8_ones(kK, kN);
    std::vector<uint8_t> w_d = make_fp8_ones(kDownK, kDownN);
    std::vector<float>   ws(kExperts);
    for (uint32_t e = 0; e < kExperts; e++) {
        ws[e] = (e % 3u == 0u) ? 2.0f : (e % 3u == 1u) ? 1.0f : 0.5f;
    }
    const std::vector<int32_t> idv = { 2, 3, 11, 0, 7, 15, 5, 9 };
    ggml_backend_tensor_set(as_g, w_g.data(), 0, w_g.size());
    ggml_backend_tensor_set(as_d, w_d.data(), 0, w_d.size());
    ggml_backend_tensor_set(sa, ws.data(), 0, ws.size() * sizeof(float));
    ggml_backend_tensor_set(ids_g, idv.data(), 0, idv.size() * sizeof(int32_t));
    ggml_backend_tensor_set(ids_d, idv.data(), 0, idv.size() * sizeof(int32_t));
    struct ggml_cgraph * gf_g = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf_g, out_g);
    struct ggml_cgraph * gf_d = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf_d, out_d);
    std::vector<float> xg((size_t) kK);
    std::vector<float> xd((size_t) kDownK * kDownBRows);
    std::vector<float> got_g((size_t) kN * kUsed);
    std::vector<float> got_d((size_t) kDownN * kUsed);
    const float        act_hi = 240.0f;
    for (int it = 0; it < kIters; it++) {
        // Gate activation: 0 or 240, pattern moves every iteration.
        bool any = false;
        for (uint32_t k = 0; k < kK; k++) {
            const bool hi = ((k * 5u + (uint32_t) it * 13u + 1u) % 127u) < 3u;
            xg[k]         = hi ? act_hi : 0.0f;
            any           = any || hi;
        }
        if (!any) {
            xg[0] = act_hi;
        }
        // Down activation: [K=512, b_rows=8], one moving row per b row; with
        // 8 distinct experts slot s reads b row s (slot % b_rows).
        for (uint32_t br = 0; br < kDownBRows; br++) {
            bool row_any = false;
            for (uint32_t k = 0; k < kDownK; k++) {
                const bool hi = ((k * 5u + br * 17u + (uint32_t) it * 13u + 1u) % 127u) < 3u;
                xd[(size_t) br * kDownK + k] = hi ? act_hi : 0.0f;
                row_any                      = row_any || hi;
            }
            if (!row_any) {
                xd[(size_t) br * kDownK] = act_hi;
            }
        }
        ggml_backend_tensor_set(b_g, xg.data(), 0, xg.size() * sizeof(float));
        ggml_backend_tensor_set(b_d, xd.data(), 0, xd.size() * sizeof(float));
        enum ggml_status st = ggml_backend_graph_compute(backend, gf_g);
        if (st != GGML_STATUS_SUCCESS) {
            printf("[MOE HOIST CHAIN FAIL] gate graph_compute iteration %d status %d\n", it, (int) st);
            res.bad_iters++;
            break;
        }
        st = ggml_backend_graph_compute(backend, gf_d);
        if (st != GGML_STATUS_SUCCESS) {
            printf("[MOE HOIST CHAIN FAIL] down graph_compute iteration %d status %d\n", it, (int) st);
            res.bad_iters++;
            break;
        }
        ggml_backend_tensor_get(out_g, got_g.data(), 0, got_g.size() * sizeof(float));
        ggml_backend_tensor_get(out_d, got_d.data(), 0, got_d.size() * sizeof(float));
        long long it_bad = 0;
        // Gate reference (same as ExactAcrossMovingActivations).
        for (uint32_t slot = 0; slot < kUsed; slot++) {
            const uint32_t e = (uint32_t) idv[slot];
            for (uint32_t row = 0; row < kN; row++) {
                const uint8_t * wrow = w_g.data() + ((size_t) e * kN + row) * kK;
                double          acc  = 0.0;
                for (uint32_t k = 0; k < kK; k++) {
                    if (xg[k] != 0.0f && wrow[k] != 0u) {
                        acc += (double) xg[k];
                    }
                }
                const float want = (float) (acc * (double) ws[e]);
                const float g    = got_g[(size_t) slot * kN + row];
                if (!std::isfinite(g)) {
                    res.nonfinite++;
                    continue;
                }
                if (g != want) {
                    if (it_bad < 2 && res.mismatches < 8) {
                        printf("[MOE HOIST CHAIN BAD] gate it=%d slot=%u expert=%u row=%u: got %.9g want %.9g\n",
                               it, slot, e, row, (double) g, (double) want);
                    }
                    it_bad++;
                }
            }
        }
        // Down reference: slot s uses b row (slot % b_rows) = slot.
        for (uint32_t slot = 0; slot < kUsed; slot++) {
            const uint32_t e     = (uint32_t) idv[slot];
            const uint32_t br    = slot % kDownBRows;
            const float *  xrow  = xd.data() + (size_t) br * kDownK;
            for (uint32_t row = 0; row < kDownN; row++) {
                const uint8_t * wrow = w_d.data() + ((size_t) e * kDownN + row) * kDownK;
                double          acc  = 0.0;
                for (uint32_t k = 0; k < kDownK; k++) {
                    if (xrow[k] != 0.0f && wrow[k] != 0u) {
                        acc += (double) xrow[k];
                    }
                }
                const float want = (float) (acc * (double) ws[e]);
                const float g    = got_d[(size_t) slot * kDownN + row];
                if (!std::isfinite(g)) {
                    res.nonfinite++;
                    continue;
                }
                if (g != want) {
                    if (it_bad < 2 && res.mismatches < 8) {
                        printf("[MOE HOIST CHAIN BAD] down it=%d slot=%u expert=%u row=%u: got %.9g want %.9g\n",
                               it, slot, e, row, (double) g, (double) want);
                    }
                    it_bad++;
                }
            }
        }
        res.gate_compared += (long long) kN * kUsed;
        res.down_compared += (long long) kDownN * kUsed;
        res.mismatches += it_bad;
        res.iters++;
        if (it_bad != 0 || res.nonfinite != 0) {
            res.bad_iters++;
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return res;
}

}  // namespace

TEST(GaudiFp8MoeHoist, ExactAcrossMovingActivations) {
    const char * hoist = getenv("GGML_GAUDI_FP8_MOE_HOIST");
    const char * fp8   = getenv("GGML_GAUDI_FP8");
    printf("[MOE HOIST] F8_E4M3 MUL_MAT_ID n_tok=1 b_rows=1 n_used=%u n_experts=%u N=%u K=%u iters=%d "
           "GGML_GAUDI_FP8_MOE_HOIST=%s\n",
           kUsed, kExperts, kN, kK, kIters, hoist != nullptr ? hoist : "(unset)");
    ASSERT_TRUE(fp8 == nullptr || strcmp(fp8, "0") != 0) << "GGML_GAUDI_FP8=0 disables the FP8 claim";
    hoist_result r = run_fp8_moe_hoist();
    if (!r.ran) {
        GTEST_SKIP() << "no gaudi device 0 (card-only; the stub has no real launcher)";
    }
    printf("[MOE HOIST CHECK] iters=%d compared=%lld mismatches=%lld nonfinite=%lld bad_iters=%d\n", r.iters,
           r.compared, r.mismatches, r.nonfinite, r.bad_iters);
    if (r.iters == kIters && r.mismatches == 0 && r.nonfinite == 0 && r.bad_iters == 0) {
        printf("[MOE HOIST PASS] exact match on all %d iterations (hoist=%s)\n", kIters,
               hoist != nullptr && hoist[0] != '\0' && strcmp(hoist, "0") != 0 ? "on" : "off");
    } else {
        printf("[MOE HOIST FAIL] iters=%d mismatches=%lld nonfinite=%lld bad_iters=%d\n", r.iters,
               r.mismatches, r.nonfinite, r.bad_iters);
    }
    EXPECT_EQ(r.iters, kIters);
    EXPECT_EQ(r.compared, (long long) kIters * kN * kUsed);
    EXPECT_EQ(r.mismatches, 0);
    EXPECT_EQ(r.nonfinite, 0);
    EXPECT_EQ(r.bad_iters, 0);
}

TEST(GaudiFp8MoeHoist, HoistThenChain) {
    const char * hoist = getenv("GGML_GAUDI_FP8_MOE_HOIST");
    const char * fp8   = getenv("GGML_GAUDI_FP8");
    printf("[MOE HOIST CHAIN] gate N=%u K=%u b_rows=1 n_tok=1 then down N=%u K=%u b_rows=%u n_tok=1 "
           "n_used=%u iters=%d GGML_GAUDI_FP8_MOE_HOIST=%s\n",
           kN, kK, kDownN, kDownK, kDownBRows, kUsed, kIters, hoist != nullptr ? hoist : "(unset)");
    ASSERT_TRUE(fp8 == nullptr || strcmp(fp8, "0") != 0) << "GGML_GAUDI_FP8=0 disables the FP8 claim";
    chain_result r = run_fp8_moe_hoist_chain();
    if (!r.ran) {
        GTEST_SKIP() << "no gaudi device 0 (card-only; the stub has no real launcher)";
    }
    printf("[MOE HOIST CHAIN CHECK] iters=%d gate_compared=%lld down_compared=%lld mismatches=%lld nonfinite=%lld "
           "bad_iters=%d\n",
           r.iters, r.gate_compared, r.down_compared, r.mismatches, r.nonfinite, r.bad_iters);
    if (r.iters == kIters && r.mismatches == 0 && r.nonfinite == 0 && r.bad_iters == 0) {
        printf("[MOE HOIST CHAIN PASS] hoist-then-chain pair exact on all %d iterations (hoist=%s)\n", kIters,
               hoist != nullptr && hoist[0] != '\0' && strcmp(hoist, "0") != 0 ? "on" : "off");
    } else {
        printf("[MOE HOIST CHAIN FAIL] iters=%d mismatches=%lld nonfinite=%lld bad_iters=%d\n", r.iters,
               r.mismatches, r.nonfinite, r.bad_iters);
    }
    EXPECT_EQ(r.iters, kIters);
    EXPECT_EQ(r.gate_compared, (long long) kIters * kN * kUsed);
    EXPECT_EQ(r.down_compared, (long long) kIters * kDownN * kUsed);
    EXPECT_EQ(r.mismatches, 0);
    EXPECT_EQ(r.nonfinite, 0);
    EXPECT_EQ(r.bad_iters, 0);
}
