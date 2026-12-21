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

// h1422 Item 2 — model-free card cells for the BF16 decode GEMV body family.
//
// Drives the SHIPPED backend (ggml_backend_gaudi_init -> graph_compute) on a
// synthetic MUL_MAT: weight {K,N} BF16 (FCD-first), activation {K,1} F32, dst
// {N,1} F32 (n_tok == 1). The wide-activation dispatch casts the activation to
// bf16 and launches the body named by GGML_GAUDI_BF16_GEMV_BODY:
//   bf16a (default) | bf16a_r2 | bf16a_r4 | bf16a_r6 | bf16a_r2g | bf16a_r4g |
//   bf16a_k2
// One (body, GGML_GAUDI_TPC_PARTS) arm per process: both are read once at
// backend init, so the card runner invokes this binary once per arm with the
// env set (7 bodies x 3 part counts). Within one process it sweeps all seven
// shapes: 2048x8192, 256x8192, 2048x512, 2048x4096, 4096x2048, 8192x256 and
// the small-row control 8192x4 (K x N).
//
// Per shape: one untimed warmup (which also uploads the selected kernel ELF;
// the backend's INFO line "ggml-gaudi: kernel <name>: ..." is captured and
// asserted to name the expected body), one exactness check against a CPU
// reference, then 20 timed graph_compute+synchronize repetitions and the
// median us. The CPU reference rounds the f32 activation to bf16 with RNE —
// the same SW_LINEAR rounding the shipped cast_f32_to_bf16 body applies — and
// sums in double over the exact stored bf16 weights. "mismatches" counts
// non-finite elements or |got-ref| > 5e-4*(1+|ref|) (must be 0); NMSE must be
// <= 5e-4. GB/s uses the GEMV operand traffic: K*N*2 + K*2 + N*4 bytes over
// the median wall us (the wall includes the activation cast launch and host
// dispatch, which every body shares).
//
// Without a card (ggml_backend_gaudi_init returns null) the test GTEST_SKIPs.
//
// Card invocation (one arm per process; run_device.sh passes LD_LIBRARY_PATH,
// GGML_GAUDI_LAUNCH=hlthunk, GGML_GAUDI_KERNEL_PATH and REQUIRE_DEVICE):
//   GGML_GAUDI_BF16_GEMV_BODY=bf16a_r2 GGML_GAUDI_TPC_PARTS=16
//     ./test-gaudi-bf16-gemv-bodies

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-gaudi.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

// RNE f32 -> bf16 bits, identical to the shipped cast_f32_to_bf16 body's
// convert_float128_to_bfloat128(SW_LINEAR) (bf16_probe K29-M0: 128/128 RNE).
uint16_t f32_to_bf16_bits_rne(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t) (u >> 16);
}

float bf16_bits_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float          v;
    std::memcpy(&v, &u, 4);
    return v;
}

float lcg_unit(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return (float) (s >> 8) * (1.0f / 16777216.0f);  // [0, 1)
}

struct arm {
    const char * env_body;  // GGML_GAUDI_BF16_GEMV_BODY spelling
    const char * kernel;    // dispatch name the loader logs
};

const arm k_arms[] = {
    { "bf16a", "ggml_gemv_bf16a" },
    { "bf16a_r2", "ggml_gemv_bf16a_r2" },
    { "bf16a_r4", "ggml_gemv_bf16a_r4" },
    { "bf16a_r6", "ggml_gemv_bf16a_r6" },
    { "bf16a_r2g", "ggml_gemv_bf16a_r2g" },
    { "bf16a_r4g", "ggml_gemv_bf16a_r4g" },
    { "bf16a_k2", "ggml_gemv_bf16a_k2" },
};

struct shape {
    uint32_t k;
    uint32_t n;
};

const shape k_shapes[] = {
    { 2048, 8192 }, { 256, 8192 }, { 2048, 512 }, { 2048, 4096 },
    { 4096, 2048 }, { 8192, 256 }, { 8192, 4 },
};

// h1422 Item 3a: the four dense model shapes added after Item 2, plus
// 2048x8192 again for a second-process repeat of the p8/p16 anomaly.
const shape k_extra_shapes[] = {
    { 2048, 32 }, { 2048, 128 }, { 512, 2048 }, { 2048, 2048 }, { 2048, 8192 },
};

constexpr int kReps = 20;

// Kernel-load capture: the loader logs one INFO line per uploaded ELF
// ("ggml-gaudi: kernel <dispatch name>: pool=... size=..."). The default ggml
// log callback filters INFO, so the test installs its own.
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

struct cell_result {
    uint32_t k       = 0;
    uint32_t n       = 0;
    double   us      = 0.0;
    double   gbps    = 0.0;
    long long mism   = 0;
    double   nmse    = 0.0;
    double   max_abs = 0.0;
    double   max_rel = 0.0;
};

void run_shape(ggml_backend_t backend, ggml_backend_buffer_type_t buft, const shape & sh,
               const char * tag, cell_result & res) {
    res.k = sh.k;
    res.n = sh.n;

    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 8 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);
    ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, (int64_t) sh.k, (int64_t) sh.n);
    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) sh.k, 1);
    ggml_tensor * dst = ggml_mul_mat(ctx, w, x);  // src[0]=w, src[1]=x
    ggml_set_name(w, "w");
    ggml_set_name(x, "x");
    ggml_set_name(dst, "dst");
    ASSERT_EQ(dst->type, GGML_TYPE_F32);
    ASSERT_EQ(dst->ne[0], (int64_t) sh.n);
    ASSERT_EQ(dst->ne[1], 1);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ASSERT_NE(buf, nullptr) << tag << ": device tensor allocation failed";

    // Fixture: fractional f32 activations (not bf16-exact, so the cast's RNE
    // rounding is observable) and bf16 weights from the same LCG. Zero-mean
    // values keep the sums well-conditioned.
    uint32_t              seed = 0x9E3779B9u;
    std::vector<float>    xv((size_t) sh.k);
    std::vector<uint16_t> wv((size_t) sh.k * sh.n);
    for (uint32_t i = 0; i < sh.k; i++) {
        xv[i] = lcg_unit(seed) - 0.5f;
    }
    for (uint32_t row = 0; row < sh.n; row++) {
        for (uint32_t i = 0; i < sh.k; i++) {
            wv[(size_t) row * sh.k + i] = f32_to_bf16_bits_rne(lcg_unit(seed) - 0.5f);
        }
    }
    ggml_backend_tensor_set(w, wv.data(), 0, wv.size() * sizeof(uint16_t));
    ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
    // Poison dst so an unwritten row cannot pass as a finite value.
    std::vector<float> poison((size_t) sh.n, NAN);
    ggml_backend_tensor_set(dst, poison.data(), 0, poison.size() * sizeof(float));

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    // Warmup: triggers the kernel upload (kernel-load line) and any pass-cache
    // build. Not timed.
    {
        const enum ggml_status st = ggml_backend_graph_compute(backend, gf);
        ASSERT_EQ(st, GGML_STATUS_SUCCESS) << tag << " warmup graph_compute failed";
        ggml_backend_synchronize(backend);
    }

    // Exactness: CPU reference over the exact stored bf16 weights and the RNE-
    // rounded activation (the shipped cast body's rounding).
    std::vector<float> act_bf((size_t) sh.k);
    for (uint32_t i = 0; i < sh.k; i++) {
        act_bf[i] = bf16_bits_to_f32(f32_to_bf16_bits_rne(xv[i]));
    }
    std::vector<float> got((size_t) sh.n);
    ggml_backend_tensor_get(dst, got.data(), 0, got.size() * sizeof(float));
    double sq_err = 0.0, sq_ref = 0.0;
    for (uint32_t row = 0; row < sh.n; row++) {
        double acc = 0.0;
        const uint16_t * wrow = wv.data() + (size_t) row * sh.k;
        for (uint32_t i = 0; i < sh.k; i++) {
            acc += (double) act_bf[i] * (double) bf16_bits_to_f32(wrow[i]);
        }
        const double ref = acc;
        const double g   = (double) got[row];
        if (!std::isfinite(g)) {
            res.mism++;
            continue;
        }
        const double ad = std::fabs(g - ref);
        if (ad > 5e-4 * (1.0 + std::fabs(ref))) {
            res.mism++;
        }
        if (ad > res.max_abs) {
            res.max_abs = ad;
        }
        const double rel = ad / (1.0 + std::fabs(ref));
        if (rel > res.max_rel) {
            res.max_rel = rel;
        }
        sq_err += (g - ref) * (g - ref);
        sq_ref += ref * ref;
    }
    res.nmse = sq_ref > 0.0 ? sq_err / sq_ref : 0.0;

    // 20 timed repetitions: one graph_compute + synchronize each; median.
    std::vector<double> samples;
    samples.reserve(kReps);
    for (int it = 0; it < kReps; it++) {
        const auto t0 = std::chrono::steady_clock::now();
        const enum ggml_status st = ggml_backend_graph_compute(backend, gf);
        ASSERT_EQ(st, GGML_STATUS_SUCCESS) << tag << " graph_compute failed at rep " << it;
        ggml_backend_synchronize(backend);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        samples.push_back(us);
    }
    std::sort(samples.begin(), samples.end());
    res.us = 0.5 * (samples[kReps / 2 - 1] + samples[kReps / 2]);
    const double bytes = (double) sh.k * sh.n * 2.0 + (double) sh.k * 2.0 + (double) sh.n * 4.0;
    res.gbps           = bytes / (res.us * 1e3);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

void run_suite(const shape * shapes, size_t n_shapes) {
    g_log_lines.clear();
    ggml_log_set(capture_log, nullptr);

    const char * env_body = std::getenv("GGML_GAUDI_BF16_GEMV_BODY");
    const char * env_parts = std::getenv("GGML_GAUDI_TPC_PARTS");
    const std::string body = (env_body != nullptr && env_body[0] != '\0') ? env_body : "bf16a";
    const std::string parts = (env_parts != nullptr && env_parts[0] != '\0') ? env_parts : "default";

    const arm * a = nullptr;
    for (const arm & cand : k_arms) {
        if (body == cand.env_body) {
            a = &cand;
            break;
        }
    }
    ASSERT_NE(a, nullptr) << "unknown GGML_GAUDI_BF16_GEMV_BODY='" << body << "'";
    const char * tag = a->env_body;

    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        GTEST_SKIP() << "no gaudi device 0 (card-only test)";
    }
    ggml_backend_dev_t         dev  = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = dev != nullptr ? ggml_backend_dev_buffer_type(dev) : nullptr;
    ASSERT_NE(buft, nullptr) << tag << ": no device buffer type";

    printf("[H1422 ARM] body=%s expected_kernel=%s parts=%s shapes=%zu reps=%d\n", tag, a->kernel,
           parts.c_str(), n_shapes, kReps);
    fflush(stdout);

    std::vector<cell_result> rows;
    for (size_t si = 0; si < n_shapes; si++) {
        const shape & sh = shapes[si];
        cell_result r;
        run_shape(backend, buft, sh, tag, r);
        printf("[H1422 CELL] body=%s parts=%s k=%u n=%u median_us=%.2f gbps=%.1f mismatches=%lld nmse=%.3e max_abs=%.3e max_rel=%.3e\n",
               tag, parts.c_str(), r.k, r.n, r.us, r.gbps, r.mism, r.nmse, r.max_abs, r.max_rel);
        fflush(stdout);
        rows.push_back(r);
    }

    // Kernel-load line proof: the ELF the loader uploaded must be this arm's
    // body (a dispatch that fell through to the shipped body fails here).
    const std::string * load_line = find_kernel_load(a->kernel);
    ASSERT_NE(load_line, nullptr) << tag << ": no kernel-load line for " << a->kernel;
    printf("[H1422 LOAD] body=%s line=%s", tag, load_line->c_str());
    if (load_line->empty() || load_line->back() != '\n') {
        printf("\n");
    }
    fflush(stdout);

    long long total_mism = 0;
    double    max_nmse   = 0.0;
    for (const cell_result & r : rows) {
        total_mism += r.mism;
        if (r.nmse > max_nmse) {
            max_nmse = r.nmse;
        }
    }
    EXPECT_EQ(total_mism, 0) << tag << ": exactness mismatches=" << total_mism;
    EXPECT_LE(max_nmse, 5e-4) << tag << ": max NMSE " << max_nmse;

    ggml_backend_free(backend);
}

}  // namespace

TEST(GaudiBf16GemvBodies, Cells) {
    run_suite(k_shapes, sizeof(k_shapes) / sizeof(k_shapes[0]));
}

TEST(GaudiBf16GemvBodies, ExtraCells) {
    run_suite(k_extra_shapes, sizeof(k_extra_shapes) / sizeof(k_extra_shapes[0]));
}
