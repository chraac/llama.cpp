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

// Step 2 cells for the rows-per-item f32 / f16 / f16a decode GEMV bodies.
// One family + body arm per process. Reads H1424_CELL_FAMILY
// (f32 | f16a | f16), sets the family's production body knob by the caller's
// environment, runs 20 timed graph_compute+synchronize reps per shape, checks
// exactness against a CPU reference and proves the uploaded ELF by the
// kernel-load INFO line. Skips without a card (the build container).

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

float lcg_unit(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return (float) (s >> 8) * (1.0f / 16777216.0f);
}

struct shape { uint32_t k, n; };
const shape k_f32_shapes[] = {
    { 2048, 256 }, { 2048, 1 }, { 2048, 512 }, { 2048, 4096 },
    { 8192, 256 }, { 256, 8192 }, { 2048, 32 },
};
const shape k_f16a_shapes[] = {
    { 2048, 8192 }, { 256, 8192 }, { 2048, 512 }, { 4096, 2048 }, { 8192, 256 }, { 8192, 4 },
};
const shape k_f16_shapes[] = { { 2048, 8192 }, { 256, 8192 }, { 2048, 512 } };
constexpr int kReps = 20;

std::vector<std::string> g_log_lines;
void capture_log(enum ggml_log_level, const char * text, void *) {
    if (text == nullptr) return;
    g_log_lines.emplace_back(text);
    fputs(text, stderr);
}
const std::string * find_kernel_load(const std::string & kernel) {
    const std::string needle = "ggml-gaudi: kernel " + kernel + ":";
    for (const std::string & l : g_log_lines) {
        if (l.find(needle) != std::string::npos) return &l;
    }
    return nullptr;
}

struct cell_result {
    uint32_t k = 0, n = 0;
    double us = 0.0, gbps = 0.0, nmse = 0.0;
    long long mism = 0;
};

std::string expected_kernel(const std::string & family, const char * env_body) {
    const std::string b = (env_body != nullptr && env_body[0] != '\0') ? env_body : "";
    if (family == "f32") {
        if (b == "f32_r2") return "ggml_gemv_f32_r2";
        if (b == "f32_r4") return "ggml_gemv_f32_r4";
        if (b == "f32_r6") return "ggml_gemv_f32_r6";
        return "ggml_gemv_f32";
    }
    if (family == "f16a") {
        if (b == "f16a_r2") return "ggml_gemv_f16a_r2";
        if (b == "f16a_r6") return "ggml_gemv_f16a_r6";
        return "ggml_gemv_f16a";
    }
    if (b == "f16_r2") return "ggml_gemv_f16_r2";
    return "ggml_gemv_f16";
}

void run_shape(ggml_backend_t backend, ggml_backend_buffer_type_t buft, const std::string & family,
               const shape & sh, const char * tag, cell_result & res) {
    res.k = sh.k; res.n = sh.n;
    const bool is_f32 = family == "f32";
    const bool is_f16 = family == "f16a" || family == "f16";
    struct ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, is_f32 ? GGML_TYPE_F32 : GGML_TYPE_F16, (int64_t) sh.k, (int64_t) sh.n);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) sh.k, 1);
    ggml_tensor * dst = ggml_mul_mat(ctx, w, x);
    ggml_set_name(w, "w"); ggml_set_name(x, "x"); ggml_set_name(dst, "dst");
    ASSERT_EQ(dst->type, GGML_TYPE_F32);
    ASSERT_EQ(dst->ne[0], (int64_t) sh.n);
    ASSERT_EQ(dst->ne[1], 1);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ASSERT_NE(buf, nullptr) << tag << ": device tensor allocation failed";

    uint32_t seed = 0x51A7C0DEu;
    std::vector<float> xv((size_t) sh.k);
    std::vector<float> wf32;
    std::vector<uint16_t> wf16;
    if (is_f32) wf32.resize((size_t) sh.k * sh.n); else wf16.resize((size_t) sh.k * sh.n);
    for (uint32_t i = 0; i < sh.k; i++) xv[i] = lcg_unit(seed) - 0.5f;
    for (uint32_t row = 0; row < sh.n; row++) {
        for (uint32_t i = 0; i < sh.k; i++) {
            const float v = lcg_unit(seed) - 0.5f;
            if (is_f32) wf32[(size_t) row * sh.k + i] = v;
            else wf16[(size_t) row * sh.k + i] = ggml_fp32_to_fp16(v);
        }
    }
    ggml_backend_tensor_set(w, is_f32 ? (void *) wf32.data() : (void *) wf16.data(), 0,
                            is_f32 ? wf32.size() * sizeof(float) : wf16.size() * sizeof(uint16_t));
    ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
    std::vector<float> poison((size_t) sh.n, NAN);
    ggml_backend_tensor_set(dst, poison.data(), 0, poison.size() * sizeof(float));

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);
    {
        const enum ggml_status st = ggml_backend_graph_compute(backend, gf);
        ASSERT_EQ(st, GGML_STATUS_SUCCESS) << tag << " warmup failed";
        ggml_backend_synchronize(backend);
    }

    std::vector<float> got((size_t) sh.n);
    ggml_backend_tensor_get(dst, got.data(), 0, got.size() * sizeof(float));
    std::vector<float> xact((size_t) sh.k);
    for (uint32_t i = 0; i < sh.k; i++) {
        xact[i] = family == "f16a" ? ggml_fp16_to_fp32(ggml_fp32_to_fp16(xv[i])) : xv[i];
    }
    double sq_err = 0.0, sq_ref = 0.0;
    for (uint32_t row = 0; row < sh.n; row++) {
        double acc = 0.0;
        for (uint32_t i = 0; i < sh.k; i++) {
            const float wv = is_f32 ? wf32[(size_t) row * sh.k + i]
                                    : ggml_fp16_to_fp32(wf16[(size_t) row * sh.k + i]);
            acc += (double) xact[i] * (double) wv;
        }
        const double g = (double) got[row];
        if (!std::isfinite(g)) { res.mism++; continue; }
        const double ad = std::fabs(g - acc);
        if (ad > 5e-4 * (1.0 + std::fabs(acc))) res.mism++;
        sq_err += (g - acc) * (g - acc);
        sq_ref += acc * acc;
    }
    res.nmse = sq_ref > 0.0 ? sq_err / sq_ref : 0.0;

    std::vector<double> samples; samples.reserve(kReps);
    for (int it = 0; it < kReps; it++) {
        const auto t0 = std::chrono::steady_clock::now();
        const enum ggml_status st = ggml_backend_graph_compute(backend, gf);
        ASSERT_EQ(st, GGML_STATUS_SUCCESS) << tag << " graph_compute failed at rep " << it;
        ggml_backend_synchronize(backend);
        samples.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(samples.begin(), samples.end());
    res.us = 0.5 * (samples[kReps / 2 - 1] + samples[kReps / 2]);
    const double bytes = (double) sh.k * sh.n * (is_f32 ? 4.0 : 2.0) + (double) sh.k * 4.0 + (double) sh.n * 4.0;
    res.gbps = bytes / (res.us * 1e3);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

}  // namespace

TEST(GaudiGemvRows, Cells) {
    const char * fam_env = std::getenv("H1424_CELL_FAMILY");
    ASSERT_NE(fam_env, nullptr) << "set H1424_CELL_FAMILY=f32|f16a|f16";
    const std::string family = fam_env;
    const char * body_env = family == "f32"  ? std::getenv("GGML_GAUDI_F32_GEMV_BODY")
                           : family == "f16a" ? std::getenv("GGML_GAUDI_F16A_GEMV_BODY")
                                              : std::getenv("GGML_GAUDI_F16_GEMV_BODY");
    if (family == "f16") {
        setenv("GGML_GAUDI_WIDE_ACT", "0", 1);  // narrow f16 body is the WIDE_ACT=0 arm
    }
    const std::string expected = expected_kernel(family, body_env);
    const std::string tag = family + "-" + (body_env ? body_env : "old");

    g_log_lines.clear();
    ggml_log_set(capture_log, nullptr);
    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) GTEST_SKIP() << "no gaudi device 0 (card-only test)";
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = dev != nullptr ? ggml_backend_dev_buffer_type(dev) : nullptr;
    ASSERT_NE(buft, nullptr) << tag << ": no device buffer type";

    const shape * shapes = family == "f32" ? k_f32_shapes : family == "f16a" ? k_f16a_shapes : k_f16_shapes;
    const size_t n_shapes = family == "f32" ? sizeof(k_f32_shapes) / sizeof(k_f32_shapes[0])
                          : family == "f16a" ? sizeof(k_f16a_shapes) / sizeof(k_f16a_shapes[0])
                                               : sizeof(k_f16_shapes) / sizeof(k_f16_shapes[0]);
    printf("[H1424 ARM] family=%s body=%s expected_kernel=%s shapes=%zu reps=%d\n", family.c_str(),
           body_env ? body_env : "(old)", expected.c_str(), n_shapes, kReps);
    fflush(stdout);
    long long total_mism = 0; double max_nmse = 0.0;
    for (size_t i = 0; i < n_shapes; i++) {
        cell_result r;
        run_shape(backend, buft, family, shapes[i], tag.c_str(), r);
        printf("[H1424 CELL] family=%s body=%s k=%u n=%u median_us=%.2f gbps=%.1f mismatches=%lld nmse=%.3e\n",
               family.c_str(), body_env ? body_env : "(old)", r.k, r.n, r.us, r.gbps, r.mism, r.nmse);
        fflush(stdout);
        total_mism += r.mism; if (r.nmse > max_nmse) max_nmse = r.nmse;
    }
    const std::string * load_line = find_kernel_load(expected);
    ASSERT_NE(load_line, nullptr) << tag << ": no kernel-load line for " << expected;
    printf("[H1424 LOAD] family=%s body=%s line=%s", family.c_str(), body_env ? body_env : "(old)",
           load_line->c_str());
    if (load_line->empty() || load_line->back() != '\n') printf("\n");
    fflush(stdout);
    EXPECT_EQ(total_mism, 0) << tag << ": exactness mismatches=" << total_mism;
    EXPECT_LE(max_nmse, 5e-4) << tag << ": max NMSE " << max_nmse;
    ggml_backend_free(backend);
}
