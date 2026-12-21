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

// h1423 Item 1 — model-free card cells for the Flash Attention accumulator
// pair at the two deployed head geometries.
//
// Drives the SHIPPED backend (ggml_backend_gaudi_init -> graph_compute) on
// ggml_flash_attn_ext graphs at one token, dk 256, f32 q / f16 k,v / f16 mask:
//   q heads 16 / KV heads 2 (Qwen4) with n_kv 256, 1024, 1280;
//   q heads 24 / KV heads 4 (27B)   with n_kv 256, 1024.
// The body comes from GGML_GAUDI_FA_KERNEL (unset/empty = the shipped
// ggml_flash_attn_ext_f32_chains2; the A/B arm names
// ggml_flash_attn_ext_f32_chains2_accx2), read once by the backend knobs, so
// one binary times both. The partition policy is the shipped one or the
// GGML_GAUDI_FA_HEAD_PARALLEL=0 arm, also read once by the backend.
//
// Per shape: one untimed warmup (which uploads the selected kernel ELF; the
// loader's INFO line "ggml-gaudi: kernel <name>: ..." is captured and asserted
// to name the requested body), one exactness check against a double-precision
// CPU reference (0 mismatches, NMSE <= 5e-4), then 20 timed
// graph_compute+synchronize repetitions and the median us.
//
// Without a card (ggml_backend_gaudi_init returns null) the test GTEST_SKIPs.
//
// Card invocation (one arm per process; set GGML_GAUDI_FA_KERNEL for the arm):
//   env LD_LIBRARY_PATH=/mnt/build_gaudi GGML_GAUDI_LAUNCH=hlthunk
//       GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
//       GGML_GAUDI_REQUIRE_DEVICE=1 ./test-gaudi-fa-accx2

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

constexpr int kReps = 20;

struct shape {
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t dk;
    uint32_t n_kv;
};

const shape k_shapes[] = {
    { 16, 2, 256, 256 }, { 16, 2, 256, 1024 }, { 16, 2, 256, 1280 },
    { 24, 4, 256, 256 }, { 24, 4, 256, 1024 },
};

const char * const k_bodies[] = {
    "ggml_flash_attn_ext_f32_chains2",
    "ggml_flash_attn_ext_f32_chains2_accx2",
};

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

float lcg_unit(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return (float) (s >> 8) * (1.0f / 16777216.0f);  // [0, 1)
}

struct cell_result {
    uint32_t  n_head    = 0;
    uint32_t  n_head_kv = 0;
    uint32_t  dk        = 0;
    uint32_t  n_kv      = 0;
    double    us        = 0.0;
    long long mism      = 0;
    double    nmse      = 0.0;
    double    max_abs   = 0.0;
    double    max_rel   = 0.0;
};

void run_shape(ggml_backend_t backend, ggml_backend_buffer_type_t buft, const shape & sh,
               const char * tag, cell_result & res) {
    res.n_head    = sh.n_head;
    res.n_head_kv = sh.n_head_kv;
    res.dk        = sh.dk;
    res.n_kv      = sh.n_kv;

    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    // llama layout: q {DK, n_tok=1, n_head}; k/v {DK, n_kv, n_head_kv};
    // mask {n_kv, n_tok=1}; out {DK, n_head, n_tok=1}.
    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, (int64_t) sh.dk, 1, (int64_t) sh.n_head);
    ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, (int64_t) sh.dk, (int64_t) sh.n_kv,
                                         (int64_t) sh.n_head_kv);
    ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, (int64_t) sh.dk, (int64_t) sh.n_kv,
                                         (int64_t) sh.n_head_kv);
    ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, (int64_t) sh.n_kv, 1);
    ggml_set_name(q, "q");
    ggml_set_name(k, "k");
    ggml_set_name(v, "v");
    ggml_set_name(m, "m");

    const float   scale = 1.0f / std::sqrt((float) sh.dk);
    ggml_tensor * dst   = ggml_flash_attn_ext(ctx, q, k, v, m, scale, 0.0f, 0.0f);
    ggml_set_name(dst, "dst");
    ASSERT_EQ(dst->type, GGML_TYPE_F32);
    ASSERT_EQ(dst->ne[0], (int64_t) sh.dk);
    ASSERT_EQ(dst->ne[1], (int64_t) sh.n_head);
    ASSERT_EQ(dst->ne[2], 1);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ASSERT_NE(buf, nullptr) << tag << ": device tensor allocation failed";

    // Fixture: fractional values so f16 RNE rounding on k/v is observable;
    // zero-mean, modest amplitude keeps the logits well-conditioned. The mask
    // is all-zero (every KV row visible).
    uint32_t             seed = 0x1423FA01u;
    std::vector<float>   qv((size_t) sh.dk * sh.n_head);
    std::vector<float>   kv_f((size_t) sh.dk * sh.n_kv * sh.n_head_kv);
    std::vector<float>   vv_f((size_t) sh.dk * sh.n_kv * sh.n_head_kv);
    std::vector<ggml_fp16_t> kv_h(kv_f.size()), vv_h(vv_f.size());
    std::vector<ggml_fp16_t> mv((size_t) sh.n_kv, ggml_fp32_to_fp16(0.0f));

    for (size_t i = 0; i < qv.size(); i++) {
        qv[i] = lcg_unit(seed) - 0.5f;
    }
    for (size_t i = 0; i < kv_f.size(); i++) {
        kv_f[i] = lcg_unit(seed) - 0.5f;
        kv_h[i] = ggml_fp32_to_fp16(kv_f[i]);
        kv_f[i] = ggml_fp16_to_fp32(kv_h[i]);
    }
    for (size_t i = 0; i < vv_f.size(); i++) {
        vv_f[i] = lcg_unit(seed) - 0.5f;
        vv_h[i] = ggml_fp32_to_fp16(vv_f[i]);
        vv_f[i] = ggml_fp16_to_fp32(vv_h[i]);
    }

    ggml_backend_tensor_set(q, qv.data(), 0, qv.size() * sizeof(float));
    ggml_backend_tensor_set(k, kv_h.data(), 0, kv_h.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(v, vv_h.data(), 0, vv_h.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(m, mv.data(), 0, mv.size() * sizeof(ggml_fp16_t));
    // Poison dst so an unwritten element cannot pass as a finite value.
    std::vector<float> poison((size_t) sh.dk * sh.n_head, NAN);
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

    // Exactness: double-precision CPU reference over the exact stored f16 k/v
    // and the f32 q. Head h reads KV head h / (n_head / n_head_kv).
    std::vector<float> got((size_t) sh.dk * sh.n_head);
    ggml_backend_tensor_get(dst, got.data(), 0, got.size() * sizeof(float));
    std::vector<double> ref((size_t) sh.dk * sh.n_head, 0.0);
    const uint32_t gqa = sh.n_head / sh.n_head_kv;
    for (uint32_t h = 0; h < sh.n_head; h++) {
        const uint32_t hk = h / gqa;
        std::vector<double> logits((size_t) sh.n_kv, 0.0);
        double mx = -1e300;
        for (uint32_t r = 0; r < sh.n_kv; r++) {
            double dot = 0.0;
            const float * qh = qv.data() + (size_t) sh.dk * h;
            const float * kr = kv_f.data() + (size_t) sh.dk * ((size_t) sh.n_kv * hk + r);
            for (uint32_t d = 0; d < sh.dk; d++) {
                dot += (double) qh[d] * (double) kr[d];
            }
            logits[r] = dot * (double) scale;
            if (logits[r] > mx) {
                mx = logits[r];
            }
        }
        double sum = 0.0;
        std::vector<double> p((size_t) sh.n_kv, 0.0);
        for (uint32_t r = 0; r < sh.n_kv; r++) {
            p[r] = std::exp(logits[r] - mx);
            sum += p[r];
        }
        for (uint32_t d = 0; d < sh.dk; d++) {
            double acc = 0.0;
            for (uint32_t r = 0; r < sh.n_kv; r++) {
                const float * vr = vv_f.data() + (size_t) sh.dk * ((size_t) sh.n_kv * hk + r);
                acc += p[r] * (double) vr[d];
            }
            ref[(size_t) sh.dk * h + d] = acc / sum;
        }
    }

    double sq_err = 0.0, sq_ref = 0.0;
    for (size_t i = 0; i < got.size(); i++) {
        const double g = (double) got[i];
        const double r = ref[i];
        if (!std::isfinite(g)) {
            res.mism++;
            continue;
        }
        const double ad = std::fabs(g - r);
        if (ad > 5e-4 * (1.0 + std::fabs(r))) {
            res.mism++;
        }
        if (ad > res.max_abs) {
            res.max_abs = ad;
        }
        const double rel = ad / (1.0 + std::fabs(r));
        if (rel > res.max_rel) {
            res.max_rel = rel;
        }
        sq_err += (g - r) * (g - r);
        sq_ref += r * r;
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

    // Final readback: the timed repetitions must leave the same reference
    // values (poison / stale data cannot hide behind the warmup check).
    std::vector<float> got_final(got.size());
    ggml_backend_tensor_get(dst, got_final.data(), 0, got_final.size() * sizeof(float));
    for (size_t i = 0; i < got_final.size(); i++) {
        const double g = (double) got_final[i];
        const double r = ref[i];
        if (!std::isfinite(g) || std::fabs(g - r) > 5e-4 * (1.0 + std::fabs(r))) {
            res.mism++;
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

}  // namespace

TEST(GaudiFaAccx2, Cells) {
    g_log_lines.clear();
    ggml_log_set(capture_log, nullptr);

    const char * env_body = std::getenv("GGML_GAUDI_FA_KERNEL");
    const char * env_hp   = std::getenv("GGML_GAUDI_FA_HEAD_PARALLEL");
    const std::string body = (env_body != nullptr && env_body[0] != '\0') ? env_body : k_bodies[0];
    const std::string hp   = (env_hp != nullptr && env_hp[0] != '\0') ? env_hp : "1(default)";

    bool known = false;
    for (const char * b : k_bodies) {
        if (body == b) {
            known = true;
            break;
        }
    }
    ASSERT_TRUE(known) << "unknown GGML_GAUDI_FA_KERNEL='" << body << "'";

    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        GTEST_SKIP() << "no gaudi device 0 (card-only test)";
    }
    ggml_backend_dev_t         dev  = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = dev != nullptr ? ggml_backend_dev_buffer_type(dev) : nullptr;
    ASSERT_NE(buft, nullptr) << "no device buffer type";

    printf("[H1423 ARM] kernel=%s head_parallel=%s shapes=%zu reps=%d\n", body.c_str(), hp.c_str(),
           sizeof(k_shapes) / sizeof(k_shapes[0]), kReps);
    fflush(stdout);

    std::vector<cell_result> rows;
    for (const shape & sh : k_shapes) {
        cell_result r;
        run_shape(backend, buft, sh, body.c_str(), r);
        printf("[H1423 CELL] kernel=%s hp=%s n_head=%u n_head_kv=%u dk=%u n_kv=%u median_us=%.2f "
               "mismatches=%lld nmse=%.3e max_abs=%.3e max_rel=%.3e\n",
               body.c_str(), hp.c_str(), r.n_head, r.n_head_kv, r.dk, r.n_kv, r.us, r.mism, r.nmse, r.max_abs,
               r.max_rel);
        fflush(stdout);
        rows.push_back(r);
    }

    // Kernel-load line proof: the ELF the loader uploaded must be the body the
    // knob names (a dispatch that fell through to another body fails here).
    const std::string * load_line = find_kernel_load(body);
    ASSERT_NE(load_line, nullptr) << "no kernel-load line for " << body;
    printf("[H1423 LOAD] kernel=%s line=%s", body.c_str(), load_line->c_str());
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
    EXPECT_EQ(total_mism, 0) << body << ": exactness mismatches=" << total_mism;
    EXPECT_LE(max_nmse, 5e-4) << body << ": max NMSE " << max_nmse;

    ggml_backend_free(backend);
}
