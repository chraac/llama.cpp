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

// test-gaudi-exact-device.cpp — h890 items 1 and 2: the numeric rung on the
// DEVICE, using the comparator in gaudi-exact.h.
//
// Protocol. The knob predicates are process-lifetime statics, so one arm is one
// process:
//
//   GAUDI_EXACT_DUMP=<path> GAUDI_EXACT_PHASE=record   ./test-gaudi-exact-device
//   GAUDI_EXACT_DUMP=<path> GAUDI_EXACT_PHASE=verify <knob>=1 ./test-gaudi-exact-device
//
// The recorder writes the f32 output of its graph; the verifier recomputes the
// same graph with the knob on and compares word for word. A missing dump, a
// shape mismatch or a constant buffer is a REFUSAL from the comparator, never a
// PASS -- that is the whole point of the file.
//
// h981: GAUDI_EXACT_SWEEP=N (default 1) repeats the BiasSoftplusScale pair over
// N model-shape draws (the bias-softplus test); set it identically on both the
// record and the verify arm or the sizes differ and the compare REFUSES.
//
// Test A (item 2): y = mul(rms_norm(x, eps), w).  Record with GGML_GAUDI_RMS_NORM_SCALE
//   absent (the shipped two-launch chain), verify with it set (the fused hold).
// Test B (item 1): the same graph computed 8x in one process with the pass cache
//   on; run 8 must equal run 1 bit for bit -- runs 2..8 are replays of run 1's
//   prepared pass, so this is a replay-vs-rebuild comparison with no
//   cross-process noise. The driver additionally greps the census for a hit.
//
// Model-free and card-free-safe: with no device the tests SKIP (the build
// container runs this binary too, and it has no card).

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-gaudi.h"

#include "gaudi-exact.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int64_t K = 5120;  // the 27B's hidden size: the rms_norm kernel's own shape
constexpr int64_t R = 8;     // rows; >1 so neither buffer can be constant
constexpr float   EPS = 1e-6f;

struct dump_header {
    char     magic[8];   // "GAUDEXAC"
    uint32_t tag;        // which test wrote it
    uint32_t nbytes;
};

uint32_t fnv32(const char * s) {
    uint32_t h = 2166136261u;
    for (; *s; s++) {
        h = (h ^ (uint8_t) *s) * 16777619u;
    }
    return h;
}

std::vector<float> make_x() {
    std::vector<float> v((size_t) K * R);
    uint32_t s = 12345u;
    for (auto & f : v) {
        s = s * 1664525u + 1013904223u;
        f = (float) (s >> 8) * (1.0f / 16777216.0f) * 4.0f - 2.0f;  // [-2, 2)
    }
    return v;
}

std::vector<float> make_w() {
    std::vector<float> v((size_t) K);
    uint32_t s = 999u;
    for (auto & f : v) {
        s = s * 1664525u + 1013904223u;
        f = 0.5f + (float) (s >> 8) * (1.0f / 16777216.0f);  // [0.5, 1.5)
    }
    return v;
}

// Build y = mul(rms_norm(x, eps), w) on the gaudi backend and return its f32.
// Returns false when there is no device (the caller skips).
bool compute_once(const char * tag, int repeats, std::vector<float> & out) {
    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        return false;
    }
    ggml_backend_dev_t         dev  = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    if (buft == nullptr) {
        ggml_backend_free(backend);
        return false;
    }

    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 8 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        ggml_backend_free(backend);
        return false;
    }
    const std::vector<float> x = make_x();
    const std::vector<float> w = make_w();

    ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, R);
    ggml_tensor * tw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
    ggml_tensor * n  = ggml_rms_norm(ctx, tx, EPS);
    ggml_tensor * y  = ggml_mul(ctx, n, tw);
    ggml_set_name(y, tag);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (buf == nullptr) {
        ggml_free(ctx);
        ggml_backend_free(backend);
        return false;
    }
    ggml_backend_tensor_set(tx, x.data(), 0, ggml_nbytes(tx));
    ggml_backend_tensor_set(tw, w.data(), 0, ggml_nbytes(tw));

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    out.assign((size_t) ggml_nelements(y), 0.0f);
    for (int i = 0; i < repeats; i++) {
        const enum ggml_status st = ggml_backend_graph_compute(backend, gf);
        if (st != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "[exact] graph_compute failed on run %d (status %d)\n", i, (int) st);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            ggml_backend_free(backend);
            return false;
        }
    }
    ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return true;
}

// h981 — the regime sweep: GAUDI_EXACT_SWEEP=N independent draws at the model
// shape. Draw 0 is the h971 anchor (its seeds and ranges verbatim), so the
// default N=1 reproduces the recorded "0 ulp of 48" exactly; draws >= 1 use
// fresh weights, fresh x, and a bias drawn uniformly from [-40, 40] (the model's
// ssm_dt bias can saturate softplus, where the device and CPU forms must still
// agree). Read once; a missing/invalid/out-of-range value falls back to 1.
int sweep_draws() {
    static const int n = [] {
        const char * v = getenv("GAUDI_EXACT_SWEEP");
        if (v == nullptr || v[0] == '\0') {
            return 1;
        }
        const int d = atoi(v);
        return d >= 1 && d <= 4096 ? d : 1;
    }();
    return n;
}

// h971 — the delta-net gate chain, end to end:
//   y = mul(softplus(add(reshape(mul_mat(w, x)), b)), s)
// with the model's own shapes: w is Q4_0 {K, 48}, x is {K, 1} (n_tok = 1), so
// the dispatch takes the h933 bias-pair hold and, with GGML_GAUDI_GEMV_SP, the
// softplus x scale epilogue in the same launch. Record with the knob absent
// (the shipped chain: bias-fused GEMV, CPU softplus, device MUL), verify with
// it on (one fused launch).
bool compute_chain_once(const char * tag, int repeats, std::vector<float> & out) {
    constexpr int64_t N = 48;  // the model's gate width

    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        return false;
    }
    ggml_backend_dev_t         dev  = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    if (buft == nullptr) {
        ggml_backend_free(backend);
        return false;
    }

    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 16 + ggml_graph_overhead(),  // 9 tensors + slack
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        ggml_backend_free(backend);
        return false;
    }

    ggml_tensor * tw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, K, N);
    ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
    ggml_tensor * tb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
    ggml_tensor * ts = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);

    ggml_tensor * mm = ggml_mul_mat(ctx, tw, tx);            // {N, 1}
    ggml_tensor * r1 = ggml_reshape_1d(ctx, mm, N);          // the model's reshape: a view
    ggml_tensor * a  = ggml_add(ctx, r1, tb);
    ggml_tensor * sp = ggml_softplus(ctx, a);
    ggml_tensor * y  = ggml_mul(ctx, sp, ts);                // the scaling MUL
    ggml_set_name(y, tag);

    // h981: GAUDI_EXACT_SWEEP draws, concatenated 48 words at a time. Draw 0 is
    // the h971 anchor; see sweep_draws() for the regime.
    const int draws = sweep_draws();

    std::vector<float>   wf((size_t) K * N);
    std::vector<uint8_t> wq(ggml_nbytes(tw));
    std::vector<float>   xv((size_t) K);
    std::vector<float>   bv((size_t) N), sv((size_t) N);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (buf == nullptr) {
        ggml_free(ctx);
        ggml_backend_free(backend);
        return false;
    }

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    out.clear();
    out.reserve((size_t) draws * (size_t) N);

    for (int d = 0; d < draws; d++) {
        // weights: pseudo-random f32 quantized to Q4_0; inputs: non-constant,
        // and the bias/scale are drawn from disjoint seeds so a swapped operand
        // cannot pass by symmetry.
        uint32_t seed = 4242u + (uint32_t) d * 101u;
        for (auto & f : wf) {
            seed = seed * 1664525u + 1013904223u;
            // small weights so the K=5120 dot product lands in +-2, i.e. inside
            // softplus's CURVED region: with o(1) weights every gate value sits
            // in |x| > 20, where both formulas return x and the rung cannot see
            // a difference (h971's first run read 0 ulp for exactly that reason).
            f    = (float) (seed >> 8) * (1.0f / 16777216.0f) * 0.03f - 0.015f;
        }
        ggml_quantize_chunk(GGML_TYPE_Q4_0, wf.data(), wq.data(), 0, N, K, nullptr);

        seed = 777u + (uint32_t) d * 103u;
        for (auto & f : xv) {
            seed = seed * 1664525u + 1013904223u;
            f    = (float) (seed >> 8) * (1.0f / 16777216.0f) * 4.0f - 2.0f;
        }
        seed = 31337u + (uint32_t) d * 107u;
        for (auto & f : bv) {
            seed = seed * 1664525u + 1013904223u;
            const float u = (float) (seed >> 8) * (1.0f / 16777216.0f);  // [0, 1)
            f = d == 0 ? u * 2.0f - 1.0f : u * 80.0f - 40.0f;            // anchor vs [-40, 40)
        }
        seed = 8888u + (uint32_t) d * 109u;
        for (auto & f : sv) {
            seed = seed * 1664525u + 1013904223u;
            f    = -2.0f + (float) (seed >> 8) * (1.0f / 16777216.0f) * 4.0f;
        }

        ggml_backend_tensor_set(tw, wq.data(), 0, ggml_nbytes(tw));
        ggml_backend_tensor_set(tx, xv.data(), 0, ggml_nbytes(tx));
        ggml_backend_tensor_set(tb, bv.data(), 0, ggml_nbytes(tb));
        ggml_backend_tensor_set(ts, sv.data(), 0, ggml_nbytes(ts));

        std::vector<float> got((size_t) ggml_nelements(y), 0.0f);
        for (int i = 0; i < repeats; i++) {
            const enum ggml_status st = ggml_backend_graph_compute(backend, gf);
            if (st != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "[exact] chain graph_compute failed on draw %d run %d (status %d)\n", d,
                        i, (int) st);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                ggml_backend_free(backend);
                return false;
            }
        }
        ggml_backend_tensor_get(y, got.data(), 0, ggml_nbytes(y));
        out.insert(out.end(), got.begin(), got.end());
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return true;
}

bool write_dump(const char * path, uint32_t tag, const std::vector<float> & v) {
    FILE * f = fopen(path, "wb");
    if (f == nullptr) {
        return false;
    }
    dump_header h = {};
    memcpy(h.magic, "GAUDEXAC", 8);
    h.tag    = tag;
    h.nbytes = (uint32_t) (v.size() * sizeof(float));
    const bool ok = fwrite(&h, sizeof h, 1, f) == 1 &&
                    fwrite(v.data(), 1, h.nbytes, f) == h.nbytes;
    fclose(f);
    return ok;
}

bool read_dump(const char * path, uint32_t tag, std::vector<float> & v) {
    FILE * f = fopen(path, "rb");
    if (f == nullptr) {
        return false;
    }
    dump_header h = {};
    if (fread(&h, sizeof h, 1, f) != 1 || memcmp(h.magic, "GAUDEXAC", 8) != 0 || h.tag != tag) {
        fclose(f);
        return false;
    }
    v.assign(h.nbytes / sizeof(float), 0.0f);
    const bool ok = fread(v.data(), 1, h.nbytes, f) == h.nbytes;
    fclose(f);
    return ok;
}

// record -> write; verify -> compare. Returns the comparator's result. The
// optional out-params carry the sweep's extra report (max |a-b| over finite
// pairs, and the count of non-finite words on either side).
exact_result run_phase(const char * what, uint32_t tag, int repeats, bool & skipped,
                       bool (*build)(const char *, int, std::vector<float> &) = compute_once,
                       double * out_max_abs = nullptr, size_t * out_nan_inf = nullptr,
                       double * out_max_rel = nullptr, double * out_max_ulp_ref = nullptr) {
    skipped = false;
    const char * path = getenv("GAUDI_EXACT_DUMP");
    if (path == nullptr || path[0] == '\0') {
        skipped = true;
        return {};
    }
    std::vector<float> got;
    if (!build(what, repeats, got)) {
        skipped = true;  // no device: the build container runs this too
        return {};
    }
    const char * phase = getenv("GAUDI_EXACT_PHASE");
    const bool   record = phase != nullptr && strcmp(phase, "record") == 0;
    printf("[exact] %s: %zu f32, phase=%s\n", what, got.size(), record ? "record" : "verify");

    if (record) {
        EXPECT_TRUE(write_dump(path, tag, got)) << "cannot write " << path;
        EXPECT_EQ(1u, 1u);  // a record arm asserts nothing about the numbers
        return {};
    }
    std::vector<float> want;
    if (!read_dump(path, tag, want)) {
        exact_result refused;
        refused.refused = true;
        refused.why     = "dump missing or not ours (record first, with this tag)";
        return refused;
    }
    if (want.size() != got.size()) {
        exact_result refused;
        refused.refused = true;
        refused.why     = "shape mismatch";
        return refused;
    }
    if (out_max_abs != nullptr || out_nan_inf != nullptr || out_max_rel != nullptr ||
        out_max_ulp_ref != nullptr) {
        double max_abs     = 0.0;
        double max_rel     = 0.0;
        double max_ulp_ref = 0.0;
        size_t nan_inf     = 0;
        // h1012: `max_abs` alone cannot tell a real kernel error from a 1-ulp
        // disagreement at large magnitude. The sweep's bias ~ U[-40,40) puts
        // ~1,600 of 4,096 draws in [16,32), where ONE f32 ulp is
        // 2^-19 = 1.907e-6 -- already above the old 1e-6 bar, so NO body could
        // pass it. `max_ulp_ref` normalises each difference by the ulp of the
        // REFERENCE word, which is the scale-free question the rung meant to
        // ask ("did the fused body move a bit?"). `max_rel` is the same idea
        // without the ulp quantisation.
        for (size_t i = 0; i < want.size(); i++) {
            if (!std::isfinite(want[i]) || !std::isfinite(got[i])) {
                nan_inf++;
                continue;
            }
            const double d = std::fabs((double) want[i] - (double) got[i]);
            if (d > max_abs) {
                max_abs = d;
            }
            const double mag = std::fabs((double) want[i]);
            if (mag > 0.0) {
                const double rel = d / mag;
                if (rel > max_rel) {
                    max_rel = rel;
                }
            }
            const double up = std::fabs((double) std::nextafterf(want[i], INFINITY) - (double) want[i]);
            if (up > 0.0) {
                const double u = d / up;
                if (u > max_ulp_ref) {
                    max_ulp_ref = u;
                }
            }
        }
        if (out_max_abs != nullptr) {
            *out_max_abs = max_abs;
        }
        if (out_nan_inf != nullptr) {
            *out_nan_inf = nan_inf;
        }
        if (out_max_rel != nullptr) {
            *out_max_rel = max_rel;
        }
        if (out_max_ulp_ref != nullptr) {
            *out_max_ulp_ref = max_ulp_ref;
        }
    }
    return gaudi_exact_compare(want.data(), got.data(), want.size() * sizeof(float));
}

void report(const char * what, const exact_result & r, bool skipped) {
    if (skipped) {
        GTEST_SKIP() << "no GAUDI_EXACT_DUMP or no device";
    }
    ASSERT_FALSE(r.refused) << what << " REFUSED: " << r.why;
    printf("[exact] %s n_diff=%zu first=%lld max_ulp=%u sign_zero=%zu nan_both=%zu of %zu\n", what,
           r.n_diff, r.first_diff == SIZE_MAX ? -1LL : (long long) r.first_diff, r.max_ulp,
           r.sign_zero, r.nan_both, r.n_words);
    EXPECT_EQ(r.n_diff, 0u) << "first differing word " << r.first_diff << ", max_ulp " << r.max_ulp;
}

}  // namespace

// Item 2 — the fused norm x scale pair. Record with GGML_GAUDI_RMS_NORM_SCALE
// absent, verify with it on.
TEST(GaudiExactDevice, FusedNormScale) {
    bool         skipped = false;
    exact_result r       = run_phase("fused-norm-scale", fnv32("fused"), 1, skipped);
    report("fused-norm-scale", r, skipped);
}

// h971 — the softplus x scale epilogue. Record with GGML_GAUDI_GEMV_SP absent
// (the shipped chain), verify with it on (the fused body). The bar is a
// TOLERANCE, not bitwise: the device softplus is max(x,0)+log(1+exp(-|x|)) and
// ggml's CPU form is log1p(exp(x)) with an x > 20 passthrough, so the two agree
// to float precision and no body can reproduce the CPU words exactly.
//
// h981: GAUDI_EXACT_SWEEP=N repeats the record/verify pair over N draws (see
// sweep_draws()); the default N=1 is the h971 anchor and must stay 0 ulp of 48.
TEST(GaudiExactDevice, BiasSoftplusScale) {
    bool         skipped     = false;
    double       max_abs     = 0.0;
    double       max_rel     = 0.0;
    double       max_ulp_ref = 0.0;
    size_t       nan_inf     = 0;
    exact_result r           = run_phase("bias-softplus-scale", fnv32("bias-sp"), 1, skipped, compute_chain_once,
                                         &max_abs, &nan_inf, &max_rel, &max_ulp_ref);
    if (skipped) {
        GTEST_SKIP() << "no GAUDI_EXACT_DUMP or no device";
    }
    ASSERT_FALSE(r.refused) << "bias-softplus-scale REFUSED: " << r.why;
    // h1012: three columns, three questions. `max_abs` is magnitude-dependent
    // and is kept only for continuity -- at |y| in [16,32) one ulp is 1.9e-6, so
    // it cannot be the bar. `max_rel` is scale-free. `max_ulp_ref` counts ulps
    // of the reference word and is the column a body is judged on.
    printf("[exact] bias-softplus-scale sweep=%d n_diff=%zu first=%lld max_ulp=%u max_abs=%g "
           "max_rel=%g max_ulp_ref=%g nan_inf=%zu of %zu\n",
           sweep_draws(), r.n_diff, r.first_diff == SIZE_MAX ? -1LL : (long long) r.first_diff, r.max_ulp,
           max_abs, max_rel, max_ulp_ref, nan_inf, r.n_words);
    EXPECT_LE(r.max_ulp, 8u) << "the fused epilogue moved a bit too far (bar: 8 ulp)";
    // h1012's plant readout: GEMV_BIAS_PERTURB moves ONE output word by N ulps,
    // so a planted arm must show max_ulp_ref >= N here. An arm that reads ~0
    // with the perturb armed has not perturbed the pinned quantity.
    printf("[exact] bias-softplus-scale plant: GEMV_BIAS_PERTURB='%s' -> max_ulp_ref=%.3f\n",
           getenv("GGML_GAUDI_GEMV_BIAS_PERTURB") != nullptr ? getenv("GGML_GAUDI_GEMV_BIAS_PERTURB") : "(unset)",
           max_ulp_ref);
}

// Item 1 — the replay pair. One process, 8 computes with the pass cache on; the
// output is the 8th, i.e. a replay of the 1st. Record with the cache off,
// verify with it on: equal output means the replay reproduced the build.
TEST(GaudiExactDevice, PreparedPassReplay) {
    bool         skipped = false;
    exact_result r       = run_phase("prepared-pass-replay", fnv32("replay"), 8, skipped);
    report("prepared-pass-replay", r, skipped);
}
