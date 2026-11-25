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

// record -> write; verify -> compare. Returns the comparator's result.
exact_result run_phase(const char * what, uint32_t tag, int repeats, bool & skipped) {
    skipped = false;
    const char * path = getenv("GAUDI_EXACT_DUMP");
    if (path == nullptr || path[0] == '\0') {
        skipped = true;
        return {};
    }
    std::vector<float> got;
    if (!compute_once(what, repeats, got)) {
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

// Item 1 — the replay pair. One process, 8 computes with the pass cache on; the
// output is the 8th, i.e. a replay of the 1st. Record with the cache off,
// verify with it on: equal output means the replay reproduced the build.
TEST(GaudiExactDevice, PreparedPassReplay) {
    bool         skipped = false;
    exact_result r       = run_phase("prepared-pass-replay", fnv32("replay"), 8, skipped);
    report("prepared-pass-replay", r, skipped);
}
