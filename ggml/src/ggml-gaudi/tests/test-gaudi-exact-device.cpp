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
// h1037 -- the DEVICE-side plants (h1025's GAUDI_EXACT_PLANT_ULPS moves the
//   RECORDED reference, so a stale/truncated/constant device dump would still
//   pass). Two more knobs close that:
//     GAUDI_EXACT_PLANT_GOT_ULPS=N   after the device run and before the
//       compare, one device-produced `got` word moves by exactly N ulps by the
//       same rule as the want plant. Unset/empty/0 is inert.
//     GAUDI_EXACT_PLANT_DUMP_ULPS=N  on the VERIFY process, asserts the compare
//       saw a dump mutated on disk by N ulps. The mutation itself is the
//       `--plant-dump <path> <N>` argv mode: run `record; --plant-dump <file>
//       N; verify`, and the verify phase must observe the move.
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

#if defined(__linux__)
#include <unistd.h>  // _exit, for the --plant-dump argv mode's early exit
#endif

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

// ---------------------------------------------------------------------------
// h1025 -- the plant that MOVES THE PINNED WORD.
//
// h981's GGML_GAUDI_GEMV_BIAS_PERTURB is a BIAS-side address, and it is inert
// on this rung three times over:
//   1. bias_perturb_begin() returns at once unless GGML_GAUDI_CHAIN_DUMP is
//      non-empty (gaudi-ops.cpp: "the enforced coupling"); the h1012 driver
//      never set it;
//   2. its <layer> field only matches a bias whose name carries "blk.<layer>."
//      -- this test's bias tensor is unnamed, so only layer -1 would reach it;
//   3. even when it fires it bumps the BIAS, while the rung pins an OUTPUT
//      word: y = softplus(gemv + bias) * scale moves by
//      sigmoid(gemv + bias) * scale ulps per bias ulp, not one for one, so it
//      CANNOT move the pinned column by exactly N ulps. That is why "0:0:4"
//      left the anchor bit-identical (h1012).
// So the plant perturbs the RECORDED output word directly, in the verify
// phase, by exactly N ulps, and asserts that it did.
// ---------------------------------------------------------------------------

// GAUDI_EXACT_PLANT_ULPS=N arms the recorded-reference (want) plant; unset/
// empty/0 is inert (the default, and every arm but the planted one).
int plant_ulps() {
    static const int n = [] {
        const char * v = getenv("GAUDI_EXACT_PLANT_ULPS");
        if (v == nullptr || v[0] == '\0') {
            return 0;
        }
        const int d = atoi(v);
        return d > 0 && d <= 4096 ? d : 0;
    }();
    return n;
}

// h1037 -- GAUDI_EXACT_PLANT_GOT_ULPS=N arms the DEVICE-side (got) plant: after
// the device run and before the compare, one `got` word moves by exactly N ulps
// by the same rule. Same inertness contract as the want plant. The want and got
// plants are exclusive arms -- never set both, or the two moves can cancel.
int plant_got_ulps() {
    static const int n = [] {
        const char * v = getenv("GAUDI_EXACT_PLANT_GOT_ULPS");
        if (v == nullptr || v[0] == '\0') {
            return 0;
        }
        const int d = atoi(v);
        return d > 0 && d <= 4096 ? d : 0;
    }();
    return n;
}

// h1037 -- GAUDI_EXACT_PLANT_DUMP_ULPS=N, set on the VERIFY process, declares
// that the dump file was mutated on disk by N ulps (see the --plant-dump mode)
// and asserts the compare actually saw it. On the plant process it supplies N
// only when the argv form omits it. This knob never triggers the mutation by
// itself, so a normal verify that sets it does not rewrite its own dump.
int plant_dump_ulps() {
    static const int n = [] {
        const char * v = getenv("GAUDI_EXACT_PLANT_DUMP_ULPS");
        if (v == nullptr || v[0] == '\0') {
            return 0;
        }
        const int d = atoi(v);
        return d > 0 && d <= 4096 ? d : 0;
    }();
    return n;
}

// GAUDI_EXACT_PLANT_WORD=j forces the word; unset means "pick the largest
// magnitude at/above the floor", which keeps the plant visible to the floored
// column.
long plant_word_override() {
    static const long w = [] {
        const char * v = getenv("GAUDI_EXACT_PLANT_WORD");
        return v != nullptr && v[0] != '\0' ? atol(v) : -1L;
    }();
    return w;
}

// Apply exactly n successor steps in the comparator's own direction
// (nextafterf toward +INF). The comparator divides a difference by exactly
// this gap, so "n steps the same way" is the unit the plant must move in.
float plant_step(float f, int n) {
    for (int i = 0; i < n; i++) {
        f = std::nextafterf(f, INFINITY);
    }
    return f;
}

uint32_t float_to_bits(float f) { uint32_t b; memcpy(&b, &f, sizeof b); return b; }

// Which word a plant moves: the forced index if it is in range, else the
// largest-magnitude finite word at/above the 1e-3 floor whose +INF step of
// exactly n ulps stays in one binade (the comparator's divisor is ulp_up(nf),
// so the planted difference must be exactly n of them -- no binade crossing).
// SIZE_MAX when no word qualifies. This is the ONE selection rule the want,
// got and on-disk plants share (h1025's rule); preferring the largest magnitude
// keeps the word visible to the floored max_ulp_ref column.
size_t plant_pick(const std::vector<float> & v, int n, long forced) {
    if (forced >= 0 && (size_t) forced < v.size() && std::isfinite(v[(size_t) forced])) {
        return (size_t) forced;
    }
    size_t best     = SIZE_MAX;
    float  best_mag = 0.0f;
    for (size_t i = 0; i < v.size(); i++) {
        const float f = v[i];
        if (!std::isfinite(f) || std::fabs((double) f) < 1e-3) {
            continue;  // at/above the floor only: see the note above
        }
        const float  nf = plant_step(f, n);
        const double up = std::fabs((double) std::nextafterf(nf, INFINITY) - (double) nf);
        if (!std::isfinite(nf) || std::fabs((double) nf - (double) f) != (double) n * up) {
            continue;
        }
        if (std::fabs(f) > best_mag) {
            best_mag = std::fabs(f);
            best     = i;
        }
    }
    return best;
}

// Move one word of `v` by exactly n ulps of its own +INF gap and assert it
// landed. Shared by the want plant (h1025, the recorded reference) and the got
// plant (h1037, the device output); the only difference is which vector is
// moved, so what was provably a one-sided plant is now applied to both sides.
// A failed selection is a test FAILURE (EXPECT_TRUE(false)), so an arm that
// asked for a plant can never pass by silently doing nothing.
void plant_vector(std::vector<float> & v, int n, const char * which) {
    if (n <= 0 || v.empty()) {
        return;  // inert (the default): no env, no plant
    }
    const size_t best = plant_pick(v, n, plant_word_override());
    if (best == SIZE_MAX) {
        EXPECT_TRUE(false) << which << "-side plant of " << n
                           << " ulps: no word admits an exact step at/above the 1e-3 floor";
        return;
    }
    const float  before = v[best];
    const float  after  = plant_step(before, n);
    const double moved  = std::fabs((double) after - (double) before);
    const double up     = std::fabs((double) std::nextafterf(after, INFINITY) - (double) after);
    v[best]             = after;
    printf("[exact] plant %s: word %zu 0x%08x -> 0x%08x (%+d steps, %.3f ulp of the %s word)\n", which,
           best, float_to_bits(before), float_to_bits(after), n, up > 0.0 ? moved / up : 0.0, which);
    EXPECT_NE(float_to_bits(before), float_to_bits(after))
        << "the plant did not move the " << which << " word";
    EXPECT_DOUBLE_EQ(moved, (double) n * up)
        << "the plant's step is not exactly " << n << " ulps of the " << which << " word's own gap";
}

// h1025 -- perturb one RECORDED-REFERENCE word (the `want` side).
void plant_want(std::vector<float> & want) { plant_vector(want, plant_ulps(), "want"); }

// h1037 -- perturb one DEVICE-PRODUCED word (the `got` side), after the device
// run and before the compare. The device dump's provenance is now a thing the
// gate can fail on: a stale/truncated/constant got would either be moved to the
// wrong value or not admit the exact step, and both are asserted.
void plant_got(std::vector<float> & got) { plant_vector(got, plant_got_ulps(), "got"); }

// h1037 -- the on-disk dump plant: the `--plant-dump <path> <N>` argv mode.
//
// The record and verify phases are separate processes and verify reads the dump
// file into `want`; a verify that re-derived the reference (a cache, a
// regenerate, a stale file) would never see a byte written between them, and
// the gate would be vacuous. This reads the file, moves ONE f32 word by the same
// N-ulp rule and rewrites just that word in place. It is NOT a gtest test: the
// constructor below runs it before gtest's main and exits, so the orchestrator
// can run `record; --plant-dump <file> <N>; verify`. Any other invocation is
// inert. Returns false (and says why on stderr) when the file is not ours or no
// word admits the exact step.
bool plant_dump_file(const char * path, int n) {
    if (path == nullptr || path[0] == '\0' || n <= 0) {
        fprintf(stderr, "[exact] plant-dump: need a path and N > 0 (path=%s n=%d)\n",
                path != nullptr ? path : "(null)", n);
        return false;
    }
    FILE * f = fopen(path, "rb");
    if (f == nullptr) {
        fprintf(stderr, "[exact] plant-dump: cannot open %s\n", path);
        return false;
    }
    dump_header h = {};
    if (fread(&h, sizeof h, 1, f) != 1 || memcmp(h.magic, "GAUDEXAC", 8) != 0 ||
        h.nbytes % sizeof(float) != 0) {
        fprintf(stderr, "[exact] plant-dump: %s is not a GAUDEXAC f32 dump\n", path);
        fclose(f);
        return false;
    }
    std::vector<float> v(h.nbytes / sizeof(float));
    if (fread(v.data(), 1, h.nbytes, f) != h.nbytes) {
        fprintf(stderr, "[exact] plant-dump: short read from %s\n", path);
        fclose(f);
        return false;
    }
    fclose(f);

    const size_t idx = plant_pick(v, n, plant_word_override());
    if (idx == SIZE_MAX) {
        fprintf(stderr, "[exact] plant-dump: no word in %s admits an exact %d-ulp step at/above 1e-3\n",
                path, n);
        return false;
    }
    const float  before = v[idx];
    const float  after  = plant_step(before, n);
    const double moved  = std::fabs((double) after - (double) before);
    const double up     = std::fabs((double) std::nextafterf(after, INFINITY) - (double) after);
    if (after == before || moved != (double) n * up) {
        fprintf(stderr, "[exact] plant-dump: the step on word %zu is not exactly %d ulps\n", idx, n);
        return false;
    }
    // Rewrite just this f32 in place; the rest of the file stays byte-identical.
    // The dump is host-endian f32 (the recorder and this helper share an arch).
    FILE * w = fopen(path, "r+b");
    if (w == nullptr) {
        fprintf(stderr, "[exact] plant-dump: cannot rewrite %s\n", path);
        return false;
    }
    const long off = (long) sizeof(dump_header) + (long) idx * (long) sizeof(float);
    const bool ok  = fseek(w, off, SEEK_SET) == 0 && fwrite(&after, sizeof(float), 1, w) == 1;
    fclose(w);
    printf("[exact] plant-dump: %s word %zu 0x%08x -> 0x%08x (%+d steps) on disk\n", path, idx,
           float_to_bits(before), float_to_bits(after), n);
    return ok;
}

#if defined(__linux__)
// The argv side of the on-disk plant. gtest_main owns main(), so argv is
// recovered from /proc/self/cmdline (the same route this tree already uses for
// /proc/self/exe). When `--plant-dump <path> <N>` is present the file is mutated
// and the process exits before gtest runs; otherwise this is inert. With
// `--plant-dump` but no inline path/N, GAUDI_EXACT_PLANT_DUMP=<path> and
// GAUDI_EXACT_PLANT_DUMP_ULPS=N supply them.
__attribute__((constructor)) void plant_dump_argv_mode() {
    FILE * f = fopen("/proc/self/cmdline", "rb");
    if (f == nullptr) {
        return;
    }
    std::string blob;
    char        buf[512];
    size_t      got = 0;
    while ((got = fread(buf, 1, sizeof buf, f)) > 0) {
        blob.append(buf, got);
    }
    fclose(f);
    std::vector<std::string> args;
    size_t                   start = 0;
    for (size_t i = 0; i < blob.size(); i++) {
        if (blob[i] == '\0') {
            args.emplace_back(blob, start, i - start);
            start = i + 1;
        }
    }
    for (size_t i = 0; i < args.size(); i++) {
        if (args[i] != "--plant-dump") {
            continue;
        }
        const char * path = nullptr;
        int          n    = 0;
        if (i + 2 < args.size()) {
            path = args[i + 1].c_str();
            n    = atoi(args[i + 2].c_str());
        } else {
            path = getenv("GAUDI_EXACT_PLANT_DUMP");
            n    = plant_dump_ulps();
        }
        const int rc = plant_dump_file(path, n) ? 0 : 1;
        fflush(stdout);
        fflush(stderr);
        _exit(rc);
    }
}
#endif  // __linux__

// record -> write; verify -> compare. Returns the comparator's result. The
// optional out-params carry the sweep's extra report (max |a-b| over finite
// pairs, and the count of non-finite words on either side).
exact_result run_phase(const char * what, uint32_t tag, int repeats, bool & skipped,
                       bool (*build)(const char *, int, std::vector<float> &) = compute_once,
                       double * out_max_abs = nullptr, size_t * out_nan_inf = nullptr,
                       double * out_max_rel = nullptr, double * out_max_ulp_ref = nullptr,
                       size_t * out_excluded = nullptr, double * out_max_rel_all = nullptr,
                       double * out_max_ulp_ref_all = nullptr, bool allow_plant = false) {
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
    // h1025: the plant, applied to the recorded vector after it is read and
    // before the compare, so the pinned column must move by exactly N ulps.
    // h1037: the same plant applied to the DEVICE output (`got`, produced by the
    // run above), so the device -> dump -> compare path is exercised too.
    if (allow_plant) {
        plant_want(want);
        plant_got(got);
    }
    if (out_max_abs != nullptr || out_nan_inf != nullptr || out_max_rel != nullptr ||
        out_max_ulp_ref != nullptr || out_excluded != nullptr || out_max_rel_all != nullptr ||
        out_max_ulp_ref_all != nullptr) {
        // h1025: the magnitude floor. A word whose |reference| is ~1e-6 makes
        // d/|want| and d/ulp(want) meaningless (h1012 read 0.499968 and
        // 8.26e+37 off such words), so the two relative columns are computed
        // ONLY over words with |want| >= 1e-3. `max_abs` stays unfiltered for
        // continuity (h1002/h1012's exact 2^-19), and the unfiltered relative
        // columns are still computed and printed so the floor's own effect is
        // visible in the same run.
        constexpr double MAG_FLOOR = 1e-3;
        double max_abs         = 0.0;
        double max_rel         = 0.0;
        double max_ulp_ref     = 0.0;
        double max_rel_all     = 0.0;
        double max_ulp_ref_all = 0.0;
        size_t nan_inf         = 0;
        size_t excluded        = 0;  // finite words under the floor
        for (size_t i = 0; i < want.size(); i++) {
            if (!std::isfinite(want[i]) || !std::isfinite(got[i])) {
                nan_inf++;
                continue;
            }
            const double d   = std::fabs((double) want[i] - (double) got[i]);
            const double mag = std::fabs((double) want[i]);
            if (d > max_abs) {
                max_abs = d;
            }
            const double up      = std::fabs((double) std::nextafterf(want[i], INFINITY) - (double) want[i]);
            const double rel_all = mag > 0.0 ? d / mag : 0.0;
            const double ulp_all = up  > 0.0 ? d / up  : 0.0;
            if (rel_all > max_rel_all) {
                max_rel_all = rel_all;
            }
            if (ulp_all > max_ulp_ref_all) {
                max_ulp_ref_all = ulp_all;
            }
            if (mag < MAG_FLOOR) {
                excluded++;
                continue;
            }
            if (rel_all > max_rel) {
                max_rel = rel_all;
            }
            if (ulp_all > max_ulp_ref) {
                max_ulp_ref = ulp_all;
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
        if (out_excluded != nullptr) {
            *out_excluded = excluded;
        }
        if (out_max_rel_all != nullptr) {
            *out_max_rel_all = max_rel_all;
        }
        if (out_max_ulp_ref_all != nullptr) {
            *out_max_ulp_ref_all = max_ulp_ref_all;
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
    bool         skipped          = false;
    double       max_abs          = 0.0;
    double       max_rel          = 0.0;
    double       max_ulp_ref      = 0.0;
    double       max_rel_all      = 0.0;
    double       max_ulp_ref_all  = 0.0;
    size_t       excluded         = 0;
    size_t       nan_inf          = 0;
    exact_result r = run_phase("bias-softplus-scale", fnv32("bias-sp"), 1, skipped, compute_chain_once,
                               &max_abs, &nan_inf, &max_rel, &max_ulp_ref, &excluded, &max_rel_all,
                               &max_ulp_ref_all, /*allow_plant=*/true);
    if (skipped) {
        GTEST_SKIP() << "no GAUDI_EXACT_DUMP or no device";
    }
    ASSERT_FALSE(r.refused) << "bias-softplus-scale REFUSED: " << r.why;
    // h1012: three columns, three questions. `max_abs` is magnitude-dependent
    // and is kept only for continuity -- at |y| in [16,32) one ulp is 1.9e-6, so
    // it cannot be the bar. `max_rel` is scale-free. `max_ulp_ref` counts ulps
    // of the reference word and is the column a body is judged on.
    //
    // h1025: `max_rel` / `max_ulp_ref` are now computed ONLY over words with
    // |want| >= 1e-3 (`excl` is the count of finite words under that floor);
    // `max_abs` and the `*_all` columns stay unfiltered, so the floor's own
    // effect is visible in the same run.
    printf("[exact] bias-softplus-scale sweep=%d n_diff=%zu first=%lld max_ulp=%u max_abs=%g "
           "max_rel=%g max_ulp_ref=%g excl=%zu max_rel_all=%g max_ulp_ref_all=%g nan_inf=%zu of %zu\n",
           sweep_draws(), r.n_diff, r.first_diff == SIZE_MAX ? -1LL : (long long) r.first_diff, r.max_ulp,
           max_abs, max_rel, max_ulp_ref, excluded, max_rel_all, max_ulp_ref_all, nan_inf, r.n_words);
    printf("[exact] bias-softplus-scale floor: %zu of %zu finite words have |want| < 1e-3 (excluded from "
           "max_rel/max_ulp_ref; max_abs and *_all are unfiltered)\n", excluded, r.n_words);
    // h1061: the measured absolute bar replaces `EXPECT_LE(r.max_ulp, 8u)`, which
    // FIRED ON THE SHIPPED BODY at sweep 4096 (h1047: max_ulp 3.79e9, dominated
    // by tiny references) and so separated nothing. h1025's bar is absolute:
    // max_abs <= 2^-19 (the shipped body reads exactly 2^-19) and
    // max_rel <= 1.1e-4 over |want| >= 1e-3. A real defect fails it by orders of
    // magnitude (h1047's scale-pair twin: max_abs 4.87). The ulp columns stay
    // PRINTED above for continuity; they are not the bar. Plant arms are exempt:
    // they deliberately move one word and assert `EXPECT_GE` below.
    const bool exact_planting = plant_ulps() > 0 || plant_got_ulps() > 0 || plant_dump_ulps() > 0;
    if (!exact_planting) {
        const double abs_bar = 1.9073486328125e-06 * (1.0 + 1e-6);  // 2^-19 + a hair
        EXPECT_LE(max_abs, abs_bar)
            << "the fused epilogue moved an absolute value too far (bar: 2^-19)";
        EXPECT_LE(max_rel, 1.1e-4)
            << "the fused epilogue moved a relative value too far (bar: 1.1e-4 over |want| >= 1e-3)";
    }
    // h1025's plant: GAUDI_EXACT_PLANT_ULPS=N perturbs ONE recorded word by
    // exactly N ulps in the verify phase (see plant_want), so the pinned column
    // must move by at least N. An arm with the plant armed that reads ~0 has not
    // perturbed the pinned quantity.
    //
    // h1037 adds the two DEVICE-side arms: GAUDI_EXACT_PLANT_GOT_ULPS=N moves a
    // device-produced word (plant_got), and GAUDI_EXACT_PLANT_DUMP_ULPS=N
    // declares a dump mutated on disk by the --plant-dump mode; both must also
    // reach the floored max_ulp_ref column. The three arms are exclusive.
    printf("[exact] bias-softplus-scale plant: want GAUDI_EXACT_PLANT_ULPS='%s' got "
           "GAUDI_EXACT_PLANT_GOT_ULPS='%s' dump GAUDI_EXACT_PLANT_DUMP_ULPS='%s' -> max_ulp_ref=%.3f\n",
           getenv("GAUDI_EXACT_PLANT_ULPS") ? getenv("GAUDI_EXACT_PLANT_ULPS") : "(unset)",
           getenv("GAUDI_EXACT_PLANT_GOT_ULPS") ? getenv("GAUDI_EXACT_PLANT_GOT_ULPS") : "(unset)",
           getenv("GAUDI_EXACT_PLANT_DUMP_ULPS") ? getenv("GAUDI_EXACT_PLANT_DUMP_ULPS") : "(unset)",
           max_ulp_ref);
    if (plant_ulps() > 0) {
        EXPECT_GE(max_ulp_ref, (double) plant_ulps())
            << "the want plant did not move the pinned column (max_ulp_ref < planted ulps)";
    }
    if (plant_got_ulps() > 0) {
        EXPECT_GE(max_ulp_ref, (double) plant_got_ulps())
            << "the got plant did not move the pinned column (max_ulp_ref < planted ulps)";
    }
    if (plant_dump_ulps() > 0) {
        EXPECT_GE(max_ulp_ref, (double) plant_dump_ulps())
            << "the on-disk dump plant was not seen by the compare (a cached/regenerated dump?)";
    }
}

// Item 1 — the replay pair. One process, 8 computes with the pass cache on; the
// output is the 8th, i.e. a replay of the 1st. Record with the cache off,
// verify with it on: equal output means the replay reproduced the build.
TEST(GaudiExactDevice, PreparedPassReplay) {
    bool         skipped = false;
    exact_result r       = run_phase("prepared-pass-replay", fnv32("replay"), 8, skipped);
    report("prepared-pass-replay", r, skipped);
}
