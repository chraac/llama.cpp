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

// test-gaudi-mulmat-shipped.cpp — h741 Item 0/Item 1: drive the SHIPPED
// mul_mat seam `mme_mul_mat_claim` (gaudi-ops.cpp:2389, gated by
// GGML_GAUDI_MME_MUL_MAT, called from the op at gaudi-ops.cpp:3244) on a
// synthetic, MODEL-FREE carrier at the two pre-registered MME axes.
//
// This deliberately does NOT go through ggml_backend_supports_op: the gaudi
// supports_op rejects F16-weight *prefill* MUL_MAT (ggml-gaudi.cpp:1313, unless
// GGML_GAUDI_F16_GEMM) and test-backend-ops has no 17408/5120 case, so the
// normal scheduler path cannot reach the claim at these axes. Instead the
// driver builds a plain ggml graph and calls ggml_backend_graph_compute on a
// real gaudi backend directly; that entry iterates every node
// (ggml-gaudi.cpp:908) with NO supports_op re-check, so the F16 MUL_MAT node
// reaches ggml_gaudi_compute_forward -> the claim at :3244. That is the ONE
// thing test-backend-ops cannot do.
//
// scal bring-up (h741 staleness note): h697's "no non-test TU calls scal_init"
// is superseded by h700 — the device ctor (ggml-gaudi.cpp:1073) calls
// scal_operands_open() -> the vendor scal_init() (gaudi-scal-operands.cpp:131)
// when GGML_GAUDI_SCAL_OPERANDS is set. So constructing a real backend context
// with GGML_GAUDI_SCAL_OPERANDS=1 brings the production FW up, which the MME
// dispatch (scal ring, gaudi-scal-stream.cpp:523) needs to retire; without it
// the seam stalls ~2 s and falls back to the TPC path (h697). The device ctor
// runs when the registry is first touched, i.e. inside the ggml_backend_gaudi_*
// call below, so the env must be set by the caller BEFORE this binary runs.
// FALLBACK (if that proves impossible at build/run time): dlopen("libscal.so")
// + dlsym("scal_init")(fd, ":/default.json", &sh, nullptr) exactly as
// tests/gaudi-bringup.cpp:16840/16887 does, then point the per-fd session at
// the pool the way gaudi-scal-operands.cpp:131-141 does.
//
// Reference method. The shipped seam computes on the DEVICE as: cast the f32
// activation to f16, run the fp16 GEMM storing fp16 C, then widen f16→f32 into
// dst. The driver only sees dst (the intermediate fp16 C is internal scratch),
// so the "CPU f32 reference" must reproduce that pipeline exactly for the
// finite-exact bar to be reachable. The operands below are therefore small
// sparse INTEGERS chosen so every product and every partial sum is exactly
// representable in fp16 (|sum| < 2048) — the fp16 GEMM result is then exact and
// independent of the MME's reduction order, so a CPU f32 reference matches any
// correct kernel bit-for-bit. A NaN is injected into one token so the NaN→NaN
// (payload-only) residual h726 recorded is also exercised. Pre-registered pass
// bar (do NOT move it): 0 both-finite and 0 one-finite diffs on BOTH axes; the
// residual must be NaN-payload-only.
//
// Invocation (card, slot 1, model-free):
//   GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_SCAL_OPERANDS=1 \
//     ./bin/test-gaudi-mulmat-shipped 2> mulmat.err
//   then grep mulmat.err for "mme-mulmat seam ENGAGED" to confirm the SHIPPED
//   claim ran (not the TPC fallback).

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-gaudi.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

// A value is "finite" for the gate unless its exponent is all-ones (inf/NaN).
static bool finite_f32(uint32_t bits) {
    return ((bits >> 23) & 0xffu) != 0xffu;
}

struct classify_result {
    size_t total       = 0;
    size_t bit_equal   = 0;  // identical f32 bits
    size_t both_finite = 0;  // both finite, bits differ  (a REAL defect)
    size_t one_finite  = 0;  // one finite, other inf/NaN (a REAL defect)
    size_t nan_both    = 0;  // both inf/NaN, bits differ  (payload/sign only)
    size_t nan_got     = 0;  // non-finite count in got
    size_t nan_want    = 0;  // non-finite count in want
    size_t first_bad   = (size_t) -1;  // first both-finite/one-finite index
    // the pre-registered bar: the shipped path's C is finite-exact + NaN->NaN
    bool   pass() const { return both_finite == 0 && one_finite == 0; }
};

static classify_result classify(const float * got, const float * want, size_t n) {
    classify_result r;
    r.total = n;
    const uint32_t * g = reinterpret_cast<const uint32_t *>(got);
    const uint32_t * w = reinterpret_cast<const uint32_t *>(want);
    for (size_t i = 0; i < n; ++i) {
        const bool gf = finite_f32(g[i]);
        const bool wf = finite_f32(w[i]);
        if (!gf) ++r.nan_got;
        if (!wf) ++r.nan_want;
        if (g[i] == w[i]) {
            ++r.bit_equal;
        } else if (gf && wf) {
            ++r.both_finite;
            if (r.first_bad == (size_t) -1) r.first_bad = i;
        } else if (gf != wf) {
            ++r.one_finite;
            if (r.first_bad == (size_t) -1) r.first_bad = i;
        } else {
            ++r.nan_both;
        }
    }
    return r;
}

static void report(const char * label, const classify_result & r) {
    printf("[MULMAT %s] %s: total=%zu bit_equal=%zu both_finite=%zu one_finite=%zu nan_both=%zu "
           "nan_got=%zu nan_want=%zu\n",
           label, r.pass() ? "PASS(0/0)" : "FAIL", r.total, r.bit_equal, r.both_finite, r.one_finite,
           r.nan_both, r.nan_got, r.nan_want);
    if (r.first_bad != (size_t) -1) {
        printf("[MULMAT %s]   first bad idx %zu\n", label, r.first_bad);
    }
}

// Run one axis. (n, k, n_tok) match the claim's own (w->ne[1], w->ne[0], x->ne[1]).
static void run_axis(const char * label, uint32_t n, uint32_t k, uint32_t n_tok) {
    // The device ctor (and its scal_init under GGML_GAUDI_SCAL_OPERANDS) runs on
    // the first registry touch inside this call, so the caller's env is in force.
    printf("[MULMAT %s] axis n=%u k=%u n_tok=%u  (MME_MUL_MAT=%s SCAL_OPERANDS=%s)\n", label, n, k, n_tok,
           getenv("GGML_GAUDI_MME_MUL_MAT") ? getenv("GGML_GAUDI_MME_MUL_MAT") : "(unset)",
           getenv("GGML_GAUDI_SCAL_OPERANDS") ? getenv("GGML_GAUDI_SCAL_OPERANDS") : "(unset)");

    ASSERT_NE(getenv("GGML_GAUDI_MME_MUL_MAT"), nullptr)
        << "set GGML_GAUDI_MME_MUL_MAT=1 or the seam is a no-op and this tests the TPC path";

    // (1) a real gaudi backend context — carries the HLTHUNK launcher, the
    //     device fd, the dispatch state + arena, and (with SCAL_OPERANDS) scal.
    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    ASSERT_NE(backend, nullptr) << "no gaudi device 0 (card-only; the stub has no real launcher)";
    ggml_backend_dev_t          dev  = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t  buft = ggml_backend_dev_buffer_type(dev);
    ASSERT_NE(buft, nullptr);

    // (2) the synthetic graph: w {k,n} F16 (the weight, src[0]), x {k,n_tok} F32
    //     (the activation, src[1]) -> dst {n,n_tok} F32. contiguous, all three.
    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 8 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);
    ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, n);
    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n_tok);
    ggml_tensor * dst = ggml_mul_mat(ctx, w, x);  // src[0]=w, src[1]=x
    ggml_set_name(dst, label);
    ASSERT_EQ(dst->type, GGML_TYPE_F32);
    ASSERT_TRUE(ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(dst));

    // (3) allocate the tensors on the device buffer type.
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ASSERT_NE(buf, nullptr) << "device tensor allocation failed (h738 allocator gate?)";

    const size_t a_elems = (size_t) k * n_tok;  // activation
    const size_t b_elems = (size_t) k * n;      // weight
    const size_t c_elems = (size_t) n * n_tok;  // output

    // (4) operands: sparse small integers (exact in fp16, reduction-order
    //     independent) + a NaN column at token 0 to exercise NaN->NaN.
    const uint32_t MOD = 16;
    std::vector<float>    x32(a_elems);
    std::vector<uint16_t> w16(b_elems);
    for (uint32_t t = 0; t < n_tok; ++t) {
        for (uint32_t kk = 0; kk < k; ++kk) {
            const size_t idx = (size_t) kk + (size_t) t * k;
            if (t == 0) {
                x32[idx] = (kk == 0) ? NAN : 0.0f;  // one NaN poisons token 0's outputs
            } else {
                x32[idx] = ((kk + t) % MOD == 0) ? 1.0f : 0.0f;
            }
        }
    }
    for (uint32_t o = 0; o < n; ++o) {
        for (uint32_t kk = 0; kk < k; ++kk) {
            w16[(size_t) kk + (size_t) o * k] = ((kk + o) % MOD == 0) ? ggml_fp32_to_fp16(1.0f) : ggml_fp32_to_fp16(0.0f);
        }
    }
    ggml_backend_tensor_set(w, w16.data(), 0, b_elems * sizeof(uint16_t));
    ggml_backend_tensor_set(x, x32.data(), 0, a_elems * sizeof(float));

    // (5) drive the graph on the backend directly — bypasses supports_op.
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);  // sets GGML_TENSOR_FLAG_COMPUTE on the node
    const enum ggml_status st = ggml_backend_graph_compute(backend, gf);
    ASSERT_EQ(st, GGML_STATUS_SUCCESS) << "graph_compute failed (claim returned false -> TPC fallback? see stderr)";

    // (6) read dst back.
    std::vector<float> got(c_elems);
    ggml_backend_tensor_get(dst, got.data(), 0, c_elems * sizeof(float));

    // (7) CPU reference: reproduce the device pipeline (cast x->f16, f32
    //     accumulate over k, round to f16, widen). For the exact-integer finite
    //     operands f16(acc)==acc, so this equals the true value; for token 0 the
    //     NaN propagates. ref_f32 is the same accumulate without the f16 round,
    //     used only for the NMSE context line.
    std::vector<float>    x16f(a_elems);
    std::vector<uint16_t> x16(a_elems);
    for (size_t i = 0; i < a_elems; ++i) {
        x16[i]  = ggml_fp32_to_fp16(x32[i]);
        x16f[i] = ggml_fp16_to_fp32(x16[i]);
    }
    std::vector<float> w32(b_elems);
    ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(w16.data()), w32.data(), (int64_t) b_elems);

    std::vector<float> ref_pipe(c_elems), ref_f32(c_elems);
    for (uint32_t o = 0; o < n; ++o) {
        const float * wrow = w32.data() + (size_t) o * k;
        float * rp = ref_pipe.data() + o;
        float * rf = ref_f32.data() + o;
        for (uint32_t t = 0; t < n_tok; ++t) {
            const float * xrow = x16f.data() + (size_t) t * k;
            float acc = 0.0f;
            for (uint32_t kk = 0; kk < k; ++kk) {
                acc += wrow[kk] * xrow[kk];
            }
            rp[(size_t) t * n] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(acc));
            rf[(size_t) t * n] = acc;
        }
    }

    // (8) classify + NMSE, then the pre-registered gate.
    const classify_result cp = classify(got.data(), ref_pipe.data(), c_elems);
    const classify_result cf = classify(got.data(), ref_f32.data(), c_elems);
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < c_elems; ++i) {
        if (std::isfinite(got[i]) && std::isfinite(ref_f32[i])) {
            const double d = (double) got[i] - (double) ref_f32[i];
            se += d * d;
            sr += (double) ref_f32[i] * (double) ref_f32[i];
        }
    }
    const double nmse = sr > 0.0 ? se / sr : 0.0;
    printf("[MULMAT %s] NMSE(got,f32ref) = %.3e\n", label, nmse);
    report(label, cp);
    // context: vs the pure-f32 reference (f16 GEMM rounds; finite diffs expected)
    printf("[MULMAT %s] (context vs pure-f32 ref: both_finite=%zu one_finite=%zu nan_both=%zu)\n", label,
           cf.both_finite, cf.one_finite, cf.nan_both);
    if (cp.first_bad != (size_t) -1) {
        const uint32_t gb = reinterpret_cast<const uint32_t *>(got.data())[cp.first_bad];
        const uint32_t wb = reinterpret_cast<const uint32_t *>(ref_pipe.data())[cp.first_bad];
        printf("[MULMAT %s]   first bad: got 0x%08x (finite=%d) want 0x%08x (finite=%d)\n", label, gb,
               (int) finite_f32(gb), wb, (int) finite_f32(wb));
    }
    if (!cp.pass() && cp.nan_both > 0 && cp.both_finite == 0 && cp.one_finite == 0) {
        printf("[MULMAT %s] residual is NaN-payload-only (finite-exact + NaN->NaN)\n", label);
    }
    printf("[MULMAT %s] confirm the SHIPPED claim ran: grep stderr for 'mme-mulmat seam ENGAGED'\n", label);

    // teardown: device buffer, host ctx, backend context.
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);

    EXPECT_TRUE(cp.pass()) << label << ": shipped seam C is NOT finite-exact (see counts above)";
}

}  // namespace

// N axis: 512 x 17408 x 5120  (n_tok=512, n=17408, k=5120)
TEST(GaudiMulMatShipped, AxisN_512x17408x5120) { run_axis("AXIS_N", 17408, 5120, 512); }

// K axis: 512 x 5120 x 17408  (n_tok=512, n=5120, k=17408)
TEST(GaudiMulMatShipped, AxisK_512x5120x17408) { run_axis("AXIS_K", 5120, 17408, 512); }
