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
// bf16 arm (h757, TEST-ONLY fixture variant; changes no backend byte).
// GGML_GAUDI_MME_DT=bf16 selects a BF16 weight and a reference that reproduces
// the engine's actual arithmetic there — bf16 in, fp16 C store — rather than
// the driver's fp16 pipeline: A (the f32 activation) is rounded to bf16 and B
// (the weight) is decoded from bf16 before the product, the f32 accumulate is
// the same, and each output is rounded to fp16 (the shipped C store). The
// operand dtype knob is the three-state selector (h1357, gaudi-ops.cpp
// mme_seam_dt / mme_seam_is_bf16): "bf16" pins the bf16 seam, any other
// non-empty value pins fp16, and unset/empty is AUTO, which follows the weight.
// The fixture below builds an F16 weight when the knob is not "bf16", so AUTO
// and the old fp16 default select the same arm here, and the fp16 arm stays
// byte-identical (exact-integer operands, fp16 reference, finite-exact gate).
// The bf16 arm
// uses fractional 0.5*lcg operands (mirroring h749's mme_scal_carrier) so the
// bf16 operand rounding is observable — 0/1 integers are exact in both dtypes
// and would make it a no-op — and it is gated on NMSE <= 1e-05 vs the CPU-bf16
// reference (accuracy bounded by the fp16 C store), not on the finite-exact
// bar; a bf16 PASS is engine-accepts-bf16, not bf16 precision.
//
// Invocation (card, slot 1, model-free). GGML_GAUDI_SCAL_COPY=1 is h756's
// ported staging-completion seam — the claim needs it to retire (h750):
//   GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1 \
//     ./bin/test-gaudi-mulmat-shipped 2> mulmat.err
//   GGML_GAUDI_MME_MUL_MAT=1 GGML_GAUDI_SCAL_OPERANDS=1 GGML_GAUDI_SCAL_COPY=1 GGML_GAUDI_MME_DT=bf16 \
//     ./bin/test-gaudi-mulmat-shipped 2> mulmat.bf16.err
//   then grep the .err for "mme-mulmat seam ENGAGED" to confirm the SHIPPED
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

// Deterministic fractional operands for the bf16 arm. Mirrors h749's
// mme_scal_carrier (0.5 * unit[0,1)): every product/sum stays finite and well
// inside fp16 range while being non-integer, so rounding the operands to bf16
// is observable (unlike 0/1 integers, which are exact in both dtypes).
static float lcg_unit(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return (float) (s >> 8) * (1.0f / 16777216.0f);  // [0, 1)
}

// Run one axis. (n, k, n_tok) match the claim's own (w->ne[1], w->ne[0], x->ne[1]).
static void run_axis(const char * label, uint32_t n, uint32_t k, uint32_t n_tok) {
    // The device ctor (and its scal_init under GGML_GAUDI_SCAL_OPERANDS) runs on
    // the first registry touch inside this call, so the caller's env is in force.
    // h757/h1357: the operand dtype selector. The fixture's F16 weight takes
    // the fp16 seam unless the knob pins "bf16", so this compare matches the
    // backend's AUTO behaviour for these fixtures (mme_seam_is_bf16).
    const char * dt_env  = getenv("GGML_GAUDI_MME_DT");
    const bool   dt_bf16 = dt_env != nullptr && strcmp(dt_env, "bf16") == 0;
    printf("[MULMAT %s] axis n=%u k=%u n_tok=%u  (MME_MUL_MAT=%s SCAL_OPERANDS=%s MME_DT=%s weight=%s)\n",
           label, n, k, n_tok,
           getenv("GGML_GAUDI_MME_MUL_MAT") ? getenv("GGML_GAUDI_MME_MUL_MAT") : "(unset)",
           getenv("GGML_GAUDI_SCAL_OPERANDS") ? getenv("GGML_GAUDI_SCAL_OPERANDS") : "(unset)",
           dt_env ? dt_env : "(unset-fp16)", dt_bf16 ? "BF16" : "F16");

    // h1357: the claim is DEFAULT ON; only the literal "0" opts out.
    const char * mm_env = getenv("GGML_GAUDI_MME_MUL_MAT");
    ASSERT_TRUE(mm_env == nullptr || strcmp(mm_env, "0") != 0)
        << "GGML_GAUDI_MME_MUL_MAT=0 opts out; the seam is then a no-op and this tests the TPC path";

    // (1) a real gaudi backend context — carries the HLTHUNK launcher, the
    //     device fd, the dispatch state + arena, and (with SCAL_OPERANDS) scal.
    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    ASSERT_NE(backend, nullptr) << "no gaudi device 0 (card-only; the stub has no real launcher)";
    ggml_backend_dev_t          dev  = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t  buft = ggml_backend_dev_buffer_type(dev);
    ASSERT_NE(buft, nullptr);

    // (2) the synthetic graph: w {k,n} F16 (or BF16 in the h757 bf16 arm) — the
    //     weight, src[0]; x {k,n_tok} F32 (the activation, src[1]); dst {n,n_tok}
    //     F32. contiguous, all three.
    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 8 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);
    ggml_tensor * w   = ggml_new_tensor_2d(ctx, dt_bf16 ? GGML_TYPE_BF16 : GGML_TYPE_F16, k, n);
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

    // (4) operands. fp16 arm: sparse small integers (exact in fp16,
    //     reduction-order independent) + a NaN column at token 0 (NaN->NaN).
    //     bf16 arm: fractional 0.5*lcg operands (h749) so the bf16 operand
    //     rounding is observable; same NaN column at token 0.
    std::vector<float>    x32(a_elems);
    std::vector<uint16_t> w16(b_elems);
    auto enc_w = [dt_bf16](float v) -> uint16_t {
        return dt_bf16 ? (uint16_t) ggml_fp32_to_bf16(v).bits : (uint16_t) ggml_fp32_to_fp16(v);
    };
    if (!dt_bf16) {
        const uint32_t MOD = 16;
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
    } else {
        uint32_t seed = 0x9E3779B9u;
        for (uint32_t t = 0; t < n_tok; ++t) {
            for (uint32_t kk = 0; kk < k; ++kk) {
                const size_t idx = (size_t) kk + (size_t) t * k;
                x32[idx] = (t == 0) ? ((kk == 0) ? NAN : 0.0f) : 0.5f * lcg_unit(seed);
            }
        }
        for (uint32_t o = 0; o < n; ++o) {
            for (uint32_t kk = 0; kk < k; ++kk) {
                w16[(size_t) kk + (size_t) o * k] = enc_w(0.5f * lcg_unit(seed));
            }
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

    // (7) CPU reference: reproduce the device pipeline — round A (f32) and B
    //     (the weight) to the ARM's dtype, f32 accumulate over k, round to f16
    //     (the C store is fp16 in BOTH seams), widen. fp16 arm: A/B -> f16, so
    //     on exact-integer operands f16(acc)==acc and this equals the true value.
    //     bf16 arm: A/B -> bf16, so this reference IS the engine's bf16-in,
    //     fp16-C-store arithmetic (not the fp16 pipeline). ref_f32 is the same
    //     accumulate WITHOUT the output f16 round — the CPU-bf16/f16 true value;
    //     its residual vs got is the fp16 C store + reduction order.
    auto act_to_f32 = [dt_bf16](float v) -> float {
        return dt_bf16 ? ggml_bf16_to_fp32(ggml_fp32_to_bf16(v))
                       : ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
    };
    std::vector<float> x16f(a_elems);
    for (size_t i = 0; i < a_elems; ++i) {
        x16f[i] = act_to_f32(x32[i]);
    }
    std::vector<float> w32(b_elems);
    if (dt_bf16) {
        for (size_t i = 0; i < b_elems; ++i) {
            w32[i] = ggml_bf16_to_fp32(ggml_bf16_t{ w16[i] });
        }
    } else {
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(w16.data()), w32.data(), (int64_t) b_elems);
    }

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
    if (dt_bf16) {
        // bf16 arm: the finite-exact counts above are CONTEXT only. With
        // fractional operands the engine's reduction order vs this sequential
        // f32 accumulate can differ by an fp16 ULP after the C store; the
        // pre-registered bf16 bar is NMSE <= 1e-05 vs the CPU-bf16 reference.
        printf("[MULMAT %s] bf16 arm: engine-accepts-bf16, accuracy bounded by the fp16 C store; "
               "NMSE bar 1e-05 (finite diffs above are reduction-order ULP, not a defect)\n", label);
    }
    printf("[MULMAT %s] confirm the SHIPPED claim ran: grep stderr for 'mme-mulmat seam ENGAGED'\n", label);

    // teardown: device buffer, host ctx, backend context.
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);

    if (dt_bf16) {
        // h757 item 2 gate: the engine's bf16 arithmetic matches the CPU-bf16
        // reference within the fp16 C store's floor. A pass is
        // engine-accepts-bf16, not bf16 precision.
        EXPECT_LT(nmse, 1e-5) << label << ": bf16 seam NMSE above the 1e-05 pre-registered bar (nmse="
                              << nmse << ")";
    } else {
        EXPECT_TRUE(cp.pass()) << label << ": shipped seam C is NOT finite-exact (see counts above)";
    }
}

// h1364b: the same axis ladder on a Q4_0 weight with the resident f16 copy ON.
// This is the prefill regime (n_tok = 512) the model runs and test-backend-ops
// does not cover (its q4_0 cases top out at n_tok = 32): set_tensor builds the
// copy (TPC blk128 dequant by default -> MME `ab` B sense; GGML_GAUDI_Q4_F16_TPC=0
// -> host builder `abt`), the shipped claim admits w->type == Q4_0, and the
// result is checked against an exact integer reference derived from the
// operands themselves (weights d = 1, nibbles 8/9 -> {0,1}; activations {0,1};
// w(o,kk) = 1 iff (kk+o)%16 == 0, x(t,kk) = 1 iff (kk+t)%16 == 0 -> out(o,t) =
// k/16 when o%16 == t%16 else 0; max k/16 = 1088 is exact in fp16). Any wrong
// B layout/stride/sense shows as a mismatch, and the two senses are compared
// through the same reference in two processes.
static void run_q4_axis(const char * label, uint32_t n, uint32_t k, uint32_t n_tok) {
    const char * dt_env = getenv("GGML_GAUDI_MME_DT");
    ASSERT_TRUE(dt_env == nullptr || dt_env[0] == '\0' || strcmp(dt_env, "bf16") != 0)
        << "the Q4_0 copy is f16; do not set GGML_GAUDI_MME_DT=bf16";
    const char * cp_env = getenv("GGML_GAUDI_Q4_F16_COPY");
    ASSERT_TRUE(cp_env == nullptr || strcmp(cp_env, "0") != 0)
        << "GGML_GAUDI_Q4_F16_COPY=0 disables the resident copy; this tests the copy route";
    printf("[MULMAT %s] Q4_0 axis n=%u k=%u n_tok=%u  (COPY=%s TPC=%s)\n", label, n, k, n_tok,
           cp_env ? cp_env : "(unset)", getenv("GGML_GAUDI_Q4_F16_TPC") ? getenv("GGML_GAUDI_Q4_F16_TPC") : "(unset)");
    ASSERT_TRUE(k % 32 == 0) << "Q4_0 requires k % 32 == 0";

    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    ASSERT_NE(backend, nullptr) << "no gaudi device 0 (card-only; the stub has no real launcher)";
    ggml_backend_dev_t         dev  = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    ASSERT_NE(buft, nullptr);

    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 8 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);
    ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, k, n);
    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n_tok);
    ggml_tensor * dst = ggml_mul_mat(ctx, w, x);
    ggml_set_name(w, "q4_weight");
    ggml_set_name(dst, label);
    ASSERT_EQ(dst->type, GGML_TYPE_F32);
    ASSERT_TRUE(ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(dst));

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ASSERT_NE(buf, nullptr) << "device tensor allocation failed";

    const size_t a_elems = (size_t) k * n_tok;
    const size_t c_elems = (size_t) n * n_tok;
    const size_t nb      = k / 32;
    const size_t w_bytes = (size_t) n * nb * 18;

    // weight: raw q4_0 blocks, d = 1.0, nibble 9 -> +1, nibble 8 -> 0
    std::vector<uint8_t> wraw(w_bytes, 0);
    const uint16_t d_one = (uint16_t) ggml_fp32_to_fp16(1.0f);
    for (uint32_t o = 0; o < n; ++o) {
        for (size_t b = 0; b < nb; ++b) {
            uint8_t * blk = wraw.data() + ((size_t) o * nb + b) * 18;
            memcpy(blk, &d_one, 2);
            for (uint32_t j = 0; j < 16; ++j) {
                const uint32_t e0 = (uint32_t) (b * 32 + j);
                const uint32_t e1 = (uint32_t) (b * 32 + 16 + j);
                const uint8_t  n0 = ((e0 + o) % 16 == 0) ? 9u : 8u;
                const uint8_t  n1 = ((e1 + o) % 16 == 0) ? 9u : 8u;
                blk[2 + j] = (uint8_t) (n0 | (n1 << 4));
            }
        }
    }
    std::vector<float> x32(a_elems, 0.0f);
    for (uint32_t t = 0; t < n_tok; ++t) {
        for (uint32_t kk = 0; kk < k; ++kk) {
            x32[(size_t) t * k + kk] = ((kk + t) % 16 == 0) ? 1.0f : 0.0f;
        }
    }
    ggml_backend_tensor_set(w, wraw.data(), 0, w_bytes);
    ggml_backend_tensor_set(x, x32.data(), 0, a_elems * sizeof(float));

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);
    const enum ggml_status st = ggml_backend_graph_compute(backend, gf);
    ASSERT_EQ(st, GGML_STATUS_SUCCESS) << "graph_compute failed";

    std::vector<float> got(c_elems);
    ggml_backend_tensor_get(dst, got.data(), 0, c_elems * sizeof(float));

    const float hit = (float) (k / 16);
    std::vector<float> ref(c_elems, 0.0f);
    for (uint32_t o = 0; o < n; ++o) {
        for (uint32_t t = 0; t < n_tok; ++t) {
            ref[(size_t) t * n + o] = ((o % 16) == (t % 16)) ? hit : 0.0f;
        }
    }
    const classify_result cr = classify(got.data(), ref.data(), c_elems);
    report(label, cr);
    if (cr.first_bad != (size_t) -1) {
        const size_t idx = cr.first_bad;
        printf("[MULMAT %s]   first bad idx %zu (o=%zu t=%zu): got %.6f want %.6f\n", label, idx, idx % n,
               idx / n, (double) got[idx], (double) ref[idx]);
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);

    EXPECT_TRUE(cr.pass()) << label << ": Q4_0 resident-copy MME output is not exact against the integer reference";
}

// h839 — the multi-op publish fixture. The guard's fp16 seam (f32 activation ->
// the claim's cast -> MME MUL_MAT on an F16 weight) followed, IN THE SAME GRAPH,
// by one plain TPC op: `dst2 = dst + dst` (F32 add of the claim's output to
// itself). The claim appends its activation cast as its own pass (drain_claim_cast
// flushes it mid-graph under GGML_GAUDI_CLAIM_SCOPED_DRAIN=1); the claim's F16->F32
// C widen and this ADD then share the NEXT pass, with the ADD's word wait depending
// on the widen's partition word. The gate is dst2 == 2*dst for every lane: if the
// ADD's word wait is mis-bound (BINDING), the ADD runs before the widen (OUTRUN) or
// the claim never appended a partition (NEVER DISPATCHES), the ADD reads a stale
// dst and the doubling fails; a word that never publishes stalls the graph drain
// (visible as the launcher's stuck-word/copy-qid lines, not as wrong data). The
// MME result itself is the guard's to verify — this case only proves the publish.
static void run_multi_op(const char * label, uint32_t n, uint32_t k, uint32_t n_tok) {
    const char * dt_env = getenv("GGML_GAUDI_MME_DT");
    ASSERT_TRUE(dt_env == nullptr || dt_env[0] == '\0' || strcmp(dt_env, "bf16") != 0)
        << "the multi-op fixture is the fp16 seam; do not set GGML_GAUDI_MME_DT=bf16";
    // h1357: the claim is DEFAULT ON; only the literal "0" opts out.
    const char * mm_env = getenv("GGML_GAUDI_MME_MUL_MAT");
    ASSERT_TRUE(mm_env == nullptr || strcmp(mm_env, "0") != 0)
        << "GGML_GAUDI_MME_MUL_MAT=0 opts out; the seam is then a no-op and this tests the TPC path";
    printf("[MULMAT %s] multi-op fixture n=%u k=%u n_tok=%u (claim MUL_MAT, then a plain TPC ADD)\n",
           label, n, k, n_tok);

    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    ASSERT_NE(backend, nullptr) << "no gaudi device 0 (card-only; the stub has no real launcher)";
    ggml_backend_dev_t         dev  = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    ASSERT_NE(buft, nullptr);

    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 10 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);
    ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, n);
    ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n_tok);
    ggml_tensor * dst  = ggml_mul_mat(ctx, w, x);   // the SHIPPED claim intercepts this
    ggml_tensor * dst2 = ggml_add(ctx, dst, dst);   // the plain TPC op AFTER the claim
    ggml_set_name(dst, "claim_mm");
    ggml_set_name(dst2, "after_add");
    ASSERT_EQ(dst->type, GGML_TYPE_F32);
    ASSERT_EQ(dst2->type, GGML_TYPE_F32);
    ASSERT_TRUE(ggml_is_contiguous(dst) && ggml_is_contiguous(dst2));

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ASSERT_NE(buf, nullptr) << "device tensor allocation failed";

    const size_t a_elems = (size_t) k * n_tok;
    const size_t b_elems = (size_t) k * n;
    const size_t c_elems = (size_t) n * n_tok;

    // fp16-arm operands, identical to run_axis: sparse small integers (exact in
    // fp16, reduction-order independent) plus one NaN column at token 0.
    std::vector<float>    x32(a_elems);
    std::vector<uint16_t> w16(b_elems);
    const uint32_t MOD = 16;
    for (uint32_t t = 0; t < n_tok; ++t) {
        for (uint32_t kk = 0; kk < k; ++kk) {
            const size_t idx = (size_t) kk + (size_t) t * k;
            x32[idx] = (t == 0) ? ((kk == 0) ? NAN : 0.0f)
                                : (((kk + t) % MOD == 0) ? 1.0f : 0.0f);
        }
    }
    for (uint32_t o = 0; o < n; ++o) {
        for (uint32_t kk = 0; kk < k; ++kk) {
            w16[(size_t) kk + (size_t) o * k] =
                ((kk + o) % MOD == 0) ? ggml_fp32_to_fp16(1.0f) : ggml_fp32_to_fp16(0.0f);
        }
    }
    ggml_backend_tensor_set(w, w16.data(), 0, b_elems * sizeof(uint16_t));
    ggml_backend_tensor_set(x, x32.data(), 0, a_elems * sizeof(float));

    // two-node graph: MUL_MAT (the claim) then ADD (the following TPC op).
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst2);
    ASSERT_EQ(ggml_graph_n_nodes(gf), 2) << "expected the 2-op graph (MUL_MAT, ADD)";
    const enum ggml_status st = ggml_backend_graph_compute(backend, gf);
    ASSERT_EQ(st, GGML_STATUS_SUCCESS) << "graph_compute failed (claim returned false -> TPC fallback? see stderr)";
    // explicit drain: graph_compute closes the last pass without retiring it
    // (end_graph/S20), so this is where the pass-completion wait lands. A word
    // that never reached its target stalls HERE and is logged by the launcher.
    ggml_backend_synchronize(backend);

    std::vector<float> got_dst(c_elems), got_dst2(c_elems);
    ggml_backend_tensor_get(dst,  got_dst.data(),  0, c_elems * sizeof(float));
    ggml_backend_tensor_get(dst2, got_dst2.data(), 0, c_elems * sizeof(float));

    std::vector<float> want2(c_elems);
    size_t nz = 0;
    for (size_t i = 0; i < c_elems; ++i) {
        want2[i] = got_dst[i] + got_dst[i];  // the ADD's exact expectation (f32 doubling)
        if (std::isfinite(got_dst[i]) && got_dst[i] != 0.0f) {
            ++nz;
        }
    }
    const classify_result cd = classify(got_dst2.data(), want2.data(), c_elems);
    printf("[MULMAT %s] multi-op: dst2 vs 2*dst total=%zu bit_equal=%zu both_finite=%zu one_finite=%zu "
           "nan_both=%zu (nonzero finite dst=%zu)\n",
           label, cd.total, cd.bit_equal, cd.both_finite, cd.one_finite, cd.nan_both, nz);
    report(label, cd);
    printf("[MULMAT %s] confirm the SHIPPED claim ran: grep stderr for 'mme-mulmat seam ENGAGED'\n", label);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);

    EXPECT_TRUE(cd.pass()) << label << ": the ADD did not observe the claim's C widen — publish/order defect";
    EXPECT_GT(nz, (size_t) 0) << label << ": the claim's output is all-zero/NaN — it did not compute";
}

// h861 Item 2: the SINGLE-OP variant of run_multi_op — the SAME op-0 MUL_MAT
// (the shipped claim) with the trailing ADD removed, so the claim is the graph's
// last (and only) op. It answers the launch trace's question: with op 0 no
// longer sharing its pass with the ADD, do all its partitions publish (the
// launcher's [gaudi-h667-word] lines, and [h861-sob] when PUBLISH_WITNESS is
// set), or do the same 12 stick? It prints the same per-partition publish words
// (from the launcher) and a PASS(0/0) verdict as the two-op fixture; n/k/n_tok
// are identical. It is its own function per the one-function-per-ELF rule.
static void run_multi_op_noadd(const char * label, uint32_t n, uint32_t k, uint32_t n_tok) {
    const char * dt_env = getenv("GGML_GAUDI_MME_DT");
    ASSERT_TRUE(dt_env == nullptr || dt_env[0] == '\0' || strcmp(dt_env, "bf16") != 0)
        << "the multi-op fixture is the fp16 seam; do not set GGML_GAUDI_MME_DT=bf16";
    // h1357: the claim is DEFAULT ON; only the literal "0" opts out.
    const char * mm_env = getenv("GGML_GAUDI_MME_MUL_MAT");
    ASSERT_TRUE(mm_env == nullptr || strcmp(mm_env, "0") != 0)
        << "GGML_GAUDI_MME_MUL_MAT=0 opts out; the seam is then a no-op and this tests the TPC path";
    printf("[MULMAT %s] multi-op fixture n=%u k=%u n_tok=%u (claim MUL_MAT only, NO trailing ADD)\n",
           label, n, k, n_tok);

    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    ASSERT_NE(backend, nullptr) << "no gaudi device 0 (card-only; the stub has no real launcher)";
    ggml_backend_dev_t         dev  = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    ASSERT_NE(buft, nullptr);

    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 10 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);
    ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, n);
    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n_tok);
    ggml_tensor * dst = ggml_mul_mat(ctx, w, x);   // the SHIPPED claim intercepts this
    ggml_set_name(dst, "claim_mm");
    ASSERT_EQ(dst->type, GGML_TYPE_F32);
    ASSERT_TRUE(ggml_is_contiguous(dst));

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ASSERT_NE(buf, nullptr) << "device tensor allocation failed";

    const size_t a_elems = (size_t) k * n_tok;
    const size_t b_elems = (size_t) k * n;
    const size_t c_elems = (size_t) n * n_tok;

    // fp16-arm operands, identical to run_multi_op / run_axis (sparse small
    // integers, exact in fp16, plus one NaN column at token 0), so the CPU
    // reference below is finite-exact and the verdict is a real check.
    std::vector<float>    x32(a_elems);
    std::vector<uint16_t> w16(b_elems);
    const uint32_t MOD = 16;
    for (uint32_t t = 0; t < n_tok; ++t) {
        for (uint32_t kk = 0; kk < k; ++kk) {
            const size_t idx = (size_t) kk + (size_t) t * k;
            x32[idx] = (t == 0) ? ((kk == 0) ? NAN : 0.0f)
                                : (((kk + t) % MOD == 0) ? 1.0f : 0.0f);
        }
    }
    for (uint32_t o = 0; o < n; ++o) {
        for (uint32_t kk = 0; kk < k; ++kk) {
            w16[(size_t) kk + (size_t) o * k] =
                ((kk + o) % MOD == 0) ? ggml_fp32_to_fp16(1.0f) : ggml_fp32_to_fp16(0.0f);
        }
    }
    ggml_backend_tensor_set(w, w16.data(), 0, b_elems * sizeof(uint16_t));
    ggml_backend_tensor_set(x, x32.data(), 0, a_elems * sizeof(float));

    // single-node graph: the MUL_MAT (the claim) is the pass's last op.
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);
    ASSERT_EQ(ggml_graph_n_nodes(gf), 1) << "expected the 1-op graph (MUL_MAT only)";
    const enum ggml_status st = ggml_backend_graph_compute(backend, gf);
    ASSERT_EQ(st, GGML_STATUS_SUCCESS) << "graph_compute failed (claim returned false -> TPC fallback? see stderr)";
    // explicit drain: the pass-completion wait lands HERE; a word that never
    // reached its target stalls here and is logged by the launcher.
    ggml_backend_synchronize(backend);

    std::vector<float> got_dst(c_elems);
    ggml_backend_tensor_get(dst, got_dst.data(), 0, c_elems * sizeof(float));

    // CPU reference: the fp16 pipeline (round A/B to f16, f32 accumulate over k,
    // round to f16 as the C store does, widen) — exactly run_axis's fp16 arm.
    // On these exact-integer operands it is exact, so the claim's output matches
    // it bit-for-bit (NaN token aside) and the PASS(0/0) verdict is meaningful.
    std::vector<float> w32(b_elems);
    ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(w16.data()), w32.data(), (int64_t) b_elems);
    std::vector<float> ref(c_elems);
    for (uint32_t o = 0; o < n; ++o) {
        const float * wrow = w32.data() + (size_t) o * k;
        for (uint32_t t = 0; t < n_tok; ++t) {
            const float * xrow = x32.data() + (size_t) t * k;
            float acc = 0.0f;
            for (uint32_t kk = 0; kk < k; ++kk) {
                acc += wrow[kk] * ggml_fp16_to_fp32(ggml_fp32_to_fp16(xrow[kk]));
            }
            ref[(size_t) t * n + o] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(acc));
        }
    }

    const classify_result cd = classify(got_dst.data(), ref.data(), c_elems);
    size_t nz = 0;
    for (size_t i = 0; i < c_elems; ++i) {
        if (std::isfinite(got_dst[i]) && got_dst[i] != 0.0f) {
            ++nz;
        }
    }
    printf("[MULMAT %s] no-add: dst vs f16-pipeline ref total=%zu bit_equal=%zu both_finite=%zu "
           "one_finite=%zu nan_both=%zu (nonzero finite dst=%zu)\n",
           label, cd.total, cd.bit_equal, cd.both_finite, cd.one_finite, cd.nan_both, nz);
    report(label, cd);
    printf("[MULMAT %s] confirm the SHIPPED claim ran: grep stderr for 'mme-mulmat seam ENGAGED'\n", label);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);

    EXPECT_TRUE(cd.pass()) << label << ": the claim output does not match the f16 pipeline reference";
    EXPECT_GT(nz, (size_t) 0) << label << ": the claim's output is all-zero/NaN — it did not compute";
}

}  // namespace

// N axis: 512 x 17408 x 5120  (n_tok=512, n=17408, k=5120)
TEST(GaudiMulMatShipped, AxisN_512x17408x5120) { run_axis("AXIS_N", 17408, 5120, 512); }

// K axis: 512 x 5120 x 17408  (n_tok=512, n=5120, k=17408)
TEST(GaudiMulMatShipped, AxisK_512x5120x17408) { run_axis("AXIS_K", 5120, 17408, 512); }

// h1364b: Q4_0 weight, resident f16 copy, prefill n_tok=512 — the same two
// model axes through the copy route (default TPC `ab` vs TPC=0 host `abt`).
TEST(GaudiMulMatShipped, Q4_AxisN_512x17408x5120) { run_q4_axis("Q4_AXIS_N", 17408, 5120, 512); }
TEST(GaudiMulMatShipped, Q4_AxisK_512x5120x17408) { run_q4_axis("Q4_AXIS_K", 5120, 17408, 512); }

// h839: the multi-op publish fixture — the claim followed by a plain TPC op, in
// the same graph, at the known-good MME carrier shape {m=512, n=5120, k=5120}.
TEST(GaudiMulMatShipped, MultiOp_Publish_F16_512x5120x5120) { run_multi_op("MULTIOP", 5120, 5120, 512); }

// h861 Item 2: the same claim with the trailing ADD removed (a single-op graph),
// so op 0 is the pass's last op. Does every partition publish, or do the same 12
// stick? Same n/k/n_tok, its own TEST and body.
TEST(GaudiMulMatShipped, MultiOp_Publish_F16_512x5120x5120_NoAdd) {
    run_multi_op_noadd("MULTIOP_NOADD", 5120, 5120, 512);
}

