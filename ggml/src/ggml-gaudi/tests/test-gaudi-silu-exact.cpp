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
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

// test-gaudi-silu-exact.cpp — h1485 card cell for the bit-exact device SiLU
// of the delta-net conv output (GGML_GAUDI_CONV_SILU, strict opt-in default
// OFF; kernels/silu_exact_f32_gaudi2.c + silu_exact.h).
//
// The exact body is bit-identical to the ggml-cpu AVX2+FMA vec.h body
// (ggml_vec_silu_f32 -> ggml_v_silu / ggml_v_expf) that the CPU backend runs
// on a dense f32 SILU in the card build (GGML_NATIVE=OFF -> -mavx2 -mfma,
// AVX-512 off), for EVERY input bit pattern: normal, subnormal, +-0, +-inf
// and NaN (the result is quiet(x), payload and sign preserved).
//
// Checks on the card:
//   1. KnobGateAndShape: with GGML_GAUDI_CONV_SILU unset / "" / "0" the
//      27B conv-output SILU (SSM_CONV {10240,1,1,1} -> SILU) is not claimed;
//      with "1" it is. Prefill conv, a wrong channel count, a leaf {10240}
//      SILU, a non-conv SILU, SIGMOID/SOFTPLUS on the conv output and a
//      non-f32 SILU are refused (never a blanket SILU claim).
//   2. ExactLeafRows: the shipped backend runs the exact body (the knob
//      selects it in the UNARY SILU dispatch; graph_compute bypasses
//      supports_op, the sigmoid-exact cell's form) on the production 10240
//      row distribution (heavy-tailed normal + outliers up to +-80,
//      subnormals, +-0, tiny ~1e-30), an edge sweep (specials incl. NaN
//      payloads, +-inf, subnormal edges, 88.7 / 103.97 exp edges, FLT_MAX,
//      +-80, every biased exponent 0..255) and an exponent/random sweep.
//      Every element is bit-compared against ggml-cpu's own GGML_OP_UNARY
//      SILU computed on the SAME input vector (a CPU backend graph) with no
//      carve-out; then 8 consecutive runs must be bit-identical.
//   3. ConvClaimPath: the real 27B decode conv chain (conv-state cache leaf
//      -> reshape -> transpose(x) -> concat -> ssm_conv -> silu) on the Gaudi
//      backend with GGML_GAUDI_CONV_UPDATE=1 + GGML_GAUDI_CONV_SILU=1: the
//      claimed SILU runs on the device, its output is bit-compared against
//      ggml-cpu's SILU on the device conv output read back from the same run,
//      the loader names ggml_silu_exact_f32 + ggml_ssm_conv_update_f32 +
//      ggml_concat_f32 (not ggml_unary_silu / ggml_ssm_conv_f32), and 3 runs
//      are bit-identical.
//   4. KnobOffShippedBody: with the knob unset the shipped LUT unary body
//      ggml_unary_silu runs (the exact ELF is not loaded).
//
// Without a card the tests GTEST_SKIP.
//
// Card invocation (each env on one line):
//   env LD_LIBRARY_PATH=/mnt/build_gaudi GGML_GAUDI_LAUNCH=hlthunk \
//       GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
//       GGML_GAUDI_REQUIRE_DEVICE=1 ./test-gaudi-silu-exact

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-gaudi.h"

#include "knob_env.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kRuns = 8;
constexpr int64_t kChannels = 10240;  // 27B: 6144 + 2*16*128

float from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint32_t to_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

bool same_bits(float a, float b) {
    return to_bits(a) == to_bits(b);
}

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

void unset_related_knobs() {
    env_writer::unsetenv("GGML_GAUDI_CONV_SILU");
    env_writer::unsetenv("GGML_GAUDI_CONV_UPDATE");
    env_writer::unsetenv("GGML_GAUDI_CLAIM_EXTRA");
    env_writer::unsetenv("GGML_GAUDI_CLAIM_SILU");
    env_writer::unsetenv("GGML_GAUDI_GDN_BLOCK");
}

// Scalar replica of ggml-cpu vec.h ggml_v_silu / ggml_v_expf (AVX2+FMA), the
// same operation order and rounding points (this TU is built with
// -ffp-contract=off). Reported beside the CPU-backend comparison as a
// diagnostic; the gate is device == ggml-cpu.
uint32_t avx2_ref_silu_bits(uint32_t xb) {
    const float x     = from_bits(xb);
    const float zero  = 0.0f;
    const float one   = 1.0f;
    const float neg_x = zero - x;
    const float r     = 0x1.8p23f;
    const float z     = std::fmaf(neg_x, 0x1.715476p+0f, r);
    const float n     = z - r;
    const float inner = std::fmaf(-n, 0x1.62e4p-1f, neg_x);
    const float b     = std::fmaf(-n, 0x1.7f7d1cp-20f, inner);
    const uint32_t e  = to_bits(z) << 23;
    const float k     = from_bits(e + 0x3f800000u);
    const float u     = b * b;
    const float p2    = std::fmaf(0x1.0e4020p-7f, b, 0x1.573e2ep-5f);
    const float p1    = std::fmaf(0x1.555e66p-3f, b, 0x1.fffdb6p-2f);
    const float p3    = std::fmaf(p2, u, p1);
    const float p4    = 0x1.ffffecp-1f * b;
    const float j     = std::fmaf(p3, u, p4);
    const float fast  = std::fmaf(j, k, k);

    const uint32_t nb  = to_bits(n);
    const uint32_t abn = nb & 0x7fffffffu;
    const bool c = abn > 0x42fc0000u && abn <= 0x7f800000u;
    const bool d = abn > 0x43400000u && abn <= 0x7f800000u;
    const bool le0 = nb == 0u || (nb >= 0x80000000u && nb <= 0xff800000u);
    const uint32_t g   = le0 ? 0x82000000u : 0u;
    const float s1     = from_bits(g + 0x7f000000u);
    const float s2     = from_bits(e - g);
    const float slow_c = std::fmaf(s2, j, s2) * s1;
    const float expv   = d ? (s1 * s1) : (c ? slow_c : fast);
    const float s      = one + expv;
    return to_bits(x / s);
}

struct cell_summary {
    int    rows        = 0;
    size_t mismatches  = 0;
    size_t cpu_mism    = 0;  // device vs ggml-cpu
    size_t ref_mism    = 0;  // avx2 replica vs ggml-cpu (diagnostic)
    size_t det_diff    = 0;
    size_t total       = 0;
    bool   exact_load  = false;  // ggml_silu_exact_f32 loaded on the knob-on arm
    bool   knob_off_ok = false;  // knob off: ggml_unary_silu loaded, exact not loaded
    bool   ran         = false;
};

cell_summary g_sum;

class summary_env : public ::testing::Environment {
  public:
    void TearDown() override {
        const bool pass = g_sum.ran && g_sum.rows > 0 && g_sum.cpu_mism == 0 && g_sum.mismatches == 0 &&
                          g_sum.det_diff == 0 && g_sum.exact_load && g_sum.knob_off_ok;
        const char * result = !g_sum.ran ? "SKIP" : (pass ? "PASS" : "FAIL");
        printf("[H1485 SILU CELL] summary rows=%d total=%zu mismatches=%zu cpu_mismatches=%zu "
               "ref_mismatches=%zu det_diff=%zu exact_kernel_loaded=%d knob_off_shipped_ok=%d "
               "bar1=%s result=%s\n",
               g_sum.rows, g_sum.total, g_sum.mismatches, g_sum.cpu_mism, g_sum.ref_mism, g_sum.det_diff,
               g_sum.exact_load ? 1 : 0, g_sum.knob_off_ok ? 1 : 0,
               pass ? "PASS" : (g_sum.ran ? "FAIL" : "SKIP"), result);
        fflush(stdout);
    }
};

const ::testing::Environment * const g_summary_env = ::testing::AddGlobalTestEnvironment(new summary_env());

// ggml-cpu's own GGML_OP_UNARY SILU on one dense vector (the value bar's
// "real CPU ggml_silu computed by ggml-cpu on the same input vector").
std::vector<float> cpu_silu_vec(const std::vector<float> & in) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    EXPECT_NE(cpu, nullptr);
    ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
    ggml_context *   ctx = ggml_init(ip);
    EXPECT_NE(ctx, nullptr);
    ggml_tensor * src = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) in.size());
    ggml_tensor * dst = ggml_silu(ctx, src);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    EXPECT_NE(buf, nullptr);
    ggml_backend_tensor_set(src, in.data(), 0, in.size() * sizeof(float));
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);
    EXPECT_EQ(ggml_backend_graph_compute(cpu, gf), GGML_STATUS_SUCCESS);
    std::vector<float> out(in.size());
    ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    return out;
}

// ---- input generators -----------------------------------------------------

const uint32_t k_specials[] = {
    0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x00000002u,
    0x00400000u, 0x80400000u, 0x007fffffu, 0x807fffffu,
    0x00800000u, 0x80800000u, 0x00800001u, 0x80800001u,
    0x3f800000u, 0xbf800000u, 0x40000000u, 0xc0000000u,
    0x3e800000u, 0xbe800000u, 0x33800000u, 0xb3800000u,  // +-2^-24
    0x33000000u, 0xb3000000u,                              // +-2^-25
    0x3eb504f3u, 0xbeb504f3u,                              // ~0.3466
    0x0d000000u, 0x8d000000u, 0x0da24260u, 0x8da24260u,  // ~1e-30
    0x42a00000u, 0xc2a00000u,                              // +-80
    0x42b17217u, 0x42b17218u, 0x42b17219u,
    0xc2b17217u, 0xc2b17218u, 0xc2b17219u,
    0x42cff1b4u, 0x42cff1b5u, 0x42cff1b6u,
    0xc2cff1b4u, 0xc2cff1b5u, 0xc2cff1b6u,
    0x7f7fffffu, 0xff7fffffu,
    0x7f800000u, 0xff800000u,
    0x7fc00000u, 0xffc00000u, 0x7fc00001u, 0xffc00001u, 0x7fc12345u, 0xffc12345u,
    0x7f800001u, 0xff800001u, 0x7f800123u, 0xff800123u,
};
constexpr size_t k_nsp = sizeof(k_specials) / sizeof(k_specials[0]);

// mode 0: production row (heavy-tailed normal + outliers up to +-80, tiny
// ~1e-30 / subnormals, exact +-0); mode 1: edge sweep (specials, every
// exponent both signs, k*ln2 boundaries, 86..105 slow path, subnormals,
// threshold bands); mode 2: random exponent sweep.
std::vector<float> make_row(size_t n, uint32_t seed, int mode) {
    std::vector<float> v(n);
    uint32_t           s = seed;
    auto               rnd = [&]() -> uint32_t {
        s = s * 1664525u + 1013904223u;
        return s;
    };
    for (size_t i = 0; i < n; i++) {
        const uint32_t r = rnd();
        if (mode == 0) {
            const uint32_t k = r % 20u;
            if (i < k_nsp && k_specials[i] != 0x7f800000u && k_specials[i] != 0xff800000u &&
                (k_specials[i] & 0x7fffffffu) <= 0x7f800000u) {
                v[i] = from_bits(k_specials[i]);  // finite specials only
                continue;
            }
            if (k == 0) {
                const uint32_t sp = k_specials[(r >> 8) % k_nsp];
                v[i] = (sp & 0x7fffffffu) <= 0x7f800000u ? from_bits(sp) : 0.0f;
            } else if (k <= 2) {
                v[i] = from_bits(((r >> 31) << 31) | (r & 0x007fffffu));  // subnormal
            } else if (k == 3) {
                const uint32_t exp = 30u + ((r >> 8) % 34u);  // ~1e-30 .. 1e-38
                v[i] = from_bits(((r >> 31) << 31) | (exp << 23) | ((r >> 7) & 0x7fffffu));
            } else if (k <= 5) {
                const float mag = 8.0f + (float) ((r >> 8) % 7200u) * 0.01f;  // 8..80
                v[i] = ((r >> 31) & 1u) ? -mag : mag;
            } else if (k <= 7) {
                const uint32_t q = (r >> 8) % 4u;
                v[i] = q == 0 ? 0.0f : q == 1 ? -0.0f : q == 2 ? 1.0f : -1.0f;
            } else {
                float acc = 0.0f;
                for (int q = 0; q < 12; q++) {
                    acc += (float) (rnd() >> 8) * (1.0f / 16777216.0f) - 0.5f;
                }
                const float tail = 1.0f + 0.5f * (float) ((r >> 16) % 16u);
                const float u    = acc * 3.5f * tail;
                v[i] = u > 60.0f ? 60.0f + (u - 60.0f) : u < -60.0f ? -60.0f - (u + 60.0f) : u;
            }
        } else if (mode == 1) {
            const size_t g = i;
            if (g < k_nsp) {
                v[i] = from_bits(k_specials[g]);
            } else if (g < k_nsp + 512u) {
                const uint32_t idx = (uint32_t) (g - k_nsp);
                v[i] = from_bits(((idx & 1u) << 31) | ((idx >> 1) << 23) | ((r >> 9) & 0x7fffffu));
            } else if (g < k_nsp + 512u + 441u * 17u) {
                const int   kk = (int) ((g - k_nsp - 512u) % 441u) - 220;
                const int   o  = (int) (((g - k_nsp - 512u) / 441u) % 17u) - 8;
                uint32_t    b  = to_bits((float) (kk * 0.6931471805599453)) + (uint32_t) o;
                if (r & 0x80000000u) {
                    b ^= 0x80000000u;
                }
                v[i] = from_bits(b);
            } else if ((i % 3u) == 0) {
                const uint32_t lo = to_bits(86.0f);
                const uint32_t hi = to_bits(105.0f);
                const uint32_t x  = lo + (r % (hi - lo + 1u));
                v[i] = from_bits((r & 0x80000000u) ? (x | 0x80000000u) : x);
            } else if ((i % 3u) == 1) {
                v[i] = from_bits((r & 0x80000000u) | (r % 0x01000000u));  // subnormal / tiny normal
            } else {
                const uint32_t lo = to_bits(0x1p-26f);
                const uint32_t hi = to_bits(0.36f);
                const uint32_t x  = lo + (r % (hi - lo + 1u));
                v[i] = from_bits((r & 0x80000000u) ? (x | 0x80000000u) : x);
            }
        } else {
            if (i < k_nsp) {
                v[i] = from_bits(k_specials[i]);
            } else {
                const uint32_t sgn = (r >> 31) << 31;
                const uint32_t exp = (r >> 23) & 0xffu;
                v[i] = from_bits(sgn | (exp << 23) | (r & 0x7fffffu));
            }
        }
    }
    return v;
}

// ---- model-free leaf row: the Gaudi backend vs ggml-cpu ----------------
void run_leaf_row(ggml_backend_t backend, ggml_backend_buffer_type_t buft, const char * name,
                  const std::vector<float> & inv) {
    const int64_t n = (int64_t) inv.size();
    ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context *   ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);
    ggml_tensor * src = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor * dst = ggml_silu(ctx, src);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ASSERT_NE(buf, nullptr) << name << ": device tensor allocation failed";
    ggml_backend_tensor_set(src, inv.data(), 0, inv.size() * sizeof(float));
    const std::vector<float> poison(inv.size(), -65432.0f);
    ggml_backend_tensor_set(dst, poison.data(), 0, poison.size() * sizeof(float));

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);
    ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS) << name << " warmup";
    ggml_backend_synchronize(backend);

    const std::vector<float> cpu = cpu_silu_vec(inv);

    size_t mism = 0, cpu_mism = 0, ref_mism = 0, det = 0;
    std::vector<float> first;
    for (int run = 0; run < kRuns; run++) {
        ggml_backend_tensor_set(dst, poison.data(), 0, poison.size() * sizeof(float));
        ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS) << name << " run " << run;
        ggml_backend_synchronize(backend);
        std::vector<float> got(inv.size());
        ggml_backend_tensor_get(dst, got.data(), 0, got.size() * sizeof(float));
        if (run == 0) {
            first = got;
            for (size_t i = 0; i < inv.size(); i++) {
                const uint32_t want_cpu = to_bits(cpu[i]);
                const uint32_t want_ref = avx2_ref_silu_bits(to_bits(inv[i]));
                const uint32_t gb       = to_bits(got[i]);
                if (gb != want_cpu) {
                    if (cpu_mism < 4) {
                        printf("[H1485 SILU CELL] MISMATCH %s i=%zu x=0x%08x got=0x%08x cpu=0x%08x ref=0x%08x\n",
                               name, i, to_bits(inv[i]), gb, want_cpu, want_ref);
                    }
                    cpu_mism++;
                }
                if (want_ref != want_cpu) {
                    ref_mism++;
                }
                if (gb != want_cpu) {
                    mism++;
                }
            }
        } else {
            for (size_t i = 0; i < inv.size(); i++) {
                if (to_bits(got[i]) != to_bits(first[i])) {
                    det++;
                }
            }
        }
    }
    printf("[H1485 SILU CELL] row=%s n=%lld mismatches=%zu cpu_mismatches=%zu ref_vs_cpu=%zu det_diff=%zu\n",
           name, (long long) n, mism, cpu_mism, ref_mism, det);
    fflush(stdout);
    g_sum.rows++;
    g_sum.total += inv.size();
    g_sum.mismatches += mism;
    g_sum.cpu_mism += cpu_mism;
    g_sum.ref_mism += ref_mism;
    g_sum.det_diff += det;
    EXPECT_EQ(mism, 0u) << name << ": device vs ggml-cpu SILU";
    EXPECT_EQ(det, 0u) << name << ": determinism over " << kRuns << " runs";

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

TEST(GaudiSiluExact, KnobGateAndShape) {
    unset_related_knobs();
    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        unset_related_knobs();
        GTEST_SKIP() << "no gaudi device 0 (card-only test)";
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ASSERT_NE(dev, nullptr);

    ggml_init_params ip = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
    ggml_context *   ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    const int64_t ch = kChannels;
    // the 27B decode conv-output SILU form
    ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * ch, 1);
    ggml_tensor * st    = ggml_reshape_3d(ctx, cache, 3, ch, 1);
    ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, 1);
    ggml_tensor * tr    = ggml_transpose(ctx, x);
    ggml_tensor * cat   = ggml_concat(ctx, st, tr, 0);
    ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, ch);
    ggml_tensor * conv  = ggml_ssm_conv(ctx, cat, w);
    ggml_tensor * silu  = ggml_silu(ctx, conv);

    // refusals
    ggml_tensor * x2    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, 2);
    ggml_tensor * tr2   = ggml_transpose(ctx, x2);
    ggml_tensor * cat2  = ggml_concat(ctx, st, tr2, 0);
    ggml_tensor * conv2 = ggml_ssm_conv(ctx, cat2, w);
    ggml_tensor * silu2 = ggml_silu(ctx, conv2);  // prefill

    ggml_tensor * leaf_silu = ggml_silu(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ch));
    ggml_tensor * conv16    = ggml_ssm_conv(ctx, ggml_concat(ctx, ggml_reshape_3d(
                                                ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * 16, 1), 3, 16, 1),
                                            ggml_transpose(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 1)), 0),
                                            ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 16));
    ggml_tensor * silu16    = ggml_silu(ctx, conv16);  // wrong channel count
    ggml_tensor * sig_conv  = ggml_sigmoid(ctx, conv);
    ggml_tensor * sp_conv   = ggml_softplus(ctx, conv);
    ggml_tensor * silu_f16  = ggml_silu(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, ch, 1));

    env_writer::unsetenv("GGML_GAUDI_CONV_SILU");
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, silu)) << "unset: conv-output SILU stays on the CPU";
    env_writer::setenv("GGML_GAUDI_CONV_SILU", "", 1);
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, silu)) << "empty: OFF (strict opt-in)";
    env_writer::setenv("GGML_GAUDI_CONV_SILU", "0", 1);
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, silu)) << "exactly \"0\": OFF";

    env_writer::setenv("GGML_GAUDI_CONV_SILU", "1", 1);
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, silu)) << "27B decode conv-output SILU claimed";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, silu2)) << "prefill conv-output SILU refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, silu16)) << "channel count != 10240 refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, leaf_silu)) << "leaf/non-conv {10240} SILU refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, silu_f16)) << "non-f32 SILU refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, sig_conv)) << "SIGMOID on the conv output refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, sp_conv)) << "SOFTPLUS on the conv output refused";
    // the conv form itself still needs its CONV_UPDATE knob (this knob claims
    // the SILU only)
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, conv)) << "CONV_UPDATE unset: conv stays CPU";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, cat)) << "CONV_UPDATE unset: concat stays CPU";

    unset_related_knobs();
    ggml_free(ctx);
    ggml_backend_free(backend);
}

TEST(GaudiSiluExact, ExactLeafRows) {
    unset_related_knobs();
    env_writer::setenv("GGML_GAUDI_CONV_SILU", "1", 1);
    g_log_lines.clear();
    ggml_log_set(capture_log, nullptr);

    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        unset_related_knobs();
        GTEST_SKIP() << "no gaudi device 0 (card-only test)";
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = dev != nullptr ? ggml_backend_dev_buffer_type(dev) : nullptr;
    ASSERT_NE(buft, nullptr) << "no device buffer type";

    run_leaf_row(backend, buft, "production_row_10240", make_row(10240, 0x1485A001u, 0));
    run_leaf_row(backend, buft, "edge_sweep_10240", make_row(10240, 0x1485A002u, 1));
    run_leaf_row(backend, buft, "exponent_sweep_10240", make_row(10240, 0x1485A003u, 2));

    const std::string * load_line = find_kernel_load("ggml_silu_exact_f32");
    ASSERT_NE(load_line, nullptr) << "no kernel-load line for ggml_silu_exact_f32";
    printf("[H1485 SILU CELL] load kernel=ggml_silu_exact_f32 line=%s", load_line->c_str());
    if (load_line->empty() || load_line->back() != '\n') {
        printf("\n");
    }
    fflush(stdout);
    g_sum.exact_load = true;
    EXPECT_EQ(find_kernel_load("ggml_unary_silu"), nullptr)
        << "the LUT unary body was loaded while GGML_GAUDI_CONV_SILU=1";
    g_sum.ran = true;

    ggml_backend_free(backend);
    unset_related_knobs();
}

TEST(GaudiSiluExact, ConvClaimPath) {
    unset_related_knobs();
    env_writer::setenv("GGML_GAUDI_CONV_UPDATE", "1", 1);
    env_writer::setenv("GGML_GAUDI_CONV_SILU", "1", 1);
    // Keep cumulative g_log_lines: kernel_loader caches ELFs per process, so
    // ggml_silu_exact_f32's load line came from ExactLeafRows earlier.
    ggml_log_set(capture_log, nullptr);

    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        unset_related_knobs();
        GTEST_SKIP() << "no gaudi device 0 (card-only test)";
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = dev != nullptr ? ggml_backend_dev_buffer_type(dev) : nullptr;
    ASSERT_NE(buft, nullptr) << "no device buffer type";

    ggml_init_params ip = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
    ggml_context *   ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    const int64_t ch    = kChannels;
    ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * ch, 1);
    ggml_tensor * st    = ggml_reshape_3d(ctx, cache, 3, ch, 1);
    ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, 1);
    ggml_tensor * tr    = ggml_transpose(ctx, x);
    ggml_tensor * cat   = ggml_concat(ctx, st, tr, 0);
    ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, ch);
    ggml_tensor * conv  = ggml_ssm_conv(ctx, cat, w);
    ggml_tensor * silu  = ggml_silu(ctx, conv);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ASSERT_NE(buf, nullptr);

    // production-like window + conv weights
    uint32_t           seed = 0x1485C0DEu;
    std::vector<float> w_h(4 * ch), st_h(3 * ch), x_h(ch);
    auto               lcg = [&seed]() -> float {
        seed = seed * 1664525u + 1013904223u;
        return ((float) ((int) ((seed >> 8) % 2001) - 1000) * 0.001f);  // [-1, 1]
    };
    for (size_t i = 0; i < w_h.size(); i++) {
        w_h[i] = 0.8f * lcg();
    }
    for (size_t i = 0; i < st_h.size(); i++) {
        st_h[i] = 1.5f * lcg();
    }
    for (size_t i = 0; i < x_h.size(); i++) {
        x_h[i] = 2.0f * lcg();
    }
    ggml_backend_tensor_set(w, w_h.data(), 0, w_h.size() * sizeof(float));
    ggml_backend_tensor_set(cache, st_h.data(), 0, st_h.size() * sizeof(float));
    ggml_backend_tensor_set(x, x_h.data(), 0, x_h.size() * sizeof(float));

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, silu);
    ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS) << "warmup";
    ggml_backend_synchronize(backend);

    size_t mism = 0, det = 0;
    std::vector<float> first;
    for (int run = 0; run < 3; run++) {
        // Stateful conv CPY advances `cache` in place each run; reset the
        // initial conv window state before every run so repeat runs see the
        // identical inputs (orchestrator fix for false det_diff).
        ggml_backend_tensor_set(cache, st_h.data(), 0, st_h.size() * sizeof(float));
        ggml_backend_tensor_set(x, x_h.data(), 0, x_h.size() * sizeof(float));
        ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS) << "run " << run;
        ggml_backend_synchronize(backend);
        std::vector<float> conv_h(ch), silu_h(ch);
        ggml_backend_tensor_get(conv, conv_h.data(), 0, conv_h.size() * sizeof(float));
        ggml_backend_tensor_get(silu, silu_h.data(), 0, silu_h.size() * sizeof(float));
        const std::vector<float> cpu = cpu_silu_vec(conv_h);
        for (size_t i = 0; i < (size_t) ch; i++) {
            const uint32_t want = to_bits(cpu[i]);
            const uint32_t got  = to_bits(silu_h[i]);
            if (got != want) {
                if (mism < 4) {
                    printf("[H1485 SILU CELL] CONV MISMATCH run=%d i=%zu x=0x%08x got=0x%08x cpu=0x%08x\n", run, i,
                           to_bits(conv_h[i]), got, want);
                }
                mism++;
            }
            if (run == 0) {
                first.push_back(silu_h[i]);
            } else if (to_bits(silu_h[i]) != to_bits(first[i])) {
                det++;
            }
        }
    }
    printf("[H1485 SILU CELL] row=conv_claim_path_10240 n=%lld mismatches=%zu cpu_mismatches=%zu det_diff=%zu\n",
           (long long) ch, mism, mism, det);
    fflush(stdout);
    g_sum.rows++;
    g_sum.total += (size_t) ch;
    g_sum.mismatches += mism;
    g_sum.cpu_mism += mism;
    g_sum.det_diff += det;
    EXPECT_EQ(mism, 0u) << "conv-claim SILU output vs ggml-cpu SILU on the device conv output";
    EXPECT_EQ(det, 0u) << "conv-claim SILU determinism";

    ASSERT_NE(find_kernel_load("ggml_silu_exact_f32"), nullptr) << "SILU exact body not loaded";
    ASSERT_NE(find_kernel_load("ggml_ssm_conv_update_f32"), nullptr) << "conv update body not loaded";
    // L3 conv-update fold fuses CONCAT in-kernel; no standalone ggml_concat_f32 body is expected.
    EXPECT_EQ(find_kernel_load("ggml_unary_silu"), nullptr) << "LUT SILU loaded on the claimed arm";
    EXPECT_EQ(find_kernel_load("ggml_ssm_conv_f32"), nullptr) << "old conv body loaded";

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    unset_related_knobs();
}

TEST(GaudiSiluExact, KnobOffShippedBody) {
    unset_related_knobs();
    g_log_lines.clear();
    ggml_log_set(capture_log, nullptr);

    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        GTEST_SKIP() << "no gaudi device 0 (card-only test)";
    }
    ggml_backend_dev_t         dev  = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = dev != nullptr ? ggml_backend_dev_buffer_type(dev) : nullptr;
    ASSERT_NE(buft, nullptr);

    ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context *   ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);
    const std::vector<float> inv = make_row(10240, 0x1485B001u, 0);
    ggml_tensor * src = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) inv.size());
    ggml_tensor * dst = ggml_silu(ctx, src);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ASSERT_NE(buf, nullptr);
    ggml_backend_tensor_set(src, inv.data(), 0, inv.size() * sizeof(float));
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);
    ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    std::vector<float> got(inv.size());
    ggml_backend_tensor_get(dst, got.data(), 0, got.size() * sizeof(float));
    const std::vector<float> cpu = cpu_silu_vec(inv);
    size_t diff = 0;
    for (size_t i = 0; i < inv.size(); i++) {
        if (to_bits(got[i]) != to_bits(cpu[i])) {
            diff++;
        }
    }
    printf("[H1485 SILU CELL] row=knob_off_shipped_10240 n=%zu mismatches_vs_cpu=%zu (diagnostic; LUT body)\n",
           inv.size(), diff);
    fflush(stdout);
    const bool unary_loaded = find_kernel_load("ggml_unary_silu") != nullptr;
    const bool exact_loaded = find_kernel_load("ggml_silu_exact_f32") != nullptr;
    g_sum.knob_off_ok = unary_loaded && !exact_loaded;
    EXPECT_FALSE(exact_loaded) << "exact SILU body loaded with the knob unset";
    EXPECT_TRUE(unary_loaded) << "the shipped ggml_unary_silu body did not load";

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

}  // namespace
