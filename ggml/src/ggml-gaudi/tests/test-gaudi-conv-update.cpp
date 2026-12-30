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

// test-gaudi-conv-update.cpp — h1479 L3 card cell for GGML_GAUDI_CONV_UPDATE
// (the decode conv-update claim: the conv-state CONCAT and conv-state store
// CPY are claimed on the device and run their normal bodies; the SSM_CONV is
// dispatched as kernels/ssm_conv_update_f32_gaudi2.c, derived from GaudiRT's
// causal_conv1d_update).
//
// Checks on the card:
//   1. KnobGateAndForms: with the knob unset / "" / "0" the decode conv-state
//      CONCAT, its SSM_CONV and its store CPY are refused; with "1" all three
//      are claimed on the 27B decode shape (ch 10240, d_conv 4, state 3, one
//      sequence). Prefill forms (token row ne0 > 1), a {3, ch} tap count and
//      the loader's 512-token SSM_CONV placement probe stay refused. The
//      narrow CLAIM_CONCAT_DECODE knob is unchanged.
//   2. ExactAndTokens: the real graph (concat -> cpy -> ssm_conv, expanded in
//      that order) runs on the card for 3 sequential tokens on a persistent
//      device-resident conv-state cache row; every out element is compared to
//      the host reference within the shipped conv body's tolerance
//      (1e-6*|want| + 1e-5), the state shift is bit-exact, and a per-token
//      dump line prints max|d| / NMSE / state mismatch count.
//   3. Kernel-load proof: the loader names ggml_ssm_conv_update_f32, and the
//      graph's own ggml_concat_f32 and the conv-state store body also ran
//      (nothing is elided — h1479 D1 fix); ggml_ssm_conv_f32 is not loaded.
//
// Without a card the test GTEST_SKIPs.
//
// Card invocation:
//   env LD_LIBRARY_PATH=/mnt/build_gaudi GGML_GAUDI_LAUNCH=hlthunk \
//       GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
//       GGML_GAUDI_REQUIRE_DEVICE=1 ./test-gaudi-conv-update

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-gaudi.h"

#include "knob_env.h"
#include <cstdlib>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int64_t kChannels = 10240;  // 27B: ssm_d_inner 6144 + 2*16*128
constexpr int     kTokens   = 3;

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
    env_writer::unsetenv("GGML_GAUDI_CONV_UPDATE");
    env_writer::unsetenv("GGML_GAUDI_CLAIM_SSM_CONV");
    env_writer::unsetenv("GGML_GAUDI_CLAIM_CONCAT_DECODE");
    env_writer::unsetenv("GGML_GAUDI_CLAIM_CONCAT");
    env_writer::unsetenv("GGML_GAUDI_CLAIM_EXTRA");
    env_writer::unsetenv("GGML_GAUDI_CONCAT_DECODE");
}

float lcg_f32(uint32_t & s) {
    s *= 1664525u;
    s += 1013904223u;
    return ((float) ((int) ((s >> 8) % 2001) - 1000) * 0.001f);  // [-1, 1]
}

// out[c] = sum_k window[k][c] * w[k][c]; advances the state [h1, h2, x]
void host_step(int64_t ch, std::vector<float> & state, const std::vector<float> & w,
               const std::vector<float> & x, std::vector<double> & want) {
    want.assign((size_t) ch, 0.0);
    for (int64_t c = 0; c < ch; c++) {
        const double taps[4] = {
            (double) state[3 * c + 0], (double) state[3 * c + 1],
            (double) state[3 * c + 2], (double) x[c],
        };
        double sum = 0.0;
        for (int k = 0; k < 4; k++) {
            sum += taps[k] * (double) w[4 * c + k];
        }
        want[c] = sum;
    }
    for (int64_t c = 0; c < ch; c++) {
        const float h1 = state[3 * c + 1];
        const float h2 = state[3 * c + 2];
        state[3 * c + 0] = h1;
        state[3 * c + 1] = h2;
        state[3 * c + 2] = x[c];
    }
}

TEST(GaudiConvUpdate, KnobGateAndForms) {
    unset_related_knobs();
    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        unset_related_knobs();
        GTEST_SKIP() << "no gaudi device 0 (card-only test)";
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ASSERT_NE(dev, nullptr);

    ggml_init_params ip = {
        ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    const int64_t ch = 10240;
    ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * ch, 1);
    ggml_tensor * st    = ggml_reshape_3d(ctx, cache, 3, ch, 1);
    ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, 1);
    ggml_tensor * tr    = ggml_transpose(ctx, x);
    ggml_tensor * cat   = ggml_concat(ctx, st, tr, 0);
    ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, ch);
    ggml_tensor * dst   = ggml_ssm_conv(ctx, cat, w);
    ggml_tensor * last  = ggml_view_3d(ctx, cat, 3, ch, 1, cat->nb[1], cat->nb[2], ggml_row_size(cat->type, 1));
    ggml_tensor * cell  = ggml_view_2d(ctx, cache, 3 * ch, 1, cache->nb[1], 0);
    ggml_tensor * cpy   = ggml_cpy(ctx, last, cell);

    // prefill: two tokens along dim0
    ggml_tensor * x2   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, 2);
    ggml_tensor * tr2  = ggml_transpose(ctx, x2);
    ggml_tensor * cat2 = ggml_concat(ctx, st, tr2, 0);
    ggml_tensor * dst2 = ggml_ssm_conv(ctx, cat2, w);
    ggml_tensor * last2 = ggml_view_3d(ctx, cat2, 3, ch, 1, cat2->nb[1], cat2->nb[2], ggml_row_size(cat2->type, 2));
    ggml_tensor * cpy2  = ggml_cpy(ctx, last2, cell);

    // wrong tap count
    ggml_tensor * w3   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, ch);
    ggml_tensor * dst3 = ggml_ssm_conv(ctx, cat, w3);

    // the loader's 512-token SSM_CONV placement probe (leaf conv_x, 3 seqs)
    ggml_tensor * probe_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3 + 512, ch, 3);
    ggml_tensor * probe_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, ch);
    ggml_tensor * probe   = ggml_ssm_conv(ctx, probe_x, probe_w);

    // knob unset / "" / "0": nothing claimed
    env_writer::unsetenv("GGML_GAUDI_CONV_UPDATE");
    const char * off_vals[] = { nullptr, "", "0" };
    for (const char * v : off_vals) {
        if (v == nullptr) {
            env_writer::unsetenv("GGML_GAUDI_CONV_UPDATE");
        } else {
            env_writer::setenv("GGML_GAUDI_CONV_UPDATE", v, 1);
        }
        EXPECT_FALSE(ggml_backend_dev_supports_op(dev, cat)) << "concat, knob " << (v ? v : "unset");
        EXPECT_FALSE(ggml_backend_dev_supports_op(dev, dst)) << "ssm_conv, knob " << (v ? v : "unset");
        EXPECT_FALSE(ggml_backend_dev_supports_op(dev, cpy)) << "cpy, knob " << (v ? v : "unset");
    }

    // knob "1": the decode triple is claimed; everything else stays CPU
    env_writer::setenv("GGML_GAUDI_CONV_UPDATE", "1", 1);
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, cat)) << "decode conv-state concat";
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, dst)) << "decode conv ssm_conv";
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, cpy)) << "decode conv-state store cpy";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, cat2)) << "prefill concat refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, dst2)) << "prefill ssm_conv refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, cpy2)) << "prefill cpy refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, dst3)) << "d_conv 3 refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, probe)) << "loader placement probe stays CPU";

    // the knob does not move the narrow CONCAT claim or the broad knob
    unset_related_knobs();
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, cat));
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, dst));
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, cpy));

    ggml_free(ctx);
    ggml_backend_free(backend);
}

TEST(GaudiConvUpdate, ExactAndTokens) {
    unset_related_knobs();
    env_writer::setenv("GGML_GAUDI_CONV_UPDATE", "1", 1);
    g_log_lines.clear();
    ggml_log_set(capture_log, nullptr);

    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        unset_related_knobs();
        GTEST_SKIP() << "no gaudi device 0 (card-only test)";
    }
    ggml_backend_dev_t         dev  = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = dev != nullptr ? ggml_backend_dev_buffer_type(dev) : nullptr;
    ASSERT_NE(buft, nullptr) << "no device buffer type";

    ggml_init_params ip = {
        ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    const int64_t ch = kChannels;
    ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * ch, 1);
    ggml_tensor * st    = ggml_reshape_3d(ctx, cache, 3, ch, 1);
    ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, 1);
    ggml_tensor * tr    = ggml_transpose(ctx, x);
    ggml_tensor * cat   = ggml_concat(ctx, st, tr, 0);
    ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, ch);
    ggml_tensor * out   = ggml_ssm_conv(ctx, cat, w);
    ggml_tensor * last  = ggml_view_3d(ctx, cat, 3, ch, 1, cat->nb[1], cat->nb[2], ggml_row_size(cat->type, 1));
    ggml_tensor * cell  = ggml_view_2d(ctx, cache, 3 * ch, 1, cache->nb[1], 0);
    ggml_tensor * cpy   = ggml_cpy(ctx, last, cell);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ASSERT_NE(buf, nullptr);

    uint32_t           seed = 0x1479C0DEu;
    std::vector<float> w_h(4 * ch);
    std::vector<float> st_h(3 * ch);
    for (size_t i = 0; i < w_h.size(); i++) {
        w_h[i] = 0.8f * lcg_f32(seed);
    }
    for (size_t i = 0; i < st_h.size(); i++) {
        st_h[i] = 1.5f * lcg_f32(seed);
    }
    ggml_backend_tensor_set(w, w_h.data(), 0, w_h.size() * sizeof(float));
    ggml_backend_tensor_set(cache, st_h.data(), 0, st_h.size() * sizeof(float));

    // graph order as the delta tower builds it: concat -> state store cpy -> conv
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, cpy);
    ggml_build_forward_expand(gf, out);

    std::vector<float> st_ref = st_h;
    for (int t = 0; t < kTokens; t++) {
        std::vector<float> x_h(ch);
        for (int64_t c = 0; c < ch; c++) {
            x_h[c] = 2.0f * lcg_f32(seed);
        }
        ggml_backend_tensor_set(x, x_h.data(), 0, x_h.size() * sizeof(float));

        ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS) << "token " << t;
        ggml_backend_synchronize(backend);

        std::vector<float> out_h(ch);
        std::vector<float> st_got(3 * ch);
        ggml_backend_tensor_get(out, out_h.data(), 0, out_h.size() * sizeof(float));
        ggml_backend_tensor_get(cache, st_got.data(), 0, st_got.size() * sizeof(float));

        std::vector<double> want;
        host_step(ch, st_ref, w_h, x_h, want);

        double max_abs = 0.0, sum_d2 = 0.0, sum_w2 = 0.0;
        size_t bad = 0, st_bad = 0, sentinel = 0;
        for (int64_t c = 0; c < ch; c++) {
            const double d = (double) out_h[c] - want[c];
            max_abs = std::max(max_abs, std::fabs(d));
            sum_d2 += d * d;
            sum_w2 += want[c] * want[c];
            if (out_h[c] == -777.0f) {
                sentinel++;
            }
            if (std::fabs(d) > 1e-6 * std::fabs(want[c]) + 1e-5) {
                bad++;
            }
        }
        for (int64_t c = 0; c < ch; c++) {
            for (int k = 0; k < 3; k++) {
                if (std::memcmp(&st_got[3 * c + k], &st_ref[3 * c + k], sizeof(float)) != 0) {
                    st_bad++;
                }
            }
        }
        const double nmse = sum_w2 > 0.0 ? sum_d2 / sum_w2 : 0.0;
        printf("[H1479 CONV UPDATE DUMP] ch=%lld token=%d max_abs=%.3e nmse=%.3e "
               "out_bad=%zu state_bad=%zu unwritten=%zu\n",
               (long long) ch, t, max_abs, nmse, bad, st_bad, sentinel);
        fflush(stdout);
        if (t == 0 && getenv("GGML_GAUDI_CONV_UPDATE_DUMP") != nullptr) {
            // h1479 L3 diagnosis dump (env-gated, test-side only): the first
            // channels of out vs want, the state slots vs ref, the window
            // the graph built (cat) and the weights.
            std::vector<float> cat_h(4 * ch);
            ggml_backend_tensor_get(cat, cat_h.data(), 0, cat_h.size() * sizeof(float));
            printf("[H1479 DUMP OUT] c=0..31 got:");
            for (int c = 0; c < 32; c++) {
                printf(" %.4f", out_h[c]);
            }
            printf("\n[H1479 DUMP OUT] c=0..31 want:");
            for (int c = 0; c < 32; c++) {
                printf(" %.4f", (float) want[c]);
            }
            printf("\n[H1479 DUMP STATE] c=0..7 got/ref:");
            for (int c = 0; c < 8; c++) {
                printf(" [%.4f,%.4f,%.4f]/[%.4f,%.4f,%.4f]", st_got[3 * c], st_got[3 * c + 1], st_got[3 * c + 2],
                       st_ref[3 * c], st_ref[3 * c + 1], st_ref[3 * c + 2]);
            }
            printf("\n[H1479 DUMP CAT] window[0..31]:");
            for (int i = 0; i < 32; i++) {
                printf(" %.4f", cat_h[i]);
            }
            printf("\n[H1479 DUMP W] w[0..15]:");
            for (int i = 0; i < 16; i++) {
                printf(" %.4f", w_h[i]);
            }
            printf("\n");
            fflush(stdout);
        }
        EXPECT_EQ(sentinel, 0u) << "token " << t;
        EXPECT_EQ(bad, 0u) << "token " << t << " out max_abs " << max_abs;
        EXPECT_EQ(st_bad, 0u) << "token " << t << " state shift must be bit-exact";
    }

    // kernel-load proof: the update body ran, AND the graph's own CONCAT and
    // state-store bodies ran too (nothing is elided — h1479 D1 fix); only the
    // old SSM_CONV body is absent.
    const std::string * load_line = find_kernel_load("ggml_ssm_conv_update_f32");
    ASSERT_NE(load_line, nullptr) << "no kernel-load line for ggml_ssm_conv_update_f32";
    printf("[H1479 CONV UPDATE LOAD] kernel=ggml_ssm_conv_update_f32 line=%s", load_line->c_str());
    if (load_line->empty() || load_line->back() != '\n') {
        printf("\n");
    }
    fflush(stdout);
    EXPECT_NE(find_kernel_load("ggml_concat_f32"), nullptr)
        << "the conv-state CONCAT must run its normal body (not folded)";
    EXPECT_NE(find_kernel_load("ggml_copy_packed_f32_sqz0probe"), nullptr)
        << "the conv-state store CPY must run its normal body (not folded)";
    EXPECT_EQ(find_kernel_load("ggml_ssm_conv_f32"), nullptr) << "the old conv body was loaded";

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    unset_related_knobs();
}

}  // namespace
