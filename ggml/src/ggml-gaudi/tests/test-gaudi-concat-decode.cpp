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

// test-gaudi-concat-decode.cpp — h1443: the narrow, decode-only CONCAT claim
// (GGML_GAUDI_CLAIM_CONCAT_DECODE) on the card.
//
// Model forms (src/models/qwen4exp.cpp; census row 6):
//   (A) conv-state / PLE prepend — build_conv_state_at:1729 / :1812:
//       ggml_concat(state, ggml_transpose(x), 0) with a dense state
//       {3|9, 8192, 1} and the transposed token view {1, 8192, 1}; delta's x
//       is the {8192, 1} view of the packed 12288-wide qkvz row, PLE's is
//       dense {8192, 1}. dst {4|10, 8192, 1}. REFUSED: the card run of
//       2026-12-23 (tree 2e7eaaf407) showed the body writes past the
//       destination here (8181 of 8192 guard elements overwritten) because
//       the transposed source has a non-unit dim0 stride the tensor unit does
//       not walk (h54; gaudi-ops.cpp CONCAT dispatch). Not exercised for
//       compute; no exactness run for this form.
//   (B) indexer packed row — build_qsa_sel:1025:
//       ggml_concat(k_raw, pzero, 0) with both {128, 1} f32 dense; dst {256, 1}.
//       ADMITTED.
//
// Checks:
//   1. KnobGateAndShape: supports_op is default ON (`=0` off) for the indexer
//      packed-row decode form with the knob unset/""/ "1", and FALSE with "0",
//      which also leaves the refused forms off; with "1" it admits the indexer
//      packed-row decode form and refuses both conv-state/PLE shapes (form
//      (A)), the prefill forms, the I32 sel_idx concat, and the SSM_CONV op
//      (the narrow knob must not enable the SSM_CONV claim); the broad
//      GGML_GAUDI_CONCAT_DECODE=1 still claims the conv CONCAT and SSM_CONV as
//      before (behaviour unchanged).
//   2. ExactAndDeterministic: graph_compute at the deployed indexer decode
//      shape (128|128): bitwise exact copy (NaN payloads, -0 and subnormals
//      included), then 8 consecutive runs bit-identical (determinism 8/8).
//   3. Kernel-load proof: the loader's INFO line names ggml_concat_f32 (the
//      shipped copy body) and not ggml_ssm_conv_f32.
//
// Without a card the test GTEST_SKIPs.
//
// Card invocation:
//   env LD_LIBRARY_PATH=/mnt/build_gaudi GGML_GAUDI_LAUNCH=hlthunk \
//       GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels \
//       GGML_GAUDI_REQUIRE_DEVICE=1 ./test-gaudi-concat-decode

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-gaudi.h"

#include "knob_env.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int     kRuns     = 8;
constexpr int64_t kChannels = 8192;
constexpr int64_t kIdxDim   = 128;

float from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

bool same_bits(float a, float b) {
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}

const uint32_t k_specials[] = {
    0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u, 0x40000000u, 0xc0000000u,
    0x7f7fffffu, 0xff7fffffu, 0x00800000u, 0x80800000u, 0x00000001u, 0x80000001u,
    0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00000u, 0x7f800001u, 0xff800001u,
    0x3f000000u, 0xbeaaaaabu,
};

std::vector<float> make_input(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    uint32_t           s  = seed;
    const size_t       ns = sizeof(k_specials) / sizeof(k_specials[0]);
    for (size_t i = 0; i < n; i++) {
        if ((i % 19) == 0) {
            v[i] = from_bits(k_specials[(i / 19 + seed) % ns]);
        } else {
            s = s * 1664525u + 1013904223u;
            const uint32_t r   = s;
            const uint32_t sgn = (r >> 31) << 31;
            const uint32_t exp = (105u + ((r >> 23) % 48u)) << 23;
            v[i]               = from_bits(sgn | exp | (r & 0x7fffffu));
        }
    }
    return v;
}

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

// The dispatch's tensor graphs for the refused conv-state/PLE form (A), used
// only for the supports_op gate: state {state_cols, 8192, 1} and x
// {8192, 1, 1} as a view of a packed qkvz row of `row_elems` f32 (12288 for
// delta, 8192 for PLE), transposed, concat dim 0.
void build_conv_state_graph(ggml_context * ctx, int64_t state_cols, int64_t row_elems,
                            ggml_tensor ** state, ggml_tensor ** qkvz, ggml_tensor ** dst) {
    *state = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, state_cols, kChannels, 1);
    *qkvz  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, row_elems, 1);
    ggml_tensor * qmix = ggml_view_3d(ctx, *qkvz, kChannels, 1, 1, (*qkvz)->nb[1], (*qkvz)->nb[1], 0);
    ggml_tensor * b    = ggml_transpose(ctx, qmix);
    *dst               = ggml_concat(ctx, *state, b, 0);
}

bool run_indexer_case(ggml_backend_t backend, ggml_backend_buffer_type_t buft, uint32_t seed) {
    ggml_init_params ip = {
        ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true,
    };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        return false;
    }
    ggml_tensor * k   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kIdxDim, 1);
    ggml_tensor * z   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kIdxDim, 1);
    ggml_tensor * dst = ggml_concat(ctx, k, z, 0);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (buf == nullptr) {
        ggml_free(ctx);
        return false;
    }

    const size_t       n_src = (size_t) kIdxDim;
    const size_t       n_dst = (size_t) (2 * kIdxDim);
    std::vector<float> kv    = make_input(n_src, seed ^ 0x33u);
    std::vector<float> zv(n_src, 0.0f);  // pzero = ggml_fill(..., 0.0f)
    ggml_backend_tensor_set(k, kv.data(), 0, n_src * sizeof(float));
    ggml_backend_tensor_set(z, zv.data(), 0, n_src * sizeof(float));

    std::vector<float> poison(n_dst, NAN);
    ggml_backend_tensor_set(dst, poison.data(), 0, n_dst * sizeof(float));

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }
    ggml_backend_synchronize(backend);

    bool               all_ok = true;
    std::vector<float> first(n_dst);
    for (int run = 0; run < kRuns; run++) {
        ggml_backend_tensor_set(dst, poison.data(), 0, n_dst * sizeof(float));
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            all_ok = false;
            break;
        }
        ggml_backend_synchronize(backend);
        std::vector<float> got(n_dst);
        ggml_backend_tensor_get(dst, got.data(), 0, n_dst * sizeof(float));
        if (run == 0) {
            size_t mism = 0;
            for (size_t i = 0; i < n_src; i++) {
                if (!same_bits(got[i], kv[i])) {
                    mism++;
                }
                if (!same_bits(got[n_src + i], zv[i])) {
                    mism++;
                }
            }
            EXPECT_EQ(mism, 0u) << "CONCAT indexer packed-row exactness mismatches";
            all_ok = all_ok && mism == 0;
            first  = got;
        } else {
            size_t diff = 0;
            for (size_t i = 0; i < n_dst; i++) {
                if (!same_bits(got[i], first[i])) {
                    diff++;
                }
            }
            EXPECT_EQ(diff, 0u) << "determinism run " << run << " differs from run 0";
            all_ok = all_ok && diff == 0;
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return all_ok;
}

void unset_related_knobs() {
    env_writer::unsetenv("GGML_GAUDI_CLAIM_CONCAT_DECODE");
    env_writer::unsetenv("GGML_GAUDI_CONCAT_DECODE");
    env_writer::unsetenv("GGML_GAUDI_CLAIM_EXTRA");
    env_writer::unsetenv("GGML_GAUDI_GDN_BLOCK");
    env_writer::unsetenv("GGML_GAUDI_CLAIM_CONCAT");
    env_writer::unsetenv("GGML_GAUDI_CLAIM_SSM_CONV");
}

TEST(GaudiConcatDecode, KnobGateAndShape) {
    unset_related_knobs();
    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        GTEST_SKIP() << "no gaudi device 0 (card-only test)";
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ASSERT_NE(dev, nullptr);

    ggml_init_params ip = {
        ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    // delta conv-state form: state {3, 8192, 1}, x = view of the packed 12288 qkvz row
    ggml_tensor * st = nullptr;
    ggml_tensor * qkvz = nullptr;
    ggml_tensor * conv = nullptr;
    build_conv_state_graph(ctx, 3, 12288, &st, &qkvz, &conv);
    // PLE form: state {9, 8192, 1}, dense x {8192, 1, 1}
    ggml_tensor * ple_st = nullptr;
    ggml_tensor * ple_qkvz = nullptr;
    ggml_tensor * ple = nullptr;
    build_conv_state_graph(ctx, 9, 8192, &ple_st, &ple_qkvz, &ple);
    // indexer packed row
    ggml_tensor * k_raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kIdxDim, 1);
    ggml_tensor * pzero = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kIdxDim, 1);
    ggml_tensor * packed = ggml_concat(ctx, k_raw, pzero, 0);
    // prefill forms (token axis > 1) stay on the CPU
    ggml_tensor * x2 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kChannels, 2, 1);
    ggml_tensor * b2 = ggml_transpose(ctx, x2);
    ggml_tensor * conv_pre = ggml_concat(ctx, st, b2, 0);
    ggml_tensor * k2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kIdxDim, 2);
    ggml_tensor * p2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kIdxDim, 2);
    ggml_tensor * packed_pre = ggml_concat(ctx, k2, p2, 0);
    // the I32 sel_idx concat (build_qsa_mask:1166) stays on the CPU
    ggml_tensor * sel_i32 = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 256, 1);
    ggml_tensor * tail_i32 = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, 1);
    ggml_tensor * sel_cat = ggml_concat(ctx, sel_i32, tail_i32, 0);
    // the SSM_CONV op the broad knob would claim (decode shape, d_conv 4)
    ggml_tensor * sx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, kChannels, 1);
    ggml_tensor * c  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, kChannels);
    ggml_tensor * ssm = ggml_ssm_conv(ctx, sx, c);

    env_writer::unsetenv("GGML_GAUDI_CLAIM_CONCAT_DECODE");
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, conv)) << "unset";
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, packed)) << "unset";
    env_writer::setenv("GGML_GAUDI_CLAIM_CONCAT_DECODE", "", 1);
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, conv)) << "empty";
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, packed)) << "empty";
    env_writer::setenv("GGML_GAUDI_CLAIM_CONCAT_DECODE", "0", 1);
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, conv)) << "\"0\"";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, packed)) << "\"0\"";

    env_writer::setenv("GGML_GAUDI_CLAIM_CONCAT_DECODE", "1", 1);
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, conv))
        << "the delta conv-state form (A) is refused: transposed source not walkable on the device";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, ple))
        << "the PLE conv-state form (A) is refused: transposed source not walkable on the device";
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, packed)) << "indexer packed-row decode form";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, conv_pre)) << "conv prefill refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, packed_pre)) << "indexer prefill refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, sel_cat)) << "I32 sel_idx concat refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, ssm))
        << "the narrow CONCAT knob must NOT claim SSM_CONV";

    // the broad knob's existing behaviour is unchanged: it claims both the
    // CONCAT decode form and SSM_CONV (the coupling that breaks `-lm mmap`).
    env_writer::unsetenv("GGML_GAUDI_CLAIM_CONCAT_DECODE");
    env_writer::setenv("GGML_GAUDI_CONCAT_DECODE", "1", 1);
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, conv)) << "broad knob admits the conv CONCAT (unchanged)";
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, ssm)) << "broad knob still admits SSM_CONV";

    unset_related_knobs();
    ggml_free(ctx);
    ggml_backend_free(backend);
}

TEST(GaudiConcatDecode, ExactAndDeterministic) {
    unset_related_knobs();
    env_writer::setenv("GGML_GAUDI_CLAIM_CONCAT_DECODE", "1", 1);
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

    EXPECT_TRUE(run_indexer_case(backend, buft, 0x1443C3u)) << "indexer packed row 128|128";
    // The conv-state/PLE form (A) is refused by the predicate and is NOT run
    // here: the card run of 2026-12-23 showed the body writes past dst on
    // that form (8181 of 8192 guard elements overwritten).

    // Kernel-load proof: the dispatch's body is the shipped copy kernel, and
    // the SSM_CONV body was never loaded (the narrow claim did not drag it in).
    const std::string * load_line = find_kernel_load("ggml_concat_f32");
    ASSERT_NE(load_line, nullptr) << "no kernel-load line for ggml_concat_f32";
    printf("[H1443 LOAD] kernel=ggml_concat_f32 line=%s", load_line->c_str());
    if (load_line->empty() || load_line->back() != '\n') {
        printf("\n");
    }
    fflush(stdout);
    EXPECT_EQ(find_kernel_load("ggml_ssm_conv_f32"), nullptr)
        << "the SSM_CONV body was loaded with only GGML_GAUDI_CLAIM_CONCAT_DECODE=1";

    ggml_backend_free(backend);
    unset_related_knobs();
}

}  // namespace
