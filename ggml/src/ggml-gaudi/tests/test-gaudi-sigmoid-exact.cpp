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

// test-gaudi-sigmoid-exact.cpp — h1440 Item 3: the GGML_GAUDI_SIGMOID_EXACT
// knob gate and the bit-exact SIGMOID body
// (kernels/sigmoid_exact_f32_gaudi2.c) on the card.
//
// The exact body is bit-identical to the CPU reference
//   y = 1.f / (1.f + expf(-x))
// (ggml/src/ggml-cpu/unary-ops.cpp op_sigmoid with glibc 2.39 expf). The TPC
// f32 vector unit flushes subnormal results and canonicalises NaN results
// (simulator 1.24.2; see kernels/tests/sigmoid_exact_f32_test.cpp for the
// mul_f32 control), so the body constructs the exact result bits itself
// (subnormal mantissa as an integer, NaN = quiet(-x)) and stores them through
// v_u32_st_tnsr; this test asserts the strict contract with NO carve-out:
// bitwise equality for every input in the set, including subnormal results,
// subnormal inputs and NaN. The CPU result for a NaN input x is quiet(-x) =
// sign-flipped payload with quiet bit 0x00400000 set (x86 SSE propagates the
// -x NaN operand through expf, 1+ and 1/; verified on glibc 2.39 for quiet and
// signaling NaNs, positive and negative payloads).
// This test drives the SHIPPED backend (ggml_backend_gaudi_init -> graph_compute) and checks:
//
//   1. KnobGateAndShape: supports_op with the knob unset or "" admits the
//      model forms (default ON since 2026-12-23) and with "0" refuses them;
//      with "1" it admits exactly the three LARGE decode model
//      forms — hc_gate dense {8192}, z gate view {128,32} (nb
//      4/512/49152/49152) and the attention gate dense {4096} — and refuses
//      the three tiny forms of h1441 (hc_inject view {4,1} nb 1040, the
//      shared-gate scalar {1,1}, and the beta gate view {1,32} nb 4/4/256/256),
//      plus prefill, dense 256, the dense beta reshape, non-f32, SILU and
//      SOFTPLUS (this knob claims SIGMOID only).
//   2. ExactAndDeterministic: graph_compute over dense 8192, the z-gate view
//      (4096), dense 256 and the beta-gate view (32): random inputs plus
//      +-0, +-inf, NaN, subnormals and the +-88.72 / +-103.97 expf edges;
//      bitwise equality against the CPU reference (0 mismatches), then 8
//      consecutive runs bit-identical (determinism 8/8).
//   3. Kernel-load proof: the loader's INFO line names
//      ggml_sigmoid_exact_f32 and NOT ggml_unary_sigmoid (the LUT-tanh body).
//
// The 256-element dense case and the beta-gate view are not admitted by the
// shape gate; graph_compute bypasses supports_op, so the body is still
// exercised at 256 and at the beta shape here. In production those SIGMOIDs
// stay on the CPU.
//
// Without a card the test GTEST_SKIPs.
//
// Card invocation (each env on one line):
//   env LD_LIBRARY_PATH=/mnt/build_gaudi GGML_GAUDI_LAUNCH=hlthunk GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_REQUIRE_DEVICE=1 ./test-gaudi-sigmoid-exact

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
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

// Special f32 bit patterns: +-0, +-inf, NaN, subnormals, and the expf
// overflow/underflow edges (+-88.7228 / +-103.9721) with their neighbours.
const uint32_t k_specials[] = {
    0x00000000u,  // +0
    0x80000000u,  // -0
    0x7f800000u,  // +inf
    0xff800000u,  // -inf
    0x7fc00000u,  // qNaN
    0xffc00000u,  // -qNaN
    0x7fc00001u,  // qNaN payload 1
    0xffc00001u,  // -qNaN payload 1
    0x7fc12345u,  // qNaN payload 0x12345
    0x7f800001u,  // signaling NaN
    0xff800001u,  // -signaling NaN
    0x7f800123u,  // signaling NaN payload 0x123
    0xff800123u,  // -signaling NaN payload 0x123
    0x00000001u,  // smallest positive subnormal
    0x80000001u,  // smallest negative subnormal
    0x007fffffu,  // largest positive subnormal
    0x807fffffu,  // largest negative subnormal
    0x42b17217u,  // just below ln(FLT_MAX)
    0x42b17218u,  // ln(FLT_MAX)
    0x42b17219u,  // just above ln(FLT_MAX)
    0xc2b17217u,  // -ln(FLT_MAX) - 1 ulp
    0xc2b17218u,  // -ln(FLT_MAX)
    0xc2b17219u,  // -ln(FLT_MAX) + 1 ulp
    0x42cff1b4u,  // just below 103.972
    0x42cff1b5u,  // 103.97208
    0x42cff1b6u,  // just above 103.972
    0xc2cff1b4u,
    0xc2cff1b5u,
    0xc2cff1b6u,
    0x3f800000u,  // 1
    0xbf800000u,  // -1
};

std::vector<float> make_input(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    uint32_t           s  = seed;
    const size_t       ns = sizeof(k_specials) / sizeof(k_specials[0]);
    for (size_t i = 0; i < n; i++) {
        if (i < ns) {
            v[i] = from_bits(k_specials[i]);
        } else if ((i % 13) == 0) {
            v[i] = from_bits(k_specials[(i / 13 + seed) % ns]);
        } else {
            s = s * 1664525u + 1013904223u;
            const uint32_t r   = s;
            const uint32_t sgn = (r >> 31) << 31;
            // exponent ~ 2^-4 .. 2^7 -> about [-128, 128), half inside the
            // saturated tails so both 0 and 1 outputs and the edge region occur
            const uint32_t exp = (123u + ((r >> 23) % 12u)) << 23;
            v[i]               = from_bits(sgn | exp | (r & 0x7fffffu));
        }
    }
    return v;
}

// 1.0f / (1.0f + expf(-x)) — the ggml-cpu op_sigmoid arithmetic
// (ggml/src/ggml-cpu/unary-ops.cpp:31-33). This TU is built with
// -ffp-contract=off so the expression has no contraction freedom.
float cpu_ref(float x) {
    return 1.0f / (1.0f + expf(-x));
}

struct case_def {
    const char * name;
    int64_t      n;
};

const case_def k_cases[] = {
    { "hc_gate_dense_8192", 8192 },
    { "z_gate_view_4096", 4096 },
    { "dense_256", 256 },
    { "beta_gate_view_32", 32 },
};

struct built_case {
    ggml_tensor * root;     // tensor whose device buffer holds the input data
    ggml_tensor * src;      // the SIGMOID operand (root or a view of it)
    ggml_tensor * dst;      // the SIGMOID output
    size_t        src_off;  // element offset of the input inside root
    size_t        root_n;   // elements in root
    int64_t       n;        // input/output elements of the SIGMOID
};

built_case build_case(ggml_context * ctx, const case_def & c) {
    built_case b = {};
    b.n          = c.n;
    if (std::strcmp(c.name, "hc_gate_dense_8192") == 0) {
        b.root    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8192);
        b.src     = b.root;
        b.src_off = 0;
        b.root_n  = 8192;
    } else if (std::strcmp(c.name, "z_gate_view_4096") == 0) {
        // model form: qkvz {12288, 1}; z = {4096} view at offset 8192;
        // z_2d = view_4d(z, 128, 32, 1, 1, 512, z->nb[1], z->nb[1], 0)
        b.root    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 12288, 1);
        ggml_tensor * z2d = ggml_view_2d(ctx, b.root, 4096, 1, b.root->nb[1], 8192 * sizeof(float));
        b.src     = ggml_view_4d(ctx, z2d, 128, 32, 1, 1, 512, z2d->nb[1], z2d->nb[1], 0);
        b.src_off = 8192;
        b.root_n  = 12288;
    } else if (std::strcmp(c.name, "dense_256") == 0) {
        b.root    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256);
        b.src     = b.root;
        b.src_off = 0;
        b.root_n  = 256;
    } else if (std::strcmp(c.name, "beta_gate_view_32") == 0) {
        // model form: ba {64, 1} -> view_4d(1, 32, 1, 1, 4, 256, 256, 0)
        b.root    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 1);
        b.src     = ggml_view_4d(ctx, b.root, 1, 32, 1, 1, 4, b.root->nb[1], b.root->nb[1], 0);
        b.src_off = 0;
        b.root_n  = 64;
    }
    b.dst = ggml_sigmoid(ctx, b.src);
    ggml_set_name(b.dst, c.name);
    return b;
}

void run_case(ggml_backend_t backend, ggml_backend_buffer_type_t buft, const case_def & c) {
    ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 32 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    built_case b = build_case(ctx, c);
    ASSERT_EQ(b.src->ne[0] * b.src->ne[1] * b.src->ne[2] * b.src->ne[3], b.n) << c.name;
    ASSERT_EQ(b.dst->type, GGML_TYPE_F32) << c.name;

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ASSERT_NE(buf, nullptr) << c.name << ": device tensor allocation failed";

    // Input at root[src_off .. src_off + n), a canary elsewhere in the root
    // (so a view kernel reading past its extent is visible on the z/beta forms).
    const float        canary = 12345.0f;
    std::vector<float> rootv(b.root_n, canary);
    const std::vector<float> inv = make_input((size_t) b.n, 0x14405A17u ^ (uint32_t) b.n);
    for (int64_t i = 0; i < b.n; i++) {
        rootv[b.src_off + (size_t) i] = inv[(size_t) i];
    }
    ggml_backend_tensor_set(b.root, rootv.data(), 0, rootv.size() * sizeof(float));

    // Poison the destination with a value sigmoid can never produce; an
    // unwritten element can then not pass.
    const float        poison = -65432.0f;
    std::vector<float> poisonv((size_t) b.n, poison);
    ggml_backend_tensor_set(b.dst, poisonv.data(), 0, poisonv.size() * sizeof(float));

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, b.dst);

    // warmup (kernel upload / pass-cache build), not timed
    ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS) << c.name << " warmup";
    ggml_backend_synchronize(backend);

    std::vector<float> first;
    for (int run = 0; run < kRuns; run++) {
        ggml_backend_tensor_set(b.dst, poisonv.data(), 0, poisonv.size() * sizeof(float));
        ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS) << c.name << " run " << run;
        ggml_backend_synchronize(backend);
        std::vector<float> got((size_t) b.n);
        ggml_backend_tensor_get(b.dst, got.data(), 0, got.size() * sizeof(float));

        if (run == 0) {
            size_t   mism  = 0;
            uint32_t first_mism_bits = 0;
            int64_t  first_mism_i = -1;
            for (int64_t i = 0; i < b.n; i++) {
                const float want = cpu_ref(inv[(size_t) i]);
                if (!same_bits(got[(size_t) i], want)) {
                    if (mism == 0) {
                        first_mism_i    = i;
                        first_mism_bits = to_bits(got[(size_t) i]) ^ to_bits(want);
                    }
                    mism++;
                }
            }
            printf("[H1440 SIGMOID] shape=%s n=%lld mismatches=%zu\n", c.name, (long long) b.n, mism);
            fflush(stdout);
            EXPECT_EQ(mism, 0u) << c.name << ": first mismatch at " << first_mism_i << " xor=0x" << std::hex
                                << first_mism_bits;
            first = got;
        } else {
            size_t diff = 0;
            for (int64_t i = 0; i < b.n; i++) {
                if (!same_bits(got[(size_t) i], first[(size_t) i])) {
                    diff++;
                }
            }
            EXPECT_EQ(diff, 0u) << c.name << ": determinism run " << run << " differs from run 0";
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

TEST(GaudiSigmoidExact, KnobGateAndShape) {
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

    // the three admitted decode forms
    ggml_tensor * hc_src = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8192);
    ggml_tensor * hc     = ggml_sigmoid(ctx, hc_src);

    ggml_tensor * qkvz = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 12288, 1);
    ggml_tensor * z2d  = ggml_view_2d(ctx, qkvz, 4096, 1, qkvz->nb[1], 8192 * 4);
    ggml_tensor * z    = ggml_view_4d(ctx, z2d, 128, 32, 1, 1, 512, z2d->nb[1], z2d->nb[1], 0);
    ggml_tensor * z_sig = ggml_sigmoid(ctx, z);

    ggml_tensor * ba   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 1);
    ggml_tensor * beta = ggml_view_4d(ctx, ba, 1, 32, 1, 1, 4, ba->nb[1], ba->nb[1], 0);
    ggml_tensor * beta_sig = ggml_sigmoid(ctx, beta);

    // the three tiny compound-island forms (h1441), refused since h1443b
    ggml_tensor * lo_inject  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 260, 1);
    ggml_tensor * inject_sig = ggml_sigmoid(ctx, ggml_view_2d(ctx, lo_inject, 4, 1, lo_inject->nb[1], 256 * 4));
    ggml_tensor * scalar_sig = ggml_sigmoid(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1));

    // refusals: prefill, dense shapes, the unaligned dense beta reshape,
    // non-f32, and the two other unaries the broad claim family owns
    ggml_tensor * hc_pre   = ggml_sigmoid(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8192, 2));
    ggml_tensor * ba8      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 2);
    ggml_tensor * beta8    = ggml_view_4d(ctx, ba8, 1, 32, 2, 1, 4, ba8->nb[1], ba8->nb[1] * 2, 0);
    ggml_tensor * beta_pre = ggml_sigmoid(ctx, beta8);
    ggml_tensor * qkvz8    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 12288, 2);
    ggml_tensor * z2d8     = ggml_view_2d(ctx, qkvz8, 4096, 2, qkvz8->nb[1], 8192 * 4);
    ggml_tensor * z8       = ggml_view_4d(ctx, z2d8, 128, 32, 2, 1, 512, z2d8->nb[1], z2d8->nb[1] * 2, 0);
    ggml_tensor * z_pre    = ggml_sigmoid(ctx, z8);
    ggml_tensor * dense256 = ggml_sigmoid(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256));
    ggml_tensor * dense4096 = ggml_sigmoid(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4096));
    ggml_tensor * dense_beta = ggml_sigmoid(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 32));
    ggml_tensor * hc_f16   = ggml_sigmoid(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 8192));
    ggml_tensor * hc_silu  = ggml_silu(ctx, hc_src);
    ggml_tensor * hc_sp    = ggml_softplus(ctx, hc_src);

    env_writer::unsetenv("GGML_GAUDI_SIGMOID_EXACT");
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, hc)) << "knob unset (default ON)";
    env_writer::setenv("GGML_GAUDI_SIGMOID_EXACT", "", 1);
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, hc)) << "knob empty (default ON)";
    env_writer::setenv("GGML_GAUDI_SIGMOID_EXACT", "0", 1);
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, hc)) << "knob = 0";

    env_writer::setenv("GGML_GAUDI_SIGMOID_EXACT", "1", 1);
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, hc)) << "hc_gate dense {8192} admitted";
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, z_sig)) << "z gate view {128,32} admitted";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, beta_sig)) << "tiny beta gate view {1,32} refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, inject_sig)) << "tiny hc_inject view {4,1} refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, scalar_sig)) << "tiny scalar gate {1,1} refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, hc_pre)) << "hc_gate prefill refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, beta_pre)) << "beta prefill refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, z_pre)) << "z prefill refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, dense256)) << "dense 256 not a model form";
    EXPECT_TRUE(ggml_backend_dev_supports_op(dev, dense4096)) << "attention gate dense {4096} admitted";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, dense_beta)) << "dense beta reshape not the aligned form";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, hc_f16)) << "non-f32 refused";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, hc_silu)) << "SILU stays unclaimed";
    EXPECT_FALSE(ggml_backend_dev_supports_op(dev, hc_sp)) << "SOFTPLUS stays unclaimed";

    env_writer::unsetenv("GGML_GAUDI_SIGMOID_EXACT");
    ggml_free(ctx);
    ggml_backend_free(backend);
}

TEST(GaudiSigmoidExact, ExactAndDeterministic) {
    // This exercises the beta-gate shape (k_cases "beta_gate_view_32") too.
    // The shape gate now refuses that tiny form, but graph_compute bypasses
    // supports_op, so the exact body is still driven at the beta shape here.
    env_writer::setenv("GGML_GAUDI_SIGMOID_EXACT", "1", 1);
    g_log_lines.clear();
    ggml_log_set(capture_log, nullptr);

    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        env_writer::unsetenv("GGML_GAUDI_SIGMOID_EXACT");
        GTEST_SKIP() << "no gaudi device 0 (card-only test)";
    }
    ggml_backend_dev_t         dev  = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = dev != nullptr ? ggml_backend_dev_buffer_type(dev) : nullptr;
    ASSERT_NE(buft, nullptr) << "no device buffer type";

    for (const case_def & c : k_cases) {
        run_case(backend, buft, c);
    }

    // Kernel-load line proof: the ELF the loader uploaded must be the exact
    // body, not the shipped LUT-tanh unary body.
    const std::string * load_line = find_kernel_load("ggml_sigmoid_exact_f32");
    ASSERT_NE(load_line, nullptr) << "no kernel-load line for ggml_sigmoid_exact_f32";
    printf("[H1440 LOAD] kernel=ggml_sigmoid_exact_f32 line=%s", load_line->c_str());
    if (load_line->empty() || load_line->back() != '\n') {
        printf("\n");
    }
    fflush(stdout);
    EXPECT_EQ(find_kernel_load("ggml_unary_sigmoid"), nullptr)
        << "the LUT-tanh unary body was loaded while GGML_GAUDI_SIGMOID_EXACT=1";

    ggml_backend_free(backend);
    env_writer::unsetenv("GGML_GAUDI_SIGMOID_EXACT");
}

}  // namespace
