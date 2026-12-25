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

// test-gaudi-router-chain.cpp — h1451 Stage B: chain recognition and dispatch
// fusion on synthetic graphs, through the SHIPPED backend (ggml_backend_gaudi_init
// -> graph_compute) on the CI stub + mock launcher (GGML_GAUDI_FAKE; the same
// harness test-gaudi-cont-claim uses). The mock records one `[gaudi-desc] mock
// hdr kernel=...` line per launch, so the launch count and kernel names are
// observable card-free.
//
// Cases (GGML_GAUDI_ROUTER_NORM_EXACT=1 and GGML_GAUDI_ROUTER_NORM_FUSED=1
// unless noted):
//   1. chain SUM_ROWS -> CLAMP -> DIV present: one launch
//      (ggml_router_norm_f32_exact, 3 in / 1 out), SUM_ROWS and CLAMP skipped
//      (no ggml_sum_rows_f32_exact / ggml_clamp_f32_exact / ggml_div_f32_exact);
//   2. the same chain with GGML_GAUDI_ROUTER_NORM_FUSED=0: three launches (the
//      Stage A kernels), i.e. the fused knob is what switches the chain;
//   3. a second consumer on an intermediate (a RESHAPE view of the CLAMP dst,
//      or of the SUM_ROWS dst) in the graph: not absorbed, three launches;
//   4. chain shape but a different DIV dividend tensor: not absorbed, three
//      launches;
//   5. isolated SUM_ROWS / CLAMP / DIV graphs: one own-kernel launch each;
//   6. two independent chains in one graph: two fused launches;
//   7. the shared per-graph plan and the pass fold agree: the fold's node
//      selection for an absorbed chain is exactly the DIV node (two upstream
//      nodes skipped), the same words as its reference fold, and the
//      second-consumer graph folds all three nodes.
//
// Without a card the stub module must be present next to the test binary; if
// it is not, the device tests SKIP.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-gaudi.h"

#include "gaudi-backend-knobs.h"
#include "gaudi-pass-fold.h"
#include "gaudi-router-chain.h"
#include "knob_env.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

constexpr float kClampMin = 6.103515625e-5f;  // 2^-14
const float     kClampInf = std::numeric_limits<float>::infinity();

std::string stub_module_path() {
    if (const char * p = std::getenv("GGML_GAUDI_STUB_SO")) {
        return p;
    }
    char    buf[4096];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) {
        return "libggml-gaudi-stub.so";
    }
    buf[n] = '\0';
    std::string path(buf);
    return path.substr(0, path.find_last_of('/') + 1) + "libggml-gaudi-stub.so";
}

void arm_stub() {
    env_writer::setenv("GGML_GAUDI_FAKE", stub_module_path().c_str(), 1);
    // record-only mock: the router exact kernels have no CPU compute in the
    // mock, and this test observes launches, not numeric output.
    env_writer::setenv("GGML_GAUDI_STUB_COMPUTE", "0", 1);
    env_writer::setenv("GGML_GAUDI_REQUIRE_DEVICE", "0", 1);
    env_writer::setenv("GGML_GAUDI_DUMP_DESC", "1", 1);
}

struct backend_guard {
    ggml_backend_t backend = nullptr;
    explicit backend_guard(bool stub) {
        if (stub) {
            arm_stub();
        }
        backend = ggml_backend_gaudi_init(0);
    }
    ~backend_guard() {
        if (backend != nullptr) {
            ggml_backend_free(backend);
        }
    }
    backend_guard(const backend_guard &)            = delete;
    backend_guard & operator=(const backend_guard &) = delete;
};

void set_router_knobs(bool exact, bool fused) {
    env_writer::setenv("GGML_GAUDI_ROUTER_NORM_EXACT", exact ? "1" : "0", 1);
    env_writer::setenv("GGML_GAUDI_ROUTER_NORM_FUSED", fused ? "1" : "0", 1);
    ggml::gaudi::backend_knobs::instance().reset();
}

std::string capture_stderr(const std::function<void()> & fn) {
    std::fflush(stderr);
    FILE * tmp = std::tmpfile();
    if (tmp == nullptr) {
        return "<tmpfile failed>";
    }
    const int saved = dup(fileno(stderr));
    dup2(fileno(tmp), fileno(stderr));
    fn();
    std::fflush(stderr);
    dup2(saved, fileno(stderr));
    close(saved);

    std::rewind(tmp);
    std::string out;
    char        buf[512];
    size_t      n;
    while ((n = std::fread(buf, 1, sizeof(buf), tmp)) > 0) {
        out.append(buf, n);
    }
    std::fclose(tmp);
    return out;
}

int total_launches(const std::string & log) {
    int    count = 0;
    size_t pos   = 0;
    while ((pos = log.find("[gaudi-desc] mock hdr kernel=", pos)) != std::string::npos) {
        count++;
        pos += 32;
    }
    return count;
}

int count_kernel(const std::string & log, const std::string & kernel) {
    const std::string needle = "[gaudi-desc] mock hdr kernel=" + kernel + " ";
    int               count  = 0;
    size_t            pos    = 0;
    while ((pos = log.find(needle, pos)) != std::string::npos) {
        count++;
        pos += needle.size();
    }
    return count;
}

bool fused_descriptor_is_3in_1out(const std::string & log) {
    const std::string needle = "[gaudi-desc] mock hdr kernel=ggml_router_norm_f32_exact ";
    const size_t      pos    = log.find(needle);
    if (pos == std::string::npos) {
        return false;
    }
    const size_t eol  = log.find('\n', pos);
    const std::string line = log.substr(pos, eol == std::string::npos ? std::string::npos : eol - pos);
    return line.find("n_in=3 n_out=1") != std::string::npos;
}

// A graph built in its own context, its tensors allocated, ready to compute.
struct case_graph {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_cgraph *         gf  = nullptr;
    ggml_tensor *         out = nullptr;
};

template <typename Build>
case_graph build_case(ggml_backend_buffer_type_t buft, Build build) {
    ggml_init_params ip = {
        ggml_tensor_overhead() * 64 + ggml_graph_overhead(),
        nullptr,
        true,
    };
    case_graph cg;
    cg.ctx = ggml_init(ip);
    if (cg.ctx == nullptr) {
        return cg;
    }
    cg.gf  = ggml_new_graph(cg.ctx);
    cg.out = build(cg.ctx, cg.gf);
    cg.buf = ggml_backend_alloc_ctx_tensors_from_buft(cg.ctx, buft);
    return cg;
}

void free_case(case_graph & cg) {
    if (cg.buf != nullptr) {
        ggml_backend_buffer_free(cg.buf);
        cg.buf = nullptr;
    }
    if (cg.ctx != nullptr) {
        ggml_free(cg.ctx);
        cg.ctx = nullptr;
    }
}

struct compute_result {
    enum ggml_status status = GGML_STATUS_FAILED;
    std::string      log;
};

compute_result run_case(ggml_backend_t backend, case_graph & cg) {
    compute_result r;
    r.log = capture_stderr([&] { r.status = ggml_backend_graph_compute(backend, cg.gf); });
    return r;
}

// --- graph builders ---------------------------------------------------------

ggml_tensor * build_chain(ggml_context * ctx, ggml_cgraph * gf) {
    ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 1);
    ggml_tensor * sum   = ggml_sum_rows(ctx, w);
    ggml_tensor * clamp = ggml_clamp(ctx, sum, kClampMin, kClampInf);
    ggml_tensor * div   = ggml_div(ctx, w, clamp);
    ggml_build_forward_expand(gf, div);
    return div;
}

// chain + a RESHAPE view consuming `which` (1 = CLAMP dst, 0 = SUM_ROWS dst)
ggml_tensor * build_chain_with_second_consumer(ggml_context * ctx, ggml_cgraph * gf, int which) {
    ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 1);
    ggml_tensor * sum   = ggml_sum_rows(ctx, w);
    ggml_tensor * clamp = ggml_clamp(ctx, sum, kClampMin, kClampInf);
    ggml_tensor * div   = ggml_div(ctx, w, clamp);
    ggml_tensor * view  = ggml_reshape_2d(ctx, which == 1 ? clamp : sum, 1, 1);
    ggml_build_forward_expand(gf, div);
    ggml_build_forward_expand(gf, view);  // adds the skipped view node to the graph
    return div;
}

}  // namespace

TEST(GaudiRouterChain, ChainAbsorbedIntoOneFusedLaunch) {
    backend_guard g(/*stub*/ true);
    if (g.backend == nullptr) {
        GTEST_SKIP() << "no gaudi device 0 (no card and no stub module)";
    }
    ggml_backend_dev_t         dev  = ggml_backend_get_device(g.backend);
    ggml_backend_buffer_type_t buft = dev != nullptr ? ggml_backend_dev_buffer_type(dev) : nullptr;
    ASSERT_NE(buft, nullptr);

    set_router_knobs(/*exact*/ true, /*fused*/ true);
    {
        case_graph cg = build_case(buft, [](ggml_context * ctx, ggml_cgraph * gf) { return build_chain(ctx, gf); });
        ASSERT_NE(cg.buf, nullptr) << "device tensor allocation failed";
        const compute_result r = run_case(g.backend, cg);
        printf("[h1451-chain] chain fused: status=%d launches=%d fused=%d sum=%d clamp=%d div=%d\n",
               (int) r.status, total_launches(r.log),
               count_kernel(r.log, "ggml_router_norm_f32_exact"),
               count_kernel(r.log, "ggml_sum_rows_f32_exact"),
               count_kernel(r.log, "ggml_clamp_f32_exact"), count_kernel(r.log, "ggml_div_f32_exact"));
        EXPECT_EQ(r.status, GGML_STATUS_SUCCESS);
        EXPECT_EQ(total_launches(r.log), 1) << r.log;
        EXPECT_EQ(count_kernel(r.log, "ggml_router_norm_f32_exact"), 1);
        EXPECT_EQ(count_kernel(r.log, "ggml_sum_rows_f32_exact"), 0);
        EXPECT_EQ(count_kernel(r.log, "ggml_clamp_f32_exact"), 0);
        EXPECT_EQ(count_kernel(r.log, "ggml_div_f32_exact"), 0);
        EXPECT_TRUE(fused_descriptor_is_3in_1out(r.log)) << "fused launch must take in/mn/mx and one out";
        free_case(cg);
    }
    // Fused knob off (Stage A only): the chain runs the three exact kernels.
    set_router_knobs(/*exact*/ true, /*fused*/ false);
    {
        case_graph cg = build_case(buft, [](ggml_context * ctx, ggml_cgraph * gf) { return build_chain(ctx, gf); });
        ASSERT_NE(cg.buf, nullptr) << "device tensor allocation failed";
        const compute_result r = run_case(g.backend, cg);
        printf("[h1451-chain] chain fused=0: status=%d launches=%d fused=%d sum=%d clamp=%d div=%d\n",
               (int) r.status, total_launches(r.log),
               count_kernel(r.log, "ggml_router_norm_f32_exact"),
               count_kernel(r.log, "ggml_sum_rows_f32_exact"),
               count_kernel(r.log, "ggml_clamp_f32_exact"), count_kernel(r.log, "ggml_div_f32_exact"));
        EXPECT_EQ(r.status, GGML_STATUS_SUCCESS);
        EXPECT_EQ(total_launches(r.log), 3) << r.log;
        EXPECT_EQ(count_kernel(r.log, "ggml_router_norm_f32_exact"), 0);
        EXPECT_EQ(count_kernel(r.log, "ggml_sum_rows_f32_exact"), 1);
        EXPECT_EQ(count_kernel(r.log, "ggml_clamp_f32_exact"), 1);
        EXPECT_EQ(count_kernel(r.log, "ggml_div_f32_exact"), 1);
        free_case(cg);
    }
    set_router_knobs(false, false);
}

TEST(GaudiRouterChain, SecondConsumerFallsBackToThreeLaunches) {
    backend_guard g(/*stub*/ true);
    if (g.backend == nullptr) {
        GTEST_SKIP() << "no gaudi device 0 (no card and no stub module)";
    }
    ggml_backend_dev_t         dev  = ggml_backend_get_device(g.backend);
    ggml_backend_buffer_type_t buft = dev != nullptr ? ggml_backend_dev_buffer_type(dev) : nullptr;
    ASSERT_NE(buft, nullptr);

    set_router_knobs(/*exact*/ true, /*fused*/ true);
    for (int which : { 1, 0 }) {  // second consumer on CLAMP dst, then on SUM_ROWS dst
        case_graph cg = build_case(buft, [which](ggml_context * ctx, ggml_cgraph * gf) {
            return build_chain_with_second_consumer(ctx, gf, which);
        });
        ASSERT_NE(cg.buf, nullptr) << "device tensor allocation failed";
        const compute_result r = run_case(g.backend, cg);
        printf("[h1451-chain] second consumer on %s: status=%d launches=%d fused=%d sum=%d clamp=%d div=%d\n",
               which == 1 ? "CLAMP" : "SUM_ROWS", (int) r.status, total_launches(r.log),
               count_kernel(r.log, "ggml_router_norm_f32_exact"),
               count_kernel(r.log, "ggml_sum_rows_f32_exact"),
               count_kernel(r.log, "ggml_clamp_f32_exact"), count_kernel(r.log, "ggml_div_f32_exact"));
        EXPECT_EQ(r.status, GGML_STATUS_SUCCESS);
        EXPECT_EQ(total_launches(r.log), 3) << r.log;
        EXPECT_EQ(count_kernel(r.log, "ggml_router_norm_f32_exact"), 0);
        EXPECT_EQ(count_kernel(r.log, "ggml_sum_rows_f32_exact"), 1);
        EXPECT_EQ(count_kernel(r.log, "ggml_clamp_f32_exact"), 1);
        EXPECT_EQ(count_kernel(r.log, "ggml_div_f32_exact"), 1);
        free_case(cg);
    }
    // Chain shape but the DIV dividend is a different tensor: not absorbed.
    {
        case_graph cg = build_case(buft, [](ggml_context * ctx, ggml_cgraph * gf) {
            ggml_tensor * w_sum  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 1);
            ggml_tensor * w_div  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 1);
            ggml_tensor * sum    = ggml_sum_rows(ctx, w_sum);
            ggml_tensor * clamp  = ggml_clamp(ctx, sum, kClampMin, kClampInf);
            ggml_tensor * div    = ggml_div(ctx, w_div, clamp);
            ggml_build_forward_expand(gf, div);
            return div;
        });
        ASSERT_NE(cg.buf, nullptr) << "device tensor allocation failed";
        const compute_result r = run_case(g.backend, cg);
        printf("[h1451-chain] different dividend: status=%d launches=%d fused=%d sum=%d clamp=%d div=%d\n",
               (int) r.status, total_launches(r.log),
               count_kernel(r.log, "ggml_router_norm_f32_exact"),
               count_kernel(r.log, "ggml_sum_rows_f32_exact"),
               count_kernel(r.log, "ggml_clamp_f32_exact"), count_kernel(r.log, "ggml_div_f32_exact"));
        EXPECT_EQ(r.status, GGML_STATUS_SUCCESS);
        EXPECT_EQ(total_launches(r.log), 3) << r.log;
        EXPECT_EQ(count_kernel(r.log, "ggml_router_norm_f32_exact"), 0);
        free_case(cg);
    }
    set_router_knobs(false, false);
}

TEST(GaudiRouterChain, IsolatedOpsAndTwoChains) {
    backend_guard g(/*stub*/ true);
    if (g.backend == nullptr) {
        GTEST_SKIP() << "no gaudi device 0 (no card and no stub module)";
    }
    ggml_backend_dev_t         dev  = ggml_backend_get_device(g.backend);
    ggml_backend_buffer_type_t buft = dev != nullptr ? ggml_backend_dev_buffer_type(dev) : nullptr;
    ASSERT_NE(buft, nullptr);

    set_router_knobs(/*exact*/ true, /*fused*/ true);
    // isolated SUM_ROWS
    {
        case_graph cg = build_case(buft, [](ggml_context * ctx, ggml_cgraph * gf) {
            ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 1);
            ggml_tensor * out = ggml_sum_rows(ctx, w);
            ggml_build_forward_expand(gf, out);
            return out;
        });
        ASSERT_NE(cg.buf, nullptr);
        const compute_result r = run_case(g.backend, cg);
        printf("[h1451-chain] isolated SUM_ROWS: status=%d launches=%d sum=%d\n", (int) r.status,
               total_launches(r.log), count_kernel(r.log, "ggml_sum_rows_f32_exact"));
        EXPECT_EQ(r.status, GGML_STATUS_SUCCESS);
        EXPECT_EQ(total_launches(r.log), 1) << r.log;
        EXPECT_EQ(count_kernel(r.log, "ggml_sum_rows_f32_exact"), 1);
        free_case(cg);
    }
    // isolated CLAMP
    {
        case_graph cg = build_case(buft, [](ggml_context * ctx, ggml_cgraph * gf) {
            ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1);
            ggml_tensor * out = ggml_clamp(ctx, x, kClampMin, kClampInf);
            ggml_build_forward_expand(gf, out);
            return out;
        });
        ASSERT_NE(cg.buf, nullptr);
        const compute_result r = run_case(g.backend, cg);
        printf("[h1451-chain] isolated CLAMP: status=%d launches=%d clamp=%d\n", (int) r.status,
               total_launches(r.log), count_kernel(r.log, "ggml_clamp_f32_exact"));
        EXPECT_EQ(r.status, GGML_STATUS_SUCCESS);
        EXPECT_EQ(total_launches(r.log), 1) << r.log;
        EXPECT_EQ(count_kernel(r.log, "ggml_clamp_f32_exact"), 1);
        free_case(cg);
    }
    // isolated DIV
    {
        case_graph cg = build_case(buft, [](ggml_context * ctx, ggml_cgraph * gf) {
            ggml_tensor * a   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 1);
            ggml_tensor * b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1);
            ggml_tensor * out = ggml_div(ctx, a, b);
            ggml_build_forward_expand(gf, out);
            return out;
        });
        ASSERT_NE(cg.buf, nullptr);
        const compute_result r = run_case(g.backend, cg);
        printf("[h1451-chain] isolated DIV: status=%d launches=%d div=%d fused=%d\n", (int) r.status,
               total_launches(r.log), count_kernel(r.log, "ggml_div_f32_exact"),
               count_kernel(r.log, "ggml_router_norm_f32_exact"));
        EXPECT_EQ(r.status, GGML_STATUS_SUCCESS);
        EXPECT_EQ(total_launches(r.log), 1) << r.log;
        EXPECT_EQ(count_kernel(r.log, "ggml_div_f32_exact"), 1);
        EXPECT_EQ(count_kernel(r.log, "ggml_router_norm_f32_exact"), 0);
        free_case(cg);
    }
    // two independent chains in one graph: two fused launches
    {
        case_graph cg = build_case(buft, [](ggml_context * ctx, ggml_cgraph * gf) {
            ggml_tensor * w1     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 1);
            ggml_tensor * sum1   = ggml_sum_rows(ctx, w1);
            ggml_tensor * clamp1 = ggml_clamp(ctx, sum1, kClampMin, kClampInf);
            ggml_tensor * div1   = ggml_div(ctx, w1, clamp1);
            ggml_tensor * w2     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 1);
            ggml_tensor * sum2   = ggml_sum_rows(ctx, w2);
            ggml_tensor * clamp2 = ggml_clamp(ctx, sum2, kClampMin, kClampInf);
            ggml_tensor * div2   = ggml_div(ctx, w2, clamp2);
            ggml_build_forward_expand(gf, div1);
            ggml_build_forward_expand(gf, div2);
            return div2;
        });
        ASSERT_NE(cg.buf, nullptr);
        const compute_result r = run_case(g.backend, cg);
        printf("[h1451-chain] two chains: status=%d launches=%d fused=%d sum=%d clamp=%d div=%d\n",
               (int) r.status, total_launches(r.log),
               count_kernel(r.log, "ggml_router_norm_f32_exact"),
               count_kernel(r.log, "ggml_sum_rows_f32_exact"),
               count_kernel(r.log, "ggml_clamp_f32_exact"), count_kernel(r.log, "ggml_div_f32_exact"));
        EXPECT_EQ(r.status, GGML_STATUS_SUCCESS);
        EXPECT_EQ(total_launches(r.log), 2) << r.log;
        EXPECT_EQ(count_kernel(r.log, "ggml_router_norm_f32_exact"), 2);
        EXPECT_EQ(count_kernel(r.log, "ggml_sum_rows_f32_exact"), 0);
        EXPECT_EQ(count_kernel(r.log, "ggml_clamp_f32_exact"), 0);
        EXPECT_EQ(count_kernel(r.log, "ggml_div_f32_exact"), 0);
        free_case(cg);
    }
    set_router_knobs(false, false);
}

// The pass fold and the dispatch share one per-graph plan: for an absorbed
// chain the fold selects only the DIV node (the two absorbed upstream nodes
// are left out, matching the launch the dispatch emits), the reference and
// fast folds agree word-for-word, and the second-consumer graph folds all
// three nodes with an empty plan.
TEST(GaudiRouterChain, FoldSelectionAgreesWithDispatchPlan) {
    using namespace ggml::gaudi;

    auto count_op_words = [](const std::vector<uint8_t> & classes) {
        size_t n = 0;
        for (uint8_t c : classes) {
            if (c == PC_OP) {
                ++n;
            }
        }
        return n;
    };

    // absorbed chain
    {
        ggml_init_params ip = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
        ggml_context *   ctx = ggml_init(ip);
        ASSERT_NE(ctx, nullptr);
        ggml_cgraph *  gf   = ggml_new_graph(ctx);
        ggml_tensor *  out  = build_chain(ctx, gf);
        (void) out;
        ASSERT_GE(gf->n_nodes, 3);

        const router_chain_plan plan = build_router_chain_plan(gf->nodes, gf->n_nodes, /*armed*/ true);
        ASSERT_EQ(plan.chains.size(), 1u);
        const router_chain_entry & e = plan.chains[0];
        EXPECT_EQ(e.weights, e.sum->src[0]);
        EXPECT_EQ(e.div->src[0], e.weights);
        EXPECT_EQ(e.div->src[1], e.clamp);
        EXPECT_EQ(e.clamp->src[0], e.sum);
        EXPECT_TRUE(plan.absorbed(e.sum));
        EXPECT_TRUE(plan.absorbed(e.clamp));
        EXPECT_FALSE(plan.absorbed(e.div));
        EXPECT_EQ(plan.fused_div(e.div), &e);

        std::vector<uint64_t>       fast_words, ref_words;
        std::vector<uint8_t>        fast_cls, ref_cls;
        uint64_t                    fast_struct = 0, ref_struct = 0;
        const uint64_t              hf =
            gaudi_pass_words_fast(gf->nodes, gf->n_nodes, fast_words, &fast_cls, &fast_struct, &plan);
        const uint64_t hr =
            gaudi_pass_words(gf->nodes, gf->n_nodes, ref_words, &ref_cls, &ref_struct, &plan);
        EXPECT_EQ(hf, hr);
        EXPECT_EQ(fast_words, ref_words);
        EXPECT_EQ(fast_struct, ref_struct);
        EXPECT_EQ(count_op_words(fast_cls), 1u) << "only the DIV node is folded for an absorbed chain";

        std::vector<uint64_t> full_words;
        std::vector<uint8_t>  full_cls;
        gaudi_pass_words_fast(gf->nodes, gf->n_nodes, full_words, &full_cls, nullptr, nullptr);
        EXPECT_EQ(count_op_words(full_cls), 3u) << "without the plan the full chain is folded";

        // Unarmed plan (knobs off): the chain is not absorbed.
        const router_chain_plan off = build_router_chain_plan(gf->nodes, gf->n_nodes, /*armed*/ false);
        EXPECT_TRUE(off.empty());
        ggml_free(ctx);
    }

    // second consumer on the CLAMP dst: no chain, the full graph is folded
    {
        ggml_init_params ip = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
        ggml_context *   ctx = ggml_init(ip);
        ASSERT_NE(ctx, nullptr);
        ggml_cgraph * gf  = ggml_new_graph(ctx);
        ggml_tensor * out = build_chain_with_second_consumer(ctx, gf, 1);
        (void) out;
        const router_chain_plan plan = build_router_chain_plan(gf->nodes, gf->n_nodes, /*armed*/ true);
        EXPECT_TRUE(plan.empty()) << "second consumer must refuse absorption";
        std::vector<uint64_t> words;
        std::vector<uint8_t>  cls;
        gaudi_pass_words_fast(gf->nodes, gf->n_nodes, words, &cls, nullptr, &plan);
        EXPECT_EQ(count_op_words(cls), 3u) << "the chain's three nodes are folded (the VIEW is skipped)";
        ggml_free(ctx);
    }
}
