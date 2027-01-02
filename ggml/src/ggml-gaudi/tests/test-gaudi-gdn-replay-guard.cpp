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

// test-gaudi-gdn-replay-guard.cpp — the GGML_OP_GATED_DELTA_NET supports_op
// replay guard.
//
// ggml_gated_delta_net_impl (ggml/src/ggml.c:6571) attaches the pending-token
// replay operands to the op node only in the replay branch (ggml.c:6631-6650):
// src[6] = pend_k, src[7] = pend_v, src[8] = pend_gb, src[9] = n_rep, with
// op_params[0] = K (1 for replay), op_params[1] = n_pend, op_params[2] = keep
// (ggml.c:6618, :6643-6644). ggml.c:6628-6630 asserts all four replay
// operands are present or all four are null. The non-replay callers pass all
// four as NULL (ggml_gated_delta_net at ggml.c:6680; delta-net-base.cpp:36),
// while the replay caller passes all four (src/models/delta-net-base.cpp:283).
//
// The backend's GDN dispatch reads only src[0..5] and op_params[0] (K), so a
// replay node with one new token (nt == 1) satisfies every other clause of
// the supports_op predicate and would be claimed, silently skipping the
// pending-token replay. The guard in ggml-gaudi.cpp's supports_op refuses any
// node with a non-null src[6..9].
//
// Non-vacuity: on the unpatched tree (88fbf15234) ReplayRefused fails for the
// nt == 1, head_size 64/128 cases below — every other clause of the GDN
// predicate holds (all f32, K == 1, nt == 1, state buffer null so the host
// check is vacuous, sv in {64, 128}, all shape and contiguity checks), so the
// unpatched supports_op returns TRUE. The non-replay positive control
// NonReplayDecodeStillClaimed passes both before and after the guard.
//
// Without a card the backend runs on the CI stub + mock launcher
// (GGML_GAUDI_FAKE; the same harness test-gaudi-cont-claim uses); if the stub
// module is not present next to the test binary the tests SKIP.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-gaudi.h"

#include "knob_env.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>

namespace {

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

// The CI stub + mock launcher: a fake device over an mmap pool. Set before
// the first ggml_backend_gaudi_init so the process-lifetime device probe sees
// it.
void arm_stub() {
    env_writer::setenv("GGML_GAUDI_FAKE", stub_module_path().c_str(), 1);
    env_writer::setenv("GGML_GAUDI_STUB_COMPUTE", "1", 1);
    env_writer::setenv("GGML_GAUDI_REQUIRE_DEVICE", "0", 1);
}

// The knobs the GDN supports_op branch consults (claim_delta_off /
// gdn_block_enabled) plus the debug bisect list, so the predicate answers as
// its defaults.
void unset_related_knobs() {
    env_writer::unsetenv("GGML_GAUDI_CLAIM_DELTA");
    env_writer::unsetenv("GGML_GAUDI_GDN_BLOCK");
    env_writer::unsetenv("GGML_GAUDI_CLAIM_OFF");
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
};

struct ctx_guard {
    ggml_context * ctx = nullptr;
    explicit ctx_guard(size_t ntensors = 256) {
        ggml_init_params ip = {
            ggml_tensor_overhead() * ntensors + ggml_graph_overhead(), nullptr, true,
        };
        ctx = ggml_init(ip);
    }
    ~ctx_guard() {
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
    ctx_guard(const ctx_guard &)            = delete;
    ctx_guard & operator=(const ctx_guard &) = delete;
};

// A GDN operand set satisfying every type/shape/contiguity clause of the GDN
// supports_op predicate in ggml-gaudi.cpp:
//   q,k {sv, hk, nt, 1}; v {sv, hv, nt, 1}; g,beta {1, hv, nt, 1};
//   state {sv, sv, hv, 1}; all f32 dense (contiguous rows and result).
struct gdn_ops {
    ggml_tensor * q;
    ggml_tensor * k;
    ggml_tensor * v;
    ggml_tensor * g;
    ggml_tensor * beta;
    ggml_tensor * state;
};

gdn_ops make_gdn_ops(ggml_context * ctx, int64_t sv, int64_t hk, int64_t hv, int64_t nt) {
    gdn_ops o{};
    o.q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sv, hk, nt, 1);
    o.k     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sv, hk, nt, 1);
    o.v     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sv, hv, nt, 1);
    o.g     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,  hv, nt, 1);
    o.beta  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,  hv, nt, 1);
    o.state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sv, sv, hv, 1);
    return o;
}

// Non-replay caller (delta-net-base.cpp:36): all four replay operands null.
ggml_tensor * make_non_replay(ggml_context * ctx, const gdn_ops & o) {
    return ggml_gated_delta_net_ext(ctx, o.q, o.k, o.v, o.g, o.beta, o.state,
                                    nullptr, nullptr, nullptr, nullptr, false);
}

// Replay caller (delta-net-base.cpp:283): n_pend pending tokens attached as
// src[6..9]: pend_k [S_k, H_k, n_pend, 1], pend_v [S_v, H_v, n_pend, 1],
// pend_gb [g0, H_v, 2*n_pend, 1], n_rep I32 [1].
ggml_tensor * make_replay(ggml_context * ctx, const gdn_ops & o, int64_t hk, int64_t hv,
                          int64_t n_pend, bool keep) {
    const int64_t sv = o.v->ne[0];
    ggml_tensor * pend_k  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sv, hk, n_pend, 1);
    ggml_tensor * pend_v  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sv, hv, n_pend, 1);
    ggml_tensor * pend_gb = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,  hv, 2 * n_pend, 1);
    ggml_tensor * n_rep   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    return ggml_gated_delta_net_ext(ctx, o.q, o.k, o.v, o.g, o.beta, o.state,
                                    pend_k, pend_v, pend_gb, n_rep, keep);
}

TEST(GaudiGdnReplayGuard, NonReplayDecodeStillClaimed) {
    unset_related_knobs();
    backend_guard g(/*stub*/ true);
    if (g.backend == nullptr) {
        GTEST_SKIP() << "no gaudi device 0 (no card and no stub module)";
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(g.backend);
    ASSERT_NE(dev, nullptr);

    ctx_guard     cg(256);
    ggml_context * ctx = cg.ctx;
    ASSERT_NE(ctx, nullptr);

    // Deployed decode geometry: head_size 128 and 64, with GQA head ratios
    // (hv a multiple of hk) and nt = 1.
    struct shape {
        int64_t sv, hk, hv;
    };
    const shape shapes[] = {
        { 128, 4, 4 },
        { 128, 2, 4 },
        { 64,  2, 4 },
    };
    for (const shape & s : shapes) {
        gdn_ops       o  = make_gdn_ops(ctx, s.sv, s.hk, s.hv, /*nt*/ 1);
        ggml_tensor * op = make_non_replay(ctx, o);
        ASSERT_EQ(op->op, GGML_OP_GATED_DELTA_NET);
        ASSERT_EQ(op->src[6], nullptr);
        ASSERT_EQ(op->src[9], nullptr);
        EXPECT_TRUE(ggml_backend_dev_supports_op(dev, op))
            << "non-replay decode GDN must stay claimable: sv=" << s.sv
            << " hk=" << s.hk << " hv=" << s.hv;
    }

    // Control: the token-axis gate still refuses prefill (nt > 1) on both
    // forms; a replay node with nt > 1 is refused too.
    {
        gdn_ops       o   = make_gdn_ops(ctx, 128, 4, 4, /*nt*/ 2);
        ggml_tensor * op  = make_non_replay(ctx, o);
        ggml_tensor * rep = make_replay(ctx, o, 4, 4, /*n_pend*/ 4, false);
        EXPECT_FALSE(ggml_backend_dev_supports_op(dev, op)) << "non-replay nt=2 refused";
        EXPECT_FALSE(ggml_backend_dev_supports_op(dev, rep)) << "replay nt=2 refused";
    }

    unset_related_knobs();
}

TEST(GaudiGdnReplayGuard, ReplayRefused) {
    unset_related_knobs();
    backend_guard g(/*stub*/ true);
    if (g.backend == nullptr) {
        GTEST_SKIP() << "no gaudi device 0 (no card and no stub module)";
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(g.backend);
    ASSERT_NE(dev, nullptr);

    ctx_guard     cg(512);
    ggml_context * ctx = cg.ctx;
    ASSERT_NE(ctx, nullptr);

    // RED before the guard: nt == 1 and every other predicate clause hold,
    // so the unpatched supports_op returns true for these replay nodes.
    struct shape {
        int64_t sv, hk, hv, n_pend;
        bool    keep;
    };
    const shape cases[] = {
        { 64,  2, 4, 4, false },
        { 128, 4, 4, 4, false },
        { 128, 2, 4, 4, true },
    };
    for (const shape & s : cases) {
        gdn_ops       o  = make_gdn_ops(ctx, s.sv, s.hk, s.hv, /*nt*/ 1);
        ggml_tensor * op = make_replay(ctx, o, s.hk, s.hv, s.n_pend, s.keep);
        ASSERT_EQ(op->op, GGML_OP_GATED_DELTA_NET);
        ASSERT_NE(op->src[6], nullptr);
        ASSERT_NE(op->src[7], nullptr);
        ASSERT_NE(op->src[8], nullptr);
        ASSERT_NE(op->src[9], nullptr);
        // op_params[0] = K, op_params[1] = n_pend, op_params[2] = keep.
        int32_t params[3] = { 0, 0, 0 };
        std::memcpy(params, op->op_params, sizeof(params));
        EXPECT_EQ(params[0], 1);
        EXPECT_EQ(params[1], s.n_pend);
        EXPECT_EQ(params[2], s.keep ? 1 : 0);
        EXPECT_FALSE(ggml_backend_dev_supports_op(dev, op))
            << "replay must be refused: sv=" << s.sv << " hk=" << s.hk
            << " hv=" << s.hv << " keep=" << s.keep;
    }

    // Each replay operand refuses on its own: the guard checks all four
    // indices (src[6..9]), not just pend_k. ggml_gated_delta_net_ext only
    // accepts all-four-or-none (ggml.c:6629), so detach the other three on
    // the created node's metadata (supports_op reads only the pointers).
    {
        gdn_ops       o  = make_gdn_ops(ctx, 128, 4, 4, /*nt*/ 1);
        ggml_tensor * op = make_replay(ctx, o, 4, 4, /*n_pend*/ 4, false);
        ggml_tensor * replay_src[4] = { op->src[6], op->src[7], op->src[8], op->src[9] };
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                op->src[6 + j] = (j == i) ? replay_src[j] : nullptr;
            }
            EXPECT_FALSE(ggml_backend_dev_supports_op(dev, op))
                << "replay operand src[" << (6 + i) << "] alone must be refused";
        }
        for (int j = 0; j < 4; j++) {
            op->src[6 + j] = replay_src[j];
        }
    }

    unset_related_knobs();
}

}  // namespace
