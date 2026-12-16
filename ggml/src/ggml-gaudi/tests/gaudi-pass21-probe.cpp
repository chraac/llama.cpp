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

// gaudi-pass21-probe.cpp — h1370: the model-free pass-row ladder on the batch
// carrier (scal pass, prepared-pass cache, host-page mailbox wait).
//
// One arm per process: the backend's knobs (GGML_GAUDI_PASS_CACHE, the batch
// chunk cap, the partition overrides) are process-lifetime statics, read once
// in the launcher constructor. The probe itself reads NO environment: every
// ladder axis is an existing knob set by the caller, and its own controls are
// argv flags.
//
//   ./gaudi-pass21-probe --ops N --k K --rows R --iters I --warmup W
//
// It builds ONE ggml graph holding N independent
//
//   y_i = rms_norm(x_i, eps) * w_i
//
// pairs. The shipped rms_norm×weight hold (GGML_GAUDI_RMS_NORM_SCALE, default
// ON) fuses each pair into ONE ggml_rms_norm_scale_f32 launch, and the batch
// carrier (GGML_GAUDI_BATCH, default ON) puts all N launches into ONE pass
// (the default pass cap is 256 chunks / 512 ops, far above this ladder). The
// graph is computed warmup + iters times with the same tensor addresses, so the
// L10 prepared-pass cache (GGML_GAUDI_PASS_CACHE=1) misses once and replays
// every later graph; PASS_CACHE=0 is the rebuild twin.
//
// What it prints (stdout, greppable):
//   [H1370 CFG]    ops k rows iters warmup nodes pairs
//   [H1370 CHECK]  checked mismatches max_abs max_rel ok=0|1
//   [H1370 PASS21] ops k rows iters warmup wall_med_us wall_mean_us wall_p10_us
//                  wall_p90_us wall_min_us wall_max_us ok=0|1
// The wall columns are the host duration of each measured graph_compute call
// (steady state: wait for pass k-1 + host key fold + submit of pass k). The
// PRIMARY measurement is the profiling CSV's `pass,batch,...` row
// (GGML_GAUDI_PROFILE=<csv>, a -DGGML_GAUDI_PROFILING=on build): its
// dur_us = submit -> wait of the one pass the graph submits, and its a/b/c
// fields are the pass's ops / chunks / staged bytes. `GGML_GAUDI_LAUNCH_TIMING=1`
// adds the mailbox host poll census and the L10 cache census at teardown;
// `GGML_GAUDI_SCAL_PASS_TIMING=1` adds the host prep/unit/tail split.
//
// Model-free; with no device it exits 2 (the card worker's gate, not a skip).

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-gaudi.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr float EPS = 1e-6f;

struct cfg {
    int     ops    = 1;
    int     k      = 5120;
    int     rows   = 1;
    int     iters  = 30;
    int     warmup = 5;
    bool    alt    = false;  // h1371: odd ops are the ggml_mul_f32 kernel (program-switch arm)
    bool    chain  = false;  // h1371: op i reads y_{i-1} (real dependency chain)
};

void usage(const char * argv0) {
    fprintf(stderr,
            "usage: %s [--ops N] [--k K] [--rows R] [--iters I] [--warmup W] [--alt] [--chain]\n"
            "  builds one graph of N fused rms_norm_scale_f32 launches (y = rms_norm(x)*w)\n"
            "  and computes it warmup+iters times on the Gaudi backend.\n"
            "  --ops 0   empty graph (no nodes, no pass)\n"
            "  --alt     alternate fused rms_norm_scale_f32 and plain mul_f32 launches\n"
            "  --chain   op i consumes y_{i-1} (dependency chain; not with --alt)\n",
            argv0);
}

bool parse_int(const char * s, int & out) {
    if (s == nullptr || s[0] == '\0') {
        return false;
    }
    char * end = nullptr;
    const long v = strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < -2147483647L || v > 2147483647L) {
        return false;
    }
    out = (int) v;
    return true;
}

double pct_of(const std::vector<double> & v, double p) {
    if (v.empty()) {
        return -1.0;
    }
    std::vector<double> s = v;
    std::sort(s.begin(), s.end());
    size_t i = (size_t) (p * (double) (s.size() - 1) + 0.5);
    if (i >= s.size()) {
        i = s.size() - 1;
    }
    return s[i];
}

// deterministic [-2, 2) x and [0.5, 1.5) w, distinct per op so a swapped or
// duplicated operand shows up in the reference check
void fill_vec(std::vector<float> & v, uint32_t seed, float lo, float span) {
    for (auto & f : v) {
        seed = seed * 1664525u + 1013904223u;
        f    = lo + (float) (seed >> 8) * (1.0f / 16777216.0f) * span;
    }
}

}  // namespace

int main(int argc, char ** argv) {
    cfg c;
    for (int i = 1; i < argc; ++i) {
        const char * a = argv[i];
        if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
            usage(argv[0]);
            return 0;
        }
        if (strcmp(a, "--alt") == 0) {
            c.alt = true;
            continue;
        }
        if (strcmp(a, "--chain") == 0) {
            c.chain = true;
            continue;
        }
        int * dst = nullptr;
        if (strcmp(a, "--ops") == 0) {
            dst = &c.ops;
        } else if (strcmp(a, "--k") == 0) {
            dst = &c.k;
        } else if (strcmp(a, "--rows") == 0) {
            dst = &c.rows;
        } else if (strcmp(a, "--iters") == 0) {
            dst = &c.iters;
        } else if (strcmp(a, "--warmup") == 0) {
            dst = &c.warmup;
        }
        if (dst == nullptr || i + 1 >= argc || !parse_int(argv[i + 1], *dst)) {
            fprintf(stderr, "[H1370 FAIL] bad argument '%s'\n", a);
            usage(argv[0]);
            return 2;
        }
        ++i;
    }
    if (c.ops < 0 || c.ops > 64 || c.k < 64 || c.k > 65536 || (c.k % 64) != 0 || c.rows < 1 || c.rows > 4096 ||
        c.iters < 1 || c.iters > 10000 || c.warmup < 0 || c.warmup > 10000 || (c.alt && c.chain)) {
        fprintf(stderr,
                "[H1370 FAIL] out of range: ops=%d (0..64) k=%d (64..65536, %%64==0) rows=%d (1..4096) "
                "iters=%d (1..10000) warmup=%d (0..10000) alt=%d chain=%d\n",
                c.ops, c.k, c.rows, c.iters, c.warmup, (int) c.alt, (int) c.chain);
        return 2;
    }

    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        fprintf(stderr, "[H1370 FAIL] no Gaudi device (ggml_backend_gaudi_init returned null)\n");
        return 2;
    }
    ggml_backend_dev_t         dev  = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    if (buft == nullptr) {
        fprintf(stderr, "[H1370 FAIL] no Gaudi device buffer type\n");
        ggml_backend_free(backend);
        return 2;
    }

    const size_t mem_size = ggml_tensor_overhead() * (size_t) (4 * c.ops + 64) + ggml_graph_overhead();
    struct ggml_init_params ip = {
        /*.mem_size   =*/ mem_size,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        fprintf(stderr, "[H1370 FAIL] ggml_init(%zu) failed\n", mem_size);
        ggml_backend_free(backend);
        return 2;
    }

    std::vector<ggml_tensor *>  tx(c.ops, nullptr), tw(c.ops, nullptr), ty(c.ops, nullptr);
    std::vector<std::vector<float>> xv(c.ops), wv(c.ops);
    for (int i = 0; i < c.ops; ++i) {
        if (!c.chain || i == 0) {
            tx[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.k, c.rows);
            char nm[32];
            snprintf(nm, sizeof(nm), "x_%d", i);
            ggml_set_name(tx[i], nm);
        }
        tw[i] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.k);
        char nm[32];
        snprintf(nm, sizeof(nm), "w_%d", i);
        ggml_set_name(tw[i], nm);
        ggml_tensor * in = nullptr;
        if (c.chain) {
            in = i == 0 ? tx[0] : ty[i - 1];
        } else {
            in = tx[i];
        }
        if (c.alt && (i & 1)) {
            // h1371: alternating program arm -- plain ggml_mul_f32 launch on the
            // same shape and item count as the fused norm launch
            ty[i] = ggml_mul(ctx, in, tw[i]);
        } else {
            ggml_tensor * n = ggml_rms_norm(ctx, in, EPS);
            ty[i]            = ggml_mul(ctx, n, tw[i]);
        }
        snprintf(nm, sizeof(nm), "y_%d", i);
        ggml_set_name(ty[i], nm);
        if (!c.chain || i == 0) {
            xv[i].resize((size_t) c.k * (size_t) c.rows);
            fill_vec(xv[i], 12345u + (uint32_t) i * 101u, -2.0f, 4.0f);
        }
        wv[i].resize((size_t) c.k);
        fill_vec(wv[i], 999u + (uint32_t) i * 103u, 0.5f, 1.0f);
    }

    ggml_backend_buffer_t buf = nullptr;
    if (c.ops > 0) {
        buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (buf == nullptr) {
            fprintf(stderr, "[H1370 FAIL] tensor allocation failed\n");
            ggml_free(ctx);
            ggml_backend_free(backend);
            return 2;
        }
        for (int i = 0; i < c.ops; ++i) {
            if (tx[i] != nullptr) {
                ggml_backend_tensor_set(tx[i], xv[i].data(), 0, ggml_nbytes(tx[i]));
            }
            ggml_backend_tensor_set(tw[i], wv[i].data(), 0, ggml_nbytes(tw[i]));
        }
    }

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    for (int i = 0; i < c.ops; ++i) {
        ggml_build_forward_expand(gf, ty[i]);
    }
    // Proof that the graph is the fused pattern the ladder assumes: every pair
    // is [RMS_NORM, MUL(rms_out, w)] in that order, so the backend's one-node
    // hold turns each pair into ONE ggml_rms_norm_scale_f32 launch. --alt makes
    // the odd ops a single MUL node (the ggml_mul_f32 program); --chain makes
    // op i consume y_{i-1}.
    int pairs_ok = 0;
    const int n_nodes = ggml_graph_n_nodes(gf);
    int node_i = 0;
    bool struct_ok = true;
    for (int i = 0; i < c.ops && struct_ok; ++i) {
        ggml_tensor * in = c.chain ? (i == 0 ? tx[0] : ty[i - 1]) : tx[i];
        if (c.alt && (i & 1)) {
            if (node_i >= n_nodes) {
                struct_ok = false;
                break;
            }
            ggml_tensor * m = ggml_graph_node(gf, node_i++);
            if (!(m == ty[i] && m->op == GGML_OP_MUL && m->src[0] == in && m->src[1] == tw[i])) {
                struct_ok = false;
            }
        } else {
            if (node_i + 1 >= n_nodes) {
                struct_ok = false;
                break;
            }
            ggml_tensor * n = ggml_graph_node(gf, node_i++);
            ggml_tensor * y = ggml_graph_node(gf, node_i++);
            if (n->op == GGML_OP_RMS_NORM && y->op == GGML_OP_MUL && y == ty[i] && n->src[0] == in &&
                y->src[0] == n && y->src[1] == tw[i]) {
                pairs_ok++;
            } else {
                struct_ok = false;
            }
        }
    }
    if (node_i != n_nodes) {
        struct_ok = false;
    }
    const int pairs_want = c.alt ? (c.ops + 1) / 2 : c.ops;
    printf("[H1370 CFG] ops=%d k=%d rows=%d iters=%d warmup=%d nodes=%d pairs=%d alt=%d chain=%d\n", c.ops, c.k,
           c.rows, c.iters, c.warmup, n_nodes, pairs_ok, (int) c.alt, (int) c.chain);
    fflush(stdout);
    if (!struct_ok || pairs_ok != pairs_want) {
        fprintf(stderr, "[H1370 FAIL] graph is not the expected %d launch(es) (nodes=%d pairs=%d alt=%d chain=%d)\n",
                pairs_want, n_nodes, pairs_ok, (int) c.alt, (int) c.chain);
        if (buf != nullptr) {
            ggml_backend_buffer_free(buf);
        }
        ggml_free(ctx);
        ggml_backend_free(backend);
        return 2;
    }

    using clk = std::chrono::steady_clock;
    const auto us_between = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::micro>(b - a).count();
    };

    int status_ok = 1;
    for (int i = 0; i < c.warmup; ++i) {
        const enum ggml_status st = ggml_backend_graph_compute(backend, gf);
        if (st != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "[H1370 FAIL] warmup graph_compute %d failed (status %d)\n", i, (int) st);
            status_ok = 0;
            break;
        }
    }
    std::vector<double> wall;
    wall.reserve((size_t) c.iters);
    if (status_ok) {
        for (int i = 0; i < c.iters; ++i) {
            const clk::time_point t0 = clk::now();
            const enum ggml_status st = ggml_backend_graph_compute(backend, gf);
            const clk::time_point t1 = clk::now();
            if (st != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "[H1370 FAIL] timed graph_compute %d failed (status %d)\n", i, (int) st);
                status_ok = 0;
                break;
            }
            wall.push_back(us_between(t0, t1));
        }
        // retire the last pass immediately (end_graph defers it), so its pass
        // row does not absorb a host delay before the output read
        ggml_backend_synchronize(backend);
    }

    // Output check against a CPU reference on every element of every op.
    size_t checked = 0, mismatches = 0;
    double max_abs = 0.0, max_rel = 0.0;
    if (status_ok) {
        std::vector<float> chain_in;
        if (c.chain && c.ops > 0) {
            chain_in = xv[0];
        }
        for (int i = 0; i < c.ops && status_ok; ++i) {
            std::vector<float> got((size_t) c.k * (size_t) c.rows, 0.0f);
            ggml_backend_tensor_get(ty[i], got.data(), 0, ggml_nbytes(ty[i]));
            const std::vector<float> & x = c.chain ? chain_in : xv[i];
            const std::vector<float> & w = wv[i];
            const bool                 mul_only   = c.alt && (i & 1);
            std::vector<float>         next_ref(c.chain ? x.size() : 0, 0.0f);
            for (int r = 0; r < c.rows; ++r) {
                const float *    xr  = x.data() + (size_t) r * (size_t) c.k;
                const float *    gr  = got.data() + (size_t) r * (size_t) c.k;
                float *          nr  = c.chain ? next_ref.data() + (size_t) r * (size_t) c.k : nullptr;
                double           inv = 1.0;
                if (!mul_only) {
                    double ss = 0.0;
                    for (int k = 0; k < c.k; ++k) {
                        ss += (double) xr[k] * (double) xr[k];
                    }
                    inv = 1.0 / std::sqrt(ss / (double) c.k + (double) EPS);
                }
                for (int k = 0; k < c.k; ++k) {
                    const double want = (double) xr[k] * inv * (double) w[k];
                    if (nr != nullptr) {
                        nr[k] = (float) want;
                    }
                    const double d   = std::fabs((double) gr[k] - want);
                    const double rel = d / std::max(1.0, std::fabs(want));
                    if (!std::isfinite((double) gr[k]) || d > 2e-3 + 2e-3 * std::fabs(want)) {
                        mismatches++;
                    }
                    if (d > max_abs) {
                        max_abs = d;
                    }
                    if (rel > max_rel) {
                        max_rel = rel;
                    }
                    checked++;
                }
            }
            if (c.chain) {
                chain_in.swap(next_ref);
            }
        }
    }
    const bool ok = status_ok && mismatches == 0 && checked == (size_t) c.ops * (size_t) c.k * (size_t) c.rows;
    printf("[H1370 CHECK] checked=%zu mismatches=%zu max_abs=%.3g max_rel=%.3g ok=%d\n", checked, mismatches,
           max_abs, max_rel, ok ? 1 : 0);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);  // teardown: flushes the last pass + prints timing/census
    const double mean = wall.empty() ? -1.0 : [&] {
        double s = 0.0;
        for (double v : wall) {
            s += v;
        }
        return s / (double) wall.size();
    }();
    const double p50 = pct_of(wall, 0.50);
    const double p10 = pct_of(wall, 0.10);
    const double p90 = pct_of(wall, 0.90);
    double       wmin = wall.empty() ? -1.0 : *std::min_element(wall.begin(), wall.end());
    double       wmax = wall.empty() ? -1.0 : *std::max_element(wall.begin(), wall.end());
    printf("[H1370 PASS21] ops=%d k=%d rows=%d iters=%d warmup=%d wall_med_us=%.2f wall_mean_us=%.2f "
           "wall_p10_us=%.2f wall_p90_us=%.2f wall_min_us=%.2f wall_max_us=%.2f ok=%d\n",
           c.ops, c.k, c.rows, c.iters, c.warmup, p50, mean, p10, p90, wmin, wmax, ok ? 1 : 0);
    fflush(stdout);
    return ok ? 0 : 1;
}
