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

// test-gaudi-router-fused-twin.cpp — h1451 Stage B host twin for the fused
// router body kernels/router_norm_f32_exact_gaudi2.c.
//
// The KERNEL SOURCE itself is compiled on the host with the TPC intrinsics
// swapped for the 64-lane scalar loops in h1441-host-twin-shim.h (same source,
// same index-space / descriptor walk), under -ffp-contract=off, and compared
// bitwise (all 32 bits per lane) with the composition of the three CPU
// contracts the Stage A twin pins (tests/test-gaudi-router-exact-twin.cpp):
//
//   SUM_ROWS : sequential binary64 accumulation then (float) cast
//              (ggml-cpu/vec.h:1685-1695; runtime-n noinline loop so GCC keeps
//              the shipped `vaddsd acc, x_new` NaN-payload rule)
//   CLAMP    : MAX(MIN(x, max), min), (ggml-cpu/ops.cpp:6236 + ggml-impl.h)
//   DIV      : z[i] = x[i] / y[0] (ggml-cpu/binary-ops.cpp:21-23)
//
// The reference is sum -> clamp -> divide on the eight weights, each stage the
// same transcribed contract as the Stage A twin.
//
// Coverage (default smoke; H1451_FULL_SWEEP=1 widens the adversarial counts):
//   - targeted adversarial eight-tuples: every special in every lane paired
//     with every other special (1.0 elsewhere), the final-cast ties, subnormal
//     sums, cancellation chains, inf/NaN payload combinations, sums straddling
//     the router floor 2^-14 (2^-14 - 1 ulp, 2^-14, 2^-14 + 1 ulp, negative,
//     two halves summing to exactly 2^-14), sums overflowing the f32 cast to
//     +-inf (four FLT_MAX weights: the binary64 sum is finite, the cast is
//     inf), sums underflowing to subnormal/zero, and mixed-sign / magnitude
//     spreads;
//   - the same tuples under non-router CLAMP bounds (pass-through -inf/+inf,
//     [0,1], [1,2], [-inf,+0]) to exercise the scalar bound operands;
//   - generated adversarial tuples (200k smoke / 2M full; the Stage A SUM_ROWS
//     generator's ten modes);
//   - a single-weight bit-pattern sweep: every 4096th f32 bit pattern
//     (1,048,576 cases smoke; every 1024th = 4M full) placed in a rotating
//     lane with the other seven weights zero, under the router bounds — the
//     fused analogue of the Stage A DIV smoke's 4096-strided dividend sweep;
//   - planted faults, one per stage, each compared with the same comparator:
//       sum   : f32 accumulation instead of binary64
//       clamp : wrong bound (min 0 instead of 2^-14)
//       div   : truncated quotient (toward zero) instead of RNE
//       lanes : reversed output lanes (wrong lane order)
//     plus the healthy kernel is asserted to match the reference on each
//     fault's cases, so a fault that "dies" only because the kernel is broken
//     does not count as a rejection.
//
// Host-only: no card, no backend, no ggml.

#include "h1441-host-twin-shim.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#define GAUDI_H1441_HOST_TWIN 1

#define main h1451_router_norm_fused_main
#include "../kernels/router_norm_f32_exact_gaudi2.c"
#undef main

namespace {

float from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint32_t to_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

// ---------------------------------------------------------------------------
// CPU references (transcribed from ggml-cpu, identical to the Stage A twin)
// ---------------------------------------------------------------------------

// ggml-cpu/ops.cpp:6236: dst_ptr[i] = MAX(MIN(src0_ptr[i], max), min)
// ggml-impl.h:36,40: MIN(a,b) ((a)<(b)?(a):(b)); MAX(a,b) ((a)>(b)?(a):(b))
uint32_t clamp_cpu(uint32_t xb, uint32_t mnb, uint32_t mxb) {
    const float x  = from_bits(xb);
    const float mn = from_bits(mnb);
    const float mx = from_bits(mxb);
    const float y  = (x < mx) ? x : mx;
    const float z  = (y > mn) ? y : mn;
    return to_bits(z);
}

// ggml-cpu/binary-ops.cpp:21-23: z[i] = op_div(x[i], y[0]) = x[i] / y[0]
uint32_t div_cpu(uint32_t ab, uint32_t bb) {
    const float a = from_bits(ab);
    const float b = from_bits(bb);
    return to_bits(a / b);
}

// ggml-cpu/vec.h:1685-1695: sequential double accumulation, cast to f32.
// Runtime-n noinline + volatile n keeps GCC from unrolling to the inverted
// `addsd x_new, acc` operand order (same rule as the Stage A twin).
__attribute__((noinline)) void sum_vec_cpu_runtime(int n, float * s, const float * x) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += (double) x[i];
    }
    *s = (float) sum;
}

uint32_t sum_cpu(const uint32_t * xb) {
    float        x[8];
    float        s = 0.0f;
    volatile int n = 8;
    for (int i = 0; i < 8; ++i) {
        x[i] = from_bits(xb[i]);
    }
    sum_vec_cpu_runtime(n, &s, x);
    return to_bits(s);
}

// The frozen composition contract: SUM_ROWS -> CLAMP -> DIV.
void router_ref(const uint32_t * xb, uint32_t mnb, uint32_t mxb, uint32_t * out) {
    const uint32_t sum     = sum_cpu(xb);
    const uint32_t clamped = clamp_cpu(sum, mnb, mxb);
    for (int i = 0; i < 8; ++i) {
        out[i] = div_cpu(xb[i], clamped);
    }
}

// ---------------------------------------------------------------------------
// kernel call wrapper (same descriptor form the dispatch emits)
// ---------------------------------------------------------------------------

const int kOffZero[5] = { 0, 0, 0, 0, 0 };
const int kOneItem[5] = { 1, 1, 1, 1, 1 };

void call_fused(const uint32_t * xb, uint32_t mnb, uint32_t mxb, uint32_t * outb) {
    float in[8];
    float out[8] = { 0.0f };
    for (int i = 0; i < 8; ++i) {
        in[i] = from_bits(xb[i]);
    }
    float mn = from_bits(mnb);
    float mx = from_bits(mxb);

    h1441_host_tensor ti = { in, { 8, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };
    h1441_host_tensor tm = { &mn, { 1, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };
    h1441_host_tensor tx = { &mx, { 1, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };
    h1441_host_tensor to = { out, { 8, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };
    h1441_host::set_index_space(kOffZero, kOneItem);
    h1451_router_norm_fused_main(&ti, &tm, &tx, &to, nullptr, nullptr, nullptr);
    for (int i = 0; i < 8; ++i) {
        outb[i] = to_bits(out[i]);
    }
}

// ---------------------------------------------------------------------------
// comparison + parallel sweep harness
// ---------------------------------------------------------------------------

struct sweep_acc {
    std::atomic<size_t> cases{ 0 };
    std::atomic<size_t> lanes{ 0 };
    std::atomic<size_t> mismatches{ 0 };
    std::mutex          mu;
    std::string         first;

    static std::string hex(uint32_t v) {
        char b[16];
        std::snprintf(b, sizeof(b), "%08x", v);
        return b;
    }

    void note_mismatch(size_t idx, const uint32_t * xb, uint32_t mnb, uint32_t mxb, const uint32_t * got,
                       const uint32_t * want, int lane) {
        mismatches.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(mu);
        if (first.empty()) {
            char b[512];
            std::snprintf(b, sizeof(b),
                          "case %zu lane %d mn=%08x mx=%08x: got=%08x want=%08x | x=[%08x %08x %08x %08x "
                          "%08x %08x %08x %08x]",
                          idx, lane, mnb, mxb, got[lane], want[lane], xb[0], xb[1], xb[2], xb[3], xb[4], xb[5],
                          xb[6], xb[7]);
            first = b;
        }
    }
};

unsigned n_threads() {
    const unsigned hc = std::thread::hardware_concurrency();
    return hc == 0 ? 1u : hc;
}

// Run `n` deterministic cases. `gen(idx, xb, mnb, mxb)` fills the eight weights
// and the clamp bounds; a case is 8 lanes. Work is split into chunks across the
// hardware threads (the host shim's index space is thread_local).
template <typename Gen>
void run_cases(size_t n, Gen gen, sweep_acc & acc, size_t chunk = 256) {
    const size_t         nchunks = (n + chunk - 1) / chunk;
    std::atomic<size_t>  next{ 0 };
    const unsigned       nt = (unsigned) std::min<size_t>(n_threads(), nchunks == 0 ? 1 : nchunks);
    std::vector<std::thread> th;
    for (unsigned t = 0; t < nt; ++t) {
        th.emplace_back([&] {
            for (;;) {
                const size_t c = next.fetch_add(1);
                if (c >= nchunks) {
                    break;
                }
                const size_t base = c * chunk;
                const size_t len  = std::min<size_t>(chunk, n - base);
                for (size_t k = 0; k < len; ++k) {
                    const size_t idx = base + k;
                    uint32_t     xb[8];
                    uint32_t     mnb = 0, mxb = 0;
                    gen(idx, xb, mnb, mxb);
                    uint32_t got[8], want[8];
                    call_fused(xb, mnb, mxb, got);
                    router_ref(xb, mnb, mxb, want);
                    for (int l = 0; l < 8; ++l) {
                        if (got[l] != want[l]) {
                            acc.note_mismatch(idx, xb, mnb, mxb, got, want, l);
                        }
                    }
                    acc.cases.fetch_add(1, std::memory_order_relaxed);
                    acc.lanes.fetch_add(8, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto & t : th) {
        t.join();
    }
}

// ---------------------------------------------------------------------------
// tuple generators
// ---------------------------------------------------------------------------

void splitmix64(uint64_t & state, uint64_t & out) {
    state += 0x9e3779b97f4a7c15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    out = z ^ (z >> 31);
}

// deterministic adversarial tuple generator (the Stage A SUM_ROWS modes)
void make_sum_tuple(uint64_t idx, uint32_t xb[8]) {
    uint64_t s = idx * 0xd1b54a32d192ed03ull + 0x1145141919810ull;
    auto     nxt = [&] {
        uint64_t v;
        splitmix64(s, v);
        return v;
    };
    const uint32_t sps[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007fffffu, 0x807fffffu,
        0x00800000u, 0x80800000u, 0x3f800000u, 0xbf800000u, 0x7f7fffffu, 0xff7fffffu,
        0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00000u, 0x7fc12345u, 0xffc12345u,
        0x7f800001u, 0xff800001u,
    };
    const uint32_t ns = (uint32_t) (sizeof(sps) / sizeof(sps[0]));
    const uint32_t mode = (uint32_t) (idx % 10);
    for (int i = 0; i < 8; ++i) {
        uint64_t r = nxt();
        if (mode == 0) {
            xb[i] = sps[(r >> 8) % ns];
        } else if (mode == 1) {
            xb[i] = ((uint32_t) (r >> 32) & 0x80000000u) | 0x3f800000u | ((uint32_t) r & 0x7fffffu);
        } else if (mode == 2) {
            xb[i] = ((uint32_t) (r >> 32) & 0x80000000u) | ((uint32_t) r & 0x7fffffu);
        } else if (mode == 3) {
            const uint32_t e = 1u + (uint32_t) ((r >> 33) % 254u);
            xb[i] = ((uint32_t) (r >> 32) & 0x80000000u) | (e << 23) | ((uint32_t) r & 0x7fffffu);
        } else if (mode == 4) {
            const uint64_t r2 = nxt();
            const uint32_t e  = (i & 1) ? (uint32_t) (1 + ((r2 >> 8) % 140)) : 127u;
            xb[i] = ((uint32_t) (r >> 32) & 0x80000000u) | (e << 23) | ((uint32_t) r & 0x7fffffu);
        } else if (mode == 5) {
            xb[i] = (i == 1) ? (xb[0] ^ 0x80000000u)
                             : (((uint32_t) (r >> 32) & 0x80000000u) |
                                ((1u + (uint32_t) ((r >> 33) % 254u)) << 23) | ((uint32_t) r & 0x7fffffu));
        } else {
            xb[i] = (uint32_t) r;
        }
    }
    if (mode == 5) {
        const uint32_t m = ((xb[0] & 0x7fffffu) + (uint32_t) (nxt() % 8u)) & 0x7fffffu;
        xb[1]            = (xb[0] & 0x807fffffu) ^ 0x80000000u;
        xb[1]            = (xb[1] & 0xff800000u) | m;
    }
}

std::vector<uint32_t> router_specials() {
    return {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x00000002u, 0x80000002u,
        0x00400000u, 0x80400000u, 0x007fffffu, 0x807fffffu, 0x00800000u, 0x80800000u,
        0x00800001u, 0x80800001u, 0x33800000u, 0xb3800000u, 0x3f000000u, 0xbf000000u,
        0x3f800000u, 0xbf800000u, 0x3f800001u, 0xbf800001u, 0x40000000u, 0xc0000000u,
        0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00000u,
        0x7fc12345u, 0xffc12345u, 0x7f800001u, 0xff800001u,
    };
}

// All targeted tuples: each special in every lane paired with every other
// special (1.0 elsewhere), plus explicit boundary / tie / overflow /
// underflow / clamp-straddling / mixed-sign tuples.
std::vector<std::array<uint32_t, 8>> targeted_tuples() {
    std::vector<std::array<uint32_t, 8>> out;
    const std::vector<uint32_t>          sp = router_specials();
    for (int i = 0; i < 8; ++i) {
        for (size_t a = 0; a < sp.size(); ++a) {
            for (size_t b = 0; b < sp.size(); ++b) {
                std::array<uint32_t, 8> x = { 0x3f800000u, 0x3f800000u, 0x3f800000u, 0x3f800000u,
                                              0x3f800000u, 0x3f800000u, 0x3f800000u, 0x3f800000u };
                x[(size_t) i]             = sp[a];
                x[(size_t) ((i + 1) % 8)] = sp[b];
                out.push_back(x);
            }
        }
    }
    auto put = [&](std::array<uint32_t, 8> x) { out.push_back(x); };

    // --- router floor 2^-14 = 0x38800000: sums below / at / above ----------
    put({ 0x387fffffu, 0, 0, 0, 0, 0, 0, 0 });  // just below the floor
    put({ 0x38800000u, 0, 0, 0, 0, 0, 0, 0 });  // exactly the floor
    put({ 0x38800001u, 0, 0, 0, 0, 0, 0, 0 });  // just above
    put({ 0xb87fffffu, 0, 0, 0, 0, 0, 0, 0 });  // negative, below the floor
    put({ 0xb8800000u, 0, 0, 0, 0, 0, 0, 0 });  // negative of the floor
    put({ 0x38000000u, 0x38000000u, 0, 0, 0, 0, 0, 0 });  // two halves sum to the floor
    put({ 0x38000000u, 0x38000000u, 0x00000001u, 0, 0, 0, 0, 0 });  // floor + 1 subnormal ulp
    put({ 0x38000000u, 0x38000000u, 0x80000001u, 0, 0, 0, 0, 0 });  // floor - 1 subnormal ulp
    put({ 0x38000001u, 0x38000001u, 0, 0, 0, 0, 0, 0 });  // just above via two halves
    put({ 0x3f800000u, 0xbf800000u, 0x38800000u, 0, 0, 0, 0, 0 });  // cancellation + floor
    put({ 0x7f7fffffu, 0xff7fffffu, 0x38800000u, 0, 0, 0, 0, 0 });
    // negative sum that cancels to a tiny negative value -> clamped to floor
    put({ 0x00000001u, 0x80000002u, 0, 0, 0, 0, 0, 0 });

    // --- the f32 sum cast overflows to +-inf (the binary64 sum is finite) ---
    put({ 0x7f7fffffu, 0x7f7fffffu, 0x7f7fffffu, 0x7f7fffffu, 0, 0, 0, 0 });
    put({ 0xff7fffffu, 0xff7fffffu, 0xff7fffffu, 0xff7fffffu, 0, 0, 0, 0 });
    put({ 0x7f7fffffu, 0x7f7fffffu, 0xff7fffffu, 0xff7fffffu, 0x7f7fffffu, 0x7f7fffffu, 0, 0 });
    // cancellation leaves a finite result after a near-overflow intermediate
    put({ 0x7f7fffffu, 0x7f7fffffu, 0xff7fffffu, 0x3f800000u, 0, 0, 0, 0 });

    // --- the f32 sum cast underflows / lands subnormal ----------------------
    put({ 0x00000001u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00000001u,
          0x00000001u });  // 8 * 2^-149
    put({ 0x80000001u, 0x80000001u, 0x80000001u, 0x80000001u, 0, 0, 0, 0 });
    put({ 0x00000001u, 0x80000001u, 0x00000001u, 0x80000001u, 0, 0, 0, 0 });  // cancels to +0
    put({ 0x00000001u, 0x00000002u, 0x00000003u, 0x00000004u, 0x00000005u, 0x00000006u, 0x00000007u,
          0x00000008u });  // subnormal ramp
    put({ 0x007fffffu, 0x00000001u, 0, 0, 0, 0, 0, 0 });  // subnormal carry to min normal

    // --- final-cast ties (1 + 2^-24 is an exact tie -> even 1.0) ------------
    put({ 0x3f800000u, 0x33800000u, 0, 0, 0, 0, 0, 0 });
    put({ 0x3f800000u, 0x33800000u, 0x33800000u, 0, 0, 0, 0, 0 });
    put({ 0x3f800000u, 0x33800000u, 0x33800000u, 0x33800000u, 0, 0, 0, 0 });
    put({ 0x3f800000u, 0xb3800000u, 0, 0, 0, 0, 0, 0 });  // tie below 1.0

    // --- mixed signs and magnitudes / cancellation chains -------------------
    put({ 0x3f800000u, 0xbf800000u, 0x3f800000u, 0xbf800000u, 0, 0, 0, 0 });
    put({ 0x7f7fffffu, 0xff7fffffu, 0x7f7fffffu, 0xff7fffffu, 0, 0, 0, 0 });
    put({ 0x7f000000u, 0x80000001u, 0x80000001u, 0x00000001u, 0, 0, 0, 0 });
    put({ 0x4b000001u, 0x00000001u, 0x00000001u, 0x00000001u, 0, 0, 0, 0 });
    put({ 0x7f800000u, 0xff800000u, 0x7fc12345u, 0, 0, 0, 0, 0 });
    put({ 0x7f800000u, 0x7f800000u, 0xff800000u, 0x7fc12345u, 0, 0, 0, 0 });
    // a NaN summing with a NaN: the accumulator's (first) quieted payload wins
    put({ 0x3f800000u, 0x7f800002u, 0, 0, 0, 0, 0, 0 });
    put({ 0x7fc12345u, 0xffc54321u, 0, 0, 0, 0, 0, 0 });
    // all-distinct lanes so lane order / broadcast mistakes are visible
    put({ 0x3f800000u, 0x40000000u, 0x40400000u, 0x40800000u, 0x40a00000u, 0x40c00000u, 0x40e00000u,
          0x41000000u });
    return out;
}

const std::vector<std::pair<uint32_t, uint32_t>> & bound_pairs() {
    static const std::vector<std::pair<uint32_t, uint32_t>> b = {
        { 0x38800000u, 0x7f800000u },  // router: 2^-14, +inf
        { 0xff800000u, 0x7f800000u },  // pass-through: -inf, +inf
        { 0x00000000u, 0x3f800000u },  // [0, 1]
        { 0x3f800000u, 0x40000000u },  // [1, 2]
        { 0xff800000u, 0x00000000u },  // [-inf, +0]
    };
    return b;
}

// ---------------------------------------------------------------------------
// planted fault functions (one per stage)
// ---------------------------------------------------------------------------

// sum stage: f32 accumulation instead of the CPU's binary64 accumulator.
uint32_t sum_fault_f32_bits(const uint32_t * xb) {
    float sum = 0.0f;
    for (int i = 0; i < 8; ++i) {
        sum += from_bits(xb[i]);
    }
    return to_bits(sum);
}

// div stage: truncated quotient (toward zero) instead of RNE.
uint32_t div_fault_trunc(uint32_t ab, uint32_t bb) {
    const double a = (double) from_bits(ab);
    const double b = (double) from_bits(bb);
    const double q = a / b;
    float        r = (float) q;
    if (std::isfinite(q) && std::isfinite(r) && std::fabs((double) r) > std::fabs(q)) {
        r = std::nextafterf(r, 0.0f);
    }
    return to_bits(r);
}

void router_fault_sum_f32(const uint32_t * xb, uint32_t mnb, uint32_t mxb, uint32_t * out) {
    const uint32_t c = clamp_cpu(sum_fault_f32_bits(xb), mnb, mxb);
    for (int i = 0; i < 8; ++i) {
        out[i] = div_cpu(xb[i], c);
    }
}

void router_fault_clamp_bound(const uint32_t * xb, uint32_t /*mnb*/, uint32_t mxb, uint32_t * out) {
    const uint32_t c = clamp_cpu(sum_cpu(xb), 0x00000000u /* wrong bound: min 0 */, mxb);
    for (int i = 0; i < 8; ++i) {
        out[i] = div_cpu(xb[i], c);
    }
}

void router_fault_div_trunc(const uint32_t * xb, uint32_t mnb, uint32_t mxb, uint32_t * out) {
    const uint32_t c = clamp_cpu(sum_cpu(xb), mnb, mxb);
    for (int i = 0; i < 8; ++i) {
        out[i] = div_fault_trunc(xb[i], c);
    }
}

void router_fault_lane_order(const uint32_t * xb, uint32_t mnb, uint32_t mxb, uint32_t * out) {
    uint32_t want[8];
    router_ref(xb, mnb, mxb, want);
    for (int i = 0; i < 8; ++i) {
        out[i] = want[7 - i];  // reversed output lanes
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

TEST(GaudiRouterFusedTwin, TargetedAndBoundsMatchComposition) {
    const std::vector<std::array<uint32_t, 8>> tuples = targeted_tuples();
    const auto &                               bounds = bound_pairs();
    const size_t                               n      = tuples.size() * bounds.size();
    sweep_acc                                  acc;
    run_cases(
        n,
        [&](size_t idx, uint32_t * xb, uint32_t & mnb, uint32_t & mxb) {
            const size_t ti = idx / bounds.size();
            const size_t bi = idx % bounds.size();
            std::memcpy(xb, tuples[ti].data(), sizeof(uint32_t) * 8);
            mnb = bounds[bi].first;
            mxb = bounds[bi].second;
        },
        acc, 64);
    printf("[h1451-fused-twin] targeted: tuples=%zu bounds=%zu cases=%zu lanes=%zu mismatches=%zu\n",
           tuples.size(), bounds.size(), (size_t) acc.cases.load(), (size_t) acc.lanes.load(),
           (size_t) acc.mismatches.load());
    EXPECT_EQ(acc.mismatches.load(), 0u) << acc.first;

    // The all-ones / special-pair body under the router bounds was included in
    // targeted_tuples (each special in every lane paired with every special);
    // also pin the exact number of router-bound cases executed here.
    EXPECT_GE(tuples.size(), (size_t) 8 * 34 * 34);
}

TEST(GaudiRouterFusedTwin, GeneratedAdversarialAndBitPatternSweeps) {
    const bool full = std::getenv("H1451_FULL_SWEEP") != nullptr;
    // --- generated adversarial tuples (the Stage A SUM_ROWS modes) -----------
    {
        const size_t n_gen = full ? 2000000ull : 200000ull;
        const auto & bounds = bound_pairs();
        sweep_acc    acc;
        run_cases(
            n_gen,
            [&](size_t idx, uint32_t * xb, uint32_t & mnb, uint32_t & mxb) {
                make_sum_tuple((uint64_t) idx, xb);
                // mostly router bounds; every 4th case cycles the other bounds
                if ((idx & 3u) != 3u) {
                    mnb = bounds[0].first;
                    mxb = bounds[0].second;
                } else {
                    const auto & bp = bounds[1 + ((idx >> 2) % (bounds.size() - 1))];
                    mnb             = bp.first;
                    mxb             = bp.second;
                }
            },
            acc);
        printf("[h1451-fused-twin] generated adversarial: cases=%zu lanes=%zu mismatches=%zu (%s)\n",
               (size_t) acc.cases.load(), (size_t) acc.lanes.load(), (size_t) acc.mismatches.load(),
               full ? "full 2M" : "smoke 200k");
        EXPECT_EQ(acc.mismatches.load(), 0u) << acc.first;
    }
    // --- single-weight bit-pattern sweep (DIV smoke analogue) ----------------
    {
        const uint32_t stride = full ? 1024u : 4096u;  // 4M / 1,048,576 cases over 2^32
        const size_t   n      = ((uint64_t) 1 << 32) / stride;
        const uint32_t mnb    = 0x38800000u;  // 2^-14
        const uint32_t mxb    = 0x7f800000u;  // +inf
        sweep_acc      acc;
        run_cases(
            n,
            [&](size_t idx, uint32_t * xb, uint32_t & vmn, uint32_t & vmx) {
                const uint32_t x = (uint32_t) ((uint64_t) idx * stride);
                for (int i = 0; i < 8; ++i) {
                    xb[i] = 0u;
                }
                xb[idx % 8] = x;  // rotating lane; sum == x, clamp, divide
                vmn         = mnb;
                vmx         = mxb;
            },
            acc);
        printf("[h1451-fused-twin] single-weight bit-pattern sweep: stride=%u cases=%zu lanes=%zu mismatches=%zu\n",
               stride, (size_t) acc.cases.load(), (size_t) acc.lanes.load(), (size_t) acc.mismatches.load());
        EXPECT_EQ(acc.mismatches.load(), 0u) << acc.first;
    }
}

TEST(GaudiRouterFusedTwin, PlantedFaultsBitePerStage) {
    const uint32_t kMin = 0x38800000u;  // 2^-14
    const uint32_t kInf = 0x7f800000u;  // +inf

    // Helper: on each case assert the healthy kernel matches the reference and
    // count how many cases the faulted composition differs on.
    auto reject_fault = [](const char * what, const std::vector<std::array<uint32_t, 8>> & cases,
                           void (*fault)(const uint32_t *, uint32_t, uint32_t, uint32_t *)) {
        size_t   rejected = 0;
        uint32_t healthy_diff = 0;
        for (const auto & x : cases) {
            uint32_t got[8], want[8], bad[8];
            call_fused(x.data(), kMin, kInf, got);
            router_ref(x.data(), kMin, kInf, want);
            fault(x.data(), kMin, kInf, bad);
            for (int l = 0; l < 8; ++l) {
                if (got[l] != want[l]) {
                    healthy_diff++;
                }
            }
            bool any = false;
            for (int l = 0; l < 8; ++l) {
                if (bad[l] != want[l]) {
                    any = true;
                }
            }
            if (any) {
                rejected++;
            }
        }
        printf("[h1451-fused-twin] planted %s rejected: %zu/%zu cases differ (healthy diffs %u)\n", what,
               rejected, cases.size(), healthy_diff);
        EXPECT_EQ(healthy_diff, 0u) << what << ": healthy kernel must match the reference";
        EXPECT_GT(rejected, 0u) << what << ": the comparator must reject the planted fault";
    };

    // sum stage: f32 accumulation. 1 + 2^-24 + 2^-24 = 1 + 2^-23 in binary64
    // (casts to 0x3f800001); in f32 the two 2^-24 terms each vanish (stays 1.0).
    reject_fault("f32-sum-stage",
                 {
                     { 0x3f800000u, 0x33800000u, 0x33800000u, 0, 0, 0, 0, 0 },
                     { 0x7f7fffffu, 0x7f7fffffu, 0xff7fffffu, 0x7f7fffffu, 0, 0, 0, 0 },
                     { 0x4b000001u, 0x00000001u, 0x00000001u, 0x00000001u, 0, 0, 0, 0 },
                 },
                 &router_fault_sum_f32);

    // clamp stage: wrong bound (min 0 instead of 2^-14). A sum of 2^-15 passes
    // through the wrong clamp and is divided by instead of the floor.
    reject_fault("wrong-clamp-bound",
                 {
                     { 0x38000000u, 0, 0, 0, 0, 0, 0, 0 },           // sum 2^-15
                     { 0x387fffffu, 0, 0, 0, 0, 0, 0, 0 },           // just below the floor
                     { 0x80000001u, 0, 0, 0, 0, 0, 0, 0 },           // negative subnormal
                     { 0xb8000000u, 0x3f800000u, 0, 0, 0, 0, 0, 0 }, // positive sum after cancellation
                 },
                 &router_fault_clamp_bound);

    // div stage: truncated quotient instead of RNE. 1/3 rounds up (0x3eaaaaab)
    // in RNE and down (0x3eaaaaaa) when truncated toward zero.
    reject_fault("truncated-division",
                 {
                     { 0x3f800000u, 0x3f800000u, 0x3f800000u, 0, 0, 0, 0, 0 },  // 1/3
                     { 0x3f800001u, 0x3f800000u, 0x3f800000u, 0, 0, 0, 0, 0 },  // (1+2^-23)/3
                     { 0x40400000u, 0x3f800000u, 0x3f800000u, 0, 0, 0, 0, 0 },  // 3/5, 1/5
                 },
                 &router_fault_div_trunc);

    // lane stage: reversed output lanes on all-distinct weights.
    reject_fault("wrong-lane-order",
                 {
                     { 0x3f800000u, 0x40000000u, 0x40400000u, 0x40800000u, 0x40a00000u, 0x40c00000u, 0x40e00000u,
                       0x41000000u },
                     { 0x3f800000u, 0x3f000000u, 0x3e800000u, 0x3e000000u, 0x3d800000u, 0x3d000000u, 0x3c800000u,
                       0x3c000000u },
                 },
                 &router_fault_lane_order);

    // A wrong-lane fault at the kernel-call level too: rotating the eight
    // returned words of the healthy kernel must differ from the reference on
    // the distinct-lane tuple (the healthy kernel itself matches).
    {
        const std::array<uint32_t, 8> x = { 0x3f800000u, 0x40000000u, 0x40400000u, 0x40800000u,
                                            0x40a00000u, 0x40c00000u, 0x40e00000u, 0x41000000u };
        uint32_t got[8], want[8];
        call_fused(x.data(), kMin, kInf, got);
        router_ref(x.data(), kMin, kInf, want);
        EXPECT_EQ(std::memcmp(got, want, sizeof(got)), 0) << "healthy distinct-lane tuple";
        size_t bad = 0;
        for (int i = 0; i < 8; ++i) {
            if (got[(i + 1) % 8] != want[i]) {
                ++bad;
            }
        }
        printf("[h1451-fused-twin] planted wrong-lane rotate rejected: %zu/8 lanes differ\n", bad);
        EXPECT_EQ(bad, 8u);
    }
}

}  // namespace
