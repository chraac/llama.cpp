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

// test-gaudi-router-exact-twin.cpp — h1451 Stage A host twins for the three
// bit-exact router bodies:
//   kernels/clamp_f32_exact_gaudi2.c
//   kernels/div_f32_exact_gaudi2.c
//   kernels/sum_rows_f32_exact_gaudi2.c
//
// The KERNEL SOURCES themselves are compiled on the host with the TPC
// intrinsics replaced by the 64-lane scalar loops in h1441-host-twin-shim.h
// (same source, same index-space / descriptor walk), under -ffp-contract=off.
// They are compared bitwise with CPU references TRANSCRIBED from ggml-cpu
// (not compiled from ggml-cpu): the three references are one-line expressions
// in static functions of ops.cpp / binary-ops.cpp / vec.h with no build-flag
// dependence (MAX(MIN(x,max),min), a/b, and the sequential double sum), so the
// transcription is the whole CPU contract and avoids linking ggml-cpu into a
// host-only test.
//
//   CLAMP    : MAX(MIN(x, max), min), ggml-cpu/ops.cpp:6236 + ggml-impl.h:36,40
//   DIV      : z[i] = x[i] / y[0], ggml-cpu/binary-ops.cpp:21-23,36-47
//   SUM_ROWS : sequential double sum then (float) cast, ggml-cpu/vec.h:1685-1695
//
// Sweeps:
//   CLAMP    : every one of the 2^32 inputs for the router min=2^-14/max=+inf,
//              plus general pairs (all special triples, random triples,
//              subnormal pass-through, +-0 ties).
//   DIV      : every one of the 2^32 dividends for the router divisor set
//              spanning every binade (all 256 exponent fields, subnormal/zero/
//              inf/NaN classes), plus all special pairs and random pairs.
//   SUM_ROWS : adversarial 8-tuples (exponent spread, cancellation, subnormal
//              inputs/outputs, +-0, inf, NaN payloads, final-cast ties) and
//              random tuples.
//
// Planted faults (each must be rejected by the same comparator):
//   CLAMP    : wrong tie (<=/>=), subnormal flush, NaN payload class, wrong lane
//   DIV      : wrong tie (away), subnormal flush, NaN payload class, wrong
//              broadcast lane
//   SUM_ROWS : f32 sum instead of double, subnormal flush, NaN payload class,
//              dropped first element (wrong lane), final-cast tie away
//
// Full-sweep mode: H1451_FULL_SWEEP=1 runs the full 2^32 CLAMP sweep and the
// 2^32 DIV sweep for every divisor in the binade set.  Without it the test
// runs the bounded smoke sweeps + every special/targeted set + all planted
// faults, so the default ctest is quick; the committed h1451 log records the
// H1451_FULL_SWEEP=1 run.

#include "h1441-host-twin-shim.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define GAUDI_H1441_HOST_TWIN 1

#define main h1451_clamp_main
#include "../kernels/clamp_f32_exact_gaudi2.c"
#undef main

#define main h1451_div_main
#include "../kernels/div_f32_exact_gaudi2.c"
#undef main

#define main h1451_sum_rows_main
#include "../kernels/sum_rows_f32_exact_gaudi2.c"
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
// CPU references (transcribed from ggml-cpu, see header)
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
// The transcribed loop is kept as a runtime-n loop (noinline + volatile n,
// like ggml_vec_sum_f32 called with src0->ne[0] inside libggml-cpu.so): a
// constant-8 loop is unrolled by GCC -O3 into `addsd x_new, acc`, which flips
// the NaN payload rule relative to the shipped library's
// `vaddsd acc, x_new` loop (verified in the container-built libggml-cpu.so
// c44d8: vcvtss2sd xmm1; vaddsd xmm0, xmm0, xmm1).
__attribute__((noinline)) void sum_vec_cpu_runtime(int n, float * s, const float * x) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += (double) x[i];
    }
    *s = (float) sum;
}

uint32_t sum_cpu(const uint32_t * xb) {
    float        x[8];
    float        s   = 0.0f;
    volatile int n   = 8;
    for (int i = 0; i < 8; ++i) {
        x[i] = from_bits(xb[i]);
    }
    sum_vec_cpu_runtime(n, &s, x);
    return to_bits(s);
}

// ---------------------------------------------------------------------------
// kernel call wrappers (same descriptor form the launcher emits)
// ---------------------------------------------------------------------------

const int kOffZero[5] = { 0, 0, 0, 0, 0 };

void call_clamp(const float * in, int n, float mn, float mx, float * out) {
    h1441_host_tensor ti = { const_cast<float *>(in), { n, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };
    h1441_host_tensor tm = { &mn, { 1, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };
    h1441_host_tensor tx = { &mx, { 1, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };
    h1441_host_tensor to = { out, { n, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };
    const int sz[5] = { (n + 63) / 64, 1, 1, 1, 1 };
    h1441_host::set_index_space(kOffZero, sz);
    h1451_clamp_main(&ti, &tm, &tx, &to, nullptr, nullptr, nullptr);
}

void call_div(const float * a, const float * b, int n, float * out) {
    h1441_host_tensor ta = { const_cast<float *>(a), { n, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };
    h1441_host_tensor tb = { const_cast<float *>(b), { 1, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };
    h1441_host_tensor to = { out, { n, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };
    const int sz[5] = { (n + 63) / 64, 1, 1, 1, 1 };
    h1441_host::set_index_space(kOffZero, sz);
    h1451_div_main(&ta, &tb, &to, nullptr, nullptr, nullptr);
}

uint32_t call_sum(const uint32_t * xb) {
    float in[8];
    float out[1] = { 0.0f };
    for (int i = 0; i < 8; ++i) {
        in[i] = from_bits(xb[i]);
    }
    h1441_host_tensor ti = { in, { 8, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };
    h1441_host_tensor to = { out, { 1, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };
    const int sz[5] = { 1, 1, 1, 1, 1 };
    h1441_host::set_index_space(kOffZero, sz);
    h1451_sum_rows_main(&ti, &to, nullptr, nullptr, nullptr);
    return to_bits(out[0]);
}

// ---------------------------------------------------------------------------
// parallelism: chunks of independent work on the 32-core host box
// ---------------------------------------------------------------------------

unsigned n_threads() {
    const unsigned hc = std::thread::hardware_concurrency();
    return hc == 0 ? 1u : hc;
}

struct mismatch_acc {
    std::atomic<size_t> n{ 0 };
    std::atomic<size_t> bad{ 0 };
    std::mutex          mu;
    std::string         first;
    void note(uint32_t got, uint32_t want, const std::string & what) {
        n.fetch_add(1, std::memory_order_relaxed);
        if (bad.fetch_add(1, std::memory_order_relaxed) == 0) {
            std::lock_guard<std::mutex> lk(mu);
            if (first.empty()) {
                first = what + ": got=0x" + hex(got) + " want=0x" + hex(want);
            }
        }
    }
    static std::string hex(uint32_t v) {
        char b[16];
        std::snprintf(b, sizeof(b), "%08x", v);
        return b;
    }
};

// ---------------------------------------------------------------------------
// CLAMP
// ---------------------------------------------------------------------------

void clamp_sweep_range(uint64_t begin, uint64_t end, uint32_t mnb, uint32_t mxb,
                       mismatch_acc & acc, size_t chunk = 1u << 18) {
    const float mn = from_bits(mnb);
    const float mx = from_bits(mxb);
    const uint64_t n = end - begin;
    const size_t nchunks = (size_t) ((n + chunk - 1) / chunk);
    std::atomic<size_t> next{ 0 };
    const unsigned nt = (unsigned) std::min<size_t>(n_threads(), nchunks == 0 ? 1 : nchunks);
    std::vector<std::thread> th;
    for (unsigned t = 0; t < nt; ++t) {
        th.emplace_back([&, t] {
            std::vector<float> inv((size_t) chunk);
            std::vector<float> outv((size_t) chunk);
            for (;;) {
                const size_t c = next.fetch_add(1);
                if (c >= nchunks) {
                    break;
                }
                const uint64_t base = begin + (uint64_t) c * chunk;
                const int len = (int) std::min<uint64_t>(chunk, end - base);
                for (int k = 0; k < len; ++k) {
                    inv[(size_t) k] = from_bits((uint32_t) (base + (uint64_t) k));
                }
                call_clamp(inv.data(), len, mn, mx, outv.data());
                size_t lbad = 0;
                for (int k = 0; k < len; ++k) {
                    const uint32_t xb   = (uint32_t) (base + (uint64_t) k);
                    const uint32_t got  = to_bits(outv[(size_t) k]);
                    const uint32_t want = clamp_cpu(xb, mnb, mxb);
                    if (got != want) {
                        if (lbad++ == 0) {
                            std::lock_guard<std::mutex> lk(acc.mu);
                            if (acc.first.empty()) {
                                acc.first = "clamp x=" + mismatch_acc::hex(xb) + ": got=0x" +
                                            mismatch_acc::hex(got) + " want=0x" + mismatch_acc::hex(want);
                            }
                        }
                    }
                }
                acc.n.fetch_add((size_t) len, std::memory_order_relaxed);
                if (lbad != 0) {
                    acc.bad.fetch_add(lbad, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto & x : th) {
        x.join();
    }
}

void clamp_sweep_list(const std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> & cases,
                      mismatch_acc & acc) {
    size_t local_bad = 0;
    for (const auto & [xb, mnb, mxb] : cases) {
        float in[1], out[1];
        in[0] = from_bits(xb);
        call_clamp(in, 1, from_bits(mnb), from_bits(mxb), out);
        const uint32_t got  = to_bits(out[0]);
        const uint32_t want = clamp_cpu(xb, mnb, mxb);
        if (got != want) {
            if (local_bad++ == 0) {
                std::lock_guard<std::mutex> lk(acc.mu);
                if (acc.first.empty()) {
                    acc.first = "clamp list x=" + mismatch_acc::hex(xb) + " mn=" +
                                mismatch_acc::hex(mnb) + " mx=" + mismatch_acc::hex(mxb) +
                                ": got=0x" + mismatch_acc::hex(got) + " want=0x" +
                                mismatch_acc::hex(want);
                }
            }
        }
    }
    acc.n.fetch_add(cases.size());
    acc.bad.fetch_add(local_bad);
}

uint32_t clamp_fault_tie(uint32_t xb, uint32_t mnb, uint32_t mxb) {
    const float x = from_bits(xb), mn = from_bits(mnb), mx = from_bits(mxb);
    const float y = (x <= mx) ? x : mx;
    const float z = (y >= mn) ? y : mn;
    return to_bits(z);
}

uint32_t clamp_fault_flush(uint32_t b) {
    const uint32_t abs = b & 0x7fffffffu;
    if (abs != 0 && (abs >> 23) == 0) {
        return b & 0x80000000u;  // subnormal flushed to signed zero
    }
    return b;
}

uint32_t clamp_fault_nan(uint32_t b) {
    return (b & 0x7fffffffu) > 0x7f800000u ? 0x7fc00000u : b;
}

// ---------------------------------------------------------------------------
// DIV
// ---------------------------------------------------------------------------

// one divisor's 2^32-dividend sweep (parallel over chunks)
void div_sweep_base(uint32_t bb, uint64_t begin, uint64_t end, mismatch_acc & acc,
                    std::vector<float> & ain, std::vector<float> & outv) {
    const float b  = from_bits(bb);
    const float bv = b;
    auto *      bptr = &bv;
    for (uint64_t base = begin; base < end; base += (uint64_t) ain.size()) {
        const int len = (int) std::min<uint64_t>(ain.size(), end - base);
        for (int k = 0; k < len; ++k) {
            ain[(size_t) k] = from_bits((uint32_t) (base + (uint64_t) k));
        }
        call_div(ain.data(), bptr, len, outv.data());
        for (int k = 0; k < len; ++k) {
            const uint32_t ab   = (uint32_t) (base + (uint64_t) k);
            const uint32_t got  = to_bits(outv[(size_t) k]);
            const uint32_t want = div_cpu(ab, bb);
            acc.n.fetch_add(1, std::memory_order_relaxed);
            if (got != want) {
                acc.bad.fetch_add(1, std::memory_order_relaxed);
                if (acc.bad.load() == 1) {
                    acc.note(got, want, "a=" + mismatch_acc::hex(ab) + " b=" + mismatch_acc::hex(bb));
                }
            }
        }
    }
}

// the full 2^32 dividends for one divisor, parallel over chunks within the caller
void div_sweep_full(uint32_t bb, mismatch_acc & acc) {
    const size_t chunk = 1u << 18;
    const uint64_t total = 1ull << 32;
    const size_t nchunks = (size_t) (total / chunk);
    std::atomic<size_t> next{ 0 };
    const unsigned nt = n_threads();
    std::vector<std::thread> th;
    for (unsigned t = 0; t < nt; ++t) {
        th.emplace_back([&] {
            std::vector<float> ain(chunk);
            std::vector<float> outv(chunk);
            for (;;) {
                const size_t c = next.fetch_add(1);
                if (c >= nchunks) {
                    break;
                }
                const uint64_t base = (uint64_t) c * chunk;
                const float b = from_bits(bb);
                for (size_t k = 0; k < chunk; ++k) {
                    ain[k] = from_bits((uint32_t) (base + k));
                }
                call_div(ain.data(), &b, (int) chunk, outv.data());
                size_t lbad = 0;
                for (size_t k = 0; k < chunk; ++k) {
                    const uint32_t ab   = (uint32_t) (base + k);
                    const uint32_t got  = to_bits(outv[k]);
                    const uint32_t want = div_cpu(ab, bb);
                    if (got != want) {
                        if (lbad++ == 0) {
                            std::lock_guard<std::mutex> lk(acc.mu);
                            if (acc.first.empty()) {
                                acc.first = "div exhaustive a=" + mismatch_acc::hex(ab) + " b=" +
                                            mismatch_acc::hex(bb) + ": got=0x" +
                                            mismatch_acc::hex(got) + " want=0x" +
                                            mismatch_acc::hex(want);
                            }
                        }
                    }
                }
                acc.n.fetch_add(chunk, std::memory_order_relaxed);
                if (lbad != 0) {
                    acc.bad.fetch_add(lbad, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto & x : th) {
        x.join();
    }
}

std::vector<uint32_t> div_binade_divisors() {
    std::vector<uint32_t> d;
    // exp 0: zero, +/- zero, min & max subnormal (+ a couple patterns)
    d.push_back(0x00000000u);
    d.push_back(0x80000000u);
    d.push_back(0x00000001u);
    d.push_back(0x007fffffu);
    // exp 1..254: one divisor per binade, mantissa varied deterministically so
    // the set spans every exponent binade and many mantissa patterns
    for (uint32_t e = 1; e <= 254; ++e) {
        const uint32_t mant = (e * 0x9e3779b1u + 0x5bd1e995u) & 0x7fffffu;
        d.push_back((e << 23) | (mant == 0 ? 1u : mant));
    }
    // exp 255: +inf, -inf, quiet NaN, signaling NaN (positive/negative)
    d.push_back(0x7f800000u);
    d.push_back(0xff800000u);
    d.push_back(0x7fc12345u);
    d.push_back(0x7f800001u);
    d.push_back(0xff800001u);
    return d;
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

uint32_t div_fault_flush(uint32_t b) {
    const uint32_t abs = b & 0x7fffffffu;
    if (abs != 0 && (abs >> 23) == 0) {
        return b & 0x80000000u;
    }
    return b;
}

uint32_t div_fault_nan(uint32_t b) {
    return (b & 0x7fffffffu) > 0x7f800000u ? 0x7fc00000u : b;
}

// ---------------------------------------------------------------------------
// SUM_ROWS
// ---------------------------------------------------------------------------

void splitmix64(uint64_t & state, uint64_t & out) {
    state += 0x9e3779b97f4a7c15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    out = z ^ (z >> 31);
}

// deterministic adversarial tuple generator (8 classes)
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
            // tiny range around +-1: cancellation / rounding ties
            xb[i] = ((uint32_t) (r >> 32) & 0x80000000u) | 0x3f800000u | ((uint32_t) r & 0x7fffffu);
        } else if (mode == 2) {
            // all subnormal magnitudes
            xb[i] = ((uint32_t) (r >> 32) & 0x80000000u) | ((uint32_t) r & 0x7fffffu);
        } else if (mode == 3) {
            // finite with full exponent range
            const uint32_t e = 1u + (uint32_t) ((r >> 33) % 254u);
            xb[i] = ((uint32_t) (r >> 32) & 0x80000000u) | (e << 23) | ((uint32_t) r & 0x7fffffu);
        } else if (mode == 4) {
            // exponent spread: half near 1, half tiny
            const uint64_t r2 = nxt();
            const uint32_t e  = (i & 1) ? (uint32_t) (1 + ((r2 >> 8) % 140)) : 127u;
            xb[i] = ((uint32_t) (r >> 32) & 0x80000000u) | (e << 23) | ((uint32_t) r & 0x7fffffu);
        } else if (mode == 5) {
            // exact cancellation pair candidates
            xb[i] = (i == 1) ? (xb[0] ^ 0x80000000u)
                             : (((uint32_t) (r >> 32) & 0x80000000u) |
                                ((1u + (uint32_t) ((r >> 33) % 254u)) << 23) | ((uint32_t) r & 0x7fffffu));
        } else {
            // a random bit pattern (includes NaN/inf/zero classes)
            xb[i] = (uint32_t) r;
        }
    }
    if (mode == 5) {
        // perturb the cancellation pair by a few ulps (still opposite signs)
        const uint32_t m = ((xb[0] & 0x7fffffu) + (uint32_t) (nxt() % 8u)) & 0x7fffffu;
        xb[1]            = (xb[0] & 0x807fffffu) ^ 0x80000000u;
        xb[1]            = (xb[1] & 0xff800000u) | m;
    }
}

std::vector<std::array<uint32_t, 8>> sum_targeted_tuples() {
    std::vector<std::array<uint32_t, 8>> out;
    const std::vector<uint32_t> sp = router_specials();
    // every special in every position, paired with every other special
    for (int i = 0; i < 8; ++i) {
        for (size_t a = 0; a < sp.size(); ++a) {
            for (size_t b = 0; b < sp.size(); ++b) {
                std::array<uint32_t, 8> x = { 0x3f800000u, 0x3f800000u, 0x3f800000u, 0x3f800000u,
                                              0x3f800000u, 0x3f800000u, 0x3f800000u, 0x3f800000u };
                x[(size_t) i] = sp[a];
                x[(size_t) ((i + 1) % 8)] = sp[b];
                out.push_back(x);
            }
        }
    }
    // final-cast ties: 1 + 2^-24 (exact double) rounds to even 1.0 in f32;
    // 1 + 2^-24 + 2^-24 = 1 + 2^-23 rounds up to 0x3f800001.
    out.push_back({ 0x3f800000u, 0x33800000u, 0, 0, 0, 0, 0, 0 });
    out.push_back({ 0x3f800000u, 0x33800000u, 0x33800000u, 0, 0, 0, 0, 0 });
    out.push_back({ 0x3f800000u, 0x33800000u, 0x33800000u, 0x33800000u, 0, 0, 0, 0 });
    // subnormal outputs: 2^-149 + 2^-149
    out.push_back({ 0x00000001u, 0x00000001u, 0, 0, 0, 0, 0, 0 });
    out.push_back({ 0x00000001u, 0x00000002u, 0x00000003u, 0x00000004u, 0, 0, 0, 0 });
    // cancellation chains
    out.push_back({ 0x3f800000u, 0xbf800000u, 0x3f800000u, 0xbf800000u, 0, 0, 0, 0 });
    out.push_back({ 0x7f7fffffu, 0xff7fffffu, 0x7f7fffffu, 0xff7fffffu, 0, 0, 0, 0 });
    // inf combinations
    out.push_back({ 0x7f800000u, 0x7f800000u, 0xff800000u, 0x7fc12345u, 0, 0, 0, 0 });
    out.push_back({ 0x7f800000u, 0xff800000u, 0x7fc12345u, 0, 0, 0, 0, 0 });
    // large exponent spread with cancellation
    out.push_back({ 0x7f000000u, 0x80000001u, 0x80000001u, 0x00000001u, 0, 0, 0, 0 });
    out.push_back({ 0x4b000001u, 0x00000001u, 0x00000001u, 0x00000001u, 0, 0, 0, 0 });
    return out;
}

uint32_t sum_fault_f32(const uint32_t * xb) {
    float sum = 0.0f;
    for (int i = 0; i < 8; ++i) {
        sum += from_bits(xb[i]);
    }
    return to_bits(sum);
}

uint32_t sum_fault_flush(uint32_t b) {
    const uint32_t abs = b & 0x7fffffffu;
    if (abs != 0 && (abs >> 23) == 0) {
        return b & 0x80000000u;
    }
    return b;
}

uint32_t sum_fault_nan(uint32_t b) {
    return (b & 0x7fffffffu) > 0x7f800000u ? 0x7fc00000u : b;
}

uint32_t sum_fault_drop_first(const uint32_t * xb) {
    uint32_t y[8];
    for (int i = 0; i < 7; ++i) {
        y[i] = xb[i + 1];
    }
    y[7] = 0;
    return sum_cpu(y);
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

TEST(GaudiRouterExactTwin, ClampRouterMatchesCpuAndPlantedFaultsBite) {
    const bool    full = std::getenv("H1451_FULL_SWEEP") != nullptr;
    const uint32_t mnb = 0x38800000u;  // 2^-14
    const uint32_t mxb = 0x7f800000u;  // +inf

    mismatch_acc acc;
    if (full) {
        clamp_sweep_range(0x00000000ull, 0x100000000ull, mnb, mxb, acc);
        printf("[h1451-twin] clamp router min=2^-14 max=+inf: compared=%zu mismatches=%zu (exhaustive 2^32)\n",
               (size_t) acc.n.load(), (size_t) acc.bad.load());
    } else {
        // bounded smoke: every 256th bit pattern through the whole range
        std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> cases;
        for (uint64_t x = 0; x < 0x100000000ull; x += 256) {
            cases.emplace_back((uint32_t) x, mnb, mxb);
        }
        clamp_sweep_list(cases, acc);
        printf("[h1451-twin] clamp router smoke: compared=%zu mismatches=%zu (H1451_FULL_SWEEP=1 for exhaustive)\n",
               (size_t) acc.n.load(), (size_t) acc.bad.load());
    }
    EXPECT_EQ(acc.bad.load(), 0u) << acc.first;

    // general pairs: all special triples for (x, mn, mx), all boundary ties,
    // subnormal pass-through (min=-inf / max=+inf style bounds), random triples
    std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> gen;
    const std::vector<uint32_t> sp = router_specials();
    for (uint32_t x : sp) {
        for (uint32_t mn : sp) {
            for (uint32_t mx : sp) {
                gen.emplace_back(x, mn, mx);
            }
        }
    }
    // explicit +-0 tie pairs (the macro picks the second argument)
    gen.emplace_back(0x00000000u, 0x80000000u, 0x7f800000u);
    gen.emplace_back(0x80000000u, 0x00000000u, 0x7f800000u);
    gen.emplace_back(0x00000000u, 0x00000000u, 0x80000000u);
    gen.emplace_back(0x80000000u, 0x00000000u, 0x80000000u);
    gen.emplace_back(0x00000000u, 0x80000000u, 0x00000000u);
    gen.emplace_back(0x00000001u, 0x00000000u, 0x7f800000u);  // subnormal in/out
    gen.emplace_back(0x807fffffu, 0x80000000u, 0x7f7fffffu);
    gen.emplace_back(0x7fc12345u, 0x38800000u, 0x7fc54321u);  // NaN max -> min
    gen.emplace_back(0x7fc12345u, 0xffc00001u, 0x7f800000u);  // NaN min
    {
        std::mt19937_64 rng(0x1451C1A3ull);
        for (int i = 0; i < 1000000; ++i) {
            gen.emplace_back((uint32_t) rng(), (uint32_t) rng(), (uint32_t) rng());
        }
    }
    mismatch_acc gacc;
    clamp_sweep_list(gen, gacc);
    printf("[h1451-twin] clamp general triples: compared=%zu mismatches=%zu\n", (size_t) gacc.n.load(),
           (size_t) gacc.bad.load());
    EXPECT_EQ(gacc.bad.load(), 0u) << gacc.first;

    // ---- planted faults: the comparator must reject each one ----
    // 1. wrong tie (<= / >=): differs on the +-0 tie inputs
    {
        const std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> ties = {
            { 0x00000000u, 0x80000000u, 0x7f800000u },
            { 0x80000000u, 0x00000000u, 0x7f800000u },
            { 0x00000000u, 0x00000000u, 0x80000000u },
            { 0x80000000u, 0x00000000u, 0x80000000u },
        };
        size_t bad = 0;
        for (const auto & [x, mn, mx] : ties) {
            const uint32_t want = clamp_cpu(x, mn, mx);
            const uint32_t got  = clamp_fault_tie(x, mn, mx);
            if (got != want) {
                ++bad;
            }
        }
        printf("[h1451-twin] clamp planted wrong-tie rejected: %zu/%zu tie cases differ\n", bad, ties.size());
        EXPECT_GT(bad, 0u);
    }
    // 2. subnormal flush: input subnormal passes through with min=-inf, max=+inf
    {
        const std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> sub = {
            { 0x00000001u, 0xff800000u, 0x7f800000u },
            { 0x007fffffu, 0xff800000u, 0x7f800000u },
            { 0x80000001u, 0xff800000u, 0x7f800000u },
        };
        size_t bad = 0;
        for (const auto & [x, mn, mx] : sub) {
            const uint32_t want = clamp_cpu(x, mn, mx);
            const uint32_t got  = clamp_fault_flush(want);
            if (got != want) {
                ++bad;
            }
        }
        printf("[h1451-twin] clamp planted subnormal-flush rejected: %zu/%zu cases differ\n", bad, sub.size());
        EXPECT_GT(bad, 0u);
    }
    // 3. NaN payload class: max=NaN is returned by MIN, then MAX picks min
    {
        const std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> nans = {
            { 0x7fc12345u, 0x38800000u, 0x7fc54321u },
            { 0x00000000u, 0xffc00001u, 0x7f800000u },
        };
        size_t bad = 0;
        for (const auto & [x, mn, mx] : nans) {
            const uint32_t want = clamp_cpu(x, mn, mx);
            const uint32_t got  = clamp_fault_nan(want);
            if (got != want) {
                ++bad;
            }
        }
        printf("[h1451-twin] clamp planted NaN-payload-class rejected: %zu/%zu cases differ\n", bad, nans.size());
        EXPECT_GT(bad, 0u);
    }
    // 4. wrong lane: a vector output shifted by one lane is rejected
    {
        const int n = 130;
        std::vector<float> inv(n), out(n);
        for (int i = 0; i < n; ++i) {
            inv[(size_t) i] = from_bits((uint32_t) (0x3f000000u + (uint32_t) i * 4097u));
        }
        call_clamp(inv.data(), n, from_bits(mnb), from_bits(mxb), out.data());
        size_t bad = 0;
        for (int i = 0; i < n; ++i) {
            const uint32_t want = clamp_cpu(to_bits(inv[(size_t) i]), mnb, mxb);
            const uint32_t got  = to_bits(out[(size_t) ((i + 1) % n)]);  // wrong lane
            if (got != want) {
                ++bad;
            }
        }
        printf("[h1451-twin] clamp planted wrong-lane rejected: %zu/%d lanes differ\n", bad, n);
        EXPECT_GT(bad, 0u);
    }
}

TEST(GaudiRouterExactTwin, DivMatchesCpuAndPlantedFaultsBite) {
    const bool full = std::getenv("H1451_FULL_SWEEP") != nullptr;
    const std::vector<uint32_t> divs = div_binade_divisors();

    mismatch_acc acc;
    if (full) {
        // every one of the 2^32 dividends for every divisor in the binade set
        for (size_t i = 0; i < divs.size(); ++i) {
            div_sweep_full(divs[i], acc);
            if ((i + 1) % 32 == 0 || i + 1 == divs.size()) {
                printf("[h1451-twin] div exhaustive divisor %zu/%zu (0x%08x): compared=%zu mismatches=%zu\n",
                       i + 1, divs.size(), divs[i], (size_t) acc.n.load(), (size_t) acc.bad.load());
                fflush(stdout);
            }
            if (acc.bad.load() != 0) {
                break;
            }
        }
        printf("[h1451-twin] div exhaustive binades: divisors=%zu compared=%zu mismatches=%zu\n",
               divs.size(), (size_t) acc.n.load(), (size_t) acc.bad.load());
    } else {
        // smoke: all 2^32 dividends strided by 4096 for every binade divisor,
        // plus 2M random pairs across every divisor class
        const std::vector<uint32_t> sp = router_specials();
        size_t sm_bad = 0;
        const size_t sm_chunk = 1u << 18;
        std::vector<float> sm_ain(sm_chunk), sm_outv(sm_chunk);
        for (uint32_t b : divs) {
            const float bf = from_bits(b);
            const uint64_t n_sm = (1ull << 32) / 4096ull;  // 1,048,576 sampled dividends
            for (uint64_t s0 = 0; s0 < n_sm; s0 += sm_chunk) {
                const int len = (int) std::min<uint64_t>(sm_chunk, n_sm - s0);
                for (int k = 0; k < len; ++k) {
                    sm_ain[(size_t) k] = from_bits((uint32_t) ((s0 + (uint64_t) k) * 4096ull));
                }
                call_div(sm_ain.data(), &bf, len, sm_outv.data());
                for (int k = 0; k < len; ++k) {
                    const uint32_t ab   = (uint32_t) ((s0 + (uint64_t) k) * 4096ull);
                    const uint32_t got  = to_bits(sm_outv[(size_t) k]);
                    const uint32_t want = div_cpu(ab, b);
                    if (got != want) {
                        if (sm_bad++ == 0) {
                            std::lock_guard<std::mutex> lk(acc.mu);
                            if (acc.first.empty()) {
                                acc.first = "div smoke a=" + mismatch_acc::hex(ab) + " b=" +
                                            mismatch_acc::hex(b);
                            }
                        }
                    }
                }
            }
        }
        acc.n.fetch_add((size_t) divs.size() * (size_t) (1ull << 20));
        acc.bad.fetch_add(sm_bad);
        std::mt19937_64 rng(0x1451D1A0ull);
        const size_t nrand = 2000000;
        std::vector<float> ain(1u << 16), outv(1u << 16);
        size_t done = 0;
        while (done < nrand) {
            const int len = (int) std::min<size_t>(ain.size(), nrand - done);
            float bs = 0.0f;
            // use a fresh divisor per chunk, chosen from specials / random
            const uint32_t bb = (done % 3 == 0) ? sp[(done / 3) % sp.size()] : (uint32_t) rng();
            bs = from_bits(bb);
            for (int k = 0; k < len; ++k) {
                ain[(size_t) k] = from_bits((uint32_t) rng());
            }
            call_div(ain.data(), &bs, len, outv.data());
            size_t lbad = 0;
            for (int k = 0; k < len; ++k) {
                const uint32_t ab   = to_bits(ain[(size_t) k]);
                const uint32_t got  = to_bits(outv[(size_t) k]);
                const uint32_t want = div_cpu(ab, bb);
                if (got != want) {
                    if (lbad++ == 0) {
                        std::lock_guard<std::mutex> lk(acc.mu);
                        if (acc.first.empty()) {
                            acc.first = "div random a=" + mismatch_acc::hex(ab) + " b=" +
                                        mismatch_acc::hex(bb);
                        }
                    }
                }
            }
            acc.n.fetch_add((size_t) len);
            acc.bad.fetch_add(lbad);
            done += (size_t) len;
        }
        printf("[h1451-twin] div smoke+random: divisors=%zu compared=%zu mismatches=%zu (H1451_FULL_SWEEP=1 for 2^32/binade)\n",
               divs.size(), (size_t) acc.n.load(), (size_t) acc.bad.load());
    }
    EXPECT_EQ(acc.bad.load(), 0u) << acc.first;

    // all special dividend x divisor pairs, plus random pairs dense in
    // subnormals, +-0, +-inf, NaN payloads and binade boundaries
    {
        const std::vector<uint32_t> sp = router_specials();
        mismatch_acc sacc;
        size_t sp_bad = 0, sp_n = 0;
        for (uint32_t a : sp) {
            for (uint32_t b : sp) {
                float in[1], out[1];
                in[0] = from_bits(a);
                const float bf = from_bits(b);
                call_div(in, &bf, 1, out);
                const uint32_t got  = to_bits(out[0]);
                const uint32_t want = div_cpu(a, b);
                sp_n++;
                if (got != want) {
                    if (sp_bad++ == 0) {
                        std::lock_guard<std::mutex> lk(sacc.mu);
                        if (sacc.first.empty()) {
                            sacc.first = "div special a=" + mismatch_acc::hex(a) + " b=" +
                                         mismatch_acc::hex(b);
                        }
                    }
                }
            }
        }
        sacc.n.fetch_add(sp_n);
        sacc.bad.fetch_add(sp_bad);
        // random subnormal/tie-rich pairs: 2M pairs in chunks, divisor varies
        const size_t nrand = 2000000;
        std::mt19937_64 rng(0x1451B117ull);
        std::vector<float> ain(1u << 16), outv(1u << 16);
        size_t done = 0;
        while (done < nrand) {
            const int len = (int) std::min<size_t>(ain.size(), nrand - done);
            // divisor spans binades/subnormals, including signs
            const uint32_t r = (uint32_t) rng();
            uint32_t       bb;
            if ((done / ain.size()) % 4 == 0) {
                bb = (r & 0x80000000u) | ((1u + (r >> 8) % 254u) << 23) | (r & 0x7fffffu);
            } else if ((done / ain.size()) % 4 == 1) {
                bb = (r & 0x80000000u) | ((r >> 9) & 0x007fffffu);  // subnormal / zero
            } else if ((done / ain.size()) % 4 == 2) {
                bb = sp[r % sp.size()];
            } else {
                bb = r;
            }
            const float bf = from_bits(bb);
            for (int k = 0; k < len; ++k) {
                uint32_t ab = (uint32_t) rng();
                if ((done / ain.size()) % 3 == 0) {
                    ab = (ab & 0x80000000u) | ((ab >> 9) & 0x007fffffu);  // subnormal dividend
                } else if ((done / ain.size()) % 3 == 1) {
                    ab = (ab & 0x80000000u) | ((1u + ((ab >> 8) % 254u)) << 23) | (ab & 0x7fffffu);
                }
                ain[(size_t) k] = from_bits(ab);
            }
            call_div(ain.data(), &bf, len, outv.data());
            size_t lbad = 0;
            for (int k = 0; k < len; ++k) {
                const uint32_t ab   = to_bits(ain[(size_t) k]);
                const uint32_t got  = to_bits(outv[(size_t) k]);
                const uint32_t want = div_cpu(ab, bb);
                if (got != want) {
                    if (lbad++ == 0) {
                        std::lock_guard<std::mutex> lk(sacc.mu);
                        if (sacc.first.empty()) {
                            sacc.first = "div random2 a=" + mismatch_acc::hex(ab) + " b=" +
                                         mismatch_acc::hex(bb);
                        }
                    }
                }
            }
            sacc.n.fetch_add((size_t) len);
            sacc.bad.fetch_add(lbad);
            done += (size_t) len;
        }
        printf("[h1451-twin] div specials+random2: compared=%zu mismatches=%zu\n", (size_t) sacc.n.load(),
               (size_t) sacc.bad.load());
        EXPECT_EQ(sacc.bad.load(), 0u) << sacc.first;
    }

    // ---- planted faults ----
    // 1. wrong tie: subnormal midpoints 0.5*2^-149 and 2.5*2^-149; RN-even vs away
    {
        struct tie_case {
            uint32_t a, b, even, away;
        };
        const tie_case ties[] = {
            { 0x00000001u, 0x40000000u, 0x00000000u, 0x00000001u },  // 0.5 ulp -> even 0
            { 0x00000005u, 0x40000000u, 0x00000002u, 0x00000003u },  // 2.5 ulp -> even 2
        };
        size_t bad = 0;
        for (const auto & tc : ties) {
            float in[1], out[1];
            in[0] = from_bits(tc.a);
            const float bf = from_bits(tc.b);
            call_div(in, &bf, 1, out);
            const uint32_t got  = to_bits(out[0]);
            const uint32_t want = div_cpu(tc.a, tc.b);
            EXPECT_EQ(got, want) << "healthy tie case";
            EXPECT_EQ(want, tc.even) << "CPU tie-to-even";
            if (tc.away != want) {
                ++bad;  // a fault that rounds ties away is rejected by the comparator
            }
        }
        printf("[h1451-twin] div planted wrong-tie rejected: %zu/%zu tie cases differ\n", bad, (size_t) 2);
        EXPECT_GT(bad, 0u);
    }
    // 2. subnormal flush: subnormal-result inputs
    {
        const uint32_t sub_pairs[][2] = {
            { 0x00000001u, 0x40000000u },  // underflows to 0
            { 0x00000003u, 0x3f800000u },  // exactly 3*2^-149 (subnormal)
            { 0x00000001u, 0x3f800000u },
        };
        size_t bad = 0;
        for (const auto & p : sub_pairs) {
            const uint32_t want = div_cpu(p[0], p[1]);
            const uint32_t got  = div_fault_flush(want);
            if (got != want) {
                ++bad;
            }
        }
        printf("[h1451-twin] div planted subnormal-flush rejected: %zu/%zu cases differ\n", bad, (size_t) 3);
        EXPECT_GT(bad, 0u);
    }
    // 3. NaN payload class: quiet(a) payload must survive
    {
        const uint32_t nans[][2] = {
            { 0x7fc12345u, 0x3f800000u },
            { 0x7f800001u, 0x3f800000u },  // signaling -> 0x7fc00001
            { 0xffc12345u, 0x7fc54321u },  // a wins over b
            { 0x3f800000u, 0x7fc54321u },  // b quieted
        };
        size_t bad = 0;
        for (const auto & p : nans) {
            const uint32_t want = div_cpu(p[0], p[1]);
            const uint32_t got  = div_fault_nan(want);
            if (got != want) {
                ++bad;
            }
        }
        printf("[h1451-twin] div planted NaN-payload-class rejected: %zu/%zu cases differ\n", bad, (size_t) 4);
        EXPECT_GT(bad, 0u);
    }
    // 4. wrong broadcast lane: kernel using b[1] instead of b[0]
    {
        const int n = 8;
        float a[n], out[n];
        for (int i = 0; i < n; ++i) {
            a[i] = from_bits(0x3f800000u + (uint32_t) i * 0x00800000u);
        }
        const float b0 = from_bits(0x40000000u);  // 2.0
        const float b1 = from_bits(0x40800000u);  // 4.0
        call_div(a, &b0, n, out);
        size_t bad = 0;
        for (int i = 0; i < n; ++i) {
            const uint32_t want = div_cpu(to_bits(a[i]), to_bits(b0));
            const uint32_t fault = to_bits(a[i] / b1);  // wrong broadcast lane
            EXPECT_EQ(to_bits(out[i]), want);
            if (fault != want) {
                ++bad;
            }
        }
        printf("[h1451-twin] div planted wrong-broadcast-lane rejected: %zu/%d lanes differ\n", bad, n);
        EXPECT_GT(bad, 0u);
    }
}

TEST(GaudiRouterExactTwin, SumRowsMatchesCpuAndPlantedFaultsBite) {
    const bool full = std::getenv("H1451_FULL_SWEEP") != nullptr;

    // targeted adversarial tuples
    const std::vector<std::array<uint32_t, 8>> targeted = sum_targeted_tuples();
    mismatch_acc tacc;
    size_t t_bad = 0;
    for (const auto & x : targeted) {
        const uint32_t got  = call_sum(x.data());
        const uint32_t want = sum_cpu(x.data());
        if (got != want) {
            if (t_bad++ == 0) {
                std::lock_guard<std::mutex> lk(tacc.mu);
                if (tacc.first.empty()) {
                    tacc.first = "sum targeted: got=0x" + mismatch_acc::hex(got) + " want=0x" +
                                 mismatch_acc::hex(want);
                }
            }
        }
    }
    tacc.n.fetch_add(targeted.size());
    tacc.bad.fetch_add(t_bad);
    printf("[h1451-twin] sum_rows targeted: compared=%zu mismatches=%zu\n", (size_t) tacc.n.load(),
           (size_t) tacc.bad.load());
    EXPECT_EQ(tacc.bad.load(), 0u) << tacc.first;

    // generated adversarial tuples (parallel over indices)
    const uint64_t n_gen = full ? 2000000ull : 200000ull;
    mismatch_acc   gacc;
    {
        std::atomic<uint64_t> next{ 0 };
        const unsigned        nt = n_threads();
        std::vector<std::thread> th;
        for (unsigned t = 0; t < nt; ++t) {
            th.emplace_back([&] {
                size_t ln = 0, lbad = 0;
                for (;;) {
                    const uint64_t idx = next.fetch_add(1);
                    if (idx >= n_gen) {
                        break;
                    }
                    uint32_t xb[8];
                    make_sum_tuple(idx, xb);
                    const uint32_t got  = call_sum(xb);
                    const uint32_t want = sum_cpu(xb);
                    ln++;
                    if (got != want) {
                        if (lbad++ == 0) {
                            std::lock_guard<std::mutex> lk(gacc.mu);
                            if (gacc.first.empty()) {
                                gacc.first = "sum gen idx: got=0x" + mismatch_acc::hex(got) + " want=0x" +
                                             mismatch_acc::hex(want);
                            }
                        }
                    }
                }
                gacc.n.fetch_add(ln, std::memory_order_relaxed);
                gacc.bad.fetch_add(lbad, std::memory_order_relaxed);
            });
        }
        for (auto & x : th) {
            x.join();
        }
    }
    printf("[h1451-twin] sum_rows adversarial: compared=%zu mismatches=%zu\n", (size_t) gacc.n.load(),
           (size_t) gacc.bad.load());
    EXPECT_EQ(gacc.bad.load(), 0u) << gacc.first;

    // ---- planted faults ----
    // 1. f32 accumulation instead of the CPU's double
    {
        const std::vector<std::array<uint32_t, 8>> cases = {
            { 0x3f800000u, 0x33800000u, 0x33800000u, 0, 0, 0, 0, 0 },
            { 0x4b000001u, 0x00000001u, 0x00000001u, 0, 0, 0, 0, 0 },
            { 0x7f7fffffu, 0x7f7fffffu, 0xff7fffffu, 0x00000001u, 0, 0, 0, 0 },
        };
        size_t bad = 0;
        for (const auto & x : cases) {
            const uint32_t want = sum_cpu(x.data());
            const uint32_t got  = sum_fault_f32(x.data());
            const uint32_t kern = call_sum(x.data());
            EXPECT_EQ(kern, want) << "healthy f32-vs-double case";
            if (got != want) {
                ++bad;
            }
        }
        printf("[h1451-twin] sum_rows planted f32-sum rejected: %zu/%zu cases differ\n", bad, cases.size());
        EXPECT_GT(bad, 0u);
    }
    // 2. subnormal flush
    {
        const uint32_t sub[2][8] = {
            { 0x00000001u, 0x00000001u, 0, 0, 0, 0, 0, 0 },
            { 0x00000003u, 0, 0, 0, 0, 0, 0, 0 },
        };
        size_t bad = 0;
        for (const auto & s : sub) {
            const uint32_t want = sum_cpu(s);
            const uint32_t got  = sum_fault_flush(want);
            EXPECT_EQ(call_sum(s), want);
            if (got != want) {
                ++bad;
            }
        }
        printf("[h1451-twin] sum_rows planted subnormal-flush rejected: %zu/2 cases differ\n", bad);
        EXPECT_GT(bad, 0u);
    }
    // 3. NaN payload class (accumulator's first NaN payload wins)
    {
        const uint32_t nans[2][8] = {
            { 0x7fc12345u, 0x3f800000u, 0, 0, 0, 0, 0, 0 },
            { 0x3f800000u, 0x7f800002u, 0, 0, 0, 0, 0, 0 },
        };
        size_t bad = 0;
        for (const auto & x : nans) {
            const uint32_t want = sum_cpu(x);
            const uint32_t got  = sum_fault_nan(want);
            EXPECT_EQ(call_sum(x), want);
            if (got != want) {
                ++bad;
            }
        }
        printf("[h1451-twin] sum_rows planted NaN-payload-class rejected: %zu/2 cases differ\n", bad);
        EXPECT_GT(bad, 0u);
    }
    // 4. dropped first element (wrong lane / reduction shape)
    {
        const uint32_t x[8] = { 0x3f800000u, 0x40000000u, 0x40400000u, 0x40800000u,
                                0x40a00000u, 0x40c00000u, 0x40e00000u, 0x41000000u };
        const uint32_t want = sum_cpu(x);
        const uint32_t got  = sum_fault_drop_first(x);
        EXPECT_EQ(call_sum(x), want);
        printf("[h1451-twin] sum_rows planted wrong-lane (drop first) rejected: %s\n",
               got != want ? "yes" : "NO");
        EXPECT_NE(got, want);
    }
    // 5. final f64->f32 tie away (1 + 2^-24 is an exact tie; RN-even -> 1.0)
    {
        const uint32_t x[8] = { 0x3f800000u, 0x33800000u, 0, 0, 0, 0, 0, 0 };
        const uint32_t want = sum_cpu(x);
        EXPECT_EQ(want, 0x3f800000u) << "CPU tie-to-even on the final cast";
        EXPECT_EQ(call_sum(x), want) << "healthy kernel tie case";
        const uint32_t fault = 0x3f800001u;  // round-away tie
        printf("[h1451-twin] sum_rows planted tie-away rejected: %s\n", fault != want ? "yes" : "NO");
        EXPECT_NE(fault, want);
    }
}

}  // namespace
