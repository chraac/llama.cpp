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

// test-gaudi-moe-f8-slot-twin-kc.cpp — h1450 route C (K-contiguous): host twin
// for kernels/moe_f8_slot_gemv_kc_gaudi2.c.
//
// The new body reads the existing MME expert plane [n_as][N][K] (K contiguous
// per row) with one item per (slot, row), accumulates 256-lane fp8 products in
// v_f8_mac_acc32_b over K chunks, combines the four 64-lane accumulator fields
// with v1+v2 and v3+v4, and does one v_f32_reduce_add before the scale
// epilogue. This file compiles the real kernel source under the h1441 scalar
// shim and checks it against a plain f32 reference in the kernel's own
// operation order:
//
//   * both real MoE decode shapes (gate/up K=2048 N=512 b_rows=1, down
//     K=512 N=2048 b_rows=8) with 8 slots;
//   * ids distinct, with a duplicate, with -1, and out of range;
//   * the three weight-scale forms (per-channel-expert, per-expert, shared);
//   * a row tail (N=300) and a K tail (K=300);
//   * special fp8_143 bit patterns and f32 scale bit patterns;
//   * planted faults (wrong id, wrong row, wrong scale) that MUST fail;
//   * the numeric difference against the N-fastest fused body
//     (kernels/moe_f8_slot_gemv_gaudi2.c) on the same logical data.
//
// Host-only: no card, no backend, no ggml.

#include "h1441-host-twin-shim.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#define GAUDI_H1441_HOST_TWIN 1

#define main h1450_moe_f8_slot_kc_main
#include "../kernels/moe_f8_slot_gemv_kc_gaudi2.c"
#undef main

#define main h1450_moe_f8_slot_main
#include "../kernels/moe_f8_slot_gemv_gaudi2.c"
#undef main

// h1455: the wide work-item variant (WIDE_ROWS rows per item, K chunks in
// flight per iteration), compiled from its own source under the same shim.
#define main h1455_moe_f8_slot_kc_wide_main
#include "../kernels/moe_f8_slot_gemv_kc_wide_gaudi2.c"
#undef main
#undef GAUDI_H1441_HOST_TWIN

namespace {

constexpr int kNUsed = 8;

uint32_t lcg_next(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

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

// Finite fp8_143 codes (e < 15), every 7th code in the subnormal range.
uint8_t rand_fp8_finite(uint32_t & s) {
    uint8_t c = (uint8_t) (lcg_next(s) >> 24);
    if (((c >> 3) & 0x0Fu) >= 0x0Fu) {
        c &= (uint8_t) ~0x78u;
    }
    return c;
}

const uint8_t kFp8Specials[] = {
    0x00, 0x80,                    // +0, -0
    0x01, 0x02, 0x07, 0x81, 0x87,  // subnormals
    0x08, 0x38, 0x77, 0xB8, 0xF7,  // normals (max finite 240)
    0x78, 0xF8,                    // e = 15: inf
    0x7F, 0xFF,                    // e = 15: NaN
    0x3C, 0xBC, 0x40, 0xC0,
};

const uint32_t kF32Specials[] = {
    0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u, 0x7f7fffffu, 0xff7fffffu,
    0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00000u, 0x7f800001u, 0xff800001u,
    0x00000001u, 0x80000001u, 0x00800000u, 0x80800000u, 0x7f7ffffeu, 0xffffffffu,
};

// N-fastest row position inside a 256-row block (same rule as the shipped body).
inline int tpc_pos(int loc) {
    return 4 * (loc % 64) + loc / 64;
}

// Logical fp8 code for expert e, row r, k of a problem's weight slice.
uint8_t weight_code(uint32_t seed, bool specials, int e, int r, int k) {
    uint32_t s = seed;
    // deterministic mix: the LCG is walked lazily per cell (cheap enough at the
    // small shapes; real shapes use the fast path below)
    const uint32_t h = (uint32_t) (e * 1315423911u) ^ (uint32_t) (r * 2654435761u) ^ (uint32_t) (k * 40503u) ^ seed;
    s = h * 1664525u + 1013904223u;
    const size_t nsp = sizeof(kFp8Specials) / sizeof(kFp8Specials[0]);
    if (specials && (((r * 7 + k * 13 + e * 5) % 11) == 0)) {
        return kFp8Specials[(size_t) (r + 3 * k + 5 * e) % nsp];
    }
    if (specials && (((r + k + e) % 17) == 0)) {
        return (uint8_t) (lcg_next(s) >> 24);
    }
    return rand_fp8_finite(s);
}

// Activation {K, b_rows}, K contiguous per column.
std::vector<uint8_t> make_act(int K, int b_rows, uint32_t seed, bool specials) {
    std::vector<uint8_t> x((size_t) K * b_rows);
    const size_t         nsp = sizeof(kFp8Specials) / sizeof(kFp8Specials[0]);
    uint32_t             s   = seed;
    for (int c = 0; c < b_rows; c++) {
        for (int k = 0; k < K; k++) {
            uint8_t code;
            if (specials && ((k % 9) == 0)) {
                code = kFp8Specials[(size_t) (k / 9 + c) % nsp];
            } else if (specials && ((k % 13) == 0)) {
                code = (uint8_t) (lcg_next(s) >> 24);
            } else {
                code = rand_fp8_finite(s);
            }
            x[(size_t) c * K + k] = code;
        }
    }
    return x;
}

float make_special_or_normal(uint32_t & s, bool specials, size_t idx, float normal) {
    const size_t nsp = sizeof(kF32Specials) / sizeof(kF32Specials[0]);
    if (specials && (idx % 37) == 0) {
        return from_bits(kF32Specials[(idx / 37 + s) % nsp]);
    }
    return normal;
}

std::vector<float> make_ws_per_channel(int n_as, int N, uint32_t seed, bool specials) {
    std::vector<float> ws((size_t) n_as * N);
    uint32_t           s = seed;
    for (size_t i = 0; i < ws.size(); i++) {
        const float mag = 0.25f + (float) (i % 13u) * 0.0625f;
        ws[i]           = make_special_or_normal(s, specials, i, (i & 1u) ? -mag : mag);
    }
    return ws;
}

std::vector<float> make_ws_per_expert(int n_as, uint32_t seed, bool specials) {
    std::vector<float> ws((size_t) n_as);
    uint32_t           s = seed;
    for (int e = 0; e < n_as; e++) {
        const float mag = 0.375f + (float) (e % 5u) * 0.125f;
        ws[e]           = make_special_or_normal(s, specials, (size_t) e, (e & 1) ? -mag : mag);
    }
    return ws;
}

std::vector<float> make_rm(int n_as, int N, uint32_t seed, bool specials) {
    std::vector<float> rm((size_t) n_as * N);
    uint32_t           s = seed;
    for (int e = 0; e < n_as; e++) {
        for (int r = 0; r < N; r++) {
            const size_t idx = (size_t) e * N + r;
            float        v;
            if (!specials) {
                v = ((r + e) % 3 == 0) ? 2.0f : 1.0f;
            } else {
                const int m = (r + e) % 4;
                v           = m == 0 ? 2.0f : m == 1 ? 0.5f : m == 2 ? 1.25f : 1.0f;
            }
            rm[idx] = make_special_or_normal(s, specials, idx, v);
        }
    }
    return rm;
}

std::vector<float> make_xs(int b_rows, uint32_t seed, bool specials) {
    std::vector<float> xs((size_t) b_rows);
    uint32_t           s = seed;
    for (int c = 0; c < b_rows; c++) {
        const float v = -0.375f + 0.25f * (float) c;
        xs[c]        = make_special_or_normal(s, specials, (size_t) c, v == 0.0f ? -0.375f : v);
    }
    return xs;
}

std::vector<int32_t> ids_distinct(int n_as, uint32_t seed) {
    std::vector<int32_t> ids(kNUsed);
    uint32_t             s = seed;
    if (n_as < kNUsed) {
        for (int i = 0; i < kNUsed; i++) {
            ids[i] = i % n_as;
        }
        return ids;
    }
    for (int i = 0; i < kNUsed; i++) {
        ids[i] = (int32_t) (lcg_next(s) % (uint32_t) n_as);
    }
    for (int i = 0; i < kNUsed; i++) {
        bool clash = true;
        while (clash) {
            clash = false;
            for (int j = 0; j < i; j++) {
                if (ids[j] == ids[i]) {
                    ids[i] = (int32_t) ((ids[i] + 1) % n_as);
                    clash  = true;
                }
            }
        }
    }
    return ids;
}

std::vector<int32_t> ids_dup_and_skip(int n_as, uint32_t seed) {
    std::vector<int32_t> ids = ids_distinct(n_as, seed);
    ids[5]                   = ids[2];
    ids[6]                   = -1;
    return ids;
}

h1441_host_tensor make_tensor(const void * data, const std::vector<int> & dims, const std::vector<int> & strides,
                              int elem_size) {
    h1441_host_tensor t = {};
    t.data              = (float *) const_cast<void *>(data);
    for (size_t i = 0; i < dims.size() && i < 5; i++) {
        t.dims[i] = dims[i];
    }
    for (size_t i = 0; i < strides.size() && i < 5; i++) {
        t.strides[i] = strides[i];
    }
    t.elem_size = elem_size;
    return t;
}

struct problem {
    int                  n_as     = 8;
    int                  N        = 512;
    int                  K        = 2048;
    int                  b_rows   = 1;
    bool                 specials = false;
    int                  ws_form  = 0;  // 0 = per-channel-expert, 1 = per-expert, 2 = shared scalar
    std::vector<uint8_t> plane_k;       // [n_as][N][K]
    std::vector<uint8_t> plane_nf;      // [n_as][NP][K]
    std::vector<uint8_t> xq;            // [b_rows][K]
    std::vector<float>   ws;            // per-channel-expert [n_as][N] or scalar forms
    std::vector<float>   rm;            // [n_as][N]
    std::vector<float>   xs;            // b_rows or 1
    std::vector<int32_t> ids;           // n_used
};

problem make_problem(int N, int K, int b_rows, int n_as, const std::vector<int32_t> & ids, uint32_t seed,
                     bool specials, int ws_form = 0, bool build_nf = true) {
    problem p;
    p.N        = N;
    p.K        = K;
    p.b_rows   = b_rows;
    p.n_as     = n_as;
    p.specials = specials;
    p.ws_form  = ws_form;
    p.ids      = ids;

    const int NP = ((N + 255) / 256) * 256;
    p.plane_k.assign((size_t) n_as * N * K, 0);
    if (build_nf) {
        p.plane_nf.assign((size_t) n_as * NP * K, 0);
    }
    for (int e = 0; e < n_as; e++) {
        for (int r = 0; r < N; r++) {
            for (int k = 0; k < K; k++) {
                const uint8_t c = weight_code(seed + 1, specials, e, r, k);
                p.plane_k[((size_t) e * N + r) * K + k] = c;
                if (build_nf) {
                    const int blk = r / 256;
                    const int pos = blk * 256 + tpc_pos(r % 256);
                    p.plane_nf[(size_t) e * NP * K + (size_t) k * NP + pos] = c;
                }
            }
        }
    }

    p.xq = make_act(K, b_rows, seed + 2, specials);
    if (ws_form == 0) {
        p.ws = make_ws_per_channel(n_as, N, seed + 3, specials);
    } else if (ws_form == 1) {
        p.ws = make_ws_per_expert(n_as, seed + 3, specials);
    } else {
        p.ws = { -0.3125f };
    }
    p.rm = make_rm(n_as, N, seed + 4, specials);
    p.xs = make_xs(b_rows, seed + 5, specials);
    return p;
}

// ---------------------------------------------------------------------------
// Plain f32 reference in the kernel's own operation order
// ---------------------------------------------------------------------------

// The kernel's reduce_add butterfly order (XOR 16, 32, 8, 4, 2, 1).
float reduce_add_order(const float in[64]) {
    float cur[64];
    float nxt[64];
    for (int l = 0; l < 64; l++) {
        cur[l] = in[l];
    }
    static const int kPair[6] = { 16, 32, 8, 4, 2, 1 };
    for (int step = 0; step < 6; step++) {
        const int bit = kPair[step];
        for (int l = 0; l < 64; l++) {
            nxt[l] = cur[l] + cur[l ^ bit];
        }
        for (int l = 0; l < 64; l++) {
            cur[l] = nxt[l];
        }
    }
    return cur[0];
}

float ws_value(const problem & p, int e, int row) {
    if (p.ws_form == 0) {
        return p.ws[(size_t) e * p.N + row];
    }
    if (p.ws_form == 1) {
        return p.ws[e];
    }
    return p.ws[0];
}

float kc_row_reference(const problem & p, int e, int row, int col) {
    const std::array<float, 256> & lut = h1441_host_fp8_table();
    float                          acc[4][64];
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < 64; i++) {
            acc[j][i] = 0.0f;
        }
    }
    const uint8_t * wrow = p.plane_k.data() + ((size_t) e * p.N + row) * p.K;
    const uint8_t * xcol = p.xq.data() + (size_t) col * p.K;
    for (int k0 = 0; k0 < p.K; k0 += 256) {
        for (int lane = 0; lane < 256; lane++) {
            const int k = k0 + lane;
            if (k >= p.K) {
                break;  // descriptor pad zeros past K
            }
            const int i = lane >> 2;
            const int j = lane & 3;
            acc[j][i] += lut[wrow[k]] * lut[xcol[k]];
        }
    }
    float q[64];
    for (int i = 0; i < 64; i++) {
        const float q01 = acc[0][i] + acc[1][i];
        const float q23 = acc[2][i] + acc[3][i];
        q[i]            = q01 + q23;
    }
    const float red = reduce_add_order(q);
    const float ws  = ws_value(p, e, row);
    const float rm  = p.rm[(size_t) e * p.N + row];
    const float xs  = p.xs.size() > 1 ? p.xs[(size_t) col] : p.xs[0];
    const float s   = (ws * rm) * xs;
    return red * s;
}

void run_reference_kc(const problem & p, std::vector<float> & out) {
    out.assign((size_t) p.N * p.ids.size(), 0.0f);  // skipped slots: +0.0
    for (size_t s = 0; s < p.ids.size(); s++) {
        const int e = p.ids[s];
        if (e < 0 || e >= p.n_as) {
            continue;
        }
        const int col = (int) (s % (size_t) p.b_rows);
        for (int r = 0; r < p.N; r++) {
            out[s * (size_t) p.N + (size_t) r] = kc_row_reference(p, e, r, col);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel runners
// ---------------------------------------------------------------------------

void run_kc(const problem & p, int parts, std::vector<float> & out) {
    const int items = (int) p.ids.size() * p.N;
    if (parts < 1) {
        parts = 1;
    }
    if (parts > items) {
        parts = items;
    }

    const uint32_t sentinel = 0xdeadbeefu;
    out.assign((size_t) p.N * p.ids.size(), 0.0f);
    for (float & f : out) {
        std::memcpy(&f, &sentinel, 4);
    }

    h1441_host_tensor txq = make_tensor(p.xq.data(), { p.K, p.b_rows }, { 1, p.K }, 1);
    h1441_host_tensor twq =
        make_tensor(p.plane_k.data(), { p.K, p.N, p.n_as }, { 1, p.K, p.N * p.K }, 1);
    h1441_host_tensor tws;
    if (p.ws_form == 0) {
        tws = make_tensor(p.ws.data(), { p.N, p.n_as }, { 1, p.N }, 4);
    } else if (p.ws_form == 1) {
        tws = make_tensor(p.ws.data(), { 1, p.n_as }, { 1, 1 }, 4);
    } else {
        tws = make_tensor(p.ws.data(), { 1, 1 }, { 1, 1 }, 4);
    }
    h1441_host_tensor trm  = make_tensor(p.rm.data(), { p.N, p.n_as }, { 1, p.N }, 4);
    h1441_host_tensor txs  = make_tensor(p.xs.data(), { p.xs.size() > 1 ? p.b_rows : 1 }, { 1 }, 4);
    h1441_host_tensor tids = make_tensor(p.ids.data(), { (int) p.ids.size() }, { 1 }, 4);
    h1441_host_tensor tdst = make_tensor(out.data(), { p.N, (int) p.ids.size() }, { 1, p.N }, 4);

    const int rows_per = (items + parts - 1) / parts;
    for (int part = 0; part < parts; part++) {
        const int base = part * rows_per;
        if (base >= items) {
            continue;
        }
        const int size   = std::min(rows_per, items - base);
        const int off[5] = { base, 0, 0, 0, 0 };
        const int sz[5]  = { size, 1, 1, 1, 1 };
        h1441_host::set_index_space(off, sz);
        h1450_moe_f8_slot_kc_main(&txq, &twq, &tws, &trm, &txs, &tids, &tdst, nullptr, nullptr, nullptr);
    }
}

// h1455: the wide work-item variant (WIDE_ROWS rows per item). Index space
// dim0 = n_used * ceil(N / WIDE_ROWS); same output layout as run_kc.
void run_wide(const problem & p, int parts, std::vector<float> & out) {
    constexpr int kRows = 4;
    const int     ngroups = (p.N + kRows - 1) / kRows;
    const int     items   = (int) p.ids.size() * ngroups;
    if (parts < 1) {
        parts = 1;
    }
    if (parts > items) {
        parts = items;
    }

    const uint32_t sentinel = 0xdeadbeefu;
    out.assign((size_t) p.N * p.ids.size(), 0.0f);
    for (float & f : out) {
        std::memcpy(&f, &sentinel, 4);
    }

    h1441_host_tensor txq = make_tensor(p.xq.data(), { p.K, p.b_rows }, { 1, p.K }, 1);
    h1441_host_tensor twq =
        make_tensor(p.plane_k.data(), { p.K, p.N, p.n_as }, { 1, p.K, p.N * p.K }, 1);
    h1441_host_tensor tws;
    if (p.ws_form == 0) {
        tws = make_tensor(p.ws.data(), { p.N, p.n_as }, { 1, p.N }, 4);
    } else if (p.ws_form == 1) {
        tws = make_tensor(p.ws.data(), { 1, p.n_as }, { 1, 1 }, 4);
    } else {
        tws = make_tensor(p.ws.data(), { 1, 1 }, { 1, 1 }, 4);
    }
    h1441_host_tensor trm  = make_tensor(p.rm.data(), { p.N, p.n_as }, { 1, p.N }, 4);
    h1441_host_tensor txs  = make_tensor(p.xs.data(), { p.xs.size() > 1 ? p.b_rows : 1 }, { 1 }, 4);
    h1441_host_tensor tids = make_tensor(p.ids.data(), { (int) p.ids.size() }, { 1 }, 4);
    h1441_host_tensor tdst = make_tensor(out.data(), { p.N, (int) p.ids.size() }, { 1, p.N }, 4);

    const int rows_per = (items + parts - 1) / parts;
    for (int part = 0; part < parts; part++) {
        const int base = part * rows_per;
        if (base >= items) {
            continue;
        }
        const int size   = std::min(rows_per, items - base);
        const int off[5] = { base, 0, 0, 0, 0 };
        const int sz[5]  = { size, 1, 1, 1, 1 };
        h1441_host::set_index_space(off, sz);
        h1455_moe_f8_slot_kc_wide_main(&txq, &twq, &tws, &trm, &txs, &tids, &tdst, nullptr, nullptr, nullptr);
    }
}

// The existing N-fastest fused body on the derived N-fastest plane.
void run_nf(const problem & p, int parts, std::vector<float> & out) {
    const int NP    = ((p.N + 255) / 256) * 256;
    const int items = (int) p.ids.size() * (NP / 256);
    if (parts < 1) {
        parts = 1;
    }
    if (parts > items) {
        parts = items;
    }

    out.assign((size_t) p.N * p.ids.size(), 0.0f);
    h1441_host_tensor txq  = make_tensor(p.xq.data(), { p.K, p.b_rows }, { 1, p.K }, 1);
    h1441_host_tensor twq  = make_tensor(p.plane_nf.data(), { NP, p.K, p.n_as }, { 1, NP, NP * p.K }, 1);
    h1441_host_tensor tws;
    if (p.ws_form == 0) {
        tws = make_tensor(p.ws.data(), { p.N, p.n_as }, { 1, p.N }, 4);
    } else if (p.ws_form == 1) {
        tws = make_tensor(p.ws.data(), { 1, p.n_as }, { 1, 1 }, 4);
    } else {
        tws = make_tensor(p.ws.data(), { 1, 1 }, { 1, 1 }, 4);
    }
    h1441_host_tensor trm  = make_tensor(p.rm.data(), { p.N, p.n_as }, { 1, p.N }, 4);
    h1441_host_tensor txs  = make_tensor(p.xs.data(), { p.xs.size() > 1 ? p.b_rows : 1 }, { 1 }, 4);
    h1441_host_tensor tids = make_tensor(p.ids.data(), { (int) p.ids.size() }, { 1 }, 4);
    h1441_host_tensor tdst = make_tensor(out.data(), { p.N, (int) p.ids.size() }, { 1, p.N }, 4);

    const int rows_per = (items + parts - 1) / parts;
    for (int part = 0; part < parts; part++) {
        const int base = part * rows_per;
        if (base >= items) {
            continue;
        }
        const int size   = std::min(rows_per, items - base);
        const int off[5] = { base, 0, 0, 0, 0 };
        const int sz[5]  = { size, 1, 1, 1, 1 };
        h1441_host::set_index_space(off, sz);
        h1450_moe_f8_slot_main(&txq, &twq, &tws, &trm, &txs, &tids, &tdst, nullptr, nullptr, nullptr);
    }
}

// ---------------------------------------------------------------------------
// Comparators
// ---------------------------------------------------------------------------

struct counts {
    size_t compared   = 0;
    size_t mismatches = 0;
    size_t nan_class  = 0;  // both NaN, payload bits differ (x86 operand order)
};

bool is_nan_bits(uint32_t b) {
    return (b & 0x7f800000u) == 0x7f800000u && (b & 0x007fffffu) != 0u;
}

// Bitwise comparison for every non-NaN result (NaN compared as a class, the
// same rule as the existing h1450 twin: x86 SSE NaN payload selection differs
// between GCC builds).
void compare_words(const std::vector<float> & got, const std::vector<float> & want, counts & c, const char * tag) {
    const size_t n = std::min(got.size(), want.size());
    for (size_t i = 0; i < n; i++) {
        c.compared++;
        const uint32_t g = to_bits(got[i]);
        const uint32_t w = to_bits(want[i]);
        if (g != w) {
            if (is_nan_bits(g) && is_nan_bits(w)) {
                c.nan_class++;
                continue;
            }
            if (c.mismatches < 4) {
                std::printf("[h1450-kc] %s mismatch word %zu: got %08x want %08x\n", tag, i, g, w);
            }
            c.mismatches++;
        }
    }
    if (want.size() > got.size()) {
        c.compared += want.size() - got.size();
        c.mismatches += want.size() - got.size();
    }
}

size_t check_problem(const problem & p, int parts, const char * tag, size_t * compared = nullptr) {
    std::vector<float> got, want;
    run_kc(p, parts, got);
    run_reference_kc(p, want);
    counts c;
    compare_words(got, want, c, tag);
    std::printf("[h1450-kc] %s: compared=%zu mismatches=%zu\n", tag, c.compared, c.mismatches);
    if (compared != nullptr) {
        *compared = c.compared;
    }
    return c.mismatches;
}

// h1455: the wide variant must be BIT-IDENTICAL to the baseline body on the
// same problem, over the same partition counts.
void check_wide_matches_kc(const problem & p, int parts, const char * tag, size_t * compared = nullptr) {
    std::vector<float> base, wide;
    run_kc(p, parts, base);
    run_wide(p, parts, wide);
    counts c;
    compare_words(wide, base, c, tag);
    std::printf("[h1455-wide] %s: compared=%zu mismatches=%zu nan_class=%zu\n", tag, c.compared,
                c.mismatches, c.nan_class);
    EXPECT_EQ(c.mismatches, 0u) << tag;
    EXPECT_EQ(c.compared, (size_t) p.N * p.ids.size()) << tag;
    if (compared != nullptr) {
        *compared = c.compared;
    }
}

const std::vector<int32_t> kSpreadIds = { 3, 37, 82, 119, 156, 191, 220, 251 };

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

TEST(GaudiMoeF8SlotKcTwin, GateUpRealShapeDistinctDuplicateSkipped) {
    // gate/up: K = 2048, N = 512, b_rows = 1; 8 slots; 10 experts.
    // 4096 items; 24 parts -> rows_per 171 (crosses slot boundaries).
    {
        problem p = make_problem(512, 2048, 1, 10, ids_distinct(10, 0x1450A1u), 0x1450A1u, false);
        size_t  compared = 0;
        EXPECT_EQ(check_problem(p, 1, "gate/up distinct (1 part)", &compared), 0u);
        EXPECT_EQ(compared, (size_t) kNUsed * 512);
        EXPECT_EQ(check_problem(p, 24, "gate/up distinct (24 parts)"), 0u);
        EXPECT_EQ(check_problem(p, 7, "gate/up distinct (7 parts)"), 0u);
    }
    {
        problem p = make_problem(512, 2048, 1, 10, ids_dup_and_skip(10, 0x1450A2u), 0x1450A2u, false);
        size_t  compared = 0;
        EXPECT_EQ(check_problem(p, 24, "gate/up duplicate+skip (24 parts)", &compared), 0u);
        EXPECT_EQ(compared, (size_t) kNUsed * 512);
        std::vector<float> got;
        run_kc(p, 24, got);
        for (int r = 0; r < 512; r++) {
            EXPECT_EQ(to_bits(got[(size_t) 6 * 512 + r]), 0u) << "row " << r;
            EXPECT_EQ(to_bits(got[(size_t) 2 * 512 + r]), to_bits(got[(size_t) 5 * 512 + r])) << "row " << r;
        }
    }
}

TEST(GaudiMoeF8SlotKcTwin, DownRealShapePerColumnScale) {
    // down: K = 512, N = 2048, b_rows = 8; 16384 items; 24 parts -> rows_per 683.
    for (int mode = 0; mode < 2; mode++) {
        const std::vector<int32_t> ids =
            mode == 0 ? ids_distinct(10, 0x1450B1u) : ids_dup_and_skip(10, 0x1450B2u);
        problem p = make_problem(2048, 512, 8, 10, ids, 0x1450B3u + (uint32_t) mode, false);
        size_t  compared = 0;
        const char * tag = mode == 0 ? "down distinct" : "down duplicate+skip";
        EXPECT_EQ(check_problem(p, 1, (std::string(tag) + " (1 part)").c_str(), &compared), 0u);
        EXPECT_EQ(compared, (size_t) kNUsed * 2048);
        EXPECT_EQ(check_problem(p, 24, (std::string(tag) + " (24 parts)").c_str()), 0u);
        EXPECT_EQ(check_problem(p, 16, (std::string(tag) + " (16 parts)").c_str()), 0u);
        std::vector<float> got;
        run_kc(p, 24, got);
        if (mode == 1) {
            for (int r = 0; r < 2048; r++) {
                EXPECT_EQ(to_bits(got[(size_t) 6 * 2048 + r]), 0u) << "row " << r;
            }
        }
    }
}

TEST(GaudiMoeF8SlotKcTwin, ScalarAndPerExpertWeightScales) {
    // The body's other two weight-scale forms: per-expert scalars {1, n_as}
    // and one shared scalar {1, 1}.
    const std::vector<int32_t> ids = ids_dup_and_skip(10, 0x1450C1u);
    for (int form = 1; form <= 2; form++) {
        problem p = make_problem(512, 2048, 1, 10, ids, 0x1450C2u + (uint32_t) form, false, form);
        counts  c;
        std::vector<float> got, want;
        run_kc(p, 24, got);
        run_reference_kc(p, want);
        compare_words(got, want, c, form == 1 ? "per-expert ws" : "shared scalar ws");
        std::printf("[h1450-kc] ws form %d: compared=%zu mismatches=%zu\n", form, c.compared, c.mismatches);
        EXPECT_EQ(c.mismatches, 0u);
        EXPECT_EQ(c.compared, (size_t) kNUsed * 512);
    }
}

TEST(GaudiMoeF8SlotKcTwin, OutOfRangeIdIsZero) {
    std::vector<int32_t> ids = ids_distinct(10, 0x1450D1u);
    ids[1]                   = 10;    // == n_as
    ids[3]                   = 1234;  // far out
    ids[4]                   = -7;    // negative, not -1
    problem p                = make_problem(512, 2048, 1, 10, ids, 0x1450D2u, false);
    EXPECT_EQ(check_problem(p, 24, "out-of-range ids"), 0u);
    std::vector<float> got;
    run_kc(p, 24, got);
    for (int s : { 1, 3, 4 }) {
        for (int r = 0; r < 512; r++) {
            EXPECT_EQ(to_bits(got[(size_t) s * 512 + r]), 0u) << "slot " << s << " row " << r;
        }
    }
}

TEST(GaudiMoeF8SlotKcTwin, RowAndKTailShapes) {
    // Row tail: N = 300 (not a multiple of 256; items = 2400, 24 parts ->
    // rows_per = 100). K tail: K = 300 (last 256-byte load padded past K).
    {
        problem p = make_problem(300, 2048, 1, 10, ids_dup_and_skip(10, 0x1450E1u), 0x1450E1u, false, 0,
                                 false);
        size_t  compared = 0;
        EXPECT_EQ(check_problem(p, 7, "row tail N=300", &compared), 0u);
        EXPECT_EQ(compared, (size_t) kNUsed * 300);
    }
    {
        problem p = make_problem(512, 300, 1, 10, ids_dup_and_skip(10, 0x1450E2u), 0x1450E2u, false, 0,
                                 false);
        size_t  compared = 0;
        EXPECT_EQ(check_problem(p, 24, "K tail K=300", &compared), 0u);
        EXPECT_EQ(compared, (size_t) kNUsed * 512);
    }
}

TEST(GaudiMoeF8SlotKcTwin, SpecialBitPatterns) {
    // fp8_143 NaN/inf/-0/subnormal codes in the plane and the activation, plus
    // f32 NaN payloads / -0 / subnormals / infinities in the scale tables.
    // K = 40 and K = 36 (partial 256-byte chunk) at N = 512, 8 slots.
    for (int K : { 40, 36 }) {
        problem p = make_problem(512, K, 1, 8, ids_dup_and_skip(8, 0x1450F1u + (uint32_t) K), 0x1450F2u,
                                 true, 0, false);
        std::vector<float> got, want;
        run_kc(p, 1, got);
        run_reference_kc(p, want);
        counts c;
        compare_words(got, want, c, "specials");
        std::printf("[h1450-kc] specials K=%d: compared=%zu mismatches=%zu nan_class=%zu\n", K, c.compared,
                    c.mismatches, c.nan_class);
        EXPECT_EQ(c.mismatches, 0u);
        EXPECT_EQ(c.compared, (size_t) kNUsed * 512);

        // Engagement: the fixture carries the special patterns and outputs
        // include NaN / zeros / infinities.
        size_t plane_sub = 0, plane_inf = 0, plane_nan = 0, plane_negzero = 0;
        for (uint8_t code : p.plane_k) {
            const int e = (code >> 3) & 0xF;
            const int m = code & 7;
            if (code == 0x80) {
                plane_negzero++;
            }
            if (e == 0 && m != 0) {
                plane_sub++;
            }
            if (e == 15 && m == 0) {
                plane_inf++;
            }
            if (e == 15 && m != 0) {
                plane_nan++;
            }
        }
        EXPECT_GT(plane_sub, 0u);
        EXPECT_GT(plane_inf, 0u);
        EXPECT_GT(plane_nan, 0u);
        EXPECT_GT(plane_negzero, 0u);
        size_t out_nan = 0, out_zero = 0, out_inf = 0;
        for (float f : got) {
            const uint32_t b = to_bits(f);
            if (std::isnan(f)) {
                out_nan++;
            } else if (std::isinf(f)) {
                out_inf++;
            } else if ((b & 0x7fffffffu) == 0u) {
                out_zero++;
            }
        }
        std::printf("[h1450-kc] specials K=%d outputs: nan=%zu inf=%zu zero=%zu\n", K, out_nan, out_inf,
                    out_zero);
        EXPECT_GT(out_nan, 0u);
        EXPECT_GT(out_zero, 0u);
    }
}

TEST(GaudiMoeF8SlotKcTwin, PlantedFaultsMustFail) {
    // Every planted fault runs the SAME comparator and must report > 0.
    const std::vector<int32_t> ids = ids_distinct(10, 0x1450F8u);
    problem p = make_problem(512, 2048, 1, 10, ids, 0x1450F9u, false);
    std::vector<float> got, want;
    run_kc(p, 24, got);
    run_reference_kc(p, want);
    {
        counts c;
        compare_words(got, want, c, "fault control");
        EXPECT_EQ(c.mismatches, 0u) << "the clean comparison must pass";
    }

    // 1. wrong id: slot 0's id changed to another expert in the reference.
    {
        problem pw = p;
        int     wrong = (ids[0] + 1) % p.n_as;
        while (std::find(ids.begin(), ids.end(), wrong) != ids.end()) {
            wrong = (wrong + 1) % p.n_as;
        }
        pw.ids[0] = wrong;
        std::vector<float> bad;
        run_reference_kc(pw, bad);
        counts c;
        compare_words(got, bad, c, "planted wrong id");
        std::printf("[h1450-kc] planted wrong id: mismatches=%zu\n", c.mismatches);
        EXPECT_GT(c.mismatches, 0u) << "a wrong expert id was not caught";
    }

    // 2. wrong row: slot 0's reference rows shifted by one (a kernel that
    //    addresses row+1 for row).
    {
        std::vector<float> bad = want;
        for (int r = 0; r < p.N; r++) {
            bad[(size_t) 0 * p.N + (size_t) r] = want[(size_t) 0 * p.N + (size_t) ((r + 1) % p.N)];
        }
        counts c;
        compare_words(got, bad, c, "planted wrong row");
        std::printf("[h1450-kc] planted wrong row: mismatches=%zu\n", c.mismatches);
        EXPECT_GT(c.mismatches, 0u) << "a wrong row address was not caught";
    }

    // 3. wrong scale: expert 0's per-channel weight scale replaced by another
    //    expert's rows in the reference (a kernel that indexes w_scale by the
    //    wrong expert).
    {
        problem pb     = p;
        const int e0    = ids[0];
        const int e_bad = (e0 + 1) % p.n_as;
        for (int r = 0; r < p.N; r++) {
            pb.ws[(size_t) e0 * p.N + (size_t) r] = p.ws[(size_t) e_bad * p.N + (size_t) r];
        }
        std::vector<float> bad;
        run_reference_kc(pb, bad);
        counts c;
        compare_words(got, bad, c, "planted wrong scale");
        std::printf("[h1450-kc] planted wrong scale: mismatches=%zu\n", c.mismatches);
        EXPECT_GT(c.mismatches, 0u) << "a wrong scale index was not caught";
    }
}

TEST(GaudiMoeF8SlotKcTwin, NumericDifferenceVsNFastestBody) {
    // Same logical fp8 weights and activation, two layouts: the K-contiguous
    // body (this lane's file) and the existing N-fastest fused body. The dot
    // products are exact in f32 in both, but the K-chunk accumulation order and
    // the 64-lane reduction tree differ, so the results are close and not
    // bit-identical.
    struct shape {
        int N, K, b_rows;
        int nf_parts;
        const char * tag;
    };
    const shape shapes[] = {
        { 512, 2048, 1, 16, "gate/up" },
        { 2048, 512, 8, 24, "down" },
    };
    for (const shape & sh : shapes) {
        const std::vector<int32_t> ids = ids_distinct(10, 0x1450AAu + (uint32_t) sh.K);
        problem p = make_problem(sh.N, sh.K, sh.b_rows, 10, ids, 0x1450BBu + (uint32_t) sh.K, false);
        std::vector<float> kc, nf, want;
        run_kc(p, 24, kc);
        run_nf(p, sh.nf_parts, nf);
        run_reference_kc(p, want);

        counts ref_c;
        compare_words(kc, want, ref_c, sh.tag);

        size_t compared = 0, exact = 0, diff = 0, nan_both = 0, nonfinite = 0;
        double max_abs = 0.0, max_rel = 0.0, max_rel_kc_dbl = 0.0, max_rel_nf_dbl = 0.0;
        double max_out = 0.0;
        const size_t n = std::min(kc.size(), nf.size());
        for (size_t i = 0; i < n; i++) {
            compared++;
            const uint32_t a = to_bits(kc[i]);
            const uint32_t b = to_bits(nf[i]);
            if (a == b) {
                exact++;
                continue;
            }
            if (is_nan_bits(a) && is_nan_bits(b)) {
                nan_both++;
                continue;
            }
            diff++;
            if (!std::isfinite(kc[i]) || !std::isfinite(nf[i])) {
                nonfinite++;
                continue;
            }
            const double d   = std::fabs((double) kc[i] - (double) nf[i]);
            const double rel = d / std::max(1.0, std::fabs((double) nf[i]));
            max_abs          = std::max(max_abs, d);
            max_rel          = std::max(max_rel, rel);
        }
        for (size_t i = 0; i < n; i++) {
            const int slot = (int)(i / sh.N), row = (int)(i % sh.N);
            const int e = ids[slot];
            const int col = slot % sh.b_rows;
            const double ws = ws_value(p, e, row), rm = p.rm[(size_t)e * sh.N + row];
            const double xs = p.xs.size() > 1 ? p.xs[(size_t)col] : p.xs[0];
            const double s = (ws * rm) * xs;
            double dot = 0.0, absdot = 0.0;
            for (int k = 0; k < sh.K; k++) {
                const float w = h1441_host_fp8_table()[p.plane_k[((size_t)e * sh.N + row) * sh.K + k]];
                const float x = h1441_host_fp8_table()[p.xq[(size_t)col * sh.K + k]];
                dot += (double)w * (double)x;
                absdot += std::fabs((double)w * (double)x);
            }
            const double exact = dot * s;
            max_rel_kc_dbl = std::max(max_rel_kc_dbl, std::fabs((double)kc[i] - exact) / std::max(1.0, std::fabs(exact)));
            max_rel_nf_dbl = std::max(max_rel_nf_dbl, std::fabs((double)nf[i] - exact) / std::max(1.0, std::fabs(exact)));
            max_out = std::max(max_out, std::fabs((double)kc[i]));
        }
        std::printf("[h1450-kc] vs double %s: max_rel_kc=%.6g max_rel_nf=%.6g max_out=%.6g\n", sh.tag,
                    max_rel_kc_dbl, max_rel_nf_dbl, max_out);
        std::printf("[h1450-kc] vs N-fastest %s: compared=%zu exact_words=%zu diff_words=%zu "
                    "nan_both=%zu nonfinite=%zu max_abs=%.6g max_rel=%.6g\n",
                    sh.tag, compared, exact, diff, nan_both, nonfinite, max_abs, max_rel);
        EXPECT_EQ(ref_c.mismatches, 0u) << "K-contiguous must match its own reference";
        EXPECT_EQ(compared, (size_t) kNUsed * (size_t) sh.N);
        EXPECT_EQ(nonfinite, 0u);
        EXPECT_GT(diff, 0u) << "no numeric difference observed -- comparison vacuous?";
        EXPECT_LT(max_rel, 5e-3) << "difference larger than the f32 summation-order spread";
    }
}

// ---------------------------------------------------------------------------
// h1455: the wide variant vs the baseline body, bitwise, over every case the
// baseline twin above covers plus spread ids at the real expert count.
// ---------------------------------------------------------------------------
TEST(GaudiMoeF8SlotKcTwin, WideVariantBitIdenticalToBaseline) {
    // gate/up real shape: distinct / duplicate+skip / out-of-range, 1/24/7 parts
    {
        problem p = make_problem(512, 2048, 1, 10, ids_distinct(10, 0x1450A1u), 0x1450A1u, false);
        check_wide_matches_kc(p, 1, "gate/up distinct (1 part)");
        check_wide_matches_kc(p, 24, "gate/up distinct (24 parts)");
        check_wide_matches_kc(p, 7, "gate/up distinct (7 parts)");
    }
    {
        problem p = make_problem(512, 2048, 1, 10, ids_dup_and_skip(10, 0x1450A2u), 0x1450A2u, false);
        check_wide_matches_kc(p, 24, "gate/up duplicate+skip (24 parts)");
    }
    {
        problem p = make_problem(512, 2048, 1, 10, ids_dup_and_skip(10, 0x1450A3u), 0x1450A3u, false);
        p.ids[1] = 10;
        p.ids[3] = 1234;
        p.ids[4] = -7;
        check_wide_matches_kc(p, 24, "gate/up out-of-range ids (24 parts)");
    }
    // down real shape: distinct / duplicate+skip, 1/24/16 parts
    for (int mode = 0; mode < 2; mode++) {
        const std::vector<int32_t> ids =
            mode == 0 ? ids_distinct(10, 0x1450B1u) : ids_dup_and_skip(10, 0x1450B2u);
        problem p = make_problem(2048, 512, 8, 10, ids, 0x1450B3u + (uint32_t) mode, false);
        const char * tag = mode == 0 ? "down distinct" : "down duplicate+skip";
        check_wide_matches_kc(p, 1, (std::string(tag) + " (1 part)").c_str());
        check_wide_matches_kc(p, 24, (std::string(tag) + " (24 parts)").c_str());
        check_wide_matches_kc(p, 16, (std::string(tag) + " (16 parts)").c_str());
    }
    // spread ids over 256 experts (the real expert count) at both shapes
    for (int sh = 0; sh < 2; sh++) {
        const int N = sh == 0 ? 512 : 2048, K = sh == 0 ? 2048 : 512;
        const int b_rows = sh == 0 ? 1 : 8;
        problem   p = make_problem(N, K, b_rows, 256, kSpreadIds, 0x1455A0u + (uint32_t) sh, false);
        check_wide_matches_kc(p, 24, sh == 0 ? "gate/up spread ids n_as=256" : "down spread ids n_as=256");
    }
    // the other two weight-scale forms
    {
        const std::vector<int32_t> ids = ids_dup_and_skip(10, 0x1450C1u);
        for (int form = 1; form <= 2; form++) {
            problem p = make_problem(512, 2048, 1, 10, ids, 0x1450C2u + (uint32_t) form, false, form);
            check_wide_matches_kc(p, 24, form == 1 ? "per-expert ws" : "shared scalar ws");
        }
    }
    // row tails (N=300 is a multiple of 4; N=301 and N=302 exercise the
    // partial-group tail path, with a skipped slot) and K tails
    {
        problem p = make_problem(300, 2048, 1, 10, ids_dup_and_skip(10, 0x1450E1u), 0x1450E1u, false, 0, false);
        check_wide_matches_kc(p, 7, "row tail N=300");
    }
    for (int N : { 301, 302 }) {
        problem p = make_problem(N, 2048, 1, 10, ids_dup_and_skip(10, 0x1450E3u + (uint32_t) N), 0x1450E3u,
                                 false, 0, false);
        check_wide_matches_kc(p, 24, N == 301 ? "row tail N=301" : "row tail N=302");
    }
    {
        problem p = make_problem(512, 300, 1, 10, ids_dup_and_skip(10, 0x1450E2u), 0x1450E2u, false, 0, false);
        check_wide_matches_kc(p, 24, "K tail K=300");
    }
    // special fp8/f32 bit patterns at the partial-chunk shapes
    for (int K : { 40, 36 }) {
        problem p = make_problem(512, K, 1, 8, ids_dup_and_skip(8, 0x1450F1u + (uint32_t) K), 0x1450F2u, true, 0,
                                 false);
        check_wide_matches_kc(p, 1, K == 40 ? "specials K=40" : "specials K=36");
    }
    // K = 512 (down K) with spread ids and per-column x_scale already covered;
    // also K = 768 (3 chunks, odd chunk count -> main loop 1 + tail 1)
    {
        problem p = make_problem(512, 768, 1, 10, ids_distinct(10, 0x1450E4u), 0x1450E4u, false);
        check_wide_matches_kc(p, 24, "odd chunk count K=768");
    }
}

}  // namespace
