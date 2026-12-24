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

// test-gaudi-moe-f8-slot-twin.cpp — h1450 route C: host twin for the fused
// device-routed MoE decode GEMV (kernels/moe_f8_slot_gemv_gaudi2.c).
//
// Two real kernel sources are compiled here with the TPC intrinsics swapped
// for the scalar model in h1441-host-twin-shim.h:
//
//   (i)  kernels/moe_f8_slot_gemv_gaudi2.c — the new slot-indexed MoE body
//        (ids read on the device, per-expert plane addressing, per-slot dst).
//   (ii) kernels/gemv_f8_e4m3_lanes_gaudi2.c — the shipped dense F8 GEMV body
//        + its folded scale epilogue, run per expert slice. This is the
//        reference: the new body must reproduce its 32-bit words exactly
//        (accumulation order, scale order and the final multiply).
//
// Cases (real MoE decode shapes, 8 slots):
//   gate/up  K = 2048, N = 512,  b_rows = 1, shared activation column/scale
//   down     K = 512,  N = 2048, b_rows = 8, one activation column/scale per slot
//   ids: distinct, a duplicate, a -1 slot, and an out-of-range id (the body's
//        defensive zero); row_mult includes rows != 1.0; the launcher's dim0
//        partition rule is exercised at 1, 16 and 24 parts.
//   specials: fp8_143 NaN/inf/-0/subnormal codes in the plane and f32 NaN
//        payloads / -0 / subnormals / inf in the scale tables.
//   planted faults (wrong id, wrong block mapping, wrong scale) MUST report
//        mismatches > 0 through the same comparator.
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

#define main h1450_moe_f8_slot_main
#include "../kernels/moe_f8_slot_gemv_gaudi2.c"
#undef main
#undef GAUDI_H1441_HOST_TWIN

// The shipped dense body includes the real sync_gaudi2.h. Compile it
// unmodified: the shim supplies the TPC types, the stubs below satisfy the
// header's publish-on-behalf helper, and the helper's name is renamed for
// this include only so it does not collide with the shim's version.
#define __global__
#ifndef SW_D
#define SW_D 0
#endif
static inline void cache_invalidate(int) {}
static inline void cache_flush() {}
static inline void s_i32_st_g(void *, int) {}
#define sync_publish_behalf h1450_dense_sync_publish_behalf
#define main h1450_dense_f8_gemv_main
#include "../kernels/gemv_f8_e4m3_lanes_gaudi2.c"
#undef main
#undef sync_publish_behalf
#undef __global__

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

// Finite fp8_143 codes (e < 15) as in the h1404 sim fixture; every 7th code is
// in the subnormal range, signs random.
uint8_t rand_fp8_finite(uint32_t & s) {
    uint8_t c = (uint8_t) (lcg_next(s) >> 24);
    if (((c >> 3) & 0x0Fu) >= 0x0Fu) {
        c &= (uint8_t) ~0x78u;
    }
    return c;
}

const uint8_t kFp8Specials[] = {
    0x00, 0x80,                          // +0, -0
    0x01, 0x02, 0x07, 0x81, 0x87,        // subnormals
    0x08, 0x38, 0x77, 0xB8, 0xF7,        // normals (max finite 240)
    0x78, 0xF8,                          // e = 15: inf
    0x7F, 0xFF,                          // e = 15: NaN
    0x3C, 0xBC, 0x40, 0xC0,
};

// The f32 bit patterns the existing twins use (NaN payloads, -0, subnormals,
// infinities, FLT_MAX).
const uint32_t kF32Specials[] = {
    0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u, 0x7f7fffffu, 0xff7fffffu,
    0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00000u, 0x7f800001u, 0xff800001u,
    0x00000001u, 0x80000001u, 0x00800000u, 0x80800000u, 0x7f7ffffeu, 0xffffffffu,
};

// N-fastest 4-way row position for logical row r's position inside its
// 256-row block (the same rule as map_tpc_plane / tpc_row_position).
inline int tpc_pos(int loc) {
    return 4 * (loc % 64) + loc / 64;
}

// Plane {n_as, NP, K} fp8 bytes in the TPC layout: expert e's logical row r at
// byte e*NP*K + k*NP + (r/256)*256 + tpc_pos(r%256); pad rows r >= N are 0.
std::vector<uint8_t> make_plane(int n_as, int N, int K, uint32_t seed, bool specials) {
    const int            NP = ((N + 255) / 256) * 256;
    std::vector<uint8_t> plane((size_t) n_as * NP * K, 0);
    const size_t         nsp = sizeof(kFp8Specials) / sizeof(kFp8Specials[0]);
    uint32_t             s   = seed;
    for (int e = 0; e < n_as; e++) {
        for (int r = 0; r < N; r++) {
            for (int k = 0; k < K; k++) {
                uint8_t      c;
                if (specials && (((r * 7 + k * 13 + e * 5) % 11) == 0)) {
                    c = kFp8Specials[(size_t) (r + 3 * k + 5 * e) % nsp];
                } else if (specials && (((r + k + e) % 17) == 0)) {
                    c = (uint8_t) (lcg_next(s) >> 24);  // any byte, e = 15 included
                } else {
                    c = rand_fp8_finite(s);
                }
                const int blk = r / 256;
                const int pos = blk * 256 + tpc_pos(r % 256);
                plane[(size_t) e * NP * K + (size_t) k * NP + pos] = c;
            }
        }
    }
    return plane;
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

// Weight scale table: per-channel-expert [n_as][N] (tight {N, n_as}).
std::vector<float> make_ws_per_channel(int n_as, int N, uint32_t seed, bool specials) {
    std::vector<float> ws((size_t) n_as * N);
    uint32_t           s = seed;
    for (size_t i = 0; i < ws.size(); i++) {
        const float mag = 0.25f + (float) (i % 13u) * 0.0625f;
        ws[i] = make_special_or_normal(s, specials, i, (i & 1u) ? -mag : mag);
    }
    return ws;
}

// Weight scale: one scalar per expert [n_as].
std::vector<float> make_ws_per_expert(int n_as, uint32_t seed, bool specials) {
    std::vector<float> ws((size_t) n_as);
    uint32_t           s = seed;
    for (int e = 0; e < n_as; e++) {
        const float mag = 0.375f + (float) (e % 5u) * 0.125f;
        ws[e] = make_special_or_normal(s, specials, (size_t) e, (e & 1) ? -mag : mag);
    }
    return ws;
}

// Rule-A row_mult table [n_as][N]: rows not equal to 1 (1.0 / 2.0 like rule A,
// plus 0.5 / 1.25 in the specials case so nothing is hard-coded to 2.0).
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
        // the fixture always has at least n_used distinct experts to draw from
        for (int i = 0; i < kNUsed; i++) {
            ids[i] = i % n_as;
        }
        return ids;
    }
    for (int i = 0; i < kNUsed; i++) {
        ids[i] = (int32_t) (lcg_next(s) % (uint32_t) n_as);
    }
    // make them pairwise distinct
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

// A duplicate at slot 5 (= ids[2]) and a skipped (-1) slot at slot 6.
std::vector<int32_t> ids_dup_and_skip(int n_as, uint32_t seed) {
    std::vector<int32_t> ids = ids_distinct(n_as, seed);
    ids[5]                   = ids[2];
    ids[6]                   = -1;
    return ids;
}

// ---------------------------------------------------------------------------
// Tensor helpers
// ---------------------------------------------------------------------------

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
    int                  n_as   = 8;
    int                  N      = 512;
    int                  K      = 2048;
    int                  b_rows = 1;
    bool                 specials = false;
    std::vector<uint8_t> plane;   // [n_as][NP][K]
    std::vector<uint8_t> xq;      // [b_rows][K]
    std::vector<float>   ws;      // per-channel-expert [n_as][N] or scalar forms
    std::vector<float>   rm;      // [n_as][N]
    std::vector<float>   xs;      // b_rows or 1
    std::vector<int32_t> ids;     // n_used
    int                  ws_form = 0;  // 0 = per-channel-expert, 1 = per-expert, 2 = shared scalar
};

problem make_problem(int N, int K, int b_rows, int n_as, const std::vector<int32_t> & ids, uint32_t seed,
                     bool specials, int ws_form = 0) {
    problem p;
    p.N        = N;
    p.K        = K;
    p.b_rows   = b_rows;
    p.n_as     = n_as;
    p.specials = specials;
    p.ids      = ids;
    p.plane    = make_plane(n_as, N, K, seed + 1, specials);
    p.xq       = make_act(K, b_rows, seed + 2, specials);
    if (ws_form == 0) {
        p.ws = make_ws_per_channel(n_as, N, seed + 3, specials);
    } else if (ws_form == 1) {
        p.ws = make_ws_per_expert(n_as, seed + 3, specials);
    } else {
        p.ws = { -0.3125f };
    }
    p.ws_form = ws_form;
    p.rm      = make_rm(n_as, N, seed + 4, specials);
    p.xs      = make_xs(b_rows, seed + 5, specials);
    return p;
}

// ---------------------------------------------------------------------------
// Reference: the shipped dense F8 GEMV body + its folded epilogue, per slice
// ---------------------------------------------------------------------------

void run_dense_slice(const uint8_t * plane_e, int NP, int K, int N, const uint8_t * xcol, const float * ws_row,
                     bool ws_scalar, const float * rm_row, float xs_val, std::vector<float> & out) {
    std::vector<float> xs_one(1, xs_val);
    std::vector<float> out_buf((size_t) N, -777.0f);
    h1441_host_tensor  txq   = make_tensor(const_cast<uint8_t *>(xcol), { K, 1 }, { 1, K }, 1);
    h1441_host_tensor  twq   = make_tensor(const_cast<uint8_t *>(plane_e), { NP, K }, { 1, NP }, 1);
    h1441_host_tensor  tws   = make_tensor(const_cast<float *>(ws_row), { ws_scalar ? 1 : N }, { 1 }, 4);
    h1441_host_tensor  trm   = make_tensor(const_cast<float *>(rm_row), { N }, { 1 }, 4);
    h1441_host_tensor  txs   = make_tensor(xs_one.data(), { 1 }, { 1 }, 4);
    h1441_host_tensor  tout  = make_tensor(out_buf.data(), { N, 1 }, { 1, N }, 4);
    // the shipped body's sync helper returns immediately for dim0 == 0
    float              dummy = 0.0f;
    h1441_host_tensor  tword = { &dummy, { 0, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };

    const int off[5] = { 0, 0, 0, 0, 0 };
    const int sz[5]  = { NP / 256, 1, 1, 1, 1 };
    h1441_host::set_index_space(off, sz);
    h1450_dense_f8_gemv_main(&txq, &twq, &tws, &trm, &txs, &tout, nullptr, nullptr, &tword);
    out = out_buf;
}

void run_reference(const problem & p, std::vector<float> & out) {
    const int NP = ((p.N + 255) / 256) * 256;
    out.assign((size_t) p.N * p.ids.size(), 0.0f);  // skipped slots: +0.0

    for (size_t s = 0; s < p.ids.size(); s++) {
        const int e = p.ids[s];
        if (e < 0 || e >= p.n_as) {
            continue;
        }
        const int col = (int) (s % (size_t) p.b_rows);
        std::vector<uint8_t> xcol(p.xq.begin() + (size_t) col * p.K, p.xq.begin() + (size_t) (col + 1) * p.K);
        std::vector<float>   ws_row;
        bool                 ws_scalar = false;
        const float *        ws_ptr    = nullptr;
        if (p.ws_form == 0) {
            ws_row.assign(p.ws.begin() + (size_t) e * p.N, p.ws.begin() + (size_t) (e + 1) * p.N);
            ws_ptr = ws_row.data();
        } else if (p.ws_form == 1) {
            ws_row = { p.ws[e] };
            ws_scalar = true;
            ws_ptr    = ws_row.data();
        } else {
            ws_row = { p.ws[0] };
            ws_scalar = true;
            ws_ptr    = ws_row.data();
        }
        std::vector<float> rm_row(p.rm.begin() + (size_t) e * p.N, p.rm.begin() + (size_t) (e + 1) * p.N);
        const float        xs_val = p.xs.size() > 1 ? p.xs[(size_t) col] : p.xs[0];
        std::vector<float> slice;
        run_dense_slice(p.plane.data() + (size_t) e * NP * p.K, NP, p.K, p.N, xcol.data(), ws_ptr, ws_scalar,
                        rm_row.data(), xs_val, slice);
        for (int r = 0; r < p.N; r++) {
            out[(size_t) s * p.N + r] = slice[r];
        }
    }
}

// ---------------------------------------------------------------------------
// Run the new kernel the way the launcher partitions index_space dim0
// ---------------------------------------------------------------------------

void run_kernel(const problem & p, int parts, std::vector<float> & out) {
    const int NP    = ((p.N + 255) / 256) * 256;
    const int items = (int) p.ids.size() * (NP / 256);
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

    h1441_host_tensor txq  = make_tensor(p.xq.data(), { p.K, p.b_rows }, { 1, p.K }, 1);
    h1441_host_tensor twq  = make_tensor(p.plane.data(), { NP, p.K, p.n_as }, { 1, NP, NP * p.K }, 1);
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

struct counts {
    size_t compared   = 0;
    size_t mismatches = 0;
    size_t nan_class  = 0;  // both NaN, payload bits differ (x86 operand order)
};

bool is_nan_bits(uint32_t b) {
    return (b & 0x7f800000u) == 0x7f800000u && (b & 0x007fffffu) != 0u;
}

// Bitwise comparison for every non-NaN result. A NaN result is compared as a
// NaN class, not by payload: x86 SSE picks the NaN payload from whichever
// operand sits in the destination register, so two identical scalar
// expressions can quiet/preserve different payload bits (measured on the
// h1441 HC_POST twin and again here: WSL GCC 11 matched NaN payloads
// bitwise, the builder container's GCC differed only in NaN payloads, 9/4096
// and 12/4096 words). -0, subnormals, infinities and finite values stay
// exact 32-bit comparisons.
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
                std::printf("[h1450-routec] %s mismatch word %zu: got %08x want %08x\n", tag, i, g, w);
            }
            c.mismatches++;
        }
    }
    if (want.size() > got.size()) {
        c.compared += want.size() - got.size();
        c.mismatches += want.size() - got.size();
    }
}

// Run new kernel + reference and report. Returns the mismatch count.
size_t check_problem(const problem & p, int parts, const char * tag, size_t * compared = nullptr) {
    std::vector<float> got, want;
    run_kernel(p, parts, got);
    run_reference(p, want);
    counts c;
    compare_words(got, want, c, tag);
    std::printf("[h1450-routec] %s: compared=%zu mismatches=%zu\n", tag, c.compared, c.mismatches);
    if (compared != nullptr) {
        *compared = c.compared;
    }
    return c.mismatches;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

TEST(GaudiMoeF8SlotTwin, GateUpRealShapeDistinctDuplicateSkipped) {
    // gate/up: K = 2048, N = 512, b_rows = 1; 8 slots; 10 experts.
    // ids distinct / with a duplicate / with a -1 slot; multi-partition (the
    // launcher's 16 parts on 16 items) and single-partition must both match.
    {
        problem p = make_problem(512, 2048, 1, 10, ids_distinct(10, 0x1450A1u), 0x1450A1u, false);
        size_t  compared = 0;
        EXPECT_EQ(check_problem(p, 1, "gate/up distinct (1 part)", &compared), 0u);
        EXPECT_EQ(compared, (size_t) kNUsed * 512);
        EXPECT_EQ(check_problem(p, 16, "gate/up distinct (16 parts)"), 0u);
        EXPECT_EQ(check_problem(p, 5, "gate/up distinct (5 parts)"), 0u);
    }
    {
        problem p = make_problem(512, 2048, 1, 10, ids_dup_and_skip(10, 0x1450A2u), 0x1450A2u, false);
        size_t  compared = 0;
        EXPECT_EQ(check_problem(p, 16, "gate/up duplicate+skip (16 parts)", &compared), 0u);
        EXPECT_EQ(compared, (size_t) kNUsed * 512);
        // the skipped slot is exactly +0.0 (all zero bits)
        std::vector<float> got;
        run_kernel(p, 16, got);
        for (int r = 0; r < 512; r++) {
            EXPECT_EQ(to_bits(got[(size_t) 6 * 512 + r]), 0u) << "row " << r;
        }
        // and the duplicate slot equals the slot it duplicates
        for (int r = 0; r < 512; r++) {
            EXPECT_EQ(to_bits(got[(size_t) 2 * 512 + r]), to_bits(got[(size_t) 5 * 512 + r])) << "row " << r;
        }
    }
}

TEST(GaudiMoeF8SlotTwin, DownRealShapePerColumnScale) {
    // down: K = 512, N = 2048, b_rows = 8, one activation column and x_scale
    // per slot; 64 items -> the launcher's 16 / 24 partition counts split a
    // slot across partitions (rows_per = 4 / 3, not a divisor of the 8-block
    // slot stride).
    for (int mode = 0; mode < 2; mode++) {
        const std::vector<int32_t> ids =
            mode == 0 ? ids_distinct(10, 0x1450B1u) : ids_dup_and_skip(10, 0x1450B2u);
        problem p = make_problem(2048, 512, 8, 10, ids, 0x1450B3u + (uint32_t) mode, false);
        size_t  compared = 0;
        const char * tag = mode == 0 ? "down distinct" : "down duplicate+skip";
        EXPECT_EQ(check_problem(p, 1, (std::string(tag) + " (1 part)").c_str(), &compared), 0u);
        EXPECT_EQ(compared, (size_t) kNUsed * 2048);
        EXPECT_EQ(check_problem(p, 16, (std::string(tag) + " (16 parts)").c_str()), 0u);
        EXPECT_EQ(check_problem(p, 24, (std::string(tag) + " (24 parts)").c_str()), 0u);
        EXPECT_EQ(check_problem(p, 7, (std::string(tag) + " (7 parts)").c_str()), 0u);
    }
}

TEST(GaudiMoeF8SlotTwin, ScalarAndPerExpertWeightScales) {
    // The dense body's other two weight-scale forms: per-expert scalars
    // {1, n_as} and one shared scalar {1, 1}.
    const std::vector<int32_t> ids = ids_dup_and_skip(10, 0x1450C1u);
    for (int form = 1; form <= 2; form++) {
        problem p = make_problem(512, 2048, 1, 10, ids, 0x1450C2u + (uint32_t) form, false, form);
        counts  c;
        std::vector<float> got, want;
        run_kernel(p, 16, got);
        run_reference(p, want);
        compare_words(got, want, c, form == 1 ? "per-expert ws" : "shared scalar ws");
        std::printf("[h1450-routec] ws form %d: compared=%zu mismatches=%zu\n", form, c.compared, c.mismatches);
        EXPECT_EQ(c.mismatches, 0u);
        EXPECT_EQ(c.compared, (size_t) kNUsed * 512);
    }
}

TEST(GaudiMoeF8SlotTwin, OutOfRangeIdIsZero) {
    // Defensive: e >= n_as (and e < -1) writes +0.0 and never touches the plane.
    std::vector<int32_t> ids = ids_distinct(10, 0x1450D1u);
    ids[1]                   = 10;   // == n_as
    ids[3]                   = 1234; // far out
    ids[4]                   = -7;   // negative, not -1
    problem p                = make_problem(512, 2048, 1, 10, ids, 0x1450D2u, false);
    EXPECT_EQ(check_problem(p, 16, "out-of-range ids"), 0u);
    std::vector<float> got;
    run_kernel(p, 16, got);
    for (int s : { 1, 3, 4 }) {
        for (int r = 0; r < 512; r++) {
            EXPECT_EQ(to_bits(got[(size_t) s * 512 + r]), 0u) << "slot " << s << " row " << r;
        }
    }
}

TEST(GaudiMoeF8SlotTwin, RowTailShape) {
    // N = 300 (not a multiple of 256): the second block reads zero pad rows
    // and clips its stores to dst dim0. Item count follows NP/256 = 2.
    problem p = make_problem(300, 40, 1, 10, ids_dup_and_skip(10, 0x1450E1u), 0x1450E1u, false);
    EXPECT_EQ(check_problem(p, 3, "row tail N=300"), 0u);
}

TEST(GaudiMoeF8SlotTwin, SpecialBitPatterns) {
    // fp8_143 NaN/inf/-0/subnormal codes in the plane + f32 NaN payloads /
    // -0 / subnormals / infinities in the scale tables. The fp8 products are
    // never subnormal (multiples of 2^-18), so the specials exercise the
    // decode, the scale products and the final multiply.
    // K = 40 (8-aligned) and K = 36 (tail loop) at N = 512, 8 slots.
    for (int K : { 40, 36 }) {
        problem p = make_problem(512, K, 1, 8, ids_dup_and_skip(8, 0x1450F1u + (uint32_t) K), 0x1450F2u,
                                 true);
        // K tail (36): the last 4 k steps use the tail loop, same as the dense
        // body's.
        std::vector<float> got, want;
        run_kernel(p, 1, got);
        run_reference(p, want);
        counts c;
        compare_words(got, want, c, "specials");
        std::printf("[h1450-routec] specials K=%d: compared=%zu mismatches=%zu nan_class=%zu\n", K, c.compared,
                    c.mismatches, c.nan_class);
        EXPECT_EQ(c.mismatches, 0u);
        EXPECT_EQ(c.compared, (size_t) kNUsed * 512);

        // Engagement: the fixture actually carries the special patterns and
        // the outputs include NaN / zeros / infinities.
        size_t plane_sub = 0, plane_inf = 0, plane_nan = 0, plane_negzero = 0;
        for (uint8_t code : p.plane) {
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
        std::printf("[h1450-routec] specials K=%d outputs: nan=%zu inf=%zu zero=%zu\n", K, out_nan, out_inf,
                    out_zero);
        EXPECT_GT(out_nan, 0u);
        EXPECT_GT(out_zero, 0u);
    }
}

TEST(GaudiMoeF8SlotTwin, PlantedFaultsMustFail) {
    // Every planted fault runs the SAME comparator used by the clean cases
    // and must report mismatches > 0.
    const std::vector<int32_t> ids = ids_distinct(10, 0x1450F8u);
    problem p = make_problem(512, 2048, 1, 10, ids, 0x1450F9u, false);
    std::vector<float> got, want;
    run_kernel(p, 16, got);
    run_reference(p, want);
    {
        counts c;
        compare_words(got, want, c, "fault control");
        EXPECT_EQ(c.mismatches, 0u) << "the clean comparison must pass";
    }

    // 1. wrong id: the reference computed with slot 0's id changed to another
    //    expert (the comparator must catch a kernel that reads the wrong id).
    {
        problem pw = p;
        // pick a distinct wrong expert for slot 0
        int wrong = (ids[0] + 1) % p.n_as;
        while (std::find(ids.begin(), ids.end(), wrong) != ids.end()) {
            wrong = (wrong + 1) % p.n_as;
        }
        pw.ids[0] = wrong;
        std::vector<float> bad;
        run_reference(pw, bad);
        counts c;
        compare_words(got, bad, c, "planted wrong id");
        std::printf("[h1450-routec] planted wrong id: mismatches=%zu\n", c.mismatches);
        EXPECT_GT(c.mismatches, 0u) << "a wrong expert id was not caught";
    }

    // 2. wrong block mapping: slot 0's two 256-row blocks swapped (a kernel
    //    that reads block (1 - block) of the plane).
    {
        std::vector<float> bad = want;
        for (int r = 0; r < 256; r++) {
            std::swap(bad[(size_t) 0 * 512 + r], bad[(size_t) 0 * 512 + 256 + r]);
        }
        counts c;
        compare_words(got, bad, c, "planted wrong block");
        std::printf("[h1450-routec] planted wrong block: mismatches=%zu\n", c.mismatches);
        EXPECT_GT(c.mismatches, 0u) << "a wrong block mapping was not caught";
    }

    // 3. wrong scale: slot 0's reference computed with another expert's
    //    per-channel weight scale (a kernel that indexes the scale table by
    //    the wrong expert).
    {
        const int e0    = ids[0];
        const int e_bad = (e0 + 1) % p.n_as;
        std::vector<uint8_t> xcol(p.xq.begin(), p.xq.begin() + p.K);
        std::vector<float>   ws_bad(p.ws.begin() + (size_t) e_bad * p.N, p.ws.begin() + (size_t) (e_bad + 1) * p.N);
        std::vector<float>   rm_row(p.rm.begin() + (size_t) e0 * p.N, p.rm.begin() + (size_t) (e0 + 1) * p.N);
        const int            NP = ((p.N + 255) / 256) * 256;
        std::vector<float>   slice;
        run_dense_slice(p.plane.data() + (size_t) e0 * NP * p.K, NP, p.K, p.N, xcol.data(), ws_bad.data(), false,
                        rm_row.data(), p.xs[0], slice);
        std::vector<float> bad = want;
        for (int r = 0; r < p.N; r++) {
            bad[r] = slice[r];
        }
        counts c;
        compare_words(got, bad, c, "planted wrong scale");
        std::printf("[h1450-routec] planted wrong scale: mismatches=%zu\n", c.mismatches);
        EXPECT_GT(c.mismatches, 0u) << "a wrong scale index was not caught";
    }
}

}  // namespace
