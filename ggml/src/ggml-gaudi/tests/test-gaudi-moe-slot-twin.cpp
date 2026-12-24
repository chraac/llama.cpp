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

// test-gaudi-moe-slot-twin.cpp — h1450 item 3: host twin for the MoE slot
// gather.
//
// Two bodies are compiled from their real sources with the TPC intrinsics
// swapped for the scalar model in h1441-host-twin-shim.h:
//
//   (i)  the index-builder contract + the shipped GET_ROWS body
//        (kernels/get_rows_f32_gaudi2.c): the F8 expert plane is viewed as an
//        f32 table {K/4, n_expert*N}; the index builder writes
//        idx[s*N + r] = remap(id_s)*N + r, with id == -1 remapped past the
//        table's dim1 (row n_expert*N) where the tensor unit returns the pad
//        value 0, so the zero slot reads zeros. row_mult and the weight scale
//        are gathered from their {N, n_expert} tables with idx[s] = remap(id_s).
//   (ii) kernels/moe_slot_gather_gaudi2.c: reads the ids itself, branches on
//        e < 0, and copies the weight rows + row_mult + weight scale rows.
//
// Both are compared word-for-word (all 32 bits, so NaN payloads, -0 and
// subnormal bit patterns are tested) with a direct slice copy of the plane.
// Shapes: the real expert-plane proportions with 8 slots —
//   gate/up  N = 512,  K = 2048 bytes -> NC = K/4 = 512 f32 columns
//   down     N = 2048, K = 512 bytes  -> NC = K/4 = 128 f32 columns
// (both give the real 32,768-work-item gather) — plus a tail case NC = 75
// (K = 300 bytes, a multiple of 4 but not a multiple of 64) for the clipped
// load / partial store, and the 24-partition split the launcher applies
// (index_space dim0 partitioned; dim1 is not).
//
// Planted failures: wrong index remap (zero slot mapped to expert 0), a
// biased index, a wrong table row stride (the f32 view's K/4 stride replaced
// by K) and a wrong destination row stride must all report mismatches > 0.
// Host-only: no card, no backend, no ggml.

#include "h1441-host-twin-shim.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define GAUDI_H1441_HOST_TWIN 1

#define main h1450_get_rows_f32_main
#include "../kernels/get_rows_f32_gaudi2.c"
#undef main

#define main h1450_moe_slot_gather_main
#include "../kernels/moe_slot_gather_gaudi2.c"
#undef main

namespace {

constexpr int kNUsed = 8;  // n_used at decode (h1450 fixture)

uint32_t lcg_next(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

// Random 32-bit words with the special bit patterns sprinkled in: every value
// is copied verbatim, so the f32 view must preserve arbitrary bytes.
std::vector<uint32_t> make_words(size_t n, uint32_t seed) {
    static const uint32_t kSpecials[] = {
        0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u, 0x7f7fffffu, 0xff7fffffu,
        0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00000u, 0x7f800001u, 0xff800001u,
        0x00000001u, 0x80000001u, 0x00800000u, 0x80800000u, 0x7f7ffffeu, 0xffffffffu,
    };
    const size_t ns = sizeof(kSpecials) / sizeof(kSpecials[0]);
    std::vector<uint32_t> v(n);
    uint32_t              s = seed;
    for (size_t i = 0; i < n; i++) {
        v[i] = (i % 23) == 0 ? kSpecials[(i / 23 + seed) % ns] : lcg_next(s);
    }
    return v;
}

// Random ids in [0, n_expert) with a planted duplicate and a planted -1 (the
// zero slot). The duplicate is ids[4] = ids[0]; the skipped slot is ids[6].
std::vector<int32_t> make_ids(int n_expert, uint32_t seed) {
    std::vector<int32_t> ids(kNUsed);
    uint32_t             s = seed;
    for (int i = 0; i < kNUsed; i++) {
        ids[i] = (int32_t) (lcg_next(s) % (uint32_t) n_expert);
    }
    ids[4] = ids[0];  // duplicate
    ids[6] = -1;      // skipped slot (zero slot)
    return ids;
}

std::vector<float> words_as_floats(const std::vector<uint32_t> & w) {
    std::vector<float> f(w.size());
    std::memcpy(f.data(), w.data(), w.size() * sizeof(uint32_t));
    return f;
}

std::vector<uint32_t> floats_as_words(const std::vector<float> & f) {
    std::vector<uint32_t> w(f.size());
    std::memcpy(w.data(), f.data(), f.size() * sizeof(uint32_t));
    return w;
}

struct counts {
    size_t compared   = 0;
    size_t mismatches = 0;
};

void compare_words(const std::vector<uint32_t> & got, const std::vector<uint32_t> & want, counts & c) {
    const size_t n = std::min(got.size(), want.size());
    for (size_t i = 0; i < n; i++) {
        c.compared++;
        if (got[i] != want[i]) {
            if (c.mismatches < 4) {
                std::printf("[h1450-twin] mismatch at word %zu: got %08x want %08x\n", i, got[i], want[i]);
            }
            c.mismatches++;
        }
    }
    // a shorter buffer is a mismatch in itself
    c.compared   += want.size() > got.size() ? want.size() - got.size() : 0;
    c.mismatches += want.size() > got.size() ? want.size() - got.size() : 0;
}

// ---------------------------------------------------------------------------
// Direct slice copy (the reference)
// ---------------------------------------------------------------------------

// Weight compact: slot s is expert ids[s]'s N*NC words (zeros for id == -1).
std::vector<uint32_t> ref_weight_slots(const std::vector<uint32_t> & plane, const std::vector<int32_t> & ids, int N,
                                       int NC) {
    const size_t          slot_words = (size_t) N * (size_t) NC;
    std::vector<uint32_t> out((size_t) ids.size() * slot_words, 0u);
    for (size_t s = 0; s < ids.size(); s++) {
        if (ids[s] < 0) {
            continue;  // zero slot
        }
        const size_t src = (size_t) ids[s] * slot_words;
        const size_t dst = s * slot_words;
        std::copy(plane.begin() + src, plane.begin() + src + slot_words, out.begin() + dst);
    }
    return out;
}

// Table compact {N, n_slots}: slot s is expert ids[s]'s N words (zeros for -1).
std::vector<uint32_t> ref_table_slots(const std::vector<uint32_t> & table, const std::vector<int32_t> & ids, int N) {
    std::vector<uint32_t> out((size_t) ids.size() * (size_t) N, 0u);
    for (size_t s = 0; s < ids.size(); s++) {
        if (ids[s] < 0) {
            continue;
        }
        const size_t src = (size_t) ids[s] * (size_t) N;
        const size_t dst = s * (size_t) N;
        std::copy(table.begin() + src, table.begin() + src + (size_t) N, out.begin() + dst);
    }
    return out;
}

// ---------------------------------------------------------------------------
// (i) the index-builder contract (modeled on the host)
// ---------------------------------------------------------------------------

// idx[s*N + r] = remap(id_s)*N + r; id == -1 maps past the table (row
// n_expert*N, the zero slot: an out-of-dim1 load returns the pad value 0).
// `neg_to_expert0` and `bias` are the planted faults.
std::vector<int32_t> build_row_indices(const std::vector<int32_t> & ids, int n_expert, int N, bool neg_to_expert0,
                                       int32_t bias) {
    std::vector<int32_t> idx(ids.size() * (size_t) N);
    for (size_t s = 0; s < ids.size(); s++) {
        const int32_t e = ids[s] < 0 ? (neg_to_expert0 ? 0 : n_expert) : ids[s];
        for (int r = 0; r < N; r++) {
            idx[s * (size_t) N + (size_t) r] = bias + e * N + r;
        }
    }
    return idx;
}

// The small-table index: idx[s] = remap(id_s), id == -1 -> n_expert.
std::vector<int32_t> build_slot_indices(const std::vector<int32_t> & ids, int n_expert, bool neg_to_expert0,
                                        int32_t bias) {
    std::vector<int32_t> idx(ids.size());
    for (size_t s = 0; s < ids.size(); s++) {
        const int32_t e = ids[s] < 0 ? (neg_to_expert0 ? 0 : n_expert) : ids[s];
        idx[s] = bias + e;
    }
    return idx;
}

// ---------------------------------------------------------------------------
// (i) launch the shipped get_rows_f32 body the way the launcher would
// ---------------------------------------------------------------------------

// Weight gather: table {NC, n_expert*N}, idx {n_used*N}, dst {NC, n_used*N}.
// The launcher partitions index_space dim0 = ceil(NC/64) column blocks over
// parts = min(24, items); on the real shapes that is 8 (gate/up) / 2 (down).
void run_get_rows_weights(const std::vector<uint32_t> & plane, const std::vector<int32_t> & ids, int n_expert,
                          int N, int NC, const std::vector<int32_t> & row_idx, bool bad_table_stride,
                          bool bad_dst_stride, std::vector<uint32_t> & got, counts & c) {
    const int n_used = (int) ids.size();
    const int stride_t = bad_table_stride ? NC + 1 : NC;
    const int stride_d = bad_dst_stride ? NC + 1 : NC;

    std::vector<float> p_f(plane.size() + (size_t) n_expert * N + 128, 0.0f);
    std::memcpy(p_f.data(), plane.data(), plane.size() * sizeof(uint32_t));
    std::vector<float> i_f(row_idx.size() + 1, 0.0f);
    std::memcpy(i_f.data(), row_idx.data(), row_idx.size() * sizeof(int32_t));
    std::vector<float> o_f((size_t) n_used * (size_t) N * (size_t) stride_d + 128, 0.0f);
    // sentinel: every output word must be written by the kernel
    const uint32_t sentinel = 0xdeadbeefu;
    for (size_t i = 0; i < (size_t) n_used * (size_t) N * (size_t) stride_d; i++) {
        std::memcpy(&o_f[i], &sentinel, 4);
    }

    h1441_host_tensor t_plane = { p_f.data(), { NC, n_expert * N, 0, 0, 0 }, { 1, stride_t, 0, 0, 0 } };
    h1441_host_tensor t_idx   = { i_f.data(), { (int) row_idx.size(), 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };
    h1441_host_tensor t_out   = { o_f.data(), { NC, n_used * N, 0, 0, 0 }, { 1, stride_d, 0, 0, 0 } };

    const int nblk = (NC + 63) / 64;
    int       parts = std::min(24, nblk);
    if (parts < 1) {
        parts = 1;
    }
    const int rows_per = (nblk + parts - 1) / parts;
    for (int p = 0; p < parts; p++) {
        const int base = p * rows_per;
        if (base >= nblk) {
            continue;
        }
        const int size = std::min(rows_per, nblk - base);
        const int off[5] = { base, 0, 0, 0, 0 };
        const int sz[5]  = { size, n_used * N, 0, 0, 0 };
        h1441_host::set_index_space(off, sz);
        h1450_get_rows_f32_main(&t_plane, &t_idx, &t_out, nullptr, nullptr, nullptr);
    }

    got = floats_as_words(o_f);
    // when the dst stride is right the output is exactly the compact buffer
    if (!bad_dst_stride) {
        got.resize((size_t) n_used * (size_t) N * (size_t) NC);
    }
    compare_words(got, ref_weight_slots(plane, ids, N, NC), c);
}

// Small-table gather: table {N, n_expert}, idx {n_used}, dst {N, n_used}.
void run_get_rows_table(const std::vector<uint32_t> & table, const std::vector<int32_t> & ids, int n_expert, int N,
                        const std::vector<int32_t> & slot_idx, bool bad_table_stride, std::vector<uint32_t> & got,
                        counts & c) {
    const int n_used   = (int) ids.size();
    const int stride_t = bad_table_stride ? N + 1 : N;

    std::vector<float> t_f(table.size() + (size_t) n_expert + 128, 0.0f);
    std::memcpy(t_f.data(), table.data(), table.size() * sizeof(uint32_t));
    std::vector<float> i_f(slot_idx.size() + 1, 0.0f);
    std::memcpy(i_f.data(), slot_idx.data(), slot_idx.size() * sizeof(int32_t));
    std::vector<float> o_f((size_t) n_used * (size_t) N + 128, 0.0f);
    const uint32_t     sentinel = 0xdeadbeefu;
    for (size_t i = 0; i < (size_t) n_used * (size_t) N; i++) {
        std::memcpy(&o_f[i], &sentinel, 4);
    }

    h1441_host_tensor t_table = { t_f.data(), { N, n_expert, 0, 0, 0 }, { 1, stride_t, 0, 0, 0 } };
    h1441_host_tensor t_idx   = { i_f.data(), { n_used, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };
    h1441_host_tensor t_out   = { o_f.data(), { N, n_used, 0, 0, 0 }, { 1, N, 0, 0, 0 } };

    const int nblk = (N + 63) / 64;
    int       parts = std::min(24, nblk);
    if (parts < 1) {
        parts = 1;
    }
    const int rows_per = (nblk + parts - 1) / parts;
    for (int p = 0; p < parts; p++) {
        const int base = p * rows_per;
        if (base >= nblk) {
            continue;
        }
        const int size = std::min(rows_per, nblk - base);
        const int off[5] = { base, 0, 0, 0, 0 };
        const int sz[5]  = { size, n_used, 0, 0, 0 };
        h1441_host::set_index_space(off, sz);
        h1450_get_rows_f32_main(&t_table, &t_idx, &t_out, nullptr, nullptr, nullptr);
    }

    got = floats_as_words(o_f);
    compare_words(got, ref_table_slots(table, ids, N), c);
}

// ---------------------------------------------------------------------------
// (ii) launch the moe_slot_gather body the way the launcher would
// ---------------------------------------------------------------------------

// Index space {N, n_used}: dim0 rows partitioned over parts = min(24, N)
// (cols = n_used > 1 keeps the launcher on its 24-part path), dim1 slots.
void run_slot_gather(const std::vector<uint32_t> & plane, const std::vector<uint32_t> & rm,
                     const std::vector<uint32_t> & ws, const std::vector<int32_t> & ids, int n_expert, int N, int NC,
                     bool multi_part, std::vector<uint32_t> & w_got, std::vector<uint32_t> & rm_got,
                     std::vector<uint32_t> & ws_got, counts & c) {
    const int n_used = (int) ids.size();

    std::vector<float> p_f  = words_as_floats(plane);
    std::vector<float> rm_f = words_as_floats(rm);
    std::vector<float> ws_f = words_as_floats(ws);
    std::vector<float> id_f(ids.size() + 1, 0.0f);
    std::memcpy(id_f.data(), ids.data(), ids.size() * sizeof(int32_t));
    std::vector<float> wo_f((size_t) n_used * (size_t) N * (size_t) NC + 128, 0.0f);
    std::vector<float> rmo_f((size_t) n_used * (size_t) N + 128, 0.0f);
    std::vector<float> wso_f((size_t) n_used * (size_t) N + 128, 0.0f);
    const uint32_t sentinel = 0xdeadbeefu;
    for (size_t i = 0; i < (size_t) n_used * N * NC; i++) {
        std::memcpy(&wo_f[i], &sentinel, 4);
    }
    for (size_t i = 0; i < (size_t) n_used * N; i++) {
        std::memcpy(&rmo_f[i], &sentinel, 4);
        std::memcpy(&wso_f[i], &sentinel, 4);
    }

    h1441_host_tensor t_plane  = { p_f.data(), { NC, n_expert * N, 0, 0, 0 }, { 1, NC, 0, 0, 0 } };
    h1441_host_tensor t_ids    = { id_f.data(), { n_used, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };
    h1441_host_tensor t_rm_in  = { rm_f.data(), { N, n_expert, 0, 0, 0 }, { 1, N, 0, 0, 0 } };
    h1441_host_tensor t_ws_in  = { ws_f.data(), { N, n_expert, 0, 0, 0 }, { 1, N, 0, 0, 0 } };
    h1441_host_tensor t_w_out  = { wo_f.data(), { NC, n_used * N, 0, 0, 0 }, { 1, NC, 0, 0, 0 } };
    h1441_host_tensor t_rm_out = { rmo_f.data(), { N, n_used, 0, 0, 0 }, { 1, N, 0, 0, 0 } };
    h1441_host_tensor t_ws_out = { wso_f.data(), { N, n_used, 0, 0, 0 }, { 1, N, 0, 0, 0 } };

    const int parts = multi_part ? std::min(24, N) : 1;
    const int rows_per = (N + parts - 1) / parts;
    for (int p = 0; p < parts; p++) {
        const int base = p * rows_per;
        if (base >= N) {
            continue;
        }
        const int size = std::min(rows_per, N - base);
        const int off[5] = { base, 0, 0, 0, 0 };
        const int sz[5]  = { size, n_used, 0, 0, 0 };
        h1441_host::set_index_space(off, sz);
        h1450_moe_slot_gather_main(&t_plane, &t_ids, &t_rm_in, &t_ws_in, &t_w_out, &t_rm_out, &t_ws_out, nullptr,
                                   nullptr, nullptr);
    }

    w_got  = floats_as_words(wo_f);
    rm_got = floats_as_words(rmo_f);
    ws_got = floats_as_words(wso_f);
    w_got.resize((size_t) n_used * (size_t) N * (size_t) NC);
    rm_got.resize((size_t) n_used * (size_t) N);
    ws_got.resize((size_t) n_used * (size_t) N);

    compare_words(w_got, ref_weight_slots(plane, ids, N, NC), c);
    compare_words(rm_got, ref_table_slots(rm, ids, N), c);
    compare_words(ws_got, ref_table_slots(ws, ids, N), c);
}

// One full (i) case: weight gather + both small-table gathers, all on clean
// descriptors. Returns the mismatch counts in `c`.
void run_case_get_rows(int N, int NC, int n_expert, uint32_t seed, counts & c) {
    const std::vector<uint32_t> plane = make_words((size_t) n_expert * N * NC, seed + 1);
    const std::vector<uint32_t> rm    = make_words((size_t) n_expert * N, seed + 2);
    const std::vector<uint32_t> ws    = make_words((size_t) n_expert * N, seed + 3);
    const std::vector<int32_t>  ids   = make_ids(n_expert, seed);

    std::vector<uint32_t> got;
    run_get_rows_weights(plane, ids, n_expert, N, NC, build_row_indices(ids, n_expert, N, false, 0), false, false,
                         got, c);
    run_get_rows_table(rm, ids, n_expert, N, build_slot_indices(ids, n_expert, false, 0), false, got, c);
    run_get_rows_table(ws, ids, n_expert, N, build_slot_indices(ids, n_expert, false, 0), false, got, c);
}

void run_case_slot_gather(int N, int NC, int n_expert, uint32_t seed, bool multi_part, counts & c) {
    const std::vector<uint32_t> plane = make_words((size_t) n_expert * N * NC, seed + 1);
    const std::vector<uint32_t> rm    = make_words((size_t) n_expert * N, seed + 2);
    const std::vector<uint32_t> ws    = make_words((size_t) n_expert * N, seed + 3);
    const std::vector<int32_t>  ids   = make_ids(n_expert, seed);
    std::vector<uint32_t>       wg, rg, sg;
    run_slot_gather(plane, rm, ws, ids, n_expert, N, NC, multi_part, wg, rg, sg, c);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

TEST(GaudiMoeSlotTwin, IndexBuilderGetRowsGateUpShape) {
    // N = 512 rows/expert, K = 2048 bytes -> NC = 512 f32 columns; 8 slots x
    // 512 rows x 8 column blocks = 32,768 items (the real gate/up count).
    counts c;
    run_case_get_rows(512, 512, 6, 0x1450A1u, c);
    std::printf("[h1450-twin] (i) gate/up get_rows compared=%zu mismatches=%zu\n", c.compared, c.mismatches);
    EXPECT_EQ(c.mismatches, 0u);
    EXPECT_EQ(c.compared, (size_t) kNUsed * 512 * 512 + 2 * (size_t) kNUsed * 512);
}

TEST(GaudiMoeSlotTwin, IndexBuilderGetRowsDownShape) {
    // N = 2048 rows/expert, K = 512 bytes -> NC = 128 f32 columns; 8 slots x
    // 2048 rows x 2 column blocks = 32,768 items (the real down count).
    counts c;
    run_case_get_rows(2048, 128, 6, 0x1450A2u, c);
    std::printf("[h1450-twin] (i) down get_rows compared=%zu mismatches=%zu\n", c.compared, c.mismatches);
    EXPECT_EQ(c.mismatches, 0u);
    EXPECT_EQ(c.compared, (size_t) kNUsed * 2048 * 128 + 2 * (size_t) kNUsed * 2048);
}

TEST(GaudiMoeSlotTwin, IndexBuilderGetRowsTailColumns) {
    // NC = 75 (K = 300 bytes, a multiple of 4 but not of 64): exercises the
    // clipped table load and the partial store in the shared body.
    counts c;
    run_case_get_rows(8, 75, 5, 0x1450A3u, c);
    std::printf("[h1450-twin] (i) tail get_rows compared=%zu mismatches=%zu\n", c.compared, c.mismatches);
    EXPECT_EQ(c.mismatches, 0u);
    EXPECT_EQ(c.compared, (size_t) kNUsed * 8 * 75 + 2 * (size_t) kNUsed * 8);
}

TEST(GaudiMoeSlotTwin, PlantedWrongIndexAndStrideMustFail) {
    // Every planted fault runs the same comparator as the clean cases and must
    // report mismatches > 0 — a twin that cannot fail is not a gate.
    const int N = 64, NC = 128, n_expert = 6;
    const std::vector<uint32_t> plane = make_words((size_t) n_expert * N * NC, 0x1450B1u);
    const std::vector<uint32_t> rm    = make_words((size_t) n_expert * N, 0x1450B2u);
    const std::vector<int32_t>  ids   = make_ids(n_expert, 0x1450B3u);  // has a duplicate and a -1
    std::vector<uint32_t>       got;

    // 1. zero slot mapped to expert 0 instead of the zero row
    {
        counts c;
        run_get_rows_weights(plane, ids, n_expert, N, NC, build_row_indices(ids, n_expert, N, true, 0), false, false,
                             got, c);
        EXPECT_GT(c.mismatches, 0u) << "zero slot mapped to expert 0 was not caught";
        std::printf("[h1450-twin] planted neg->expert0 mismatches=%zu\n", c.mismatches);
    }
    // 2. biased row index (off by one row)
    {
        counts c;
        run_get_rows_weights(plane, ids, n_expert, N, NC, build_row_indices(ids, n_expert, N, false, 1), false, false,
                             got, c);
        EXPECT_GT(c.mismatches, 0u) << "biased index was not caught";
        std::printf("[h1450-twin] planted index bias mismatches=%zu\n", c.mismatches);
    }
    // 3. wrong table row stride (K f32 elements instead of K/4)
    {
        counts c;
        run_get_rows_weights(plane, ids, n_expert, N, NC, build_row_indices(ids, n_expert, N, false, 0), true, false,
                             got, c);
        EXPECT_GT(c.mismatches, 0u) << "wrong table stride was not caught";
        std::printf("[h1450-twin] planted table stride mismatches=%zu\n", c.mismatches);
    }
    // 4. wrong destination row stride
    {
        counts c;
        run_get_rows_weights(plane, ids, n_expert, N, NC, build_row_indices(ids, n_expert, N, false, 0), false, true,
                             got, c);
        EXPECT_GT(c.mismatches, 0u) << "wrong dst stride was not caught";
        std::printf("[h1450-twin] planted dst stride mismatches=%zu\n", c.mismatches);
    }
    // 5. wrong small-table index (zero slot mapped to expert 0) and stride
    {
        counts c;
        run_get_rows_table(rm, ids, n_expert, N, build_slot_indices(ids, n_expert, true, 0), false, got, c);
        EXPECT_GT(c.mismatches, 0u) << "wrong scale-table index was not caught";
        std::printf("[h1450-twin] planted scale index mismatches=%zu\n", c.mismatches);
    }
    {
        counts c;
        run_get_rows_table(rm, ids, n_expert, N, build_slot_indices(ids, n_expert, false, 0), true, got, c);
        EXPECT_GT(c.mismatches, 0u) << "wrong scale-table stride was not caught";
        std::printf("[h1450-twin] planted scale stride mismatches=%zu\n", c.mismatches);
    }
}

TEST(GaudiMoeSlotTwin, SlotGatherKernelGateUpShape) {
    // Body (ii): 24-partition split and a single partition must both match the
    // direct slice copy; the 24-way split is the launcher's real form.
    counts c1, c2;
    run_case_slot_gather(512, 512, 6, 0x1450C1u, true, c1);
    std::printf("[h1450-twin] (ii) gate/up multi-part compared=%zu mismatches=%zu\n", c1.compared, c1.mismatches);
    EXPECT_EQ(c1.mismatches, 0u);
    EXPECT_EQ(c1.compared, (size_t) kNUsed * 512 * 512 + 2 * (size_t) kNUsed * 512);

    run_case_slot_gather(512, 512, 6, 0x1450C1u, false, c2);
    EXPECT_EQ(c2.mismatches, 0u);
}

TEST(GaudiMoeSlotTwin, SlotGatherKernelDownShape) {
    counts c1, c2;
    run_case_slot_gather(2048, 128, 6, 0x1450C2u, true, c1);
    std::printf("[h1450-twin] (ii) down multi-part compared=%zu mismatches=%zu\n", c1.compared, c1.mismatches);
    EXPECT_EQ(c1.mismatches, 0u);
    EXPECT_EQ(c1.compared, (size_t) kNUsed * 2048 * 128 + 2 * (size_t) kNUsed * 2048);

    run_case_slot_gather(2048, 128, 6, 0x1450C2u, false, c2);
    EXPECT_EQ(c2.mismatches, 0u);
}

TEST(GaudiMoeSlotTwin, SlotGatherKernelTailColumns) {
    // NC = 75: the row copy takes the partial-store branch. N = 8 also makes
    // rows_per = 1 at the 24-way split (one row per partition) while the
    // launcher caps parts at N = 8.
    counts c;
    run_case_slot_gather(8, 75, 5, 0x1450C3u, true, c);
    std::printf("[h1450-twin] (ii) tail multi-part compared=%zu mismatches=%zu\n", c.compared, c.mismatches);
    EXPECT_EQ(c.mismatches, 0u);
    EXPECT_EQ(c.compared, (size_t) kNUsed * 8 * 75 + 2 * (size_t) kNUsed * 8);
    // partition-boundary clipping with a 64-row straddle: N = 130, rows_per = 6
    counts c2;
    run_case_slot_gather(130, 75, 5, 0x1450C4u, true, c2);
    std::printf("[h1450-twin] (ii) boundary multi-part compared=%zu mismatches=%zu\n", c2.compared, c2.mismatches);
    EXPECT_EQ(c2.mismatches, 0u);
}

TEST(GaudiMoeSlotTwin, SlotGatherComparatorBites) {
    // The (ii) comparator against a reference built from wrong ids must fail.
    const int N = 64, NC = 128, n_expert = 6;
    const std::vector<uint32_t> plane = make_words((size_t) n_expert * N * NC, 0x1450D1u);
    const std::vector<uint32_t> rm    = make_words((size_t) n_expert * N, 0x1450D2u);
    const std::vector<uint32_t> ws    = make_words((size_t) n_expert * N, 0x1450D3u);
    const std::vector<int32_t>  ids   = make_ids(n_expert, 0x1450D4u);
    std::vector<int32_t>        wrong = ids;
    wrong[0] = (wrong[0] + 1) % n_expert;

    std::vector<uint32_t> wg, rg, sg;
    counts c;
    run_slot_gather(plane, rm, ws, ids, n_expert, N, NC, true, wg, rg, sg, c);
    EXPECT_EQ(c.mismatches, 0u);
    counts cw;
    compare_words(wg, ref_weight_slots(plane, wrong, N, NC), cw);
    EXPECT_GT(cw.mismatches, 0u);
    counts cr;
    compare_words(rg, ref_table_slots(rm, wrong, N), cr);
    EXPECT_GT(cr.mismatches, 0u);
}

}  // namespace
