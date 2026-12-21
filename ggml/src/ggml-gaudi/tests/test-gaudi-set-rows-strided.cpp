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

// h1418 — the padded-destination SET_ROWS carrier (model-free).
//
// Drives the SHIPPED backend (ggml_backend_gaudi_init -> graph_compute) on the
// Qwen4 indexer scatter layout: an f16 cache whose rows are 256 elements wide
// (key | pooled key side by side, src/llama-memory-hybrid-idx.cpp:661-672), a
// view of the SECOND half as the destination (width 128, row stride 256
// elements = 512 B), f32 rows, I64 indices. At `-nkvo 0` the model aborted
// context creation because this SET_ROWS was unclaimed (the claim required a
// dense destination row stride); GGML_GAUDI_SET_ROWS_STRIDED admits it and
// desc_set_rows emits explicit strides for the padded destination.
//
// What the test checks:
//   1. supports_op(dev, out) is TRUE with the knob ON and identical before and
//      after buffer allocation (the scheduler's unallocated and allocated
//      buffer passes must give one answer).
//   2. 32 iterations, each with a freshly sentinel-filled cache and fresh
//      rows/indices: the WHOLE cache matches the CPU reference bit for bit —
//      the pooled half of every indexed row gets the converted f32 row, the
//      key half of every row and every unwritten pooled slot keep the
//      sentinel. The indices change every iteration so a stale or raced store
//      cannot pass.
//   3. GGML_GAUDI_DUMP_DESC=1 is armed before backend init (the launcher
//      reads it in its constructor), so the log carries the descriptor line:
//      grep for "kernel=ggml_set_rows_f16" and its t2 line
//      "t2  ... d0=(128,1) d1=(64,256) ..." — d1's stride is the padded row
//      stride in elements (dense would read 128).
//
// What a wrong stride looks like in that check: with no stride emitted (dense
// row stride 128) row r lands at element r*128, i.e. inside the key half of
// row r/2 (r even) or the pooled half of (r-1)/2 (r odd) — the key sentinel is
// clobbered first and the intended pooled slots stay sentinel. A stride off by
// one row (512 elements, or a doubled row index) leaves the odd targets at
// their sentinel. Both fail the full-cache compare and print the first bad
// element, its row/column and whether it is in the key half (col < 128).
//
// The knob-parse test is pure host; the device test SKIPS when no card is
// present (ggml_backend_gaudi_init returns null in the build container).
//
// Card command (after the target is built and staged next to gaudi-bringup):
//   LD_LIBRARY_PATH=/mnt/build_gaudi GGML_GAUDI_LAUNCH=hlthunk \
//   GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels GGML_GAUDI_REQUIRE_DEVICE=1 \
//   GGML_GAUDI_SET_ROWS_STRIDED=1 GGML_GAUDI_DUMP_DESC=1 \
//   ./test-gaudi-set-rows-strided
// The test also arms GGML_GAUDI_DUMP_DESC=1 before backend init, so the
// descriptor dump appears even when the caller omits it.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-gaudi.h"

#include "knob_env.h"  // env_writer + backend_knobs

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int64_t kWidth = 128;  // pooled key width (f16 elements)
constexpr int64_t kRow   = 256;  // cache row width: key | pooled key
constexpr int64_t kKv    = 64;   // cache rows (n_kv)
constexpr int64_t kNr    = 8;    // rows scattered per call
constexpr int     kIters = 32;   // fresh-cache iterations

uint16_t f16_bits(float v) { return (uint16_t) ggml_fp32_to_fp16(v); }

// The sentinel is far outside the row values' [-200, 200] range and exact in
// f16, so a byte-for-byte compare of the cache distinguishes written from
// untouched lanes.
uint16_t sentinel_bits() { return f16_bits(-1024.0f); }

}  // namespace

// GGML_GAUDI_SET_ROWS_STRIDED is a strict opt-in (set_nonzero): unset, empty
// and exactly "0" are OFF; any other non-empty value is ON. Read once in
// backend_knobs::load through knob_getenv.
TEST(GaudiSetRowsStridedKnob, opt_in_set_nonzero) {
    using ggml::gaudi::backend_knobs;

    // Preserve the caller's arm: the device test below needs the knob ON when
    // the card command sets it.
    const char * old = std::getenv("GGML_GAUDI_SET_ROWS_STRIDED");
    const bool   had = old != nullptr;
    const std::string saved = had ? old : std::string();

    env_writer::unsetenv("GGML_GAUDI_SET_ROWS_STRIDED");
    EXPECT_FALSE(backend_knobs::instance().set_rows_strided());
    for (const char * v : { "", "0" }) {
        env_writer::setenv("GGML_GAUDI_SET_ROWS_STRIDED", v, 1);
        EXPECT_FALSE(backend_knobs::instance().set_rows_strided()) << "'" << v << "'";
    }
    for (const char * v : { "1", "on", "yes", "00", "0x0" }) {
        env_writer::setenv("GGML_GAUDI_SET_ROWS_STRIDED", v, 1);
        EXPECT_TRUE(backend_knobs::instance().set_rows_strided()) << v;
    }

    if (had) {
        env_writer::setenv("GGML_GAUDI_SET_ROWS_STRIDED", saved.c_str(), 1);
    } else {
        env_writer::unsetenv("GGML_GAUDI_SET_ROWS_STRIDED");
    }
}

// The padded store itself, on the real backend (card only).
TEST(GaudiSetRowsStridedDevice, PaddedSecondHalf) {
    const char * knob = std::getenv("GGML_GAUDI_SET_ROWS_STRIDED");
    ASSERT_TRUE(knob != nullptr && knob[0] != '\0' && std::strcmp(knob, "0") != 0)
        << "run with GGML_GAUDI_SET_ROWS_STRIDED=1: the padded-destination claim is opt-in";

    // The launcher caches GGML_GAUDI_DUMP_DESC in its constructor, which runs
    // inside ggml_backend_gaudi_init below.
    env_writer::setenv("GGML_GAUDI_DUMP_DESC", "1", 1);

    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        GTEST_SKIP() << "no gaudi device 0 (card-only; the build container has none)";
    }
    ggml_backend_dev_t         dev  = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = dev != nullptr ? ggml_backend_dev_buffer_type(dev) : nullptr;
    if (buft == nullptr) {
        ggml_backend_free(backend);
        GTEST_SKIP() << "no gaudi device buffer type";
    }

    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    // cache {256, n_kv} f16; pooled = the second half of each row: width 128 at
    // the cache's 512-byte row stride (the Qwen4 indexer cache view).
    ggml_tensor * cache  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kRow, kKv);
    ggml_tensor * pooled = ggml_view_2d(ctx, cache, kWidth, kKv, cache->nb[1],
                                        ggml_row_size(cache->type, kRow - kWidth));
    ggml_tensor * rows   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kWidth, kNr);
    ggml_tensor * idxs   = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, kNr);
    ggml_tensor * out    = ggml_set_rows(ctx, pooled, rows, idxs);
    ggml_set_name(cache, "cache_idx_k_l3");
    ggml_set_name(pooled, "pooled");
    ggml_set_name(rows, "rows");
    ggml_set_name(idxs, "idxs");
    ggml_set_name(out, "out");

    ASSERT_EQ(out->type, GGML_TYPE_F16);
    ASSERT_EQ(out->ne[0], kWidth);
    ASSERT_EQ(out->ne[1], kKv);
    ASSERT_EQ(out->nb[0], ggml_element_size(out));
    ASSERT_EQ(out->nb[1], (size_t) kRow * ggml_element_size(out)) << "the destination is not padded";
    ASSERT_EQ(pooled->nb[1], out->nb[1]);
    ASSERT_EQ(rows->type, GGML_TYPE_F32);
    ASSERT_EQ(idxs->type, GGML_TYPE_I64);
    ASSERT_TRUE(ggml_is_contiguous(rows));
    ASSERT_TRUE(ggml_is_contiguous(idxs));

    // The scheduler asks supports_op once before allocation and again after;
    // the answer must be the same and must be TRUE with the knob on.
    const bool sup_unalloc = ggml_backend_dev_supports_op(dev, out);
    printf("[SET_ROWS STRIDED] supports_op unallocated=%d\n", (int) sup_unalloc);
    EXPECT_TRUE(sup_unalloc) << "padded SET_ROWS not claimed (GGML_GAUDI_SET_ROWS_STRIDED missing?)";

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ASSERT_NE(buf, nullptr) << "device tensor allocation failed";
    const bool sup_alloc = ggml_backend_dev_supports_op(dev, out);
    printf("[SET_ROWS STRIDED] supports_op allocated=%d\n", (int) sup_alloc);
    EXPECT_EQ(sup_unalloc, sup_alloc) << "supports_op differs between the two scheduler passes";
    if (!sup_alloc) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(backend);
        FAIL() << "padded SET_ROWS unclaimed after allocation";
    }
    ASSERT_EQ(out->buffer, cache->buffer);
    ASSERT_EQ((const char *) out->data - (const char *) cache->data, (ptrdiff_t) (kWidth * 2));

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    bool has_set_rows = false;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        if (gf->nodes[i]->op == GGML_OP_SET_ROWS) {
            has_set_rows = true;
        }
    }
    ASSERT_TRUE(has_set_rows) << "the graph does not carry a SET_ROWS node";

    const size_t cache_elems = (size_t) kRow * (size_t) kKv;
    const size_t cache_bytes = cache_elems * sizeof(uint16_t);
    const uint16_t sentinel  = sentinel_bits();
    std::vector<uint16_t> sentinel_cache(cache_elems, sentinel);
    std::vector<uint16_t> want(cache_elems);
    std::vector<uint16_t> got(cache_elems);
    std::vector<float>    rowf((size_t) kWidth * (size_t) kNr);
    std::vector<int64_t>  idxv((size_t) kNr);

    long long total_bad = 0;
    long long bad_iters = 0;
    int       first_it  = -1;
    size_t    first_el  = (size_t) -1;

    for (int it = 0; it < kIters; ++it) {
        // Distinct, non-monotonic rows that change every iteration.
        for (int64_t t = 0; t < kNr; ++t) {
            idxv[(size_t) t] = (t * 7 + it * 3 + 5) % kKv;
        }
        // Small integers are exact in f16; fresh values each iteration so a
        // stale store from the previous iteration cannot match.
        for (int64_t t = 0; t < kNr; ++t) {
            for (int64_t i = 0; i < kWidth; ++i) {
                rowf[(size_t) t * (size_t) kWidth + (size_t) i] =
                    (float) (((t * 37 + i * 3 + it * 11) % 401) - 200);
            }
        }

        // CPU reference over the WHOLE cache: sentinel everywhere, the pooled
        // half of each indexed row replaced by the f16 row.
        want = sentinel_cache;
        for (int64_t t = 0; t < kNr; ++t) {
            const size_t base = (size_t) idxv[(size_t) t] * (size_t) kRow + (size_t) kWidth;
            for (int64_t i = 0; i < kWidth; ++i) {
                want[base + (size_t) i] = f16_bits(rowf[(size_t) t * (size_t) kWidth + (size_t) i]);
            }
        }

        ggml_backend_tensor_set(cache, sentinel_cache.data(), 0, cache_bytes);
        ggml_backend_tensor_set(rows, rowf.data(), 0, rowf.size() * sizeof(float));
        ggml_backend_tensor_set(idxs, idxv.data(), 0, idxv.size() * sizeof(int64_t));

        const enum ggml_status st = ggml_backend_graph_compute(backend, gf);
        ASSERT_EQ(st, GGML_STATUS_SUCCESS) << "graph_compute failed on iteration " << it;
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(cache, got.data(), 0, cache_bytes);

        long long it_bad = 0;
        for (size_t e = 0; e < cache_elems; ++e) {
            if (got[e] == want[e]) {
                continue;
            }
            if (it_bad == 0 && first_el == (size_t) -1) {
                first_el = e;
                first_it = it;
                const size_t r = e / (size_t) kRow;
                const size_t c = e % (size_t) kRow;
                printf("[SET_ROWS STRIDED BAD] it=%d elem=%zu row=%zu col=%zu (%s half) got=0x%04x want=0x%04x\n",
                       it, e, r, c, c < (size_t) kWidth ? "key" : "pooled", got[e], want[e]);
            }
            it_bad++;
        }
        total_bad += it_bad;
        if (it_bad != 0) {
            bad_iters++;
            if (bad_iters <= 2) {
                printf("[SET_ROWS STRIDED BAD] it=%d mismatches=%lld\n", it, it_bad);
            }
        }
    }

    printf("[SET_ROWS STRIDED CHECK] iters=%d width=%lld row_stride=%lld kv=%lld nr=%lld mismatches=%lld "
           "bad_iters=%lld first_it=%d first_elem=%lld\n",
           kIters, (long long) kWidth, (long long) (out->nb[1] / ggml_element_size(out)),
           (long long) kKv, (long long) kNr, total_bad, bad_iters, first_it,
           first_el == (size_t) -1 ? -1LL : (long long) first_el);
    printf("[SET_ROWS STRIDED] descriptor: grep the stderr for kernel=ggml_set_rows_f16 and its t2 line "
           "(d0=(128,1) d1=(64,256))\n");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);

    EXPECT_EQ(total_bad, 0LL) << "padded SET_ROWS wrote wrong rows (first bad element " << first_el
                              << " on iteration " << first_it << ")";
}
