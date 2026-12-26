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

// test-gaudi-mme-resident.cpp — h1455 host gate for the dense MME claim's
// command-block residency core (gaudi-mme-resident.h) and its L10 roles.
//
// Device-free: the real table runs against a fake allocate/upload sink and the
// real plan/bind/build path (the vendored descriptor generator), so upload
// counts and exact bytes are asserted without a card:
//   - key equality and each field's invalidation (exact match, no prefix);
//   - a miss uploads exactly twice and a hit uploads zero, same base/token;
//   - the uploaded images byte-match plan + bind + build_mme_cb_fenced;
//   - cap overflow falls back without evicting; upload/build failure discards
//     the page and never reuses it;
//   - relocation misses and an old token fails validation without an upload;
//   - mme_replay_apply skips a valid resident token, copies token 0 twice and
//     refuses a stale token without copying;
//   - MoE rotation / deferred publish guards and pass-cache clear/evict;
//   - page alignment and both 0x820 and 0x100 layouts fit 0x1000.

#include "../gaudi-launch.h"
#include "../gaudi-mme-desc.h"
#include "../gaudi-mme-resident.h"
#include "../gaudi-pass-table.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ggml::gaudi;
using namespace ggml::gaudi::mme;

constexpr uint64_t kPage0 = 0x10000000ull;

// Fake device: consecutive 4 KiB pages, an upload journal with exact bytes,
// injectable failures and a discard log. Validation never calls the sink.
struct fake_sink final : mme_cb_resident_sink {
    struct upload_rec {
        uint64_t             va = 0;
        std::vector<uint8_t> data;
    };
    uint64_t                 cursor        = kPage0;
    int                      alloc_calls   = 0;
    int                      upload_calls  = 0;
    int                      fail_upload_at = -1;  // 1-based upload call to fail
    bool                     fail_allocate = false;
    bool                     misalign      = false;
    std::function<void()>    on_allocate;  // test hook: runs while allocating a page
    std::vector<upload_rec>  uploads;
    std::vector<uint64_t>    discarded;

    uint64_t allocate_page() override {
        alloc_calls++;
        if (fail_allocate) {
            return 0;
        }
        const uint64_t b = cursor;
        cursor += mme_cb_resident_page_bytes;
        if (on_allocate) {
            on_allocate();
        }
        return misalign ? b + 8 : b;
    }
    bool upload(uint64_t va, const uint8_t * data, size_t n) override {
        upload_calls++;
        uploads.push_back({ va, std::vector<uint8_t>(data, data + n) });
        return fail_upload_at != upload_calls;
    }
    void discard_page(uint64_t va) override { discarded.push_back(va); }
};

// A builder that emits a fixed pattern: fast, for key/cap/relocation tests.
struct pattern_builder final : mme_cb_resident_builder {
    int builds = 0;
    bool build(const mme_cb_resident_key & k, uint64_t, uint8_t * cb0, uint8_t * cb1, std::string *) override {
        builds++;
        std::memset(cb0, 0x11, k.cb_bytes);
        std::memset(cb1, 0x22, k.cb_bytes);
        return true;
    }
};

// The real builder, counted, so a hit can assert no generator/bind/build ran.
struct counting_builder final : mme_resident_cb_builder {
    int builds = 0;
    bool build(const mme_cb_resident_key & k, uint64_t base_va, uint8_t * cb0, uint8_t * cb1,
               std::string * error) override {
        builds++;
        return mme_resident_cb_builder::build(k, base_va, cb0, cb1, error);
    }
};

struct failing_builder final : mme_cb_resident_builder {
    int builds = 0;
    bool build(const mme_cb_resident_key &, uint64_t, uint8_t *, uint8_t *, std::string * error) override {
        builds++;
        if (error != nullptr) {
            *error = "plugin refused the shape";
        }
        return false;
    }
};

mme_cb_resident_key base_key() {
    const desc_shape shape = { 1, 256, 512 };
    const seam_operands ops = { 0x100000ull, 0x200000ull, 0x300000ull, 0xFC101000u, /*bind_sob=*/true };
    return mme_resident_key_for(shape, ops, desc_dtype::fp16, /*fenced=*/true, /*w_transposed=*/true, 0x820u);
}

// Ground truth built straight from the shipped plan + bind + CB emitter
// (uncached planner; the cached planner is byte-identical, pinned elsewhere).
struct expected_images {
    std::array<uint8_t, mme_cb_resident_max_cb_bytes> cb0{};
    std::array<uint8_t, mme_cb_resident_max_cb_bytes> cb1{};
};

expected_images expected_images_for(const mme_cb_resident_key & k, uint64_t base_va) {
    using namespace ggml::gaudi::mme;
    const desc_shape    shape = { k.m, k.n, k.k };
    const seam_operands ops   = { k.a_va, k.b_va, k.c_va, k.sob32, k.bind_sob };
    const desc_dtype    dt    = static_cast<desc_dtype>(k.dtype);
    seam_plan           plan;
    std::string         err;
    const bool          planned =
        k.w_transposed ? plan_fp16_abt_pair(shape, base_va, k.recipe_base_offset, nullptr, 0, &plan, &err, dt, false)
                       : plan_fp16_ab_pair(shape, base_va, k.recipe_base_offset, nullptr, 0, &plan, &err, dt, false);
    EXPECT_TRUE(planned) << err;
    EXPECT_TRUE(bind_seam_operands(&plan, ops, &err, false)) << err;
    expected_images out;
    for (uint32_t e = 0; e < engine_nr; e++) {
        uint8_t *      img = e == 0 ? out.cb0.data() : out.cb1.data();
        const uint32_t n   = k.fenced ? build_mme_cb_fenced(img, mme_cb_resident_max_cb_bytes, plan.desc[e])
                                      : build_mme_cb(img, mme_cb_resident_max_cb_bytes, plan.desc[e]);
        EXPECT_EQ(n, k.cb_bytes);
    }
    return out;
}

prepared_pass_table::mme_record resident_record(const mme_cb_resident_entry & e) {
    prepared_pass_table::mme_record rec;
    rec.present                          = true;
    rec.raw.present                      = 1;
    rec.raw.cb_bytes                     = e.cb_bytes;
    rec.raw.cb_dev_va                    = e.base_va + e.key.recipe_base_offset;
    rec.raw.engine_group                 = e.key.engine_group;
    rec.raw.qid                          = e.key.qid;
    rec.raw.target_value                 = e.key.target_value;
    rec.raw.cmpt_group_index             = e.key.cmpt_group_index;
    rec.raw.recipe_base_index            = e.key.recipe_base_index;
    rec.raw.recipe_base_offset           = e.key.recipe_base_offset;
    rec.raw.cpu_index                    = e.key.cpu_index;
    rec.raw.static_chunks                = e.key.static_chunks;
    rec.raw.static_ecb_list_eng_offset_chunks = e.key.static_ecb_list_eng_offset_chunks;
    rec.raw.single_static_chunk          = e.key.single_static_chunk;
    rec.after_chunks                     = 0;
    rec.fenced                           = e.fenced;
    rec.mme_req                          = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR |
                             GAUDI_MME_REQ_RESETS | GAUDI_MME_REQ_REARM;
    rec.cast_sod                         = 1;
    rec.resident_token                   = e.token;
    rec.resident_digest                  = e.digest;
    // resident records carry no host image copy
    return rec;
}

prepared_pass_table::mme_record legacy_record(uint64_t cb_dev_va, uint32_t cb_bytes) {
    prepared_pass_table::mme_record rec;
    rec.present                = true;
    rec.raw.present            = 1;
    rec.raw.cb_bytes           = cb_bytes;
    rec.raw.cb_dev_va          = cb_dev_va;
    rec.raw.recipe_base_offset = 0x820;
    rec.raw.target_value       = 5;
    rec.raw.cmpt_group_index   = 0;
    rec.fenced                 = cb_bytes == prepared_mme_fenced_bytes;
    rec.mme_req                = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_RESETS;
    rec.cast_sod               = 1;
    rec.cb0.assign(cb_bytes, 0xA5u);
    rec.cb1.assign(cb_bytes, 0x5Au);
    return rec;
}

prepared_pass_table::pass pass_with(std::vector<prepared_pass_table::mme_record> mmes) {
    prepared_pass_table::pass p;
    p.ops = 1;
    for (size_t i = 0; i < 4; i++) {
        p.chunks.push_back({ 0x2000u + (uint64_t) i * 0x40u, 24u, 20u });
    }
    p.mmes = std::move(mmes);
    return p;
}

// ---------------------------------------------------------------------------
// Key equality and every invalidation.
// ---------------------------------------------------------------------------
TEST(GaudiMmeResident, KeyEqualityAndEachFieldInvalidation) {
    const mme_cb_resident_key k0 = base_key();
    EXPECT_EQ(k0, base_key());
    EXPECT_FALSE(k0 != base_key());
    EXPECT_EQ(mme_cb_resident_key_hash{}(k0), mme_cb_resident_key_hash{}(base_key()));
    // The dense key carries the shipped program constants.
    EXPECT_EQ(k0.recipe_base_offset, 0x820u);
    EXPECT_EQ(k0.cb_bytes, 776u);
    EXPECT_TRUE(k0.fenced);
    EXPECT_EQ(k0.recipe_base_index, (uint32_t) RECIPE_IDX_PATCHING);
    EXPECT_EQ(k0.static_chunks, 2u);
    EXPECT_EQ(k0.static_ecb_list_eng_offset_chunks, 1u);
    EXPECT_EQ(k0.single_static_chunk, 1u);
    EXPECT_EQ(k0.engine_group, (uint32_t) SCHED_GROUP_MME_COMPUTE);
    EXPECT_EQ(k0.qid, (uint32_t) GAUDI2_QID_DCORE0_MME_0_0);
    EXPECT_EQ(k0.target_value, 5u);
    EXPECT_EQ(k0.cmpt_group_index, 0u);
    EXPECT_EQ(k0.cpu_index, 0xFEu);
    EXPECT_EQ(k0.pinned_base, 0u);

    fake_sink              sink;
    pattern_builder        builder;
    mme_cb_resident_table  table(sink, 64);
    const mme_cb_resident_result r0 = table.acquire(k0, builder);
    ASSERT_EQ(r0.status, mme_cb_resident_status::inserted);
    ASSERT_NE(r0.token, 0u);
    EXPECT_EQ(sink.upload_calls, 2);
    EXPECT_EQ(builder.builds, 1);

    uint64_t expected_token = r0.token + 1;
    int      expected_uploads = 2;
    auto expect_miss = [&](const char * what, const mme_cb_resident_key & k) {
        ASSERT_NE(k, k0) << what;
        EXPECT_EQ(table.find(k), nullptr) << what << " must miss the exact-equality lookup";
        const mme_cb_resident_result r = table.acquire(k, builder);
        EXPECT_EQ(r.status, mme_cb_resident_status::inserted) << what;
        EXPECT_EQ(r.token, expected_token) << what << " must get its own entry";
        EXPECT_NE(r.base_va, r0.base_va) << what << " must not share the page";
        expected_token++;
        expected_uploads += 2;
        EXPECT_EQ(sink.upload_calls, expected_uploads) << what;
    };

    {
        mme_cb_resident_key k = k0;
        k.m                    = 2;
        expect_miss("m", k);
        // shape, not just the VA: m/n/k each change the descriptor pair
        k = k0;
        k.n = 128;
        expect_miss("n (C_out1 = c + 2*n changes with it)", k);
        k = k0;
        k.k = 256;
        expect_miss("k", k);
    }
    {
        mme_cb_resident_key k = k0;
        k.dtype               = (uint32_t) desc_dtype::bf16;
        expect_miss("dtype", k);
        k = k0;
        k.dtype = (uint32_t) desc_dtype::fp8_143_c_bf16;
        expect_miss("dtype fp8", k);
        k = k0;
        k.w_transposed = false;
        expect_miss("sense (ab vs abt)", k);
        k = k0;
        k.bind_sob = false;
        expect_miss("bind_sob", k);
        k = k0;
        k.fenced   = false;
        k.cb_bytes = 768;
        expect_miss("fence / cb_bytes", k);
        k = k0;
        k.cb_bytes = 768;
        expect_miss("cb_bytes", k);
    }
    {
        mme_cb_resident_key k = k0;
        k.a_va                = k0.a_va + 0x1000;
        expect_miss("a_va", k);
        k = k0;
        k.b_va = k0.b_va + 0x1000;
        expect_miss("b_va", k);
        k = k0;
        k.c_va = k0.c_va + 0x1000;
        expect_miss("c_va (C_out1 = c + 2*n also changes)", k);
        k = k0;
        k.sob32 = k0.sob32 + 8;
        expect_miss("sob32", k);
    }
    {
        mme_cb_resident_key k = k0;
        k.recipe_base_offset  = 0x100;
        expect_miss("recipe_base_offset", k);
        k = k0;
        k.recipe_base_index = (uint32_t) RECIPE_IDX_PATCHING + 1;
        expect_miss("recipe_base_index", k);
        k = k0;
        k.static_chunks = 1;
        expect_miss("static_chunks", k);
        k = k0;
        k.static_ecb_list_eng_offset_chunks = 2;
        expect_miss("static_ecb_list_eng_offset_chunks", k);
        k = k0;
        k.single_static_chunk = 0;
        expect_miss("single_static_chunk", k);
        k = k0;
        k.engine_group = 1;
        expect_miss("engine_group", k);
        k = k0;
        k.qid = k0.qid + 1;
        expect_miss("qid", k);
        k = k0;
        k.target_value = 25;
        expect_miss("target_value", k);
        k = k0;
        k.cmpt_group_index = 1;
        expect_miss("cmpt_group_index", k);
        k = k0;
        k.cpu_index = 0xFF;
        expect_miss("cpu_index", k);
        k = k0;
        k.pinned_base = 0x30000000ull;
        expect_miss("pinned base", k);
    }
    // The original entry was never evicted or overwritten.
    const mme_cb_resident_entry * e0 = table.find(k0);
    ASSERT_NE(e0, nullptr);
    EXPECT_EQ(e0->base_va, r0.base_va);
    EXPECT_EQ(e0->token, r0.token);
    EXPECT_EQ(e0->digest, r0.digest);
    EXPECT_EQ(sink.upload_calls, expected_uploads);
    EXPECT_TRUE(table.validate(r0.token, r0.base_va + 0x820u, 0x820u, r0.digest));
    EXPECT_EQ(table.size(), expected_token - 1);  // one entry per distinct key inserted
}

// ---------------------------------------------------------------------------
// Miss uploads exactly twice; hit uploads zero, same base/token; bytes match.
// ---------------------------------------------------------------------------
TEST(GaudiMmeResident, MissUploadsTwiceThenHitZeroAndBytesMatch) {
    const mme_cb_resident_key k = base_key();
    fake_sink                 sink;
    mme_cb_resident_table     table(sink);
    counting_builder          builder;

    const mme_cb_resident_result r = table.acquire(k, builder);
    ASSERT_EQ(r.status, mme_cb_resident_status::inserted);
    ASSERT_NE(r.token, 0u);
    ASSERT_NE(r.base_va, 0u);
    EXPECT_EQ(r.base_va % mme_cb_resident_page_bytes, 0u) << "page base must be 4 KiB aligned";
    EXPECT_EQ(sink.alloc_calls, 1);
    EXPECT_EQ(sink.upload_calls, 2) << "a miss uploads CB0 and CB1 exactly once each";
    EXPECT_EQ(builder.builds, 1);
    ASSERT_EQ(sink.uploads.size(), 2u);
    EXPECT_EQ(sink.uploads[0].va, r.base_va + 0x820u);
    EXPECT_EQ(sink.uploads[1].va, r.base_va + 0x820u + mme_cb_resident_engine_stride);
    EXPECT_EQ(sink.uploads[0].data.size(), 776u);
    EXPECT_EQ(sink.uploads[1].data.size(), 776u);

    const expected_images want = expected_images_for(k, 0);
    EXPECT_EQ(sink.uploads[0].data, std::vector<uint8_t>(want.cb0.begin(), want.cb0.end()));
    EXPECT_EQ(sink.uploads[1].data, std::vector<uint8_t>(want.cb1.begin(), want.cb1.end()));
    EXPECT_EQ(mme_cb_resident_digest(want.cb0.data(), 776u, want.cb1.data(), 776u), r.digest);

    const mme_cb_resident_entry * e = table.find(k);
    ASSERT_NE(e, nullptr);
    EXPECT_EQ(e->base_va, r.base_va);
    EXPECT_EQ(e->token, r.token);
    EXPECT_EQ(e->digest, r.digest);
    EXPECT_EQ(e->cb0, want.cb0);
    EXPECT_EQ(e->cb1, want.cb1);
    EXPECT_TRUE(table.validate(r.token, e->base_va + 0x820u, 0x820u, r.digest));

    // Hit: same base and token, zero uploads/allocations and no builder call.
    const mme_cb_resident_result hit = table.acquire(k, builder);
    EXPECT_EQ(hit.status, mme_cb_resident_status::hit);
    EXPECT_EQ(hit.base_va, r.base_va);
    EXPECT_EQ(hit.token, r.token);
    EXPECT_EQ(hit.digest, r.digest);
    EXPECT_EQ(sink.upload_calls, 2) << "a hit must not upload";
    EXPECT_EQ(sink.alloc_calls, 1) << "a hit must not allocate";
    EXPECT_EQ(builder.builds, 1) << "a hit must not plan/bind/build";
    EXPECT_EQ(table.size(), 1u);
}

// ---------------------------------------------------------------------------
// Trace is not part of the key and must not change the uploaded bytes.
// ---------------------------------------------------------------------------
TEST(GaudiMmeResident, TraceDoesNotChangeKeyOrBytes) {
    // Each arm builds its key with its own trace setting; trace is not a key
    // field, so the two keys must be equal and either must hit the other's
    // entry with the same base/token/digest.
    const mme_cb_resident_key k_on = base_key();
    const mme_cb_resident_key k_off = base_key();
    fake_sink                 sink_on, sink_off;
    mme_cb_resident_table     table_on(sink_on), table_off(sink_off);
    mme_resident_cb_builder   on, off;
    on.trace  = true;
    off.trace = false;

    const mme_cb_resident_result r_on  = table_on.acquire(k_on, on);
    const mme_cb_resident_result r_off = table_off.acquire(k_off, off);
    ASSERT_TRUE(r_on.ok());
    ASSERT_TRUE(r_off.ok());
    EXPECT_EQ(k_on, k_off) << "trace is not a key field";
    EXPECT_NE(table_on.find(k_off), nullptr);
    EXPECT_NE(table_off.find(k_on), nullptr);
    ASSERT_EQ(sink_on.uploads.size(), 2u);
    ASSERT_EQ(sink_off.uploads.size(), 2u);
    EXPECT_EQ(sink_on.uploads[0].data, sink_off.uploads[0].data) << "trace-on bytes == trace-off bytes";
    EXPECT_EQ(sink_on.uploads[1].data, sink_off.uploads[1].data);
    EXPECT_EQ(r_on.digest, r_off.digest);
    EXPECT_FALSE(on.trace_line.empty()) << "trace-on captures the BOUND line";
    EXPECT_TRUE(off.trace_line.empty());

    const expected_images want = expected_images_for(k_on, 0);
    EXPECT_EQ(sink_on.uploads[0].data, std::vector<uint8_t>(want.cb0.begin(), want.cb0.end()));
    EXPECT_EQ(sink_on.uploads[1].data, std::vector<uint8_t>(want.cb1.begin(), want.cb1.end()));

    // A trace-off key attains the trace-on entry (same base and token), and a
    // trace-on hit keeps the stored bytes/digest and builds nothing.
    const mme_cb_resident_result cross = table_on.acquire(k_off, off);
    EXPECT_EQ(cross.status, mme_cb_resident_status::hit);
    EXPECT_EQ(cross.token, r_on.token);
    EXPECT_EQ(cross.base_va, r_on.base_va);
    EXPECT_EQ(cross.digest, r_on.digest);
    EXPECT_EQ(sink_on.upload_calls, 2);
    mme_resident_cb_builder trace_hit;
    trace_hit.trace = true;
    const mme_cb_resident_result again = table_on.acquire(k_on, trace_hit);
    EXPECT_EQ(again.status, mme_cb_resident_status::hit);
    EXPECT_EQ(again.digest, r_on.digest);
    EXPECT_EQ(sink_on.upload_calls, 2);
}

// ---------------------------------------------------------------------------
// Page alignment; both 0x820 and 0x100 layouts (fenced and unfenced) fit.
// ---------------------------------------------------------------------------
TEST(GaudiMmeResident, AlignmentAndBothLayoutsFitOnePage) {
    EXPECT_EQ(mme_cb_resident_page_bytes, 0x1000u);
    EXPECT_TRUE(mme_cb_resident_layout_fits(0x820u, 776u));
    EXPECT_TRUE(mme_cb_resident_layout_fits(0x820u, 768u));
    EXPECT_TRUE(mme_cb_resident_layout_fits(0x100u, 776u));
    EXPECT_TRUE(mme_cb_resident_layout_fits(0x100u, 768u));
    EXPECT_TRUE(mme_cb_resident_layout_fits(0x900u, 768u));  // 0x900+0x400+0x300 == 0x1000
    EXPECT_FALSE(mme_cb_resident_layout_fits(0x901u, 768u));
    EXPECT_FALSE(mme_cb_resident_layout_fits(0x900u, 776u));
    EXPECT_FALSE(mme_cb_resident_layout_fits(0xF00u, 768u));
    // Both ends stay inside the page.
    EXPECT_LE(0x820u + mme_cb_resident_engine_stride + 776u, mme_cb_resident_page_bytes);
    EXPECT_LE(0x100u + mme_cb_resident_engine_stride + 776u, mme_cb_resident_page_bytes);

    fake_sink             sink;
    mme_cb_resident_table table(sink);
    counting_builder      builder;

    // 0x820 fenced.
    const mme_cb_resident_key k820 = base_key();
    const mme_cb_resident_result r820 = table.acquire(k820, builder);
    ASSERT_TRUE(r820.ok());
    EXPECT_EQ(r820.base_va % 0x1000u, 0u);
    EXPECT_EQ(sink.uploads[0].va, r820.base_va + 0x820u);
    EXPECT_EQ(sink.uploads[1].va, r820.base_va + 0x820u + 0x400u);
    EXPECT_LE(sink.uploads[1].va + 776u, r820.base_va + 0x1000u);

    // 0x100 fenced, its own page.
    mme_cb_resident_key k100 = base_key();
    k100.recipe_base_offset  = 0x100u;
    const mme_cb_resident_result r100 = table.acquire(k100, builder);
    ASSERT_TRUE(r100.ok());
    EXPECT_NE(r100.base_va, r820.base_va);
    EXPECT_EQ(r100.base_va % 0x1000u, 0u);
    ASSERT_EQ(sink.uploads.size(), 4u);
    EXPECT_EQ(sink.uploads[2].va, r100.base_va + 0x100u);
    EXPECT_EQ(sink.uploads[3].va, r100.base_va + 0x100u + 0x400u);
    EXPECT_LE(sink.uploads[3].va + 776u, r100.base_va + 0x1000u);

    // 0x820 unfenced (768 B, no head packet).
    mme_cb_resident_key k768 = base_key();
    k768.fenced              = false;
    k768.cb_bytes            = 768u;
    const mme_cb_resident_result r768 = table.acquire(k768, builder);
    ASSERT_TRUE(r768.ok());
    ASSERT_EQ(sink.uploads.size(), 6u);
    EXPECT_EQ(sink.uploads[4].data.size(), 768u);
    EXPECT_EQ(sink.uploads[5].data.size(), 768u);
    EXPECT_EQ(sink.uploads[4].va, r768.base_va + 0x820u);
    EXPECT_LE(sink.uploads[5].va + 768u, r768.base_va + 0x1000u);
    const expected_images want768 = expected_images_for(k768, 0);
    EXPECT_EQ(sink.uploads[4].data, std::vector<uint8_t>(want768.cb0.begin(), want768.cb0.begin() + 768));
    EXPECT_EQ(sink.uploads[5].data, std::vector<uint8_t>(want768.cb1.begin(), want768.cb1.begin() + 768));
}

// ---------------------------------------------------------------------------
// Cap overflow falls back without evicting.
// ---------------------------------------------------------------------------
TEST(GaudiMmeResident, CapOverflowFallsBackWithoutEvicting) {
    fake_sink             sink;
    pattern_builder       builder;
    mme_cb_resident_table table(sink, /*cap=*/2);

    const mme_cb_resident_result r1 = table.acquire(base_key(), builder);
    mme_cb_resident_key          k2 = base_key();
    k2.b_va                         = 0x220000ull;
    const mme_cb_resident_result r2 = table.acquire(k2, builder);
    ASSERT_TRUE(r1.ok());
    ASSERT_TRUE(r2.ok());
    EXPECT_EQ(sink.upload_calls, 4);
    EXPECT_EQ(sink.alloc_calls, 2);
    EXPECT_EQ(table.size(), 2u);

    const mme_cb_resident_entry e1_before = *table.find(base_key());
    const mme_cb_resident_entry e2_before = *table.find(k2);

    mme_cb_resident_key k3 = base_key();
    k3.b_va                = 0x240000ull;
    const mme_cb_resident_result r3 = table.acquire(k3, builder);
    EXPECT_EQ(r3.status, mme_cb_resident_status::table_full);
    EXPECT_FALSE(r3.ok());
    EXPECT_EQ(r3.token, 0u) << "overflow falls back to the shared slot-3 path with token 0";
    EXPECT_EQ(r3.base_va, 0u);
    EXPECT_EQ(table.find(k3), nullptr);
    EXPECT_EQ(sink.upload_calls, 4) << "overflow must not upload";
    EXPECT_EQ(sink.alloc_calls, 2) << "overflow must not allocate a page";
    EXPECT_EQ(builder.builds, 2) << "overflow must not build";
    EXPECT_TRUE(sink.discarded.empty());

    // No eviction: both existing entries are untouched and still validate.
    const mme_cb_resident_entry * e1 = table.find(base_key());
    const mme_cb_resident_entry * e2 = table.find(k2);
    ASSERT_NE(e1, nullptr);
    ASSERT_NE(e2, nullptr);
    EXPECT_EQ(e1->base_va, e1_before.base_va);
    EXPECT_EQ(e1->token, e1_before.token);
    EXPECT_EQ(e1->cb0, e1_before.cb0);
    EXPECT_EQ(e1->cb1, e1_before.cb1);
    EXPECT_EQ(e2->base_va, e2_before.base_va);
    EXPECT_EQ(e2->token, e2_before.token);
    EXPECT_EQ(e2->cb0, e2_before.cb0);
    EXPECT_EQ(e2->cb1, e2_before.cb1);
    EXPECT_TRUE(table.validate(r1.token, r1.base_va + 0x820u, 0x820u, r1.digest));
    EXPECT_TRUE(table.validate(r2.token, r2.base_va + 0x820u, 0x820u, r2.digest));
    EXPECT_EQ(table.acquire(base_key(), builder).status, mme_cb_resident_status::hit);
    EXPECT_EQ(table.acquire(k2, builder).status, mme_cb_resident_status::hit);
    EXPECT_EQ(sink.upload_calls, 4);

    // An invalid layout is refused before any page/upload too, without evicting.
    mme_cb_resident_key kbad = base_key();
    kbad.recipe_base_offset  = 0xF00u;
    const mme_cb_resident_result rbad = table.acquire(kbad, builder);
    EXPECT_FALSE(rbad.ok());
    EXPECT_EQ(sink.upload_calls, 4);
    EXPECT_EQ(sink.alloc_calls, 2);
    EXPECT_EQ(table.size(), 2u);
    EXPECT_NE(table.find(base_key()), nullptr);
}

// ---------------------------------------------------------------------------
// Relocation misses; old token fails validation against the new record with no
// upload; a fresh table (empty / rebuilt) rejects the old token too.
// ---------------------------------------------------------------------------
TEST(GaudiMmeResident, RelocationMissesAndOldTokenFailsValidationWithoutUpload) {
    fake_sink             sink;
    mme_cb_resident_table table(sink);
    counting_builder      builder;

    const mme_cb_resident_key k_old = base_key();
    const mme_cb_resident_result r_old = table.acquire(k_old, builder);
    ASSERT_TRUE(r_old.ok());
    const mme_cb_resident_entry e_old = *table.find(k_old);
    const uint64_t cb_old = e_old.base_va + e_old.key.recipe_base_offset;
    EXPECT_TRUE(table.validate(r_old.token, cb_old, e_old.key.recipe_base_offset, r_old.digest));

    // Same logical claim with a relocated weight (new B VA).
    mme_cb_resident_key k_new = k_old;
    k_new.b_va                = 0x280000ull;
    const mme_cb_resident_result r_new = table.acquire(k_new, builder);
    ASSERT_EQ(r_new.status, mme_cb_resident_status::inserted);
    EXPECT_NE(r_new.base_va, r_old.base_va) << "relocation gets a new page";
    EXPECT_NE(r_new.token, r_old.token);
    EXPECT_NE(r_new.digest, r_old.digest) << "the CB bytes encode B, so the digest moves";
    EXPECT_EQ(sink.upload_calls, 4) << "two uploads for the old claim, two for the new";

    const mme_cb_resident_entry e_new = *table.find(k_new);
    const uint64_t cb_new = e_new.base_va + e_new.key.recipe_base_offset;

    // The old token is bound to the old entry: validating it against the NEW
    // record (new base and new digest) fails, and validation never uploads.
    EXPECT_FALSE(table.validate(r_old.token, cb_new, e_new.key.recipe_base_offset, r_new.digest));
    EXPECT_FALSE(table.validate(r_old.token, cb_new, e_new.key.recipe_base_offset, r_old.digest));
    EXPECT_FALSE(table.validate(r_old.token, cb_old, e_new.key.recipe_base_offset, r_new.digest));
    EXPECT_FALSE(table.validate(r_old.token, cb_old, 0x100u, r_old.digest));
    EXPECT_FALSE(table.validate(r_old.token, cb_old + 4u, e_old.key.recipe_base_offset, r_old.digest));
    EXPECT_FALSE(table.validate(r_new.token, cb_old, e_old.key.recipe_base_offset, r_old.digest));
    EXPECT_FALSE(table.validate(0u, cb_old, e_old.key.recipe_base_offset, r_old.digest));
    EXPECT_FALSE(table.validate(r_new.token + 100u, cb_new, e_new.key.recipe_base_offset, r_new.digest));
    EXPECT_EQ(sink.upload_calls, 4) << "validation must never upload";
    EXPECT_EQ(sink.alloc_calls, 2);

    // Immutable entries: both old and new stay valid for their own records.
    EXPECT_TRUE(table.validate(r_old.token, cb_old, e_old.key.recipe_base_offset, r_old.digest));
    EXPECT_TRUE(table.validate(r_new.token, cb_new, e_new.key.recipe_base_offset, r_new.digest));
    EXPECT_EQ(sink.upload_calls, 4);

    // A fresh table has no such entry: the old token fails there too.
    fake_sink             fresh_sink;
    mme_cb_resident_table fresh(fresh_sink);
    EXPECT_FALSE(fresh.validate(r_old.token, cb_old, e_old.key.recipe_base_offset, r_old.digest));
    EXPECT_EQ(fresh_sink.upload_calls, 0);
}

// ---------------------------------------------------------------------------
// Mark resident only after both uploads return true; invalidate the page on
// failure and never hand it out again.
// ---------------------------------------------------------------------------
TEST(GaudiMmeResident, UploadOrBuildFailureDiscardsPageAndNeverReusesIt) {
    const mme_cb_resident_key k = base_key();

    // Second upload fails: the page is discarded, no entry, token 0.
    {
        fake_sink             sink;
        counting_builder      builder;
        mme_cb_resident_table table(sink);
        sink.fail_upload_at   = 2;
        const mme_cb_resident_result r = table.acquire(k, builder);
        EXPECT_EQ(r.status, mme_cb_resident_status::upload_failed);
        EXPECT_FALSE(r.ok());
        EXPECT_EQ(r.token, 0u);
        EXPECT_EQ(r.base_va, 0u);
        EXPECT_EQ(table.size(), 0u);
        EXPECT_EQ(table.find(k), nullptr);
        ASSERT_EQ(sink.uploads.size(), 2u) << "CB0 landed, CB1 failed";
        EXPECT_EQ(sink.uploads[0].va, kPage0 + 0x820u);
        ASSERT_EQ(sink.discarded.size(), 1u);
        EXPECT_EQ(sink.discarded[0], kPage0);

        // Next miss gets the next page, never the discarded one.
        sink.fail_upload_at = -1;
        const mme_cb_resident_result retry = table.acquire(k, builder);
        ASSERT_EQ(retry.status, mme_cb_resident_status::inserted);
        EXPECT_NE(retry.base_va, kPage0);
        EXPECT_EQ(retry.base_va % 0x1000u, 0u);
        EXPECT_EQ(sink.alloc_calls, 2);
        EXPECT_EQ(sink.upload_calls, 4);
        EXPECT_EQ(sink.discarded.size(), 1u);
        EXPECT_EQ(sink.upload_calls, 4) << "the failed page was never uploaded to again";
        EXPECT_NE(table.find(k), nullptr);
        EXPECT_TRUE(table.validate(retry.token, retry.base_va + 0x820u, 0x820u, retry.digest));
    }

    // First upload fails: only one upload attempted, page discarded.
    {
        fake_sink             sink;
        pattern_builder       builder;
        mme_cb_resident_table table(sink);
        sink.fail_upload_at   = 1;
        const mme_cb_resident_result r = table.acquire(k, builder);
        EXPECT_EQ(r.status, mme_cb_resident_status::upload_failed);
        EXPECT_FALSE(r.ok());
        EXPECT_EQ(sink.upload_calls, 1);
        EXPECT_EQ(table.size(), 0u);
        ASSERT_EQ(sink.discarded.size(), 1u);
        EXPECT_EQ(sink.discarded[0], kPage0);
    }

    // Allocation failure (and an unaligned page) -> allocate_failed, no build.
    {
        fake_sink             sink;
        pattern_builder       builder;
        mme_cb_resident_table table(sink);
        sink.fail_allocate = true;
        const mme_cb_resident_result r = table.acquire(k, builder);
        EXPECT_EQ(r.status, mme_cb_resident_status::allocate_failed);
        EXPECT_FALSE(r.ok());
        EXPECT_EQ(sink.upload_calls, 0);
        EXPECT_EQ(builder.builds, 0);
        EXPECT_TRUE(sink.discarded.empty());

        sink.fail_allocate = false;
        sink.misalign      = true;
        const mme_cb_resident_result r2 = table.acquire(k, builder);
        EXPECT_EQ(r2.status, mme_cb_resident_status::allocate_failed);
        EXPECT_FALSE(r2.ok());
        EXPECT_EQ(sink.uploads.size(), 0u);
        EXPECT_EQ(builder.builds, 0);
        ASSERT_EQ(sink.discarded.size(), 1u) << "an unaligned page is discarded";
        EXPECT_EQ(table.size(), 0u);
    }

    // Builder refusal -> build_failed with the builder diagnostic, page discarded.
    {
        fake_sink             sink;
        failing_builder       builder;
        mme_cb_resident_table table(sink);
        const mme_cb_resident_result r = table.acquire(k, builder);
        EXPECT_EQ(r.status, mme_cb_resident_status::build_failed);
        EXPECT_FALSE(r.ok());
        EXPECT_EQ(r.error, "plugin refused the shape");
        EXPECT_EQ(builder.builds, 1);
        EXPECT_EQ(sink.upload_calls, 0);
        EXPECT_EQ(sink.alloc_calls, 1);
        ASSERT_EQ(sink.discarded.size(), 1u);
        EXPECT_EQ(sink.discarded[0], kPage0);
        EXPECT_EQ(table.size(), 0u);
    }
}

// ---------------------------------------------------------------------------
// A duplicate key inserted between the lookup and the emplace (a reentrant
// caller) returns the existing immutable entry and discards the freshly
// allocated page instead of handing out a second base/token.
// ---------------------------------------------------------------------------
TEST(GaudiMmeResident, DuplicateEmplaceReturnsExistingAndDiscardsFreshPage) {
    fake_sink             sink;
    mme_cb_resident_table table(sink);
    pattern_builder       inner;
    bool                  nested = false;
    sink.on_allocate = [&]() {
        if (nested) {
            return;
        }
        nested = true;
        // Re-enters the table while the outer acquire is between find() and
        // emplace(): the nested call wins the key and its page.
        const mme_cb_resident_result r = table.acquire(base_key(), inner);
        EXPECT_EQ(r.status, mme_cb_resident_status::inserted);
    };
    pattern_builder outer;
    const mme_cb_resident_result res = table.acquire(base_key(), outer);
    ASSERT_EQ(res.status, mme_cb_resident_status::hit) << "the existing entry is returned, not the fresh page";
    const mme_cb_resident_entry * e = table.find(base_key());
    ASSERT_NE(e, nullptr);
    EXPECT_EQ(res.base_va, e->base_va);
    EXPECT_EQ(res.token, e->token);
    EXPECT_EQ(res.digest, e->digest);
    EXPECT_EQ(table.size(), 1u);
    EXPECT_EQ(inner.builds, 1);
    EXPECT_EQ(outer.builds, 1) << "the outer build ran before the duplicate emplace was known";
    EXPECT_EQ(sink.alloc_calls, 2);
    EXPECT_EQ(sink.upload_calls, 4) << "nested pair + outer pair before the discard";
    EXPECT_NE(e->base_va, kPage0) << "the live entry owns the nested acquire's page";
    ASSERT_EQ(sink.discarded.size(), 1u);
    EXPECT_EQ(sink.discarded[0], kPage0) << "the freshly allocated page is discarded, never reused";
    EXPECT_TRUE(table.validate(e->token, e->base_va + 0x820u, 0x820u, e->digest));

    // A later hit returns the same entry; the discarded page is never touched.
    const mme_cb_resident_result again = table.acquire(base_key(), outer);
    EXPECT_EQ(again.status, mme_cb_resident_status::hit);
    EXPECT_EQ(again.base_va, e->base_va);
    EXPECT_EQ(again.token, e->token);
    EXPECT_EQ(sink.alloc_calls, 2);
    EXPECT_EQ(sink.upload_calls, 4);
}

// ---------------------------------------------------------------------------
// L10 replay: valid token skips both copies, token 0 copies twice, stale
// token refuses without copying anything.
// ---------------------------------------------------------------------------
TEST(GaudiMmeResident, ReplayApplySkipsResidentCopiesLegacyAndRefusesStale) {
    fake_sink             sink;
    mme_cb_resident_table table(sink);
    counting_builder      builder;
    const mme_cb_resident_result r = table.acquire(base_key(), builder);
    ASSERT_TRUE(r.ok());
    const mme_cb_resident_entry e = *table.find(base_key());

    auto validate = [&table](uint64_t token, uint64_t cb_dev_va, uint32_t offset, uint64_t digest) {
        return table.validate(token, cb_dev_va, offset, digest);
    };

    // 1) Valid resident token: zero copies, pending installed, flags cleared.
    {
        const prepared_pass_table::pass p = pass_with({ resident_record(e) });
        ASSERT_TRUE(prepared_mme_valid(p));
        EXPECT_EQ(prepared_mme_resident_refusal(p, validate), nullptr);
        std::vector<prepared_pass_table::mme_record> pending;
        bool                                         cast_armed = true, fence_armed = true;
        int                                          copies = 0;
        std::string                                  why;
        auto copy = [&](uint64_t, const std::vector<uint8_t> &) {
            copies++;
            return true;
        };
        ASSERT_TRUE(mme_replay_apply(p, pending, cast_armed, fence_armed, copy, &why, validate)) << why;
        EXPECT_EQ(copies, 0) << "a valid resident token skips both copies";
        EXPECT_EQ(sink.upload_calls, 2);
        EXPECT_FALSE(cast_armed);
        EXPECT_FALSE(fence_armed);
        ASSERT_EQ(pending.size(), 1u);
        EXPECT_EQ(pending[0].raw.cb_dev_va, e.base_va + 0x820u);
        EXPECT_EQ(pending[0].raw.recipe_base_offset, 0x820u);
        EXPECT_EQ(pending[0].resident_token, e.token);
        EXPECT_EQ(pending[0].resident_digest, e.digest);
        EXPECT_TRUE(pending[0].cb0.empty());
        EXPECT_TRUE(pending[0].cb1.empty());
    }

    // 2) Token 0 (legacy / fallback / MoE): exactly two copies, existing 6-arg
    //    call shape (no validator) byte-identical.
    {
        const prepared_pass_table::mme_record m = legacy_record(0x40000820ull, 776u);
        const prepared_pass_table::pass       p = pass_with({ m });
        ASSERT_TRUE(prepared_mme_valid(p));
        std::vector<prepared_pass_table::mme_record> pending;
        bool                                         cast_armed = true, fence_armed = true;
        std::vector<std::pair<uint64_t, std::vector<uint8_t>>> copied;
        std::string                                            why;
        auto copy = [&](uint64_t va, const std::vector<uint8_t> & img) {
            copied.push_back({ va, img });
            return true;
        };
        ASSERT_TRUE(mme_replay_apply(p, pending, cast_armed, fence_armed, copy, &why)) << why;
        ASSERT_EQ(copied.size(), 2u);
        EXPECT_EQ(copied[0].first, 0x40000820ull);
        EXPECT_EQ(copied[1].first, 0x40000820ull + prepared_mme_engine_stride);
        EXPECT_EQ(copied[0].second, m.cb0);
        EXPECT_EQ(copied[1].second, m.cb1);
        EXPECT_FALSE(cast_armed);
        EXPECT_FALSE(fence_armed);
        ASSERT_EQ(pending.size(), 1u);
        EXPECT_EQ(pending[0].resident_token, 0u);
    }

    // 3) Stale token: mismatched digest or base refuses without any copy and
    //    clears a pre-existing pending list.
    {
        prepared_pass_table::mme_record m = resident_record(e);
        m.resident_digest ^= 1u;
        const prepared_pass_table::pass p = pass_with({ m });
        ASSERT_TRUE(prepared_mme_valid(p));
        EXPECT_NE(prepared_mme_resident_refusal(p, validate), nullptr);

        std::vector<prepared_pass_table::mme_record> pending = { legacy_record(0x40000820ull, 776u) };
        bool                                         cast_armed = true, fence_armed = true;
        int                                          copies = 0;
        std::string                                  why;
        auto copy = [&](uint64_t, const std::vector<uint8_t> &) {
            copies++;
            return true;
        };
        EXPECT_FALSE(mme_replay_apply(p, pending, cast_armed, fence_armed, copy, &why, validate));
        EXPECT_EQ(copies, 0) << "a stale token must refuse without copying";
        EXPECT_TRUE(pending.empty());
        EXPECT_NE(why.find("stale"), std::string::npos) << why;
        EXPECT_TRUE(cast_armed);
        EXPECT_TRUE(fence_armed);
        EXPECT_EQ(sink.upload_calls, 2) << "refusal must not upload to the stale address";
    }
    {
        prepared_pass_table::mme_record m = resident_record(e);
        m.raw.cb_dev_va += 0x1000u;  // base + offset no longer matches
        const prepared_pass_table::pass p = pass_with({ m });
        std::vector<prepared_pass_table::mme_record> pending;
        bool                                         cast_armed = true, fence_armed = true;
        int                                          copies = 0;
        std::string                                  why;
        auto copy = [&](uint64_t, const std::vector<uint8_t> &) {
            copies++;
            return true;
        };
        EXPECT_FALSE(mme_replay_apply(p, pending, cast_armed, fence_armed, copy, &why, validate));
        EXPECT_EQ(copies, 0);
        EXPECT_TRUE(pending.empty());
        EXPECT_NE(why.find("stale"), std::string::npos) << why;
    }

    // 4) A nonzero token without a validator is refused on trust, never copied.
    {
        const prepared_pass_table::pass p = pass_with({ resident_record(e) });
        std::vector<prepared_pass_table::mme_record> pending;
        bool                                         cast_armed = true, fence_armed = true;
        int                                          copies = 0;
        std::string                                  why;
        auto copy = [&](uint64_t, const std::vector<uint8_t> &) {
            copies++;
            return true;
        };
        EXPECT_FALSE(mme_replay_apply(p, pending, cast_armed, fence_armed, copy, &why));
        EXPECT_EQ(copies, 0);
        EXPECT_TRUE(pending.empty());
        EXPECT_NE(why.find("validator"), std::string::npos) << why;
    }

    // 5) Mixed pass: one valid resident + one token 0 -> only legacy copied;
    //    one valid resident + one stale -> zero copies (all-or-nothing).
    {
        const prepared_pass_table::mme_record legacy = legacy_record(0x40000826ull, 768u);
        const prepared_pass_table::pass       p = pass_with({ resident_record(e), legacy });
        ASSERT_TRUE(prepared_mme_valid(p));
        std::vector<prepared_pass_table::mme_record> pending;
        bool                                         cast_armed = true, fence_armed = true;
        int                                          copies = 0;
        std::vector<uint64_t>                        vas;
        std::string                                  why;
        auto copy = [&](uint64_t va, const std::vector<uint8_t> &) {
            copies++;
            vas.push_back(va);
            return true;
        };
        ASSERT_TRUE(mme_replay_apply(p, pending, cast_armed, fence_armed, copy, &why, validate)) << why;
        EXPECT_EQ(copies, 2);
        ASSERT_EQ(vas.size(), 2u);
        EXPECT_EQ(vas[0], 0x40000826ull);
        EXPECT_EQ(vas[1], 0x40000826ull + prepared_mme_engine_stride);
        EXPECT_EQ(pending.size(), 2u);
    }
    {
        prepared_pass_table::mme_record stale = resident_record(e);
        stale.resident_token                  = e.token + 7u;  // no such entry
        const prepared_pass_table::pass p = pass_with({ resident_record(e), stale });
        std::vector<prepared_pass_table::mme_record> pending = { legacy_record(0x40000820ull, 776u) };
        bool                                         cast_armed = true, fence_armed = true;
        int                                          copies = 0;
        std::string                                  why;
        auto copy = [&](uint64_t, const std::vector<uint8_t> &) {
            copies++;
            return true;
        };
        EXPECT_FALSE(mme_replay_apply(p, pending, cast_armed, fence_armed, copy, &why, validate));
        EXPECT_EQ(copies, 0) << "no record copies once any token in the pass is stale";
        EXPECT_TRUE(pending.empty());
    }
}

// ---------------------------------------------------------------------------
// Structural refusals and the unchanged store gates.
// ---------------------------------------------------------------------------
TEST(GaudiMmeResident, ResidentRefusalAndStoreRulesKeepLegacyGates) {
    fake_sink             sink;
    mme_cb_resident_table table(sink);
    counting_builder      builder;
    const mme_cb_resident_result r = table.acquire(base_key(), builder);
    ASSERT_TRUE(r.ok());
    const mme_cb_resident_entry e = *table.find(base_key());
    auto validate = [&table](uint64_t token, uint64_t cb_dev_va, uint32_t offset, uint64_t digest) {
        return table.validate(token, cb_dev_va, offset, digest);
    };

    EXPECT_TRUE(prepared_mme_valid(pass_with({ resident_record(e) })));
    EXPECT_EQ(prepared_mme_store_refusal(pass_with({ resident_record(e) }), /*depth_one=*/true,
                                         /*vendor_init=*/true),
              nullptr);

    // Same record with its full images present is accepted too.
    {
        prepared_pass_table::mme_record m = resident_record(e);
        m.cb0.assign(e.cb_bytes, 0x66u);
        m.cb1.assign(e.cb_bytes, 0x77u);
        EXPECT_TRUE(prepared_mme_valid(pass_with({ m })));
    }

    // Deferred (batched MoE) records never carry a resident token.
    {
        prepared_pass_table::mme_record m = resident_record(e);
        m.cb_deferred                     = true;
        const char * why                  = prepared_mme_refusal(pass_with({ m }));
        ASSERT_NE(why, nullptr);
        EXPECT_NE(std::string(why).find("deferred"), std::string::npos) << why;
    }
    // A resident token needs a digest.
    {
        prepared_pass_table::mme_record m = resident_record(e);
        m.resident_digest                 = 0;
        const char * why                  = prepared_mme_refusal(pass_with({ m }));
        ASSERT_NE(why, nullptr);
        EXPECT_NE(std::string(why).find("digest"), std::string::npos) << why;
    }
    // A resident record may omit both images, but not half of them.
    {
        prepared_pass_table::mme_record m = resident_record(e);
        m.cb0.assign(e.cb_bytes, 0x66u);
        const char * why = prepared_mme_refusal(pass_with({ m }));
        ASSERT_NE(why, nullptr);
        EXPECT_NE(std::string(why).find("CB image size"), std::string::npos) << why;
    }
    // Token 0 keeps the strict image-size rule byte for byte.
    {
        prepared_pass_table::mme_record m = legacy_record(0x40000820ull, 776u);
        m.cb0.clear();
        const char * why = prepared_mme_refusal(pass_with({ m }));
        ASSERT_NE(why, nullptr);
        EXPECT_NE(std::string(why).find("CB image size"), std::string::npos) << why;
    }

    // Resident validator rejects mismatched base/offset or digest by name.
    {
        const prepared_pass_table::pass p = pass_with({ resident_record(e) });
        prepared_pass_table::mme_record bad = resident_record(e);
        bad.raw.recipe_base_offset          = 0x100u;
        bad.raw.cb_dev_va                   = e.base_va + 0x820u;  // offset disagrees
        EXPECT_NE(prepared_mme_resident_refusal(pass_with({ bad }), validate), nullptr);
        bad = resident_record(e);
        bad.resident_digest ^= 0x80u;
        EXPECT_NE(prepared_mme_resident_refusal(pass_with({ bad }), validate), nullptr);
        EXPECT_EQ(prepared_mme_resident_refusal(p, validate), nullptr);
    }

    // Store gates: depth 1 and vendor_init are still required, grouped
    // multi-program passes are still refused (one resident, one legacy record).
    {
        const prepared_pass_table::pass p = pass_with({ resident_record(e) });
        EXPECT_NE(std::string(prepared_mme_store_refusal(p, /*depth_one=*/false, /*vendor_init=*/true)).find("depth"),
                  std::string::npos);
        EXPECT_NE(std::string(prepared_mme_store_refusal(p, /*depth_one=*/true, /*vendor_init=*/false))
                      .find("vendor_init"),
                  std::string::npos);
    }
    {
        prepared_pass_table::pass g;
        g.ops = 2;
        g.chunks.push_back({ 0x2000u, 24u, 20u });
        g.chunks.push_back({ 0x2040u, 24u, 20u });
        prepared_pass_table::mme_record m0 = resident_record(e);
        prepared_pass_table::mme_record m1 = legacy_record(0x40000820ull, 776u);
        m0.prog_first = 0;
        m0.prog_last  = 1;
        m0.after_chunks = 0;
        m1.prog_first = 1;
        m1.prog_last  = 2;
        m1.after_chunks = 1;
        g.mmes = { m0, m1 };
        EXPECT_EQ(prepared_mme_refusal(g), nullptr);
        const char * why = prepared_mme_store_refusal(g, true, true);
        ASSERT_NE(why, nullptr);
        EXPECT_NE(std::string(why).find("grouped multi-program"), std::string::npos) << why;
    }
}

// ---------------------------------------------------------------------------
// Pass-cache clear / per-key eviction drops L10 entries only: residency pages
// and their tokens stay live and a rebuild hits with zero uploads.
// ---------------------------------------------------------------------------
TEST(GaudiMmeResident, PassCacheClearOrEvictDoesNotInvalidateResidency) {
    fake_sink             sink;
    mme_cb_resident_table table(sink);
    counting_builder      builder;
    const mme_cb_resident_key    k = base_key();
    const mme_cb_resident_result r = table.acquire(k, builder);
    ASSERT_TRUE(r.ok());
    const mme_cb_resident_entry e = *table.find(k);
    EXPECT_EQ(sink.upload_calls, 2);

    auto validate = [&table](uint64_t token, uint64_t cb_dev_va, uint32_t offset, uint64_t digest) {
        return table.validate(token, cb_dev_va, offset, digest);
    };
    const uint64_t arena_sram = 0x90000000ull;
    auto make_entry = [&](uint64_t gen, uint64_t words_tag) {
        prepared_pass_table::entry ent;
        ent.gen        = gen;
        ent.base       = arena_sram;
        ent.gen_repack = 0;
        ent.words      = { words_tag };
        prepared_pass_table::pass p = pass_with({ resident_record(e) });
        // The pass's chunks must sit inside the live arena window for find().
        for (size_t i = 0; i < p.chunks.size(); i++) {
            p.chunks[i].cb_va = arena_sram + (uint64_t) (0x40u + i * 0x40u);
        }
        ent.passes.push_back(std::move(p));
        return ent;
    };

    prepared_pass_table pt;
    const uint64_t      key = 0x1234;
    const std::vector<uint64_t> words = { 7 };
    ASSERT_EQ(pt.insert(key, make_entry(1, 7), /*repack_moved=*/false, /*multi_on=*/true), -1);
    const prepared_pass_table::entry * hit =
        pt.find(key, words, 1, arena_sram, 0, arena_sram, 0x1000u);
    ASSERT_NE(hit, nullptr);
    ASSERT_EQ(hit->passes.size(), 1u);
    EXPECT_EQ(prepared_mme_resident_refusal(hit->passes[0], validate), nullptr);

    // Per-key eviction: max_per_key (4) entries; the oldest is erased.
    for (uint64_t i = 2; i <= 4; i++) {
        ASSERT_EQ(pt.insert(key, make_entry(i, 7), false, true), -1);
    }
    ASSERT_EQ(pt.insert(key, make_entry(5, 7), false, true), -1);
    // Map clear path (max_keys is far above one key; clear() is the reset path).
    pt.clear();
    EXPECT_EQ(pt.keys(), 0u);
    EXPECT_EQ(pt.find(key, words, 1, arena_sram, 0, arena_sram, 0x1000u), nullptr);

    // Residency is untouched: the same entry is live, validates, and a rebuild
    // of the same claim hits with no new uploads or allocation.
    const mme_cb_resident_entry * live = table.find(k);
    ASSERT_NE(live, nullptr);
    EXPECT_EQ(live->base_va, e.base_va);
    EXPECT_EQ(live->token, e.token);
    EXPECT_TRUE(table.validate(e.token, e.base_va + 0x820u, 0x820u, e.digest));
    const mme_cb_resident_result again = table.acquire(k, builder);
    EXPECT_EQ(again.status, mme_cb_resident_status::hit);
    EXPECT_EQ(again.base_va, r.base_va);
    EXPECT_EQ(again.token, r.token);
    EXPECT_EQ(sink.upload_calls, 2);
    EXPECT_EQ(sink.alloc_calls, 1);

    // A new L10 entry can reference the same still-valid token.
    ASSERT_EQ(pt.insert(key, make_entry(6, 7), false, true), -1);
    const prepared_pass_table::entry * hit2 = pt.find(key, words, 6, arena_sram, 0, arena_sram, 0x1000u);
    ASSERT_NE(hit2, nullptr);
    EXPECT_EQ(prepared_mme_resident_refusal(hit2->passes[0], validate), nullptr);
}

// ---------------------------------------------------------------------------
// MoE rotation constants and the deferred-record guards are unchanged. The
// deferred one-copy publish itself lives in the launcher and is not reachable
// from the scal-less host stub; this pins what these headers own: the SOB id
// helpers, the 4 KiB rotation granule, token 0 on every deferred record, the
// resident-token refusal on a cb_deferred record, and prepared_mme_queue's
// token/digest plumbing (default 0).
// ---------------------------------------------------------------------------
TEST(GaudiMmeResident, MoERotationConstantsAndDeferredRecordGuards) {
    constexpr uint32_t kMoeBatchMaxRecords = 12u;
    for (uint32_t ri = 0; ri < kMoeBatchMaxRecords; ri++) {
        EXPECT_EQ(gaudi_mme_sob_mme(ri), 0x400u + 2u * ri);
        EXPECT_EQ(gaudi_mme_sob_cast(ri), 0x401u + 2u * ri);
    }
    EXPECT_EQ(mme_cb_resident_page_bytes, 0x1000u) << "the rotation page granule is unchanged";

    // prepared_mme_queue defaults token/digest to 0 and stores explicit ones.
    {
        gaudi_raw_dispatch raw{};
        raw.present            = 1;
        raw.cb_bytes           = prepared_mme_fenced_bytes;
        raw.cb_dev_va          = 0x50000000ull + 0x820u;
        raw.recipe_base_offset = 0x820u;
        raw.target_value       = 5;
        raw.cmpt_group_index   = 0;
        const std::vector<uint8_t> img0(prepared_mme_fenced_bytes, 0x11u);
        const std::vector<uint8_t> img1(prepared_mme_fenced_bytes, 0x22u);
        std::vector<prepared_pass_table::mme_record> pending;
        ASSERT_TRUE(prepared_mme_queue(pending, raw, 0, img0, img1, GAUDI_MME_REQ_RESETS));
        ASSERT_EQ(pending.size(), 1u);
        EXPECT_EQ(pending[0].resident_token, 0u);
        EXPECT_EQ(pending[0].resident_digest, 0u);
        EXPECT_FALSE(pending[0].cb_deferred);
        EXPECT_EQ(pending[0].cb0, img0);
        EXPECT_EQ(pending[0].cb1, img1);
        ASSERT_TRUE(prepared_mme_queue(pending, raw, 1, {}, {}, GAUDI_MME_REQ_RESETS, 1, 7u, 9u));
        ASSERT_EQ(pending.size(), 2u);
        EXPECT_EQ(pending[1].resident_token, 7u);
        EXPECT_EQ(pending[1].resident_digest, 9u);
        EXPECT_TRUE(pending[1].cb0.empty());
        EXPECT_TRUE(pending[1].cb1.empty());
    }

    // Three deferred (batched MoE) records on rotating pages: token 0, images
    // present, valid as before; a resident token on a deferred record is
    // refused by prepared_mme_refusal (never silently re-published).
    const uint64_t                base = 0x50000000ull;
    std::vector<prepared_pass_table::mme_record> recs;
    for (uint32_t ri = 0; ri < 3; ri++) {
        prepared_pass_table::mme_record m;
        m.present               = true;
        m.raw.present           = 1;
        m.raw.cb_bytes          = prepared_mme_fenced_bytes;
        m.raw.cb_dev_va         = base + (uint64_t) ri * 0x1000u + 0x820u;
        m.raw.recipe_base_offset = 0x820u;
        m.raw.target_value      = 5;
        m.raw.cmpt_group_index  = 0;
        m.raw.static_chunks     = 2;
        m.raw.static_ecb_list_eng_offset_chunks = 1;
        m.raw.single_static_chunk = 1;
        m.after_chunks          = ri;
        m.fenced                = true;
        m.mme_req               = GAUDI_MME_REQ_CAST_MONITORS | GAUDI_MME_REQ_MME_MONITOR | GAUDI_MME_REQ_RESETS |
                                  GAUDI_MME_REQ_REARM;
        m.cast_sod              = 1;
        m.cb_deferred           = true;
        m.cb0.assign(prepared_mme_fenced_bytes, (uint8_t) (0x30u + ri));
        m.cb1.assign(prepared_mme_fenced_bytes, (uint8_t) (0x40u + ri));
        recs.push_back(std::move(m));
    }
    const prepared_pass_table::pass p = pass_with(recs);
    EXPECT_TRUE(prepared_mme_valid(p));
    for (const auto & m : p.mmes) {
        EXPECT_EQ(m.resident_token, 0u);
        EXPECT_FALSE(m.cb0.empty());
        EXPECT_TRUE(m.cb_deferred);
    }
    {
        prepared_pass_table::mme_record bad = recs[0];
        bad.resident_token                  = 1;
        bad.resident_digest                 = 1;
        const char * why                    = prepared_mme_refusal(pass_with({ bad }));
        ASSERT_NE(why, nullptr);
        EXPECT_NE(std::string(why).find("deferred"), std::string::npos) << why;
    }
    // Each record's pair stays inside its own rotating 4 KiB page.
    for (const auto & m : recs) {
        const uint64_t page = m.raw.cb_dev_va - m.raw.recipe_base_offset;
        EXPECT_EQ(page % 0x1000u, 0u);
        EXPECT_LE(m.raw.cb_dev_va + prepared_mme_engine_stride + m.raw.cb_bytes, page + 0x1000u);
    }
}

// ---------------------------------------------------------------------------
// The default-ON knob parse (unset, empty and any value other than exactly
// "0" are ON; "0" opts out; read once by the launcher ctor).
// ---------------------------------------------------------------------------
TEST(GaudiMmeKnob, CbResidentDefaultOnParse) {
    EXPECT_TRUE(mme_cb_resident_knob_on(nullptr));
    EXPECT_TRUE(mme_cb_resident_knob_on(""));
    EXPECT_FALSE(mme_cb_resident_knob_on("0"));
    for (const char * v : { "1", "on", "yes", "00", "0x1" }) {
        EXPECT_TRUE(mme_cb_resident_knob_on(v)) << "'" << v << "'";
    }
}

}  // namespace
