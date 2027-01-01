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

// test-gaudi-kxn-strip.cpp — h1392 Item 1: host-side pins for the Q4_0
// multi-token KxN strip route (GGML_GAUDI_Q4_KXN).
//
//   1. the strip decomposition: width 0 -> one full-M strip (17408 -> 17408),
//      width 4096 -> 4 x 4096 + 1024, 5120 -> 4096 + 1024, 1024 -> 1024;
//      split widths 8704 / 2560 -> two equal strips; a non-128-multiple n or
//      a non-512-multiple width refused;
//   2. the exact guard order (kxn_claim_guards): one flag off at a time maps to
//      its named refusal, earlier guards win when several are false;
//   3. the knob is three-state and read ONCE in the ops_knobs constructor:
//      unset / empty / "auto" = AUTO (strips only at n_tok >= kKxnAutoMinTok),
//      exact "0" = OFF, any other non-empty value = FORCE (a raw env change
//      behind the table is invisible until reset()); plus the strip-width knob
//      GGML_GAUDI_Q4_KXN_STRIP_ROWS (default/full/0 -> 0, a multiple of 512 ->
//      that width, anything else warns and falls back to 0);
//   4. the production seam (mme_mul_mat_kxn_claim) on a recording launcher:
//      every guard refusal returns false with zero scratch / flush / cast /
//      launch / synchronize side effects (the falsifier in the h1392 plan).
// Card-free: the recording launcher never allocates, the tensors are
// metadata-only, and every refusal returns before the MME plan predicates
// (the vendor generator) or any launcher call is reached.

#include "gaudi-kxn-strip.h"
#include "gaudi-ops.h"
#include "knob_env.h"

#include "ggml.h"
#include "ggml-backend-impl.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using ggml::gaudi::kKxnAutoMinTok;
using ggml::gaudi::kKxnQ8AutoMinTok;
using ggml::gaudi::kKxnQ8SmallNMinTok;
using ggml::gaudi::kKxnStripRowsHalf;
using ggml::gaudi::kKxnStripScratchASlot;
using ggml::gaudi::kKxnStripScratchB1Slot;
using ggml::gaudi::kKxnStripScratchBSlot;
using ggml::gaudi::kKxnStripScratchC1Slot;
using ggml::gaudi::kKxnStripScratchCSlot;
using ggml::gaudi::kxn_claim_guards;
using ggml::gaudi::kxn_guard_inputs;
using ggml::gaudi::kxn_mode;
using ggml::gaudi::kxn_mode_name;
using ggml::gaudi::kxn_q8_auto_floor_ok;
using ggml::gaudi::kxn_q8_claim_guards;
using ggml::gaudi::kxn_q8_guard_inputs;
using ggml::gaudi::kxn_q8_refusal;
using ggml::gaudi::kxn_q8_refusal_name;
using ggml::gaudi::kxn_q8_small_n_ok;
using ggml::gaudi::kxn_refusal;
using ggml::gaudi::kxn_refusal_name;
using ggml::gaudi::kxn_strip;
using ggml::gaudi::kxn_strip_decompose;
using ggml::gaudi::ops_knobs;

// A launcher that counts every entry point the strip seam can reach. A guard
// refusal must leave every counter at zero.
struct recording_launcher : ggml::gaudi::launcher {
    int  launch_calls    = 0;
    int  sync_calls      = 0;
    int  drain_calls     = 0;
    int  flush_calls     = 0;
    int  scratch_calls   = 0;
    int  end_graph_calls = 0;
    int  fd              = 7;
    bool real            = true;

    int launch(const ggml::gaudi::gaudi_launch_desc &) override {
        launch_calls++;
        return 0;
    }
    int synchronize() override {
        sync_calls++;
        return 0;
    }
    int drain_claim_cast() override {
        drain_calls++;
        return 0;
    }
    int flush_pass() override {
        flush_calls++;
        return 0;
    }
    int device_fd() const override { return fd; }
    bool real_device() const override { return real; }
    uint64_t scratch(size_t) override {
        scratch_calls++;
        return 0;
    }
    uint64_t scratch_slot(uint32_t, size_t) override {
        scratch_calls++;
        return 0;
    }
    int end_graph() override {
        end_graph_calls++;
        return 0;
    }
    bool quiet() const {
        return launch_calls == 0 && sync_calls == 0 && drain_calls == 0 && flush_calls == 0 &&
               scratch_calls == 0 && end_graph_calls == 0;
    }
};

// Fake buffer types: ggml_backend_buft_is_host reads iface.is_host (null =>
// non-host), so a zero-init type is a "device" buffer type and a type with
// is_host returning true is the host arm.
ggml_backend_buffer_type * dev_buft() {
    static ggml_backend_buffer_type t = {};
    return &t;
}
bool host_is_host(ggml_backend_buffer_type_t) { return true; }
ggml_backend_buffer_type * host_buft() {
    static ggml_backend_buffer_type t = [] {
        ggml_backend_buffer_type b = {};
        b.iface.is_host = &host_is_host;
        return b;
    }();
    return &t;
}
ggml_backend_buffer * dev_buffer() {
    static ggml_backend_buffer b = [] {
        ggml_backend_buffer x = {};
        x.buft = dev_buft();
        x.size = 1;
        return x;
    }();
    return &b;
}
ggml_backend_buffer * host_buffer() {
    static ggml_backend_buffer b = [] {
        ggml_backend_buffer x = {};
        x.buft = host_buft();
        x.size = 1;
        return x;
    }();
    return &b;
}

// Metadata-only MUL_MAT node: w {k, n} of `wt`, x {k, n_tok} f32, dst {n, n_tok}
// f32; w is placed on the fake device buffer unless the caller changes it.
struct kxn_tensors {
    ggml_context * ctx = nullptr;
    ggml_tensor *  w   = nullptr;
    ggml_tensor *  x   = nullptr;
    ggml_tensor *  dst = nullptr;

    kxn_tensors(ggml_type wt, uint32_t n, uint32_t k, uint32_t n_tok) {
        ggml_init_params ip = {
            /*.mem_size =*/ ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc =*/ true,
        };
        ctx = ggml_init(ip);
        w   = ggml_new_tensor_2d(ctx, wt, (int64_t) k, (int64_t) n);
        x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) k, (int64_t) n_tok);
        dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) n, (int64_t) n_tok);
        dst->op     = GGML_OP_MUL_MAT;
        dst->src[0] = w;
        dst->src[1] = x;
        w->buffer   = dev_buffer();
        w->data     = (void *) (uintptr_t) 0x1000;
    }
    ~kxn_tensors() {
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
    kxn_tensors(const kxn_tensors &)            = delete;
    kxn_tensors & operator=(const kxn_tensors &) = delete;
};

// env_snapshot::set without knob-table resets: proves the knob is a
// constructor read rather than a per-dispatch environment lookup.
struct raw_env : ggml::gaudi::env_snapshot {
    static void set(const char * name, const char * value) {
        env_snapshot::set(name, value, 1);
    }
};

kxn_guard_inputs base_guards() {
    kxn_guard_inputs g;
    g.n     = 17408;
    g.k     = 5120;
    g.n_tok = 512;
    g.mode  = kxn_mode::force;  // every other flag defaults true
    return g;
}

}  // namespace

// 1. Strip decomposition.
TEST(GaudiKxnStrip, Decompose27BAndSmallShapes) {
    std::vector<kxn_strip> s;
    // Default width 0: one strip over all M rows (h1397 single-strip route).
    ASSERT_TRUE(kxn_strip_decompose(17408, 0, s));
    ASSERT_EQ(s.size(), 1u);
    EXPECT_EQ(s[0].row0, 0u);
    EXPECT_EQ(s[0].rows, 17408u);

    // Width 4096 restores the legacy 5-strip decomposition.
    ASSERT_TRUE(kxn_strip_decompose(17408, 4096, s));
    ASSERT_EQ(s.size(), 5u);
    EXPECT_EQ(s[0].row0, 0u);
    EXPECT_EQ(s[0].rows, 4096u);
    EXPECT_EQ(s[1].row0, 4096u);
    EXPECT_EQ(s[1].rows, 4096u);
    EXPECT_EQ(s[2].row0, 8192u);
    EXPECT_EQ(s[2].rows, 4096u);
    EXPECT_EQ(s[3].row0, 12288u);
    EXPECT_EQ(s[3].rows, 4096u);
    EXPECT_EQ(s[4].row0, 16384u);
    EXPECT_EQ(s[4].rows, 1024u);

    // Two equal strips: 17408 / 2 = 8704 and 5120 / 2 = 2560.
    ASSERT_TRUE(kxn_strip_decompose(17408, 8704, s));
    ASSERT_EQ(s.size(), 2u);
    EXPECT_EQ(s[0].row0, 0u);
    EXPECT_EQ(s[0].rows, 8704u);
    EXPECT_EQ(s[1].row0, 8704u);
    EXPECT_EQ(s[1].rows, 8704u);

    ASSERT_TRUE(kxn_strip_decompose(5120, 2560, s));
    ASSERT_EQ(s.size(), 2u);
    EXPECT_EQ(s[0].row0, 0u);
    EXPECT_EQ(s[0].rows, 2560u);
    EXPECT_EQ(s[1].row0, 2560u);
    EXPECT_EQ(s[1].rows, 2560u);

    ASSERT_TRUE(kxn_strip_decompose(5120, 4096, s));
    ASSERT_EQ(s.size(), 2u);
    EXPECT_EQ(s[0].row0, 0u);
    EXPECT_EQ(s[0].rows, 4096u);
    EXPECT_EQ(s[1].row0, 4096u);
    EXPECT_EQ(s[1].rows, 1024u);

    ASSERT_TRUE(kxn_strip_decompose(1024, 0, s));
    ASSERT_EQ(s.size(), 1u);
    EXPECT_EQ(s[0].row0, 0u);
    EXPECT_EQ(s[0].rows, 1024u);

    ASSERT_TRUE(kxn_strip_decompose(1024, 4096, s));
    ASSERT_EQ(s.size(), 1u);
    EXPECT_EQ(s[0].row0, 0u);
    EXPECT_EQ(s[0].rows, 1024u);

    ASSERT_TRUE(kxn_strip_decompose(4096, 4096, s));
    ASSERT_EQ(s.size(), 1u);
    EXPECT_EQ(s[0].rows, 4096u);

    ASSERT_TRUE(kxn_strip_decompose(4224, 4096, s));
    ASSERT_EQ(s.size(), 2u);
    EXPECT_EQ(s[0].rows, 4096u);
    EXPECT_EQ(s[1].row0, 4096u);
    EXPECT_EQ(s[1].rows, 128u);

    // 640 rows: a single valid 128-multiple strip at row0 = 0.
    ASSERT_TRUE(kxn_strip_decompose(640, 0, s));
    ASSERT_EQ(s.size(), 1u);
    EXPECT_EQ(s[0].rows, 640u);
    ASSERT_TRUE(kxn_strip_decompose(640, 4096, s));
    ASSERT_EQ(s.size(), 1u);
    EXPECT_EQ(s[0].rows, 640u);
}

TEST(GaudiKxnStrip, DecomposeRefusesBadRowsOrWidth) {
    std::vector<kxn_strip> s;
    s.push_back({ 1, 2 });  // sentinel: refusal must clear the output
    EXPECT_FALSE(kxn_strip_decompose(0, 0, s));
    EXPECT_TRUE(s.empty());
    EXPECT_FALSE(kxn_strip_decompose(0, 4096, s));
    EXPECT_TRUE(s.empty());
    // 4096 + 64: tail % 128 != 0
    EXPECT_FALSE(kxn_strip_decompose(4160, 4096, s));
    EXPECT_TRUE(s.empty());
    EXPECT_FALSE(kxn_strip_decompose(100, 0, s));
    EXPECT_FALSE(kxn_strip_decompose(127, 0, s));
    EXPECT_FALSE(kxn_strip_decompose(127, 4096, s));
    EXPECT_TRUE(s.empty());

    // A nonzero width must be a multiple of 512 (the blk128 plane's item base).
    s.push_back({ 1, 2 });
    for (uint32_t w : { 1u, 128u, 256u, 1000u, 4097u, 8703u }) {
        EXPECT_FALSE(kxn_strip_decompose(17408, w, s)) << "width " << w << " must be refused";
        EXPECT_TRUE(s.empty()) << "width " << w << " must clear the output";
        s.push_back({ 1, 2 });
    }
}

// h1400: the "half" sentinel decomposes into two equal n/2 strips, valid only
// when n % 1024 == 0 (n/2 must be a 512-row blk128 plane base, which also
// implies the 128-row strip multiple). Ineligible n refuses and clears `out`.
TEST(GaudiKxnStrip, DecomposeHalfTwoEqualStrips) {
    std::vector<kxn_strip> s;
    ASSERT_TRUE(kxn_strip_decompose(17408, kKxnStripRowsHalf, s));
    ASSERT_EQ(s.size(), 2u);
    EXPECT_EQ(s[0].row0, 0u);
    EXPECT_EQ(s[0].rows, 8704u);
    EXPECT_EQ(s[1].row0, 8704u);
    EXPECT_EQ(s[1].rows, 8704u);

    ASSERT_TRUE(kxn_strip_decompose(5120, kKxnStripRowsHalf, s));
    ASSERT_EQ(s.size(), 2u);
    EXPECT_EQ(s[0].row0, 0u);
    EXPECT_EQ(s[0].rows, 2560u);
    EXPECT_EQ(s[1].row0, 2560u);
    EXPECT_EQ(s[1].rows, 2560u);

    ASSERT_TRUE(kxn_strip_decompose(1024, kKxnStripRowsHalf, s));
    ASSERT_EQ(s.size(), 2u);
    EXPECT_EQ(s[0].row0, 0u);
    EXPECT_EQ(s[0].rows, 512u);
    EXPECT_EQ(s[1].row0, 512u);
    EXPECT_EQ(s[1].rows, 512u);

    // n % 1024 != 0: 1536 (n/2 = 768, not a 512-row base), 512, 2688, 3968,
    // 16896, 640 all refuse and clear the output.
    s.push_back({ 1, 2 });
    for (uint32_t n : { 512u, 640u, 1536u, 2688u, 3968u, 16896u }) {
        EXPECT_FALSE(kxn_strip_decompose(n, kKxnStripRowsHalf, s)) << "n " << n << " must be refused";
        EXPECT_TRUE(s.empty()) << "n " << n << " must clear the output";
        s.push_back({ 1, 2 });
    }
    // Not even a 128-row multiple.
    s.push_back({ 1, 2 });
    EXPECT_FALSE(kxn_strip_decompose(100, kKxnStripRowsHalf, s));
    EXPECT_TRUE(s.empty());
    EXPECT_FALSE(kxn_strip_decompose(0, kKxnStripRowsHalf, s));
    EXPECT_TRUE(s.empty());
}

// h1400: the pair path's extra scratch tags are distinct from the single-strip
// slots (a collision would alias the two strips' B/C planes).
TEST(GaudiKxnStrip, PairScratchSlotsAreDistinct) {
    const uint32_t slots[] = { kKxnStripScratchASlot, kKxnStripScratchBSlot, kKxnStripScratchCSlot,
                               kKxnStripScratchB1Slot, kKxnStripScratchC1Slot };
    for (size_t i = 0; i < 5; i++) {
        for (size_t j = i + 1; j < 5; j++) {
            EXPECT_NE(slots[i], slots[j]) << "scratch slots " << i << " and " << j << " collide";
        }
    }
}

// 2. Guard order, one flag off at a time.
TEST(GaudiKxnStrip, GuardFunctionRefusesEachGuardByName) {
    const kxn_guard_inputs base = base_guards();
    ASSERT_EQ(kxn_claim_guards(base), kxn_refusal::ok) << kxn_refusal_name(kxn_claim_guards(base));

    struct one_off {
        kxn_guard_inputs g;
        kxn_refusal      want;
    };
    auto with = [&](auto mutate) {
        kxn_guard_inputs g = base;
        mutate(g);
        return g;
    };
    const std::vector<one_off> cases = {
        { with([](kxn_guard_inputs & g) { g.mode = kxn_mode::off; }), kxn_refusal::knob_off },
        { with([](kxn_guard_inputs & g) { g.mode = kxn_mode::auto_; g.n_tok = kKxnAutoMinTok - 1u; }),
          kxn_refusal::n_tok_below_auto },
        { with([](kxn_guard_inputs & g) { g.n_tok = 1; }), kxn_refusal::n_tok_le_1 },
        { with([](kxn_guard_inputs & g) { g.weight_q4_0 = false; }), kxn_refusal::weight_type },
        { with([](kxn_guard_inputs & g) { g.seam_fp16 = false; }), kxn_refusal::bf16_seam },
        { with([](kxn_guard_inputs & g) { g.dst_f32_contig = false; }), kxn_refusal::dst_type },
        { with([](kxn_guard_inputs & g) { g.real_device = false; }), kxn_refusal::not_real_device },
        { with([](kxn_guard_inputs & g) { g.fd_and_shape = false; }), kxn_refusal::bad_shape },
        { with([](kxn_guard_inputs & g) { g.x_f32_contig = false; }), kxn_refusal::x_type },
        { with([](kxn_guard_inputs & g) { g.w_contig = false; }), kxn_refusal::weight_not_contiguous },
        { with([](kxn_guard_inputs & g) { g.w_device_buffer = false; }), kxn_refusal::weight_not_device },
        { with([](kxn_guard_inputs & g) { g.tpc_eligible = false; }), kxn_refusal::tpc_ineligible },
        { with([](kxn_guard_inputs & g) { g.strips_valid = false; }), kxn_refusal::strips_invalid },
        { with([](kxn_guard_inputs & g) { g.n = 0; }), kxn_refusal::layout_overflow },
        { with([](kxn_guard_inputs & g) { g.k = 16; }), kxn_refusal::layout_overflow },
        { with([](kxn_guard_inputs & g) { g.n = 524288; g.k = 524288; }), kxn_refusal::layout_overflow },
        { with([](kxn_guard_inputs & g) { g.one_activation = false; }), kxn_refusal::not_one_activation },
        { with([](kxn_guard_inputs & g) { g.strip_plans_ok = false; }), kxn_refusal::strip_not_one_activation },
        { with([](kxn_guard_inputs & g) { g.worth_it = false; }), kxn_refusal::weight_not_worth_it },
        { with([](kxn_guard_inputs & g) { g.mme_mul_mat = false; }), kxn_refusal::mme_mul_mat_off },
        { with([](kxn_guard_inputs & g) { g.mme_in_pass = false; }), kxn_refusal::mme_in_pass_off },
        { with([](kxn_guard_inputs & g) { g.in_pass_ready = false; }), kxn_refusal::mme_in_pass_not_ready },
        { with([](kxn_guard_inputs & g) { g.buffers_fenced = false; }), kxn_refusal::mme_not_fenced },
        { with([](kxn_guard_inputs & g) { g.blk128_planes = false; }), kxn_refusal::no_blk128_planes },
    };
    for (const one_off & c : cases) {
        const kxn_refusal r = kxn_claim_guards(c.g);
        EXPECT_EQ(r, c.want) << "got " << kxn_refusal_name(r) << ", want " << kxn_refusal_name(c.want);
        EXPECT_STRNE(kxn_refusal_name(c.want), "ok");
    }

    // Earlier guards win when several are false.
    {
        kxn_guard_inputs g = base;
        g.n_tok = 1;
        g.weight_q4_0 = false;
        g.blk128_planes = false;
        EXPECT_EQ(kxn_claim_guards(g), kxn_refusal::n_tok_le_1);
    }
    {
        kxn_guard_inputs g = base;
        g.mode = kxn_mode::off;
        g.weight_q4_0 = false;
        EXPECT_EQ(kxn_claim_guards(g), kxn_refusal::knob_off);
    }
    {
        kxn_guard_inputs g = base;
        g.mode = kxn_mode::auto_;
        g.n_tok = kKxnAutoMinTok - 1u;
        g.weight_q4_0 = false;
        EXPECT_EQ(kxn_claim_guards(g), kxn_refusal::n_tok_below_auto);
    }
    {
        kxn_guard_inputs g = base;
        g.tpc_eligible = false;
        g.one_activation = false;
        EXPECT_EQ(kxn_claim_guards(g), kxn_refusal::tpc_ineligible);
    }
}

// 3. Knob: three-state, default AUTO, and read once in the constructor.
TEST(GaudiKxnStrip, KnobThreeStateAutoDefaultAndReadOnce) {
    const char * name = "GGML_GAUDI_Q4_KXN";
    env_writer::unsetenv(name);
    EXPECT_EQ(ops_knobs::instance().q4_kxn_mode(), kxn_mode::auto_)
        << "unset must be AUTO";
    EXPECT_TRUE(ops_knobs::instance().q4_kxn()) << "the not-off helper is true in AUTO";

    env_writer::setenv(name, "", 1);
    EXPECT_EQ(ops_knobs::instance().q4_kxn_mode(), kxn_mode::auto_)
        << "empty must be AUTO";

    env_writer::setenv(name, "auto", 1);
    EXPECT_EQ(ops_knobs::instance().q4_kxn_mode(), kxn_mode::auto_)
        << "exact \"auto\" must be AUTO";

    env_writer::setenv(name, "0", 1);
    EXPECT_EQ(ops_knobs::instance().q4_kxn_mode(), kxn_mode::off)
        << "exact \"0\" must be OFF";
    EXPECT_FALSE(ops_knobs::instance().q4_kxn());

    for (const char * v : { "1", "on", "force", "00", "0x0" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_EQ(ops_knobs::instance().q4_kxn_mode(), kxn_mode::force)
            << v << " must be FORCE (the A/B control override)";
        EXPECT_TRUE(ops_knobs::instance().q4_kxn()) << v;
    }

    // Read once: change the environment snapshot behind the knob table's back
    // (no reset) and the cached value must not move.
    env_writer::setenv(name, "1", 1);
    ASSERT_EQ(ops_knobs::instance().q4_kxn_mode(), kxn_mode::force);
    raw_env::set(name, "0");
    EXPECT_EQ(ops_knobs::instance().q4_kxn_mode(), kxn_mode::force)
        << "the knob must be a constructor read, not a per-dispatch env lookup";
    ops_knobs::instance().reset();
    EXPECT_EQ(ops_knobs::instance().q4_kxn_mode(), kxn_mode::off);
    env_writer::unsetenv(name);
    EXPECT_EQ(ops_knobs::instance().q4_kxn_mode(), kxn_mode::auto_);
}

// 3c. Strip-width knob: default / full / auto / 0 -> 0 (one full-M strip); a
// positive decimal multiple of 512 -> that width; anything else warns once and
// falls back to 0. Read once in the constructor like every other knob.
TEST(GaudiKxnStrip, KnobStripRowsDefaultAndParse) {
    const char * name = "GGML_GAUDI_Q4_KXN_STRIP_ROWS";
    env_writer::unsetenv(name);
    EXPECT_EQ(ops_knobs::instance().q4_kxn_strip_rows(), 0u) << "unset must be one full-M strip";

    for (const char * v : { "", "auto", "full", "0", "00" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_EQ(ops_knobs::instance().q4_kxn_strip_rows(), 0u) << "\"" << v << "\" must be full-M";
    }
    for (const char * v : { "512", "2560", "4096", "8704", "17408" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_EQ(ops_knobs::instance().q4_kxn_strip_rows(), (uint32_t) std::strtoul(v, nullptr, 10))
            << "\"" << v << "\" must be a valid strip width";
    }
    for (const char * v : { "1", "100", "128", "256", "1000", "4097", "abc", "4096x", "0x1000", "-512", "4294967296" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_EQ(ops_knobs::instance().q4_kxn_strip_rows(), 0u)
            << "\"" << v << "\" must warn and fall back to one full-M strip";
    }

    // Read once: a raw env change behind the knob table does not move the value.
    env_writer::setenv(name, "4096", 1);
    ASSERT_EQ(ops_knobs::instance().q4_kxn_strip_rows(), 4096u);
    raw_env::set(name, "512");
    EXPECT_EQ(ops_knobs::instance().q4_kxn_strip_rows(), 4096u)
        << "the strip width must be a constructor read, not a per-dispatch env lookup";
    ops_knobs::instance().reset();
    EXPECT_EQ(ops_knobs::instance().q4_kxn_strip_rows(), 512u);
    env_writer::unsetenv(name);
    EXPECT_EQ(ops_knobs::instance().q4_kxn_strip_rows(), 0u);
}

// h1400: the literal "half" parses to the two-equal-strip pair sentinel,
// case-sensitively like auto/full; wrong spellings warn and fall back to the
// full-M default, and the value is a constructor read like every other knob.
TEST(GaudiKxnStrip, KnobStripRowsHalfSentinel) {
    const char * name = "GGML_GAUDI_Q4_KXN_STRIP_ROWS";
    env_writer::setenv(name, "half", 1);
    EXPECT_EQ(ops_knobs::instance().q4_kxn_strip_rows(), kKxnStripRowsHalf)
        << "exact \"half\" must select the K=2 cumulative pair sentinel";

    for (const char * v : { "HALF", "Half", "half ", " half", "halves", "half512" }) {
        env_writer::setenv(name, v, 1);
        EXPECT_EQ(ops_knobs::instance().q4_kxn_strip_rows(), 0u)
            << "\"" << v << "\" must warn and fall back to one full-M strip";
    }

    // Read once: a raw env change behind the knob table does not move the value.
    env_writer::setenv(name, "half", 1);
    ASSERT_EQ(ops_knobs::instance().q4_kxn_strip_rows(), kKxnStripRowsHalf);
    raw_env::set(name, "4096");
    EXPECT_EQ(ops_knobs::instance().q4_kxn_strip_rows(), kKxnStripRowsHalf)
        << "the strip width must be a constructor read, not a per-dispatch env lookup";
    env_writer::unsetenv(name);
    EXPECT_EQ(ops_knobs::instance().q4_kxn_strip_rows(), 0u);
}

// 3b. Guard behavior by mode: AUTO refuses below the threshold and accepts at
// and above it; FORCE accepts n_tok = 2; OFF refuses any n_tok.
TEST(GaudiKxnStrip, GuardAutoThresholdAndForceModes) {
    kxn_guard_inputs g = base_guards();

    EXPECT_EQ(kKxnAutoMinTok, 128u);
    g.mode  = kxn_mode::auto_;
    g.n_tok = 127u;
    EXPECT_EQ(kxn_claim_guards(g), kxn_refusal::n_tok_below_auto);
    g.n_tok = kKxnAutoMinTok - 1u;
    EXPECT_EQ(kxn_claim_guards(g), kxn_refusal::n_tok_below_auto);
    g.n_tok = kKxnAutoMinTok;
    EXPECT_EQ(kxn_claim_guards(g), kxn_refusal::ok) << "AUTO must accept n_tok = " << kKxnAutoMinTok;
    g.n_tok = 1024;
    EXPECT_EQ(kxn_claim_guards(g), kxn_refusal::ok) << "AUTO must accept n_tok = 1024";

    g.mode  = kxn_mode::force;
    g.n_tok = 2;
    EXPECT_EQ(kxn_claim_guards(g), kxn_refusal::ok) << "FORCE must accept n_tok = 2";
    g.n_tok = 1;
    EXPECT_EQ(kxn_claim_guards(g), kxn_refusal::n_tok_le_1);

    g.mode  = kxn_mode::off;
    g.n_tok = 512;
    EXPECT_EQ(kxn_claim_guards(g), kxn_refusal::knob_off) << "OFF must refuse n_tok = 512";
}

// 4. Production seam: every guard refusal returns false and leaves no side
// effect on the launcher (and therefore no scratch slot, flush, cast, submit).
TEST(GaudiKxnStrip, ClaimRefusalsLeaveNoSideEffects) {
    const char * kxn = "GGML_GAUDI_Q4_KXN";
    env_writer::unsetenv("GGML_GAUDI_Q4_KXN_STRIP_ROWS");
    env_writer::unsetenv("GGML_GAUDI_MME_DT");
    env_writer::unsetenv("GGML_GAUDI_MME_MUL_MAT");
    env_writer::unsetenv("GGML_GAUDI_MME_IN_PASS");

    auto expect_refused_quietly = [](kxn_tensors & t, recording_launcher & l, uint32_t n, uint32_t k,
                                     uint32_t n_tok, const char * what) {
        const bool engaged = mme_mul_mat_kxn_claim(l, t.w, t.dst, n, k, n_tok);
        EXPECT_FALSE(engaged) << what;
        EXPECT_TRUE(l.quiet()) << what << ": launch=" << l.launch_calls << " sync=" << l.sync_calls
                               << " drain=" << l.drain_calls << " flush=" << l.flush_calls
                               << " scratch=" << l.scratch_calls;
    };

    // knob explicitly off ("0"; unset is AUTO and covered below)
    {
        env_writer::setenv(kxn, "0", 1);
        kxn_tensors t(GGML_TYPE_Q4_0, 4096, 5120, 2);
        recording_launcher l;
        expect_refused_quietly(t, l, 4096, 5120, 2, "knob off");
    }
    // default AUTO below the threshold (n_tok < kKxnAutoMinTok): refuses
    // quietly so the op falls through to the copy claim / TPC path unchanged
    {
        env_writer::unsetenv(kxn);
        kxn_tensors t(GGML_TYPE_Q4_0, 4096, 5120, kKxnAutoMinTok - 1u);
        recording_launcher l;
        expect_refused_quietly(t, l, 4096, 5120, kKxnAutoMinTok - 1u, "auto below threshold");
    }
    // FORCE ("1") lets the n_tok = 2 cases reach every later guard
    env_writer::setenv(kxn, "1", 1);

    // n_tok <= 1 (the decode GEMV stays on the TPC path)
    {
        kxn_tensors t(GGML_TYPE_Q4_0, 4096, 5120, 1);
        recording_launcher l;
        expect_refused_quietly(t, l, 4096, 5120, 1, "n_tok == 1");
    }
    // weight type
    {
        kxn_tensors t(GGML_TYPE_Q8_0, 4096, 5120, 2);
        recording_launcher l;
        expect_refused_quietly(t, l, 4096, 5120, 2, "Q8_0 weight");
    }
    // bf16 seam (GGML_GAUDI_MME_DT=bf16 pins the seam away from the f16 strip)
    {
        env_writer::setenv("GGML_GAUDI_MME_DT", "bf16", 1);
        kxn_tensors t(GGML_TYPE_Q4_0, 4096, 5120, 2);
        recording_launcher l;
        expect_refused_quietly(t, l, 4096, 5120, 2, "bf16 seam");
        env_writer::unsetenv("GGML_GAUDI_MME_DT");
    }
    // dst type / contiguity
    {
        kxn_tensors t(GGML_TYPE_Q4_0, 4096, 5120, 2);
        t.dst->type = GGML_TYPE_F16;
        recording_launcher l;
        expect_refused_quietly(t, l, 4096, 5120, 2, "dst not f32");
    }
    {
        kxn_tensors t(GGML_TYPE_Q4_0, 4096, 5120, 2);
        t.dst->nb[1] += 4;
        recording_launcher l;
        expect_refused_quietly(t, l, 4096, 5120, 2, "dst not contiguous");
    }
    // not a real device
    {
        kxn_tensors t(GGML_TYPE_Q4_0, 4096, 5120, 2);
        recording_launcher l;
        l.real = false;
        expect_refused_quietly(t, l, 4096, 5120, 2, "not a real device");
    }
    // bad fd
    {
        kxn_tensors t(GGML_TYPE_Q4_0, 4096, 5120, 2);
        recording_launcher l;
        l.fd = -1;
        expect_refused_quietly(t, l, 4096, 5120, 2, "fd < 0");
    }
    // activation type / contiguity
    {
        kxn_tensors t(GGML_TYPE_Q4_0, 4096, 5120, 2);
        t.x->type = GGML_TYPE_F16;
        recording_launcher l;
        expect_refused_quietly(t, l, 4096, 5120, 2, "x not f32");
    }
    {
        kxn_tensors t(GGML_TYPE_Q4_0, 4096, 5120, 2);
        t.dst->src[1] = nullptr;
        recording_launcher l;
        expect_refused_quietly(t, l, 4096, 5120, 2, "x null");
    }
    // weight contiguity
    {
        kxn_tensors t(GGML_TYPE_Q4_0, 4096, 5120, 2);
        t.w->nb[1] += 64;
        recording_launcher l;
        expect_refused_quietly(t, l, 4096, 5120, 2, "w not contiguous");
    }
    // weight not on a device buffer (null / host)
    {
        kxn_tensors t(GGML_TYPE_Q4_0, 4096, 5120, 2);
        t.w->buffer = nullptr;
        recording_launcher l;
        expect_refused_quietly(t, l, 4096, 5120, 2, "w buffer null");
    }
    {
        kxn_tensors t(GGML_TYPE_Q4_0, 4096, 5120, 2);
        t.w->buffer = host_buffer();
        recording_launcher l;
        expect_refused_quietly(t, l, 4096, 5120, 2, "w host buffer");
    }
    // blk128-dequant shape contract: n % 128 == 0, k % 32 == 0
    {
        kxn_tensors t(GGML_TYPE_Q4_0, 4160, 5120, 2);
        recording_launcher l;
        expect_refused_quietly(t, l, 4160, 5120, 2, "n % 128 != 0");
    }
    {
        kxn_tensors t(GGML_TYPE_Q4_0, 4096, 5120, 2);
        recording_launcher l;
        expect_refused_quietly(t, l, 4096, 5119, 2, "k % 32 != 0");
    }
    // past every cheap guard, the recording launcher is not an in-pass MME
    // launcher: refuse quietly with nothing allocated or flushed.
    {
        kxn_tensors t(GGML_TYPE_Q4_0, 4096, 5120, 2);
        recording_launcher l;
        expect_refused_quietly(t, l, 4096, 5120, 2, "in-pass MME not ready");
    }

    env_writer::unsetenv(kxn);
}

// h1400: with GGML_GAUDI_Q4_KXN_STRIP_ROWS=half, an ineligible n (n % 1024 !=
// 0, so n/2 is not a 512-row blk128 plane base) refuses as strips_invalid
// before any side effect, and an eligible n still refuses quietly on a
// non-in-pass launcher (the copy / TPC fallback path).
TEST(GaudiKxnStrip, HalfStripClaimRefusesQuietly) {
    env_writer::unsetenv("GGML_GAUDI_Q4_KXN");
    env_writer::unsetenv("GGML_GAUDI_MME_DT");
    env_writer::unsetenv("GGML_GAUDI_MME_MUL_MAT");
    env_writer::unsetenv("GGML_GAUDI_MME_IN_PASS");
    env_writer::setenv("GGML_GAUDI_Q4_KXN", "1", 1);
    env_writer::setenv("GGML_GAUDI_Q4_KXN_STRIP_ROWS", "half", 1);
    ASSERT_EQ(ops_knobs::instance().q4_kxn_strip_rows(), kKxnStripRowsHalf);

    // n = 1536: n/2 = 768 is not a 512-row base -> strips_invalid refusal.
    {
        kxn_tensors t(GGML_TYPE_Q4_0, 1536, 5120, 2);
        recording_launcher l;
        EXPECT_FALSE(mme_mul_mat_kxn_claim(l, t.w, t.dst, 1536, 5120, 2));
        EXPECT_TRUE(l.quiet()) << "half ineligible refusal must leave no side effect";
    }
    // n = 5120: eligible two-strip decomposition, refused quietly before the
    // scratch slots because the recording launcher is not an in-pass launcher.
    {
        kxn_tensors t(GGML_TYPE_Q4_0, 5120, 5120, 2);
        recording_launcher l;
        EXPECT_FALSE(mme_mul_mat_kxn_claim(l, t.w, t.dst, 5120, 5120, 2));
        EXPECT_TRUE(l.quiet()) << "half eligible refusal must leave no side effect";
    }

    env_writer::unsetenv("GGML_GAUDI_Q4_KXN_STRIP_ROWS");
    env_writer::unsetenv("GGML_GAUDI_Q4_KXN");
}

// h1492: the Q8_0 small-N AUTO window predicate. nrb = n_pad / 256 < 32
// (n_pad <= 7936, i.e. n <= 7936) and k >= 4096. n_rows = 0 has nrb = 0, so the
// pure predicate reports true (later guards reject n == 0 as layout_overflow).
TEST(GaudiKxnStrip, Q8SmallNWindowPredicateBoundaries) {
    EXPECT_EQ(kKxnQ8AutoMinTok, 8u);
    EXPECT_EQ(kKxnQ8SmallNMinTok, 4u);

    EXPECT_TRUE(kxn_q8_small_n_ok(6144, 5120));
    EXPECT_TRUE(kxn_q8_small_n_ok(5120, 5120));
    EXPECT_TRUE(kxn_q8_small_n_ok(7936, 5120)) << "n_pad 7936 => nrb 31";
    EXPECT_FALSE(kxn_q8_small_n_ok(7937, 5120)) << "n_pad 8192 => nrb 32";
    EXPECT_FALSE(kxn_q8_small_n_ok(8192, 5120)) << "n_pad 8192 => nrb 32";
    EXPECT_FALSE(kxn_q8_small_n_ok(17408, 5120)) << "nrb 68";
    EXPECT_FALSE(kxn_q8_small_n_ok(6144, 4095));
    EXPECT_TRUE(kxn_q8_small_n_ok(6144, 4096));
    EXPECT_TRUE(kxn_q8_small_n_ok(0, 5120)) << "formula: nrb 0 < 32 and k >= 4096";
}

// h1492: the Q8_0 AUTO floor predicate: >= 8 always passes; 4..7 passes iff
// the small-N window holds; 0..3 always refuses.
TEST(GaudiKxnStrip, Q8AutoFloorPredicateBoundaries) {
    const uint32_t small_n[] = { 6144, 5120, 7936 };
    const uint32_t large_n[] = { 7937, 8192, 17408 };

    for (uint32_t n_tok = 0; n_tok <= 3; n_tok++) {
        for (uint32_t n : small_n) {
            EXPECT_FALSE(kxn_q8_auto_floor_ok(n, 5120, n_tok)) << "n=" << n << " n_tok=" << n_tok;
        }
        for (uint32_t n : large_n) {
            EXPECT_FALSE(kxn_q8_auto_floor_ok(n, 5120, n_tok)) << "n=" << n << " n_tok=" << n_tok;
        }
    }
    for (uint32_t n_tok : { 4u, 5u, 6u, 7u }) {
        for (uint32_t n : small_n) {
            EXPECT_EQ(kxn_q8_auto_floor_ok(n, 5120, n_tok), kxn_q8_small_n_ok(n, 5120))
                << "n=" << n << " n_tok=" << n_tok;
            EXPECT_TRUE(kxn_q8_auto_floor_ok(n, 5120, n_tok)) << "n=" << n << " n_tok=" << n_tok;
        }
        for (uint32_t n : large_n) {
            EXPECT_EQ(kxn_q8_auto_floor_ok(n, 5120, n_tok), kxn_q8_small_n_ok(n, 5120))
                << "n=" << n << " n_tok=" << n_tok;
            EXPECT_FALSE(kxn_q8_auto_floor_ok(n, 5120, n_tok)) << "n=" << n << " n_tok=" << n_tok;
        }
        EXPECT_FALSE(kxn_q8_auto_floor_ok(6144, 2048, n_tok));
        EXPECT_FALSE(kxn_q8_auto_floor_ok(6144, 4095, n_tok));
        EXPECT_TRUE(kxn_q8_auto_floor_ok(6144, 4096, n_tok));
    }
    for (uint32_t n_tok : { 8u, 12u, 512u }) {
        EXPECT_TRUE(kxn_q8_auto_floor_ok(6144, 5120, n_tok));
        EXPECT_TRUE(kxn_q8_auto_floor_ok(17408, 5120, n_tok));
        EXPECT_TRUE(kxn_q8_auto_floor_ok(99999, 512, n_tok));
    }
}

// h1492: the Q8_0 claim guards under the small-N AUTO window. Baseline
// n_tok = 8 passes; AUTO opens 4..7 only for nrb < 32 with k >= 4096; the
// refusal keeps its name and priority (it precedes n_tok_le_1); FORCE bypasses
// the floor; OFF refuses as knob_off.
TEST(GaudiKxnStrip, Q8ClaimGuardsSmallNWindow) {
    auto base = [](kxn_mode mode, uint32_t n, uint32_t k, uint32_t n_tok) {
        kxn_q8_guard_inputs g;
        g.n     = n;
        g.k     = k;
        g.n_tok = n_tok;
        g.mode  = mode;  // every other flag defaults true
        return g;
    };
    auto expect = [](const kxn_q8_guard_inputs & g, kxn_q8_refusal want) {
        const kxn_q8_refusal r = kxn_q8_claim_guards(g);
        EXPECT_EQ(r, want) << "n=" << g.n << " k=" << g.k << " n_tok=" << g.n_tok
                           << " mode=" << kxn_mode_name(g.mode) << " got " << kxn_q8_refusal_name(r)
                           << " want " << kxn_q8_refusal_name(want);
    };

    // Default-valid fixture: n_tok = 8 is ok in AUTO.
    EXPECT_EQ(kxn_q8_refusal_name(kxn_q8_refusal::n_tok_below_auto), "n_tok below the Q8 auto floor (< 8)");
    expect(base(kxn_mode::auto_, 6144, 5120, 8), kxn_q8_refusal::ok);

    // Small-N eligible: 4..7 open.
    for (uint32_t t : { 4u, 5u, 6u, 7u }) {
        expect(base(kxn_mode::auto_, 6144, 5120, t), kxn_q8_refusal::ok);
        expect(base(kxn_mode::auto_, 7936, 5120, t), kxn_q8_refusal::ok);
    }
    // nrb 32 boundary: 7937 pads to 8192 -> floor 8 stays.
    for (uint32_t t : { 4u, 5u, 6u, 7u }) {
        expect(base(kxn_mode::auto_, 7937, 5120, t), kxn_q8_refusal::n_tok_below_auto);
        expect(base(kxn_mode::auto_, 8192, 5120, t), kxn_q8_refusal::n_tok_below_auto);
        expect(base(kxn_mode::auto_, 17408, 5120, t), kxn_q8_refusal::n_tok_below_auto);
        expect(base(kxn_mode::auto_, 6144, 2048, t), kxn_q8_refusal::n_tok_below_auto);
    }
    expect(base(kxn_mode::auto_, 17408, 5120, 3), kxn_q8_refusal::n_tok_below_auto);
    expect(base(kxn_mode::auto_, 17408, 5120, 8), kxn_q8_refusal::ok);

    // The auto floor precedes n_tok_le_1: 1..3 refuse as n_tok_below_auto.
    for (uint32_t t : { 1u, 2u, 3u }) {
        expect(base(kxn_mode::auto_, 6144, 5120, t), kxn_q8_refusal::n_tok_below_auto);
        expect(base(kxn_mode::auto_, 17408, 5120, t), kxn_q8_refusal::n_tok_below_auto);
    }

    // OFF refuses any n_tok; FORCE bypasses the floor (even on a large shape).
    expect(base(kxn_mode::off, 6144, 5120, 8), kxn_q8_refusal::knob_off);
    expect(base(kxn_mode::off, 6144, 5120, 4), kxn_q8_refusal::knob_off);
    expect(base(kxn_mode::force, 17408, 5120, 4), kxn_q8_refusal::ok);
}
