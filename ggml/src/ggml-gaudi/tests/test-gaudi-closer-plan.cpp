// tests/test-gaudi-closer-plan.cpp — h1372 candidate C1: the fused closer's
// chunk/plan composition, host-side and device-free.
//
// The launcher's batch_mirror_close() uses gaudi-closer-plan.h to decide the
// closer plan, refuse the fused mode under every diagnostic knob, and build the
// wait index list. These cases pin that decomposition:
//   * the fused knob's eligibility rules (default OFF; every diagnostic and
//     depth 2 refuse it by name; the shipped split path is unchanged);
//   * the closer chunk counts — split = 2 (+ witness chunks), fused = 1, so a
//     pass's total chunks are n_queues+2 (split) vs n_queues+1 (fused);
//   * the wait list picks each queue's LAST word (multi-queue p8/p16 cover all
//     queues), falls back to the full word list when the last-word map is
//     empty, and is empty when the pass published no words (the fused kernel's
//     N = 0 path still writes the host page after the vacuous wait).

#include "gaudi-closer-plan.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace ggml::gaudi;

struct test_word {
    uint64_t va = 0;
};

TEST(GaudiCloserPlan, FusedAllowedByDefaultAndRefusedByEveryDiagnostic) {
    closer_conflict_flags ok;
    EXPECT_TRUE(closer_fused_allowed(ok));
    EXPECT_EQ(closer_fused_refusal(ok), nullptr);

    // Each blocker alone must refuse, naming the knob.
    {
        closer_conflict_flags f = ok;
        f.mailbox_host = false;
        EXPECT_EQ(std::string(closer_fused_refusal(f)), "GGML_GAUDI_MAILBOX_HOST off");
    }
    {
        closer_conflict_flags f = ok;
        f.depth2 = true;
        EXPECT_NE(closer_fused_refusal(f), nullptr);
    }
    {
        closer_conflict_flags f = ok;
        f.order_nospin = true;
        EXPECT_EQ(std::string(closer_fused_refusal(f)), "GGML_GAUDI_ORDER_NOSPIN");
    }
    {
        closer_conflict_flags f = ok;
        f.closer_nop = true;
        EXPECT_EQ(std::string(closer_fused_refusal(f)), "GGML_GAUDI_BATCH_CLOSER_NOP");
    }
    {
        closer_conflict_flags f = ok;
        f.wait_flush = true;
        EXPECT_EQ(std::string(closer_fused_refusal(f)), "GGML_GAUDI_BATCH_WAIT_FLUSH");
    }
    {
        closer_conflict_flags f = ok;
        f.wait_rstpref = true;
        EXPECT_EQ(std::string(closer_fused_refusal(f)), "GGML_GAUDI_BATCH_WAIT_RSTPREF");
    }
    {
        closer_conflict_flags f = ok;
        f.publish_const = true;
        EXPECT_EQ(std::string(closer_fused_refusal(f)), "GGML_GAUDI_BATCH_PUBLISH_CONST");
    }
    {
        closer_conflict_flags f = ok;
        f.closer_device = true;
        EXPECT_EQ(std::string(closer_fused_refusal(f)), "GGML_GAUDI_BATCH_CLOSER_DEVICE");
    }
    {
        closer_conflict_flags f = ok;
        f.witness = true;
        EXPECT_NE(closer_fused_refusal(f), nullptr);
    }
    {
        closer_conflict_flags f = ok;
        f.witness_pre = true;
        EXPECT_NE(closer_fused_refusal(f), nullptr);
    }
    {
        closer_conflict_flags f = ok;
        f.tail_witness = true;
        EXPECT_NE(closer_fused_refusal(f), nullptr);
    }
    {
        closer_conflict_flags f = ok;
        f.closer_witness = true;
        EXPECT_EQ(std::string(closer_fused_refusal(f)), "GGML_GAUDI_BATCH_CLOSER_WITNESS");
    }
    {
        closer_conflict_flags f = ok;
        f.signal_dual = true;
        EXPECT_EQ(std::string(closer_fused_refusal(f)), "GGML_GAUDI_BATCH_SIGNAL_DUAL");
    }
    {
        closer_conflict_flags f = ok;
        f.signal_retry = true;
        EXPECT_EQ(std::string(closer_fused_refusal(f)), "GGML_GAUDI_BATCH_SIGNAL_RETRY");
    }
    {
        closer_conflict_flags f = ok;
        f.signal_sentinel = true;
        EXPECT_EQ(std::string(closer_fused_refusal(f)), "GGML_GAUDI_BATCH_SIGNAL_SENTINEL");
    }
    {
        closer_conflict_flags f = ok;
        f.signal_selfwitness = true;
        EXPECT_EQ(std::string(closer_fused_refusal(f)), "GGML_GAUDI_BATCH_SIGNAL_SELFWITNESS");
    }
    {
        closer_conflict_flags f = ok;
        f.signal_fence = true;
        EXPECT_EQ(std::string(closer_fused_refusal(f)), "GGML_GAUDI_BATCH_SIGNAL_FENCE");
    }
}

TEST(GaudiCloserPlan, PlanSelectPreservesTheShippedGuards) {
    // Shipped split path: closer only when MAILBOX_HOST is on, the pass
    // published words, the host page is mapped and the wait kernel loaded.
    EXPECT_EQ(closer_plan_select(false, true, true, true, false), closer_kind::none);
    EXPECT_EQ(closer_plan_select(true, false, true, true, false), closer_kind::none);
    EXPECT_EQ(closer_plan_select(true, true, false, true, false), closer_kind::none);
    EXPECT_EQ(closer_plan_select(true, true, true, false, false), closer_kind::none);
    EXPECT_EQ(closer_plan_select(true, true, true, true, false), closer_kind::split);

    // Fused mode uses the same gates and selects the single fused chunk.
    EXPECT_EQ(closer_plan_select(false, true, true, true, true), closer_kind::none);
    EXPECT_EQ(closer_plan_select(true, false, true, true, true), closer_kind::none);
    EXPECT_EQ(closer_plan_select(true, true, false, true, true), closer_kind::none);
    EXPECT_EQ(closer_plan_select(true, true, true, false, true), closer_kind::none);
    EXPECT_EQ(closer_plan_select(true, true, true, true, true), closer_kind::fused);
}

TEST(GaudiCloserPlan, ChunkCountsAreNQueuesPlusTwoSplitAndPlusOneFused) {
    EXPECT_EQ(closer_chunk_count(closer_kind::none), 0u);
    EXPECT_EQ(closer_chunk_count(closer_kind::split), 2u);
    EXPECT_EQ(closer_chunk_count(closer_kind::split, true, false), 3u);
    EXPECT_EQ(closer_chunk_count(closer_kind::split, false, true), 3u);
    EXPECT_EQ(closer_chunk_count(closer_kind::split, true, true), 4u);
    EXPECT_EQ(closer_chunk_count(closer_kind::fused), 1u);
    // Witness chunks are refused under fused; the count stays one regardless.
    EXPECT_EQ(closer_chunk_count(closer_kind::fused, true, true), 1u);

    // Pass-own chunk arithmetic at the h1372 shapes: one tail signal per
    // queue owning a word, plus the closer chunks.
    for (uint32_t queues : { 1u, 8u, 16u }) {
        const uint32_t split_own = queues + closer_chunk_count(closer_kind::split);
        const uint32_t fused_own = queues + closer_chunk_count(closer_kind::fused);
        EXPECT_EQ(split_own, queues + 2u);
        EXPECT_EQ(fused_own, queues + 1u);
        EXPECT_EQ(split_own - fused_own, 1u);
    }
}

TEST(GaudiCloserPlan, WaitIndicesPreferThePerQueueLastWord) {
    const uint64_t mail_va = 0x100000000ull;
    const std::vector<test_word> build = {
        { mail_va + 0u * 4u },
        { mail_va + 1u * 4u },
        { mail_va + 2u * 4u },
        { mail_va + 3u * 4u },
    };
    // Single queue: all earlier words collapse to the queue's last word.
    {
        std::unordered_map<uint32_t, uint64_t> last;
        last[0] = mail_va + 3u * 4u;
        const auto widx = closer_wait_indices(mail_va, last, build);
        ASSERT_EQ(widx.size(), 1u);
        EXPECT_EQ(widx[0], 3u);
    }
    // Multi-queue p16: one wait word per queue, each a valid index.
    {
        std::unordered_map<uint32_t, uint64_t> last;
        for (uint32_t q = 0; q < 16u; q++) {
            last[q] = mail_va + (uint64_t) (q * 16u + 15u) * 4u;
        }
        const auto widx = closer_wait_indices(mail_va, last, build);
        ASSERT_EQ(widx.size(), 16u);
        for (uint32_t q = 0; q < 16u; q++) {
            const bool found =
                std::find(widx.begin(), widx.end(), (uint32_t) (q * 16u + 15u)) != widx.end();
            EXPECT_TRUE(found) << "missing last word of queue " << q;
        }
    }
    // Empty last-word bookkeeping: fall back to the full pass word list, so the
    // wait is never weakened.
    {
        const std::unordered_map<uint32_t, uint64_t> last;
        const auto widx = closer_wait_indices(mail_va, last, build);
        ASSERT_EQ(widx.size(), build.size());
        for (size_t i = 0; i < build.size(); i++) {
            EXPECT_EQ(widx[i], (uint32_t) i);
        }
    }
    // Empty pass word set: empty wait list (no words to observe).
    {
        const std::unordered_map<uint32_t, uint64_t> last;
        const std::vector<test_word> empty;
        EXPECT_TRUE(closer_wait_indices(mail_va, last, empty).empty());
    }
}

}  // namespace
