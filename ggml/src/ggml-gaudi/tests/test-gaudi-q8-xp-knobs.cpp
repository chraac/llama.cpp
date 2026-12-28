// tests/test-gaudi-q8-xp-knobs.cpp — h1462 host-side pins for the Q8_0
// packed-activation-plane decode pair (GGML_GAUDI_Q8_XP):
//   * the default-ON knob parse (not_zero: unset / empty / any value but
//     exactly "0" ON; exactly "0" OFF);
//   * the dispatch predicate (gaudi-q8-xp-gate.h): decode Q8_0 dense launches
//     whose shipped choice is the single-slot `_c` body only;
//   * the name choice: the xp pair (producer ggml_quantize_q8_1_pack_xp +
//     reader ggml_gemv_q8_0_lanes_xp) when eligible, else the shipped chain
//     (ggml_quantize_q8_1 + ggml_gemv_q8_0_lanes_c), with the existing
//     GGML_GAUDI_Q8_KERNEL seam rules unchanged;
//   * the knob table resolves the env value once (ops_knobs::instance()).
//
// Pure/no card; the env-table case goes through the knob_env writer so the
// knob registry and the one-read table are both exercised.

#include "gaudi-q8-kernel-name.h"
#include "gaudi-q8-xp-gate.h"
#include "knob_env.h"

#include <gtest/gtest.h>

namespace {

using ggml::gaudi::Q8_DECODE_BODY;
using ggml::gaudi::Q8_PRODUCER;
using ggml::gaudi::Q8_XP_BODY;
using ggml::gaudi::Q8_XP_PRODUCER;
using ggml::gaudi::q8_gemv_kernel_name;
using ggml::gaudi::q8_xp_dispatch;
using ggml::gaudi::q8_xp_eligible;
using ggml::gaudi::q8_xp_knob_on;
using ggml::gaudi::q8_xp_plan;

q8_xp_plan base_plan() {
    q8_xp_plan p;
    p.knob                = true;
    p.q8                  = true;
    p.n_tok               = 1;
    p.k                   = 2048;
    p.nb                  = 64;
    p.moe_slice           = false;
    p.real_device         = true;
    p.splitk              = false;
    p.pair_half           = false;
    p.seam                = nullptr;
    p.shared_plane_stuffed = true;
    return p;
}

}  // namespace

TEST(q8_xp_knob, default_on_not_zero_parse) {
    EXPECT_TRUE(q8_xp_knob_on(nullptr));   // unset: ON
    EXPECT_TRUE(q8_xp_knob_on(""));        // empty (compose unset): ON
    EXPECT_FALSE(q8_xp_knob_on("0"));      // exactly "0": OFF
    EXPECT_TRUE(q8_xp_knob_on("1"));
    EXPECT_TRUE(q8_xp_knob_on("yes"));
    EXPECT_TRUE(q8_xp_knob_on("00"));      // not exactly "0": ON
}

TEST(q8_xp_knob, predicate_admits_decode_q8) {
    const q8_xp_plan p = base_plan();
    EXPECT_TRUE(q8_xp_eligible(p));
    const auto c = q8_xp_dispatch(p);
    EXPECT_TRUE(c.xp);
    EXPECT_STREQ("ggml_gemv_q8_0_lanes_xp", c.gemv_name);
    EXPECT_STREQ("ggml_quantize_q8_1_pack_xp", c.producer_name);
}

TEST(q8_xp_knob, predicate_refuses_every_non_decode_case) {
    auto expect_refused = [](const q8_xp_plan & p, const char * why) {
        EXPECT_FALSE(q8_xp_eligible(p)) << why;
        const auto c = q8_xp_dispatch(p);
        EXPECT_FALSE(c.xp) << why;
        EXPECT_STREQ("ggml_gemv_q8_0_lanes_c", c.gemv_name) << why;
        EXPECT_STREQ("ggml_quantize_q8_1", c.producer_name) << why;
    };
    {
        q8_xp_plan p = base_plan();
        p.knob       = false;
        expect_refused(p, "knob off");
    }
    {
        q8_xp_plan p = base_plan();
        p.q8         = false;
        expect_refused(p, "not a Q8_0 weight");
    }
    {
        q8_xp_plan p = base_plan();
        p.n_tok      = 2;
        expect_refused(p, "prefill / batched columns");
    }
    {
        q8_xp_plan p = base_plan();
        p.n_tok      = 0;
        expect_refused(p, "no columns");
    }
    {
        q8_xp_plan p = base_plan();
        p.k          = 0;
        expect_refused(p, "zero K");
    }
    {
        q8_xp_plan p = base_plan();
        p.k          = 2047;
        p.nb         = 63;
        expect_refused(p, "K not a multiple of 32");
    }
    {
        q8_xp_plan p = base_plan();
        p.nb         = 63;
        expect_refused(p, "nb disagrees with K/32");
    }
    {
        q8_xp_plan p = base_plan();
        p.moe_slice  = true;
        expect_refused(p, "MoE expert slice, not dense");
    }
    {
        q8_xp_plan p  = base_plan();
        p.real_device = false;
        expect_refused(p, "mock/stub launcher");
    }
    {
        q8_xp_plan p = base_plan();
        p.splitk     = true;
        expect_refused(p, "split-K route owns the launch");
    }
    {
        q8_xp_plan p = base_plan();
        p.pair_half  = true;
        expect_refused(p, "D4 / V+K pair half is held or fused by _gu");
    }
    {
        q8_xp_plan p = base_plan();
        p.seam       = "ggml_gemv_q8_0_lanes_c";
        expect_refused(p, "explicit GGML_GAUDI_Q8_KERNEL seam");
    }
    {
        q8_xp_plan p = base_plan();
        p.seam       = "ggml_gemv_q8_0_lanes";
        expect_refused(p, "explicit legacy seam");
    }
    {
        q8_xp_plan p = base_plan();
        p.shared_plane_stuffed = false;
        expect_refused(p, "Q4 xr state: the shared D6 plane is unstuffed");
    }
}

// compose with the shipped resolver: an empty seam is "unset" (compose forwards
// unset as ""), so xp still engages; the decode default stays `_c`; prefill
// keeps the tok4 tile rule.
TEST(q8_xp_knob, name_choice_composes_with_q8_seam) {
    q8_xp_plan p = base_plan();
    p.seam       = "";
    EXPECT_TRUE(q8_xp_eligible(p));
    EXPECT_STREQ(Q8_XP_BODY, q8_xp_dispatch(p).gemv_name);
    EXPECT_STREQ(Q8_DECODE_BODY, q8_gemv_kernel_name(nullptr, false, p.seam).name);

    p.seam = "ggml_gemv_q8_0_lanes";
    EXPECT_FALSE(q8_xp_eligible(p));
    EXPECT_STREQ("ggml_gemv_q8_0_lanes", q8_gemv_kernel_name(nullptr, false, p.seam).name);
    EXPECT_STREQ(Q8_DECODE_BODY, q8_xp_dispatch(p).gemv_name);
    EXPECT_STREQ(Q8_PRODUCER, q8_xp_dispatch(p).producer_name);

    // prefill (n_tok >= 4): the predicate refuses and the tile rule is intact
    q8_xp_plan q = base_plan();
    q.n_tok = 4;
    EXPECT_FALSE(q8_xp_eligible(q));
    EXPECT_STREQ("ggml_gemv_q8_0_lanes_tok4", q8_gemv_kernel_name(nullptr, true, nullptr).name);
    const auto refused = q8_gemv_kernel_name(nullptr, true, Q8_XP_BODY);
    EXPECT_STREQ("ggml_gemv_q8_0_lanes_tok4", refused.name);
    EXPECT_TRUE(refused.refused);
}

TEST(q8_xp_knob, knob_table_reads_q8_xp_once) {
    env_writer::unsetenv("GGML_GAUDI_Q8_XP");
    EXPECT_TRUE(ggml::gaudi::ops_knobs::instance().q8_xp()) << "unset defaults ON";

    env_writer::setenv("GGML_GAUDI_Q8_XP", "", 1);
    EXPECT_TRUE(ggml::gaudi::ops_knobs::instance().q8_xp()) << "empty is ON";

    env_writer::setenv("GGML_GAUDI_Q8_XP", "0", 1);
    EXPECT_FALSE(ggml::gaudi::ops_knobs::instance().q8_xp()) << "\"0\" is OFF";

    env_writer::setenv("GGML_GAUDI_Q8_XP", "1", 1);
    EXPECT_TRUE(ggml::gaudi::ops_knobs::instance().q8_xp());

    env_writer::setenv("GGML_GAUDI_Q8_XP", "yes", 1);
    EXPECT_TRUE(ggml::gaudi::ops_knobs::instance().q8_xp());

    env_writer::setenv("GGML_GAUDI_Q8_XP", "00", 1);
    EXPECT_TRUE(ggml::gaudi::ops_knobs::instance().q8_xp()) << "not exactly \"0\" is ON";

    env_writer::setenv("GGML_GAUDI_Q8_XP", "0", 1);
    EXPECT_FALSE(ggml::gaudi::ops_knobs::instance().q8_xp());

    env_writer::unsetenv("GGML_GAUDI_Q8_XP");
    EXPECT_TRUE(ggml::gaudi::ops_knobs::instance().q8_xp()) << "restored unset is ON";
}
