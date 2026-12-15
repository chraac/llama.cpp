/*
 * h1265: the stage-probe body selector host gate (card-free).
 *
 * The staged load-rate ELFs (stage0..7/9/10_blk128) and the 256-row half body
 * were retired with their sources. This test pins the real, shared selector
 * (stage-probe-selector.h, also used by gaudi-bringup.cpp) to:
 *   - refuse the retired arms ("stage", "half", the numeric defaults) and the
 *     empty old-default, and
 *   - still select the live arms: shuf, bias, and the h1237 xdrow witness.
 *
 * The plant is the falsifier: a deliberately-wrong selector that still accepts
 * the retired "stage"/"5" spellings must make the SAME case table fail. If the
 * table stops catching that, this test fails before the tree's own predicate
 * matters (the test-gaudi-knobs census-plant pattern).
 */

#include "stage-probe-selector.h"

#include <gtest/gtest.h>

#include <cstring>

using gaudi_stage_probe::Body;

namespace {

struct Case {
    const char * in;
    Body         want;
};

// The full accepted-spelling contract. "stage"/"half"/"0"/"5"/"stage5" are the
// retired arms; empty/null is the gone "stage 0" default.
const Case kCases[] = {
    {"shuf",   Body::Shuf},
    {"bias",   Body::Bias},
    {"xdrow",  Body::Xdrow},
    {"vlm",    Body::Vlm},       // h1348 Item 1: the local-memory size probe
    {"xp",     Body::Xp},        // h1348: the shipped in-plane reader (baseline)
    {"chain",  Body::Chain},     // h1348: the product's two dispatches
    {"fq",     Body::Fq},        // h1348: the fused body
    {"fqd",    Body::Fqd},       // h1349 Item 1: the fused body with the plane write-back
    {"fs",     Body::Fs},        // h1350: the fused body with its plane in a scratch tensor
    {"fr",     Body::Fr},        // h1352: the same with pass 1 hand-pipelined
    {"xp256",  Body::Xp256},     // h1362: the xp body at 256 rows per item
    {"xp128",  Body::Xp128},     // h1362: the xp body at 128 rows per item
    {"xp256noshuf", Body::Xp256Noshuf},  // h1362: the 256-row body without its operand shuffles
    {"xp256noact",  Body::Xp256Noact},   // h1362: the 256-row body without its shuffles and activation loads
    {"xp256noactc0x2", Body::Xp256NoactC0x2},  // h1362: the noact ablation with c0 unrolled by 2
    {"xp256noactbx2",  Body::Xp256NoactBx2},   // h1362: the noact ablation with b unrolled by 2
    {"xp256c0x2",      Body::Xp256C0x2},       // h1362: the exact 256-row body with c0 unrolled by 2
    {"bias256c0x2",    Body::Bias256C0x2},     // phase4 item A: the fused bias_xr body at 256 rows, c0 unrolled by 2
    {"xp768c0x2",      Body::Xp768C0x2},       // phase4 item B: the exact 768-row (3 looped 256-row pairs) xp body
    {"",       Body::Invalid},   // the retired "empty == stage 0" default
    {nullptr,  Body::Invalid},
    {"stage",  Body::Invalid},   // the staged ELF arm (retired)
    {"half",   Body::Invalid},   // gemv_q4_0_blk128half (retired)
    {"0",      Body::Invalid},   // the old stage-0 spelling
    {"5",      Body::Invalid},   // a staged number
    {"stage5", Body::Invalid},   // the planted spelling
};

int count_failures(Body (*selector)(const char *)) {
    int n = 0;
    for (const Case & c : kCases) {
        if (selector(c.in) != c.want) {
            ++n;
        }
    }
    return n;
}

// The plant: a selector that still accepts the retired stage arm. The case
// table must flag it (count_failures > 0).
Body planted_accepts_stage(const char * s) {
    if (s != nullptr &&
        (std::strcmp(s, "stage") == 0 || std::strcmp(s, "5") == 0 ||
         std::strcmp(s, "stage5") == 0)) {
        return Body::Shuf;
    }
    return gaudi_stage_probe::parse(s);
}

}  // namespace

TEST(StageSelector, AcceptsOnlyTheLiveArms) {
    for (const Case & c : kCases) {
        EXPECT_EQ(c.want, gaudi_stage_probe::parse(c.in))
            << "input=" << (c.in != nullptr ? c.in : "<null>");
    }
}

TEST(StageSelector, CaseTableBitesOnARetiredStagePlant) {
    // The real predicate passes every case...
    EXPECT_EQ(0, count_failures(gaudi_stage_probe::parse));
    // ...and the table catches a selector that still accepts the retired arm.
    EXPECT_GT(count_failures(planted_accepts_stage), 0);
}
