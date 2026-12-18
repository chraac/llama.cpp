// tests/test-gaudi-d4-seam.cpp — host-side pin for the D4 pair and packed-copy
// kernel-name seams (h440).
//
// The bug this guards: `GGML_GAUDI_D4_Q4_KERNEL` /
// `GGML_GAUDI_D4_Q8_KERNEL` and
// `GGML_GAUDI_CPY_PACKED_KERNEL` were bare name strings assigned straight to
// `d.kernel_name`. The D4 pair launches a 6-input/2-output descriptor over the
// natural weight plane; a single-slot 4-in/1-out body named there computes
// "up" and leaves "gate" unwritten — a silent wrong answer, not a crash. The
// packed copy has the same shape: a generic copy reads the flat {4C-1} view as
// {k1, c}.
//
// The rule under test (pure, no env, no card):
//   empty/unset  -> the shipped default
//   a pair body  -> kept, either `ggml_` spelling (the loader strips it)
//   anything else-> refused, the shipped default is launched, caller logs once
//
// Note `ggml_gemv_q4_0_gu1` is refused on purpose: it was the h35
// one-projection bisector (the 4-in/1-out form despite its name) and h1390
// retired it with the other superseded Q4_0 pair A/B variants.

#include "gaudi-d4-kernel-name.h"

#include <gtest/gtest.h>

namespace {

using ggml::gaudi::blk128_gate_body_ok;
using ggml::gaudi::copy_packed_body_ok;
using ggml::gaudi::copy_packed_kernel_name;
using ggml::gaudi::d4_pair_body_ok;
using ggml::gaudi::d4_pair_kernel_name;

constexpr const char * Q4_DEFAULT = "ggml_gemv_q4_0_lanes_gu";
constexpr const char * Q8_DEFAULT = "ggml_gemv_q8_0_lanes_gu";
constexpr const char * CPY_DEFAULT = "ggml_copy_packed_f32_sqz0probe";

void expect(const ggml::gaudi::seam_kernel_choice & c, const char * want_name, bool want_refused) {
    EXPECT_STREQ(want_name, c.name);
    EXPECT_EQ(want_refused, c.refused) << "name=" << c.name;
}

}  // namespace

// Unset and empty both mean "shipped" (compose always assigns the knob).
TEST(d4_seam, defaults) {
    expect(d4_pair_kernel_name(true, nullptr), Q4_DEFAULT, false);
    expect(d4_pair_kernel_name(true, ""), Q4_DEFAULT, false);
    expect(d4_pair_kernel_name(false, nullptr), Q8_DEFAULT, false);
    expect(d4_pair_kernel_name(false, ""), Q8_DEFAULT, false);
    expect(copy_packed_kernel_name(nullptr), CPY_DEFAULT, false);
    expect(copy_packed_kernel_name(""), CPY_DEFAULT, false);
}

// The legal q4 pair set the seam must keep reachable, in both spellings. The
// former A/B variants were retired at h1390 and must now be refused.
TEST(d4_seam, q4_pair_bodies_are_kept) {
    const char * legal[] = {
        "ggml_gemv_q4_0_lanes_gu", "gemv_q4_0_lanes_gu",
    };
    for (const char * n : legal) {
        expect(d4_pair_kernel_name(true, n), n, false);
        EXPECT_TRUE(d4_pair_body_ok(n, true)) << n;
    }
}

TEST(d4_seam, q8_pair_bodies_are_kept) {
    const char * legal[] = {
        "ggml_gemv_q8_0_lanes_gu", "gemv_q8_0_lanes_gu",
        "ggml_gemv_q8_0_lanes_gu_hoist", "gemv_q8_0_lanes_gu_hoist",
    };
    for (const char * n : legal) {
        expect(d4_pair_kernel_name(false, n), n, false);
        EXPECT_TRUE(d4_pair_body_ok(n, false)) << n;
    }
}

// Single-slot bodies: refused to the shipped pair, never launched.
TEST(d4_seam, q4_single_slot_bodies_are_refused) {
    const char * bad[] = {
        "ggml_gemv_q4_0_gu1",           // the h35 bisector: 4-in/1-out (retired h1390)
        "ggml_gemv_q4_0_lanes_guw",     // h1390 retired walk A/B
        "ggml_gemv_q4_0_lanes_gu1p",    // h1390 retired pair A/B
        "ggml_gemv_q4_0_lanes_gu2",     // h1390 retired pair A/B
        "ggml_gemv_q4_0_lanes_gu4",     // h1390 retired pair A/B
        "ggml_gemv_q4_0_zp",
        "ggml_gemv_q4_0_lanes",
        "ggml_gemv_q4_0_lanes_tok4",
        "ggml_gemv_q4_0_blk128shuf",
        "ggml_gemv_q4_0_lanes_tok_blk128probe",
        "gemv_q4_0_lanes_gu_extra",     // near-name, not a body
        "ggml_copy_packed_f32",
    };
    for (const char * n : bad) {
        expect(d4_pair_kernel_name(true, n), Q4_DEFAULT, true);
        EXPECT_FALSE(d4_pair_body_ok(n, true)) << n;
    }
}

TEST(d4_seam, q8_single_slot_bodies_are_refused) {
    const char * bad[] = {
        "ggml_gemv_q8_0_lanes",
        "ggml_gemv_q8_0_lanes_bc",
        "ggml_gemv_q8_0_lanes_tok4",
        "ggml_gemv_q8_0_lanes_splitk4",
        "ggml_gemv_q4_0_lanes_gu",      // wrong quant for the q8 seam
    };
    for (const char * n : bad) {
        expect(d4_pair_kernel_name(false, n), Q8_DEFAULT, true);
        EXPECT_FALSE(d4_pair_body_ok(n, false)) << n;
    }
}

// The two packed-copy bodies; anything else is a different plane.
TEST(d4_seam, copy_packed_bodies) {
    const char * legal[] = {
        "ggml_copy_packed_f32", "copy_packed_f32",
        "ggml_copy_packed_f32_sqz0probe", "copy_packed_f32_sqz0probe",
    };
    for (const char * n : legal) {
        expect(copy_packed_kernel_name(n), n, false);
        EXPECT_TRUE(copy_packed_body_ok(n)) << n;
    }
    const char * bad[] = {
        "ggml_copy_f32",
        "ggml_copy_packed_f32_extra",
        "ggml_gemv_q4_0_lanes_gu",
    };
    for (const char * n : bad) {
        expect(copy_packed_kernel_name(n), CPY_DEFAULT, true);
        EXPECT_FALSE(copy_packed_body_ok(n)) << n;
    }
}

// h1249: the blk128 decode gate's accepted spellings. Naming any of the three
// plain blk128-plane readers (the original, _xp, _xr) in
// GGML_GAUDI_Q4_KERNEL keeps the blk128 decode dispatch; the Q4_XD_IN_PLANE
// knob still picks the launched body. The loader strips a leading `ggml_`, so
// BOTH spellings must resolve identically. This is the ONE list shared by
// `q4_blk128_eligible` and `q4kern_blk` (gaudi-d4-kernel-name.h).
TEST(d4_seam, blk128_gate_accepts_all_spellings) {
    const char * legal[] = {
        "ggml_gemv_q4_0_blk128shuf",    "gemv_q4_0_blk128shuf",
        "ggml_gemv_q4_0_blk128shuf_xp", "gemv_q4_0_blk128shuf_xp",
        "ggml_gemv_q4_0_blk128shuf_xr", "gemv_q4_0_blk128shuf_xr",
    };
    for (const char * n : legal) {
        EXPECT_TRUE(blk128_gate_body_ok(n)) << n;
    }
}

// Everything that is NOT one of those three bodies, including the fused
// residual body, the natural-plane body, the prefill probe, and empty.
TEST(d4_seam, blk128_gate_refuses_other_bodies) {
    const char * bad[] = {
        "gemv_q4_0_blk128bias",            "ggml_gemv_q4_0_blk128bias",
        "gemv_q4_0_zp",                    "ggml_gemv_q4_0_zp",
        "gemv_q4_0_lanes_tok_blk128probe", "ggml_gemv_q4_0_lanes_tok_blk128probe",
        "gemv_q4_0_blk128shuf_rot",        "ggml_gemv_q4_0_blk128shuf_rot",
        "gemv_q4_0_blk128",                "gemv_q4_0_blk128shuf_extra",
        "",
    };
    for (const char * n : bad) {
        EXPECT_FALSE(blk128_gate_body_ok(n)) << n;
    }
}

// PLANTED DEFECT: before h1249 `q4_blk128_eligible` compared the seam against
// the ONE `ggml_`-prefixed original spelling, so the bare `_xp` / `_xr` names
// (and the bare original) were rejected and fell through to a forced
// natural-plane launch under that name (wrong output, rc 0). This case bites
// if the shared helper regresses to a single strcmp.
TEST(d4_seam, blk128_gate_bare_fast_bodies_are_accepted) {
    EXPECT_TRUE(blk128_gate_body_ok("gemv_q4_0_blk128shuf"));
    EXPECT_TRUE(blk128_gate_body_ok("gemv_q4_0_blk128shuf_xp"));
    EXPECT_TRUE(blk128_gate_body_ok("gemv_q4_0_blk128shuf_xr"));
}
