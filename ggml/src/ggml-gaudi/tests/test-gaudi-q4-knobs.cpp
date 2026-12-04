// tests/test-gaudi-q4-knobs.cpp — host-side pin for the h1253 Q4 blk128 knob
// retirement (the pure half of D3/D4; no env read, no card).
//
// The bug this guards: the original plain body (gemv_q4_0_blk128shuf), the
// rotated-load body (_blk128shuf_rot) and the old fused body
// (gemv_q4_0_blk128bias) were removed. Three knobs used to select them:
//   GGML_GAUDI_Q4_XD_IN_PLANE=0            the plain off arm
//   GGML_GAUDI_Q4_XD_IN_PLANE_BIAS=<any>   the old fused body
//   GGML_GAUDI_Q4_ROT=<any>                the rotated-load body
// A silent fallback to the default would let an old A/B script compare the
// default with itself (D3). The dispatcher therefore REFUSES, and the helpers
// below are the ONE place that decides "removed". This test bites if a future
// edit turns any of them back into a silent default.
//
// D4: GGML_GAUDI_Q4_KERNEL gains the neutral `blk128` token; the retired
// original's string and the two fixed readers stay accepted as gate selectors
// (the body a value names is no longer launched by the value — the
// Q4_XD_IN_PLANE knob picks xp or xr).

#include "gaudi-d4-kernel-name.h"

#include <gtest/gtest.h>

namespace {

using ggml::gaudi::blk128_gate_body_ok;
using ggml::gaudi::q4_rot_removed;
using ggml::gaudi::q4_xd_bias_removed;
using ggml::gaudi::q4_xd_in_plane_removed;
using ggml::gaudi::q4_xd_plane_is_xr;

}  // namespace

// D4: the neutral token plus the retired original and the two fixed readers,
// both spellings (the loader strips a leading `ggml_`).
TEST(q4_knobs, gate_accepts_token_and_readers) {
    const char * legal[] = {
        "blk128",
        "ggml_gemv_q4_0_blk128shuf",    "gemv_q4_0_blk128shuf",
        "ggml_gemv_q4_0_blk128shuf_xp", "gemv_q4_0_blk128shuf_xp",
        "ggml_gemv_q4_0_blk128shuf_xr", "gemv_q4_0_blk128shuf_xr",
    };
    for (const char * n : legal) {
        EXPECT_TRUE(blk128_gate_body_ok(n)) << n;
    }
}

// Everything that is NOT the token or one of those readers: the fused body,
// the deleted rot body, the natural-plane body, the prefill probe, the near
// miss `gemv_q4_0_blk128`, and empty.
TEST(q4_knobs, gate_refuses_other_spellings) {
    const char * bad[] = {
        "gemv_q4_0_blk128bias",            "ggml_gemv_q4_0_blk128bias",
        "gemv_q4_0_blk128bias_xr",         "ggml_gemv_q4_0_blk128bias_xr",
        "gemv_q4_0_blk128shuf_rot",        "ggml_gemv_q4_0_blk128shuf_rot",
        "gemv_q4_0_zp",                    "ggml_gemv_q4_0_zp",
        "gemv_q4_0_lanes_tok_blk128probe", "ggml_gemv_q4_0_lanes_tok_blk128probe",
        "gemv_q4_0_blk128",                "blk1280",   "blk128shuf_xp",
        "gemv_q4_0_blk128shuf_extra",
        "",
    };
    for (const char * n : bad) {
        EXPECT_FALSE(blk128_gate_body_ok(n)) << n;
    }
}

// The two-state xd-in-plane selector: only the literal "xr" is reader-only;
// unset/empty and every other value are the default xp state. The old "0" off
// arm is NOT a state any more (it is refused below).
TEST(q4_knobs, xd_in_plane_is_two_state) {
    EXPECT_TRUE(q4_xd_plane_is_xr("xr"));
    EXPECT_FALSE(q4_xd_plane_is_xr(nullptr));
    EXPECT_FALSE(q4_xd_plane_is_xr(""));
    EXPECT_FALSE(q4_xd_plane_is_xr("XR"));
    EXPECT_FALSE(q4_xd_plane_is_xr("0"));
    EXPECT_FALSE(q4_xd_plane_is_xr("1"));
    EXPECT_FALSE(q4_xd_plane_is_xr("xp"));
}

// D3: exactly the removed spellings are refused. Empty/unset is compose's
// "unset" and must stay accepted (it selects the default).
TEST(q4_knobs, xd_in_plane_zero_is_removed) {
    EXPECT_TRUE(q4_xd_in_plane_removed("0"));
    EXPECT_FALSE(q4_xd_in_plane_removed(nullptr));
    EXPECT_FALSE(q4_xd_in_plane_removed(""));
    EXPECT_FALSE(q4_xd_in_plane_removed("1"));
    EXPECT_FALSE(q4_xd_in_plane_removed("00"));
    EXPECT_FALSE(q4_xd_in_plane_removed("xr"));
    EXPECT_FALSE(q4_xd_in_plane_removed("xp"));
}

// D3: any NON-EMPTY value of the two retired knobs is refused; empty/unset is
// the compose "unset" and selects the shipped body.
TEST(q4_knobs, bias_and_rot_are_removed_when_set) {
    EXPECT_FALSE(q4_xd_bias_removed(nullptr));
    EXPECT_FALSE(q4_xd_bias_removed(""));
    EXPECT_TRUE(q4_xd_bias_removed("0"));
    EXPECT_TRUE(q4_xd_bias_removed("1"));
    EXPECT_TRUE(q4_xd_bias_removed("all"));

    EXPECT_FALSE(q4_rot_removed(nullptr));
    EXPECT_FALSE(q4_rot_removed(""));
    EXPECT_TRUE(q4_rot_removed("0"));
    EXPECT_TRUE(q4_rot_removed("1"));
}

// PLANTED DEFECT (the "silent default"): before h1253, Q4_XD_IN_PLANE=0 and
// any non-empty _BIAS/Q4_ROT silently changed the launched body. If the
// detectors regress to "always false" (a silent default), the three removed
// spellings would be accepted as ordinary values and every case here fails.
TEST(q4_knobs, PLANT_removed_knobs_are_detected_not_silently_defaulted) {
    EXPECT_TRUE(q4_xd_in_plane_removed("0"));
    EXPECT_TRUE(q4_xd_bias_removed("0"));
    EXPECT_TRUE(q4_xd_bias_removed("1"));
    EXPECT_TRUE(q4_rot_removed("1"));
    // and the near misses stay accepted: a detector that refuses everything
    // would make compose's empty/unset refuse the default.
    EXPECT_FALSE(q4_xd_in_plane_removed(""));
    EXPECT_FALSE(q4_xd_bias_removed(""));
    EXPECT_FALSE(q4_rot_removed(""));
}
