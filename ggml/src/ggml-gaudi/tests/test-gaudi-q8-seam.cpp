// tests/test-gaudi-q8-seam.cpp — host-side pin for the q8_0 GEMV kernel-name
// seam (h157 item 1).
//
// The bug this guards: the named seam (`GGML_GAUDI_Q8_KERNEL`) used to outrank
// the >= 4-column tok4 tile, so any named body silently replaced the prefill
// tile and an A/B measured two variables at once. h155's pp rows were
// untiled-vs-tiled by accident.
//
// The rule under test (pure, no env, no card):
//   split-K in use        -> its own kernel; the seam is not consulted
//   n_tok < 4 (decode)    -> any named body wins
//   n_tok >= 4 (prefill)  -> only a tile variant (a name containing "_tok")
//                            may override the shipped tok4 tile; any other
//                            name is refused and falls back to the tile.

#include "gaudi-q8-kernel-name.h"

#include <gtest/gtest.h>

#include <cstring>

namespace {

using ggml::gaudi::Q8_KERNEL_LANES;
using ggml::gaudi::Q8_KERNEL_TILE;
using ggml::gaudi::q8_gemv_kernel_name;

constexpr const char * SEAM_TOK4_BC = "ggml_gemv_q8_0_lanes_tok4_bc";  // h156 body
constexpr const char * SEAM_TOK2    = "ggml_gemv_q8_0_lanes_tok2_uj4"; // another tile variant
constexpr const char * SEAM_BC      = "ggml_gemv_q8_0_lanes_bc";       // h155 diet, non-tile
constexpr const char * SEAM_LANES   = "ggml_gemv_q8_0_lanes";          // non-tile
constexpr const char * SPLITK_NAME  = "ggml_gemv_q8_0_lanes_splitk4";

void expect_choice(const char * splitk_name, bool tile, const char * seam,
                   const char * want_name, bool want_refused) {
    const auto c = q8_gemv_kernel_name(splitk_name, tile, seam);
    EXPECT_STREQ(want_name, c.name);
    EXPECT_EQ(want_refused, c.refused) << "name=" << c.name;
}

}  // namespace

// n_tok < 4 (decode): the free seam is kept, tile or no tile.
TEST(q8_seam, decode_any_named_body) {
    expect_choice(nullptr, false, nullptr,   Q8_KERNEL_LANES, false);
    expect_choice(nullptr, false, "",        Q8_KERNEL_LANES, false);  // empty env = unset
    expect_choice(nullptr, false, SEAM_BC,   SEAM_BC,         false);
    expect_choice(nullptr, false, SEAM_TOK4_BC, SEAM_TOK4_BC, false);
}

// n_tok >= 4 (prefill), no seam: the shipped tile.
TEST(q8_seam, prefill_default_is_the_tile) {
    expect_choice(nullptr, true, nullptr, Q8_KERNEL_TILE, false);
    expect_choice(nullptr, true, "",      Q8_KERNEL_TILE, false);
}

// n_tok >= 4: a name that is itself a tile variant may override the tile.
TEST(q8_seam, prefill_accepts_tile_variants) {
    expect_choice(nullptr, true, SEAM_TOK4_BC, SEAM_TOK4_BC, false);
    expect_choice(nullptr, true, SEAM_TOK2,    SEAM_TOK2,    false);
    expect_choice(nullptr, true, Q8_KERNEL_TILE, Q8_KERNEL_TILE, false);
}

// n_tok >= 4: a non-tile name is refused, one log line is requested, and the
// shipped tile runs.
TEST(q8_seam, prefill_refuses_non_tile_seams) {
    expect_choice(nullptr, true, SEAM_BC,    Q8_KERNEL_TILE, true);
    expect_choice(nullptr, true, SEAM_LANES, Q8_KERNEL_TILE, true);
}

// Split-K in use: its own kernel wins at every n_tok and the seam is ignored.
TEST(q8_seam, splitk_route_ignores_the_seam) {
    for (bool tile : { false, true }) {
        expect_choice(SPLITK_NAME, tile, nullptr,       SPLITK_NAME, false);
        expect_choice(SPLITK_NAME, tile, "",            SPLITK_NAME, false);
        expect_choice(SPLITK_NAME, tile, SEAM_BC,       SPLITK_NAME, false);
        expect_choice(SPLITK_NAME, tile, SEAM_TOK4_BC,  SPLITK_NAME, false);
    }
}

// The guard is a name property, not a position: the h155 untiled control is
// refused exactly because it lacks "_tok".
TEST(q8_seam, tile_rule_is_the_tok_substring) {
    EXPECT_NE(nullptr, std::strstr(SEAM_TOK4_BC, "_tok"));
    EXPECT_EQ(nullptr, std::strstr(SEAM_BC, "_tok"));
    EXPECT_EQ(nullptr, std::strstr(SEAM_LANES, "_tok"));
}

// ---------------------------------------------------------------------------
// h158: the decode shape gate for the packed-broadcast body.
//
// The five rows h157 measured at the 1B's deployed matrices must map exactly;
// the rule is `n_tok == 1 && (items <= 2 || k >= 4096)`.
// ---------------------------------------------------------------------------

using ggml::gaudi::Q8_KERNEL_BC;
using ggml::gaudi::q8_prefers_bc_body;

TEST(q8_gate, h157_five_deployed_cells) {
    EXPECT_FALSE(q8_prefers_bc_body(1,   8, 2048));  // attn_q/o      8 items, k=2048  tie (-0.34 %)
    EXPECT_TRUE (q8_prefers_bc_body(1,   2, 2048));  // attn_k/v      2 items, k=2048  win (-6.52 %)
    EXPECT_FALSE(q8_prefers_bc_body(1,  32, 2048));  // ffn_gate/up  32 items, k=2048  loss (+5.57 %)
    EXPECT_TRUE (q8_prefers_bc_body(1,   8, 8192));  // ffn_down      8 items, k=8192  win (-4.56 %)
    EXPECT_FALSE(q8_prefers_bc_body(1, 501, 2048));  // output      501 items, k=2048  loss (+9.77 %)
}

TEST(q8_gate, rule_boundaries) {
    // the two axes are independent: items <= 2 at any k, or k >= 4096 at any
    // item count.
    EXPECT_TRUE (q8_prefers_bc_body(1,   1, 2048));
    EXPECT_TRUE (q8_prefers_bc_body(1,   2, 2048));
    EXPECT_FALSE(q8_prefers_bc_body(1,   3, 2048));
    EXPECT_FALSE(q8_prefers_bc_body(1, 128, 2048));
    EXPECT_TRUE (q8_prefers_bc_body(1, 128, 4096));
    EXPECT_TRUE (q8_prefers_bc_body(1, 128, 14336));
    EXPECT_FALSE(q8_prefers_bc_body(1, 128, 4095));  // k boundary is exactly 4096
}

TEST(q8_gate, decode_only) {
    // Above one column the >= 4-column tok4 tile owns prefill; the gate must
    // never fire there (not even for a short item count or a long k).
    for (uint32_t n_tok : {2u, 3u, 4u, 512u}) {
        EXPECT_FALSE(q8_prefers_bc_body(n_tok, 2, 14336));
        EXPECT_FALSE(q8_prefers_bc_body(n_tok, 8, 14336));
    }
}

TEST(q8_gate, composes_with_the_name_seam) {
    // A gate-selected seam reaches the `_bc` name on the decode path ...
    const char * seam = q8_prefers_bc_body(1, 2, 2048) ? Q8_KERNEL_BC : nullptr;
    expect_choice(nullptr, false, seam, Q8_KERNEL_BC, false);
    // ... and at prefill the gate cannot produce a name, so a non-tile name is
    // still refused by the h157 guard.
    expect_choice(nullptr, true, Q8_KERNEL_BC, Q8_KERNEL_TILE, true);
}

TEST(q8_gate, explicit_seam_outranks_the_gate) {
    // The dispatch consults the gate only when GGML_GAUDI_Q8_KERNEL is unset;
    // these are the two arms of the h158 e2e A/B.
    expect_choice(nullptr, false, Q8_KERNEL_LANES, Q8_KERNEL_LANES, false);  // control
    expect_choice(nullptr, false, Q8_KERNEL_BC,    Q8_KERNEL_BC,    false);  // diet
}

TEST(q8_gate, seam_presence_is_empty_aware) {
    // docker-compose always assigns the knob (${VAR:-}), so an unset seam
    // arrives as "" inside the container. h158's first wiring checked only
    // nullptr and the trace measured 0 `_bc` launches; the dispatch must use
    // this predicate.
    EXPECT_FALSE(ggml::gaudi::q8_seam_set(nullptr));
    EXPECT_FALSE(ggml::gaudi::q8_seam_set(""));
    EXPECT_TRUE (ggml::gaudi::q8_seam_set(Q8_KERNEL_BC));
}
