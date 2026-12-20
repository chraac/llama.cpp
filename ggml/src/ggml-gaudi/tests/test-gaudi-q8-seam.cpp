// tests/test-gaudi-q8-seam.cpp — host-side pin for the q8_0 GEMV kernel-name
// seam (h157 item 1; decode default flipped at h1273).
//
// The bug this guards: the named seam (`GGML_GAUDI_Q8_KERNEL`) used to outrank
// the >= 4-column tok4 tile, so any named body silently replaced the prefill
// tile and an A/B measured two variables at once. h155's pp rows were untiled-
// vs-tiled by accident.
//
// The rule under test (pure, no env, no card):
//   split-K in use        -> its own kernel; the seam is not consulted
//   n_tok < 4 (decode)    -> unset/empty selects the reader-only C body
//                            `ggml_gemv_q8_0_lanes_c` (h1273: 1B Q8_0 tg64
//                            +3.32 % / +3.36 % in both orders, text identical,
//                            battery 1237/1237); any named body is launched
//                            as given (`_lanes` and `_bc` stay opt-outs)
//   n_tok >= 4 (prefill)  -> only a tile variant (a name containing "_tok")
//                            may override the shipped tok4 tile; any other
//                            name is refused and falls back to the tile.
//
// h158's decode shape gate (`q8_prefers_bc_body`) was removed with the h1273
// flip: the decode default no longer depends on shape, so the helper and its
// dead test cases are gone.

#include "gaudi-q6-kernel-name.h"
#include "gaudi-q8-kernel-name.h"

#include <gtest/gtest.h>

#include <cstring>

namespace {

using ggml::gaudi::Q8_KERNEL_BC;
using ggml::gaudi::Q8_KERNEL_C;
using ggml::gaudi::Q8_KERNEL_LANES;
using ggml::gaudi::Q8_KERNEL_TILE;
using ggml::gaudi::q8_gemv_kernel_name;

constexpr const char * SEAM_TOK4_BC = "ggml_gemv_q8_0_lanes_tok4_bc";  // h156 body
constexpr const char * SEAM_TOK2    = "ggml_gemv_q8_0_lanes_tok2_uj4"; // another tile variant
constexpr const char * SEAM_BC      = "ggml_gemv_q8_0_lanes_bc";       // h155 diet, non-tile
constexpr const char * SEAM_LANES   = "ggml_gemv_q8_0_lanes";          // non-tile
constexpr const char * SEAM_C       = "ggml_gemv_q8_0_lanes_c";        // h1264 reader-only C form
constexpr const char * SEAM_OTHER   = "ggml_gemv_q8_0_lanes_splitk4";  // arbitrary named body
constexpr const char * SPLITK_NAME  = "ggml_gemv_q8_0_lanes_splitk4";

void expect_choice(const char * splitk_name, bool tile, const char * seam,
                   const char * want_name, bool want_refused) {
    const auto c = q8_gemv_kernel_name(splitk_name, tile, seam);
    EXPECT_STREQ(want_name, c.name);
    EXPECT_EQ(want_refused, c.refused) << "name=" << c.name;
}

}  // namespace

// n_tok < 4 (decode), seam unset/empty: the shipped default is the C body
// (h1273 flip). Empty env is unset (docker-compose forwards `${VAR:-}`).
TEST(q8_seam, decode_default_is_the_c_body) {
    expect_choice(nullptr, false, nullptr, Q8_KERNEL_C, false);
    expect_choice(nullptr, false, "",      Q8_KERNEL_C, false);
    EXPECT_STREQ("ggml_gemv_q8_0_lanes_c", Q8_KERNEL_C);
}

// n_tok < 4 (decode): any explicit non-empty name is launched as given --
// the legacy `_lanes` and `_bc` bodies remain loadable opt-out / A/B arms.
TEST(q8_seam, decode_named_body_is_kept) {
    expect_choice(nullptr, false, SEAM_LANES,   SEAM_LANES,   false);
    expect_choice(nullptr, false, SEAM_BC,      SEAM_BC,      false);
    expect_choice(nullptr, false, SEAM_C,       SEAM_C,       false);
    expect_choice(nullptr, false, SEAM_TOK4_BC, SEAM_TOK4_BC, false);
    expect_choice(nullptr, false, SEAM_OTHER,   SEAM_OTHER,   false);
}

// PLANTED DEFECT: the pre-h1273 decode default was `ggml_gemv_q8_0_lanes`
// (or the h158 shape gate's `_bc`). The shipped selector must NOT return it
// when the seam is unset/empty -- this case bites if the flip is reverted.
TEST(q8_seam, planted_legacy_decode_default_fails) {
    auto legacy = [](const char * seam) { return seam != nullptr && seam[0] != '\0' ? seam : Q8_KERNEL_LANES; };
    EXPECT_STREQ(SEAM_LANES, legacy(nullptr));
    EXPECT_STRNE(q8_gemv_kernel_name(nullptr, false, nullptr).name, legacy(nullptr));
    EXPECT_STRNE(q8_gemv_kernel_name(nullptr, false, "").name, legacy(""));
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
// shipped tile runs. `_c` (the decode default) is a non-tile name too.
TEST(q8_seam, prefill_refuses_non_tile_seams) {
    expect_choice(nullptr, true, SEAM_BC,    Q8_KERNEL_TILE, true);
    expect_choice(nullptr, true, SEAM_LANES, Q8_KERNEL_TILE, true);
    expect_choice(nullptr, true, SEAM_C,     Q8_KERNEL_TILE, true);
}

// Split-K in use: its own kernel wins at every n_tok and the seam is ignored.
TEST(q8_seam, splitk_route_ignores_the_seam) {
    for (bool tile : { false, true }) {
        expect_choice(SPLITK_NAME, tile, nullptr,       SPLITK_NAME, false);
        expect_choice(SPLITK_NAME, tile, "",            SPLITK_NAME, false);
        expect_choice(SPLITK_NAME, tile, SEAM_BC,       SPLITK_NAME, false);
        expect_choice(SPLITK_NAME, tile, SEAM_LANES,    SPLITK_NAME, false);
        expect_choice(SPLITK_NAME, tile, SEAM_TOK4_BC,  SPLITK_NAME, false);
    }
}

// The guard is a name property, not a position: the h155 untiled control is
// refused exactly because it lacks "_tok".
TEST(q8_seam, tile_rule_is_the_tok_substring) {
    EXPECT_NE(nullptr, std::strstr(SEAM_TOK4_BC, "_tok"));
    EXPECT_EQ(nullptr, std::strstr(SEAM_BC, "_tok"));
    EXPECT_EQ(nullptr, std::strstr(SEAM_LANES, "_tok"));
    EXPECT_EQ(nullptr, std::strstr(SEAM_C, "_tok"));
}

TEST(q8_seam, seam_presence_is_empty_aware) {
    // docker-compose always assigns the knob (${VAR:-}), so an unset seam
    // arrives as "" inside the container. h158's first wiring checked only
    // nullptr and the trace measured 0 `_bc` launches; the dispatch must use
    // this predicate.
    EXPECT_FALSE(ggml::gaudi::q8_seam_set(nullptr));
    EXPECT_FALSE(ggml::gaudi::q8_seam_set(""));
    EXPECT_TRUE (ggml::gaudi::q8_seam_set(Q8_KERNEL_C));
    EXPECT_TRUE (ggml::gaudi::q8_seam_set(Q8_KERNEL_BC));
}

// ---------------------------------------------------------------------------
// h1274 item 0 / h1304 Part C: the q6_K decode-only seam and its parts hint.
//
// The defect: GGML_GAUDI_Q6K_KERNEL used to outrank the shipped per-column
// chain at EVERY n_tok, so a named body replaced the >= 2-column prefill tiles
// (h1263's pp512 regressed ~1.0-1.5 %). The rule: the named body applies at
// n_tok == 1 only; every n_tok >= 2 launch is exactly the seam-off body.
// ---------------------------------------------------------------------------

using ggml::gaudi::Q6_KERNEL_LANES;
using ggml::gaudi::Q6_KERNEL_TOK2;
using ggml::gaudi::Q6_KERNEL_TOK4;
using ggml::gaudi::q6_decode_parts_apply;
using ggml::gaudi::q6_gemv_kernel_name;
using ggml::gaudi::q6_seam_set;
using ggml::gaudi::q6_shipped_body;

namespace {
constexpr const char * SEAM_Q6_C = "ggml_gemv_q6_k_lanes_c";  // h1254 reader-only body
}  // namespace

// (a) seam off: decode and prefill bodies are the shipped chain, unchanged.
TEST(q6_seam, seam_off_is_the_shipped_chain) {
    for (uint32_t n_tok : {1u, 2u, 3u, 4u, 8u, 512u}) {
        EXPECT_STREQ(q6_shipped_body(n_tok), q6_gemv_kernel_name(n_tok, nullptr));
        EXPECT_STREQ(q6_shipped_body(n_tok), q6_gemv_kernel_name(n_tok, ""));  // empty env = unset
    }
    EXPECT_STREQ(Q6_KERNEL_LANES, q6_gemv_kernel_name(1, nullptr));
    EXPECT_STREQ(Q6_KERNEL_TOK2,  q6_gemv_kernel_name(2, nullptr));
    EXPECT_STREQ(Q6_KERNEL_TOK2,  q6_gemv_kernel_name(3, nullptr));
    EXPECT_STREQ(Q6_KERNEL_TOK4,  q6_gemv_kernel_name(4, nullptr));
    EXPECT_STREQ(Q6_KERNEL_TOK4,  q6_gemv_kernel_name(512, nullptr));
    EXPECT_FALSE(q6_seam_set(nullptr));
    EXPECT_FALSE(q6_seam_set(""));
    EXPECT_TRUE (q6_seam_set(SEAM_Q6_C));
}

// (b) seam on: the named body at n_tok == 1 only; every n_tok >= 2 is exactly
// the seam-off body (prefill byte-identical to the seam-off path).
TEST(q6_seam, seam_on_is_decode_only) {
    EXPECT_STREQ(SEAM_Q6_C, q6_gemv_kernel_name(1, SEAM_Q6_C));
    for (uint32_t n_tok : {2u, 3u, 4u, 8u, 512u}) {
        EXPECT_STREQ(q6_shipped_body(n_tok), q6_gemv_kernel_name(n_tok, SEAM_Q6_C));
        // the seam-on prefill name is identical to the seam-off prefill name
        EXPECT_STREQ(q6_gemv_kernel_name(n_tok, nullptr), q6_gemv_kernel_name(n_tok, SEAM_Q6_C));
    }
    EXPECT_STREQ(Q6_KERNEL_TOK2, q6_gemv_kernel_name(2, SEAM_Q6_C));
    EXPECT_STREQ(Q6_KERNEL_TOK4, q6_gemv_kernel_name(4, SEAM_Q6_C));
}

// (iv) the plant: the OLD unguarded selector (the seam wins at every n_tok)
// leaks the named body into prefill. It must not match the real rule -- proof
// the assertions above bite. It does agree at the decode column.
TEST(q6_seam, planted_unguarded_selector_fails) {
    auto planted = [](uint32_t n_tok, const char * seam) {
        return (seam != nullptr && seam[0] != '\0') ? seam : q6_shipped_body(n_tok);
    };
    EXPECT_STREQ(SEAM_Q6_C, planted(2, SEAM_Q6_C));                            // the leak
    EXPECT_STRNE(q6_gemv_kernel_name(2, SEAM_Q6_C), planted(2, SEAM_Q6_C));    // the rule rejects it
    EXPECT_STREQ(q6_gemv_kernel_name(1, SEAM_Q6_C), planted(1, SEAM_Q6_C));    // agree at decode
}

// (c) the parts hint: unset (0) leaves the count alone at both token counts;
// an explicit value applies only at n_tok == 1.
TEST(q6_parts, hint_is_decode_only) {
    EXPECT_EQ(0u,  q6_decode_parts_apply(1, 0));    // unset: decode untouched
    EXPECT_EQ(0u,  q6_decode_parts_apply(2, 0));    // unset: prefill untouched
    EXPECT_EQ(0u,  q6_decode_parts_apply(512, 0));
    EXPECT_EQ(24u, q6_decode_parts_apply(1, 24));   // explicit: decode takes it
    EXPECT_EQ(0u,  q6_decode_parts_apply(2, 24));   // ... and prefill never does
    EXPECT_EQ(0u,  q6_decode_parts_apply(512, 24));
    EXPECT_EQ(8u,  q6_decode_parts_apply(1, 8));
}
