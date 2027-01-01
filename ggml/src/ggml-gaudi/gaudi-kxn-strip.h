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

// gaudi-kxn-strip.h — h1392: the Q4_0 multi-token KxN on-the-fly strip route
// (GGML_GAUDI_Q4_KXN, default AUTO: strips at n_tok >= kKxnAutoMinTok). The
// knob is three-state:
//   auto_ — unset, empty or exactly "auto": the strip claim is tried only when
//           n_tok >= kKxnAutoMinTok (128; h1397e measured the crossing at
//           256 — n=256 790.4 vs 1184.8 and 569.1 vs 649.2 us — and h1457
//           moved the auto floor down to 128 after a 27B sweep found the
//           strip route faster at 128..224 tokens); below it the claim
//           refuses before any side effect and the op falls through to the
//           copy / TPC path unchanged.
//   off   — exactly "0": the strip claim is never tried.
//   force — any other non-empty value (e.g. "1", "on"): the strip claim is
//           tried for every n_tok > 1 (the same-binary A/B control override).
// GGML_GAUDI_Q4_KXN_STRIP_ROWS overrides the strip width (ops_knobs, read
// once): 0 / unset / "auto" / "full" is one strip over all n rows (the h1397
// default: the single strip dominates 4096-row strips at every n_tok and
// skips the serial pass overhead); a non-zero multiple of 512 splits at that
// width (4096 restores the legacy 5-strip 27B decomposition); the literal
// "half" is the two-equal-strip sentinel kKxnStripRowsHalf: two strips of
// n/2 rows run as ONE K=2 cumulative-SOB ping-pong pass (h1400; eligible only
// when n % 1024 == 0, i.e. n/2 is a 512-row plane base — otherwise the
// decomposition refuses as strips_invalid and the op falls through unchanged).
// Only the "half" value takes the K=2 pair path; decimal widths keep the
// serial K=1 strip-per-pass loop.
// Header-only, pure, no environment reads, so the host tests exercise the exact
// strip decomposition and the exact guard order the dispatch seam
// (mme_mul_mat_kxn_claim in gaudi-ops.cpp) runs before any side effect.
//
// h1472: the Q8_0 sibling (GGML_GAUDI_Q8_KXN) reads the Q8_0 natural plane
// (the decode GEMV's w_q / w_d, one byte per weight) through the same strip
// decomposition and the same serial chain, with the user's floor: AUTO engages
// when n_tok >= 8 (kKxnQ8AutoMinTok = 8), or from n_tok >= 4
// (kKxnQ8SmallNMinTok) on the small-N window kxn_q8_small_n_ok (nrb < 32,
// k >= 4096); exact "0" is off; any other
// non-empty value forces every n_tok > 1. It adds the kernel's own
// row0 % 256 == 0 requirement (already implied by the 512-row strip base) and
// its own volumes: n_pad = ceil(n/256)*256 (the natural plane's 256-row
// padding), q_bytes = n_pad * k, d_bytes = n_pad * (k/32) * 2.
//
// The route dequantizes the weight N output rows per strip into a scratch f16
// plane in the MME `ab` B sense ({rows, K}, dim0 = rows fastest) and runs one
// serial K=1 strip pass per strip (dequant -> MME -> strip store -> flush):
//   full width (strip_rows == 0) : one strip { row0 = 0, rows = n }
//   strip_width W (multiple of 512): row0 = i * W, rows = min(W, n - row0)
//   half sentinel: two strips { 0, n/2 } and { n/2, n/2 } (n % 1024 == 0)
// Every strip must satisfy rows % 128 == 0 (the dequant body's 128-row vector
// store) and row0 % 512 == 0 (the blk128 plane's 512-row item base), so n must
// be a 128-row multiple (the single full-M strip is valid on that condition
// alone; a split tail n % W is then a 128-row multiple as well). A 27B shape
// (n = 17408) is one 17408-row strip by default, or 4 x 4096 + 1024 at W = 4096.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ggml::gaudi {

inline constexpr uint32_t kKxnAutoMinTok         = 128u;   // AUTO engages the Q4 strip route from this n_tok
// h1472: the Q8_0 strip route's AUTO floor: engage when n_tok >= 8 (h1476
// moved the floor from 257 to 32 after the 27B Q8 sweep found the strip route
// faster from 32 tokens on; h1491 floor 8 candidate moves it to 8; below 8 it
// stays on the TPC/copy path).
inline constexpr uint32_t kKxnQ8AutoMinTok       = 8u;
// h1492 small-N window: shapes whose 256-row-padded n has fewer than 32 row
// blocks (n_pad / 256 < 32, i.e. n <= 7936) with k >= 4096 use the split-K4
// TPC Q8 path for n_tok > 1, so the strip route wins there at both n_tok = 3
// and 4 (measured +10.7 % to +26.5 % on n = 5120 / 6144); the window opens
// conservatively at n_tok = 4. Large-N shapes (e.g. 17408 x 5120, nrb = 68)
// use the fast single-kernel ggml_gemv_q8_0_lanes_c and lose at n_tok = 3
// (-42.6 %) and 4 (-16.8 %); they keep the floor of 8 and only win from
// n_tok = 5 on.
inline constexpr uint32_t kKxnQ8SmallNMinTok     = 4u;
// The legacy fixed split width (the h1392-h1396 5-strip 27B decomposition);
// GGML_GAUDI_Q4_KXN_STRIP_ROWS=4096 selects it. The default is 0 = one
// full-M strip (kxn_strip_decompose's strip_rows == 0).
inline constexpr uint32_t kKxnStripRows          = 4096u;
// h1400: GGML_GAUDI_Q4_KXN_STRIP_ROWS="half" sentinel: two equal n/2-row
// strips run as one K=2 cumulative-SOB ping-pong pass in mme_mul_mat_kxn_claim.
inline constexpr uint32_t kKxnStripRowsHalf      = 0xFFFFFFFFu;
inline constexpr uint32_t kKxnStripDequantParts  = 24u;  // the dequant body fills all 24 TPCs
inline constexpr uint32_t kKxnStripScratchASlot  = 20u;  // A f32->f16, {K, n_tok}
inline constexpr uint32_t kKxnStripScratchBSlot  = 21u;  // strip 0's f16 B, {rows, K}
inline constexpr uint32_t kKxnStripScratchCSlot  = 22u;  // strip 0's fp16 C, {rows, n_tok}
inline constexpr uint32_t kKxnStripScratchB1Slot = 23u;  // h1400: half-pair strip 1's f16 B
inline constexpr uint32_t kKxnStripScratchC1Slot = 24u;  // h1400: half-pair strip 1's fp16 C
// The K=2 cumulative pair's two QMAN CB-pair offsets inside the fixed 4 KiB
// slot-3 allocation (record 0 at the default 0x820, record 1 at 0x100).
inline constexpr uint32_t kKxnStripPairRec0CbOffset = 0x820u;
inline constexpr uint32_t kKxnStripPairRec1CbOffset = 0x100u;

// h1392: the GGML_GAUDI_Q4_KXN three-state mode (see the header comment).
enum class kxn_mode : uint8_t { off, auto_, force };

inline const char * kxn_mode_name(kxn_mode m) {
    switch (m) {
        case kxn_mode::off:
            return "off";
        case kxn_mode::auto_:
            return "auto";
        case kxn_mode::force:
            return "force";
    }
    return "unknown";
}

struct kxn_strip {
    uint32_t row0 = 0;
    uint32_t rows = 0;
};

// Decompose n output rows into strips of width `strip_rows` plus a tail of
// n % strip_rows when nonzero. strip_rows == 0 means NO split: one strip
// {0, n}. strip_rows == kKxnStripRowsHalf means TWO equal strips of n/2 rows
// ({0, n/2} and {n/2, n/2}); it is valid only when n % 1024 == 0 (so both the
// 512-row plane base row0 and the 128-row strip multiple hold). Otherwise a
// non-zero strip_rows must be a multiple of 512. Refused (returns false and
// leaves `out` empty) unless n > 0, n % 128 == 0, and every strip's rows % 128
// == 0 and row0 % 512 == 0.
inline bool kxn_strip_decompose(uint32_t n, uint32_t strip_rows, std::vector<kxn_strip> & out) {
    out.clear();
    if (n == 0 || (n % 128u) != 0) {
        return false;
    }
    if (strip_rows == 0) {
        out.push_back({ 0u, n });
        return true;
    }
    if (strip_rows == kKxnStripRowsHalf) {
        if ((n % 1024u) != 0) {
            return false;
        }
        const uint32_t half = n / 2u;
        out.push_back({ 0u, half });
        out.push_back({ half, half });
        return true;
    }
    if ((strip_rows % 512u) != 0) {
        return false;
    }
    uint32_t row0 = 0;
    while (row0 < n) {
        const uint32_t rem  = n - row0;
        const uint32_t rows = rem > strip_rows ? strip_rows : rem;
        if ((rows % 128u) != 0 || (row0 % 512u) != 0) {
            out.clear();
            return false;
        }
        out.push_back({ row0, rows });
        row0 += rows;
    }
    return !out.empty();
}

// h1472: the Q8_0 natural-plane volumes (one byte per weight, 256-row pad).
inline constexpr uint32_t kxn_q8_n_pad(uint32_t n) {
    return (uint32_t) (((uint64_t) n + 255ull) / 256ull * 256ull);
}
// h1492 small-N AUTO window: n_pad / 256 is the row-block count `nrb`; shapes
// with nrb < 32 (n <= 7936) and k >= 4096 may engage the strip route from
// kKxnQ8SmallNMinTok = 4 tokens (the split-K4 TPC Q8 path they replace is slow
// at small n_tok). Larger shapes keep the kKxnQ8AutoMinTok = 8 floor.
inline constexpr bool kxn_q8_small_n_ok(uint32_t n_rows, uint32_t k) {
    return k >= 4096u && (kxn_q8_n_pad(n_rows) / 256u) < 32u;
}
inline constexpr bool kxn_q8_auto_floor_ok(uint32_t n_rows, uint32_t k, uint32_t n_tok) {
    if (n_tok >= kKxnQ8AutoMinTok) {
        return true;
    }
    return n_tok >= kKxnQ8SmallNMinTok && kxn_q8_small_n_ok(n_rows, k);
}
inline constexpr uint64_t kxn_q8_q_bytes(uint32_t n, uint32_t k) {
    return (uint64_t) kxn_q8_n_pad(n) * (uint64_t) k;
}
inline constexpr uint64_t kxn_q8_d_bytes(uint32_t n, uint32_t k) {
    return (uint64_t) kxn_q8_n_pad(n) * (uint64_t) (k / 32u) * 2ull;
}
// The kernel's own strip contract on top of kxn_strip_decompose: every strip
// base must be a 256-row boundary (the q window byte shift is row0 bytes).
inline bool kxn_q8_strips_valid(const std::vector<kxn_strip> & strips) {
    if (strips.empty()) {
        return false;
    }
    for (const kxn_strip & s : strips) {
        if (s.rows == 0 || (s.rows % 128u) != 0 || (s.row0 % 256u) != 0 || (s.row0 % 512u) != 0) {
            return false;
        }
    }
    return true;
}

// The refusal names, in the exact order the guards are checked.
enum class kxn_refusal : uint8_t {
    ok = 0,
    knob_off,
    n_tok_below_auto,
    n_tok_le_1,
    weight_type,
    bf16_seam,
    dst_type,
    not_real_device,
    bad_shape,
    x_type,
    weight_not_contiguous,
    weight_not_device,
    tpc_ineligible,
    strips_invalid,
    layout_overflow,
    not_one_activation,
    strip_not_one_activation,
    weight_not_worth_it,
    mme_mul_mat_off,
    mme_in_pass_off,
    mme_in_pass_not_ready,
    mme_not_fenced,
    no_blk128_planes,
};

inline const char * kxn_refusal_name(kxn_refusal r) {
    switch (r) {
        case kxn_refusal::ok:
            return "ok";
        case kxn_refusal::knob_off:
            return "knob off";
        case kxn_refusal::n_tok_below_auto: {
            static const std::string s =
                "n_tok below the auto threshold (" + std::to_string(kKxnAutoMinTok) + ")";
            return s.c_str();
        }
        case kxn_refusal::n_tok_le_1:
            return "n_tok <= 1";
        case kxn_refusal::weight_type:
            return "weight is not Q4_0";
        case kxn_refusal::bf16_seam:
            return "bf16 seam (the strip is fp16)";
        case kxn_refusal::dst_type:
            return "dst is not contiguous f32";
        case kxn_refusal::not_real_device:
            return "not a real device";
        case kxn_refusal::bad_shape:
            return "bad fd/shape";
        case kxn_refusal::x_type:
            return "activation is not contiguous f32";
        case kxn_refusal::weight_not_contiguous:
            return "weight is not contiguous";
        case kxn_refusal::weight_not_device:
            return "weight is not on a device buffer";
        case kxn_refusal::tpc_ineligible:
            return "shape is not blk128-dequant eligible";
        case kxn_refusal::strips_invalid:
            return "strip decomposition invalid";
        case kxn_refusal::layout_overflow:
            return "blk128 plane layout overflows 32-bit dims";
        case kxn_refusal::not_one_activation:
            return "shape is not one MME activation";
        case kxn_refusal::strip_not_one_activation:
            return "a strip shape is not one MME activation";
        case kxn_refusal::weight_not_worth_it:
            return "weight below the MME worth-it gate";
        case kxn_refusal::mme_mul_mat_off:
            return "MME MUL_MAT knob off";
        case kxn_refusal::mme_in_pass_off:
            return "MME IN_PASS knob off";
        case kxn_refusal::mme_in_pass_not_ready:
            return "in-pass MME mode not ready";
        case kxn_refusal::mme_not_fenced:
            return "MME CBs are unfenced";
        case kxn_refusal::no_blk128_planes:
            return "blk128 q/d planes are not materialised";
    }
    return "unknown";
}

// Every guard input is a pure read taken by the dispatch seam BEFORE its first
// side effect (no scratch_slot, no flush_pass, no cast, no submit).
struct kxn_guard_inputs {
    uint32_t n             = 0;      // weight output rows
    uint32_t k             = 0;      // contraction dim
    uint32_t n_tok         = 0;      // activation tokens
    kxn_mode mode          = kxn_mode::off;  // GGML_GAUDI_Q4_KXN (ops_knobs, read once)
    bool     weight_q4_0   = true;
    bool     seam_fp16     = true;
    bool     dst_f32_contig = true;
    bool     real_device   = true;
    bool     fd_and_shape  = true;
    bool     x_f32_contig  = true;
    bool     w_contig      = true;
    bool     w_device_buffer = true;
    bool     tpc_eligible  = true;
    bool     strips_valid  = true;
    bool     one_activation = true;
    bool     strip_plans_ok = true;
    bool     worth_it      = true;
    bool     mme_mul_mat   = true;
    bool     mme_in_pass   = true;
    bool     in_pass_ready = true;
    bool     buffers_fenced = true;
    bool     blk128_planes = true;
};

inline kxn_refusal kxn_claim_guards(const kxn_guard_inputs & g) {
    if (g.mode == kxn_mode::off) {
        return kxn_refusal::knob_off;
    }
    if (g.mode == kxn_mode::auto_ && g.n_tok < kKxnAutoMinTok) {
        return kxn_refusal::n_tok_below_auto;
    }
    if (g.n_tok <= 1u) {
        return kxn_refusal::n_tok_le_1;
    }
    if (!g.weight_q4_0) {
        return kxn_refusal::weight_type;
    }
    if (!g.seam_fp16) {
        return kxn_refusal::bf16_seam;
    }
    if (!g.dst_f32_contig) {
        return kxn_refusal::dst_type;
    }
    if (!g.real_device) {
        return kxn_refusal::not_real_device;
    }
    if (!g.fd_and_shape) {
        return kxn_refusal::bad_shape;
    }
    if (!g.x_f32_contig) {
        return kxn_refusal::x_type;
    }
    if (!g.w_contig) {
        return kxn_refusal::weight_not_contiguous;
    }
    if (!g.w_device_buffer) {
        return kxn_refusal::weight_not_device;
    }
    if (!g.tpc_eligible) {
        return kxn_refusal::tpc_ineligible;
    }
    if (!g.strips_valid) {
        return kxn_refusal::strips_invalid;
    }
    if (g.n == 0 || g.k == 0 || (g.k % 32u) != 0) {
        return kxn_refusal::layout_overflow;
    }
    {
        const uint64_t n_pad   = ((uint64_t) g.n + 511u) / 512u * 512u;
        const uint64_t q_bytes = (n_pad / 512u) * (uint64_t) (g.k / 32u) * 8192u;
        if (q_bytes == 0 || q_bytes > 0xFFFFFFFFull) {
            return kxn_refusal::layout_overflow;
        }
    }
    if (!g.one_activation) {
        return kxn_refusal::not_one_activation;
    }
    if (!g.strip_plans_ok) {
        return kxn_refusal::strip_not_one_activation;
    }
    if (!g.worth_it) {
        return kxn_refusal::weight_not_worth_it;
    }
    if (!g.mme_mul_mat) {
        return kxn_refusal::mme_mul_mat_off;
    }
    if (!g.mme_in_pass) {
        return kxn_refusal::mme_in_pass_off;
    }
    if (!g.in_pass_ready) {
        return kxn_refusal::mme_in_pass_not_ready;
    }
    if (!g.buffers_fenced) {
        return kxn_refusal::mme_not_fenced;
    }
    if (!g.blk128_planes) {
        return kxn_refusal::no_blk128_planes;
    }
    return kxn_refusal::ok;
}

// h1472: the Q8_0 strip sibling's guard set. Same order and spirit as the Q4
// guards above, with the Q8 floor (n_tok >= 8 in AUTO), the Q8 weight type
// and the Q8 natural-plane volumes (one byte per weight, 256-row n_pad).
enum class kxn_q8_refusal : uint8_t {
    ok = 0,
    knob_off,
    n_tok_below_auto,
    n_tok_le_1,
    weight_type,
    bf16_seam,
    dst_type,
    not_real_device,
    bad_shape,
    x_type,
    weight_not_contiguous,
    weight_not_device,
    tpc_ineligible,
    strips_invalid,
    layout_overflow,
    not_one_activation,
    strip_not_one_activation,
    weight_not_worth_it,
    mme_mul_mat_off,
    mme_in_pass_off,
    mme_in_pass_not_ready,
    mme_not_fenced,
    no_q8_plane,
};

inline const char * kxn_q8_refusal_name(kxn_q8_refusal r) {
    switch (r) {
        case kxn_q8_refusal::ok:
            return "ok";
        case kxn_q8_refusal::knob_off:
            return "knob off";
        case kxn_q8_refusal::n_tok_below_auto:
            return "n_tok below the Q8 auto floor (< 8)";
        case kxn_q8_refusal::n_tok_le_1:
            return "n_tok <= 1";
        case kxn_q8_refusal::weight_type:
            return "weight is not Q8_0";
        case kxn_q8_refusal::bf16_seam:
            return "bf16 seam (the strip is fp16)";
        case kxn_q8_refusal::dst_type:
            return "dst is not contiguous f32";
        case kxn_q8_refusal::not_real_device:
            return "not a real device";
        case kxn_q8_refusal::bad_shape:
            return "bad fd/shape";
        case kxn_q8_refusal::x_type:
            return "activation is not contiguous f32";
        case kxn_q8_refusal::weight_not_contiguous:
            return "weight is not contiguous";
        case kxn_q8_refusal::weight_not_device:
            return "weight is not on a device buffer";
        case kxn_q8_refusal::tpc_ineligible:
            return "shape is not dequant-eligible";
        case kxn_q8_refusal::strips_invalid:
            return "strip decomposition invalid";
        case kxn_q8_refusal::layout_overflow:
            return "Q8 natural plane layout overflows 32-bit dims";
        case kxn_q8_refusal::not_one_activation:
            return "shape is not one MME activation";
        case kxn_q8_refusal::strip_not_one_activation:
            return "a strip shape is not one MME activation";
        case kxn_q8_refusal::weight_not_worth_it:
            return "weight below the MME worth-it gate";
        case kxn_q8_refusal::mme_mul_mat_off:
            return "MME MUL_MAT knob off";
        case kxn_q8_refusal::mme_in_pass_off:
            return "MME IN_PASS knob off";
        case kxn_q8_refusal::mme_in_pass_not_ready:
            return "in-pass MME mode not ready";
        case kxn_q8_refusal::mme_not_fenced:
            return "MME CBs are unfenced";
        case kxn_q8_refusal::no_q8_plane:
            return "Q8 natural plane is not available";
    }
    return "unknown";
}

struct kxn_q8_guard_inputs {
    uint32_t n              = 0;
    uint32_t k              = 0;
    uint32_t n_tok          = 0;
    kxn_mode mode           = kxn_mode::off;  // GGML_GAUDI_Q8_KXN (ops_knobs, read once)
    bool     weight_q8_0    = true;
    bool     seam_fp16      = true;
    bool     dst_f32_contig = true;
    bool     real_device    = true;
    bool     fd_and_shape   = true;
    bool     x_f32_contig   = true;
    bool     w_contig       = true;
    bool     w_device_buffer = true;
    bool     tpc_eligible   = true;
    bool     strips_valid   = true;
    bool     one_activation = true;
    bool     strip_plans_ok = true;
    bool     worth_it       = true;
    bool     mme_mul_mat    = true;
    bool     mme_in_pass    = true;
    bool     in_pass_ready  = true;
    bool     buffers_fenced = true;
    bool     plane_ok       = true;
};

inline kxn_q8_refusal kxn_q8_claim_guards(const kxn_q8_guard_inputs & g) {
    if (g.mode == kxn_mode::off) {
        return kxn_q8_refusal::knob_off;
    }
    if (g.mode == kxn_mode::auto_ && !kxn_q8_auto_floor_ok(g.n, g.k, g.n_tok)) {
        return kxn_q8_refusal::n_tok_below_auto;
    }
    if (g.n_tok <= 1u) {
        return kxn_q8_refusal::n_tok_le_1;
    }
    if (!g.weight_q8_0) {
        return kxn_q8_refusal::weight_type;
    }
    if (!g.seam_fp16) {
        return kxn_q8_refusal::bf16_seam;
    }
    if (!g.dst_f32_contig) {
        return kxn_q8_refusal::dst_type;
    }
    if (!g.real_device) {
        return kxn_q8_refusal::not_real_device;
    }
    if (!g.fd_and_shape) {
        return kxn_q8_refusal::bad_shape;
    }
    if (!g.x_f32_contig) {
        return kxn_q8_refusal::x_type;
    }
    if (!g.w_contig) {
        return kxn_q8_refusal::weight_not_contiguous;
    }
    if (!g.w_device_buffer) {
        return kxn_q8_refusal::weight_not_device;
    }
    if (!g.tpc_eligible) {
        return kxn_q8_refusal::tpc_ineligible;
    }
    if (!g.strips_valid) {
        return kxn_q8_refusal::strips_invalid;
    }
    if (g.n == 0 || g.k == 0 || (g.k % 32u) != 0) {
        return kxn_q8_refusal::layout_overflow;
    }
    {
        const uint64_t q_bytes = kxn_q8_q_bytes(g.n, g.k);
        const uint64_t d_bytes = kxn_q8_d_bytes(g.n, g.k);
        // The kernel's int index (k * n_pad + blk) and the descriptor dims[0]
        // both need the q plane inside 31 bits.
        if (q_bytes == 0 || q_bytes > 0x7FFFFFFFull || d_bytes == 0 || d_bytes > 0x7FFFFFFFull) {
            return kxn_q8_refusal::layout_overflow;
        }
    }
    if (!g.one_activation) {
        return kxn_q8_refusal::not_one_activation;
    }
    if (!g.strip_plans_ok) {
        return kxn_q8_refusal::strip_not_one_activation;
    }
    if (!g.worth_it) {
        return kxn_q8_refusal::weight_not_worth_it;
    }
    if (!g.mme_mul_mat) {
        return kxn_q8_refusal::mme_mul_mat_off;
    }
    if (!g.mme_in_pass) {
        return kxn_q8_refusal::mme_in_pass_off;
    }
    if (!g.in_pass_ready) {
        return kxn_q8_refusal::mme_in_pass_not_ready;
    }
    if (!g.buffers_fenced) {
        return kxn_q8_refusal::mme_not_fenced;
    }
    if (!g.plane_ok) {
        return kxn_q8_refusal::no_q8_plane;
    }
    return kxn_q8_refusal::ok;
}

}  // namespace ggml::gaudi
