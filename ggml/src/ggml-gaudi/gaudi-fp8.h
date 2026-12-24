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

// gaudi-fp8.h — h1403: the native FP8 (E4M3) MUL_MAT contract, the
// OCP -> Gaudi2 fp8_143 weight mapping and the host codec shared by the
// production claim, the weight-plane builder and the host/sim gates.
//
// FORMAT. Gaudi2's MME fp8_143 is E4M3 with exponent bias 7 and exponent field
// 15 reserved: 0x78/0xF8 = +/-inf, 0x79..0x7F/0xF9..0xFF = NaN; max finite code
// 0x77 = 240. OCP E4M3 (ggml GGML_TYPE_F8_E4M3) agrees bit-for-bit on e < 15
// and differs only on the 16 e = 15 codes (OCP finite up to 0x7E = 448, 0x7F
// NaN). Rule A (h1401): multiply the row scale by 2 and halve every code
// (encode_fp8_143(decode_ocp(code) * 0.5)); exact exponent decrement for every
// normal (e >= 2), the 16 e = 0/1 boundary codes round to nearest even. A row
// with no e >= 15 code is the identity and keeps its scale (rule A's per-row
// remap is only needed where a finite OCP code would decode as inf/NaN).
//
// CONTRACT (h1403 Item 0). ggml_mul_mat_ext sets src[2] = scale_a (weight
// scale, F32 scalar or [N]) and src[3] = scale_b (input scale, F32 scalar or
// absent). Accepted here (2-D dense [K, N] F8_E4M3 weight, dense F32 [K,
// n_tok] activation, dense F32 dst):
//   scale_a : F32 scalar or dense [N] (N = w->ne[1]); required.
//   scale_b : F32 scalar or null.
//   shape   : fits_one_activation({n_tok, N, K}, fp8_143_c_bf16, true) -- the
//             MME generator decides; no shape is hard-coded.
//   n_tok   : any n_tok >= 1 the generator fits. There is no TPC fp8 GEMV
//             until h1404, so the alternative at one token is the CPU
//             reference (orders of magnitude slower than the h1402-measured
//             55-56 us MME fp8 call on the FFN shapes); the MME's 48 MiB
//             weight-worth gate is therefore NOT applied at n_tok == 1.
//
// ACTIVATION-SCALE RULE (documented for h1405 PPL). With scale_b present the
// activation is quantized with scale = scale_b and the epilogue multiplies it
// back out. With scale_b absent the activation is dynamically quantized per
// tensor with scale = amax / 240 (Gaudi2's fp8_143 range, not 448's). The
// epilogue computes dst = C * ((w_scale * row_mult) * x_scale), where row_mult
// is 2 for a rule-A-remapped weight row and 1 otherwise.
//
// KNOB. GGML_GAUDI_FP8 is parsed ONCE per process in both knob tables
// (backend_knobs for supports_op/features/set_tensor, ops_knobs for the
// claim). Default ON since h1411: unset, empty and exactly "1" are ON; exactly
// "0" is the same-binary opt-out (OFF); anything else is invalid, stays ON and
// warns once per process at parse time. (The h1403 landing default was OFF.)
// GGML_GAUDI_FP8_TPC_PLANE keeps its own strict opt-in parse (knob_parse_opt_in,
// default OFF).
//
// PLANE (h1409). The resident weight plane is ONE image of 1 B/weight (the
// rule-A mapped MME `abt` image, byte-identical to the ggml [K, N]
// K-contiguous weight) plus the f32 row_mult vector. The h1404 TPC decode GEMV
// N-fastest image is a SECOND image of the same size, built only behind the
// strict opt-in knob GGML_GAUDI_FP8_TPC_PLANE (default OFF, parsed once in
// backend_knobs); without it n_tok == 1 runs the h1403 MME fp8 claim. A model
// whose raw+scales F8 weights fit the card therefore needs ~2× raw bytes
// resident (the raw tensor + the 1× plane), not 3×.

#ifndef GAUDI_FP8_H_INCLUDED
#define GAUDI_FP8_H_INCLUDED

#include "gaudi-launch.h"

#include "../ggml-impl.h"  // ggml_get_src_scale, GGML_LOG_WARN

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

struct ggml_tensor;

namespace ggml::gaudi {
namespace fp8 {

// ---------------------------------------------------------------------------
// GGML_GAUDI_FP8 knob parse (shared by backend_knobs and ops_knobs)
// ---------------------------------------------------------------------------
struct knob_parse_result {
    bool ok      = true;
    bool enabled = false;
};

// Strict opt-in parse (default OFF), used by GGML_GAUDI_FP8_TPC_PLANE: unset,
// empty and exactly "0" are OFF; exactly "1" is ON; anything else is invalid
// (!ok), reads as OFF and the caller warns once.
inline knob_parse_result knob_parse_opt_in(const char * v) {
    knob_parse_result r;
    if (v == nullptr || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) {
        r.ok      = true;
        r.enabled = false;
        return r;
    }
    if (v[0] == '1' && v[1] == '\0') {
        r.ok      = true;
        r.enabled = true;
        return r;
    }
    r.ok      = false;
    r.enabled = false;
    return r;
}

// Default-ON tri-state parse (h1411), used by GGML_GAUDI_FP8: unset, empty and
// exactly "1" are ON; exactly "0" is the same-binary opt-out (OFF); anything
// else is invalid (!ok) and stays ON (the knob table warns once per process).
inline knob_parse_result knob_parse(const char * v) {
    knob_parse_result r;
    if (v != nullptr && v[0] == '0' && v[1] == '\0') {
        r.ok      = true;
        r.enabled = false;
        return r;
    }
    if (v == nullptr || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) {
        r.ok      = true;
        r.enabled = true;
        return r;
    }
    r.ok      = false;
    r.enabled = true;
    return r;
}

// One invalid-value warning per process per knob: backend_knobs and ops_knobs
// both parse GGML_GAUDI_FP8, and the default-ON parse keeps an invalid value
// ON, so the warning says so. The resetter is test-only.
inline std::atomic<bool> & knob_warned_state() {
    static std::atomic<bool> warned{false};
    return warned;
}

inline void knob_warn_invalid_once(const char * v) {
    if (!knob_warned_state().exchange(true)) {
        GGML_LOG_WARN("ggml-gaudi: ignoring GGML_GAUDI_FP8=\"%s\" (want \"0\" or \"1\"); native FP8 stays on\n", v);
    }
}

inline void knob_warn_reset_for_test() { knob_warned_state().store(false); }

// ---------------------------------------------------------------------------
// Gaudi2 fp8_143 / OCP E4M3 host codec
// ---------------------------------------------------------------------------
inline uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float bits_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// OCP E4M3 decoder (bias 7, e = 15 finite to 448; 0x7F NaN).
inline float decode_ocp_e4m3(uint8_t code) {
    const int sign = code >> 7;
    const int mag  = code & 0x7F;
    if (mag == 0x7F) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const int e = (mag >> 3) & 0xF;
    const int m = mag & 0x7;
    const float x = e == 0 ? static_cast<float>(m) * (1.0f / 512.0f)
                           : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
    return sign ? -x : x;
}

// Gaudi2 fp8_143 decoder (bias 7, e = 15 reserved: m = 0 inf, m > 0 NaN).
inline float decode_fp8_143(uint8_t code) {
    const int sign = code >> 7;
    const int e    = (code >> 3) & 0xF;
    const int m    = code & 0x7;
    float x;
    if (e == 15) {
        x = m != 0 ? std::numeric_limits<float>::quiet_NaN()
                   : std::numeric_limits<float>::infinity();
    } else if (e == 0) {
        x = std::ldexp(static_cast<float>(m) / 8.0f, 1 - 7);
    } else {
        x = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
    }
    return sign ? -x : x;
}

// Round-to-nearest-even encoder with saturation to +/-0x77 (240); NaN -> 0x7F.
// The exact rule the activation quantizer's convert (SW_RHNE | SW_CLIP_FP)
// implements (pinned by the sim twin): finite ties pick the code with even
// mantissa LSB; the TPC scale multiply normalizes -0 to +0 (the host encoder
// itself keeps the sign bit, so a -0 input is the one documented divergence).
inline uint8_t encode_fp8_143(float x) {
    const uint32_t bits     = f32_bits(x);
    const uint8_t  sign     = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const uint32_t mag_bits = bits & 0x7FFFFFFFu;
    if (mag_bits > 0x7F800000u) {  // NaN
        return 0x7Fu;
    }
    if (mag_bits == 0x7F800000u) {  // +/-inf
        return static_cast<uint8_t>(sign | 0x77u);
    }
    const int e_unbiased = static_cast<int>((mag_bits >> 23) & 0xFFu) - 127;
    if (e_unbiased < -6) {
        // Subnormal range (and zero): value = m * 2^-9, m in 0..8.
        const float a      = bits_f32(mag_bits);
        const float scaled = std::ldexp(a, 9);
        int         q      = static_cast<int>(scaled);
        const float frac   = scaled - static_cast<float>(q);
        if (frac > 0.5f || (frac == 0.5f && (q & 1))) {
            ++q;
        }
        if (q > 8) {
            q = 8;
        }
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
    }
    if (e_unbiased > 7) {  // >= 256: saturate to max finite
        return static_cast<uint8_t>(sign | 0x77u);
    }
    int         e      = e_unbiased + 7;
    const float a      = bits_f32(mag_bits);
    const float scaled = std::ldexp(a, 3 - e_unbiased);
    int         q      = static_cast<int>(scaled);
    const float frac   = scaled - static_cast<float>(q);
    if (frac > 0.5f || (frac == 0.5f && (q & 1))) {
        ++q;
    }
    int m = q - 8;
    if (m == 8) {
        ++e;
        m = 0;
    }
    if (e > 14) {  // rounding carried into the reserved exponent field
        return static_cast<uint8_t>(sign | 0x77u);
    }
    return static_cast<uint8_t>(sign | static_cast<uint8_t>((e << 3) | m));
}

// Rule A byte mapping: encode_fp8_143(decode_ocp(code) * 0.5).
inline const uint8_t * rule_a_table() {
    static const std::array<uint8_t, 256> table = [] {
        std::array<uint8_t, 256> t{};
        for (int i = 0; i < 256; ++i) {
            t[static_cast<size_t>(i)] = encode_fp8_143(decode_ocp_e4m3(static_cast<uint8_t>(i)) * 0.5f);
        }
        return t;
    }();
    return table.data();
}

inline uint8_t map_rule_a(uint8_t c) {
    return rule_a_table()[c];
}

// true iff the OCP code is one of the 16 e = 15 codes that need the row remap.
inline bool ocp_code_needs_remap(uint8_t c) {
    return ((c >> 3) & 0x0Fu) == 0x0Fu;
}

// Row-wise rule A over a dense [n][k] weight image (element (r, j) at r*k + j).
// Rows with no e = 15 code are copied verbatim and keep factor 1; any row that
// carries an e = 15 code is mapped byte-by-byte through rule A and gets
// row_mult = 2.0f. `dst` may alias `src` (the rows are independent). Returns
// the number of remapped rows; `row_mult` receives n floats.
inline uint32_t map_weight_rows(const uint8_t * src, uint32_t n, uint32_t k, uint8_t * dst,
                                float * row_mult) {
    const uint8_t * tbl = rule_a_table();
    uint32_t remapped = 0;
    for (uint32_t r = 0; r < n; ++r) {
        const uint8_t * in  = src + static_cast<size_t>(r) * k;
        uint8_t *       out = dst + static_cast<size_t>(r) * k;
        bool            need = false;
        for (uint32_t j = 0; j < k; ++j) {
            if (ocp_code_needs_remap(in[j])) {
                need = true;
                break;
            }
        }
        if (!need) {
            if (out != in) {
                std::memcpy(out, in, k);
            }
            row_mult[r] = 1.0f;
        } else {
            for (uint32_t j = 0; j < k; ++j) {
                out[j] = tbl[in[j]];
            }
            row_mult[r] = 2.0f;
            ++remapped;
        }
    }
    return remapped;
}

// ---------------------------------------------------------------------------
// Contract predicate (shared by supports_op and the claim)
// ---------------------------------------------------------------------------
inline bool f32_dense(const ggml_tensor * t) {
    return t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

// Returns nullptr when `op` (a GGML_OP_MUL_MAT node with an F8_E4M3 weight) is
// one the native FP8 claim implements; otherwise a short static refusal reason.
// Form only: knob, device residency and weight-plane readiness are checked by
// the callers. The shape question is delegated to the MME generator
// (fits_one_activation) with the `abt` B sense (w_transposed = true; the ggml
// F8 weight is [K, N] K-contiguous, the MME `abt` B view).
inline const char * mul_mat_refusal(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_MUL_MAT) {
        return "not MUL_MAT";
    }
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    if (w == nullptr || x == nullptr) {
        return "missing operand";
    }
    if (w->type != GGML_TYPE_F8_E4M3) {
        return "weight is not F8_E4M3";
    }
    if (op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) {
        return "dst is not dense F32";
    }
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[2] != 1 || x->ne[3] != 1) {
        return "activation is not dense 2-D F32";
    }
    // Dense 2-D weight, not a view: the device plane is built from the tensor's
    // own served bytes at set_tensor, so a sliced/strided weight is refused.
    if (w->view_src != nullptr || !ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1 ||
        w->ne[0] <= 0 || w->ne[1] <= 0) {
        return "weight is not a dense 2-D tensor";
    }
    if (w->ne[0] != x->ne[0] || op->ne[0] != w->ne[1] || op->ne[1] != x->ne[1] || op->ne[2] != 1 ||
        op->ne[3] != 1) {
        return "shape mismatch";
    }
    const int64_t N = w->ne[1];
    const int64_t K = w->ne[0];
    for (int i = 0; i < 2; ++i) {
        const enum ggml_prec p = ggml_prec_get_src(op, i);
        if (p == GGML_PREC_F32 || p == GGML_PREC_BF16) {
            return "prec hint not honoured by the FP8 path";
        }
    }
    // scale_a: required, F32 scalar or dense [N].
    const ggml_tensor * sa = ggml_get_src_scale(op, 0);
    if (sa == nullptr) {
        return "missing weight scale";
    }
    if (!f32_dense(sa)) {
        return "weight scale is not dense F32";
    }
    const bool sa_scalar = ggml_is_scalar(sa);
    const bool sa_vec    = ggml_is_vector(sa) && sa->ne[0] == N;
    if (!sa_scalar && !sa_vec) {
        return "weight scale is not scalar or [N]";
    }
    // scale_b: null or F32 scalar.
    const ggml_tensor * sb = ggml_get_src_scale(op, 1);
    if (sb != nullptr) {
        if (!f32_dense(sb) || !ggml_is_scalar(sb)) {
            return "input scale is not a dense F32 scalar";
        }
    }
    const uint32_t m = static_cast<uint32_t>(x->ne[1]);
    if (!ggml::gaudi::mme::fits_one_activation(
            ggml::gaudi::mme::desc_shape{ m, static_cast<uint32_t>(N), static_cast<uint32_t>(K) },
            ggml::gaudi::mme::desc_dtype::fp8_143_c_bf16, /*w_transposed=*/true)) {
        return "shape does not fit one MME activation";
    }
    return nullptr;
}

// NaN / special values of the activation path (sim-twin pinned, h1403):
// finite overflow and +/-inf saturate to +/-0x77 (240); NaN encodes to 0x7F;
// the amax reduction ignores NaN (IEEE maxNum), so a NaN element of the
// activation gets a finite dynamic scale and is itself written as 0x7F; the
// TPC scale multiply normalizes -0 to +0 (code 0x00).
//
// ---------------------------------------------------------------------------
// Device-side weight plane (gaudi-fp8.cpp)
// ---------------------------------------------------------------------------
struct plane_view {
    uint32_t n            = 0;
    uint32_t k            = 0;
    uint32_t n_as         = 1;  // h1407: expert slices [K, N, n_as] (1 = dense 2-D)
    uint64_t plane_va     = 0;
    uint64_t row_mult_va  = 0;
    uint32_t remapped_rows = 0;
    size_t   bytes        = 0;
    // h1404: the optional TPC decode GEMV plane (N-fastest {NP, K} in the fp8
    // MAC's 4-way row-interleaved order; NP = n rounded up to 256). Zero
    // unless the plane was built with GGML_GAUDI_FP8_TPC_PLANE=1 (h1409).
    uint64_t tpc_plane_va  = 0;
    size_t   tpc_bytes     = 0;
};

// h1404: TPC decode GEMV plane geometry. Output row r lives at plane row
// blk*256 + P(r % 256) within its 256-row block, blk = r/256,
// P(loc) = 4*(loc % 64) + loc/64 (the mac.f8_143 acc_fp32 result field j,
// lane i is input lane 4*i + j, so result field j is the contiguous 64-row
// chunk row0 + 64*j .. +63). Rows n..NP-1 are zero pad.
inline uint32_t tpc_padded_rows(uint32_t n) {
    return ((n + 255u) / 256u) * 256u;
}

inline size_t tpc_plane_bytes(uint32_t n, uint32_t k) {
    return static_cast<size_t>(tpc_padded_rows(n)) * static_cast<size_t>(k);
}

inline uint32_t tpc_row_position(uint32_t loc) {
    return 4u * (loc % 64u) + loc / 64u;
}

// Fill the TPC GEMV plane from the rule-A mapped [n][k] image (element
// (r, kk) at r*k + kk). k-tiled (64 columns per tile) so the column gather
// reads 64 contiguous bytes per row and the 256-byte stores are contiguous.
inline void map_tpc_plane(const uint8_t * src, uint32_t n, uint32_t k, uint8_t * dst) {
    const uint32_t np     = tpc_padded_rows(n);
    const uint32_t blocks = np / 256u;
    constexpr uint32_t kc = 64u;
    uint8_t            tile[256u * kc];
    for (uint32_t b = 0; b < blocks; ++b) {
        const uint32_t r0   = b * 256u;
        const uint32_t rlim = (r0 + 256u <= n) ? 256u : (n - r0);
        for (uint32_t k0 = 0; k0 < k; k0 += kc) {
            const uint32_t kklim = (k0 + kc <= k) ? kc : (k - k0);
            for (uint32_t r = 0; r < rlim; ++r) {
                std::memcpy(&tile[r * kc], src + static_cast<size_t>(r0 + r) * k + k0, kklim);
            }
            for (uint32_t kk = 0; kk < kklim; ++kk) {
                uint8_t * out = dst + static_cast<size_t>(k0 + kk) * np + r0;
                for (uint32_t r = 0; r < 256u; ++r) {
                    out[tpc_row_position(r)] = (r < rlim) ? tile[r * kc + kk] : (uint8_t) 0;
                }
            }
        }
    }
}

struct plane_spec {
    uint32_t n = 0;
    uint32_t k = 0;
    uint32_t n_as = 1;
    size_t   bytes = 0;
    size_t   row_mult_bytes = 0;
    size_t   src_expert_stride = 0;  // bytes between expert slices in src
    size_t   tpc_bytes = 0;
};

// Dense 2-D F8_E4M3 weight (or a contiguous 3-D [K, N, n_as] base) -> spec.
// Planes: MME `abt` bytes = n_as*n*k, row_mult = n_as*n floats; the optional
// h1404 TPC decode GEMV plane = n_as*tpc_plane_bytes(n, k) is counted only
// when `with_tpc` (GGML_GAUDI_FP8_TPC_PLANE, default OFF; spec.tpc_bytes is 0
// otherwise). A strided view is refused here (no eager plane); use
// moe_weight_geometry_ok + fp8_plane_materialise_experts for it.
bool plane_spec_of(const ggml_tensor * w, plane_spec * out, bool with_tpc = false);

// h1407: geometry-only readiness for an F8_E4M3 expert weight used by
// MUL_MAT_ID (3-D [K, N, n_as], dim0 and rows dense, expert slices at nb[2]
// with no overlap). Admits the m_v view whose set_tensor never sees the
// strided layout; its plane is built lazily at dispatch from the device bytes.
inline bool moe_weight_geometry_ok(const ggml_tensor * w) {
    if (w == nullptr || w->type != GGML_TYPE_F8_E4M3 || w->ne[3] != 1) {
        return false;
    }
    if (w->ne[0] <= 0 || w->ne[1] <= 0 || w->ne[2] <= 0 || w->nb[0] != 1) {
        return false;
    }
    if (w->nb[1] != static_cast<size_t>(w->ne[0])) {
        return false;
    }
    return w->nb[2] >= static_cast<size_t>(w->ne[1]) * static_cast<size_t>(w->ne[0]);
}

// h1407: pure host builder for the per-expert planes. `src` holds expert e's
// [n][k] OCP bytes at offset e * src_expert_stride; `plane` receives
// n_as*n*k rule-A mapped bytes, `row_mult` n_as*n floats, and `tpc` (when
// non-null; h1409 default is nullptr, the knob-gated opt-in) n_as *
// tpc_plane_bytes(n,k) N-fastest bytes. Each expert is mapped independently.
// Returns the total number of rule-A remapped rows.
inline uint32_t map_expert_planes(const uint8_t * src, uint32_t n, uint32_t k, uint32_t n_as,
                                  size_t src_expert_stride, uint8_t * plane, float * row_mult,
                                  uint8_t * tpc) {
    uint32_t     remapped = 0;
    const size_t mme_e    = static_cast<size_t>(n) * static_cast<size_t>(k);
    const size_t tpc_e    = tpc_plane_bytes(n, k);
    for (uint32_t e = 0; e < n_as; ++e) {
        remapped += map_weight_rows(src + static_cast<size_t>(e) * src_expert_stride, n, k,
                                    plane + static_cast<size_t>(e) * mme_e, row_mult + static_cast<size_t>(e) * n);
        if (tpc != nullptr) {
            map_tpc_plane(plane + static_cast<size_t>(e) * mme_e, n, k, tpc + static_cast<size_t>(e) * tpc_e);
        }
    }
    return remapped;
}

// h1403 scratch-slot tags for the FP8 claim (never the strip route's 20..24).
inline constexpr uint32_t kScratchASlot       = 25u;  // fp8_143 A {K, n_tok}
inline constexpr uint32_t kScratchCSlot       = 26u;  // bf16 C {N, n_tok}
inline constexpr uint32_t kScratchPartialSlot = 27u;  // amax partials {64} f32
inline constexpr uint32_t kScratchXScaleSlot  = 28u;  // dynamic x_scale {1} f32
// h1450 route C: the static-slot TPC MoE path's own tags (keyed by tag+bytes,
// stable for the launcher lifetime): activation plane {K, b_rows} fp8, amax
// partials {64, b_rows} f32, x_scale {b_rows} f32.
inline constexpr uint32_t kSlotASlot          = 29u;
inline constexpr uint32_t kSlotPartialSlot    = 30u;
inline constexpr uint32_t kSlotXScaleSlot     = 31u;

// Load-hook bounds: the default plane is the weight's own byte volume (the
// MME `abt` image, 1 B/weight) plus the row_mult vector; with the opt-in
// GGML_GAUDI_FP8_TPC_PLANE=1 the TPC GEMV N-fastest image (spec.tpc_bytes)
// adds a second image of the same volume. Keep a small device-memory margin
// for the allocator page rounding.
inline constexpr size_t kPlaneMemoryMarginBytes = size_t(1) << 30;
inline constexpr uint32_t kAmaxPartials         = 64u;
inline constexpr float    kFp8MaxMagnitude      = 240.0f;
inline constexpr float    kFp8DynamicInvMax     = 1.0f / 240.0f;
inline constexpr uint32_t kEpilogueChannelBlock = 128u;
inline constexpr uint32_t kClaimParts           = 24u;  // TPC fan-out for amax/quant/epilogue

}  // namespace fp8
}  // namespace ggml::gaudi

// The device half is declared outside the inner namespace but in ggml::gaudi.
namespace ggml::gaudi {
struct gaudi_arena;
struct gaudi_tensor_extra;

// Materialise the mapped weight plane (+ row_mult vector) in the device arena
// and install it on w->extra. Returns the plane VA or 0 on refusal/failure.
// `with_tpc` (GGML_GAUDI_FP8_TPC_PLANE, default OFF) also builds and uploads
// the h1404 TPC decode GEMV image as allocs[2]; without it the entry has two
// allocations (MME image, row_mult) and n_tok == 1 uses the MME claim.
uint64_t fp8_plane_materialise(gaudi_arena & ar, int fd, const ggml_tensor * w, const void * src,
                               size_t src_size, bool with_tpc = false);

// h1407: materialise a 3-D expert-weight plane for an explicit op geometry
// (n rows, k contraction, n_as experts, `src_expert_stride` bytes between
// expert slices in `src`). Used for the m_v view (op geometry N < base rows)
// and for any 3-D plane built lazily from the device bytes at dispatch.
// Installs the entry on w->extra keyed by w->data; returns the MME plane VA or
// 0 on refusal/failure. `with_tpc` as above.
uint64_t fp8_plane_materialise_experts(gaudi_arena & ar, int fd, const ggml_tensor * w, uint32_t n,
                                       uint32_t k, uint32_t n_as, size_t src_expert_stride,
                                       const void * src, size_t src_size, bool with_tpc = false);

// Cached plane metadata for w (stale check: entry src == w->data). False when
// the tensor has no current plane.
bool fp8_plane_cached(const ggml_tensor * w, fp8::plane_view * out);

// Drop w's plane (set_tensor invalidation). Takes the arena lock.
void fp8_plane_forget(gaudi_arena & ar, const ggml_tensor * w);
}  // namespace ggml::gaudi

#endif  // GAUDI_FP8_H_INCLUDED
