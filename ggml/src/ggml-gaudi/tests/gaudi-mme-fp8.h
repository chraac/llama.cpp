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

// gaudi-mme-fp8.h — h1401 Item 2: test-only FP8 host codec and strict knob
// parser shared by tests/gaudi-bringup.cpp (the MME rungs) and
// tests/test-gaudi-mme-desc.cpp (the sim twin). STDLIB ONLY — no ggml headers,
// no device headers; it includes only ../gaudi-launch.h for desc_dtype.
//
// Gaudi2 fp8_143 (E4M3, bias 7; semantics reimplemented from the format
// description, no third-party code copied):
//   exponent field 15 is reserved:
//     e=15, m=0 (0x78/0xF8)        -> +/-inf
//     e=15, m>0 (0x79..0x7F, ...)  -> NaN
//     max finite code 0x77 / 0xF7  -> +/-240
//   e<15 is bit-identical to OCP E4M3 (bias 7, subnormals m*2^-9).
// OCP E4M3 (ggml's GGML_TYPE_F8_E4M3): e=15, m<=6 are finite 256..448
// (0x7E = 448), 0x7F/0xFF NaN. The two differ ONLY on the 16 e=15 codes.

#ifndef GAUDI_MME_FP8_H_INCLUDED
#define GAUDI_MME_FP8_H_INCLUDED

#include "../gaudi-launch.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace ggml {
namespace gaudi {
namespace mme {
namespace fp8 {

// ---------------------------------------------------------------------------
// Strict knob parsing
// ---------------------------------------------------------------------------

enum class mme_dt : uint32_t { fp16 = 0x8, bf16 = 0x9, fp8_143 = 0xc };
enum class c_dtype { fp16, bf16, fp32 };

inline const char * mme_dt_name(mme_dt dt) {
    switch (dt) {
        case mme_dt::fp16:    return "fp16";
        case mme_dt::bf16:    return "bf16";
        case mme_dt::fp8_143: return "fp8_143";
    }
    return "unknown";
}

inline const char * c_dtype_name(c_dtype c) {
    switch (c) {
        case c_dtype::fp16: return "fp16";
        case c_dtype::bf16: return "bf16";
        case c_dtype::fp32: return "fp32";
    }
    return "unknown";
}

struct mme_dt_parse_result {
    bool        ok = false;
    mme_dt      dt = mme_dt::fp16;
    std::string error;
};

struct c_dtype_parse_result {
    bool        ok = false;
    c_dtype     c  = c_dtype::fp16;
    std::string error;
};

// ASCII case-insensitive whole-string compare (no locale, no allocation).
inline bool ascii_ieq(const char * a, const char * b) {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    while (*a != '\0' && *b != '\0') {
        unsigned char ca = static_cast<unsigned char>(*a++);
        unsigned char cb = static_cast<unsigned char>(*b++);
        if (ca >= 'A' && ca <= 'Z') {
            ca = static_cast<unsigned char>(ca - 'A' + 'a');
        }
        if (cb >= 'A' && cb <= 'Z') {
            cb = static_cast<unsigned char>(cb - 'A' + 'a');
        }
        if (ca != cb) {
            return false;
        }
    }
    return *a == '\0' && *b == '\0';
}

// GAUDI_MME_DT: nullptr/"" -> fp16 (8), as before. Exact tokens only:
//   "8" / "0x8"   -> fp16
//   "9" / "0x9"   -> bf16
//   "12" / "0xc"  -> fp8_143
// Hex is case-insensitive ("0XC" accepted); everything else (trailing chars,
// 10/13, words, leading zeros/whitespace) is refused with a named error.
inline mme_dt_parse_result parse_mme_dt(const char * text) {
    mme_dt_parse_result r;
    if (text == nullptr || text[0] == '\0') {
        r.ok = true;
        r.dt = mme_dt::fp16;
        return r;
    }
    if (ascii_ieq(text, "8") || ascii_ieq(text, "0x8")) {
        r.ok = true;
        r.dt = mme_dt::fp16;
        return r;
    }
    if (ascii_ieq(text, "9") || ascii_ieq(text, "0x9")) {
        r.ok = true;
        r.dt = mme_dt::bf16;
        return r;
    }
    if (ascii_ieq(text, "12") || ascii_ieq(text, "0xc")) {
        r.ok = true;
        r.dt = mme_dt::fp8_143;
        return r;
    }
    r.ok = false;
    r.dt = mme_dt::fp16;
    r.error = std::string("GAUDI_MME_DT=\"") + text +
              "\" unsupported (valid: 8/0x8 fp16, 9/0x9 bf16, 12/0xc fp8_143)";
    return r;
}

// GAUDI_MMEMAT_FP8_C: nullptr/"" -> fp16 (the default). Accepted words,
// case-insensitive: fp16 | bf16 | fp32 (also 8/0x8, 9/0x9, 10/0xa). Anything
// else is refused with a named error.
inline c_dtype_parse_result parse_fp8_c(const char * text) {
    c_dtype_parse_result r;
    if (text == nullptr || text[0] == '\0') {
        r.ok = true;
        r.c = c_dtype::fp16;
        return r;
    }
    if (ascii_ieq(text, "fp16") || ascii_ieq(text, "8") || ascii_ieq(text, "0x8")) {
        r.ok = true;
        r.c = c_dtype::fp16;
        return r;
    }
    if (ascii_ieq(text, "bf16") || ascii_ieq(text, "9") || ascii_ieq(text, "0x9")) {
        r.ok = true;
        r.c = c_dtype::bf16;
        return r;
    }
    if (ascii_ieq(text, "fp32") || ascii_ieq(text, "10") || ascii_ieq(text, "0xa")) {
        r.ok = true;
        r.c = c_dtype::fp32;
        return r;
    }
    r.ok = false;
    r.c = c_dtype::fp16;
    r.error = std::string("GAUDI_MMEMAT_FP8_C=\"") + text + "\" unsupported (valid: fp16, bf16, fp32)";
    return r;
}

// GAUDI_MMEMAT_FP8_MODE (h1402): the input code pattern for the fp8_143 rung
// arms. nullptr/""/"default" is the pre-h1402 fill (0.5f * mme_lcg encoded),
// byte-identical to today. `safe` is uniform over the 240 finite codes (e < 15,
// both signs, subnormals, zero, +/-240); `exp15` plants the eight exponent-15
// codes; `fullscale` fills +/-240 (and the div16 / div256 scale-down arms).
// Anything else is refused with a named error.
enum class fp8_fill_mode { default_fill, safe, exp15, fullscale, fullscale_div16, fullscale_div256 };

inline const char * fp8_fill_mode_name(fp8_fill_mode m) {
    switch (m) {
        case fp8_fill_mode::default_fill:     return "default";
        case fp8_fill_mode::safe:             return "safe";
        case fp8_fill_mode::exp15:            return "exp15";
        case fp8_fill_mode::fullscale:        return "fullscale";
        case fp8_fill_mode::fullscale_div16:  return "fullscale_div16";
        case fp8_fill_mode::fullscale_div256: return "fullscale_div256";
    }
    return "unknown";
}

struct fp8_mode_parse_result {
    bool           ok   = false;
    fp8_fill_mode  mode = fp8_fill_mode::default_fill;
    std::string    error;
};

inline fp8_mode_parse_result parse_fp8_mode(const char * text) {
    fp8_mode_parse_result r;
    if (text == nullptr || text[0] == '\0' || ascii_ieq(text, "default")) {
        r.ok   = true;
        r.mode = fp8_fill_mode::default_fill;
        return r;
    }
    if (ascii_ieq(text, "safe")) {
        r.ok   = true;
        r.mode = fp8_fill_mode::safe;
        return r;
    }
    if (ascii_ieq(text, "exp15")) {
        r.ok   = true;
        r.mode = fp8_fill_mode::exp15;
        return r;
    }
    if (ascii_ieq(text, "fullscale")) {
        r.ok   = true;
        r.mode = fp8_fill_mode::fullscale;
        return r;
    }
    if (ascii_ieq(text, "fullscale_div16")) {
        r.ok   = true;
        r.mode = fp8_fill_mode::fullscale_div16;
        return r;
    }
    if (ascii_ieq(text, "fullscale_div256")) {
        r.ok   = true;
        r.mode = fp8_fill_mode::fullscale_div256;
        return r;
    }
    r.ok   = false;
    r.mode = fp8_fill_mode::default_fill;
    r.error = std::string("GAUDI_MMEMAT_FP8_MODE=\"") + text +
              "\" unsupported (valid: default, safe, exp15, fullscale, fullscale_div16, fullscale_div256)";
    return r;
}

inline size_t ab_elem_bytes(mme_dt dt) {
    return dt == mme_dt::fp8_143 ? 1u : 2u;
}

inline size_t c_elem_bytes(c_dtype c) {
    return c == c_dtype::fp32 ? 4u : 2u;
}

// Raw bit pattern a C plane is prefilled with so "coverage" counts real
// stores: fp16 qNaN 0x7E00, bf16 qNaN 0x7FC0, fp32 qNaN 0x7FC00000.
inline uint64_t c_sentinel_bits(c_dtype c) {
    switch (c) {
        case c_dtype::fp16: return 0x7E00ull;
        case c_dtype::bf16: return 0x7FC0ull;
        case c_dtype::fp32: return 0x7FC00000ull;
    }
    return 0x7E00ull;
}

inline desc_dtype desc_dtype_for(mme_dt dt, c_dtype c) {
    if (dt == mme_dt::fp16) {
        return desc_dtype::fp16;
    }
    if (dt == mme_dt::bf16) {
        return desc_dtype::bf16;
    }
    switch (c) {
        case c_dtype::fp16: return desc_dtype::fp8_143;
        case c_dtype::bf16: return desc_dtype::fp8_143_c_bf16;
        case c_dtype::fp32: return desc_dtype::fp8_143_c_fp32;
    }
    return desc_dtype::fp8_143;
}

// ---------------------------------------------------------------------------
// fp32 <-> f16 / bf16 (bit-compatible with ggml's compute helpers)
// ---------------------------------------------------------------------------

inline uint32_t f32_to_bits(float f) {
    uint32_t w = 0;
    std::memcpy(&w, &f, 4);
    return w;
}

inline float bits_to_f32(uint32_t w) {
    float f = 0.0f;
    std::memcpy(&f, &w, 4);
    return f;
}

inline float decode_f16(uint16_t h) {
    const uint32_t w         = static_cast<uint32_t>(h) << 16;
    const uint32_t sign      = w & 0x80000000u;
    const uint32_t two_w     = w + w;
    const uint32_t exp_offset = 0xE0u << 23;
    const float    exp_scale = 0x1.0p-112f;
    const float    normalized_value = bits_to_f32((two_w >> 4) + exp_offset) * exp_scale;
    const uint32_t magic_mask = 126u << 23;
    const float    denormalized_value = bits_to_f32((two_w >> 17) | magic_mask) - 0.5f;
    const uint32_t denormalized_cutoff = 1u << 27;
    const uint32_t result =
        sign | (two_w < denormalized_cutoff ? f32_to_bits(denormalized_value) : f32_to_bits(normalized_value));
    return bits_to_f32(result);
}

inline uint16_t encode_f16(float f) {
    const float    scale_to_inf  = 0x1.0p+112f;
    const float    scale_to_zero = 0x1.0p-110f;
    float          base          = (std::fabs(f) * scale_to_inf) * scale_to_zero;
    const uint32_t w             = f32_to_bits(f);
    const uint32_t shl1_w        = w + w;
    const uint32_t sign          = w & 0x80000000u;
    uint32_t       bias          = shl1_w & 0xFF000000u;
    if (bias < 0x71000000u) {
        bias = 0x71000000u;
    }
    base                 = bits_to_f32((bias >> 1) + 0x07800000u) + base;
    const uint32_t bits  = f32_to_bits(base);
    const uint32_t exp_bits      = (bits >> 13) & 0x00007C00u;
    const uint32_t mantissa_bits = bits & 0x00000FFFu;
    const uint32_t nonsign       = exp_bits + mantissa_bits;
    return static_cast<uint16_t>((sign >> 16) | (shl1_w > 0xFF000000u ? 0x7E00u : nonsign));
}

inline float decode_bf16(uint16_t h) {
    return bits_to_f32(static_cast<uint32_t>(h) << 16);
}

inline uint16_t encode_bf16(float s) {
    const uint32_t i = f32_to_bits(s);
    if ((i & 0x7fffffffu) > 0x7f800000u) {  // NaN -> quiet
        return static_cast<uint16_t>((i >> 16) | 64u);
    }
    return static_cast<uint16_t>((i + (0x7fffu + ((i >> 16) & 1u))) >> 16);
}

// ---------------------------------------------------------------------------
// Gaudi2 fp8_143 / OCP E4M3
// ---------------------------------------------------------------------------

constexpr int     gaudi2_fp8_143_bias     = 7;
constexpr uint8_t gaudi2_fp8_143_max_code = 0x77;

// Parameterized decoder: `bias` is the exponent bias (7 = the Gaudi2/OCP
// value; 15 expresses the wrong-bias plant). Exponent field 15 stays reserved
// for every bias: m=0 -> +/-inf, m>0 -> NaN.
inline float decode(int bias, uint8_t code) {
    const int sign = code >> 7;
    const int e    = (code >> 3) & 0xF;
    const int m    = code & 0x7;
    float     x;
    if (e == 15) {
        x = m != 0 ? std::numeric_limits<float>::quiet_NaN()
                   : std::numeric_limits<float>::infinity();
    } else if (e == 0) {
        x = std::ldexp(static_cast<float>(m) / 8.0f, 1 - bias);
    } else {
        x = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - bias);
    }
    return sign ? -x : x;
}

inline float decode_fp8_143(uint8_t code) {
    return decode(gaudi2_fp8_143_bias, code);
}

// OCP E4M3 (bias 7, e=15 with m<=6 finite up to 0x7E = 448; 0x7F NaN).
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

// Fast bit-level round-to-nearest-even encoder for Gaudi2 fp8_143. Saturates
// finite overflow and infinities to +/-0x77 (240); NaN -> 0x7F (the canonical
// NaN code the brute-force reference returns). Exact ties pick the even LSB
// (even mantissa), matching a brute-force nearest search over codes 0..0x77.
inline uint8_t encode_fp8_143(float x) {
    const uint32_t bits     = f32_to_bits(x);
    const uint8_t  sign     = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const uint32_t mag_bits = bits & 0x7FFFFFFFu;
    if (mag_bits > 0x7F800000u) {  // NaN
        return 0x7Fu;
    }
    if (mag_bits == 0x7F800000u) {  // +/-inf
        return static_cast<uint8_t>(sign | gaudi2_fp8_143_max_code);
    }
    const int e_unbiased = static_cast<int>((mag_bits >> 23) & 0xFFu) - 127;
    if (e_unbiased < -6) {
        // Subnormal range (and zero): value = m * 2^-9, m in 0..8 (8 = 0x08).
        const float a      = bits_to_f32(mag_bits);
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
    if (e_unbiased > 7) {  // >= 256: beyond the finite table
        return static_cast<uint8_t>(sign | gaudi2_fp8_143_max_code);
    }
    // Normal range: significand in [8, 16); target exponent e = e_unbiased + 7.
    int         e      = e_unbiased + gaudi2_fp8_143_bias;
    const float a      = bits_to_f32(mag_bits);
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
        return static_cast<uint8_t>(sign | gaudi2_fp8_143_max_code);
    }
    return static_cast<uint8_t>(sign | static_cast<uint8_t>((e << 3) | m));
}

// ---------------------------------------------------------------------------
// Byte codecs: A/B staging and C output per arm (little-endian host bytes)
// ---------------------------------------------------------------------------

inline void ab_encode(float v, mme_dt dt, uint8_t * dst) {
    if (dt == mme_dt::fp8_143) {
        *dst = encode_fp8_143(v);
        return;
    }
    const uint16_t u = dt == mme_dt::bf16 ? encode_bf16(v) : encode_f16(v);
    std::memcpy(dst, &u, 2);
}

inline float ab_decode(mme_dt dt, const uint8_t * src) {
    if (dt == mme_dt::fp8_143) {
        return decode_fp8_143(*src);
    }
    uint16_t u = 0;
    std::memcpy(&u, src, 2);
    return dt == mme_dt::bf16 ? decode_bf16(u) : decode_f16(u);
}

inline uint32_t c_encode_bits(float v, c_dtype c) {
    if (c == c_dtype::fp32) {
        return f32_to_bits(v);
    }
    if (c == c_dtype::bf16) {
        return static_cast<uint32_t>(encode_bf16(v));
    }
    return static_cast<uint32_t>(encode_f16(v));
}

inline float c_decode_bits(uint32_t bits, c_dtype c) {
    if (c == c_dtype::fp32) {
        return bits_to_f32(bits);
    }
    if (c == c_dtype::bf16) {
        return decode_bf16(static_cast<uint16_t>(bits));
    }
    return decode_f16(static_cast<uint16_t>(bits));
}

inline void c_encode(float v, c_dtype c, uint8_t * dst) {
    const uint32_t w = c_encode_bits(v, c);
    std::memcpy(dst, &w, c_elem_bytes(c));
}

inline float c_decode(c_dtype c, const uint8_t * src) {
    uint32_t w = 0;
    std::memcpy(&w, src, c_elem_bytes(c));
    return c_decode_bits(w, c);
}

inline void c_fill_sentinel(std::vector<uint8_t> & buf, c_dtype c, size_t elems) {
    const size_t   n = c_elem_bytes(c);
    const uint32_t w = static_cast<uint32_t>(c_sentinel_bits(c));
    buf.assign(elems * n, 0);
    for (size_t i = 0; i < elems; ++i) {
        std::memcpy(buf.data() + i * n, &w, n);
    }
}

// ---------------------------------------------------------------------------
// Host reference + fault-naming comparator (the sim twin's oracle)
// ---------------------------------------------------------------------------

enum class ref_mode { gaudi2_bias7, gaudi2_bias15, ocp_e4m3 };

inline float ref_decode(uint8_t code, ref_mode mode) {
    switch (mode) {
        case ref_mode::gaudi2_bias7:  return decode(7, code);
        case ref_mode::gaudi2_bias15: return decode(15, code);
        case ref_mode::ocp_e4m3:      return decode_ocp_e4m3(code);
    }
    return decode(7, code);
}

// C[i][j] = sum_k ref_decode(A[i][k]) * ref_decode(B[j][k]), fp32
// accumulation, k ascending (the rung's host reference). A is [m][k], B is
// [n][k].
inline std::vector<float> ref_matmul(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b,
                                     uint32_t m, uint32_t n, uint32_t k, ref_mode mode) {
    std::vector<float> out(static_cast<size_t>(m) * n, 0.0f);
    for (uint32_t i = 0; i < m; ++i) {
        for (uint32_t j = 0; j < n; ++j) {
            float acc = 0.0f;
            for (uint32_t t = 0; t < k; ++t) {
                acc += ref_decode(a[static_cast<size_t>(i) * k + t], mode) *
                       ref_decode(b[static_cast<size_t>(j) * k + t], mode);
            }
            out[static_cast<size_t>(i) * n + j] = acc;
        }
    }
    return out;
}

inline bool ref_same(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) {
        return true;
    }
    return a == b;
}

struct fp8_ref_check {
    bool        ok = false;
    std::string fault;
    size_t      mismatches = 0;
};

// Compare a candidate host reference `got` (m*n floats, row-major [m][n])
// against the trusted Gaudi2 fp8_143 bias-7 matmul over the same code planes.
// On a mismatch the known planted faults are NAMED so the log says what
// changed: bias 15, OCP e=15 decode, or a generic value mismatch.
inline fp8_ref_check compare_fp8_reference(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b,
                                           const std::vector<float> & got, uint32_t m, uint32_t n,
                                           uint32_t k) {
    fp8_ref_check res;
    const std::vector<float> trusted = ref_matmul(a, b, m, n, k, ref_mode::gaudi2_bias7);
    if (got.size() != trusted.size()) {
        res.ok         = false;
        res.mismatches = trusted.size() > got.size() ? trusted.size() - got.size() : got.size() - trusted.size();
        res.fault      = "shape-mismatch: reference has " + std::to_string(got.size()) + " outputs, expected " +
                         std::to_string(trusted.size());
        return res;
    }
    size_t bad = 0;
    for (size_t i = 0; i < trusted.size(); ++i) {
        if (!ref_same(got[i], trusted[i])) {
            ++bad;
        }
    }
    if (bad == 0) {
        res.ok = true;
        return res;
    }
    res.ok         = false;
    res.mismatches = bad;

    const std::vector<float> bias15 = ref_matmul(a, b, m, n, k, ref_mode::gaudi2_bias15);
    bool match15 = bias15.size() == got.size();
    for (size_t i = 0; match15 && i < got.size(); ++i) {
        match15 = ref_same(got[i], bias15[i]);
    }
    if (match15) {
        res.fault = "wrong-bias: reference decoded fp8_143 with bias 15, expected bias 7";
        return res;
    }
    const std::vector<float> ocp = ref_matmul(a, b, m, n, k, ref_mode::ocp_e4m3);
    bool match_ocp = ocp.size() == got.size();
    for (size_t i = 0; match_ocp && i < got.size(); ++i) {
        match_ocp = ref_same(got[i], ocp[i]);
    }
    if (match_ocp) {
        res.fault = "ocp-decode: reference decoded fp8_143 as OCP E4M3 (e=15 finite to 448), expected Gaudi2 "
                    "fp8_143 (max 240)";
        return res;
    }
    res.fault = "value-mismatch: " + std::to_string(bad) + " of " + std::to_string(trusted.size()) +
                " outputs differ from the Gaudi2 fp8_143 bias-7 reference";
    return res;
}

}  // namespace fp8
}  // namespace mme
}  // namespace gaudi
}  // namespace ggml

#endif  // GAUDI_MME_FP8_H_INCLUDED
