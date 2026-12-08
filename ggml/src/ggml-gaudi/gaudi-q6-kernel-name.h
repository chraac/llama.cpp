// gaudi-q6-kernel-name.h — the q6_K GEMV body/tile choice as a pure function
// (no env reads, no globals), so the h1274 decode-only seam can be tested
// without a card or the launcher.
//
// The defect this closes (h1263/h1274): `GGML_GAUDI_Q6K_KERNEL` used to
// outrank the shipped per-column chain at EVERY n_tok, so a named body
// replaced the >= 2-column prefill tiles too. h1263's pp512 regressed
// ~1.0-1.5 % for that reason. The rule now: with the seam on, only the decode
// column (n_tok == 1) takes the named body; every n_tok >= 2 launch is exactly
// the seam-off body, so prefill is byte-identical to the seam-off path.

#pragma once

#include <cstdint>

namespace ggml::gaudi {

// The shipped per-column chain, by name (gaudi-ops.cpp selector before h1274).
inline constexpr const char * Q6_KERNEL_LANES = "ggml_gemv_q6_k_lanes";
inline constexpr const char * Q6_KERNEL_TOK2  = "ggml_gemv_q6_k_lanes_tok2";
inline constexpr const char * Q6_KERNEL_TOK4  = "ggml_gemv_q6_k_tok4_uj2";

// A seam value is "set" only when it is non-null AND non-empty: the device
// container always assigns the knob (`${VAR:-}`), so an unset seam arrives as
// "" — the trap the q8 seam closed at h158. Use this everywhere the q6 seam's
// presence is tested.
inline bool q6_seam_set(const char * seam) {
    return seam != nullptr && seam[0] != '\0';
}

// The shipped per-column chain, untouched: the 4-column tile at >= 4 columns,
// the 2-column tile at 2..3, the untiled body at one. This is the seam-off
// body at every n_tok and the seam-on body at n_tok >= 2.
inline const char * q6_shipped_body(uint32_t n_tok) {
    return n_tok >= 4u ? Q6_KERNEL_TOK4 : (n_tok >= 2u ? Q6_KERNEL_TOK2 : Q6_KERNEL_LANES);
}

// h1274 item 0: the named seam is DECODE-ONLY. With the seam on, n_tok == 1
// takes the named body and n_tok >= 2 takes exactly the seam-off body.
inline const char * q6_gemv_kernel_name(uint32_t n_tok, const char * seam) {
    if (n_tok == 1u && q6_seam_set(seam)) {
        return seam;
    }
    return q6_shipped_body(n_tok);
}

// h1304 Part C: the Q6 decode fan-out hint applies only at n_tok == 1. 0 =
// unset = the launcher's per-graph policy; any other value is used as given.
inline uint32_t q6_decode_parts_apply(uint32_t n_tok, uint32_t hint) {
    return n_tok == 1u ? hint : 0u;
}

}  // namespace ggml::gaudi
