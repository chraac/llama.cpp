// gaudi-q8-kernel-name.h — the q8_0 GEMV kernel-name choice as a pure
// function (no env reads, no globals), so the name seam can be tested without
// a card or the launcher.
//
// h155 trap this closes: `GGML_GAUDI_Q8_KERNEL` used to be consulted before the
// >= 4-column tok4 tile, so any env-named body replaced the prefill tile at
// every n_tok >= 4. h155's pp rows were untiled-vs-tiled by accident and its
// next prefill A/B would have measured two variables at once. The rule now:
// the split-K route owns its kernel and never consults the seam; decode may
// name any body; prefill may only be overridden by a name that is itself a
// tile variant (contains "_tok").
//
// h1273: the decode (untiled, split-K off) default is the reader-only C body
// `ggml_gemv_q8_0_lanes_c` (1B Q8_0 tg64 +3.32 % / +3.36 % in both orders,
// text identical, battery 1237/1237). An explicit non-empty seam still names
// any body, so `ggml_gemv_q8_0_lanes` and `ggml_gemv_q8_0_lanes_bc` remain
// loadable opt-outs / A/B controls. The h158 shape gate (`q8_prefers_bc_body`)
// was removed with the flip: the decode default no longer depends on shape.

#pragma once

#include <cstdint>
#include <cstring>

namespace ggml::gaudi {

// A seam value is "set" only when it is non-null AND non-empty. In the device
// container docker-compose always assigns the variable (`${VAR:-}`), so an
// unset knob arrives as "" — a null check alone silently disables a gate that
// reads the seam. h158 measured exactly that: 0 `_bc` launches until this was
// factored out. Use this everywhere a seam's presence is tested.
inline bool q8_seam_set(const char * seam) {
    return seam != nullptr && seam[0] != '\0';
}
inline constexpr const char * Q8_KERNEL_LANES = "ggml_gemv_q8_0_lanes";
inline constexpr const char * Q8_KERNEL_C     = "ggml_gemv_q8_0_lanes_c";
inline constexpr const char * Q8_KERNEL_TILE  = "ggml_gemv_q8_0_lanes_tok4";
inline constexpr const char * Q8_KERNEL_BC    = "ggml_gemv_q8_0_lanes_bc";

struct q8_kernel_choice {
    const char * name;     // kernel the dispatcher must launch
    bool         refused;  // a non-tile seam was refused at the prefill tile
};

// Pure selection.
//   splitk_name  the kernel the split-K route would launch (nullptr when
//                split-K is not in use). That route never consults the seam.
//   tile         true when the >= 4-column tok4 tile is the shipped choice.
//   seam         GGML_GAUDI_Q8_KERNEL (nullptr/empty when unset).
//
// `refused` is set only when a named body is refused; the caller owns the
// once-per-process log (this runs for every quantized GEMV).
inline q8_kernel_choice q8_gemv_kernel_name(const char * splitk_name, bool tile, const char * seam) {
    if (splitk_name != nullptr) {
        return { splitk_name, false };
    }
    const bool seam_on = q8_seam_set(seam);
    if (tile) {
        if (seam_on && std::strstr(seam, "_tok") != nullptr) {
            return { seam, false };  // a tile variant may override the tile
        }
        return { Q8_KERNEL_TILE, seam_on };  // no seam, or a non-tile name refused
    }
    // h1273: decode default is the reader-only C body; an explicit seam names
    // any body (including the legacy `_lanes` and `_bc` opt-outs).
    return { seam_on ? seam : Q8_KERNEL_C, false };
}

}  // namespace ggml::gaudi
