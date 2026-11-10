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

#pragma once

#include <cstring>

namespace ggml::gaudi {

// the two shipped q8_0 GEMV bodies (split-1 route)
inline constexpr const char * Q8_KERNEL_LANES = "ggml_gemv_q8_0_lanes";
inline constexpr const char * Q8_KERNEL_TILE  = "ggml_gemv_q8_0_lanes_tok4";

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
    const bool seam_on = seam != nullptr && seam[0] != '\0';
    if (tile) {
        if (seam_on && std::strstr(seam, "_tok") != nullptr) {
            return { seam, false };  // a tile variant may override the tile
        }
        return { Q8_KERNEL_TILE, seam_on };  // no seam, or a non-tile name refused
    }
    return { seam_on ? seam : Q8_KERNEL_LANES, false };
}

}  // namespace ggml::gaudi
