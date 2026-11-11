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
inline constexpr const char * Q8_KERNEL_TILE  = "ggml_gemv_q8_0_lanes_tok4";
inline constexpr const char * Q8_KERNEL_BC    = "ggml_gemv_q8_0_lanes_bc";

// h158: the decode shape gate for the packed-broadcast (`_bc`) body.
//
// h157 measured the body at the 1B's five deployed q8_0 matrices (n=1):
//   attn_k/v   2 items, k=2048   -6.52 %   (win)
//   ffn_down   8 items, k=8192   -4.56 %   (win)
//   attn_q/o   8 items, k=2048   -0.34 %   (tie)
//   ffn_gate/up 32 items, k=2048 +5.57 %   (loss)
//   output   501 items, k=2048   +9.77 %   (loss)
// The sign is a function of the two axes the plan pre-registered: a short
// block loop (few items) leaves HBM unsaturated so the broadcast saving pays,
// and a long reduction (k >= 4096) amortizes the extra VPU slots. Many items
// at short k saturate HBM and the extra instructions are pure addition.
//
// This is a *shape* predicate, not an arithmetic one: both bodies are exact
// (h155's md5 check), so selecting either is a dispatch decision only.
// Decode-only -- prefill's >= 4-column tok4 tile is a different body.
inline bool q8_prefers_bc_body(uint32_t n_tok, uint32_t nrb, uint32_t k) {
    return n_tok == 1u && (nrb <= 2u || k >= 4096u);
}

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
    return { seam_on ? seam : Q8_KERNEL_LANES, false };
}

}  // namespace ggml::gaudi
