// gaudi-d4-kernel-name.h — the D4 gate/up pair and packed-copy ELF seams as
// pure functions (no env reads, no globals), so the plane/shape contract each
// name must satisfy is testable without a card or the launcher.
//
// The two seams this closes (h440):
//
//   GGML_GAUDI_D4_Q4_KERNEL / GGML_GAUDI_D4_Q8_KERNEL
//     The D4 fused gate+up pair (and the q8 V+K pair) launches a 6-input /
//     2-output descriptor over the NATURAL weight plane: slot 6 = up, slot 7 =
//     gate, 2*nrb work items split into two exclusive branches. Only the `gu`
//     family implements that contract. Every other q4_0/q8_0 body is a
//     single-slot GEMV (4 inputs / 1 output) — named here it would compute
//     "up" and leave "gate" unwritten, a silent wrong-answer arm. The tempting
//     near-miss is `ggml_gemv_q4_0_gu1` (the h35 one-projection bisector):
//     despite the name it is the 4-in/1-out form and is refused.
//
//   GGML_GAUDI_CPY_PACKED_KERNEL
//     The packed conv-state copy launches a 1-input/1-output descriptor with
//     a flat {4C-1} source view and a {3C} destination. Only the two
//     copy_packed bodies read that form; a generic copy (e.g. ggml_copy_f32)
//     would read the view as {k1, c} and store the wrong extent.
//
// Both spellings are legal: the kernel loader strips a leading "ggml_" and
// opens <base>_gaudi2.o from GGML_GAUDI_KERNEL_PATH (gaudi-kernel-loader.cpp
// upload()), so an env value with or without the prefix resolves the same ELF.

#pragma once

#include <cstring>

namespace ggml::gaudi {

// A seam value is "set" only when non-null AND non-empty: docker-compose
// assigns every forwarded knob (`${VAR:-}`), so "unset" arrives as "".
inline bool d4_seam_set(const char * seam) {
    return seam != nullptr && seam[0] != '\0';
}

// The dispatch-name base (the loader's <base>_gaudi2.o), spelling-insensitive.
inline const char * d4_seam_base(const char * name) {
    return std::strncmp(name, "ggml_", 5) == 0 ? name + 5 : name;
}

// The D4 pair bodies the dispatcher's 6-in/2-out descriptor is built for.
// All are manifest rows with LIST_A=1 (kernels/elf_manifest.cmake):
//   q4_0: gemv_q4_0_lanes_gu   (shipped), _guw (walk A/B), _gu1p/_gu2/_gu4
//   q8_0: gemv_q8_0_lanes_gu   (shipped), _gu_hoist (schedule A/B)
inline bool d4_pair_body_ok(const char * name, bool q4) {
    const char * b = d4_seam_base(name);
    if (q4) {
        return std::strcmp(b, "gemv_q4_0_lanes_gu") == 0 ||
               std::strcmp(b, "gemv_q4_0_lanes_guw") == 0 ||
               std::strcmp(b, "gemv_q4_0_lanes_gu1p") == 0 ||
               std::strcmp(b, "gemv_q4_0_lanes_gu2") == 0 ||
               std::strcmp(b, "gemv_q4_0_lanes_gu4") == 0;
    }
    return std::strcmp(b, "gemv_q8_0_lanes_gu") == 0 ||
           std::strcmp(b, "gemv_q8_0_lanes_gu_hoist") == 0;
}

// The blk128-plane Q4_0 decode bodies that a GGML_GAUDI_Q4_KERNEL value may
// name as a GATE SELECTOR (keep the blk128 decode dispatch) rather than as a
// forced kernel name. All three are the same plane/descriptor family:
// `gemv_q4_0_blk128shuf` (the original body, retired at h1253 but kept as a
// gate value so old scripts do not fall to the natural plane), `_xp` (the
// shipped in-plane reader) and `_xr` (the reader-only body); the
// Q4_XD_IN_PLANE knob still picks which one launches. h1253 adds the neutral
// `blk128` token (the compose default). Both spellings resolve identically
// (the loader strips a leading "ggml_"), so `q4_blk128_eligible` and
// `q4kern_blk` share this ONE list and cannot drift again (h1249: the bare
// `gemv_q4_0_blk128shuf` used to miss both lists and force an ELF under that
// name against the natural plane -- wrong output, rc 0, no fault).
inline bool blk128_gate_body_ok(const char * name) {
    const char * b = d4_seam_base(name);
    return std::strcmp(b, "blk128") == 0 ||
           std::strcmp(b, "gemv_q4_0_blk128shuf") == 0 ||
           std::strcmp(b, "gemv_q4_0_blk128shuf_xp") == 0 ||
           std::strcmp(b, "gemv_q4_0_blk128shuf_xr") == 0;
}

// h1253: the Q4_0 xd-in-plane knob is TWO-STATE (xp | xr). The in-plane reader
// (`_xp`, with the quantize_q8_1_pack_xp producer) is the default; the literal
// "xr" selects the reader-only body with the shipped packer. The former OFF
// state (the literal "0", which launched the plain body) was REMOVED with that
// body; a caller that sees the literal "0" REFUSES loudly (below), never
// silently defaults it.
inline bool q4_xd_plane_is_xr(const char * v) {
    return v != nullptr && std::strcmp(v, "xr") == 0;
}

// D3: the three removed control spellings. `GGML_GAUDI_Q4_XD_IN_PLANE=0` (the
// old off arm), any NON-EMPTY `GGML_GAUDI_Q4_XD_IN_PLANE_BIAS` (the old
// old-fused-body arm) and any non-empty `GGML_GAUDI_Q4_ROT` (the rotated-load
// arm) name bodies that no longer exist. Empty/unset is compose's "unset", so
// only the values below are refused.
inline bool q4_xd_in_plane_removed(const char * v) {
    return v != nullptr && v[0] == '0' && v[1] == '\0';
}
inline bool q4_xd_bias_removed(const char * v) {
    return v != nullptr && v[0] != '\0';
}
inline bool q4_rot_removed(const char * v) {
    return v != nullptr && v[0] != '\0';
}

// The packed conv-state copy bodies (both 1-in/1-out, flat view form).
inline bool copy_packed_body_ok(const char * name) {
    const char * b = d4_seam_base(name);
    return std::strcmp(b, "copy_packed_f32") == 0 ||
           std::strcmp(b, "copy_packed_f32_sqz0probe") == 0;
}

struct seam_kernel_choice {
    const char * name;     // kernel the dispatcher must launch
    bool         refused;  // the seam named a body outside the legal set
};

// Empty/unset -> the shipped default. A legal name -> itself (either spelling).
// Anything else -> refused: the caller launches the default and logs once.
inline seam_kernel_choice d4_pair_kernel_name(bool q4, const char * seam) {
    const char * dflt = q4 ? "ggml_gemv_q4_0_lanes_gu" : "ggml_gemv_q8_0_lanes_gu";
    if (!d4_seam_set(seam)) {
        return { dflt, false };
    }
    if (d4_pair_body_ok(seam, q4)) {
        return { seam, false };
    }
    return { dflt, true };
}

inline seam_kernel_choice copy_packed_kernel_name(const char * seam) {
    const char * dflt = "ggml_copy_packed_f32_sqz0probe";
    if (!d4_seam_set(seam)) {
        return { dflt, false };
    }
    if (copy_packed_body_ok(seam)) {
        return { seam, false };
    }
    return { dflt, true };
}

}  // namespace ggml::gaudi
