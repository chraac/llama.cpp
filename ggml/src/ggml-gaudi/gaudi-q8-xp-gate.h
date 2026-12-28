// gaudi-q8-xp-gate.h — the h1462 Q8_0 packed-activation-plane decode pair
// (GGML_GAUDI_Q8_XP) as pure functions: the knob parse, the dispatch predicate
// and the kernel-name choice. No env reads, no globals, so the seam can be
// tested without a card or the launcher.
//
// The pair:
//   producer  ggml_quantize_q8_1_pack_xp  (kernels/tests/quantize_q8_1_packprobe_gaudi2.c,
//                                           -DPACK=1 -DXD_IN_PLANE=1)
//   reader    ggml_gemv_q8_0_lanes_xp     (kernels/gemv_q8_0_lanes_xp_gaudi2.c)
// The shipped decode chain stays ggml_quantize_q8_1 + ggml_gemv_q8_0_lanes_c.
//
// Both producers write the SAME x_q / x_d bytes; the pack producer also writes
// the packed activation plane x_pack (nb*1024 bytes per activation column):
// per 32-k block b, four 256-B vectors at dim0 offsets b*1024 + j*256; byte l
// of vector j is x_q[b*32 + 8*j + (l & 7)]; x_d's exact f32 bits sit at f32
// element 2 (bytes 8..11) of every 64-B group. The xp reader reads BOTH the
// activation codes and the block scale from that plane. No weight repack is
// involved: the xp reader reads w_q / w_d with the same natural-plane tensor
// loads as the shipped `_lanes` body (gemv_q8_0_lanes_xp_gaudi2.c:136-139 vs
// gemv_q8_0_lanes_gaudi2.c:123-125).
//
// GGML_GAUDI_Q8_XP is DEFAULT ON (the not_zero convention, as
// GGML_GAUDI_MOE_SLOT_QUANT_Q8): unset, empty and any value other than exactly
// "0" are ON; exactly "0" is OFF (the same-binary opt-out). The knob is
// resolved once in ops_knobs (gaudi-ops-knobs.h); nothing on a pass or launch
// path reads the environment.
//
// Decode only: the pair engages only when the shipped choice for this launch
// would be the single-slot decode body ggml_gemv_q8_0_lanes_c. Every other
// launch keeps the shipped chain: n_tok != 1 (prefill / the tok4 tile), an
// explicit GGML_GAUDI_Q8_KERNEL body, the split-K route (which never consults
// the decode seam), a MoE expert slice (moe_slice: not a dense Q8_0 GEMV),
// a D4 gate/up or V+K pair half (those are held/fused into the `_gu` pair on
// the natural plane and never launch `_c`), the mock/stub launcher, or a K
// that is not a whole number of 32-element blocks.

#pragma once

#include "gaudi-q8-kernel-name.h"  // q8_seam_set

#include <cstdint>
#include <cstring>

namespace ggml::gaudi {

inline constexpr const char * Q8_XP_BODY     = "ggml_gemv_q8_0_lanes_xp";
inline constexpr const char * Q8_XP_PRODUCER = "ggml_quantize_q8_1_pack_xp";
inline constexpr const char * Q8_DECODE_BODY = "ggml_gemv_q8_0_lanes_c";
inline constexpr const char * Q8_PRODUCER    = "ggml_quantize_q8_1";

// Default ON (the not_zero convention): unset, empty and any value other than
// exactly "0" are ON; exactly "0" is OFF.
inline bool q8_xp_knob_on(const char * v) {
    return v == nullptr || v[0] == '\0' || std::strcmp(v, "0") != 0;
}

struct q8_xp_plan {
    bool         knob     = false;  // GGML_GAUDI_Q8_XP resolved ON
    bool         q8       = false;  // weight type is GGML_TYPE_Q8_0
    uint32_t     n_tok    = 0;      // columns (decode = 1)
    uint32_t     k        = 0;      // weight ne[0]
    uint32_t     nb       = 0;      // k / 32 (the route's block count)
    bool         moe_slice = false; // synthetic expert-slice view, not dense
    bool         real_device = false;  // mock/stub has no xp arithmetic
    bool         splitk     = false;  // the split-K route owns this launch
    bool         pair_half  = false;  // D4 gate/up or V+K held/fused half
    const char * seam       = nullptr;  // GGML_GAUDI_Q8_KERNEL
    // The D6 cache's x_q_blk plane is shared with the Q4_0 blk128 route. In
    // the Q4 xd-in-plane "xr" state the shipped packer writes an UNSTUFFED
    // plane (no scale bytes); an xp reader reusing that cached plane would
    // read code bytes as the scale. Refuse xp in that state (it is an opt-in
    // Q4 setting; the Q4 xp default writes the stuffed plane the xp reader
    // needs).
    bool         shared_plane_stuffed = true;
};

struct q8_xp_choice {
    const char * gemv_name;      // reader the dispatcher launches
    const char * producer_name;  // activation quantizer it launches
    bool         xp;             // true = the packed-plane pair is selected
};

// The dispatch predicate. Every term is a necessary condition; the caller
// additionally requires a usable activation plane (allocation / D6 entry),
// so a failed plane falls back to the shipped chain without changing the
// predicate.
inline bool q8_xp_eligible(const q8_xp_plan & p) {
    return p.knob && p.q8 && p.n_tok == 1 && p.k != 0 && (p.k % 32) == 0 && p.nb == p.k / 32 && !p.moe_slice &&
           p.real_device && !p.splitk && !p.pair_half && !q8_seam_set(p.seam) && p.shared_plane_stuffed;
}

// Pure name choice: the xp pair when eligible, else the shipped decode chain.
// An explicit GGML_GAUDI_Q8_KERNEL seam still wins (q8_xp_eligible refuses it;
// the caller keeps q8_gemv_kernel_name's choice for the reader name).
inline q8_xp_choice q8_xp_dispatch(const q8_xp_plan & p) {
    if (!q8_xp_eligible(p)) {
        return { Q8_DECODE_BODY, Q8_PRODUCER, false };
    }
    return { Q8_XP_BODY, Q8_XP_PRODUCER, true };
}

}  // namespace ggml::gaudi
