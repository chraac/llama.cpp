/*
 * Copyright (c) 2023-2026 The ggml authors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

// gaudi-moe-slot-quant.h — h1458: the Q4_0 / Q8_0 device-routed MoE slot
// lane's pure geometry helpers. One source of truth for the contiguous
// per-tensor natural-plane arena: the slice sizes, the expert slice offsets,
// and the {plane, n_as} tensor views the slot kernel reads. Header-only,
// env-free, std containers only.

#pragma once

#include "gaudi-launch.h"
#include "gaudi-moe-id.h"
#include "ggml.h"

#include <cstdint>

namespace ggml::gaudi {

// The two launches per MoE node (quantize + slot GEMV) take their activation
// scratch from two alternating tag pairs, so the gate and up nodes in one
// merged pass write different buffers and the launcher does not WAR-serialize
// them. Tag base 0x41..0x44 sits clear of the strip route (20..24), the F8
// claim/route-C slots (25..31), the Q4 fused plane (0x51/0x52), the MoE host
// scratch (0x70..0x72) and the cast cache (0xD7).
inline constexpr uint32_t kMoeSlotQuantScratchSlots    = 2u;
inline constexpr uint32_t kMoeSlotQuantScratchSlotBase = 0x41u;

// One slot-eligible expert weight's arena geometry: [K, N, n_as] with N a
// 256-row multiple (the kernel's padded row blocks and the predicate's
// first-cut shape rule). Q4_0: w_q is n_as * (n_pad * K/2) bytes, w_d is
// n_as * (n_pad * K/32) fp16 elements; Q8_0: w_q is n_as * (n_pad * K) int8
// bytes (272 MiB per tensor at the 35B shapes vs 144 MiB for Q4_0), same w_d.
// Slice e starts at e * plane size in each arena.
struct moe_slot_quant_arena_spec {
    uint32_t k              = 0;
    uint32_t n              = 0;
    uint32_t n_pad          = 0;
    uint32_t n_as           = 0;
    uint32_t nb             = 0;  // K / 32
    uint32_t src_bytes      = 0;  // one expert's ggml source slice bytes
    uint32_t wq_plane_bytes = 0;  // per-expert packed-byte plane
    uint32_t wd_plane_elems = 0;  // per-expert fp16 scale plane elements
    uint64_t wq_total_bytes = 0;
    uint64_t wd_total_bytes = 0;
};

inline bool moe_slot_quant_arena_spec_of(ggml_type t, uint32_t k, uint32_t n, uint32_t n_as,
                                         moe_slot_quant_arena_spec * out) {
    if (out == nullptr || (t != GGML_TYPE_Q4_0 && t != GGML_TYPE_Q8_0) || k == 0 || n == 0 ||
        n_as < 2 || (n % 256u) != 0) {
        return false;
    }
    moe::expert_repack_spec sp;
    if (!moe::expert_repack_spec_of(t, k, n, &sp) || sp.n_pad != n || sp.wd_bytes == 0 ||
        (sp.wd_bytes % 2u) != 0) {
        return false;
    }
    moe_slot_quant_arena_spec s;
    s.k              = k;
    s.n              = n;
    s.n_pad          = sp.n_pad;
    s.n_as           = n_as;
    s.nb             = k / 32u;
    s.src_bytes      = static_cast<uint32_t>(sp.src_bytes);
    s.wq_plane_bytes = static_cast<uint32_t>(sp.wq_bytes);
    s.wd_plane_elems = static_cast<uint32_t>(sp.wd_bytes / 2u);
    s.wq_total_bytes = sp.wq_bytes * static_cast<uint64_t>(n_as);
    s.wd_total_bytes = sp.wd_bytes * static_cast<uint64_t>(n_as);
    // the plane dims/strides and the arena offsets travel as 32-bit launcher
    // fields; refuse anything that would wrap them.
    if (s.src_bytes == 0 || sp.src_bytes != s.src_bytes || s.wq_plane_bytes == 0 ||
        s.wd_plane_elems == 0 || s.wq_total_bytes > 0xFFFFFFFFull ||
        s.wd_total_bytes > 0xFFFFFFFFull || s.wd_total_bytes / 2u > 0xFFFFFFFFull) {
        return false;
    }
    *out = s;
    return true;
}

inline uint64_t moe_slot_quant_wq_slice_offset(const moe_slot_quant_arena_spec & s, uint32_t e) {
    return static_cast<uint64_t>(e) * static_cast<uint64_t>(s.wq_plane_bytes);
}

inline uint64_t moe_slot_quant_wd_slice_offset(const moe_slot_quant_arena_spec & s, uint32_t e) {
    return static_cast<uint64_t>(e) * static_cast<uint64_t>(s.wd_plane_elems);
}

// w_q view: dims {wq_plane_bytes, n_as}, element 1 (int8 bytes), strides
// {1, wq_plane_bytes}.
inline gaudi_tensor_view moe_slot_quant_wq_view(uint64_t va, const moe_slot_quant_arena_spec & s) {
    gaudi_tensor_view v = {};
    v.device_addr       = va;
    v.dims[0]           = s.wq_plane_bytes;
    v.dims[1]           = s.n_as;
    v.element_size      = 1u;
    v.strides[0]        = 1u;
    v.strides[1]        = s.wq_plane_bytes;
    return v;
}

// w_d view: dims {wd_plane_elems, n_as}, element 2 (fp16), strides {1,
// wd_plane_elems}.
inline gaudi_tensor_view moe_slot_quant_wd_view(uint64_t va, const moe_slot_quant_arena_spec & s) {
    gaudi_tensor_view v = {};
    v.device_addr       = va;
    v.dims[0]           = s.wd_plane_elems;
    v.dims[1]           = s.n_as;
    v.element_size      = 2u;
    v.strides[0]        = 1u;
    v.strides[1]        = s.wd_plane_elems;
    return v;
}

}  // namespace ggml::gaudi
