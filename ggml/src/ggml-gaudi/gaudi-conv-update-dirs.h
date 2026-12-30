#pragma once

// gaudi-conv-update-dirs.h - h1479 L3: f32 shuffle direction tables for the
// decode conv-update body (kernels/ssm_conv_update_f32_gaudi2.c).
// 1536 bytes = six 256-byte direction vectors: r1, r2, cA, cB, snA, snB (in that order).
//
// CARD RULE for shuffle.f32 (measured on HL225 2026-12-30 over 199 tables x 20 outputs,
// 0 mismatches; memory note gaudi-f32-shuffle-half-bit-rule): for lane l, own byte
// o = d[4*l]; if (o & 0x80) == 0 the lane takes the income (we pass 0); else a = o & 7,
// half bit h = bit5(d[4*((l & ~7) | a)]), source = (l & ~15) | (h << 3) | a.
// So source bit 3 comes from another slot's byte and a map whose lanes share low3 but
// need different h is NOT realizable in one shuffle. Both the compaction [0,4,8,12]
// (dir_c) and the shifted-state gather (dir_sn) are such maps, so each is done by TWO
// shuffles with disjoint enabled lanes (inactive slots have bit7 = 0 and contribute
// income = 0) summed together:
//   O = shuf(P2, dir_cA) + shuf(P2, dir_cB)   lanes 0..3  = dot_0..dot_3
//   N = shuf(V, dir_snA) + shuf(V, dir_snB)   lanes 0..11 = window [1,2,3,5,6,7,9,10,11,13,14,15]
// Lanes outside those ranges are not guaranteed; the partial stores never write them.
//
// Host constant uploaded once per device into the arena; header-only and dependency-free
// so the backend and the host twin build identical bytes. The vendor TPC simulator models
// the naive one-byte shuffle rule, so the sim twin cannot validate these tables.

#include <cstdint>

namespace ggml::gaudi {

inline void conv_update_dir_table(uint8_t * out) {
    const uint8_t slots[6][16] = {
        { 0x81, 0x80, 0x83, 0x82, 0x85, 0x84, 0x87, 0x86, 0xa1, 0xa0, 0xa3, 0xa2, 0xa5, 0xa4, 0xa7, 0xa6 },  // r1
        { 0x82, 0x83, 0x80, 0x81, 0x86, 0x87, 0x84, 0x85, 0xa2, 0xa3, 0xa0, 0xa1, 0xa6, 0xa7, 0xa4, 0xa5 },  // r2
        { 0x80, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 },  // cA
        { 0x20, 0x00, 0x80, 0x84, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 },  // cB
        { 0x81, 0x82, 0x83, 0x85, 0x86, 0x87, 0x00, 0x00, 0x83, 0x85, 0x86, 0xa7, 0x00, 0x20, 0x20, 0x20 },  // snA
        { 0x00, 0x20, 0x20, 0x00, 0x00, 0x00, 0x81, 0x82, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 },  // snB
    };
    for (int v = 0; v < 6; v++) {
        for (int s = 0; s < 64; s++) {
            for (int b = 0; b < 4; b++) {
                out[v * 256 + 4 * s + b] = slots[v][s % 16];
            }
        }
    }
}

}  // namespace ggml::gaudi
