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
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

// gaudi-qids.h — G2 hardware queue ids. Values are pinned from the driver
// UAPI enum (habanalabs_accel.h @ 1.24.2-481, vendored into the builder image
// at /usr/local/include/drm; extracted 2026-10-23 — see docs/h3-oracle-notes.md
// §4): 4 streams per engine queue (NUM_OF_PQ_PER_QMAN), TPC stride 4 within a
// dcore, dcore stride 40, the last TPC (dcore0/tpc6) sits at 44.

#pragma once

#include <cstdint>

namespace ggml::gaudi {

constexpr uint32_t GAUDI2_QID_PDMA_0_0          = 0;   // copy channel: first user-owned PDMA
constexpr uint32_t GAUDI2_QID_DCORE0_EDMA_0_0   = 8;
constexpr uint32_t GAUDI2_QID_DCORE0_TPC_0_0    = 20;  // launch queue: dcore0/tpc0/stream0
constexpr uint32_t GAUDI2_QID_DCORE0_TPC_1_0    = 24;
constexpr uint32_t GAUDI2_QID_DCORE0_TPC_5_0    = 40;
constexpr uint32_t GAUDI2_QID_DCORE0_TPC_6_0    = 44;  // the 25th TPC lives on dcore0
constexpr uint32_t GAUDI2_QID_DCORE1_TPC_0_0    = 60;  // dcore1 block starts after its MME
constexpr uint32_t GAUDI2_QID_DCORE2_TPC_0_0    = 96;  // 84 EDMA + 8, 92 MME + 4
constexpr uint32_t GAUDI2_QID_DCORE3_TPC_0_0    = 132; // 120 EDMA, 128 MME
constexpr uint32_t GAUDI2_QID_CPU_PQ            = 260;

constexpr uint32_t GAUDI2_PQ_PER_QMAN = 4;   // streams per engine queue
constexpr uint32_t GAUDI2_TPC_PER_DCORE = 6;
constexpr uint32_t GAUDI2_NUM_TPCS = 25;

// TPC queue id by linear tpc index (0..24) — the gaudi2_get_tpc_qid formula.
// dcore0 hosts 7 TPCs (0-5 plus the 25th at qid 44), so its block is 28 qids
// wide; dcore1-3 host 6 each and their blocks are 24 wide, starting at 60, 96
// and 132 (each preceded by the dcore's EDMA and MME blocks). A constant
// +40*dcode stride is only right for dcore0 -> dcore1.
constexpr uint32_t gaudi2_tpc_qid(uint32_t tpc_index, uint32_t stream = 0) {
    if (tpc_index >= GAUDI2_NUM_TPCS) {
        return GAUDI2_QID_CPU_PQ;  // invalid; callers must bounds-check first
    }
    if (tpc_index == GAUDI2_NUM_TPCS - 1) {
        return GAUDI2_QID_DCORE0_TPC_6_0 + stream;
    }
    constexpr uint32_t block_start[4] = { GAUDI2_QID_DCORE0_TPC_0_0, GAUDI2_QID_DCORE1_TPC_0_0,
                                          GAUDI2_QID_DCORE2_TPC_0_0, GAUDI2_QID_DCORE3_TPC_0_0 };
    const uint32_t     dcore    = tpc_index / GAUDI2_TPC_PER_DCORE;
    const uint32_t     instance = tpc_index % GAUDI2_TPC_PER_DCORE;
    return block_start[dcore] + instance * GAUDI2_PQ_PER_QMAN + stream;
}

// PDMA queue id: channel c (0..3), stream s (0..3) — PDMA_0_0 = 0, ch1 = 4.
constexpr uint32_t gaudi2_pdma_qid(uint32_t channel, uint32_t stream = 0) {
    return GAUDI2_QID_PDMA_0_0 + channel * GAUDI2_PQ_PER_QMAN + stream;
}

} // namespace ggml::gaudi
