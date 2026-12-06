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
// at /usr/local/include/drm; extracted 2026-10-23 — see h3-oracle-notes.md
// §4): 4 streams per engine queue (NUM_OF_PQ_PER_QMAN), TPC stride 4 within a
// dcore, and per-dcore EDMA/MME/TPC blocks at the starts below (the dcore
// stride is 0x38 qids but each block is a different size, so the per-dcore
// starts are tabulated, not derived).

#pragma once

#include <cstdint>

namespace ggml::gaudi {

constexpr uint32_t GAUDI2_QID_PDMA_0_0          = 0;   // copy channel: first user-owned PDMA
constexpr uint32_t GAUDI2_QID_DCORE0_EDMA_0_0   = 8;
constexpr uint32_t GAUDI2_QID_DCORE0_MME_0_0    = 16;
constexpr uint32_t GAUDI2_QID_DCORE0_TPC_0_0    = 20;  // launch queue: dcore0/tpc0/stream0
constexpr uint32_t GAUDI2_QID_DCORE0_TPC_5_0    = 40;
constexpr uint32_t GAUDI2_QID_DCORE0_TPC_6_0    = 44;  // the 25th TPC lives on dcore0
constexpr uint32_t GAUDI2_QID_DCORE1_EDMA_0_0   = 48;
constexpr uint32_t GAUDI2_QID_DCORE1_MME_0_0    = 56;  // MME-slave scheduler ARC4
constexpr uint32_t GAUDI2_QID_DCORE1_TPC_0_0    = 60;  // compute-media scheduler ARC0
constexpr uint32_t GAUDI2_QID_DCORE2_EDMA_0_0   = 84;
constexpr uint32_t GAUDI2_QID_DCORE2_MME_0_0    = 92;  // MME engine ARC (CPU 32)
constexpr uint32_t GAUDI2_QID_DCORE2_TPC_0_0    = 96;
constexpr uint32_t GAUDI2_QID_DCORE3_EDMA_0_0   = 120;
constexpr uint32_t GAUDI2_QID_DCORE3_MME_0_0    = 128; // MME-slave scheduler ARC5
constexpr uint32_t GAUDI2_QID_DCORE3_TPC_0_0    = 132;
constexpr uint32_t GAUDI2_QID_CPU_PQ            = 260;

// the scheduler ARC qmans (scal configs/gaudi2/default.json + the capture,
// oracle-notes §18): the ARC-farm schedulers ride dcore1 TPC qmans, the two
// MME-slave schedulers their own MME qmans
constexpr uint32_t GAUDI2_QID_SCHED_ARCFARM_0    = GAUDI2_QID_DCORE1_TPC_0_0 + 0;   // compute+media, arc 0
constexpr uint32_t GAUDI2_QID_SCHED_ARCFARM_1    = GAUDI2_QID_DCORE1_TPC_0_0 + 4;   // scaleout recv, arc 1
constexpr uint32_t GAUDI2_QID_SCHED_ARCFARM_2    = GAUDI2_QID_DCORE1_TPC_0_0 + 8;   // scaleout send, arc 2
constexpr uint32_t GAUDI2_QID_SCHED_ARCFARM_3    = GAUDI2_QID_DCORE1_TPC_0_0 + 12;  // gc+reduction, arc 3
constexpr uint32_t GAUDI2_QID_SCHED_DCORE1_MME   = GAUDI2_QID_DCORE1_MME_0_0;       // scaleup recv, arc 4
constexpr uint32_t GAUDI2_QID_SCHED_DCORE3_MME   = GAUDI2_QID_DCORE3_MME_0_0;       // scaleup send, arc 5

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

// h1311 A4 — inverse of gaudi2_tpc_qid for the launch stream the backend uses
// (stream 0): the linear TPC index 0..23 whose QMAN the qid names. The scal
// static descriptor's `cpu_index` is GROUP-LOCAL 0..23 (the card-proven bytes,
// record §11.206), which is exactly this index — never the global ARC id
// gaudi2_queue_to_arc_cpu(qid) returns (6..29).
//
// The isolated 25th TPC (qid 44 -> index 24) is deliberately NOT covered: the
// launcher's tpc_ids_ only ever holds 0..23 (gaudi-launch-hlthunk.cpp:6308) and
// the card-proven group-local range is 0..23. Any other qid (a non-stream-0
// launch queue, PDMA, MME, ...) also returns GAUDI2_TPC_INDEX_INVALID, so a
// caller rejects it instead of mapping it onto an engine.
constexpr uint32_t GAUDI2_TPC_INDEX_INVALID = 0xFFFFFFFFu;

constexpr uint32_t gaudi2_tpc_index_for_qid(uint32_t qid) {
    for (uint32_t t = 0; t < 24; t++) {
        if (gaudi2_tpc_qid(t, 0) == qid) {
            return t;
        }
    }
    return GAUDI2_TPC_INDEX_INVALID;
}

// PDMA queue id: channel c (0..3), stream s (0..3) — PDMA_0_0 = 0, ch1 = 4.
constexpr uint32_t gaudi2_pdma_qid(uint32_t channel, uint32_t stream = 0) {
    return GAUDI2_QID_PDMA_0_0 + channel * GAUDI2_PQ_PER_QMAN + stream;
}

// which dcore's sync manager a queue's QMAN can message (§17.2: SM-global
// writes only retire from a QMAN of the same dcore). The global QMANs
// (PDMA, CPU PQ) have no dcore SM of their own -> 4 (invalid; callers check).
constexpr uint32_t gaudi2_qid_dcore(uint32_t qid) {
    if (qid >= GAUDI2_QID_DCORE0_EDMA_0_0 && qid < GAUDI2_QID_DCORE1_EDMA_0_0) {
        return 0;
    }
    if (qid >= GAUDI2_QID_DCORE1_EDMA_0_0 && qid < GAUDI2_QID_DCORE2_EDMA_0_0) {
        return 1;
    }
    if (qid >= GAUDI2_QID_DCORE2_EDMA_0_0 && qid < GAUDI2_QID_DCORE3_EDMA_0_0) {
        return 2;
    }
    if (qid >= GAUDI2_QID_DCORE3_EDMA_0_0 && qid < GAUDI2_QID_CPU_PQ) {
        return 3;
    }
    return 4;  // PDMA/NIC/ROT/CPU: global queues
}

} // namespace ggml::gaudi
