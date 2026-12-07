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

// gaudi-arc-cmds.h — the scheduler-ARC ECB dispatch envelope (H3 rung-1 v2).
// Vendored layout facts from hl-thunk-open @ 2a06732, all SPDX-MIT:
//   - sched_arc_cmd_dispatch_static_ecb_t: tests/engines-arc
//     common/include/arc_sched_packets.h — 20 packed bytes:
//     ctl{opcode:5|predicate:5|engine_group_type:4|reserved:18} | size:u32 |
//     engine_cpu_id:u32 | addr:u64 (little-endian)
//   - CPU_ID_* values: tests/engines-arc include/gaudi2/gaudi2_arc_common_packets.h
//   - ENG_GROUP_* values: tests/hlthunk_tests.h enum dup_group_id
//   - queue→(cpu, group) rows: gaudi2_engine_arc_queue_to_cpu_id[] /
//     gaudi2_engine_arc_cpu_id_to_eng_group[] in tests/gaudi2 (ref copies
//     stashed in the builder repo, build_gaudi/hlthunk_tests_gaudi2_ref.c)
// The envelope is held as five explicit dwords (no bitfields, no packing
// attributes) so it is portable and byte-exact under the golden tests;
// provenance in h3-oracle-notes.md §11.

#pragma once

#include "gaudi-qids.h"

#include <cstdint>

namespace ggml::gaudi {

// sched ARC command opcodes (arc_sched_packets.h)
constexpr uint32_t SCHED_ARC_CMD_DISPATCH_STATIC_ECB = 0;
constexpr uint32_t SCHED_ARC_CMD_NOP                 = 1;

// engine ARC cpu ids (gaudi2_arc_common_packets.h)
constexpr uint32_t CPU_ID_SCHED_ARC0      = 0;
constexpr uint32_t CPU_ID_SCHED_ARC4      = 4;   // DCORE1_MME_0's QM ARC — a scheduler
constexpr uint32_t CPU_ID_SCHED_ARC5      = 5;   // DCORE3_MME_0's QM ARC — a scheduler
constexpr uint32_t CPU_ID_TPC_QMAN_ARC0   = 6;   // + n: ARC n owns dcore(n/6)/tpc(n%6)
constexpr uint32_t CPU_ID_TPC_QMAN_ARC24  = 30;  // the isolated 25th TPC
constexpr uint32_t CPU_ID_MME_QMAN_ARC0   = 31;  // DCORE0_MME_0
constexpr uint32_t CPU_ID_MME_QMAN_ARC1   = 32;  // DCORE2_MME_0 (dcore1/3 are schedulers)
constexpr uint32_t CPU_ID_EDMA_QMAN_ARC0  = 33;  // + n: dcore(n/2) edma(n%2)
constexpr uint32_t CPU_ID_PDMA_QMAN_ARC0  = 41;  // PDMA_0 channels
constexpr uint32_t CPU_ID_PDMA_QMAN_ARC1  = 42;  // PDMA_1 channels
constexpr uint32_t CPU_ID_ALL             = 0xFE;  // broadcast to every engine ARC
constexpr uint32_t CPU_ID_INVALID         = 0xFF;  // no engine ARC acts

// engine group types (hlthunk_tests.h dup_group_id) — the scheduler broadcasts
// each envelope to every ARC of the group; only the cpu_id match acts on it
constexpr uint32_t ENG_GROUP_MME_COMPUTE  = 0;
constexpr uint32_t ENG_GROUP_TPC_COMPUTE  = 1;
constexpr uint32_t ENG_GROUP_EDMA_COMPUTE = 2;
constexpr uint32_t ENG_GROUP_PDMA_TX_CMD  = 8;  // PDMA command-submission group
constexpr uint32_t ENG_GROUP_INVALID      = 0xFFFFFFFF;  // not a real group

// struct sched_arc_cmd_dispatch_static_ecb_t as five little-endian dwords:
//   dword0: opcode:5 | predicate:5 | engine_group_type:4 | reserved:18
//   dword1: size          — payload bytes of the ECB (our user CB)
//   dword2: engine_cpu_id — the one ARC in the group that acts
//   dword3/4: addr        — device VA of the ECB (u64, LE)
struct sched_arc_dispatch_cmd {
    uint32_t dword[5];

    uint32_t opcode() const { return dword[0] & 0x1F; }
    uint32_t predicate() const { return (dword[0] >> 5) & 0x1F; }
    uint32_t engine_group_type() const { return (dword[0] >> 10) & 0xF; }
    uint32_t size() const { return dword[1]; }
    uint32_t engine_cpu_id() const { return dword[2]; }
    uint64_t addr() const { return (uint64_t) dword[3] | ((uint64_t) dword[4] << 32); }
} __attribute__ ((aligned(4), __packed__));
static_assert(sizeof(sched_arc_dispatch_cmd) == 20, "envelope must match the 20-byte packed vendor struct");

inline sched_arc_dispatch_cmd make_sched_arc_dispatch_cmd(uint64_t addr, uint32_t size, uint32_t engine_cpu_id,
                                                          uint32_t engine_group_type) {
    sched_arc_dispatch_cmd c{};
    c.dword[0] = (SCHED_ARC_CMD_DISPATCH_STATIC_ECB & 0x1F) | ((0u & 0x1F) << 5) |  // predicate 0
                 ((engine_group_type & 0xF) << 10);
    c.dword[1] = size;
    c.dword[2] = engine_cpu_id;
    c.dword[3] = (uint32_t) (addr & 0xFFFFFFFFull);
    c.dword[4] = (uint32_t) (addr >> 32);
    return c;
}

// queue id -> engine ARC cpu id (gaudi2_engine_arc_queue_to_cpu_id rows for
// the TPC and PDMA queues this backend uses; other engine classes return
// GAUDI2_ARC_CPU_INVALID and callers must reject them)
constexpr uint32_t GAUDI2_ARC_CPU_INVALID = 0xFF;

constexpr uint32_t gaudi2_queue_to_arc_cpu(uint32_t qid) {
    // PDMA block: channels 0-3 (PDMA_0) -> ARC41, channels 4-7 (PDMA_1) -> ARC42
    if (qid < GAUDI2_QID_DCORE0_EDMA_0_0) {
        return CPU_ID_PDMA_QMAN_ARC0 + (qid >= 4 ? 1 : 0);
    }
    // TPC block: dcore0 starts at qid 20 (4 qids per TPC, 6 per dcore,
    // dcore stride 40); the 25th TPC (dcore0/tpc6) sits at qid 44
    if (qid >= GAUDI2_QID_DCORE0_TPC_0_0 && qid <= GAUDI2_QID_DCORE0_TPC_6_0 + 3) {
        const uint32_t tpc_local = (qid - GAUDI2_QID_DCORE0_TPC_0_0) / GAUDI2_PQ_PER_QMAN;
        if (tpc_local <= 5) {
            return CPU_ID_TPC_QMAN_ARC0 + tpc_local;  // dcore0: ARC6..ARC11
        }
        return CPU_ID_TPC_QMAN_ARC24;  // qid 44 block: the isolated TPC
    }
    if (qid >= GAUDI2_QID_DCORE1_TPC_0_0 && qid < GAUDI2_QID_DCORE1_TPC_0_0 + GAUDI2_PQ_PER_QMAN * GAUDI2_TPC_PER_DCORE) {
        const uint32_t rel = qid - GAUDI2_QID_DCORE1_TPC_0_0;
        // dcore1 TPCs -> ARC12..ARC17
        return CPU_ID_TPC_QMAN_ARC0 + GAUDI2_TPC_PER_DCORE + rel / GAUDI2_PQ_PER_QMAN;
    }
    // dcore2 (qid 96) and dcore3 (qid 132) TPC blocks -> ARC18..23 and ARC24..29
    if (qid >= GAUDI2_QID_DCORE2_TPC_0_0 && qid < GAUDI2_QID_DCORE2_TPC_0_0 + GAUDI2_PQ_PER_QMAN * GAUDI2_TPC_PER_DCORE) {
        return CPU_ID_TPC_QMAN_ARC0 + 2 * GAUDI2_TPC_PER_DCORE +
               (qid - GAUDI2_QID_DCORE2_TPC_0_0) / GAUDI2_PQ_PER_QMAN;
    }
    if (qid >= GAUDI2_QID_DCORE3_TPC_0_0 && qid < GAUDI2_QID_DCORE3_TPC_0_0 + GAUDI2_PQ_PER_QMAN * GAUDI2_TPC_PER_DCORE) {
        return CPU_ID_TPC_QMAN_ARC0 + 3 * GAUDI2_TPC_PER_DCORE +
               (qid - GAUDI2_QID_DCORE3_TPC_0_0) / GAUDI2_PQ_PER_QMAN;
    }
    // MME blocks: dcore0 -> ARC31 (engine), dcore2 -> ARC32 (engine); the
    // dcore1/dcore3 MME QM ARCs are the slave schedulers ARC4/ARC5
    if (qid >= GAUDI2_QID_DCORE0_MME_0_0 && qid < GAUDI2_QID_DCORE0_MME_0_0 + GAUDI2_PQ_PER_QMAN) {
        return CPU_ID_MME_QMAN_ARC0;
    }
    if (qid >= GAUDI2_QID_DCORE1_MME_0_0 && qid < GAUDI2_QID_DCORE1_MME_0_0 + GAUDI2_PQ_PER_QMAN) {
        return CPU_ID_SCHED_ARC4;
    }
    if (qid >= GAUDI2_QID_DCORE2_MME_0_0 && qid < GAUDI2_QID_DCORE2_MME_0_0 + GAUDI2_PQ_PER_QMAN) {
        return CPU_ID_MME_QMAN_ARC1;
    }
    if (qid >= GAUDI2_QID_DCORE3_MME_0_0 && qid < GAUDI2_QID_DCORE3_MME_0_0 + GAUDI2_PQ_PER_QMAN) {
        return CPU_ID_SCHED_ARC5;
    }
    // EDMA blocks: 2 engines per dcore, 4 qids each (dcore0..3 starts below)
    {
        constexpr uint32_t edma_start[4] = { GAUDI2_QID_DCORE0_EDMA_0_0, GAUDI2_QID_DCORE1_EDMA_0_0,
                                             GAUDI2_QID_DCORE2_EDMA_0_0, GAUDI2_QID_DCORE3_EDMA_0_0 };
        for (uint32_t d = 0; d < 4; d++) {
            if (qid >= edma_start[d] && qid < edma_start[d] + 2 * GAUDI2_PQ_PER_QMAN) {
                return CPU_ID_EDMA_QMAN_ARC0 + 2 * d +
                       (qid - edma_start[d]) / GAUDI2_PQ_PER_QMAN;
            }
        }
    }
    return GAUDI2_ARC_CPU_INVALID;
}

// engine ARC cpu id -> broadcast group (gaudi2_engine_arc_cpu_id_to_eng_group)
constexpr uint32_t gaudi2_arc_cpu_to_eng_group(uint32_t cpu_id) {
    if (cpu_id >= CPU_ID_TPC_QMAN_ARC0 && cpu_id < CPU_ID_TPC_QMAN_ARC24) {
        return ENG_GROUP_TPC_COMPUTE;
    }
    if (cpu_id == CPU_ID_MME_QMAN_ARC0 || cpu_id == CPU_ID_MME_QMAN_ARC0 + 1) {
        return ENG_GROUP_MME_COMPUTE;
    }
    if (cpu_id >= CPU_ID_EDMA_QMAN_ARC0 && cpu_id < CPU_ID_PDMA_QMAN_ARC0) {
        return ENG_GROUP_EDMA_COMPUTE;
    }
    if (cpu_id == CPU_ID_PDMA_QMAN_ARC0 || cpu_id == CPU_ID_PDMA_QMAN_ARC1) {
        return ENG_GROUP_PDMA_TX_CMD;
    }
    return ENG_GROUP_INVALID;  // isolated TPC (ARC24) and friends
}

} // namespace ggml::gaudi
