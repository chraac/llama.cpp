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
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

// gaudi-ecb-list.h — ECB list + dispatch-program builders for the scal-ccb
// transport (plan §H3c.2 item 2). Pure byte builders: no allocation, no
// device access, no arming — every argument is an explicit value, so
// tests/test-gaudi-ecb-list.cpp pins byte-exact output.
//
// Shape of one launch (all facts from Intel_Gaudi3_Software, MIT):
//
//   dynamic list (core mem, 0x100 apart from the static list)
//     LIST_SIZE(128, topology_start) + NOP(pad)
//   static list (core mem)
//     LIST_SIZE(128, topology_start) + STATIC_DESC_V2(cb) + NOP(pad)
//   scheduler ring program
//     UPDATE_RECIPE_BASE_V2 { base[0] = CB device VA, group = TPC }
//     DISPATCH_COMPUTE_ECB_LIST_V3 { group, dyn core addr, static offset }
//
// The engine ARC then fetches `recipe_base[0] + addr_offset` over PCIe and
// pushes those QMAN bytes into the TPC's CQ — the same CB the sched-ARC
// transport submits directly today, so the packet layer is unchanged.
//
// Reference: synapse/tests/utils/test_dummy_recipe.cpp
// createSingleValidEcbList() — the "minimal valid ECB list" recipe, and
// scal/src/infra/packets/common/sched_pkts.cpp for the field math.

#pragma once

#include <cstdint>

#include "gaudi-arc-cmds.h"  // CPU_ID_* live next to the other transports' tables
#include "vendor/scal/gaudi2_stream_pkts.h"

namespace ggml::gaudi::ecb {

// ---------------------------------------------------------------------------
// ECB lists
// ---------------------------------------------------------------------------

// One "push this QMAN command buffer into the engine's CQ" command.
struct static_desc {
    uint32_t size_bytes;   // CB payload size; STATIC_DESC_V2 field is 13 bits
    uint32_t addr_index;   // recipe base register index (0..7)
    uint32_t addr_offset;  // byte offset from recipe_base[addr_index]
    uint32_t cpu_index;    // engine ARC cpu id (CPU_ID_*); CPU_ID_ALL = broadcast
};

// A single 128-byte chunk holds LIST_SIZE(4) + descs(8 each) + trailing NOP(4):
// 15 descriptors fit exactly. Larger lists would need multi-chunk emission
// plus single_static_chunk = false; nothing in this backend needs that yet.
constexpr uint32_t MAX_STATIC_DESCS = 15;

// list_size counting the LIST_SIZE command itself (eng_pkts.cpp EngEcbSizePkt)
inline constexpr uint32_t static_list_size(uint32_t n_descs) {
    return n_descs > MAX_STATIC_DESCS ? 0u : ECB_CHUNK_SIZE;
}

// Byte size of the dynamic list (LIST_SIZE + filler NOP, one chunk).
constexpr uint32_t DYNAMIC_LIST_SIZE = ECB_CHUNK_SIZE;

// Build a one-chunk static ECB list. `out` must be 4-byte aligned; returns
// the written byte count (0 on error). Follows the reference exactly:
// LIST_SIZE carries yield + topology_start, the chunk's trailing NOP does NOT
// carry switch_cq for a single-chunk list (createSingleValidEcbList only sets
// it on chunks >= 1; the single-chunk shape is what synapse's own tests run).
uint32_t build_static_ecb_list(uint8_t * out, uint32_t out_capacity, const static_desc * descs, uint32_t n_descs);

// Build the dynamic ECB list that the dispatch points at. It carries no
// commands of its own — the engine FW only needs a valid LIST_SIZE header to
// locate/validate the pair.
uint32_t build_dynamic_ecb_list(uint8_t * out, uint32_t out_capacity);

// ---------------------------------------------------------------------------
// scheduler ring program
// ---------------------------------------------------------------------------

// One dispatch to one engine group. All addresses explicitly supplied by the
// caller (core addrs are 32-bit ARC addresses; recipe_base is a 64-bit device
// VA fetched by QMAN HW).
//
// h292: `barriers.present != 0` splices the two scheduler barrier packets in
// scal's order (UPDATE_RECIPE_BASE_V2, ALLOC_BARRIER_V2,
// DISPATCH_COMPUTE_ECB_LIST_V3, DISPATCH_BARRIER). present == 0 reproduces
// today's 28-byte program byte for byte (pinned by test-gaudi-ecb-list).
struct alloc_barrier {
    // sched_arc_cmd_alloc_barrier_v2_t dword0 bit fields
    uint32_t comp_group_index = 0;      // 4 bits
    uint32_t target_value = 0;          // 14 bits
    uint32_t rel_so_set = 0;            // 1 bit
    uint32_t allocate_so_set = 0;       // 1 bit
    uint32_t b2b_exec_with_no_fence = 0;// 1 bit
    uint32_t num_engine_group_type = 0; // 4 bits
    uint32_t engine_group_type[4] = {}; // dword1, four bytes
};

struct dispatch_barrier {
    // sched_arc_cmd_dispatch_barrier_t dword0 bit fields
    uint32_t watchdog = 0;              // 15 bits, watch_dog_sig_value
    uint32_t num_engine_group_type = 0; // 8 bits
    uint32_t engine_group_type[4] = {}; // dword1, four bytes
};

// Both packets are two dwords: one bit-field word + engine_group_type[4].
constexpr uint32_t ALLOC_BARRIER_V2_WORDS  = 2;
constexpr uint32_t DISPATCH_BARRIER_WORDS = 2;

// Write one ALLOC_BARRIER_V2 (8 B). Returns the bytes written, 0 on error.
uint32_t build_alloc_barrier_v2(uint8_t * out, uint32_t out_capacity, const alloc_barrier & a);

// Write one DISPATCH_BARRIER (8 B). Returns the bytes written, 0 on error.
uint32_t build_dispatch_barrier(uint8_t * out, uint32_t out_capacity, const dispatch_barrier & d);

struct barrier_cfg {
    uint32_t present = 0;  // 0 = today's UPDATE+DISPATCH program
    alloc_barrier alloc;
    dispatch_barrier dispatch;
};

struct compute_launch {
    uint64_t recipe_base;             // where the engine fetches the CB from
    uint32_t recipe_base_index;       // recipe base register (0..7)
    uint32_t engine_group;            // SCHED_GROUP_*, e.g. SCHED_GROUP_TPC_COMPUTE
    uint32_t dynamic_list_core_addr;  // 256-byte aligned
    uint32_t static_list_core_addr;   // >= dynamic, 256-byte apart
    uint32_t static_list_bytes;
    uint32_t dynamic_list_bytes;
    barrier_cfg barriers;             // h292: all-zero = no barrier packets
};

// UPDATE_RECIPE_BASE_V2 (one address) + DISPATCH_COMPUTE_ECB_LIST_V3.
constexpr uint32_t LAUNCH_PROGRAM_SIZE =
    (SCHED_PKT_UPDATE_RECIPE_HEADER_WORDS + 2) * 4 + SCHED_PKT_DISPATCH_ECB_LIST_WORDS * 4;  // 16 + 12
// h292: the same program with the two barrier packets spliced in (44 B).
constexpr uint32_t LAUNCH_PROGRAM_BARRIER_SIZE =
    LAUNCH_PROGRAM_SIZE + (ALLOC_BARRIER_V2_WORDS + DISPATCH_BARRIER_WORDS) * 4;

// Writes the ring program; returns its byte size (0 on error). `out` must be
// 4-byte aligned. The pair is 28 bytes, so a caller keeping all commands
// inside one 256-byte FW window has ample room.
uint32_t build_compute_launch(uint8_t * out, uint32_t out_capacity, const compute_launch & launch);

// ---------------------------------------------------------------------------
// h292 — engine ARC cpu id -> scal scheduler group
//
// The ccb-ring packets name the scal/SCHED_GROUP_* numbering, not the BFM
// ENG_GROUP_* (they agree for MME and TPC and differ for PDMA, which this
// backend does not dispatch). The TPC range includes ARC30, the isolated 25th
// TPC (gaudi2_queue_to_arc_cpu(qid 44)); the MME range is ARC31/32
// (dcore0/dcore2 engine QMANs). Everything else — PDMA, EDMA, the MME-slave
// Scheduler ARCs 4/5 — is not a launch target of this transport.
constexpr uint32_t SCHED_GROUP_NONE = 0xFFFFFFFFu;

inline uint32_t sched_group_for_arc_cpu(uint32_t cpu) {
    if (cpu == CPU_ID_MME_QMAN_ARC0 || cpu == CPU_ID_MME_QMAN_ARC0 + 1) {
        return SCHED_GROUP_MME_COMPUTE;
    }
    if (cpu >= CPU_ID_TPC_QMAN_ARC0 && cpu <= CPU_ID_TPC_QMAN_ARC24) {
        return SCHED_GROUP_TPC_COMPUTE;
    }
    return SCHED_GROUP_NONE;
}


}  // namespace ggml::gaudi::ecb
