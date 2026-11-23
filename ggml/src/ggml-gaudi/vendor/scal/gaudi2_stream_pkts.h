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

// vendor/scal/gaudi2_stream_pkts.h — the production scal stream protocol
// (H3c: ccb rings + sched packets + engine ECB lists). Layout facts vendored
// from Intel_Gaudi3_Software, all SPDX-MIT (see vendor/LICENSES.md):
//
//   qman_fw/engines-arc/include/gaudi2_arc_host_packets.h   — ccb_t,
//       sched_registers_t (DCCM layout of the scheduler ARC), canary values
//   qman_fw/engines-arc/include/gaudi2_arc_sched_packets.h  — the scheduler
//       command set that lives in the ccb ring
//   qman_fw/engines-arc/include/gaudi2_arc_eng_packets.h    — the engine ECB
//       list command set (what the engine ARCs consume)
//   qman_fw/engines-arc/include/gaudi2_arc_common_packets.h — CPU_ID_*,
//       SCHED_ARC_MAX_STREAMS, engine types
//   scal/include/scal.h                                     — engine group
//       types (ScalComputeGroups)
//   scal/src/platform/gaudi2/{scal_rt_gaudi2.cpp,scal_init_gaudi2.cpp} —
//       registration (setStreamBuffer), PI doorbell (streamSubmit), memory
//       extension/region scheme
//   scal/src/infra/packets/common/{sched,eng}_pkts.cpp + synapse
//       tests/utils/test_dummy_recipe.cpp — field semantics of the builders
//   specs/gaudi2/asic_reg/arc_farm_arc0_*_regs.h — AUX/ACP block addresses
//
// As in gaudi-arc-cmds.h the wire formats are held as explicit dwords (no
// bitfields) so they are portable and byte-exact under the golden tests.
// Field-by-field evidence: h3-oracle-notes.md §13.

#pragma once

#include <cstdint>

namespace ggml::gaudi {

// ---------------------------------------------------------------------------
// device geometry
// ---------------------------------------------------------------------------

// ARC core address space is carved into 256 MB "memory extension" regions;
// a pool's low 32 address bits select the region (scal_init_gaudi2.cpp:
// c_core_memory_extension_range_size, region[] = deviceBase & ~0xFFFFFFF).
constexpr uint32_t CORE_MEMORY_EXTENSION_RANGE_SIZE = 0x10000000;

// MemoryExtensionRange (scal_base.h): the core address of each region.
// scal's "host_shared" pool uses region_base 9, i.e. the PCIe window — host
// memory mapped into the device MMU is addressed by the ARCs at 0x9xxxxxxx.
constexpr uint32_t CORE_REGION_HBM0 = 0x40000000;
constexpr uint32_t CORE_REGION_HBM1 = 0x50000000;
constexpr uint32_t CORE_REGION_HBM2 = 0x60000000;
constexpr uint32_t CORE_REGION_HBM3 = 0x70000000;
constexpr uint32_t CORE_REGION_PCI  = 0x90000000;  // host_shared (region_base 9)

// device VA window the driver reserves for host memory reachable by the ARCs
// (RESERVED_VA_RANGE_FOR_ARC_ON_HOST{,_HPAGE}_START). scal maps the host pool
// with hint = this base + the pool's low 32 bits and asserts addr == hint.
constexpr uint64_t ARC_HOST_WINDOW_HPAGE = 0xFFF0F80000000000ull;
constexpr uint64_t ARC_HOST_WINDOW       = 0xFFF0780000000000ull;

// scheduler ARC0 (ARCFARM_0) blocks, as device addresses (hl-thunk
// gaudi2_blocks.h; mappable through hlthunk_get_hw_block in debug mode)
constexpr uint64_t ARC0_AUX_BASE       = 0x1000007FFCE88000ull;
constexpr uint64_t ARC0_DCCM0_BASE     = 0x1000007FFCE90000ull;
constexpr uint64_t ARC0_ACP_ENG_BASE   = 0x1000007FFCE8F000ull;
constexpr uint32_t ARC0_ACP_PI_REG_0   = 0x4E8F000;  // mmARC_FARM_ARC0_ACP_ENG_ACP_PI_REG_0
constexpr uint32_t ARC0_AUX_PCIE_LSB   = 0x4E88138;  // mmARC_FARM_ARC0_AUX_PCIE_LSB_ADDR
constexpr uint32_t ARC0_AUX_PCIE_MSB   = 0x4E8813C;  // mmARC_FARM_ARC0_AUX_PCIE_MSB_ADDR
constexpr uint32_t ARC0_AUX_BASE_ADDR  = 0x4E88000;  // mmARC_FARM_ARC0_AUX_BASE
constexpr uint32_t ARC0_ACP_BLOCK_SIZE = 0x1000;     // *_ACP_ENG_MAX_OFFSET

// ---------------------------------------------------------------------------
// sched_registers_t — the scheduler ARC0 DCCM layout (host_packets.h).
// All offsets are dword offsets from the DCCM base.
// ---------------------------------------------------------------------------

constexpr uint32_t SCHED_ARC_MAX_STREAMS   = 32;
constexpr uint32_t CCB_T_DWORDS            = 3;   // ccb_addr, ccb_size, ccb_ctxt_dccm_offset
constexpr uint32_t SCHED_REG_CANARY        = SCHED_ARC_MAX_STREAMS * CCB_T_DWORDS * 4;  // 0x180
constexpr uint32_t SCHED_REG_HEARTBEAT     = SCHED_REG_CANARY + 4;     // 0x184
constexpr uint32_t SCHED_REG_SCHED_TYPE    = SCHED_REG_CANARY + 8;     // 0x188
constexpr uint32_t SCHED_REG_LAST_SOSET    = SCHED_REG_CANARY + 12;    // 0x18C
constexpr uint32_t SCHED_REG_ASSERT_CODE   = SCHED_REG_CANARY + 16;    // 0x190
constexpr uint32_t SCHED_REG_EXCEPTION     = SCHED_REG_CANARY + 20;    // 0x194
constexpr uint32_t SCHED_REG_CHECKPOINT_IX = SCHED_REG_CANARY + 24;    // 0x198
constexpr uint32_t SCHED_REG_CHECKPOINT    = SCHED_REG_CANARY + 28;    // 0x19C
constexpr uint32_t SCHED_MAX_CHECKPOINTS   = 256;
constexpr uint32_t SCHED_REG_DCCM_BYTES    = SCHED_REG_CHECKPOINT + SCHED_MAX_CHECKPOINTS * 4;  // 0x59C

// SCAL_INIT_COMPLETED (arc_common_packets.h) — SCAL writes it into `canary`
// to tell the firmware initialization is done and post-init may run. The FW
// never writes it back.
constexpr uint32_t SCAL_INIT_COMPLETED = 0x00010000;

// ccb ring geometry (host_packets.h): the FW DMAs the new ring window into a
// staging buffer of SCAL_ARC_CCB_STREAM_BUFF_SIZE*2 bytes; no single sched
// command may cross a SCAL_ARC_CCB_STREAM_BUFF_SIZE boundary.
constexpr uint32_t SCHED_ARC_CCB_STREAM_BUFF_SIZE = 256;

// The smallest ring the firmware accepts (setStreamBuffer): >= 2^16, power of
// two, <= 2^24, 128-byte aligned (ccb_t::ccb_addr).
constexpr uint32_t CCB_MIN_SIZE      = 0x10000;  // 64 KB
constexpr uint32_t CCB_ADDR_ALIGN    = 128;
constexpr uint32_t CCB_DEFAULT_STREAM_ID = 31;   // last user stream — avoids synapse's low ids

// ccb_t field offsets (host side: `sched_registers_t.ccb[id]`)
constexpr uint32_t CCB_FIELD_ADDR   = 0;
constexpr uint32_t CCB_FIELD_SIZE   = 4;
constexpr uint32_t CCB_FIELD_CTXT   = 8;

// per-stream PI doorbell: ACP block + 4 * stream id (scal_init_gaudi2.cpp:
// `stream.pi = (uint32_t*)acpHostAddress + stream.id`)
constexpr uint32_t ACP_PI_REG_STRIDE = 4;

// offset of PI(id) inside the ACP block mapping (base = ACP_PI_REG_0)
constexpr uint32_t acp_pi_block_offset(uint32_t stream_id) {
    return stream_id * ACP_PI_REG_STRIDE;
}

// the same register in LBW (host-mmio) space — for a debugfs/mmio write path
constexpr uint32_t acp_pi_reg_offset(uint32_t stream_id) {
    return ARC0_ACP_PI_REG_0 + acp_pi_block_offset(stream_id);
}

// PI is in ring bytes for gaudi2 (scal streamSubmit divides by
// submission_alignment = ccb_size >> 16, which is 1 for a 64 KB ring).
constexpr uint32_t ccb_pi_unit(uint32_t ccb_size) {
    return ccb_size >> 16;
}

// ---------------------------------------------------------------------------
// scheduler ring command opcodes (gaudi2_arc_sched_packets.h,
// enum sched_compute_arc_cmd_opcode_t)
// ---------------------------------------------------------------------------

constexpr uint32_t SCHED_CMD_FENCE_WAIT                  = 0;
constexpr uint32_t SCHED_CMD_LBW_WRITE                   = 1;
constexpr uint32_t SCHED_CMD_LBW_BURST_WRITE             = 2;
constexpr uint32_t SCHED_CMD_DISPATCH_BARRIER            = 3;
constexpr uint32_t SCHED_CMD_FENCE_INC_IMMEDIATE         = 4;
constexpr uint32_t SCHED_CMD_NOP                         = 5;
constexpr uint32_t SCHED_CMD_ALLOC_BARRIER_V2            = 6;
constexpr uint32_t SCHED_CMD_DISPATCH_COMPUTE_ECB_LIST_V3 = 7;
constexpr uint32_t SCHED_CMD_PDMA_BATCH_TRANSFER         = 8;
constexpr uint32_t SCHED_CMD_UPDATE_RECIPE_BASE_V2       = 9;
constexpr uint32_t SCHED_CMD_LBW_READ                    = 10;
constexpr uint32_t SCHED_CMD_MEM_FENCE                   = 11;

// engine ECB list command types (gaudi2_arc_eng_packets.h, enum ECB_CMD_*)
//
// h824 — this is the OLD enum revision. Intel's native-runtime patch inserts
// SCHED_DMA_V2 = 4 and shifts the rest, so the FW the card runs decodes
// STATIC_DESC_V2 = 5 and SFG = 6. Do NOT change these values (code and the
// byte records depend on them); the FW-faithful spelling lives alongside the
// seam as ggml::gaudi::ecb::kStaticDescV2Fw (= 5) / kSfgFw (= 6) in
// gaudi-ecb-list.h.
constexpr uint32_t ECB_CMD_LIST_SIZE      = 0;
constexpr uint32_t ECB_CMD_NOP            = 1;
constexpr uint32_t ECB_CMD_WD_FENCE_AND_EXE = 2;
constexpr uint32_t ECB_CMD_SCHED_DMA      = 3;
constexpr uint32_t ECB_CMD_STATIC_DESC_V2 = 4;
constexpr uint32_t ECB_CMD_SFG            = 5;
constexpr uint32_t ECB_CMD_RESET_SOSET    = 6;

// ECB list chunk geometry. `static_ecb_list_offset`,
// `static_ecb_list_eng_offset` and `dynamic_ecb_list_addr_256` are all in
// units of these (sched_pkts.cpp DispatchComputeEcbListPkt::buildScal >> 8).
constexpr uint32_t STATIC_COMPUTE_ECB_LIST_BUFF_SIZE  = 256;
constexpr uint32_t DYNAMIC_COMPUTE_ECB_LIST_BUFF_SIZE = 256;

// The engine FW consumes an ECB list in 128-byte chunks; the LAST chunk's
// trailing NOP carries switch_cq (test_dummy_recipe.cpp
// createSingleValidEcbList — the reference minimal valid list).
constexpr uint32_t ECB_CHUNK_SIZE = 0x80;

// ---------------------------------------------------------------------------
// engine group types (scal.h enum ScalComputeGroups) — the
// `engine_group_type` field of the sched packets
// ---------------------------------------------------------------------------

constexpr uint32_t SCHED_GROUP_MME_COMPUTE       = 0;
constexpr uint32_t SCHED_GROUP_TPC_COMPUTE       = 1;
constexpr uint32_t SCHED_GROUP_EDMA_COMPUTE      = 2;
constexpr uint32_t SCHED_GROUP_RTR_COMPUTE       = 3;
constexpr uint32_t SCHED_GROUP_PDMA_TX_CMD       = 4;
constexpr uint32_t SCHED_GROUP_PDMA_TX_DATA      = 5;
constexpr uint32_t SCHED_GROUP_PDMA_RX           = 6;
constexpr uint32_t SCHED_GROUP_PDMA_RX_DEBUG     = 7;
constexpr uint32_t SCHED_GROUP_PDMA_DEV2DEV_DEBUG = 8;
constexpr uint32_t SCHED_GROUP_CME               = 9;

// ---------------------------------------------------------------------------
// engine ARC cpu ids live in gaudi-arc-cmds.h (same vendor header, shared by
// every transport so a cpu id can never mean two things). This header stays
// free of repo includes; include gaudi-arc-cmds.h where CPU_ID_* is needed.
// ---------------------------------------------------------------------------

// NOTE on engine groups: the SCHED_GROUP_* values below are the scal /
// scheduler-firmware numbering (scal.h ScalComputeGroups). gaudi-arc-cmds.h
// carries ENG_GROUP_* from the BFM test header's dup_group_id enum, which
// agrees for MME/TPC/EDMA but numbers PDMA_TX_CMD 8 there vs. 4 here. The
// ccb-ring packets below always use the SCHED_GROUP_* values.

// recipe base register indices (arc_fw_recipe_indices_t). 0..6 are free for
// static/dynamic descriptors, 7 holds the GC-supplied TPC NOP kernel.
constexpr uint32_t RECIPE_IDX_PATCHING = 0;
constexpr uint32_t RECIPE_IDX_EXECUTE  = 1;
constexpr uint32_t RECIPE_IDX_DYNAMIC  = 2;
constexpr uint32_t RECIPE_IDX_NOP_KERNEL = 7;
constexpr uint32_t SCHED_CMD_UPDATE_RECIPE_MAX_ENG_GROUPS = 4;

// ---------------------------------------------------------------------------
// sched packet: NOP (sched_arc_cmd_nop_t) — 4 bytes + padding_count dwords
// ---------------------------------------------------------------------------

constexpr uint32_t SCHED_PKT_NOP_WORDS = 1;

inline uint32_t sched_nop_word(uint32_t padding_dwords) {
    return (SCHED_CMD_NOP & 0x1F) | ((padding_dwords & 0x7FFFFFFu) << 5);
}

// ---------------------------------------------------------------------------
// sched packet: UPDATE_RECIPE_BASE_V2 (sched_arc_cmd_update_recipe_base_v2_t)
//   dword0: opcode:5 | num_recipe_addrs:3 | num_engine_group_type:8 |
//           recipe_base_indices:16 (4 bits per entry, entry i at bit 4i)
//   dword1: engine_group_type[0..3] (bytes)
//   dword2..: u64 recipe base addresses (LE), num_recipe_addrs of them
// ---------------------------------------------------------------------------

constexpr uint32_t SCHED_PKT_UPDATE_RECIPE_HEADER_WORDS = 2;
constexpr uint32_t MAX_RECIPE_BASES = 4;

inline uint32_t sched_update_recipe_base_words(uint32_t num_addrs) {
    return SCHED_PKT_UPDATE_RECIPE_HEADER_WORDS + num_addrs * 2;
}

// writes the packet, returns its size in bytes (0 when num_addrs > 4)
inline uint32_t sched_write_update_recipe_base(uint8_t * p, const uint64_t * addrs, const uint8_t * indices,
                                               uint32_t num_addrs, uint32_t num_groups, const uint8_t * groups) {
    if (p == nullptr || num_addrs > MAX_RECIPE_BASES || num_groups > SCHED_CMD_UPDATE_RECIPE_MAX_ENG_GROUPS) {
        return 0;
    }
    uint32_t * w = reinterpret_cast<uint32_t *>(p);
    uint32_t   indices_word = 0;
    for (uint32_t i = 0; i < num_addrs; i++) {
        indices_word |= (uint32_t) (indices[i] & 0xF) << (4 * i);
    }
    uint32_t groups_word = 0;
    for (uint32_t i = 0; i < num_groups && i < 4; i++) {
        groups_word |= (uint32_t) groups[i] << (8 * i);
    }
    w[0] = (SCHED_CMD_UPDATE_RECIPE_BASE_V2 & 0x1F) | ((num_addrs & 0x7) << 5) | ((num_groups & 0xFF) << 8) |
           (indices_word << 16);
    w[1] = groups_word;
    for (uint32_t i = 0; i < num_addrs; i++) {
        w[2 + 2 * i] = (uint32_t) (addrs[i] & 0xFFFFFFFFull);
        w[3 + 2 * i] = (uint32_t) (addrs[i] >> 32);
    }
    return sched_update_recipe_base_words(num_addrs) * 4;
}

// ---------------------------------------------------------------------------
// sched packet: DISPATCH_COMPUTE_ECB_LIST_V3 (12 bytes)
//   dword0: opcode:5 | reserved:2 | cmpt_stream_index:2 | use_gc_nop:1 |
//           engine_group_type:4 | single_static_chunk:1 |
//           single_dynamic_chunk:1 | reserved:16
//   dword1: static_ecb_list_offset:16 | static_ecb_list_eng_offset:16
//   dword2: reserved:8 | dynamic_ecb_list_addr_256:24
// Offsets/addresses are in units of 256 bytes (values are >> 8).
// ---------------------------------------------------------------------------

constexpr uint32_t SCHED_PKT_DISPATCH_ECB_LIST_WORDS = 3;

inline uint32_t sched_dispatch_ecb_list_word0(uint32_t engine_group, bool single_static_chunk,
                                              bool single_dynamic_chunk, uint32_t cmpt_stream_index,
                                              bool use_gc_nop) {
    return (SCHED_CMD_DISPATCH_COMPUTE_ECB_LIST_V3 & 0x1F) | ((cmpt_stream_index & 0x3) << 7) |
           ((use_gc_nop ? 1u : 0u) << 9) | ((engine_group & 0xF) << 10) |
           ((single_static_chunk ? 1u : 0u) << 14) | ((single_dynamic_chunk ? 1u : 0u) << 15);
}

inline uint32_t sched_dispatch_ecb_list_word1(uint32_t static_list_offset, uint32_t static_list_eng_offset) {
    return ((static_list_offset >> 8) & 0xFFFF) | (((static_list_eng_offset >> 8) & 0xFFFF) << 16);
}

inline uint32_t sched_dispatch_ecb_list_word2(uint32_t dynamic_list_core_addr) {
    // h627: the wire position is bits 8..31. The packet declares `reserved2:8`
    // BEFORE `dynamic_ecb_list_addr_256:24` (gaudi2_arc_sched_packets.h:241-248)
    // and scal's writer assigns `pkt.dynamic_ecb_list_addr_256 = addr >> 8`
    // (sched_pkts.cpp:107), so the emitted dword is (addr >> 8) << 8. The old
    // low-24 form contradicted that, and it was carried by every backend MME
    // submit that never fetched. Both proven carriers (h402 `append_launch`,
    // h495 arm B) emit the high-24 form.
    return ((dynamic_list_core_addr >> 8) & 0xFFFFFF) << 8;
}

// h627 — the wire position of `dynamic_ecb_list_addr_256` is bits 8..31: the
// packet declares `reserved2:8` BEFORE the 24-bit field
// (gaudi2_arc_sched_packets.h:241-248), and scal's writer assigns
// `pkt.dynamic_ecb_list_addr_256 = dynamicEcbListAddr >> 8`
// (sched_pkts.cpp:107), so the emitted dword is (dyn >> 8) << 8. The helper
// above puts the same value at bits 0..23; its bytes are pinned by the shipped
// goldens and are LEFT UNTOUCHED. The E1 form uses this high-24 encoder, which
// is what the proven card carrier emits (h495 arm B's dispatch dword2 =
// 0x52008400 for a 0x52008400 dynamic core address; h402 append_launch writes
// the struct directly and produces the same).
inline uint32_t sched_dispatch_ecb_list_word2_hi24(uint32_t dynamic_list_core_addr) {
    return ((dynamic_list_core_addr >> 8) & 0xFFFFFF) << 8;
}

inline uint32_t sched_write_dispatch_ecb_list(uint8_t * p, uint32_t engine_group, bool single_static_chunk,
                                              bool single_dynamic_chunk, uint32_t static_list_offset_bytes,
                                              uint32_t static_list_eng_offset_bytes, uint32_t dynamic_list_core_addr) {
    if (p == nullptr) {
        return 0;
    }
    uint32_t * w = reinterpret_cast<uint32_t *>(p);
    w[0] = sched_dispatch_ecb_list_word0(engine_group, single_static_chunk, single_dynamic_chunk,
                                         /*cmpt_stream_index=*/0, /*use_gc_nop=*/false);
    w[1] = sched_dispatch_ecb_list_word1(static_list_offset_bytes, static_list_eng_offset_bytes);
    w[2] = sched_dispatch_ecb_list_word2(dynamic_list_core_addr);
    return SCHED_PKT_DISPATCH_ECB_LIST_WORDS * 4;
}

// ---------------------------------------------------------------------------
// engine ECB list commands
// ---------------------------------------------------------------------------

// LIST_SIZE — first command of every list/chunk; list_size counts itself
inline uint32_t ecb_list_size_word(uint32_t list_bytes, bool topology_start, bool yield) {
    return (ECB_CMD_LIST_SIZE & 0xF) | ((yield ? 1u : 0u) << 4) | ((topology_start ? 1u : 0u) << 5) |
           ((list_bytes & 0xFFFFFF) << 8);
}

// NOP — 4 bytes + padding dwords
inline uint32_t ecb_nop_word(uint32_t padding_dwords, bool switch_cq, uint32_t dma_completion, bool yield) {
    return (ECB_CMD_NOP & 0xF) | ((yield ? 1u : 0u) << 4) | ((dma_completion & 0x7) << 5) |
           ((switch_cq ? 1u : 0u) << 8) | ((padding_dwords & 0x7FFFFFu) << 9);
}

// STATIC_DESC_V2 — 8 bytes: push a descriptor buffer (any valid QMAN
// commands — our gaudi-cb CB) into the engine's static CQ. The target
// address is recipe_base[addr_index] + addr_offset.
constexpr uint32_t ECB_PKT_STATIC_DESC_WORDS = 2;

inline uint32_t ecb_static_desc_word0(uint32_t cpu_index, uint32_t size_bytes, uint32_t addr_index, bool yield) {
    return (ECB_CMD_STATIC_DESC_V2 & 0xF) | ((yield ? 1u : 0u) << 4) | ((cpu_index & 0xFF) << 8) |
           ((size_bytes & 0x1FFF) << 16) | ((addr_index & 0x7) << 29);
}

inline uint32_t ecb_write_static_desc(uint8_t * p, uint32_t cpu_index, uint32_t size_bytes, uint32_t addr_index,
                                      uint32_t addr_offset, bool yield) {
    if (p == nullptr) {
        return 0;
    }
    uint32_t * w = reinterpret_cast<uint32_t *>(p);
    w[0] = ecb_static_desc_word0(cpu_index, size_bytes, addr_index, yield);
    w[1] = addr_offset;
    return ECB_PKT_STATIC_DESC_WORDS * 4;
}

// ---------------------------------------------------------------------------
// ARC firmware images (gaudi2_arc_host_packets.h): every
// /opt/habanalabs/engines_fw/<name>.bin starts with this header, then the
// DCCM and HBM loadable sections at the offsets it names. scal's
// loadFWImageFromFile_gaudi2 (scal_utilities_gaudi2.cpp) is the reference
// parser; ARC_FW_INIT_CONFIG_VER must match the running scal's value.
// ---------------------------------------------------------------------------

constexpr uint32_t ARC_FW_INIT_CONFIG_VER = 0x1A;

constexpr uint32_t SCHED_FW_UUID[4] = { 0x326a7af9, 0x68b04180, 0xa7e6fa9c, 0xa83a9e05 };
constexpr uint32_t ENG_FW_UUID[4]   = { 0x8535bf20, 0x8e5640a3, 0xa4eaa098, 0x2c1b6df2 };

struct arc_fw_metadata {
    uint32_t uuid[4];
    uint32_t specs_version;
    uint32_t major_version;
    uint32_t minor_version;
    uint32_t hbm_section_size;
    uint32_t hbm_section_offset;
    uint32_t dccm_section_size;
    uint32_t dccm_section_offset;
};
static_assert(sizeof(arc_fw_metadata) == 44, "arc_fw_metadata is 11 dwords on the wire");

// scheduler images occupy both 32 KB DCCM chunks, engine images one
constexpr uint32_t SCHED_IMAGE_DCCM_BYTES = 0x10000;
constexpr uint32_t ENGINE_IMAGE_DCCM_BYTES = 0x8000;

} // namespace ggml::gaudi
