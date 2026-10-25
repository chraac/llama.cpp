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

// gaudi-scal-init.h — production firmware bring-up (plan §H4).
//
// The driver does not load the scheduler/engine ARC firmware: scal does, from
// `/opt/habanalabs/engines_fw/*.bin`, and only then are the ARC cores running
// the FW that serves ccb rings. Everything scal does at init is reachable with
// the APIs we already use — the QMAN programs ride plain user-alloc CBs
// (`hlthunk_command_submission`), exactly the v1 submission path — so this
// module is a port, not a new mechanism.
//
// Ported step by step against `scal/src/platform/gaudi2/scal_init_gaudi2.cpp`
// (MIT); M1 is the QMAN reset that has to work before anything else:
//
//   haltCores()      hlthunk_engines_command(HL_ENGINE_CORE_HALT)
//   resetQMANs()     WReg32 cp_ext_switch=0 ×2, arc_cq_cfg0=1, cq_cfg0[4]=1
//   configureSMs()   sync-manager programming
//   loadFWImage()    HBM→DCCM copies (msg_short programs) + HBM image
//   configSchedulers/configEngines, activateEngines (canary)

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "vendor/scal/gaudi2_fw_config.h"
#include "vendor/scal/gaudi2_stream_pkts.h"

namespace ggml::gaudi {

// QMAN registers are visible in the owning ARC's DCCM window: a block
// register at LBW offset `mm...` sits at DCCM offset (mm & 0xFFFF) — that is
// scal's `c_dccm_to_qm_offset` (mmDCORE1_TPC0_QM_BASE & 0xFFFF = 0xA000) plus
// the in-block offset.
constexpr uint32_t QMAN_DCCM_WINDOW = 0xA000;

// DCCM offsets of the QMAN registers the reset program touches
// (vendor/asic_reg/gaudi2/dcore0_tpc0_qm_regs.h, low 16 bits)
constexpr uint32_t QMAN_REG_CP_EXT_SWITCH = QMAN_DCCM_WINDOW + 0x894;
constexpr uint32_t QMAN_REG_ARC_CQ_CFG0   = QMAN_DCCM_WINDOW + 0x800;
constexpr uint32_t QMAN_REG_CQ_CFG0_4     = QMAN_DCCM_WINDOW + 0x0F0;
constexpr uint32_t QMAN_REG_ARB_CFG_0     = QMAN_DCCM_WINDOW + 0x4A4;  // PDMA queues only
constexpr uint32_t QMAN_REG_CP_FENCE0_CNT = QMAN_DCCM_WINDOW + 0x2E0;
constexpr uint32_t QMAN_ARB_CFG_PDMA      = 0x110;

struct qman_reset_program {
    uint8_t  bytes[64];
    uint32_t size;
};

// The resetQMANs() program: force CP_SWITCH to 0 (twice — hardware quirk),
// disable shadow CI/ICI writes. `pdma` adds the PDMA arbitration enable.
qman_reset_program build_qman_reset_program(bool pdma = false);

// A minimal program that only touches CP_FENCE0_CNT (0) — the smallest CB a
// QMAN can run; used to prove submission works after a reset.
qman_reset_program build_qman_fence_probe_program();

// Halt ARC cores through the driver (hlthunk_engines_command). Every core
// number is an ARC cpu id (CPU_ID_* in gaudi-arc-cmds.h).
bool scal_init_halt_cores(int fd, const uint32_t * core_ids, uint32_t n, std::string * err = nullptr);

// Run ARC cores again (HL_ENGINE_CORE_RUN) — the last step before the canary.
bool scal_init_run_cores(int fd, const uint32_t * core_ids, uint32_t n, std::string * err = nullptr);

// ---------------------------------------------------------------------------
// FW images (M2) — /opt/habanalabs/engines_fw/<name>.bin
// ---------------------------------------------------------------------------

struct fw_image {
    arc_fw_metadata      meta{};
    std::vector<uint8_t> dccm;   // meta.dccm_section_size bytes
    std::vector<uint8_t> hbm;    // meta.hbm_section_size bytes
    bool                 scheduler = false;  // uuid matched SCHED_FW_UUID
    bool                 engine    = false;  // uuid matched ENG_FW_UUID
    uint32_t             dccm_chunks = 1;    // schedulers split into two 32 KB halves
};

// Parse one image: metadata header + the two loadable sections. Validates the
// uuid, `specs_version == ARC_FW_INIT_CONFIG_VER`, and section bounds.
bool scal_init_load_fw_image(const std::string & path, fw_image & out, std::string * err = nullptr);

// DCCM block base per ARC cpu id, as the driver's user-mapped-block table has
// it (gaudi2_arc_dccm_bases[] + CFG_BASE). Only the cores this backend drives
// are tabulated; anything else returns 0.
uint64_t scal_init_dccm_block(uint32_t core_id);

// Write a parsed image's DCCM section into one core's DCCM through the
// host-mapped block (the core must be halted). Reads it back and compares.
// This is what scal does with a msg_short copy program; the DCCM is fully
// host-visible here, so a plain mapped write is the shorter path.
bool scal_init_load_dccm(int fd, uint32_t core_id, const fw_image & img, bool verify, std::string * err = nullptr);

// Read a core's DCCM through the same host-mapped block (bring-up triage: the
// scheduler/engine register windows live at known offsets there).
bool scal_init_read_dccm(int fd, uint32_t core_id, uint32_t offset, void * dst, uint32_t size,
                         std::string * err = nullptr);

// The FW's binary region: one ARC-reachable buffer with a fixed 256 KB slot
// per ARC cpu id (`hbm0_offset = coreIdx * 256KB`, scal's LoadFWHbm). The
// buffer's low 32 bits are the ARC core address of slot 0.
constexpr uint64_t ARC_HBM_WINDOW      = 0x1001900000000000ull;
constexpr uint32_t HBM_REGION_INDEX    = 5;
constexpr uint32_t HBM_SLOT_BYTES      = 0x40000;  // c_image_hbm_size
constexpr uint32_t HBM_POOL_SLOTS      = 8;        // core ids 0..7 cover ARCFARM_0-3 + dcore0 TPC0-2

struct hbm_pool {
    uint64_t handle    = 0;
    uint64_t device_va = 0;
    uint32_t core_addr = 0;  // slot 0's ARC core address
    uint32_t size      = 0;
};

// One ARC-encodable device allocation. The hint is scal's ARC-on-HBM window
// with the region base in the low 32 bits and DRAM-page alignment found by the
// same 4 GB search initMemoryPools uses; this KMD ignores unaligned hints.
bool scal_init_alloc_hbm_pool(int fd, hbm_pool & pool, std::string * err = nullptr);
void scal_init_release_hbm(int fd, hbm_pool & pool);

// Copy `img`'s HBM section into the pool slot belonging to `core_id` with a
// fence-free LIN_DMA (the session's copy adds a QMAN fence, which cannot be
// used before the FW config initialises the fence counters).
bool scal_init_write_hbm(int fd, const hbm_pool & pool, uint32_t core_id, const fw_image & img,
                         std::string * err = nullptr);

// Core address the FW sees for a slot (what goes into the config).
inline uint32_t scal_init_slot_core_addr(const hbm_pool & pool, uint32_t core_id) {
    return pool.core_addr + core_id * HBM_SLOT_BYTES;
}

// Read device memory back into a host buffer with the same fence-free path.
bool scal_init_read_back(int fd, void * dst, uint64_t device_va, uint32_t size, std::string * err = nullptr);

// ---------------------------------------------------------------------------
// M3b — per-core config program (creates SCHED/ENGINE post-init state)
//
// Ported packet order from Scal_Gaudi2::createCoreConfigQmanProgram. The QMAN
// writes are relative to the executing QMAN's 64 KB local window
// (c_dccm_to_qm_offset = 0xA000); the aux writes go through cp_msg_base3,
// which the program itself points at the core's AUX block first.
// ---------------------------------------------------------------------------

constexpr uint64_t QMAN_LOCAL_ADDRESS = 0x1000007FFCA00000ull;  // H: c_local_address
constexpr uint32_t AUX_MSG_BASE_INDEX = 3;                      // cp_msg_base3

// AUX block registers (specs/gaudi2/asic_reg_structs/qman_arc_aux_regs.h,
// offsets recomputed from the struct: arc_num 0x114 … scratchpad[0] 0x300)
constexpr uint32_t AUX_REG_ARC_NUM     = 0x114;
constexpr uint32_t AUX_REG_PCIE_LSB    = 0x138;
constexpr uint32_t AUX_REG_PCIE_MSB    = 0x13C;
constexpr uint32_t AUX_REG_HBM0_LSB    = 0x150;
constexpr uint32_t AUX_REG_HBM0_MSB    = 0x154;
constexpr uint32_t AUX_REG_HBM0_OFFSET = 0x170;
constexpr uint32_t AUX_REG_SCRATCHPAD  = 0x300;  // SP0..SP7

// QMAN registers in the ARC DCCM window
inline constexpr uint32_t qman_msg_base2_lo(uint32_t cp) { return 0xA240 + 4 * cp; }
inline constexpr uint32_t qman_msg_base2_hi(uint32_t cp) { return 0xA254 + 4 * cp; }
inline constexpr uint32_t qman_msg_base3_lo(uint32_t cp) { return 0xA268 + 4 * cp; }
inline constexpr uint32_t qman_msg_base3_hi(uint32_t cp) { return 0xA27C + 4 * cp; }
inline constexpr uint32_t qman_fence0_cnt(uint32_t cp) { return 0xA2E0 + 4 * cp; }
inline constexpr uint32_t qman_fence0_rdata(uint32_t cp) { return 0xA290 + 4 * cp; }

// Program stages (bisect knob: a wrong aux write stalls the QMAN, so each
// group can be submitted on its own from the rung)
constexpr uint32_t CFG_STAGE_BASE2   = 0x01;  // seed cp_msg_base2 for 5 CPs
constexpr uint32_t CFG_STAGE_BASE3   = 0x02;  // point cp_msg_base3 at the AUX block
constexpr uint32_t CFG_STAGE_FLUSH   = 0x04;  // fence counter reset + fence
constexpr uint32_t CFG_STAGE_ARC_NUM = 0x08;  // aux arc_num (a single msg_short)
constexpr uint32_t CFG_STAGE_HBM0    = 0x10;  // aux hbm0 msb/lsb/offset
constexpr uint32_t CFG_STAGE_SP      = 0x20;  // aux scratchpads SP0/SP1/SP2
constexpr uint32_t CFG_STAGE_MSG_LONG = 0x40;  // aux writes as msg_long (full 64-bit addr) instead of msg_short+base3
constexpr uint32_t CFG_STAGE_ALL     = 0x3F;

struct bringup_program {
    uint8_t  bytes[512];
    uint32_t size;
};

// One core's config program inputs.
struct core_config {
    uint32_t core_id      = 0;      // ARC cpu id (goes into aux arc_num)
    uint64_t dccm_block   = 0;      // this core's DCCM block VA
    uint32_t config_addr  = 0;      // 32-bit ARC address of the config struct
    uint32_t config_size  = 0;
    uint64_t hbm_base_va  = 0;      // pool device VA (aux hbm0_msb/lsb encode it)
    uint32_t hbm_offset   = 0;      // coreIdx * 256KB
    uint64_t qman_dccm    = 0;      // DCCM block of the QMAN that runs the program
    bool     local        = true;   // qman co-located with the core (TPC) vs farm (scheduler)
    uint32_t stages       = CFG_STAGE_ALL;  // bisect knob, see CFG_STAGE_*
};

// The AUX block address this core's msg_base3 has to point at: the core's own
// DCCM-relative aux (farm schedulers) or the local 64 KB window's aux (TPC).
uint64_t scal_init_aux_addr(const core_config & c);

// The scratchpad value that tells the FW where to publish its completion fence.
uint32_t scal_init_fence_sp_value(const core_config & c);

bringup_program scal_init_build_config_program(const core_config & c);

// Minimal-but-valid configs for a single-TPC-group bring-up. Sob/monitor ids
// must sit above the driver's first-available ids and carry their per-sync-
// manager term (8192 * sob, 2048 * mon) — scal's own formulas.
struct engine_cfg_params {
    uint32_t psoc_intr_addr = 0;
    uint32_t engine_index   = 0;
    uint32_t group_size     = 1;
    uint32_t asic_engines   = 1;
    uint32_t sob_first      = 0;  // hlthunk first_available_sync_object
    uint32_t mon_first      = 0;  // hlthunk first_available_monitor
    uint64_t nop_kernel     = 0;  // 0 = not loaded yet
};

void scal_init_fill_engine_config(fwcfg::engine_config & cfg, const engine_cfg_params & p);

}  // namespace ggml::gaudi
