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

#include "vendor/asic_reg/gaudi2/qman_arc_aux_regs.h"
#include "vendor/asic_reg/gaudi2/sob_glbl_regs.h"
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

// Map the user-context blocks scal maps during its init (from the API-level
// CB-oracle trace, notes §22): the four farm scheduler DCCMs and the two MME
// slave DCCMs, an AUX window at DCCM-0x1000 for each of the six, and dcore1-3's
// OBJS (81920 B) + GLBL (4096 B). The mappings are kept for the process
// lifetime (device-side accesses by the FW are resolved in the user context).
// GLBL is mapped but NEVER read: user reads of that block are a privileged
// access the driver treats as fatal.
bool scal_init_map_context(int fd, std::string * err = nullptr);

// Write a parsed image's DCCM section into one core's DCCM through the
// host-mapped block (the core must be halted). Reads it back and compares.
// This is what scal does with a msg_short copy program; the DCCM is fully
// host-visible here, so a plain mapped write is the shorter path.
bool scal_init_load_dccm(int fd, uint32_t core_id, const fw_image & img, bool verify, std::string * err = nullptr);

// scal's two-half DCCM load for the MME-slave schedulers (ARCs 4/5): their
// window is 32 KB and AUX.MME_ARC_UPPER_DCCM_EN selects the half, so the image
// goes in as two QMAN msg_short copies with a switch between them. `qid` is
// the core's own QMAN (56 for ARC4, 128 for ARC5).
bool scal_init_load_dccm_mme(int fd, uint32_t core_id, uint32_t qid, const fw_image & img,
                             std::string * err = nullptr);

// scal's LoadFWDccm transcribed: the copy program is CpDma'd from a buffer
// rather than inlined, and it is submitted from the UPPER CP on Gaudi2, so
// every cp index is 0 (`cpIdx = upperCP ? 0 : 4`). Builds scal's one-program
// shape: fence reset, base3, Wait(32,1,0)+Fence(0,1,1), CpDma, Fence with the
// message barrier, and for a two-chunk image the MME upper-DCCM switch.
bool scal_init_load_dccm_scal(int fd, uint32_t core_id, uint32_t qid, const fw_image & img,
                              bool upper_cp, std::string * err = nullptr);

// The same 64 KB load with plain host writes: the AUX window is mappable at
// DCCM+0xF000 (notes §22), so the half-select bit can be written directly
// instead of through a QMAN MsgLong — the QMAN copy path stalls on this KMD.
// Hardware only (the stub keeps the QMAN form so CI still exercises it).
bool scal_init_load_dccm_mme_direct(int fd, uint32_t core_id, const fw_image & img, bool verify,
                                    std::string * err = nullptr);

// Read a core's DCCM through the same host-mapped block (bring-up triage: the
// scheduler/engine register windows live at known offsets there).
bool scal_init_read_dccm(int fd, uint32_t core_id, uint32_t offset, void * dst, uint32_t size,
                         std::string * err = nullptr);
// Plain host write into the core's DCCM block (the post-RUN canary).
bool scal_init_write_dccm(int fd, uint32_t core_id, uint32_t offset, const void * src, uint32_t size,
                          std::string * err = nullptr);

// engine_arc_reg_t (qman_fw/engines-arc/include/gaudi2_arc_host_packets.h):
// the host writes SCAL_INIT_COMPLETED into `canary` after the core is RUN; the
// FW then runs its post-init and starts bumping `heartbeat`.
constexpr uint32_t ENGINE_ARC_REG_CANARY    = 0x00;
constexpr uint32_t ENGINE_ARC_REG_HEARTBEAT = 0x04;
constexpr uint32_t ENGINE_ARC_REG_ENG_TYPE  = 0x08;
constexpr uint32_t ENGINE_ARC_REG_ASSERT    = 0x10;
constexpr uint32_t ENGINE_ARC_REG_EXCEPTION = 0x14;
constexpr uint32_t ENGINE_ARC_REG_CHECKPOINT = 0x20;
// SCAL_INIT_COMPLETED (0x00010000) lives in vendor/scal/gaudi2_stream_pkts.h —
// the same value goes into both the sched and the engine canary.

// The FW's binary region: one ARC-reachable buffer with a fixed 256 KB slot
// per ARC cpu id (`hbm0_offset = coreIdx * 256KB`, scal's LoadFWHbm). The
// buffer's low 32 bits are the ARC core address of slot 0.
constexpr uint64_t ARC_HBM_WINDOW      = 0x1001900000000000ull;
constexpr uint32_t HBM_REGION_INDEX    = 5;
constexpr uint32_t HBM_SLOT_BYTES      = 0x40000;  // c_image_hbm_size
constexpr uint32_t HBM_POOL_SLOTS      = 48;       // covers every core id we drive (TPC0-5 = 6-11,
                                                      // MME0 = 31, PDMA0/1 = 41/42); slot index == cpu id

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

// ---------------------------------------------------------------------------
// loadTPCNopKernel (H4 M4, compute engines only)
//
// scal synthesizes a 288-byte kernel from two assembler-produced 32-byte
// sequences instead of shipping a binary: 4x NOP, HALT, 4x NOP. It must sit
// 2 KB aligned in ARC-reachable DRAM and its address goes into the engine
// config; the consuming field in the box's 252-B config is still unpinned
// (oracle-notes §17/§18), which is why the rung treats it as a knob.
// ---------------------------------------------------------------------------
constexpr uint32_t TPC_NOP_KERNEL_BYTES = 288;  // 9 x 32-byte sequences

void scal_init_build_nop_kernel(uint8_t * dst);  // dst must hold TPC_NOP_KERNEL_BYTES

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

// AUX block registers (vendor/asic_reg/gaudi2/qman_arc_aux_regs.h —
// offsets recomputed from the upstream struct). Every one of these is
// card-confirmed against scal's own engine-config program (h3-oracle-notes
// §16): SRAM 0x130/0x134, PCI 0x138/0x13C, HBM0 0x150/0x154/0x170, HBM1-3
// 0x158..0x16C with offsets 0x174..0x17C, general purpose [0..6] lsb
// 0x180+4i / msb 0x19C+4i, arc_num 0x114, scratchpad 0x300+4i.
constexpr uint32_t AUX_REG_ARC_NUM     = qman_arc_aux::ARC_NUM;
constexpr uint32_t AUX_REG_SRAM_LSB    = qman_arc_aux::SRAM_LSB;
constexpr uint32_t AUX_REG_SRAM_MSB    = qman_arc_aux::SRAM_MSB;
constexpr uint32_t AUX_REG_PCIE_LSB    = qman_arc_aux::PCIE_LSB;
constexpr uint32_t AUX_REG_PCIE_MSB    = qman_arc_aux::PCIE_MSB;
constexpr uint32_t AUX_REG_HBM0_LSB    = qman_arc_aux::HBM0_LSB;
constexpr uint32_t AUX_REG_HBM0_MSB    = qman_arc_aux::HBM0_MSB;
constexpr uint32_t AUX_REG_HBM1_LSB    = qman_arc_aux::HBM1_LSB;
constexpr uint32_t AUX_REG_HBM1_MSB    = qman_arc_aux::HBM1_MSB;
constexpr uint32_t AUX_REG_HBM2_LSB    = qman_arc_aux::HBM2_LSB;
constexpr uint32_t AUX_REG_HBM2_MSB    = qman_arc_aux::HBM2_MSB;
constexpr uint32_t AUX_REG_HBM3_LSB    = qman_arc_aux::HBM3_LSB;
constexpr uint32_t AUX_REG_HBM3_MSB    = qman_arc_aux::HBM3_MSB;
constexpr uint32_t AUX_REG_HBM0_OFFSET = qman_arc_aux::HBM0_OFFSET;
constexpr uint32_t AUX_REG_HBM1_OFFSET = qman_arc_aux::HBM1_OFFSET;
constexpr uint32_t AUX_REG_HBM2_OFFSET = qman_arc_aux::HBM2_OFFSET;
constexpr uint32_t AUX_REG_HBM3_OFFSET = qman_arc_aux::HBM3_OFFSET;
inline constexpr uint32_t AUX_REG_GP_LSB(uint32_t i) { return qman_arc_aux::GP_LSB(i); }
inline constexpr uint32_t AUX_REG_GP_MSB(uint32_t i) { return qman_arc_aux::GP_MSB(i); }
constexpr uint32_t AUX_REG_SCRATCHPAD  = qman_arc_aux::SCRATCHPAD;  // SP0..SP7

// scal's ScratchPad-0 encoding: the fence register address rebased into the
// 27-bit local aperture, stamped with the LBU memory-extension index (15).
constexpr uint32_t AUX_SP0_LBU_BASE = 0xF0000000u;
constexpr uint32_t AUX_SP0_LOCAL_MASK = 0x07FFFFFFu;

// The PCI (host-mapped) memory extension on this box: scal's pcie_msb/lsb pair
// observed in the CB oracle dump (0xfff0780090000000). The value is a device
// attribute of the KMD's host-mapping aperture, not a per-core constant.
constexpr uint64_t AUX_PCI_REGION_DEFAULT = 0xFFF0780090000000ull;

// The AUX "PCI" region is programmed as (va >> 32) in the MSB register and the
// top nibble of the low word in the LSB register, so the value the FW sees is
// the 4-bit-nibble-aligned aperture containing `va`. Point it at a VA the
// driver handed *this process* (scal's captured constant is its own aperture;
// using it would send every FW host access to memory we never mapped).
inline constexpr uint64_t scal_init_host_aperture(uint64_t device_va) {
    return (device_va & ~0xFFFFFFFFull) | (device_va & 0xF0000000ull);
}

// Map a tiny host buffer (kept for the process lifetime) and return the
// aperture containing it — the value to put in a config program's PCI region.
// Cached: the driver's host aperture is per process, not per mapping.
bool scal_init_host_aperture_for(int fd, uint64_t * aperture, std::string * err = nullptr);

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
constexpr uint32_t CFG_STAGE_FLUSH   = 0x04;  // fence counter reset + Wait + Fence
constexpr uint32_t CFG_STAGE_ARC_NUM = 0x08;  // aux arc_num (a single msg_short)
constexpr uint32_t CFG_STAGE_HBM0    = 0x10;  // aux hbm0 msb/lsb/offset
constexpr uint32_t CFG_STAGE_SP      = 0x20;  // aux scratchpads SP0/SP1/SP2
constexpr uint32_t CFG_STAGE_MSG_LONG = 0x40;  // aux writes as msg_long (full 64-bit addr) instead of msg_short+base3
constexpr uint32_t CFG_STAGE_REGIONS = 0x80;  // the other memory-extension entries (SRAM/GP/HBM1-3/PCI)
constexpr uint32_t CFG_STAGE_ALL     = 0xBF;

struct bringup_program {
    // 16 KB: a full 64-CQ dcore block is 64 x 5 MsgLong = 5 KB, and the
    // bring-up rungs splice several programs; the overflow guard is loud
    uint8_t  bytes[16384];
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
    // memory-extension entries: scal points every unconfigured pool (SRAM,
    // GP0-5, HBM1-3) at the cores-binary pool and PCI at the host aperture
    uint64_t ext_base_va  = 0;      // 0 -> use hbm_base_va
    uint64_t pci_region_va = AUX_PCI_REGION_DEFAULT;
    uint32_t stages       = CFG_STAGE_ALL;  // bisect knob, see CFG_STAGE_*
};

// The AUX block address this core's msg_base3 has to point at: the core's own
// DCCM-relative aux (farm schedulers) or the local 64 KB window's aux (TPC).
uint64_t scal_init_aux_addr(const core_config & c);

// The scratchpad value that tells the FW where to publish its completion fence.
uint32_t scal_init_fence_sp_value(const core_config & c);

bringup_program scal_init_build_config_program(const core_config & c);

// Sync-manager global block (block_sob_glbl) per dcore, and the completion
// queue registers scal's configureCQs() writes (see gaudi-scal-sync.h for the
// ported builder; the constants live in vendor/asic_reg/gaudi2/
// sob_glbl_regs.h). A CQ's counter lives in device-reachable memory and the
// engine FW bumps it when work completes, so a CQ that points nowhere is a
// decode error waiting to happen (oracle-notes §17: PDMA and TPC die the
// same way, which is what pointed here). dcore0's SM block is dark on this
// part (§17.2) — every FW-path SM write targets dcore1-3.
constexpr uint64_t SM_GLBL_DCORE0_BASE  = sm_glbl::GLBL_DCORE0_BASE;
constexpr uint64_t SM_OBJS_DCORE0_BASE  = sm_glbl::OBJS_DCORE0_BASE;
constexpr uint64_t SM_GLBL_DCORE_STRIDE = sm_glbl::DCORE_STRIDE;
constexpr uint32_t SM_CQ_BASE_L         = sm_glbl::CQ_BASE_ADDR_L;   // cq_base_addr_l[64]
constexpr uint32_t SM_CQ_BASE_H         = sm_glbl::CQ_BASE_ADDR_H;   // cq_base_addr_h[64]
constexpr uint32_t SM_CQ_SIZE_LOG2      = sm_glbl::CQ_SIZE_LOG2;     // cq_size_log2[64]
constexpr uint32_t SM_CQ_INC_MODE       = sm_glbl::CQ_INC_MODE;      // cq_inc_mode[64]
constexpr uint32_t SM_CQ_SIZE_LOG2_VAL  = sm_glbl::CQ_SIZE_LOG2_VAL; // c_cq_size_log2: 8-byte counters

// The engine config size scal registers in scratchpad 2 (SP2) for every engine
// core on this box: 0xFC = 252 B (scheduler: 0x50C = 1292 B, which matches our
// struct byte-for-byte). Our vendored engine_config is 176 B, so the box's
// header carries 19 more dwords; the fields we fill stay at their vendored
// offsets until the layout is pinned down (oracle-notes §16), and the buffer is
// zero-padded to this size so the FW's size check sees scal's value.
constexpr uint32_t SCAL_ENGINE_CONFIG_BYTES = 252;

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

// The 252-byte engine config scal itself writes for dcore0/tpc0, captured from
// the CB oracle on 2026-10-26 (oracle-notes §17). Our vendored struct is a
// 176-byte revision, so this is the only layout the box's FW has accepted so
// far — it is a bring-up probe: it carries scal's own sob/monitor ids, which is
// fine because nothing else in our process owns them.
bool scal_init_fill_engine_config_ref(uint8_t * dst, uint32_t size, uint32_t core_id);

}  // namespace ggml::gaudi
