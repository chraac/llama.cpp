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

// Where an image's HBM section ended up. The FW dereferences this memory at
// runtime, so it must be ARC-reachable (region 4..7); the core address is the
// low 32 bits of the driver-assigned VA, exactly like the host-pool scheme.
struct hbm_image {
    uint64_t handle    = 0;  // device-memory handle, for release
    uint64_t device_va = 0;  // 64-bit VA (QMAN / descriptors)
    uint32_t core_addr = 0;  // 32-bit ARC address (what the FW config gets)
    uint32_t size      = 0;  // bytes copied
};

// ARC-on-HBM window (RESERVED_VA_RANGE_FOR_ARC_ON_HBM_START) and the region
// this backend places the FW images in (scal's hbm_shared uses 5).
constexpr uint64_t ARC_HBM_WINDOW   = 0x1001900000000000ull;
constexpr uint32_t HBM_REGION_INDEX = 5;
constexpr uint64_t ARC_HBM_HINT     = ARC_HBM_WINDOW + ((uint64_t) HBM_REGION_INDEX << 28);

// Allocate 2 MB-aligned device memory in the ARC-on-HBM window at the hinted
// VA (the driver must honour the hint — scal asserts on it), map it and copy
// the image's HBM section in with a fence-free LIN_DMA CB.
bool scal_init_place_hbm(int fd, const fw_image & img, hbm_image & out, std::string * err = nullptr);
void scal_init_release_hbm(int fd, hbm_image & img);

// Read device memory back into a host buffer with the same fence-free LIN_DMA
// path (the session's copy_d2h appends a QMAN fence, which we cannot use
// before the FW config initialises the fence counters).
bool scal_init_read_back(int fd, void * dst, uint64_t device_va, uint32_t size, std::string * err = nullptr);

}  // namespace ggml::gaudi
