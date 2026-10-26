/* SPDX-License-Identifier: MIT
 *
 * Copyright (C) 2016-2020 HabanaLabs, Ltd.
 * All Rights Reserved.
 *
 * Vendored (subset) from Intel_Gaudi3_Software (MIT, COPYING.MIT at the repo
 * root): specs/gaudi2/asic_reg_structs/sob_glbl_regs.h — the sync-manager
 * "global" block, i.e. the completion-queue register banks scal's
 * configureCQs() writes (block_sob_glbl: cq_base_addr_l/h[64],
 * cq_size_log2[64], lbw_addr_l/h[64], lbw_data[64], cq_inc_mode[64]).
 * Offsets are relative to a dcore's mmDCOREn_SYNC_MNGR_GLBL_BASE.
 */

#ifndef ASIC_REG_GAUDI2_SOB_GLBL_REGS_H_
#define ASIC_REG_GAUDI2_SOB_GLBL_REGS_H_

#include <cstdint>

namespace ggml::gaudi::sm_glbl {

constexpr uint32_t CQ_BASE_ADDR_L = 0x050;  // cq_base_addr_l[64]
constexpr uint32_t CQ_BASE_ADDR_H = 0x150;  // cq_base_addr_h[64]
constexpr uint32_t CQ_SIZE_LOG2   = 0x250;  // cq_size_log2[64]
constexpr uint32_t LBW_ADDR_L     = 0x550;  // lbw_addr_l[64] (MSIX doorbell)
constexpr uint32_t LBW_ADDR_H     = 0x650;  // lbw_addr_h[64]
constexpr uint32_t LBW_DATA       = 0x750;  // lbw_data[64] (interrupt id)
constexpr uint32_t CQ_INC_MODE    = 0x850;  // cq_inc_mode[64]

constexpr uint32_t CQS_PER_SM = 64;         // c_cq_ctrs_in_dcore
constexpr uint32_t CQ_SIZE_LOG2_VAL = 3;    // c_cq_size_log2: 8-byte counters

// the virtual-MSIX doorbell a CQ pokes when a completion lands (gaudi2.h at
// the hl-thunk pin; drives hlthunk_wait_for_interrupt)
constexpr uint64_t RESERVED_VA_FOR_VIRTUAL_MSIX_DOORBELL_START = 0xFFF077FFFFFF0000ull;

// per-dcore GLBL/OBJS block bases and the dcore stride (gaudi2_blocks.h).
// dcore0's GLBL block is not decodable on this part (§17.2); everything the
// FW path programs targets dcore1-3.
constexpr uint64_t GLBL_DCORE0_BASE  = 0x1000007FFC11E000ull;  // mmDCORE0_SYNC_MNGR_GLBL_BASE
constexpr uint64_t OBJS_DCORE0_BASE  = 0x1000007FFC100000ull;  // mmDCORE0_SYNC_MNGR_OBJS_BASE
constexpr uint64_t DCORE_STRIDE      = 0x200000ull;            // mmDCORE1 - mmDCORE0

inline constexpr uint64_t glbl_base(uint32_t dcore) {
    return GLBL_DCORE0_BASE + (uint64_t) dcore * DCORE_STRIDE;
}
inline constexpr uint64_t objs_base(uint32_t dcore) {
    return OBJS_DCORE0_BASE + (uint64_t) dcore * DCORE_STRIDE;
}

} // namespace ggml::gaudi::sm_glbl

#endif /* ASIC_REG_GAUDI2_SOB_GLBL_REGS_H_ */
