/* SPDX-License-Identifier: MIT
 *
 * Copyright (C) 2016-2020 HabanaLabs, Ltd.
 * All Rights Reserved.
 *
 * Vendored (subset) from Intel_Gaudi3_Software (MIT, COPYING.MIT at the repo
 * root): specs/gaudi2/asic_reg_structs/arc_dup_eng_regs.h — the ARC farm
 * "duplicate engine" block: the per-engine-class address/mask registers a
 * scheduler's config-program tail writes (fillSchedulerConfigs stages 1-2).
 * The block sits 0x1000 above the farm ARC's AUX block, which is how the
 * captured programs reach it (msg_short base 3 at offset 0x1000+, oracle-notes
 * §18). Offsets verified against the captured arc-1 program.
 */

#ifndef ASIC_REG_GAUDI2_ARC_DUP_ENG_REGS_H_
#define ASIC_REG_GAUDI2_ARC_DUP_ENG_REGS_H_

#include <cstdint>

namespace ggml::gaudi::arc_dup_eng {

// the block's position relative to the farm ARC's DCCM (AUX = DCCM - 0x8000,
// DUP_ENG = AUX + 0x1000)
constexpr uint32_t DUP_ENG_FROM_DCCM = 0x9000;

constexpr uint32_t DUP_TPC_ENG_ADDR  = 0x000;  // dup_tpc_eng_addr_0..24 (25)
constexpr uint32_t DUP_MME_ENG_ADDR  = 0x064;  // dup_mme_eng_addr_0..3 (4)
constexpr uint32_t DUP_EDMA_ENG_ADDR = 0x0D4;  // dup_edma_eng_addr_0..3 (4)
constexpr uint32_t DUP_PDMA_ENG_ADDR = 0x0F4;  // dup_pdma_eng_addr_0 (1)
constexpr uint32_t DUP_EDMA_ENG_MASK = 0x208;  // dup_edma_eng_mask (4)
constexpr uint32_t DUP_PDMA_ENG_MASK = 0x20C;  // dup_pdma_eng_mask (1)
// dup_grp_eng_addr_offset[14] — per dup-trigger queue; upstream default value
// 0x580 = offsetof(block_qman_arc_aux, dccm_queue_push_reg), the dup target
constexpr uint32_t DUP_GRP_ENG_ADDR_OFFSET = 0x2D8;

} // namespace ggml::gaudi::arc_dup_eng

#endif /* ASIC_REG_GAUDI2_ARC_DUP_ENG_REGS_H_ */
