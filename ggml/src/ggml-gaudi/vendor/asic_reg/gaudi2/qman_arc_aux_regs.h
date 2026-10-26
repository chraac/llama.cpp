/* SPDX-License-Identifier: MIT
 *
 * Copyright (C) 2016-2020 HabanaLabs, Ltd.
 * All Rights Reserved.
 *
 * Vendored (subset) from Intel_Gaudi3_Software (MIT, COPYING.MIT at the repo
 * root): specs/gaudi2/asic_reg_structs/qman_arc_aux_regs.h — the QMAN ARC
 * "AUX" block: identity (arc_num), the memory-extension base/offset registers
 * the FW config program writes, the scratchpads (SP0-SP7) and the DCCM queue
 * push registers (the completion-group notification target). Offsets are
 * block-relative; a farm ARC's AUX sits 0x8000 below its DCCM, a co-located
 * QMAN's 0x8000 above the 64 KB local window (mmARC_FARM_ARC0_AUX_BASE =
 * mmARC_FARM_ARC0_DCCM0_BASE - 0x8000, mmDCORE0_TPC0_QM_ARC_AUX_BASE =
 * mmDCORE0_TPC0_QM_DCCM_BASE + 0x8000).
 *
 * Every offset below is card-confirmed against scal's captured engine-config
 * program (h3-oracle-notes.md §16-§18).
 */

#ifndef ASIC_REG_GAUDI2_QMAN_ARC_AUX_REGS_H_
#define ASIC_REG_GAUDI2_QMAN_ARC_AUX_REGS_H_

#include <cstdint>

namespace ggml::gaudi::qman_arc_aux {

constexpr uint32_t RUN_HALT_REQ     = 0x100;
constexpr uint32_t RUN_HALT_ACK     = 0x104;
constexpr uint32_t RST_VEC_ADDR     = 0x108;
constexpr uint32_t CLUSTER_NUM      = 0x110;
constexpr uint32_t ARC_NUM          = 0x114;
constexpr uint32_t DCCM_SYS_ADDR_BASE = 0x11C;
constexpr uint32_t SRAM_LSB         = 0x130;
constexpr uint32_t SRAM_MSB         = 0x134;
constexpr uint32_t PCIE_LSB         = 0x138;
constexpr uint32_t PCIE_MSB         = 0x13C;
constexpr uint32_t CFG_LSB          = 0x140;
constexpr uint32_t CFG_MSB          = 0x144;
constexpr uint32_t HBM0_LSB         = 0x150;
constexpr uint32_t HBM0_MSB         = 0x154;
constexpr uint32_t HBM1_LSB         = 0x158;
constexpr uint32_t HBM1_MSB         = 0x15C;
constexpr uint32_t HBM2_LSB         = 0x160;
constexpr uint32_t HBM2_MSB         = 0x164;
constexpr uint32_t HBM3_LSB         = 0x168;
constexpr uint32_t HBM3_MSB         = 0x16C;
constexpr uint32_t HBM0_OFFSET      = 0x170;
constexpr uint32_t HBM1_OFFSET      = 0x174;
constexpr uint32_t HBM2_OFFSET      = 0x178;
constexpr uint32_t HBM3_OFFSET      = 0x17C;
inline constexpr uint32_t GP_LSB(uint32_t i) { return 0x180 + 4 * i; }  // general_purpose_lsb[7]
inline constexpr uint32_t GP_MSB(uint32_t i) { return 0x19C + 4 * i; }  // general_purpose_msb[7]
constexpr uint32_t SCRATCHPAD       = 0x300;  // reg_scratchpad scratchpad[8] (SP0..SP7)
constexpr uint32_t DCCM_QUEUE_BASE_ADDR = 0x500;  // dccm_queue_base_addr[8]
constexpr uint32_t DCCM_QUEUE_SIZE     = 0x520;  // dccm_queue_size[8]
constexpr uint32_t DCCM_QUEUE_PI       = 0x540;  // dccm_queue_pi[8]
constexpr uint32_t DCCM_QUEUE_CI       = 0x560;  // dccm_queue_ci[8]
constexpr uint32_t DCCM_QUEUE_PUSH_REG = 0x580;  // dccm_queue_push_reg[8]
// the MME-slave ARCs' DCCM window is 32 KB; this bit selects which half
// (scal's LoadFWDccm toggles it around the two copy halves)
constexpr uint32_t MME_ARC_UPPER_DCCM_EN = 0x920;

} // namespace ggml::gaudi::qman_arc_aux

#endif /* ASIC_REG_GAUDI2_QMAN_ARC_AUX_REGS_H_ */
