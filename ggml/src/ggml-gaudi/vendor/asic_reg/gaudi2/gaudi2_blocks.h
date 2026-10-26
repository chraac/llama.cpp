/* SPDX-License-Identifier: MIT
 *
 * Copyright 2016-2020 HabanaLabs, Ltd.
 * All Rights Reserved.
 *
 * Vendored (subset) from Intel_Gaudi3_Software (MIT, COPYING.MIT at the repo
 * root): specs/gaudi2/asic_reg/gaudi2_blocks.h — the per-block base addresses
 * this backend drives: the ARC farm schedulers, every TPC/MME QMAN ARC DCCM
 * (engine cores + the two MME-slave schedulers) and the PDMA QMAN ARCs.
 * Values are the upstream defines verbatim; only the rows this backend uses
 * are kept (dcore0 EDMA/NIC/ROT blocks are not driven).
 */

#ifndef ASIC_REG_GAUDI2_BLOCKS_H_
#define ASIC_REG_GAUDI2_BLOCKS_H_

#include <cstdint>

namespace ggml::gaudi::blk {

// ARC farm (scheduler ARCs 0-3): DCCM0 64 KB, AUX 0x8000 below, DUP_ENG
// 0x1000 above AUX
constexpr uint64_t ARC_FARM_ARC0_DCCM0 = 0x1000007FFCE90000ull;
constexpr uint64_t ARC_FARM_ARC1_DCCM0 = 0x1000007FFCEB0000ull;
constexpr uint64_t ARC_FARM_ARC2_DCCM0 = 0x1000007FFCED0000ull;
constexpr uint64_t ARC_FARM_ARC3_DCCM0 = 0x1000007FFCEF0000ull;

// TPC QMAN ARC DCCMs: dcore base + 0x10000 per TPC (6 per dcore, plus the
// isolated 25th TPC on dcore0 at TPC6)
constexpr uint64_t DCORE0_TPC0_QM_DCCM = 0x1000007FFC000000ull;
constexpr uint64_t DCORE1_TPC0_QM_DCCM = 0x1000007FFC200000ull;
constexpr uint64_t DCORE2_TPC0_QM_DCCM = 0x1000007FFC400000ull;
constexpr uint64_t DCORE3_TPC0_QM_DCCM = 0x1000007FFC600000ull;
constexpr uint64_t DCORE0_TPC6_QM_DCCM = 0x1000007FFC060000ull;
constexpr uint64_t TPC_QM_DCCM_STRIDE  = 0x10000;

// MME QMAN ARC DCCMs: engines on dcore0/dcore2 (CPU_ID_MME_QMAN_ARC0/1), the
// dcore1/dcore3 blocks are the MME-slave schedulers (CPU_ID_SCHED_ARC4/5)
constexpr uint64_t DCORE0_MME_QM_ARC_DCCM = 0x1000007FFC0C0000ull;
constexpr uint64_t DCORE1_MME_QM_ARC_DCCM = 0x1000007FFC2C0000ull;
constexpr uint64_t DCORE2_MME_QM_ARC_DCCM = 0x1000007FFC4C0000ull;
constexpr uint64_t DCORE3_MME_QM_ARC_DCCM = 0x1000007FFC6C0000ull;

// PDMA QMAN ARC DCCMs (CPU_ID_PDMA_QMAN_ARC0/1)
constexpr uint64_t PDMA0_QM_ARC_DCCM = 0x1000007FFCC80000ull;
constexpr uint64_t PDMA1_QM_ARC_DCCM = 0x1000007FFCC90000ull;

// a QMAN ARC's AUX block is 0x8000 from its DCCM (above for co-located QMANs,
// below for the farm ARCs); the CFG base of the whole LBW fabric
constexpr uint64_t AUX_FROM_DCCM = 0x8000;
constexpr uint64_t CFG_BASE      = 0x1000007FF8000000ull;

} // namespace ggml::gaudi::blk

#endif /* ASIC_REG_GAUDI2_BLOCKS_H_ */
