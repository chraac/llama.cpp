/* SPDX-License-Identifier: MIT
 *
 * Copyright (C) 2016-2020 HabanaLabs, Ltd.
 * All Rights Reserved.
 *
 * Vendored (subset) from hl-thunk-open @ 2a06732:
 * include/specs/gaudi2/asic_reg/dcore0_sync_mngr_glbl_regs.h and
 * include/specs/gaudi2/asic_reg/dcore0_sync_mngr_objs_regs.h
 * (both SPDX-MIT) — only the registers the completion DB programs.
 */

#ifndef ASIC_REG_DCORE0_SYNC_MNGR_REGS_H_
#define ASIC_REG_DCORE0_SYNC_MNGR_REGS_H_

/* CFG_BASE + these = the full 64-bit sync-manager addresses written via
 * MSG_LONG (gaudi2.h @ the pin: CFG_BASE = 0x1000007FF8000000ull) */
#define mmDCORE0_SYNC_MNGR_GLBL_CQ_BASE_ADDR_L_0 0x411E050
#define mmDCORE0_SYNC_MNGR_GLBL_CQ_BASE_ADDR_H_0 0x411E150
#define mmDCORE0_SYNC_MNGR_GLBL_CQ_SIZE_LOG2_0   0x411E250
#define mmDCORE0_SYNC_MNGR_GLBL_LBW_ADDR_L_0     0x411E550
#define mmDCORE0_SYNC_MNGR_GLBL_LBW_ADDR_H_0     0x411E650
#define mmDCORE0_SYNC_MNGR_GLBL_LBW_DATA_0       0x411E750
#define mmDCORE0_SYNC_MNGR_GLBL_CQ_INC_MODE_0    0x411E850

/* msg_short base-1 space: SOB objects, 4 bytes each (SOB_OBJ_0 + sob_id*4) */
#define mmDCORE0_SYNC_MNGR_OBJS_SOB_OBJ_0 0x4100000

/* msg_short base-0 space: monitor registers (offsets are relative to
 * MON_PAY_ADDRL_0 — gaudi2_add_monitor builds them this way) */
#define mmDCORE0_SYNC_MNGR_OBJS_MON_PAY_ADDRL_0 0x4108000
#define mmDCORE0_SYNC_MNGR_OBJS_MON_PAY_ADDRH_0 0x410A000
#define mmDCORE0_SYNC_MNGR_OBJS_MON_PAY_DATA_0  0x410C000
#define mmDCORE0_SYNC_MNGR_OBJS_MON_ARM_0       0x410E000
#define mmDCORE0_SYNC_MNGR_OBJS_MON_CONFIG_0    0x4110000

/* the virtual-MSIX doorbell the CQ pokes when a completion lands
 * (drives the interrupt behind hlthunk_wait_for_interrupt; reserved VA,
 * gaudi2.h @ the pin) */
#define GAUDI2_CFG_BASE 0x1000007FF8000000ull
#define GAUDI2_RESERVED_VA_FOR_VIRTUAL_MSIX_DOORBELL_START 0xFFF077FFFFFF0000ull

#endif /* ASIC_REG_DCORE0_SYNC_MNGR_REGS_H_ */
