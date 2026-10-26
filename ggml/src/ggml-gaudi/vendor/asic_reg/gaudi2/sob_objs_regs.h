/* SPDX-License-Identifier: MIT
 *
 * Copyright (C) 2016-2020 HabanaLabs, Ltd.
 * All Rights Reserved.
 *
 * Vendored (subset) from Intel_Gaudi3_Software (MIT, COPYING.MIT at the repo
 * root): specs/gaudi2/asic_reg_structs/sob_objs_regs.h — the sync-manager
 * "objects" block: the SOB array and the monitor register banks, plus the
 * reg_sob_obj / reg_mon_config / reg_mon_arm / reg_mon_status bit layouts,
 * re-expressed as explicit constants and word encoders (no bitfields, no
 * packing) so the golden tests can pin bytes. Bit positions are the upstream
 * ones; h3-oracle-notes.md §18 cross-checks the encoders against scal's own
 * captured programs.
 */

#ifndef ASIC_REG_GAUDI2_SOB_OBJS_REGS_H_
#define ASIC_REG_GAUDI2_SOB_OBJS_REGS_H_

#include <cstdint>

namespace ggml::gaudi::sm_objs {

// block_sob_objs layout: 8192 SOBs, then the monitor banks (2048 monitors).
// Offsets are relative to a dcore's mmDCOREn_SYNC_MNGR_OBJS_BASE.
constexpr uint32_t SOB_OBJ_0        = 0x0000;  // reg_sob_obj sob_obj[8192]
constexpr uint32_t MON_PAY_ADDRL_0  = 0x8000;  // reg_mon_pay_addrl mon_pay_addrl[2048]
constexpr uint32_t MON_PAY_ADDRH_0  = 0xA000;  // reg_mon_pay_addrh mon_pay_addrh[2048]
constexpr uint32_t MON_PAY_DATA_0   = 0xC000;  // reg_mon_pay_data  mon_pay_data[2048]
constexpr uint32_t MON_ARM_0        = 0xE000;  // reg_mon_arm       mon_arm[2048]
constexpr uint32_t MON_CONFIG_0     = 0x10000; // reg_mon_config    mon_config[2048]

constexpr uint32_t SOBS_PER_SM       = 8192;  // c_max_sos_per_sync_manager
constexpr uint32_t MONITORS_PER_SM   = 2048;  // c_max_monitors_per_sync_manager
constexpr uint32_t MON_STATUS_REG    = 0x11E00;  // reg_mon_status mon_status[2048] (rarely read)

// reg_sob_obj: val:15 @0 | reserved:9 | long_sob:1 @24 | reserved:5 |
// trace_evict:1 @29 | reserved:1 | inc:1 @31. The value a SOB register write
// (msg_short base-1 so_upd or a MsgLong to SOB_OBJ_n) carries.
constexpr uint32_t SOB_VAL_MASK   = 0x7FFFu;
constexpr uint32_t SOB_LONG_BIT   = 1u << 24;
constexpr uint32_t SOB_INC_BIT    = 1u << 31;

constexpr uint32_t sob_obj_word(uint16_t val, bool long_sob, bool inc) {
    return (uint32_t) (val & SOB_VAL_MASK) | (long_sob ? SOB_LONG_BIT : 0u) |
           (inc ? SOB_INC_BIT : 0u);
}

// the two words scal's completion machinery uses (configureMonitors):
// "set to 1 in long SO mode (bit 24)" and "long SO++" (op=1, long=1, val=1)
constexpr uint32_t SOB_LONG_RESET = sob_obj_word(0, true, false);   // 0x01000000
constexpr uint32_t SOB_LONG_INC   = sob_obj_word(1, true, true);    // 0x81000001

// reg_mon_config: long_sob:1 @0 | reserved:3 | cq_en:1 @4 | wr_num:2 @5 |
// reserved:1 | lbw_en:1 @8 | reserved:7 | msb_sid:4 @16 | reserved:11 |
// long_high_group:1 @31
constexpr uint32_t mon_config_word(bool long_sob, bool cq_en, uint8_t wr_num_minus_1, bool lbw_en,
                                uint8_t msb_sid = 0, bool long_high_group = false) {
    return (long_sob ? 1u : 0u) | (cq_en ? 1u << 4 : 0u) |
           ((uint32_t) (wr_num_minus_1 & 0x3) << 5) | (lbw_en ? 1u << 8 : 0u) |
           ((uint32_t) (msb_sid & 0xF) << 16) | (long_high_group ? 1u << 31 : 0u);
}

// reg_mon_arm: sid:8 @0 | mask:8 @8 | sop:1 @16 (1: ==, 0: >=) | sod:15 @17.
// `mask` is the one-hot-CLEAR group mask; sop 1 arms for equality.
constexpr uint32_t mon_arm_word(uint8_t sid, uint8_t mask, bool sop_equal, uint16_t sod) {
    return (uint32_t) sid | ((uint32_t) mask << 8) | (sop_equal ? 1u << 16 : 0u) |
           ((uint32_t) (sod & 0x7FFF) << 17);
}

// the arm word for watching SOB `sob_id` (scal MonitorG2::buildArmVal): group
// id = sob_id/8, all group bits set except the watched one
constexpr uint32_t mon_arm_for_sob(uint32_t sob_id, uint16_t sod, bool equal) {
    return mon_arm_word((uint8_t) ((sob_id >> 3) & 0xFF), (uint8_t) ~(1u << (sob_id & 7)), equal,
                        sod);
}

// reg_mon_status: valid:1 @0 | pending:8 @1 | prot:1 @9 | priv:1 @10
constexpr bool mon_status_valid(uint32_t status) { return (status & 0x1) != 0; }

// scal COMP_SYNC_GROUP_CMAX_TARGET: what the completion-group master monitor
// is armed at — the group's SOB count saturates below it
constexpr uint16_t COMP_SYNC_GROUP_CMAX_TARGET = 0x4000;

// sched_mon_exp_comp_fence_t (qman_fw/engines-arc/include/
// gaudi2_arc_sched_packets.h): the payload a completion-group notification
// monitor writes into the scheduler's DCCM message queue so the scheduler can
// re-arm the master monitor: opcode:2 @0 (MON_EXP_COMP_FENCE_UPDATE = 1) |
// comp_group_index:4 @2 | mon_id:11 @6 | mon_sm_id:2 @17 | mon_index:2 @19 |
// update_slave_credit:1 @21
constexpr uint32_t MON_EXP_COMP_FENCE_UPDATE = 1;

constexpr uint32_t sched_mon_exp_comp_fence(uint32_t comp_group_index, uint32_t mon_id,
                                         uint32_t mon_sm_id, uint32_t mon_index) {
    return (MON_EXP_COMP_FENCE_UPDATE & 0x3) | ((comp_group_index & 0xF) << 2) |
           ((mon_id & 0x7FF) << 6) | ((mon_sm_id & 0x3) << 17) | ((mon_index & 0x3) << 19);
}

// captured encoders (oracle-notes §18): scal's own monitor programs produce
// exactly these words — a mismatch means the bit layout above drifted
static_assert(mon_config_word(false, true, 0, true) == 0x110, "cq monitor config word");
static_assert(mon_config_word(false, false, 3, false) == 0x60, "master monitor config word");
static_assert(mon_arm_word(0, 0xFE, true, 0x4000) == 0x8001FE00, "master arm word");
static_assert(sob_obj_word(0, true, false) == 0x01000000, "long-SO reset word");
static_assert(sob_obj_word(1, true, true) == 0x81000001, "long-SO increment word");
static_assert(sched_mon_exp_comp_fence(0, 16, 3, 0) == 0x00060401, "sched notify word");

} // namespace ggml::gaudi::sm_objs

#endif /* ASIC_REG_GAUDI2_SOB_OBJS_REGS_H_ */
