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

// gaudi-scal-sync.cpp — the configureSMs/configSchedulers port (see
// gaudi-scal-sync.h). Every register sequence is cross-checked against the
// scal capture in h3-oracle-notes.md §18; where a value is a live buffer
// address (the CQ counters, the config blobs) the builders take it as an
// argument, everything else replays the captured constants.

#include "gaudi-scal-sync.h"

#include "gaudi-hlthunk-shim.h"
#include "ggml-impl.h"

#include <cstring>
#include <mutex>

namespace ggml::gaudi::smsync {

// ---------------------------------------------------------------------------
// SM id allocator
// ---------------------------------------------------------------------------

sm_ids & sm_ids::instance() {
    static sm_ids alloc;
    return alloc;
}

bool sm_ids::ensure(int fd, uint32_t dcore, const hlthunk_hw_ip_info * hw_ip, std::string * err) {
    if (dcore >= 4) {
        if (err != nullptr) {
            *err = "sm ids: dcore must be 0-3";
        }
        return false;
    }
    if (pools_[dcore].init) {
        return true;
    }
    if (fd < 0) {
        if (err != nullptr) {
            *err = "sm ids: bad fd";
        }
        return false;
    }
    hlthunk_sync_manager_info sm{};
    if (hlthunk_get_sync_manager_info(fd, (int) dcore, &sm) != 0) {
        if (err != nullptr) {
            *err = "sm ids: get_sync_manager_info(dcore " + std::to_string(dcore) + ") failed";
        }
        return false;
    }
    pools_[dcore].first.sob   = sm.first_available_sync_object;
    pools_[dcore].first.mon   = sm.first_available_monitor;
    pools_[dcore].first.cq    = sm.first_available_cq;
    pools_[dcore].first.intid = hw_ip != nullptr ? hw_ip->first_available_interrupt_id : 0;
    pools_[dcore].init        = true;
    return true;
}

sm_id_range sm_ids::acquire(uint32_t dcore, uint32_t n) {
    static std::mutex mu;  // the counter is shared across this process's fds
    std::lock_guard<std::mutex> lock(mu);
    if (dcore >= 4 || !pools_[dcore].init) {
        return {};
    }
    const uint32_t slot = pools_[dcore].next;
    pools_[dcore].next += n;
    return {
        pools_[dcore].first.sob + slot,
        pools_[dcore].first.mon + slot,
        pools_[dcore].first.cq + slot,
        pools_[dcore].first.intid + slot,
    };
}

sm_id_range sm_ids::first(uint32_t dcore) const {
    return dcore < 4 ? pools_[dcore].first : sm_id_range{};
}

uint32_t sm_ids::used(uint32_t dcore) const {
    return dcore < 4 ? pools_[dcore].next : 0;
}

// ---------------------------------------------------------------------------
// configureCQs
// ---------------------------------------------------------------------------

void emit_cq_config(cb::builder & b, uint32_t dcore, uint32_t cq_id, uint64_t counter_va,
                    bool with_msix, uint32_t intid) {
    const uint64_t base = sm_glbl::glbl_base(dcore);
    // scal's configureCQs order: base l, base h, size_log2, [lbw l, lbw h,
    // lbw data], inc_mode 0, inc_mode 1
    b.msg_long(base + sm_glbl::CQ_BASE_ADDR_L + 4 * cq_id, (uint32_t) (counter_va & 0xFFFFFFFFull),
               cb::barrier::none);
    b.msg_long(base + sm_glbl::CQ_BASE_ADDR_H + 4 * cq_id, (uint32_t) (counter_va >> 32),
               cb::barrier::none);
    b.msg_long(base + sm_glbl::CQ_SIZE_LOG2 + 4 * cq_id, sm_glbl::CQ_SIZE_LOG2_VAL, cb::barrier::none);
    if (with_msix) {
        b.msg_long(base + sm_glbl::LBW_ADDR_L + 4 * cq_id,
                   (uint32_t) (sm_glbl::RESERVED_VA_FOR_VIRTUAL_MSIX_DOORBELL_START & 0xFFFFFFFFull),
                   cb::barrier::none);
        b.msg_long(base + sm_glbl::LBW_ADDR_H + 4 * cq_id,
                   (uint32_t) (sm_glbl::RESERVED_VA_FOR_VIRTUAL_MSIX_DOORBELL_START >> 32),
                   cb::barrier::none);
        b.msg_long(base + sm_glbl::LBW_DATA + 4 * cq_id, intid, cb::barrier::none);
    }
    b.msg_long(base + sm_glbl::CQ_INC_MODE + 4 * cq_id, 0, cb::barrier::none);  // 32-bit: zeroes
    b.msg_long(base + sm_glbl::CQ_INC_MODE + 4 * cq_id, 1, cb::barrier::none);  // 64-bit: counts
}

bringup_program build_cq_program(uint32_t dcore, uint32_t cq_first, uint32_t cq_count,
                                 uint64_t counter_buffer_va, bool with_msix, uint32_t intid) {
    bringup_program out = {};
    cb::builder         b;
    for (uint32_t i = 0; i < cq_count; i++) {
        emit_cq_config(b, dcore, cq_first + i, cq_counter_addr(counter_buffer_va, dcore, cq_first + i),
                       with_msix, intid);
    }
    const std::vector<uint8_t> & bytes = b.bytes();
    if (bytes.size() > sizeof(out.bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: cq program overflow (%zu B > %zu B)\n", bytes.size(),
                       sizeof(out.bytes));
        return out;  // size 0: the caller must treat this as failure
    }
    memcpy(out.bytes, bytes.data(), bytes.size());
    out.size = (uint32_t) bytes.size();
    return out;
}

// ---------------------------------------------------------------------------
// configureMonitors
// ---------------------------------------------------------------------------

void emit_monitor(cb::builder & b, const monitor_desc & m) {
    // scal Monitor::configure order: config, payload addr hi, payload addr lo,
    // payload data (the arm is written separately, after the whole set)
    b.msg_long(mon_addr(m.dcore, m.mon_id, mon_reg::config), m.config, cb::barrier::none);
    b.msg_long(mon_addr(m.dcore, m.mon_id, mon_reg::pay_addrh), (uint32_t) (m.payload_addr >> 32),
               cb::barrier::none);
    b.msg_long(mon_addr(m.dcore, m.mon_id, mon_reg::pay_addrl), (uint32_t) (m.payload_addr & 0xFFFFFFFFull),
               cb::barrier::none);
    b.msg_long(mon_addr(m.dcore, m.mon_id, mon_reg::pay_data), m.payload_data, cb::barrier::none);
}

void emit_comp_group_monitors(cb::builder & b, const comp_group & g) {
    // 1. reset the long SO this set aggregates into ("set to 1 in long SO
    //    mode (bit 24)" — a plain set-1 would clear the other 3 SOBs)
    b.msg_long(sob_addr(g.dcore, g.long_sob_id), sm_objs::SOB_LONG_RESET, cb::barrier::none);
    // 2. force-order: the first SO of the group starts at 1
    b.msg_long(sob_addr(g.dcore, g.sob_id), sm_objs::sob_obj_word(1, false, false), cb::barrier::none);
    // 3. master monitor: num_writes payload writes, incrementing the long SO
    //    (op=1, long=1, val=1)
    emit_monitor(b, {
                       .dcore        = g.dcore,
                       .mon_id       = g.mon_base,
                       .config       = sm_objs::mon_config_word(false, false, g.master_writes - 1, false),
                       .payload_addr = sob_addr(g.dcore, g.long_sob_id),
                       .payload_data = sm_objs::SOB_LONG_INC,
                   });
    // 4. CQ monitor: payload address = the CQ id, data = counter++
    emit_monitor(b, {
                       .dcore        = g.dcore,
                       .mon_id       = g.mon_base + 1,
                       .config       = sm_objs::mon_config_word(false, true, 0, g.with_isr),
                       .payload_addr = g.cq_id,
                       .payload_data = 1,
                   });
    // 5. in-order monitor: increments the next SOB of the group
    emit_monitor(b, {
                       .dcore        = g.dcore,
                       .mon_id       = g.mon_base + 2,
                       .config       = 0,
                       .payload_addr = sob_addr(g.dcore, g.sob_id + 1),
                       .payload_data = sm_objs::sob_obj_word(1, false, true),
                   });
    // 6. scheduler notification: sched_mon_exp_comp_fence_t into the
    //    scheduler's DCCM queue push register (so it can re-arm the master)
    emit_monitor(b, {
                       .dcore        = g.dcore,
                       .mon_id       = g.mon_base + 3,
                       .config       = 0,
                       .payload_addr = sched_notify_addr(g.sched_dccm),
                       .payload_data = sm_objs::sched_mon_exp_comp_fence(g.comp_group_index, g.mon_base,
                                                                         g.dcore, g.mon_index),
                   });
    // 7. arm the master at CMAX, equality (the group's SOB count saturates)
    b.msg_long(mon_addr(g.dcore, g.mon_base, mon_reg::arm),
               sm_objs::mon_arm_for_sob(g.sob_id, sm_objs::COMP_SYNC_GROUP_CMAX_TARGET, true),
               cb::barrier::none);
}

// ---------------------------------------------------------------------------
// scheduler config
// ---------------------------------------------------------------------------

void fill_scheduler_config(fwcfg::scheduler_config & cfg, const scheduler_cfg_params & p) {
    memset(&cfg, 0, sizeof(cfg));
    cfg.version            = fwcfg::ARC_FW_INIT_CONFIG_VER;
    cfg.psoc_arc_intr_addr = p.psoc_arc_intr_addr;
    for (uint32_t i = 0; i < fwcfg::COMP_SYNC_GROUP_COUNT; i++) {
        const scheduler_cfg_params::csg &    src = p.csg_config[i];
        fwcfg::comp_sync_group_config &      dst = cfg.csg_config[i];
        dst.sob_start_id                = src.sob_start_id;
        dst.sob_count                    = src.sob_count;
        dst.credit_sync_sob_id_base      = src.credit_sync_sob_id_base;
        dst.mon_count                    = src.mon_count;
        dst.mon_group_count              = src.mon_group_count;
        dst.slave_comp_group             = src.slave_comp_group;
        dst.in_order_completion          = src.in_order_completion;
        dst.in_order_monitor_offset      = src.in_order_monitor_offset;
    }
    cfg.so_sets_count = p.so_sets_count;
    for (uint32_t i = 0; i < fwcfg::SO_SET_COUNT; i++) {
        cfg.so_set_config[i].sob_start_id = p.so_set_config[i].sob_start_id;
        cfg.so_set_config[i].mon_id       = p.so_set_config[i].mon_id;
    }
    for (uint32_t i = 0; i < fwcfg::QMAN_ENGINE_GROUP_TYPE_COUNT; i++) {
        cfg.eng_grp_cfg[i].engine_count_in_group = p.eng_grp_cfg[i].engine_count_in_group;
        cfg.eng_grp_cfg[i].dup_trans_data_q_addr = p.eng_grp_cfg[i].dup_trans_data_q_addr;
    }
    // scal binary-copies a synapse struct; [0] is the sync scheme, [1]/[2] the
    // captured 0x10001 pair
    cfg.synapse_params.params[0] = p.sync_scheme;
    cfg.synapse_params.params[1] = 0x00010001;
    cfg.synapse_params.params[2] = 0x00010001;
    cfg.synapse_params.params[3] = 1;
}

// scal's own scheduler_config for arc 1 (scaleout_receive), captured 2026-10-26
// with the CB oracle (a LIN_DMA source of DeviceDmaBuffer::commit). Layout
// per our vendored struct: 4 slave completion groups on dcore1's SM
// (sob_start 0x2000 + 0x180*i, credit SOBs 0x4036+2i), no so-sets, two
// engine groups (1 TPC queue, 3 EDMA queues).
static const uint32_t k_scheduler_config_ref[sizeof(fwcfg::scheduler_config) / 4] = {
    0x0000001a, 0x00002000, 0x00000040, 0x00004036, 0x0000000a, 0x00000004, 0x00000001, 0x00000001,
    0x00000002, 0x00000000, 0x00000000, 0x00002180, 0x00000040, 0x00004038, 0x0000000a, 0x00000004,
    0x00000001, 0x00000001, 0x00000002, 0x00000000, 0x00000000, 0x00002300, 0x00000040, 0x0000403a,
    0x0000000a, 0x00000004, 0x00000001, 0x00000001, 0x00000002, 0x00000000, 0x00000000, 0x00002480,
    0x00000040, 0x0000403c, 0x0000000a, 0x00000004, 0x00000001, 0x00000001, 0x00000002, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000001, 0x00000000, 0x00000000, 0xf4a09294, 0x00000000, 0x00000000, 0x00000000,
    0x00000003, 0x00000000, 0x00000000, 0xf4a09240, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0xfcc4b13c, 0x00000001, 0x00010001, 0x00010001, 0x00000001, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000,
};
static_assert(sizeof(k_scheduler_config_ref) == sizeof(fwcfg::scheduler_config),
              "captured scheduler config must be exactly one struct");

bool fill_scheduler_config_ref(uint8_t * dst, uint32_t size) {
    if (dst == nullptr || size < sizeof(k_scheduler_config_ref)) {
        return false;
    }
    memset(dst, 0, size);
    memcpy(dst, k_scheduler_config_ref, sizeof(k_scheduler_config_ref));
    return true;
}

// ---------------------------------------------------------------------------
// the scheduler core-config program (payload 80, arc 1)
// ---------------------------------------------------------------------------

// scal's per-cluster monitor head for arc 1: 52 MsgLongs into dcore2's SM
// OBJS block (monitor config/payload registers for mons 42-53, the arms for
// 43-53) — configureMonitors output merged into the same CpDma payload. Every
// address is an SM register, so the table replays verbatim.
struct msg_long_pair {
    uint64_t addr;
    uint32_t value;
};
static const msg_long_pair k_sched_cluster_head[] = {
    {0x1000007ffc5100a8ull, 0x00000040}, {0x1000007ffc50a0a8ull, 0x1000007f},
    {0x1000007ffc5080a8ull, 0xfcea8580}, {0x1000007ffc50c0a8ull, 0x0000000b},
    {0x1000007ffc5100acull, 0x00000000}, {0x1000007ffc50a0acull, 0x1000007f},
    {0x1000007ffc5080acull, 0xfc500038}, {0x1000007ffc50c0acull, 0x8000fffd},
    {0x1000007ffc5100b0ull, 0x00000000}, {0x1000007ffc50a0b0ull, 0x1000007f},
    {0x1000007ffc5080b0ull, 0xfc50e0a8}, {0x1000007ffc50c0b0ull, 0x0006bf01},
    {0x1000007ffc50e0a8ull, 0x0006bf01}, {0x1000007ffc5100b4ull, 0x00000040},
    {0x1000007ffc50a0b4ull, 0x1000007f}, {0x1000007ffc5080b4ull, 0xfcea8580},
    {0x1000007ffc50c0b4ull, 0x0000000b}, {0x1000007ffc5100b8ull, 0x00000000},
    {0x1000007ffc50a0b8ull, 0x1000007f}, {0x1000007ffc5080b8ull, 0xfc50003c},
    {0x1000007ffc50c0b8ull, 0x8000fffd}, {0x1000007ffc5100bcull, 0x00000000},
    {0x1000007ffc50a0bcull, 0x1000007f}, {0x1000007ffc5080bcull, 0xfc50e0b4},
    {0x1000007ffc50c0bcull, 0x00067f01}, {0x1000007ffc50e0b4ull, 0x00067f01},
    {0x1000007ffc5100c0ull, 0x00000040}, {0x1000007ffc50a0c0ull, 0x1000007f},
    {0x1000007ffc5080c0ull, 0xfcea8580}, {0x1000007ffc50c0c0ull, 0x00000007},
    {0x1000007ffc5100c4ull, 0x00000000}, {0x1000007ffc50a0c4ull, 0x1000007f},
    {0x1000007ffc5080c4ull, 0xfc500040}, {0x1000007ffc50c0c4ull, 0x8000ffff},
    {0x1000007ffc5100c8ull, 0x00000000}, {0x1000007ffc50a0c8ull, 0x1000007f},
    {0x1000007ffc5080c8ull, 0xfc50e0c0}, {0x1000007ffc50c0c8ull, 0x0002fe02},
    {0x1000007ffc50e0c0ull, 0x0002fe02}, {0x1000007ffc5100ccull, 0x00000040},
    {0x1000007ffc50a0ccull, 0x1000007f}, {0x1000007ffc5080ccull, 0xfcea8580},
    {0x1000007ffc50c0ccull, 0x00000007}, {0x1000007ffc5100d0ull, 0x00000000},
    {0x1000007ffc50a0d0ull, 0x1000007f}, {0x1000007ffc5080d0ull, 0xfc500044},
    {0x1000007ffc50c0d0ull, 0x8000ffff}, {0x1000007ffc5100d4ull, 0x00000000},
    {0x1000007ffc50a0d4ull, 0x1000007f}, {0x1000007ffc5080d4ull, 0xfc50e0cc},
    {0x1000007ffc50c0d4ull, 0x0002fd02}, {0x1000007ffc50e0ccull, 0x0002fd02},
};
static_assert(sizeof(k_sched_cluster_head) == SCHED_HEAD_BYTES,
              "the captured head is 52 MsgLongs");

// scal's dup-eng tail for arc 1: 8 MsgShorts through base 3 (the ARC's AUX
// block) at DUP_ENG offsets — dup_edma_eng_addr_0/1/2, dup_pdma_eng_addr_0,
// dup_edma_eng_mask, dup_pdma_eng_mask, dup_grp_eng_addr_offset[2]/[3]
struct msg_short_pair {
    uint16_t offset;  // base-3 offset: 0x1000+ reaches the DUP_ENG block
    uint32_t value;
};
static const msg_short_pair k_sched_dup_tail[] = {
    {0x10d4, 0x000045d8}, {0x10d8, 0x000047c8}, {0x10dc, 0x000047d8}, {0x10f4, 0x00004c98},
    {0x1208, 0x00000007}, {0x120c, 0x00000001}, {0x12e0, 0x00000588}, {0x12e4, 0x00000580},
};
static_assert(sizeof(k_sched_dup_tail) == SCHED_TAIL_BYTES / 8 * 8, "the captured tail is 8 MsgShorts");

bringup_program build_scheduler_program(const core_config & c) {
    bringup_program out = {};

    // the core-config half: a farm scheduler program does NOT seed cp_msg_base2
    // (only base3), so the BASE2 stage must be off — the captured programs all
    // start at the base3 WReg32 pair
    core_config cc = c;
    cc.stages &= ~(uint32_t) CFG_STAGE_BASE2;
    const bringup_program core = scal_init_build_config_program(cc);
    if (core.size == 0) {
        return out;
    }

    cb::builder b;
    for (const msg_long_pair & w : k_sched_cluster_head) {
        b.msg_long(w.addr, w.value, cb::barrier::none);
    }
    b.raw_bytes(core.bytes, core.size);
    for (const msg_short_pair & w : k_sched_dup_tail) {
        b.msg_short_raw(AUX_MSG_BASE_INDEX, w.offset, w.value, cb::barrier::none);
    }

    const std::vector<uint8_t> & bytes = b.bytes();
    if (bytes.size() > sizeof(out.bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: scheduler program overflow (%zu B > %zu B)\n", bytes.size(),
                       sizeof(out.bytes));
        return out;
    }
    memcpy(out.bytes, bytes.data(), bytes.size());
    out.size = (uint32_t) bytes.size();
    return out;
}

} // namespace ggml::gaudi::smsync
