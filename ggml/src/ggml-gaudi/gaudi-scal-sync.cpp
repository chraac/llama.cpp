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
#include <vector>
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

// scal's complete core-config program for arc 0 (compute_media), qid 60,
// 3584 B: 182 monitor MsgLongs (dcore2 groups), the base3/fence preamble, the
// 32 region/scratchpad aux writes, and the DUP_ENG tail that enables the LBW
// fork (offsets 0x1000+ / 0x12e8) - the part the synthesized program lacks.
static const uint32_t k_sched_arc0_program[896] = {
    0x00000040, 0x03000000, 0xfc510000, 0x1000007f, 0x1000007f, 0x03000000, 0xfc50a000, 0x1000007f,
    0xfce88580, 0x03000000, 0xfc508000, 0x1000007f, 0x0000000b, 0x03000000, 0xfc50c000, 0x1000007f,
    0x00000000, 0x03000000, 0xfc510004, 0x1000007f, 0x1000007f, 0x03000000, 0xfc50a004, 0x1000007f,
    0xfc500000, 0x03000000, 0xfc508004, 0x1000007f, 0x8000fffb, 0x03000000, 0xfc50c004, 0x1000007f,
    0x00000000, 0x03000000, 0xfc510008, 0x1000007f, 0x1000007f, 0x03000000, 0xfc50a008, 0x1000007f,
    0xfc50e000, 0x03000000, 0xfc508008, 0x1000007f, 0x000afe00, 0x03000000, 0xfc50c008, 0x1000007f,
    0x000afe00, 0x03000000, 0xfc50e000, 0x1000007f, 0x00000040, 0x03000000, 0xfc51000c, 0x1000007f,
    0x1000007f, 0x03000000, 0xfc50a00c, 0x1000007f, 0xfce88580, 0x03000000, 0xfc50800c, 0x1000007f,
    0x0000000b, 0x03000000, 0xfc50c00c, 0x1000007f, 0x00000000, 0x03000000, 0xfc510010, 0x1000007f,
    0x1000007f, 0x03000000, 0xfc50a010, 0x1000007f, 0xfc500004, 0x03000000, 0xfc508010, 0x1000007f,
    0x8000fffb, 0x03000000, 0xfc50c010, 0x1000007f, 0x00000000, 0x03000000, 0xfc510014, 0x1000007f,
    0x1000007f, 0x03000000, 0xfc50a014, 0x1000007f, 0xfc50e00c, 0x03000000, 0xfc508014, 0x1000007f,
    0x000afd00, 0x03000000, 0xfc50c014, 0x1000007f, 0x000afd00, 0x03000000, 0xfc50e00c, 0x1000007f,
    0x00000040, 0x03000000, 0xfc510018, 0x1000007f, 0x1000007f, 0x03000000, 0xfc50a018, 0x1000007f,
    0xfce88580, 0x03000000, 0xfc508018, 0x1000007f, 0x00000007, 0x03000000, 0xfc50c018, 0x1000007f,
    0x00000000, 0x03000000, 0xfc51001c, 0x1000007f, 0x1000007f, 0x03000000, 0xfc50a01c, 0x1000007f,
    0xfc500008, 0x03000000, 0xfc50801c, 0x1000007f, 0x8000ffe8, 0x03000000, 0xfc50c01c, 0x1000007f,
    0x00000000, 0x03000000, 0xfc510020, 0x1000007f, 0x1000007f, 0x03000000, 0xfc50a020, 0x1000007f,
    0xfc50e018, 0x03000000, 0xfc508020, 0x1000007f, 0x0030fb00, 0x03000000, 0xfc50c020, 0x1000007f,
    0x0030fb00, 0x03000000, 0xfc50e018, 0x1000007f, 0x00000040, 0x03000000, 0xfc510024, 0x1000007f,
    0x1000007f, 0x03000000, 0xfc50a024, 0x1000007f, 0xfce88580, 0x03000000, 0xfc508024, 0x1000007f,
    0x00000007, 0x03000000, 0xfc50c024, 0x1000007f, 0x00000000, 0x03000000, 0xfc510028, 0x1000007f,
    0x1000007f, 0x03000000, 0xfc50a028, 0x1000007f, 0xfc50000c, 0x03000000, 0xfc508028, 0x1000007f,
    0x8000ffe8, 0x03000000, 0xfc50c028, 0x1000007f, 0x00000000, 0x03000000, 0xfc51002c, 0x1000007f,
    0x1000007f, 0x03000000, 0xfc50a02c, 0x1000007f, 0xfc50e024, 0x03000000, 0xfc50802c, 0x1000007f,
    0x0030f700, 0x03000000, 0xfc50c02c, 0x1000007f, 0x0030f700, 0x03000000, 0xfc50e024, 0x1000007f,
    0x00000040, 0x03000000, 0xfc510030, 0x1000007f, 0x1000007f, 0x03000000, 0xfc50a030, 0x1000007f,
    0xfce88580, 0x03000000, 0xfc508030, 0x1000007f, 0x00000003, 0x03000000, 0xfc50c030, 0x1000007f,
    0x00000000, 0x03000000, 0xfc510034, 0x1000007f, 0x1000007f, 0x03000000, 0xfc50a034, 0x1000007f,
    0xfc500010, 0x03000000, 0xfc508034, 0x1000007f, 0x8000fffe, 0x03000000, 0xfc50c034, 0x1000007f,
    0x00000000, 0x03000000, 0xfc510038, 0x1000007f, 0x1000007f, 0x03000000, 0xfc50a038, 0x1000007f,
    0xfc50e030, 0x03000000, 0xfc508038, 0x1000007f, 0x0004ef00, 0x03000000, 0xfc50c038, 0x1000007f,
    0x0004ef00, 0x03000000, 0xfc50e030, 0x1000007f, 0x00000040, 0x03000000, 0xfc51003c, 0x1000007f,
    0x1000007f, 0x03000000, 0xfc50a03c, 0x1000007f, 0xfce88580, 0x03000000, 0xfc50803c, 0x1000007f,
    0x00000003, 0x03000000, 0xfc50c03c, 0x1000007f, 0x00000000, 0x03000000, 0xfc510040, 0x1000007f,
    0x1000007f, 0x03000000, 0xfc50a040, 0x1000007f, 0xfc500014, 0x03000000, 0xfc508040, 0x1000007f,
    0x8000fffe, 0x03000000, 0xfc50c040, 0x1000007f, 0x00000000, 0x03000000, 0xfc510044, 0x1000007f,
    0x1000007f, 0x03000000, 0xfc50a044, 0x1000007f, 0xfc50e03c, 0x03000000, 0xfc508044, 0x1000007f,
    0x0004df00, 0x03000000, 0xfc50c044, 0x1000007f, 0x0004df00, 0x03000000, 0xfc50e03c, 0x1000007f,
    0x00000040, 0x03000000, 0xfc510048, 0x1000007f, 0x1000007f, 0x03000000, 0xfc50a048, 0x1000007f,
    0xfce88580, 0x03000000, 0xfc508048, 0x1000007f, 0x0000001b, 0x03000000, 0xfc50c048, 0x1000007f,
    0x00000000, 0x03000000, 0xfc51004c, 0x1000007f, 0x1000007f, 0x03000000, 0xfc50a04c, 0x1000007f,
    0xfc500018, 0x03000000, 0xfc50804c, 0x1000007f, 0x8000ffff, 0x03000000, 0xfc50c04c, 0x1000007f,
    0x00000000, 0x03000000, 0xfc510050, 0x1000007f, 0x1000007f, 0x03000000, 0xfc50a050, 0x1000007f,
    0xfc50e048, 0x03000000, 0xfc508050, 0x1000007f, 0x0002bf00, 0x03000000, 0xfc50c050, 0x1000007f,
    0x0002bf00, 0x03000000, 0xfc50e048, 0x1000007f, 0x00000040, 0x03000000, 0xfc510054, 0x1000007f,
    0x1000007f, 0x03000000, 0xfc50a054, 0x1000007f, 0xfce88580, 0x03000000, 0xfc508054, 0x1000007f,
    0x0000001b, 0x03000000, 0xfc50c054, 0x1000007f, 0x00000000, 0x03000000, 0xfc510058, 0x1000007f,
    0x1000007f, 0x03000000, 0xfc50a058, 0x1000007f, 0xfc50001c, 0x03000000, 0xfc508058, 0x1000007f,
    0x8000ffff, 0x03000000, 0xfc50c058, 0x1000007f, 0x00000000, 0x03000000, 0xfc51005c, 0x1000007f,
    0x1000007f, 0x03000000, 0xfc50a05c, 0x1000007f, 0xfc50e054, 0x03000000, 0xfc50805c, 0x1000007f,
    0x00027f00, 0x03000000, 0xfc50c05c, 0x1000007f, 0x00027f00, 0x03000000, 0xfc50e054, 0x1000007f,
    0x00000040, 0x03000000, 0xfc510060, 0x1000007f, 0x1000007f, 0x03000000, 0xfc50a060, 0x1000007f,
    0xfce88580, 0x03000000, 0xfc508060, 0x1000007f, 0x00000017, 0x03000000, 0xfc50c060, 0x1000007f,
    0x00000000, 0x03000000, 0xfc510064, 0x1000007f, 0x1000007f, 0x03000000, 0xfc50a064, 0x1000007f,
    0xfc500020, 0x03000000, 0xfc508064, 0x1000007f, 0x8000ffff, 0x03000000, 0xfc50c064, 0x1000007f,
    0x00000000, 0x03000000, 0xfc510068, 0x1000007f, 0x1000007f, 0x03000000, 0xfc50a068, 0x1000007f,
    0xfc50e060, 0x03000000, 0xfc508068, 0x1000007f, 0x0002fe01, 0x03000000, 0xfc50c068, 0x1000007f,
    0x0002fe01, 0x03000000, 0xfc50e060, 0x1000007f, 0x00000040, 0x03000000, 0xfc51006c, 0x1000007f,
    0x1000007f, 0x03000000, 0xfc50a06c, 0x1000007f, 0xfce88580, 0x03000000, 0xfc50806c, 0x1000007f,
    0x00000017, 0x03000000, 0xfc50c06c, 0x1000007f, 0x00000000, 0x03000000, 0xfc510070, 0x1000007f,
    0x1000007f, 0x03000000, 0xfc50a070, 0x1000007f, 0xfc500024, 0x03000000, 0xfc508070, 0x1000007f,
    0x8000ffff, 0x03000000, 0xfc50c070, 0x1000007f, 0x00000000, 0x03000000, 0xfc510074, 0x1000007f,
    0x1000007f, 0x03000000, 0xfc50a074, 0x1000007f, 0xfc50e06c, 0x03000000, 0xfc508074, 0x1000007f,
    0x0002fd01, 0x03000000, 0xfc50c074, 0x1000007f, 0x0002fd01, 0x03000000, 0xfc50e06c, 0x1000007f,
    0x00000040, 0x03000000, 0xfc510078, 0x1000007f, 0x1000007f, 0x03000000, 0xfc50a078, 0x1000007f,
    0xfce88580, 0x03000000, 0xfc508078, 0x1000007f, 0x00000013, 0x03000000, 0xfc50c078, 0x1000007f,
    0x00000000, 0x03000000, 0xfc51007c, 0x1000007f, 0x1000007f, 0x03000000, 0xfc50a07c, 0x1000007f,
    0xfc500028, 0x03000000, 0xfc50807c, 0x1000007f, 0x8000ffff, 0x03000000, 0xfc50c07c, 0x1000007f,
    0x00000000, 0x03000000, 0xfc510080, 0x1000007f, 0x1000007f, 0x03000000, 0xfc50a080, 0x1000007f,
    0xfc50e078, 0x03000000, 0xfc508080, 0x1000007f, 0x0002fb01, 0x03000000, 0xfc50c080, 0x1000007f,
    0x0002fb01, 0x03000000, 0xfc50e078, 0x1000007f, 0x00000040, 0x03000000, 0xfc510084, 0x1000007f,
    0x1000007f, 0x03000000, 0xfc50a084, 0x1000007f, 0xfce88580, 0x03000000, 0xfc508084, 0x1000007f,
    0x00000013, 0x03000000, 0xfc50c084, 0x1000007f, 0x00000000, 0x03000000, 0xfc510088, 0x1000007f,
    0x1000007f, 0x03000000, 0xfc50a088, 0x1000007f, 0xfc50002c, 0x03000000, 0xfc508088, 0x1000007f,
    0x8000ffff, 0x03000000, 0xfc50c088, 0x1000007f, 0x00000000, 0x03000000, 0xfc51008c, 0x1000007f,
    0x1000007f, 0x03000000, 0xfc50a08c, 0x1000007f, 0xfc50e084, 0x03000000, 0xfc50808c, 0x1000007f,
    0x0002f701, 0x03000000, 0xfc50c08c, 0x1000007f, 0x0002f701, 0x03000000, 0xfc50e084, 0x1000007f,
    0x00000040, 0x03000000, 0xfc510090, 0x1000007f, 0x1000007f, 0x03000000, 0xfc50a090, 0x1000007f,
    0xfce88580, 0x03000000, 0xfc508090, 0x1000007f, 0x0000000f, 0x03000000, 0xfc50c090, 0x1000007f,
    0x00000000, 0x03000000, 0xfc510094, 0x1000007f, 0x1000007f, 0x03000000, 0xfc50a094, 0x1000007f,
    0xfc500030, 0x03000000, 0xfc508094, 0x1000007f, 0x8000fffe, 0x03000000, 0xfc50c094, 0x1000007f,
    0x00000000, 0x03000000, 0xfc510098, 0x1000007f, 0x1000007f, 0x03000000, 0xfc50a098, 0x1000007f,
    0xfc50e090, 0x03000000, 0xfc508098, 0x1000007f, 0x0004ef01, 0x03000000, 0xfc50c098, 0x1000007f,
    0x0004ef01, 0x03000000, 0xfc50e090, 0x1000007f, 0x00000040, 0x03000000, 0xfc51009c, 0x1000007f,
    0x1000007f, 0x03000000, 0xfc50a09c, 0x1000007f, 0xfce88580, 0x03000000, 0xfc50809c, 0x1000007f,
    0x0000000f, 0x03000000, 0xfc50c09c, 0x1000007f, 0x00000000, 0x03000000, 0xfc5100a0, 0x1000007f,
    0x1000007f, 0x03000000, 0xfc50a0a0, 0x1000007f, 0xfc500034, 0x03000000, 0xfc5080a0, 0x1000007f,
    0x8000fffe, 0x03000000, 0xfc50c0a0, 0x1000007f, 0x00000000, 0x03000000, 0xfc5100a4, 0x1000007f,
    0x1000007f, 0x03000000, 0xfc50a0a4, 0x1000007f, 0xfc50e09c, 0x03000000, 0xfc5080a4, 0x1000007f,
    0x0004df01, 0x03000000, 0xfc50c0a4, 0x1000007f, 0x0004df01, 0x03000000, 0xfc50e09c, 0x1000007f,
    0xfce88000, 0x01a27800, 0x1000007f, 0x01a28c00, 0x00000000, 0x01a2f000, 0x01000020, 0x0d000000,
    0x00010001, 0x08000000, 0x10016001, 0x04c00154, 0x00000005, 0x04c00150, 0x00000000, 0x04c00170,
    0x10016001, 0x04c00134, 0x00000005, 0x04c00130, 0x10016001, 0x04c0019c, 0x00000005, 0x04c00180,
    0x10016001, 0x04c0015c, 0x00000005, 0x04c00158, 0x00000000, 0x04c00174, 0x10016001, 0x04c00164,
    0x00000005, 0x04c00160, 0x00000000, 0x04c00178, 0x10016001, 0x04c0016c, 0x00000005, 0x04c00168,
    0x00000000, 0x04c0017c, 0xfff07800, 0x04c0013c, 0x00000009, 0x04c00138, 0x10016001, 0x04c001a0,
    0x00000005, 0x04c00184, 0x10016001, 0x04c001a4, 0x00000005, 0x04c00188, 0x10016001, 0x04c001a8,
    0x00000005, 0x04c0018c, 0x10016001, 0x04c001ac, 0x00000005, 0x04c00190, 0x10016001, 0x04c001b0,
    0x00000005, 0x04c00194, 0x00000000, 0x04c00114, 0xf420a2a0, 0x04c00300, 0x52000000, 0x04c00304,
    0x0000050c, 0x04c00308, 0x00004008, 0x04c01000, 0x00004018, 0x04c01004, 0x00004028, 0x04c01008,
    0x00004038, 0x04c0100c, 0x00004048, 0x04c01010, 0x00004058, 0x04c01014, 0x00004208, 0x04c01018,
    0x00004218, 0x04c0101c, 0x00004228, 0x04c01020, 0x00004238, 0x04c01024, 0x00004248, 0x04c01028,
    0x00004258, 0x04c0102c, 0x00004408, 0x04c01030, 0x00004418, 0x04c01034, 0x00004428, 0x04c01038,
    0x00004438, 0x04c0103c, 0x00004448, 0x04c01040, 0x00004458, 0x04c01044, 0x00004608, 0x04c01048,
    0x00004618, 0x04c0104c, 0x00004628, 0x04c01050, 0x00004638, 0x04c01054, 0x00004648, 0x04c01058,
    0x00004658, 0x04c0105c, 0x000040c8, 0x04c01064, 0x000044c8, 0x04c01068, 0x00004c88, 0x04c01074,
    0x000041c8, 0x04c010d4, 0x000041d8, 0x04c010d8, 0x000043c8, 0x04c010dc, 0x000043d8, 0x04c010e0,
    0x000045c8, 0x04c010e4, 0x00004c98, 0x04c010f4, 0x00004e08, 0x04c010fc, 0x00004e18, 0x04c01100,
    0x00ffffff, 0x04c01200, 0x00000003, 0x04c01204, 0x0000001f, 0x04c01208, 0x00000001, 0x04c0120c,
    0x00000003, 0x04c01210, 0x00000001, 0x04c0121c, 0x00000580, 0x04c012d8, 0x00000580, 0x04c012dc,
    0x00000580, 0x04c012e0, 0x00000580, 0x04c012e4, 0x00000580, 0x04c012e8, 0x00000580, 0x04c012f4,
};
static constexpr uint32_t k_sched_arc0_program_bytes = 3584;

// ---------------------------------------------------------------------------
// the captured sync-manager monitor environment (configureMonitors)
//
// scal programs and *arms* 175 monitors across dcore1-3 at init (the 10-
// monitor completion-group sets, the SO-set reset monitors and the
// scheduler-notification monitors). The FW's pre-init re-arms monitors,
// so its environment must carry scal's payloads: replayed byte-for-byte
// from the 2026-10-26 capture (dumps stay offline).
// ---------------------------------------------------------------------------

// captured arc1 side (dcore1 monitors + SOB resets): 944 MsgLong register writes (payload 5, 15104 B)
static const sm_replay_pair k_sm_replay_5[] = {
    {0x1000007ffc701600ull, 0x01000000}, {0x1000007ffc300000ull, 0x00000001}, {0x1000007ffc310000ull, 0x00000060}, {0x1000007ffc30a000ull, 0x1000007f},
    {0x1000007ffc308000ull, 0xfc701600}, {0x1000007ffc30c000ull, 0x81000001}, {0x1000007ffc310004ull, 0x00000010}, {0x1000007ffc30a004ull, 0x00000000},
    {0x1000007ffc308004ull, 0x00000000}, {0x1000007ffc30c004ull, 0x00000001}, {0x1000007ffc310008ull, 0x00000000}, {0x1000007ffc30a008ull, 0x1000007f},
    {0x1000007ffc308008ull, 0xfc300004}, {0x1000007ffc30c008ull, 0x80000001}, {0x1000007ffc31000cull, 0x00000000}, {0x1000007ffc30a00cull, 0x1000007f},
    {0x1000007ffc30800cull, 0xfc30e010}, {0x1000007ffc30c00cull, 0x0000fe00}, {0x1000007ffc310010ull, 0x00000060}, {0x1000007ffc30a010ull, 0x1000007f},
    {0x1000007ffc308010ull, 0xfcee8580}, {0x1000007ffc30c010ull, 0x00000001}, {0x1000007ffc310014ull, 0x00000000}, {0x1000007ffc30a014ull, 0x1000007f},
    {0x1000007ffc308014ull, 0xfc6c8580}, {0x1000007ffc30c014ull, 0x00000001}, {0x1000007ffc310018ull, 0x00000000}, {0x1000007ffc30a018ull, 0x1000007f},
    {0x1000007ffc308018ull, 0xfcea8580}, {0x1000007ffc30c018ull, 0x00000001}, {0x1000007ffc31001cull, 0x00000000}, {0x1000007ffc30a01cull, 0x1000007f},
    {0x1000007ffc30801cull, 0xfc30e020}, {0x1000007ffc30c01cull, 0x0000fe00}, {0x1000007ffc310020ull, 0x00000020}, {0x1000007ffc30a020ull, 0x1000007f},
    {0x1000007ffc308020ull, 0xfcec8580}, {0x1000007ffc30c020ull, 0x00000001}, {0x1000007ffc310024ull, 0x00000000}, {0x1000007ffc30a024ull, 0x1000007f},
    {0x1000007ffc308024ull, 0xfc2c8580}, {0x1000007ffc30c024ull, 0x00020001}, {0x1000007ffc30e000ull, 0x8001fe00}, {0x1000007ffc310028ull, 0x00000060},
    {0x1000007ffc30a028ull, 0x1000007f}, {0x1000007ffc308028ull, 0xfc701600}, {0x1000007ffc30c028ull, 0x81000001}, {0x1000007ffc31002cull, 0x00000010},
    {0x1000007ffc30a02cull, 0x00000000}, {0x1000007ffc30802cull, 0x00000000}, {0x1000007ffc30c02cull, 0x00000001}, {0x1000007ffc310030ull, 0x00000000},
    {0x1000007ffc30a030ull, 0x1000007f}, {0x1000007ffc308030ull, 0xfc300008}, {0x1000007ffc30c030ull, 0x80000001}, {0x1000007ffc310034ull, 0x00000000},
    {0x1000007ffc30a034ull, 0x1000007f}, {0x1000007ffc308034ull, 0xfc30e038}, {0x1000007ffc30c034ull, 0x0000fd00}, {0x1000007ffc310038ull, 0x00000060},
    {0x1000007ffc30a038ull, 0x1000007f}, {0x1000007ffc308038ull, 0xfcee8580}, {0x1000007ffc30c038ull, 0x00000001}, {0x1000007ffc31003cull, 0x00000000},
    {0x1000007ffc30a03cull, 0x1000007f}, {0x1000007ffc30803cull, 0xfc6c8580}, {0x1000007ffc30c03cull, 0x00000001}, {0x1000007ffc310040ull, 0x00000000},
    {0x1000007ffc30a040ull, 0x1000007f}, {0x1000007ffc308040ull, 0xfcea8580}, {0x1000007ffc30c040ull, 0x00000001}, {0x1000007ffc310044ull, 0x00000000},
    {0x1000007ffc30a044ull, 0x1000007f}, {0x1000007ffc308044ull, 0xfc30e048}, {0x1000007ffc30c044ull, 0x0000fd00}, {0x1000007ffc310048ull, 0x00000020},
    {0x1000007ffc30a048ull, 0x1000007f}, {0x1000007ffc308048ull, 0xfcec8580}, {0x1000007ffc30c048ull, 0x00000001}, {0x1000007ffc31004cull, 0x00000000},
    {0x1000007ffc30a04cull, 0x1000007f}, {0x1000007ffc30804cull, 0xfc2c8580}, {0x1000007ffc30c04cull, 0x000a0281}, {0x1000007ffc30e028ull, 0x8001fd00},
    {0x1000007ffc310050ull, 0x00000060}, {0x1000007ffc30a050ull, 0x1000007f}, {0x1000007ffc308050ull, 0xfc701600}, {0x1000007ffc30c050ull, 0x81000001},
    {0x1000007ffc310054ull, 0x00000010}, {0x1000007ffc30a054ull, 0x00000000}, {0x1000007ffc308054ull, 0x00000000}, {0x1000007ffc30c054ull, 0x00000001},
    {0x1000007ffc310058ull, 0x00000000}, {0x1000007ffc30a058ull, 0x1000007f}, {0x1000007ffc308058ull, 0xfc30000c}, {0x1000007ffc30c058ull, 0x80000001},
    {0x1000007ffc31005cull, 0x00000000}, {0x1000007ffc30a05cull, 0x1000007f}, {0x1000007ffc30805cull, 0xfc30e060}, {0x1000007ffc30c05cull, 0x0000fb00},
    {0x1000007ffc310060ull, 0x00000060}, {0x1000007ffc30a060ull, 0x1000007f}, {0x1000007ffc308060ull, 0xfcee8580}, {0x1000007ffc30c060ull, 0x00000001},
    {0x1000007ffc310064ull, 0x00000000}, {0x1000007ffc30a064ull, 0x1000007f}, {0x1000007ffc308064ull, 0xfc6c8580}, {0x1000007ffc30c064ull, 0x00000001},
    {0x1000007ffc310068ull, 0x00000000}, {0x1000007ffc30a068ull, 0x1000007f}, {0x1000007ffc308068ull, 0xfcea8580}, {0x1000007ffc30c068ull, 0x00000001},
    {0x1000007ffc31006cull, 0x00000000}, {0x1000007ffc30a06cull, 0x1000007f}, {0x1000007ffc30806cull, 0xfc30e070}, {0x1000007ffc30c06cull, 0x0000fb00},
    {0x1000007ffc310070ull, 0x00000020}, {0x1000007ffc30a070ull, 0x1000007f}, {0x1000007ffc308070ull, 0xfcec8580}, {0x1000007ffc30c070ull, 0x00000001},
    {0x1000007ffc310074ull, 0x00000000}, {0x1000007ffc30a074ull, 0x1000007f}, {0x1000007ffc308074ull, 0xfc2c8580}, {0x1000007ffc30c074ull, 0x00120501},
    {0x1000007ffc30e050ull, 0x8001fb00}, {0x1000007ffc310078ull, 0x00000060}, {0x1000007ffc30a078ull, 0x1000007f}, {0x1000007ffc308078ull, 0xfc701600},
    {0x1000007ffc30c078ull, 0x81000001}, {0x1000007ffc31007cull, 0x00000010}, {0x1000007ffc30a07cull, 0x00000000}, {0x1000007ffc30807cull, 0x00000000},
    {0x1000007ffc30c07cull, 0x00000001}, {0x1000007ffc310080ull, 0x00000000}, {0x1000007ffc30a080ull, 0x1000007f}, {0x1000007ffc308080ull, 0xfc300010},
    {0x1000007ffc30c080ull, 0x80000001}, {0x1000007ffc310084ull, 0x00000000}, {0x1000007ffc30a084ull, 0x1000007f}, {0x1000007ffc308084ull, 0xfc30e088},
    {0x1000007ffc30c084ull, 0x0000f700}, {0x1000007ffc310088ull, 0x00000060}, {0x1000007ffc30a088ull, 0x1000007f}, {0x1000007ffc308088ull, 0xfcee8580},
    {0x1000007ffc30c088ull, 0x00000001}, {0x1000007ffc31008cull, 0x00000000}, {0x1000007ffc30a08cull, 0x1000007f}, {0x1000007ffc30808cull, 0xfc6c8580},
    {0x1000007ffc30c08cull, 0x00000001}, {0x1000007ffc310090ull, 0x00000000}, {0x1000007ffc30a090ull, 0x1000007f}, {0x1000007ffc308090ull, 0xfcea8580},
    {0x1000007ffc30c090ull, 0x00000001}, {0x1000007ffc310094ull, 0x00000000}, {0x1000007ffc30a094ull, 0x1000007f}, {0x1000007ffc308094ull, 0xfc30e098},
    {0x1000007ffc30c094ull, 0x0000f700}, {0x1000007ffc310098ull, 0x00000020}, {0x1000007ffc30a098ull, 0x1000007f}, {0x1000007ffc308098ull, 0xfcec8580},
    {0x1000007ffc30c098ull, 0x00000001}, {0x1000007ffc31009cull, 0x00000000}, {0x1000007ffc30a09cull, 0x1000007f}, {0x1000007ffc30809cull, 0xfc2c8580},
    {0x1000007ffc30c09cull, 0x001a0781}, {0x1000007ffc30e078ull, 0x8001f700}, {0x1000007ffc701620ull, 0x01000000}, {0x1000007ffc300600ull, 0x00000001},
    {0x1000007ffc3100a0ull, 0x00000060}, {0x1000007ffc30a0a0ull, 0x1000007f}, {0x1000007ffc3080a0ull, 0xfc701620}, {0x1000007ffc30c0a0ull, 0x81000001},
    {0x1000007ffc3100a4ull, 0x00000010}, {0x1000007ffc30a0a4ull, 0x00000000}, {0x1000007ffc3080a4ull, 0x00000001}, {0x1000007ffc30c0a4ull, 0x00000001},
    {0x1000007ffc3100a8ull, 0x00000000}, {0x1000007ffc30a0a8ull, 0x1000007f}, {0x1000007ffc3080a8ull, 0xfc300604}, {0x1000007ffc30c0a8ull, 0x80000001},
    {0x1000007ffc3100acull, 0x00000000}, {0x1000007ffc30a0acull, 0x1000007f}, {0x1000007ffc3080acull, 0xfc30e0b0}, {0x1000007ffc30c0acull, 0x0000fe30},
    {0x1000007ffc3100b0ull, 0x00000060}, {0x1000007ffc30a0b0ull, 0x1000007f}, {0x1000007ffc3080b0ull, 0xfcee8580}, {0x1000007ffc30c0b0ull, 0x00000005},
    {0x1000007ffc3100b4ull, 0x00000000}, {0x1000007ffc30a0b4ull, 0x1000007f}, {0x1000007ffc3080b4ull, 0xfc6c8580}, {0x1000007ffc30c0b4ull, 0x00000005},
    {0x1000007ffc3100b8ull, 0x00000000}, {0x1000007ffc30a0b8ull, 0x1000007f}, {0x1000007ffc3080b8ull, 0xfcea8580}, {0x1000007ffc30c0b8ull, 0x00000005},
    {0x1000007ffc3100bcull, 0x00000000}, {0x1000007ffc30a0bcull, 0x1000007f}, {0x1000007ffc3080bcull, 0xfc30e0c0}, {0x1000007ffc30c0bcull, 0x0000fe30},
    {0x1000007ffc3100c0ull, 0x00000020}, {0x1000007ffc30a0c0ull, 0x1000007f}, {0x1000007ffc3080c0ull, 0xfcec8580}, {0x1000007ffc30c0c0ull, 0x00000005},
    {0x1000007ffc3100c4ull, 0x00000000}, {0x1000007ffc30a0c4ull, 0x1000007f}, {0x1000007ffc3080c4ull, 0xfc2c8580}, {0x1000007ffc30c0c4ull, 0x00020a05},
    {0x1000007ffc30e0a0ull, 0x8001fe30}, {0x1000007ffc3100c8ull, 0x00000060}, {0x1000007ffc30a0c8ull, 0x1000007f}, {0x1000007ffc3080c8ull, 0xfc701620},
    {0x1000007ffc30c0c8ull, 0x81000001}, {0x1000007ffc3100ccull, 0x00000010}, {0x1000007ffc30a0ccull, 0x00000000}, {0x1000007ffc3080ccull, 0x00000001},
    {0x1000007ffc30c0ccull, 0x00000001}, {0x1000007ffc3100d0ull, 0x00000000}, {0x1000007ffc30a0d0ull, 0x1000007f}, {0x1000007ffc3080d0ull, 0xfc300608},
    {0x1000007ffc30c0d0ull, 0x80000001}, {0x1000007ffc3100d4ull, 0x00000000}, {0x1000007ffc30a0d4ull, 0x1000007f}, {0x1000007ffc3080d4ull, 0xfc30e0d8},
    {0x1000007ffc30c0d4ull, 0x0000fd30}, {0x1000007ffc3100d8ull, 0x00000060}, {0x1000007ffc30a0d8ull, 0x1000007f}, {0x1000007ffc3080d8ull, 0xfcee8580},
    {0x1000007ffc30c0d8ull, 0x00000005}, {0x1000007ffc3100dcull, 0x00000000}, {0x1000007ffc30a0dcull, 0x1000007f}, {0x1000007ffc3080dcull, 0xfc6c8580},
    {0x1000007ffc30c0dcull, 0x00000005}, {0x1000007ffc3100e0ull, 0x00000000}, {0x1000007ffc30a0e0ull, 0x1000007f}, {0x1000007ffc3080e0ull, 0xfcea8580},
    {0x1000007ffc30c0e0ull, 0x00000005}, {0x1000007ffc3100e4ull, 0x00000000}, {0x1000007ffc30a0e4ull, 0x1000007f}, {0x1000007ffc3080e4ull, 0xfc30e0e8},
    {0x1000007ffc30c0e4ull, 0x0000fd30}, {0x1000007ffc3100e8ull, 0x00000020}, {0x1000007ffc30a0e8ull, 0x1000007f}, {0x1000007ffc3080e8ull, 0xfcec8580},
    {0x1000007ffc30c0e8ull, 0x00000005}, {0x1000007ffc3100ecull, 0x00000000}, {0x1000007ffc30a0ecull, 0x1000007f}, {0x1000007ffc3080ecull, 0xfc2c8580},
    {0x1000007ffc30c0ecull, 0x000a0c85}, {0x1000007ffc30e0c8ull, 0x8001fd30}, {0x1000007ffc3100f0ull, 0x00000060}, {0x1000007ffc30a0f0ull, 0x1000007f},
    {0x1000007ffc3080f0ull, 0xfc701620}, {0x1000007ffc30c0f0ull, 0x81000001}, {0x1000007ffc3100f4ull, 0x00000010}, {0x1000007ffc30a0f4ull, 0x00000000},
    {0x1000007ffc3080f4ull, 0x00000001}, {0x1000007ffc30c0f4ull, 0x00000001}, {0x1000007ffc3100f8ull, 0x00000000}, {0x1000007ffc30a0f8ull, 0x1000007f},
    {0x1000007ffc3080f8ull, 0xfc30060c}, {0x1000007ffc30c0f8ull, 0x80000001}, {0x1000007ffc3100fcull, 0x00000000}, {0x1000007ffc30a0fcull, 0x1000007f},
    {0x1000007ffc3080fcull, 0xfc30e100}, {0x1000007ffc30c0fcull, 0x0000fb30}, {0x1000007ffc310100ull, 0x00000060}, {0x1000007ffc30a100ull, 0x1000007f},
    {0x1000007ffc308100ull, 0xfcee8580}, {0x1000007ffc30c100ull, 0x00000005}, {0x1000007ffc310104ull, 0x00000000}, {0x1000007ffc30a104ull, 0x1000007f},
    {0x1000007ffc308104ull, 0xfc6c8580}, {0x1000007ffc30c104ull, 0x00000005}, {0x1000007ffc310108ull, 0x00000000}, {0x1000007ffc30a108ull, 0x1000007f},
    {0x1000007ffc308108ull, 0xfcea8580}, {0x1000007ffc30c108ull, 0x00000005}, {0x1000007ffc31010cull, 0x00000000}, {0x1000007ffc30a10cull, 0x1000007f},
    {0x1000007ffc30810cull, 0xfc30e110}, {0x1000007ffc30c10cull, 0x0000fb30}, {0x1000007ffc310110ull, 0x00000020}, {0x1000007ffc30a110ull, 0x1000007f},
    {0x1000007ffc308110ull, 0xfcec8580}, {0x1000007ffc30c110ull, 0x00000005}, {0x1000007ffc310114ull, 0x00000000}, {0x1000007ffc30a114ull, 0x1000007f},
    {0x1000007ffc308114ull, 0xfc2c8580}, {0x1000007ffc30c114ull, 0x00120f05}, {0x1000007ffc30e0f0ull, 0x8001fb30}, {0x1000007ffc310118ull, 0x00000060},
    {0x1000007ffc30a118ull, 0x1000007f}, {0x1000007ffc308118ull, 0xfc701620}, {0x1000007ffc30c118ull, 0x81000001}, {0x1000007ffc31011cull, 0x00000010},
    {0x1000007ffc30a11cull, 0x00000000}, {0x1000007ffc30811cull, 0x00000001}, {0x1000007ffc30c11cull, 0x00000001}, {0x1000007ffc310120ull, 0x00000000},
    {0x1000007ffc30a120ull, 0x1000007f}, {0x1000007ffc308120ull, 0xfc300610}, {0x1000007ffc30c120ull, 0x80000001}, {0x1000007ffc310124ull, 0x00000000},
    {0x1000007ffc30a124ull, 0x1000007f}, {0x1000007ffc308124ull, 0xfc30e128}, {0x1000007ffc30c124ull, 0x0000f730}, {0x1000007ffc310128ull, 0x00000060},
    {0x1000007ffc30a128ull, 0x1000007f}, {0x1000007ffc308128ull, 0xfcee8580}, {0x1000007ffc30c128ull, 0x00000005}, {0x1000007ffc31012cull, 0x00000000},
    {0x1000007ffc30a12cull, 0x1000007f}, {0x1000007ffc30812cull, 0xfc6c8580}, {0x1000007ffc30c12cull, 0x00000005}, {0x1000007ffc310130ull, 0x00000000},
    {0x1000007ffc30a130ull, 0x1000007f}, {0x1000007ffc308130ull, 0xfcea8580}, {0x1000007ffc30c130ull, 0x00000005}, {0x1000007ffc310134ull, 0x00000000},
    {0x1000007ffc30a134ull, 0x1000007f}, {0x1000007ffc308134ull, 0xfc30e138}, {0x1000007ffc30c134ull, 0x0000f730}, {0x1000007ffc310138ull, 0x00000020},
    {0x1000007ffc30a138ull, 0x1000007f}, {0x1000007ffc308138ull, 0xfcec8580}, {0x1000007ffc30c138ull, 0x00000005}, {0x1000007ffc31013cull, 0x00000000},
    {0x1000007ffc30a13cull, 0x1000007f}, {0x1000007ffc30813cull, 0xfc2c8580}, {0x1000007ffc30c13cull, 0x001a1185}, {0x1000007ffc30e118ull, 0x8001f730},
    {0x1000007ffc701640ull, 0x01000000}, {0x1000007ffc300c00ull, 0x00000001}, {0x1000007ffc310140ull, 0x00000060}, {0x1000007ffc30a140ull, 0x1000007f},
    {0x1000007ffc308140ull, 0xfc701640}, {0x1000007ffc30c140ull, 0x81000001}, {0x1000007ffc310144ull, 0x00000010}, {0x1000007ffc30a144ull, 0x00000000},
    {0x1000007ffc308144ull, 0x00000002}, {0x1000007ffc30c144ull, 0x00000001}, {0x1000007ffc310148ull, 0x00000000}, {0x1000007ffc30a148ull, 0x1000007f},
    {0x1000007ffc308148ull, 0xfc300c04}, {0x1000007ffc30c148ull, 0x80000001}, {0x1000007ffc31014cull, 0x00000000}, {0x1000007ffc30a14cull, 0x1000007f},
    {0x1000007ffc30814cull, 0xfc30e150}, {0x1000007ffc30c14cull, 0x0000fe60}, {0x1000007ffc310150ull, 0x00000060}, {0x1000007ffc30a150ull, 0x1000007f},
    {0x1000007ffc308150ull, 0xfcee8580}, {0x1000007ffc30c150ull, 0x00000009}, {0x1000007ffc310154ull, 0x00000000}, {0x1000007ffc30a154ull, 0x1000007f},
    {0x1000007ffc308154ull, 0xfc6c8580}, {0x1000007ffc30c154ull, 0x00000009}, {0x1000007ffc310158ull, 0x00000000}, {0x1000007ffc30a158ull, 0x1000007f},
    {0x1000007ffc308158ull, 0xfcea8580}, {0x1000007ffc30c158ull, 0x00000009}, {0x1000007ffc31015cull, 0x00000000}, {0x1000007ffc30a15cull, 0x1000007f},
    {0x1000007ffc30815cull, 0xfc30e160}, {0x1000007ffc30c15cull, 0x0000fe60}, {0x1000007ffc310160ull, 0x00000020}, {0x1000007ffc30a160ull, 0x1000007f},
    {0x1000007ffc308160ull, 0xfcec8580}, {0x1000007ffc30c160ull, 0x00000009}, {0x1000007ffc310164ull, 0x00000000}, {0x1000007ffc30a164ull, 0x1000007f},
    {0x1000007ffc308164ull, 0xfc2c8580}, {0x1000007ffc30c164ull, 0x00021409}, {0x1000007ffc30e140ull, 0x8001fe60}, {0x1000007ffc310168ull, 0x00000060},
    {0x1000007ffc30a168ull, 0x1000007f}, {0x1000007ffc308168ull, 0xfc701640}, {0x1000007ffc30c168ull, 0x81000001}, {0x1000007ffc31016cull, 0x00000010},
    {0x1000007ffc30a16cull, 0x00000000}, {0x1000007ffc30816cull, 0x00000002}, {0x1000007ffc30c16cull, 0x00000001}, {0x1000007ffc310170ull, 0x00000000},
    {0x1000007ffc30a170ull, 0x1000007f}, {0x1000007ffc308170ull, 0xfc300c08}, {0x1000007ffc30c170ull, 0x80000001}, {0x1000007ffc310174ull, 0x00000000},
    {0x1000007ffc30a174ull, 0x1000007f}, {0x1000007ffc308174ull, 0xfc30e178}, {0x1000007ffc30c174ull, 0x0000fd60}, {0x1000007ffc310178ull, 0x00000060},
    {0x1000007ffc30a178ull, 0x1000007f}, {0x1000007ffc308178ull, 0xfcee8580}, {0x1000007ffc30c178ull, 0x00000009}, {0x1000007ffc31017cull, 0x00000000},
    {0x1000007ffc30a17cull, 0x1000007f}, {0x1000007ffc30817cull, 0xfc6c8580}, {0x1000007ffc30c17cull, 0x00000009}, {0x1000007ffc310180ull, 0x00000000},
    {0x1000007ffc30a180ull, 0x1000007f}, {0x1000007ffc308180ull, 0xfcea8580}, {0x1000007ffc30c180ull, 0x00000009}, {0x1000007ffc310184ull, 0x00000000},
    {0x1000007ffc30a184ull, 0x1000007f}, {0x1000007ffc308184ull, 0xfc30e188}, {0x1000007ffc30c184ull, 0x0000fd60}, {0x1000007ffc310188ull, 0x00000020},
    {0x1000007ffc30a188ull, 0x1000007f}, {0x1000007ffc308188ull, 0xfcec8580}, {0x1000007ffc30c188ull, 0x00000009}, {0x1000007ffc31018cull, 0x00000000},
    {0x1000007ffc30a18cull, 0x1000007f}, {0x1000007ffc30818cull, 0xfc2c8580}, {0x1000007ffc30c18cull, 0x000a1689}, {0x1000007ffc30e168ull, 0x8001fd60},
    {0x1000007ffc310190ull, 0x00000060}, {0x1000007ffc30a190ull, 0x1000007f}, {0x1000007ffc308190ull, 0xfc701640}, {0x1000007ffc30c190ull, 0x81000001},
    {0x1000007ffc310194ull, 0x00000010}, {0x1000007ffc30a194ull, 0x00000000}, {0x1000007ffc308194ull, 0x00000002}, {0x1000007ffc30c194ull, 0x00000001},
    {0x1000007ffc310198ull, 0x00000000}, {0x1000007ffc30a198ull, 0x1000007f}, {0x1000007ffc308198ull, 0xfc300c0c}, {0x1000007ffc30c198ull, 0x80000001},
    {0x1000007ffc31019cull, 0x00000000}, {0x1000007ffc30a19cull, 0x1000007f}, {0x1000007ffc30819cull, 0xfc30e1a0}, {0x1000007ffc30c19cull, 0x0000fb60},
    {0x1000007ffc3101a0ull, 0x00000060}, {0x1000007ffc30a1a0ull, 0x1000007f}, {0x1000007ffc3081a0ull, 0xfcee8580}, {0x1000007ffc30c1a0ull, 0x00000009},
    {0x1000007ffc3101a4ull, 0x00000000}, {0x1000007ffc30a1a4ull, 0x1000007f}, {0x1000007ffc3081a4ull, 0xfc6c8580}, {0x1000007ffc30c1a4ull, 0x00000009},
    {0x1000007ffc3101a8ull, 0x00000000}, {0x1000007ffc30a1a8ull, 0x1000007f}, {0x1000007ffc3081a8ull, 0xfcea8580}, {0x1000007ffc30c1a8ull, 0x00000009},
    {0x1000007ffc3101acull, 0x00000000}, {0x1000007ffc30a1acull, 0x1000007f}, {0x1000007ffc3081acull, 0xfc30e1b0}, {0x1000007ffc30c1acull, 0x0000fb60},
    {0x1000007ffc3101b0ull, 0x00000020}, {0x1000007ffc30a1b0ull, 0x1000007f}, {0x1000007ffc3081b0ull, 0xfcec8580}, {0x1000007ffc30c1b0ull, 0x00000009},
    {0x1000007ffc3101b4ull, 0x00000000}, {0x1000007ffc30a1b4ull, 0x1000007f}, {0x1000007ffc3081b4ull, 0xfc2c8580}, {0x1000007ffc30c1b4ull, 0x00121909},
    {0x1000007ffc30e190ull, 0x8001fb60}, {0x1000007ffc3101b8ull, 0x00000060}, {0x1000007ffc30a1b8ull, 0x1000007f}, {0x1000007ffc3081b8ull, 0xfc701640},
    {0x1000007ffc30c1b8ull, 0x81000001}, {0x1000007ffc3101bcull, 0x00000010}, {0x1000007ffc30a1bcull, 0x00000000}, {0x1000007ffc3081bcull, 0x00000002},
    {0x1000007ffc30c1bcull, 0x00000001}, {0x1000007ffc3101c0ull, 0x00000000}, {0x1000007ffc30a1c0ull, 0x1000007f}, {0x1000007ffc3081c0ull, 0xfc300c10},
    {0x1000007ffc30c1c0ull, 0x80000001}, {0x1000007ffc3101c4ull, 0x00000000}, {0x1000007ffc30a1c4ull, 0x1000007f}, {0x1000007ffc3081c4ull, 0xfc30e1c8},
    {0x1000007ffc30c1c4ull, 0x0000f760}, {0x1000007ffc3101c8ull, 0x00000060}, {0x1000007ffc30a1c8ull, 0x1000007f}, {0x1000007ffc3081c8ull, 0xfcee8580},
    {0x1000007ffc30c1c8ull, 0x00000009}, {0x1000007ffc3101ccull, 0x00000000}, {0x1000007ffc30a1ccull, 0x1000007f}, {0x1000007ffc3081ccull, 0xfc6c8580},
    {0x1000007ffc30c1ccull, 0x00000009}, {0x1000007ffc3101d0ull, 0x00000000}, {0x1000007ffc30a1d0ull, 0x1000007f}, {0x1000007ffc3081d0ull, 0xfcea8580},
    {0x1000007ffc30c1d0ull, 0x00000009}, {0x1000007ffc3101d4ull, 0x00000000}, {0x1000007ffc30a1d4ull, 0x1000007f}, {0x1000007ffc3081d4ull, 0xfc30e1d8},
    {0x1000007ffc30c1d4ull, 0x0000f760}, {0x1000007ffc3101d8ull, 0x00000020}, {0x1000007ffc30a1d8ull, 0x1000007f}, {0x1000007ffc3081d8ull, 0xfcec8580},
    {0x1000007ffc30c1d8ull, 0x00000009}, {0x1000007ffc3101dcull, 0x00000000}, {0x1000007ffc30a1dcull, 0x1000007f}, {0x1000007ffc3081dcull, 0xfc2c8580},
    {0x1000007ffc30c1dcull, 0x001a1b89}, {0x1000007ffc30e1b8ull, 0x8001f760}, {0x1000007ffc701660ull, 0x01000000}, {0x1000007ffc301200ull, 0x00000001},
    {0x1000007ffc3101e0ull, 0x00000060}, {0x1000007ffc30a1e0ull, 0x1000007f}, {0x1000007ffc3081e0ull, 0xfc701660}, {0x1000007ffc30c1e0ull, 0x81000001},
    {0x1000007ffc3101e4ull, 0x00000010}, {0x1000007ffc30a1e4ull, 0x00000000}, {0x1000007ffc3081e4ull, 0x00000003}, {0x1000007ffc30c1e4ull, 0x00000001},
    {0x1000007ffc3101e8ull, 0x00000000}, {0x1000007ffc30a1e8ull, 0x1000007f}, {0x1000007ffc3081e8ull, 0xfc301204}, {0x1000007ffc30c1e8ull, 0x80000001},
    {0x1000007ffc3101ecull, 0x00000000}, {0x1000007ffc30a1ecull, 0x1000007f}, {0x1000007ffc3081ecull, 0xfc30e1f0}, {0x1000007ffc30c1ecull, 0x0000fe90},
    {0x1000007ffc3101f0ull, 0x00000060}, {0x1000007ffc30a1f0ull, 0x1000007f}, {0x1000007ffc3081f0ull, 0xfcee8580}, {0x1000007ffc30c1f0ull, 0x0000000d},
    {0x1000007ffc3101f4ull, 0x00000000}, {0x1000007ffc30a1f4ull, 0x1000007f}, {0x1000007ffc3081f4ull, 0xfc6c8580}, {0x1000007ffc30c1f4ull, 0x0000000d},
    {0x1000007ffc3101f8ull, 0x00000000}, {0x1000007ffc30a1f8ull, 0x1000007f}, {0x1000007ffc3081f8ull, 0xfcea8580}, {0x1000007ffc30c1f8ull, 0x0000000d},
    {0x1000007ffc3101fcull, 0x00000000}, {0x1000007ffc30a1fcull, 0x1000007f}, {0x1000007ffc3081fcull, 0xfc30e200}, {0x1000007ffc30c1fcull, 0x0000fe90},
    {0x1000007ffc310200ull, 0x00000020}, {0x1000007ffc30a200ull, 0x1000007f}, {0x1000007ffc308200ull, 0xfcec8580}, {0x1000007ffc30c200ull, 0x0000000d},
    {0x1000007ffc310204ull, 0x00000000}, {0x1000007ffc30a204ull, 0x1000007f}, {0x1000007ffc308204ull, 0xfc2c8580}, {0x1000007ffc30c204ull, 0x00021e0d},
    {0x1000007ffc30e1e0ull, 0x8001fe90}, {0x1000007ffc310208ull, 0x00000060}, {0x1000007ffc30a208ull, 0x1000007f}, {0x1000007ffc308208ull, 0xfc701660},
    {0x1000007ffc30c208ull, 0x81000001}, {0x1000007ffc31020cull, 0x00000010}, {0x1000007ffc30a20cull, 0x00000000}, {0x1000007ffc30820cull, 0x00000003},
    {0x1000007ffc30c20cull, 0x00000001}, {0x1000007ffc310210ull, 0x00000000}, {0x1000007ffc30a210ull, 0x1000007f}, {0x1000007ffc308210ull, 0xfc301208},
    {0x1000007ffc30c210ull, 0x80000001}, {0x1000007ffc310214ull, 0x00000000}, {0x1000007ffc30a214ull, 0x1000007f}, {0x1000007ffc308214ull, 0xfc30e218},
    {0x1000007ffc30c214ull, 0x0000fd90}, {0x1000007ffc310218ull, 0x00000060}, {0x1000007ffc30a218ull, 0x1000007f}, {0x1000007ffc308218ull, 0xfcee8580},
    {0x1000007ffc30c218ull, 0x0000000d}, {0x1000007ffc31021cull, 0x00000000}, {0x1000007ffc30a21cull, 0x1000007f}, {0x1000007ffc30821cull, 0xfc6c8580},
    {0x1000007ffc30c21cull, 0x0000000d}, {0x1000007ffc310220ull, 0x00000000}, {0x1000007ffc30a220ull, 0x1000007f}, {0x1000007ffc308220ull, 0xfcea8580},
    {0x1000007ffc30c220ull, 0x0000000d}, {0x1000007ffc310224ull, 0x00000000}, {0x1000007ffc30a224ull, 0x1000007f}, {0x1000007ffc308224ull, 0xfc30e228},
    {0x1000007ffc30c224ull, 0x0000fd90}, {0x1000007ffc310228ull, 0x00000020}, {0x1000007ffc30a228ull, 0x1000007f}, {0x1000007ffc308228ull, 0xfcec8580},
    {0x1000007ffc30c228ull, 0x0000000d}, {0x1000007ffc31022cull, 0x00000000}, {0x1000007ffc30a22cull, 0x1000007f}, {0x1000007ffc30822cull, 0xfc2c8580},
    {0x1000007ffc30c22cull, 0x000a208d}, {0x1000007ffc30e208ull, 0x8001fd90}, {0x1000007ffc310230ull, 0x00000060}, {0x1000007ffc30a230ull, 0x1000007f},
    {0x1000007ffc308230ull, 0xfc701660}, {0x1000007ffc30c230ull, 0x81000001}, {0x1000007ffc310234ull, 0x00000010}, {0x1000007ffc30a234ull, 0x00000000},
    {0x1000007ffc308234ull, 0x00000003}, {0x1000007ffc30c234ull, 0x00000001}, {0x1000007ffc310238ull, 0x00000000}, {0x1000007ffc30a238ull, 0x1000007f},
    {0x1000007ffc308238ull, 0xfc30120c}, {0x1000007ffc30c238ull, 0x80000001}, {0x1000007ffc31023cull, 0x00000000}, {0x1000007ffc30a23cull, 0x1000007f},
    {0x1000007ffc30823cull, 0xfc30e240}, {0x1000007ffc30c23cull, 0x0000fb90}, {0x1000007ffc310240ull, 0x00000060}, {0x1000007ffc30a240ull, 0x1000007f},
    {0x1000007ffc308240ull, 0xfcee8580}, {0x1000007ffc30c240ull, 0x0000000d}, {0x1000007ffc310244ull, 0x00000000}, {0x1000007ffc30a244ull, 0x1000007f},
    {0x1000007ffc308244ull, 0xfc6c8580}, {0x1000007ffc30c244ull, 0x0000000d}, {0x1000007ffc310248ull, 0x00000000}, {0x1000007ffc30a248ull, 0x1000007f},
    {0x1000007ffc308248ull, 0xfcea8580}, {0x1000007ffc30c248ull, 0x0000000d}, {0x1000007ffc31024cull, 0x00000000}, {0x1000007ffc30a24cull, 0x1000007f},
    {0x1000007ffc30824cull, 0xfc30e250}, {0x1000007ffc30c24cull, 0x0000fb90}, {0x1000007ffc310250ull, 0x00000020}, {0x1000007ffc30a250ull, 0x1000007f},
    {0x1000007ffc308250ull, 0xfcec8580}, {0x1000007ffc30c250ull, 0x0000000d}, {0x1000007ffc310254ull, 0x00000000}, {0x1000007ffc30a254ull, 0x1000007f},
    {0x1000007ffc308254ull, 0xfc2c8580}, {0x1000007ffc30c254ull, 0x0012230d}, {0x1000007ffc30e230ull, 0x8001fb90}, {0x1000007ffc310258ull, 0x00000060},
    {0x1000007ffc30a258ull, 0x1000007f}, {0x1000007ffc308258ull, 0xfc701660}, {0x1000007ffc30c258ull, 0x81000001}, {0x1000007ffc31025cull, 0x00000010},
    {0x1000007ffc30a25cull, 0x00000000}, {0x1000007ffc30825cull, 0x00000003}, {0x1000007ffc30c25cull, 0x00000001}, {0x1000007ffc310260ull, 0x00000000},
    {0x1000007ffc30a260ull, 0x1000007f}, {0x1000007ffc308260ull, 0xfc301210}, {0x1000007ffc30c260ull, 0x80000001}, {0x1000007ffc310264ull, 0x00000000},
    {0x1000007ffc30a264ull, 0x1000007f}, {0x1000007ffc308264ull, 0xfc30e268}, {0x1000007ffc30c264ull, 0x0000f790}, {0x1000007ffc310268ull, 0x00000060},
    {0x1000007ffc30a268ull, 0x1000007f}, {0x1000007ffc308268ull, 0xfcee8580}, {0x1000007ffc30c268ull, 0x0000000d}, {0x1000007ffc31026cull, 0x00000000},
    {0x1000007ffc30a26cull, 0x1000007f}, {0x1000007ffc30826cull, 0xfc6c8580}, {0x1000007ffc30c26cull, 0x0000000d}, {0x1000007ffc310270ull, 0x00000000},
    {0x1000007ffc30a270ull, 0x1000007f}, {0x1000007ffc308270ull, 0xfcea8580}, {0x1000007ffc30c270ull, 0x0000000d}, {0x1000007ffc310274ull, 0x00000000},
    {0x1000007ffc30a274ull, 0x1000007f}, {0x1000007ffc308274ull, 0xfc30e278}, {0x1000007ffc30c274ull, 0x0000f790}, {0x1000007ffc310278ull, 0x00000020},
    {0x1000007ffc30a278ull, 0x1000007f}, {0x1000007ffc308278ull, 0xfcec8580}, {0x1000007ffc30c278ull, 0x0000000d}, {0x1000007ffc31027cull, 0x00000000},
    {0x1000007ffc30a27cull, 0x1000007f}, {0x1000007ffc30827cull, 0xfc2c8580}, {0x1000007ffc30c27cull, 0x001a258d}, {0x1000007ffc30e258ull, 0x8001f790},
    {0x1000007ffc701680ull, 0x01000000}, {0x1000007ffc300100ull, 0x00000001}, {0x1000007ffc310280ull, 0x00000060}, {0x1000007ffc30a280ull, 0x1000007f},
    {0x1000007ffc308280ull, 0xfc701680}, {0x1000007ffc30c280ull, 0x81000001}, {0x1000007ffc310284ull, 0x00000110}, {0x1000007ffc30a284ull, 0x00000000},
    {0x1000007ffc308284ull, 0x00000004}, {0x1000007ffc30c284ull, 0x00000001}, {0x1000007ffc310288ull, 0x00000000}, {0x1000007ffc30a288ull, 0x1000007f},
    {0x1000007ffc308288ull, 0xfc300104}, {0x1000007ffc30c288ull, 0x80000001}, {0x1000007ffc31028cull, 0x00000000}, {0x1000007ffc30a28cull, 0x1000007f},
    {0x1000007ffc30828cull, 0xfc2c8580}, {0x1000007ffc30c28cull, 0x00022811}, {0x1000007ffc30e280ull, 0x8001fe08}, {0x1000007ffc310290ull, 0x00000060},
    {0x1000007ffc30a290ull, 0x1000007f}, {0x1000007ffc308290ull, 0xfc701680}, {0x1000007ffc30c290ull, 0x81000001}, {0x1000007ffc310294ull, 0x00000110},
    {0x1000007ffc30a294ull, 0x00000000}, {0x1000007ffc308294ull, 0x00000004}, {0x1000007ffc30c294ull, 0x00000001}, {0x1000007ffc310298ull, 0x00000000},
    {0x1000007ffc30a298ull, 0x1000007f}, {0x1000007ffc308298ull, 0xfc300108}, {0x1000007ffc30c298ull, 0x80000001}, {0x1000007ffc31029cull, 0x00000000},
    {0x1000007ffc30a29cull, 0x1000007f}, {0x1000007ffc30829cull, 0xfc2c8580}, {0x1000007ffc30c29cull, 0x000a2911}, {0x1000007ffc30e290ull, 0x8001fd08},
    {0x1000007ffc3102a0ull, 0x00000060}, {0x1000007ffc30a2a0ull, 0x1000007f}, {0x1000007ffc3082a0ull, 0xfc701680}, {0x1000007ffc30c2a0ull, 0x81000001},
    {0x1000007ffc3102a4ull, 0x00000110}, {0x1000007ffc30a2a4ull, 0x00000000}, {0x1000007ffc3082a4ull, 0x00000004}, {0x1000007ffc30c2a4ull, 0x00000001},
    {0x1000007ffc3102a8ull, 0x00000000}, {0x1000007ffc30a2a8ull, 0x1000007f}, {0x1000007ffc3082a8ull, 0xfc30010c}, {0x1000007ffc30c2a8ull, 0x80000001},
    {0x1000007ffc3102acull, 0x00000000}, {0x1000007ffc30a2acull, 0x1000007f}, {0x1000007ffc3082acull, 0xfc2c8580}, {0x1000007ffc30c2acull, 0x00122a11},
    {0x1000007ffc30e2a0ull, 0x8001fb08}, {0x1000007ffc3102b0ull, 0x00000060}, {0x1000007ffc30a2b0ull, 0x1000007f}, {0x1000007ffc3082b0ull, 0xfc701680},
    {0x1000007ffc30c2b0ull, 0x81000001}, {0x1000007ffc3102b4ull, 0x00000110}, {0x1000007ffc30a2b4ull, 0x00000000}, {0x1000007ffc3082b4ull, 0x00000004},
    {0x1000007ffc30c2b4ull, 0x00000001}, {0x1000007ffc3102b8ull, 0x00000000}, {0x1000007ffc30a2b8ull, 0x1000007f}, {0x1000007ffc3082b8ull, 0xfc300110},
    {0x1000007ffc30c2b8ull, 0x80000001}, {0x1000007ffc3102bcull, 0x00000000}, {0x1000007ffc30a2bcull, 0x1000007f}, {0x1000007ffc3082bcull, 0xfc2c8580},
    {0x1000007ffc30c2bcull, 0x001a2b11}, {0x1000007ffc30e2b0ull, 0x8001f708}, {0x1000007ffc7016a0ull, 0x01000000}, {0x1000007ffc300700ull, 0x00000001},
    {0x1000007ffc3102c0ull, 0x00000060}, {0x1000007ffc30a2c0ull, 0x1000007f}, {0x1000007ffc3082c0ull, 0xfc7016a0}, {0x1000007ffc30c2c0ull, 0x81000001},
    {0x1000007ffc3102c4ull, 0x00000110}, {0x1000007ffc30a2c4ull, 0x00000000}, {0x1000007ffc3082c4ull, 0x00000005}, {0x1000007ffc30c2c4ull, 0x00000001},
    {0x1000007ffc3102c8ull, 0x00000000}, {0x1000007ffc30a2c8ull, 0x1000007f}, {0x1000007ffc3082c8ull, 0xfc300704}, {0x1000007ffc30c2c8ull, 0x80000001},
    {0x1000007ffc3102ccull, 0x00000000}, {0x1000007ffc30a2ccull, 0x1000007f}, {0x1000007ffc3082ccull, 0xfc2c8580}, {0x1000007ffc30c2ccull, 0x00022c15},
    {0x1000007ffc30e2c0ull, 0x8001fe38}, {0x1000007ffc3102d0ull, 0x00000060}, {0x1000007ffc30a2d0ull, 0x1000007f}, {0x1000007ffc3082d0ull, 0xfc7016a0},
    {0x1000007ffc30c2d0ull, 0x81000001}, {0x1000007ffc3102d4ull, 0x00000110}, {0x1000007ffc30a2d4ull, 0x00000000}, {0x1000007ffc3082d4ull, 0x00000005},
    {0x1000007ffc30c2d4ull, 0x00000001}, {0x1000007ffc3102d8ull, 0x00000000}, {0x1000007ffc30a2d8ull, 0x1000007f}, {0x1000007ffc3082d8ull, 0xfc300708},
    {0x1000007ffc30c2d8ull, 0x80000001}, {0x1000007ffc3102dcull, 0x00000000}, {0x1000007ffc30a2dcull, 0x1000007f}, {0x1000007ffc3082dcull, 0xfc2c8580},
    {0x1000007ffc30c2dcull, 0x000a2d15}, {0x1000007ffc30e2d0ull, 0x8001fd38}, {0x1000007ffc3102e0ull, 0x00000060}, {0x1000007ffc30a2e0ull, 0x1000007f},
    {0x1000007ffc3082e0ull, 0xfc7016a0}, {0x1000007ffc30c2e0ull, 0x81000001}, {0x1000007ffc3102e4ull, 0x00000110}, {0x1000007ffc30a2e4ull, 0x00000000},
    {0x1000007ffc3082e4ull, 0x00000005}, {0x1000007ffc30c2e4ull, 0x00000001}, {0x1000007ffc3102e8ull, 0x00000000}, {0x1000007ffc30a2e8ull, 0x1000007f},
    {0x1000007ffc3082e8ull, 0xfc30070c}, {0x1000007ffc30c2e8ull, 0x80000001}, {0x1000007ffc3102ecull, 0x00000000}, {0x1000007ffc30a2ecull, 0x1000007f},
    {0x1000007ffc3082ecull, 0xfc2c8580}, {0x1000007ffc30c2ecull, 0x00122e15}, {0x1000007ffc30e2e0ull, 0x8001fb38}, {0x1000007ffc3102f0ull, 0x00000060},
    {0x1000007ffc30a2f0ull, 0x1000007f}, {0x1000007ffc3082f0ull, 0xfc7016a0}, {0x1000007ffc30c2f0ull, 0x81000001}, {0x1000007ffc3102f4ull, 0x00000110},
    {0x1000007ffc30a2f4ull, 0x00000000}, {0x1000007ffc3082f4ull, 0x00000005}, {0x1000007ffc30c2f4ull, 0x00000001}, {0x1000007ffc3102f8ull, 0x00000000},
    {0x1000007ffc30a2f8ull, 0x1000007f}, {0x1000007ffc3082f8ull, 0xfc300710}, {0x1000007ffc30c2f8ull, 0x80000001}, {0x1000007ffc3102fcull, 0x00000000},
    {0x1000007ffc30a2fcull, 0x1000007f}, {0x1000007ffc3082fcull, 0xfc2c8580}, {0x1000007ffc30c2fcull, 0x001a2f15}, {0x1000007ffc30e2f0ull, 0x8001f738},
    {0x1000007ffc7016c0ull, 0x01000000}, {0x1000007ffc300d00ull, 0x00000001}, {0x1000007ffc310300ull, 0x00000060}, {0x1000007ffc30a300ull, 0x1000007f},
    {0x1000007ffc308300ull, 0xfc7016c0}, {0x1000007ffc30c300ull, 0x81000001}, {0x1000007ffc310304ull, 0x00000110}, {0x1000007ffc30a304ull, 0x00000000},
    {0x1000007ffc308304ull, 0x00000006}, {0x1000007ffc30c304ull, 0x00000001}, {0x1000007ffc310308ull, 0x00000000}, {0x1000007ffc30a308ull, 0x1000007f},
    {0x1000007ffc308308ull, 0xfc300d04}, {0x1000007ffc30c308ull, 0x80000001}, {0x1000007ffc31030cull, 0x00000000}, {0x1000007ffc30a30cull, 0x1000007f},
    {0x1000007ffc30830cull, 0xfc2c8580}, {0x1000007ffc30c30cull, 0x00023019}, {0x1000007ffc30e300ull, 0x8001fe68}, {0x1000007ffc310310ull, 0x00000060},
    {0x1000007ffc30a310ull, 0x1000007f}, {0x1000007ffc308310ull, 0xfc7016c0}, {0x1000007ffc30c310ull, 0x81000001}, {0x1000007ffc310314ull, 0x00000110},
    {0x1000007ffc30a314ull, 0x00000000}, {0x1000007ffc308314ull, 0x00000006}, {0x1000007ffc30c314ull, 0x00000001}, {0x1000007ffc310318ull, 0x00000000},
    {0x1000007ffc30a318ull, 0x1000007f}, {0x1000007ffc308318ull, 0xfc300d08}, {0x1000007ffc30c318ull, 0x80000001}, {0x1000007ffc31031cull, 0x00000000},
    {0x1000007ffc30a31cull, 0x1000007f}, {0x1000007ffc30831cull, 0xfc2c8580}, {0x1000007ffc30c31cull, 0x000a3119}, {0x1000007ffc30e310ull, 0x8001fd68},
    {0x1000007ffc310320ull, 0x00000060}, {0x1000007ffc30a320ull, 0x1000007f}, {0x1000007ffc308320ull, 0xfc7016c0}, {0x1000007ffc30c320ull, 0x81000001},
    {0x1000007ffc310324ull, 0x00000110}, {0x1000007ffc30a324ull, 0x00000000}, {0x1000007ffc308324ull, 0x00000006}, {0x1000007ffc30c324ull, 0x00000001},
    {0x1000007ffc310328ull, 0x00000000}, {0x1000007ffc30a328ull, 0x1000007f}, {0x1000007ffc308328ull, 0xfc300d0c}, {0x1000007ffc30c328ull, 0x80000001},
    {0x1000007ffc31032cull, 0x00000000}, {0x1000007ffc30a32cull, 0x1000007f}, {0x1000007ffc30832cull, 0xfc2c8580}, {0x1000007ffc30c32cull, 0x00123219},
    {0x1000007ffc30e320ull, 0x8001fb68}, {0x1000007ffc310330ull, 0x00000060}, {0x1000007ffc30a330ull, 0x1000007f}, {0x1000007ffc308330ull, 0xfc7016c0},
    {0x1000007ffc30c330ull, 0x81000001}, {0x1000007ffc310334ull, 0x00000110}, {0x1000007ffc30a334ull, 0x00000000}, {0x1000007ffc308334ull, 0x00000006},
    {0x1000007ffc30c334ull, 0x00000001}, {0x1000007ffc310338ull, 0x00000000}, {0x1000007ffc30a338ull, 0x1000007f}, {0x1000007ffc308338ull, 0xfc300d10},
    {0x1000007ffc30c338ull, 0x80000001}, {0x1000007ffc31033cull, 0x00000000}, {0x1000007ffc30a33cull, 0x1000007f}, {0x1000007ffc30833cull, 0xfc2c8580},
    {0x1000007ffc30c33cull, 0x001a3319}, {0x1000007ffc30e330ull, 0x8001f768}, {0x1000007ffc7016e0ull, 0x01000000}, {0x1000007ffc301300ull, 0x00000001},
    {0x1000007ffc310340ull, 0x00000060}, {0x1000007ffc30a340ull, 0x1000007f}, {0x1000007ffc308340ull, 0xfc7016e0}, {0x1000007ffc30c340ull, 0x81000001},
    {0x1000007ffc310344ull, 0x00000110}, {0x1000007ffc30a344ull, 0x00000000}, {0x1000007ffc308344ull, 0x00000007}, {0x1000007ffc30c344ull, 0x00000001},
    {0x1000007ffc310348ull, 0x00000000}, {0x1000007ffc30a348ull, 0x1000007f}, {0x1000007ffc308348ull, 0xfc301304}, {0x1000007ffc30c348ull, 0x80000001},
    {0x1000007ffc31034cull, 0x00000000}, {0x1000007ffc30a34cull, 0x1000007f}, {0x1000007ffc30834cull, 0xfc2c8580}, {0x1000007ffc30c34cull, 0x0002341d},
    {0x1000007ffc30e340ull, 0x8001fe98}, {0x1000007ffc310350ull, 0x00000060}, {0x1000007ffc30a350ull, 0x1000007f}, {0x1000007ffc308350ull, 0xfc7016e0},
    {0x1000007ffc30c350ull, 0x81000001}, {0x1000007ffc310354ull, 0x00000110}, {0x1000007ffc30a354ull, 0x00000000}, {0x1000007ffc308354ull, 0x00000007},
    {0x1000007ffc30c354ull, 0x00000001}, {0x1000007ffc310358ull, 0x00000000}, {0x1000007ffc30a358ull, 0x1000007f}, {0x1000007ffc308358ull, 0xfc301308},
    {0x1000007ffc30c358ull, 0x80000001}, {0x1000007ffc31035cull, 0x00000000}, {0x1000007ffc30a35cull, 0x1000007f}, {0x1000007ffc30835cull, 0xfc2c8580},
    {0x1000007ffc30c35cull, 0x000a351d}, {0x1000007ffc30e350ull, 0x8001fd98}, {0x1000007ffc310360ull, 0x00000060}, {0x1000007ffc30a360ull, 0x1000007f},
    {0x1000007ffc308360ull, 0xfc7016e0}, {0x1000007ffc30c360ull, 0x81000001}, {0x1000007ffc310364ull, 0x00000110}, {0x1000007ffc30a364ull, 0x00000000},
    {0x1000007ffc308364ull, 0x00000007}, {0x1000007ffc30c364ull, 0x00000001}, {0x1000007ffc310368ull, 0x00000000}, {0x1000007ffc30a368ull, 0x1000007f},
    {0x1000007ffc308368ull, 0xfc30130c}, {0x1000007ffc30c368ull, 0x80000001}, {0x1000007ffc31036cull, 0x00000000}, {0x1000007ffc30a36cull, 0x1000007f},
    {0x1000007ffc30836cull, 0xfc2c8580}, {0x1000007ffc30c36cull, 0x0012361d}, {0x1000007ffc30e360ull, 0x8001fb98}, {0x1000007ffc310370ull, 0x00000060},
    {0x1000007ffc30a370ull, 0x1000007f}, {0x1000007ffc308370ull, 0xfc7016e0}, {0x1000007ffc30c370ull, 0x81000001}, {0x1000007ffc310374ull, 0x00000110},
    {0x1000007ffc30a374ull, 0x00000000}, {0x1000007ffc308374ull, 0x00000007}, {0x1000007ffc30c374ull, 0x00000001}, {0x1000007ffc310378ull, 0x00000000},
    {0x1000007ffc30a378ull, 0x1000007f}, {0x1000007ffc308378ull, 0xfc301310}, {0x1000007ffc30c378ull, 0x80000001}, {0x1000007ffc31037cull, 0x00000000},
    {0x1000007ffc30a37cull, 0x1000007f}, {0x1000007ffc30837cull, 0xfc2c8580}, {0x1000007ffc30c37cull, 0x001a371d}, {0x1000007ffc30e370ull, 0x8001f798},
};

// captured compute/media monitors on dcore2+3: 1644 MsgLong register writes (payload 6, 26304 B)
static const sm_replay_pair k_sm_replay_6[] = {
    {0x1000007ffc701700ull, 0x01000000}, {0x1000007ffc701000ull, 0x00000001}, {0x1000007ffc710040ull, 0x00000060}, {0x1000007ffc70a040ull, 0x1000007f},
    {0x1000007ffc708040ull, 0xfc701700}, {0x1000007ffc70c040ull, 0x81000001}, {0x1000007ffc710044ull, 0x00000110}, {0x1000007ffc70a044ull, 0x00000000},
    {0x1000007ffc708044ull, 0x00000000}, {0x1000007ffc70c044ull, 0x00000001}, {0x1000007ffc710048ull, 0x00000000}, {0x1000007ffc70a048ull, 0x1000007f},
    {0x1000007ffc708048ull, 0xfc701004}, {0x1000007ffc70c048ull, 0x80000001}, {0x1000007ffc71004cull, 0x00000000}, {0x1000007ffc70a04cull, 0x1000007f},
    {0x1000007ffc70804cull, 0xfce88580}, {0x1000007ffc70c04cull, 0x00060401}, {0x1000007ffc70e040ull, 0x8001fe80}, {0x1000007ffc710050ull, 0x00000060},
    {0x1000007ffc70a050ull, 0x1000007f}, {0x1000007ffc708050ull, 0xfc701700}, {0x1000007ffc70c050ull, 0x81000001}, {0x1000007ffc710054ull, 0x00000110},
    {0x1000007ffc70a054ull, 0x00000000}, {0x1000007ffc708054ull, 0x00000000}, {0x1000007ffc70c054ull, 0x00000001}, {0x1000007ffc710058ull, 0x00000000},
    {0x1000007ffc70a058ull, 0x1000007f}, {0x1000007ffc708058ull, 0xfc701008}, {0x1000007ffc70c058ull, 0x80000001}, {0x1000007ffc71005cull, 0x00000000},
    {0x1000007ffc70a05cull, 0x1000007f}, {0x1000007ffc70805cull, 0xfce88580}, {0x1000007ffc70c05cull, 0x000e0501}, {0x1000007ffc70e050ull, 0x8001fd80},
    {0x1000007ffc710fa4ull, 0x00020040}, {0x1000007ffc70afa4ull, 0x1000007f}, {0x1000007ffc708fa4ull, 0xfc704000}, {0x1000007ffc70cfa4ull, 0x8000ffff},
    {0x1000007ffc710fa8ull, 0x00020040}, {0x1000007ffc70afa8ull, 0x1000007f}, {0x1000007ffc708fa8ull, 0xfc70efa4}, {0x1000007ffc70cfa8ull, 0x0002fe00},
    {0x1000007ffc710facull, 0x00000010}, {0x1000007ffc70afacull, 0x00000000}, {0x1000007ffc708facull, 0x00000001}, {0x1000007ffc70cfacull, 0x00000001},
    {0x1000007ffc70efa4ull, 0x0002fe00}, {0x1000007ffc5102e8ull, 0x00000040}, {0x1000007ffc50a2e8ull, 0x1000007f}, {0x1000007ffc5082e8ull, 0xfc5000f8},
    {0x1000007ffc50c2e8ull, 0x8000fffe}, {0x1000007ffc5102ecull, 0x00000040}, {0x1000007ffc50a2ecull, 0x1000007f}, {0x1000007ffc5082ecull, 0xfc5000fc},
    {0x1000007ffc50c2ecull, 0x8000fffe}, {0x1000007ffc5102f0ull, 0x00000040}, {0x1000007ffc50a2f0ull, 0x1000007f}, {0x1000007ffc5082f0ull, 0xfc50017c},
    {0x1000007ffc50c2f0ull, 0x80000001}, {0x1000007ffc50e2e8ull, 0x00043f07}, {0x1000007ffc5102f4ull, 0x00000060}, {0x1000007ffc50a2f4ull, 0x1000007f},
    {0x1000007ffc5082f4ull, 0xfc500100}, {0x1000007ffc50c2f4ull, 0x8000ffff}, {0x1000007ffc5102f8ull, 0x00000060}, {0x1000007ffc50a2f8ull, 0x1000007f},
    {0x1000007ffc5082f8ull, 0xfc500104}, {0x1000007ffc50c2f8ull, 0x8000ffff}, {0x1000007ffc5102fcull, 0x00000060}, {0x1000007ffc50a2fcull, 0x1000007f},
    {0x1000007ffc5082fcull, 0xfc500108}, {0x1000007ffc50c2fcull, 0x8000ffff}, {0x1000007ffc510300ull, 0x00000060}, {0x1000007ffc50a300ull, 0x1000007f},
    {0x1000007ffc508300ull, 0xfc50017c}, {0x1000007ffc50c300ull, 0x80000001}, {0x1000007ffc50e2f4ull, 0x0002f808}, {0x1000007ffc510304ull, 0x00000060},
    {0x1000007ffc50a304ull, 0x1000007f}, {0x1000007ffc508304ull, 0xfc50010c}, {0x1000007ffc50c304ull, 0x8000ffff}, {0x1000007ffc510308ull, 0x00000060},
    {0x1000007ffc50a308ull, 0x1000007f}, {0x1000007ffc508308ull, 0xfc500110}, {0x1000007ffc50c308ull, 0x8000ffff}, {0x1000007ffc51030cull, 0x00000060},
    {0x1000007ffc50a30cull, 0x1000007f}, {0x1000007ffc50830cull, 0xfc500114}, {0x1000007ffc50c30cull, 0x8000ffff}, {0x1000007ffc510310ull, 0x00000060},
    {0x1000007ffc50a310ull, 0x1000007f}, {0x1000007ffc508310ull, 0xfc50017c}, {0x1000007ffc50c310ull, 0x80000001}, {0x1000007ffc50e304ull, 0x0002c708},
    {0x1000007ffc510314ull, 0x00000040}, {0x1000007ffc50a314ull, 0x1000007f}, {0x1000007ffc508314ull, 0xfc500118}, {0x1000007ffc50c314ull, 0x8000ffff},
    {0x1000007ffc510318ull, 0x00000040}, {0x1000007ffc50a318ull, 0x1000007f}, {0x1000007ffc508318ull, 0xfc50011c}, {0x1000007ffc50c318ull, 0x8000ffff},
    {0x1000007ffc51031cull, 0x00000040}, {0x1000007ffc50a31cull, 0x1000007f}, {0x1000007ffc50831cull, 0xfc50017c}, {0x1000007ffc50c31cull, 0x80000001},
    {0x1000007ffc50e314ull, 0x00023f08}, {0x1000007ffc510320ull, 0x00000060}, {0x1000007ffc50a320ull, 0x1000007f}, {0x1000007ffc508320ull, 0xfc500120},
    {0x1000007ffc50c320ull, 0x8000ffff}, {0x1000007ffc510324ull, 0x00000060}, {0x1000007ffc50a324ull, 0x1000007f}, {0x1000007ffc508324ull, 0xfc500124},
    {0x1000007ffc50c324ull, 0x8000ffff}, {0x1000007ffc510328ull, 0x00000060}, {0x1000007ffc50a328ull, 0x1000007f}, {0x1000007ffc508328ull, 0xfc500128},
    {0x1000007ffc50c328ull, 0x8000ffff}, {0x1000007ffc51032cull, 0x00000060}, {0x1000007ffc50a32cull, 0x1000007f}, {0x1000007ffc50832cull, 0xfc50017c},
    {0x1000007ffc50c32cull, 0x80000001}, {0x1000007ffc50e320ull, 0x0002f809}, {0x1000007ffc510330ull, 0x00000060}, {0x1000007ffc50a330ull, 0x1000007f},
    {0x1000007ffc508330ull, 0xfc50012c}, {0x1000007ffc50c330ull, 0x8000ffff}, {0x1000007ffc510334ull, 0x00000060}, {0x1000007ffc50a334ull, 0x1000007f},
    {0x1000007ffc508334ull, 0xfc500130}, {0x1000007ffc50c334ull, 0x8000ffff}, {0x1000007ffc510338ull, 0x00000060}, {0x1000007ffc50a338ull, 0x1000007f},
    {0x1000007ffc508338ull, 0xfc500134}, {0x1000007ffc50c338ull, 0x8000ffff}, {0x1000007ffc51033cull, 0x00000060}, {0x1000007ffc50a33cull, 0x1000007f},
    {0x1000007ffc50833cull, 0xfc50017c}, {0x1000007ffc50c33cull, 0x80000001}, {0x1000007ffc50e330ull, 0x0002c709}, {0x1000007ffc510340ull, 0x00000040},
    {0x1000007ffc50a340ull, 0x1000007f}, {0x1000007ffc508340ull, 0xfc500138}, {0x1000007ffc50c340ull, 0x8000ffff}, {0x1000007ffc510344ull, 0x00000040},
    {0x1000007ffc50a344ull, 0x1000007f}, {0x1000007ffc508344ull, 0xfc50013c}, {0x1000007ffc50c344ull, 0x8000ffff}, {0x1000007ffc510348ull, 0x00000040},
    {0x1000007ffc50a348ull, 0x1000007f}, {0x1000007ffc508348ull, 0xfc50017c}, {0x1000007ffc50c348ull, 0x80000001}, {0x1000007ffc50e340ull, 0x00023f09},
    {0x1000007ffc51034cull, 0x00000060}, {0x1000007ffc50a34cull, 0x1000007f}, {0x1000007ffc50834cull, 0xfc500140}, {0x1000007ffc50c34cull, 0x8000ffff},
    {0x1000007ffc510350ull, 0x00000060}, {0x1000007ffc50a350ull, 0x1000007f}, {0x1000007ffc508350ull, 0xfc500144}, {0x1000007ffc50c350ull, 0x8000ffff},
    {0x1000007ffc510354ull, 0x00000060}, {0x1000007ffc50a354ull, 0x1000007f}, {0x1000007ffc508354ull, 0xfc500148}, {0x1000007ffc50c354ull, 0x8000ffff},
    {0x1000007ffc510358ull, 0x00000060}, {0x1000007ffc50a358ull, 0x1000007f}, {0x1000007ffc508358ull, 0xfc50017c}, {0x1000007ffc50c358ull, 0x80000001},
    {0x1000007ffc50e34cull, 0x0002f80a}, {0x1000007ffc51035cull, 0x00000060}, {0x1000007ffc50a35cull, 0x1000007f}, {0x1000007ffc50835cull, 0xfc50014c},
    {0x1000007ffc50c35cull, 0x8000ffff}, {0x1000007ffc510360ull, 0x00000060}, {0x1000007ffc50a360ull, 0x1000007f}, {0x1000007ffc508360ull, 0xfc500150},
    {0x1000007ffc50c360ull, 0x8000ffff}, {0x1000007ffc510364ull, 0x00000060}, {0x1000007ffc50a364ull, 0x1000007f}, {0x1000007ffc508364ull, 0xfc500154},
    {0x1000007ffc50c364ull, 0x8000ffff}, {0x1000007ffc510368ull, 0x00000060}, {0x1000007ffc50a368ull, 0x1000007f}, {0x1000007ffc508368ull, 0xfc50017c},
    {0x1000007ffc50c368ull, 0x80000001}, {0x1000007ffc50e35cull, 0x0002c70a}, {0x1000007ffc51036cull, 0x00000040}, {0x1000007ffc50a36cull, 0x1000007f},
    {0x1000007ffc50836cull, 0xfc500158}, {0x1000007ffc50c36cull, 0x8000ffff}, {0x1000007ffc510370ull, 0x00000040}, {0x1000007ffc50a370ull, 0x1000007f},
    {0x1000007ffc508370ull, 0xfc50015c}, {0x1000007ffc50c370ull, 0x8000ffff}, {0x1000007ffc510374ull, 0x00000040}, {0x1000007ffc50a374ull, 0x1000007f},
    {0x1000007ffc508374ull, 0xfc50017c}, {0x1000007ffc50c374ull, 0x80000001}, {0x1000007ffc50e36cull, 0x00023f0a}, {0x1000007ffc510378ull, 0x00000060},
    {0x1000007ffc50a378ull, 0x1000007f}, {0x1000007ffc508378ull, 0xfc500160}, {0x1000007ffc50c378ull, 0x8000ffff}, {0x1000007ffc51037cull, 0x00000060},
    {0x1000007ffc50a37cull, 0x1000007f}, {0x1000007ffc50837cull, 0xfc500164}, {0x1000007ffc50c37cull, 0x8000ffff}, {0x1000007ffc510380ull, 0x00000060},
    {0x1000007ffc50a380ull, 0x1000007f}, {0x1000007ffc508380ull, 0xfc500168}, {0x1000007ffc50c380ull, 0x8000ffff}, {0x1000007ffc510384ull, 0x00000060},
    {0x1000007ffc50a384ull, 0x1000007f}, {0x1000007ffc508384ull, 0xfc50017c}, {0x1000007ffc50c384ull, 0x80000001}, {0x1000007ffc50e378ull, 0x0002f80b},
    {0x1000007ffc510388ull, 0x00000040}, {0x1000007ffc50a388ull, 0x1000007f}, {0x1000007ffc508388ull, 0xfc50016c}, {0x1000007ffc50c388ull, 0x8000ffff},
    {0x1000007ffc51038cull, 0x00000040}, {0x1000007ffc50a38cull, 0x1000007f}, {0x1000007ffc50838cull, 0xfc500170}, {0x1000007ffc50c38cull, 0x8000ffff},
    {0x1000007ffc510390ull, 0x00000040}, {0x1000007ffc50a390ull, 0x1000007f}, {0x1000007ffc508390ull, 0xfc50017c}, {0x1000007ffc50c390ull, 0x80000001},
    {0x1000007ffc50e388ull, 0x0002e70b}, {0x1000007ffc510394ull, 0x00000040}, {0x1000007ffc50a394ull, 0x1000007f}, {0x1000007ffc508394ull, 0xfc500174},
    {0x1000007ffc50c394ull, 0x8000ffff}, {0x1000007ffc510398ull, 0x00000040}, {0x1000007ffc50a398ull, 0x1000007f}, {0x1000007ffc508398ull, 0xfc500178},
    {0x1000007ffc50c398ull, 0x8000ffff}, {0x1000007ffc51039cull, 0x00000040}, {0x1000007ffc50a39cull, 0x1000007f}, {0x1000007ffc50839cull, 0xfc50017c},
    {0x1000007ffc50c39cull, 0x80000001}, {0x1000007ffc50e394ull, 0x00029f0b}, {0x1000007ffc5103a0ull, 0x00000040}, {0x1000007ffc50a3a0ull, 0x1000007f},
    {0x1000007ffc5083a0ull, 0xfc50017c}, {0x1000007ffc50c3a0ull, 0x8000fff3}, {0x1000007ffc5103a4ull, 0x00000040}, {0x1000007ffc50a3a4ull, 0x1000007f},
    {0x1000007ffc5083a4ull, 0xfc701700}, {0x1000007ffc50c3a4ull, 0x81000001}, {0x1000007ffc711860ull, 0x00000130}, {0x1000007ffc70b860ull, 0x00000000},
    {0x1000007ffc709860ull, 0x00000000}, {0x1000007ffc70d860ull, 0x00000001}, {0x1000007ffc711864ull, 0x00000020}, {0x1000007ffc70b864ull, 0x1000007f},
    {0x1000007ffc709864ull, 0xfc500180}, {0x1000007ffc70d864ull, 0x80000001}, {0x1000007ffc5103a8ull, 0x00000040}, {0x1000007ffc50a3a8ull, 0x1000007f},
    {0x1000007ffc5083a8ull, 0xfc70f860}, {0x1000007ffc50c3a8ull, 0x00000000}, {0x1000007ffc50e3a0ull, 0x001a7f0b}, {0x1000007ffc5103acull, 0x00000040},
    {0x1000007ffc50a3acull, 0x1000007f}, {0x1000007ffc5083acull, 0xfc500180}, {0x1000007ffc50c3acull, 0x8000ffff}, {0x1000007ffc5103b0ull, 0x00000040},
    {0x1000007ffc50a3b0ull, 0x1000007f}, {0x1000007ffc5083b0ull, 0xfc50e3ac}, {0x1000007ffc50c3b0ull, 0x0002fe0c}, {0x1000007ffc50e3acull, 0x0002fe0c},
    {0x1000007ffc5103b8ull, 0x00000060}, {0x1000007ffc50a3b8ull, 0x1000007f}, {0x1000007ffc5083b8ull, 0xfc50e2e8}, {0x1000007ffc50c3b8ull, 0x00043f07},
    {0x1000007ffc5103bcull, 0x00000060}, {0x1000007ffc50a3bcull, 0x1000007f}, {0x1000007ffc5083bcull, 0xfc50e2f4}, {0x1000007ffc50c3bcull, 0x0002f808},
    {0x1000007ffc5103c0ull, 0x00000060}, {0x1000007ffc50a3c0ull, 0x1000007f}, {0x1000007ffc5083c0ull, 0xfc50e304}, {0x1000007ffc50c3c0ull, 0x0002c708},
    {0x1000007ffc5103b4ull, 0x00000060}, {0x1000007ffc50a3b4ull, 0x1000007f}, {0x1000007ffc5083b4ull, 0xfc50e3b8}, {0x1000007ffc50c3b4ull, 0x0000fe0c},
    {0x1000007ffc5103c8ull, 0x00000060}, {0x1000007ffc50a3c8ull, 0x1000007f}, {0x1000007ffc5083c8ull, 0xfc50e314}, {0x1000007ffc50c3c8ull, 0x00023f08},
    {0x1000007ffc5103ccull, 0x00000060}, {0x1000007ffc50a3ccull, 0x1000007f}, {0x1000007ffc5083ccull, 0xfc50e320}, {0x1000007ffc50c3ccull, 0x0002f809},
    {0x1000007ffc5103d0ull, 0x00000060}, {0x1000007ffc50a3d0ull, 0x1000007f}, {0x1000007ffc5083d0ull, 0xfc50e330}, {0x1000007ffc50c3d0ull, 0x0002c709},
    {0x1000007ffc5103c4ull, 0x00000060}, {0x1000007ffc50a3c4ull, 0x1000007f}, {0x1000007ffc5083c4ull, 0xfc50e3c8}, {0x1000007ffc50c3c4ull, 0x0000fe0c},
    {0x1000007ffc5103d8ull, 0x00000060}, {0x1000007ffc50a3d8ull, 0x1000007f}, {0x1000007ffc5083d8ull, 0xfc50e340}, {0x1000007ffc50c3d8ull, 0x00023f09},
    {0x1000007ffc5103dcull, 0x00000060}, {0x1000007ffc50a3dcull, 0x1000007f}, {0x1000007ffc5083dcull, 0xfc50e34c}, {0x1000007ffc50c3dcull, 0x0002f80a},
    {0x1000007ffc5103e0ull, 0x00000060}, {0x1000007ffc50a3e0ull, 0x1000007f}, {0x1000007ffc5083e0ull, 0xfc50e35c}, {0x1000007ffc50c3e0ull, 0x0002c70a},
    {0x1000007ffc5103d4ull, 0x00000060}, {0x1000007ffc50a3d4ull, 0x1000007f}, {0x1000007ffc5083d4ull, 0xfc50e3d8}, {0x1000007ffc50c3d4ull, 0x0000fe0c},
    {0x1000007ffc5103e8ull, 0x00000060}, {0x1000007ffc50a3e8ull, 0x1000007f}, {0x1000007ffc5083e8ull, 0xfc50e36c}, {0x1000007ffc50c3e8ull, 0x00023f0a},
    {0x1000007ffc5103ecull, 0x00000060}, {0x1000007ffc50a3ecull, 0x1000007f}, {0x1000007ffc5083ecull, 0xfc50e378}, {0x1000007ffc50c3ecull, 0x0002f80b},
    {0x1000007ffc5103f0ull, 0x00000060}, {0x1000007ffc50a3f0ull, 0x1000007f}, {0x1000007ffc5083f0ull, 0xfc50e388}, {0x1000007ffc50c3f0ull, 0x0002e70b},
    {0x1000007ffc5103e4ull, 0x00000060}, {0x1000007ffc50a3e4ull, 0x1000007f}, {0x1000007ffc5083e4ull, 0xfc50e3e8}, {0x1000007ffc50c3e4ull, 0x0000fe0c},
    {0x1000007ffc5103f8ull, 0x00000020}, {0x1000007ffc50a3f8ull, 0x1000007f}, {0x1000007ffc5083f8ull, 0xfc50e394}, {0x1000007ffc50c3f8ull, 0x00029f0b},
    {0x1000007ffc5103fcull, 0x00000020}, {0x1000007ffc50a3fcull, 0x1000007f}, {0x1000007ffc5083fcull, 0xfc50e3a0}, {0x1000007ffc50c3fcull, 0x001a7f0b},
    {0x1000007ffc5103f4ull, 0x00000020}, {0x1000007ffc50a3f4ull, 0x1000007f}, {0x1000007ffc5083f4ull, 0xfc50e3f8}, {0x1000007ffc50c3f4ull, 0x0000fe0c},
    {0x1000007ffc701720ull, 0x01000000}, {0x1000007ffc701200ull, 0x00000001}, {0x1000007ffc710060ull, 0x00000060}, {0x1000007ffc70a060ull, 0x1000007f},
    {0x1000007ffc708060ull, 0xfc701720}, {0x1000007ffc70c060ull, 0x81000001}, {0x1000007ffc710064ull, 0x00000110}, {0x1000007ffc70a064ull, 0x00000000},
    {0x1000007ffc708064ull, 0x00000002}, {0x1000007ffc70c064ull, 0x00000001}, {0x1000007ffc710068ull, 0x00000000}, {0x1000007ffc70a068ull, 0x1000007f},
    {0x1000007ffc708068ull, 0xfc701204}, {0x1000007ffc70c068ull, 0x80000001}, {0x1000007ffc71006cull, 0x00000000}, {0x1000007ffc70a06cull, 0x1000007f},
    {0x1000007ffc70806cull, 0xfce88580}, {0x1000007ffc70c06cull, 0x00060605}, {0x1000007ffc70e060ull, 0x8001fe90}, {0x1000007ffc710070ull, 0x00000060},
    {0x1000007ffc70a070ull, 0x1000007f}, {0x1000007ffc708070ull, 0xfc701720}, {0x1000007ffc70c070ull, 0x81000001}, {0x1000007ffc710074ull, 0x00000110},
    {0x1000007ffc70a074ull, 0x00000000}, {0x1000007ffc708074ull, 0x00000002}, {0x1000007ffc70c074ull, 0x00000001}, {0x1000007ffc710078ull, 0x00000000},
    {0x1000007ffc70a078ull, 0x1000007f}, {0x1000007ffc708078ull, 0xfc701208}, {0x1000007ffc70c078ull, 0x80000001}, {0x1000007ffc71007cull, 0x00000000},
    {0x1000007ffc70a07cull, 0x1000007f}, {0x1000007ffc70807cull, 0xfce88580}, {0x1000007ffc70c07cull, 0x000e0705}, {0x1000007ffc70e070ull, 0x8001fd90},
    {0x1000007ffc710fb0ull, 0x00020040}, {0x1000007ffc70afb0ull, 0x1000007f}, {0x1000007ffc708fb0ull, 0xfc704004}, {0x1000007ffc70cfb0ull, 0x8000ffff},
    {0x1000007ffc710fb4ull, 0x00020040}, {0x1000007ffc70afb4ull, 0x1000007f}, {0x1000007ffc708fb4ull, 0xfc70efb0}, {0x1000007ffc70cfb4ull, 0x0002fd00},
    {0x1000007ffc710fb8ull, 0x00000010}, {0x1000007ffc70afb8ull, 0x00000000}, {0x1000007ffc708fb8ull, 0x00000003}, {0x1000007ffc70cfb8ull, 0x00000001},
    {0x1000007ffc70efb0ull, 0x0002fd00}, {0x1000007ffc510404ull, 0x00000040}, {0x1000007ffc50a404ull, 0x1000007f}, {0x1000007ffc508404ull, 0xfc500184},
    {0x1000007ffc50c404ull, 0x8000fffe}, {0x1000007ffc510408ull, 0x00000040}, {0x1000007ffc50a408ull, 0x1000007f}, {0x1000007ffc508408ull, 0xfc500188},
    {0x1000007ffc50c408ull, 0x8000fffe}, {0x1000007ffc51040cull, 0x00000040}, {0x1000007ffc50a40cull, 0x1000007f}, {0x1000007ffc50840cull, 0xfc500208},
    {0x1000007ffc50c40cull, 0x80000001}, {0x1000007ffc50e404ull, 0x0004f90c}, {0x1000007ffc510410ull, 0x00000060}, {0x1000007ffc50a410ull, 0x1000007f},
    {0x1000007ffc508410ull, 0xfc50018c}, {0x1000007ffc50c410ull, 0x8000ffff}, {0x1000007ffc510414ull, 0x00000060}, {0x1000007ffc50a414ull, 0x1000007f},
    {0x1000007ffc508414ull, 0xfc500190}, {0x1000007ffc50c414ull, 0x8000ffff}, {0x1000007ffc510418ull, 0x00000060}, {0x1000007ffc50a418ull, 0x1000007f},
    {0x1000007ffc508418ull, 0xfc500194}, {0x1000007ffc50c418ull, 0x8000ffff}, {0x1000007ffc51041cull, 0x00000060}, {0x1000007ffc50a41cull, 0x1000007f},
    {0x1000007ffc50841cull, 0xfc500208}, {0x1000007ffc50c41cull, 0x80000001}, {0x1000007ffc50e410ull, 0x0002c70c}, {0x1000007ffc510420ull, 0x00000040},
    {0x1000007ffc50a420ull, 0x1000007f}, {0x1000007ffc508420ull, 0xfc500198}, {0x1000007ffc50c420ull, 0x8000ffff}, {0x1000007ffc510424ull, 0x00000040},
    {0x1000007ffc50a424ull, 0x1000007f}, {0x1000007ffc508424ull, 0xfc50019c}, {0x1000007ffc50c424ull, 0x8000ffff}, {0x1000007ffc510428ull, 0x00000040},
    {0x1000007ffc50a428ull, 0x1000007f}, {0x1000007ffc508428ull, 0xfc500208}, {0x1000007ffc50c428ull, 0x80000001}, {0x1000007ffc50e420ull, 0x00023f0c},
    {0x1000007ffc51042cull, 0x00000060}, {0x1000007ffc50a42cull, 0x1000007f}, {0x1000007ffc50842cull, 0xfc5001a0}, {0x1000007ffc50c42cull, 0x8000ffff},
    {0x1000007ffc510430ull, 0x00000060}, {0x1000007ffc50a430ull, 0x1000007f}, {0x1000007ffc508430ull, 0xfc5001a4}, {0x1000007ffc50c430ull, 0x8000ffff},
    {0x1000007ffc510434ull, 0x00000060}, {0x1000007ffc50a434ull, 0x1000007f}, {0x1000007ffc508434ull, 0xfc5001a8}, {0x1000007ffc50c434ull, 0x8000ffff},
    {0x1000007ffc510438ull, 0x00000060}, {0x1000007ffc50a438ull, 0x1000007f}, {0x1000007ffc508438ull, 0xfc500208}, {0x1000007ffc50c438ull, 0x80000001},
    {0x1000007ffc50e42cull, 0x0002f80d}, {0x1000007ffc51043cull, 0x00000060}, {0x1000007ffc50a43cull, 0x1000007f}, {0x1000007ffc50843cull, 0xfc5001ac},
    {0x1000007ffc50c43cull, 0x8000ffff}, {0x1000007ffc510440ull, 0x00000060}, {0x1000007ffc50a440ull, 0x1000007f}, {0x1000007ffc508440ull, 0xfc5001b0},
    {0x1000007ffc50c440ull, 0x8000ffff}, {0x1000007ffc510444ull, 0x00000060}, {0x1000007ffc50a444ull, 0x1000007f}, {0x1000007ffc508444ull, 0xfc5001b4},
    {0x1000007ffc50c444ull, 0x8000ffff}, {0x1000007ffc510448ull, 0x00000060}, {0x1000007ffc50a448ull, 0x1000007f}, {0x1000007ffc508448ull, 0xfc500208},
    {0x1000007ffc50c448ull, 0x80000001}, {0x1000007ffc50e43cull, 0x0002c70d}, {0x1000007ffc51044cull, 0x00000040}, {0x1000007ffc50a44cull, 0x1000007f},
    {0x1000007ffc50844cull, 0xfc5001b8}, {0x1000007ffc50c44cull, 0x8000ffff}, {0x1000007ffc510450ull, 0x00000040}, {0x1000007ffc50a450ull, 0x1000007f},
    {0x1000007ffc508450ull, 0xfc5001bc}, {0x1000007ffc50c450ull, 0x8000ffff}, {0x1000007ffc510454ull, 0x00000040}, {0x1000007ffc50a454ull, 0x1000007f},
    {0x1000007ffc508454ull, 0xfc500208}, {0x1000007ffc50c454ull, 0x80000001}, {0x1000007ffc50e44cull, 0x00023f0d}, {0x1000007ffc510458ull, 0x00000060},
    {0x1000007ffc50a458ull, 0x1000007f}, {0x1000007ffc508458ull, 0xfc5001c0}, {0x1000007ffc50c458ull, 0x8000ffff}, {0x1000007ffc51045cull, 0x00000060},
    {0x1000007ffc50a45cull, 0x1000007f}, {0x1000007ffc50845cull, 0xfc5001c4}, {0x1000007ffc50c45cull, 0x8000ffff}, {0x1000007ffc510460ull, 0x00000060},
    {0x1000007ffc50a460ull, 0x1000007f}, {0x1000007ffc508460ull, 0xfc5001c8}, {0x1000007ffc50c460ull, 0x8000ffff}, {0x1000007ffc510464ull, 0x00000060},
    {0x1000007ffc50a464ull, 0x1000007f}, {0x1000007ffc508464ull, 0xfc500208}, {0x1000007ffc50c464ull, 0x80000001}, {0x1000007ffc50e458ull, 0x0002f80e},
    {0x1000007ffc510468ull, 0x00000060}, {0x1000007ffc50a468ull, 0x1000007f}, {0x1000007ffc508468ull, 0xfc5001cc}, {0x1000007ffc50c468ull, 0x8000ffff},
    {0x1000007ffc51046cull, 0x00000060}, {0x1000007ffc50a46cull, 0x1000007f}, {0x1000007ffc50846cull, 0xfc5001d0}, {0x1000007ffc50c46cull, 0x8000ffff},
    {0x1000007ffc510470ull, 0x00000060}, {0x1000007ffc50a470ull, 0x1000007f}, {0x1000007ffc508470ull, 0xfc5001d4}, {0x1000007ffc50c470ull, 0x8000ffff},
    {0x1000007ffc510474ull, 0x00000060}, {0x1000007ffc50a474ull, 0x1000007f}, {0x1000007ffc508474ull, 0xfc500208}, {0x1000007ffc50c474ull, 0x80000001},
    {0x1000007ffc50e468ull, 0x0002c70e}, {0x1000007ffc510478ull, 0x00000040}, {0x1000007ffc50a478ull, 0x1000007f}, {0x1000007ffc508478ull, 0xfc5001d8},
    {0x1000007ffc50c478ull, 0x8000ffff}, {0x1000007ffc51047cull, 0x00000040}, {0x1000007ffc50a47cull, 0x1000007f}, {0x1000007ffc50847cull, 0xfc5001dc},
    {0x1000007ffc50c47cull, 0x8000ffff}, {0x1000007ffc510480ull, 0x00000040}, {0x1000007ffc50a480ull, 0x1000007f}, {0x1000007ffc508480ull, 0xfc500208},
    {0x1000007ffc50c480ull, 0x80000001}, {0x1000007ffc50e478ull, 0x00023f0e}, {0x1000007ffc510484ull, 0x00000060}, {0x1000007ffc50a484ull, 0x1000007f},
    {0x1000007ffc508484ull, 0xfc5001e0}, {0x1000007ffc50c484ull, 0x8000ffff}, {0x1000007ffc510488ull, 0x00000060}, {0x1000007ffc50a488ull, 0x1000007f},
    {0x1000007ffc508488ull, 0xfc5001e4}, {0x1000007ffc50c488ull, 0x8000ffff}, {0x1000007ffc51048cull, 0x00000060}, {0x1000007ffc50a48cull, 0x1000007f},
    {0x1000007ffc50848cull, 0xfc5001e8}, {0x1000007ffc50c48cull, 0x8000ffff}, {0x1000007ffc510490ull, 0x00000060}, {0x1000007ffc50a490ull, 0x1000007f},
    {0x1000007ffc508490ull, 0xfc500208}, {0x1000007ffc50c490ull, 0x80000001}, {0x1000007ffc50e484ull, 0x0002f80f}, {0x1000007ffc510494ull, 0x00000060},
    {0x1000007ffc50a494ull, 0x1000007f}, {0x1000007ffc508494ull, 0xfc5001ec}, {0x1000007ffc50c494ull, 0x8000ffff}, {0x1000007ffc510498ull, 0x00000060},
    {0x1000007ffc50a498ull, 0x1000007f}, {0x1000007ffc508498ull, 0xfc5001f0}, {0x1000007ffc50c498ull, 0x8000ffff}, {0x1000007ffc51049cull, 0x00000060},
    {0x1000007ffc50a49cull, 0x1000007f}, {0x1000007ffc50849cull, 0xfc5001f4}, {0x1000007ffc50c49cull, 0x8000ffff}, {0x1000007ffc5104a0ull, 0x00000060},
    {0x1000007ffc50a4a0ull, 0x1000007f}, {0x1000007ffc5084a0ull, 0xfc500208}, {0x1000007ffc50c4a0ull, 0x80000001}, {0x1000007ffc50e494ull, 0x0002c70f},
    {0x1000007ffc5104a4ull, 0x00000040}, {0x1000007ffc50a4a4ull, 0x1000007f}, {0x1000007ffc5084a4ull, 0xfc5001f8}, {0x1000007ffc50c4a4ull, 0x8000ffff},
    {0x1000007ffc5104a8ull, 0x00000040}, {0x1000007ffc50a4a8ull, 0x1000007f}, {0x1000007ffc5084a8ull, 0xfc5001fc}, {0x1000007ffc50c4a8ull, 0x8000ffff},
    {0x1000007ffc5104acull, 0x00000040}, {0x1000007ffc50a4acull, 0x1000007f}, {0x1000007ffc5084acull, 0xfc500208}, {0x1000007ffc50c4acull, 0x80000001},
    {0x1000007ffc50e4a4ull, 0x00023f0f}, {0x1000007ffc5104b0ull, 0x00000040}, {0x1000007ffc50a4b0ull, 0x1000007f}, {0x1000007ffc5084b0ull, 0xfc500200},
    {0x1000007ffc50c4b0ull, 0x8000ffff}, {0x1000007ffc5104b4ull, 0x00000040}, {0x1000007ffc50a4b4ull, 0x1000007f}, {0x1000007ffc5084b4ull, 0xfc500204},
    {0x1000007ffc50c4b4ull, 0x8000ffff}, {0x1000007ffc5104b8ull, 0x00000040}, {0x1000007ffc50a4b8ull, 0x1000007f}, {0x1000007ffc5084b8ull, 0xfc500208},
    {0x1000007ffc50c4b8ull, 0x80000001}, {0x1000007ffc50e4b0ull, 0x0002fc10}, {0x1000007ffc5104bcull, 0x00000040}, {0x1000007ffc50a4bcull, 0x1000007f},
    {0x1000007ffc5084bcull, 0xfc500208}, {0x1000007ffc50c4bcull, 0x8000fff3}, {0x1000007ffc5104c0ull, 0x00000040}, {0x1000007ffc50a4c0ull, 0x1000007f},
    {0x1000007ffc5084c0ull, 0xfc701720}, {0x1000007ffc50c4c0ull, 0x81000001}, {0x1000007ffc711870ull, 0x00000130}, {0x1000007ffc70b870ull, 0x00000000},
    {0x1000007ffc709870ull, 0x00000002}, {0x1000007ffc70d870ull, 0x00000001}, {0x1000007ffc711874ull, 0x00000020}, {0x1000007ffc70b874ull, 0x1000007f},
    {0x1000007ffc709874ull, 0xfc50020c}, {0x1000007ffc70d874ull, 0x80000001}, {0x1000007ffc5104c4ull, 0x00000040}, {0x1000007ffc50a4c4ull, 0x1000007f},
    {0x1000007ffc5084c4ull, 0xfc70f870}, {0x1000007ffc50c4c4ull, 0x00000000}, {0x1000007ffc50e4bcull, 0x001afb10}, {0x1000007ffc5104c8ull, 0x00000040},
    {0x1000007ffc50a4c8ull, 0x1000007f}, {0x1000007ffc5084c8ull, 0xfc50020c}, {0x1000007ffc50c4c8ull, 0x8000ffff}, {0x1000007ffc5104ccull, 0x00000040},
    {0x1000007ffc50a4ccull, 0x1000007f}, {0x1000007ffc5084ccull, 0xfc50e4c8}, {0x1000007ffc50c4ccull, 0x0002f710}, {0x1000007ffc50e4c8ull, 0x0002f710},
    {0x1000007ffc5104d4ull, 0x00000060}, {0x1000007ffc50a4d4ull, 0x1000007f}, {0x1000007ffc5084d4ull, 0xfc50e404}, {0x1000007ffc50c4d4ull, 0x0004f90c},
    {0x1000007ffc5104d8ull, 0x00000060}, {0x1000007ffc50a4d8ull, 0x1000007f}, {0x1000007ffc5084d8ull, 0xfc50e410}, {0x1000007ffc50c4d8ull, 0x0002c70c},
    {0x1000007ffc5104dcull, 0x00000060}, {0x1000007ffc50a4dcull, 0x1000007f}, {0x1000007ffc5084dcull, 0xfc50e420}, {0x1000007ffc50c4dcull, 0x00023f0c},
    {0x1000007ffc5104d0ull, 0x00000060}, {0x1000007ffc50a4d0ull, 0x1000007f}, {0x1000007ffc5084d0ull, 0xfc50e4d4}, {0x1000007ffc50c4d0ull, 0x0000f710},
    {0x1000007ffc5104e4ull, 0x00000060}, {0x1000007ffc50a4e4ull, 0x1000007f}, {0x1000007ffc5084e4ull, 0xfc50e42c}, {0x1000007ffc50c4e4ull, 0x0002f80d},
    {0x1000007ffc5104e8ull, 0x00000060}, {0x1000007ffc50a4e8ull, 0x1000007f}, {0x1000007ffc5084e8ull, 0xfc50e43c}, {0x1000007ffc50c4e8ull, 0x0002c70d},
    {0x1000007ffc5104ecull, 0x00000060}, {0x1000007ffc50a4ecull, 0x1000007f}, {0x1000007ffc5084ecull, 0xfc50e44c}, {0x1000007ffc50c4ecull, 0x00023f0d},
    {0x1000007ffc5104e0ull, 0x00000060}, {0x1000007ffc50a4e0ull, 0x1000007f}, {0x1000007ffc5084e0ull, 0xfc50e4e4}, {0x1000007ffc50c4e0ull, 0x0000f710},
    {0x1000007ffc5104f4ull, 0x00000060}, {0x1000007ffc50a4f4ull, 0x1000007f}, {0x1000007ffc5084f4ull, 0xfc50e458}, {0x1000007ffc50c4f4ull, 0x0002f80e},
    {0x1000007ffc5104f8ull, 0x00000060}, {0x1000007ffc50a4f8ull, 0x1000007f}, {0x1000007ffc5084f8ull, 0xfc50e468}, {0x1000007ffc50c4f8ull, 0x0002c70e},
    {0x1000007ffc5104fcull, 0x00000060}, {0x1000007ffc50a4fcull, 0x1000007f}, {0x1000007ffc5084fcull, 0xfc50e478}, {0x1000007ffc50c4fcull, 0x00023f0e},
    {0x1000007ffc5104f0ull, 0x00000060}, {0x1000007ffc50a4f0ull, 0x1000007f}, {0x1000007ffc5084f0ull, 0xfc50e4f4}, {0x1000007ffc50c4f0ull, 0x0000f710},
    {0x1000007ffc510504ull, 0x00000060}, {0x1000007ffc50a504ull, 0x1000007f}, {0x1000007ffc508504ull, 0xfc50e484}, {0x1000007ffc50c504ull, 0x0002f80f},
    {0x1000007ffc510508ull, 0x00000060}, {0x1000007ffc50a508ull, 0x1000007f}, {0x1000007ffc508508ull, 0xfc50e494}, {0x1000007ffc50c508ull, 0x0002c70f},
    {0x1000007ffc51050cull, 0x00000060}, {0x1000007ffc50a50cull, 0x1000007f}, {0x1000007ffc50850cull, 0xfc50e4a4}, {0x1000007ffc50c50cull, 0x00023f0f},
    {0x1000007ffc510500ull, 0x00000060}, {0x1000007ffc50a500ull, 0x1000007f}, {0x1000007ffc508500ull, 0xfc50e504}, {0x1000007ffc50c500ull, 0x0000f710},
    {0x1000007ffc510514ull, 0x00000020}, {0x1000007ffc50a514ull, 0x1000007f}, {0x1000007ffc508514ull, 0xfc50e4b0}, {0x1000007ffc50c514ull, 0x0002fc10},
    {0x1000007ffc510518ull, 0x00000020}, {0x1000007ffc50a518ull, 0x1000007f}, {0x1000007ffc508518ull, 0xfc50e4bc}, {0x1000007ffc50c518ull, 0x001afb10},
    {0x1000007ffc510510ull, 0x00000020}, {0x1000007ffc50a510ull, 0x1000007f}, {0x1000007ffc508510ull, 0xfc50e514}, {0x1000007ffc50c510ull, 0x0000f710},
    {0x1000007ffc701740ull, 0x01000000}, {0x1000007ffc701400ull, 0x00000001}, {0x1000007ffc710080ull, 0x00000060}, {0x1000007ffc70a080ull, 0x1000007f},
    {0x1000007ffc708080ull, 0xfc701740}, {0x1000007ffc70c080ull, 0x81000001}, {0x1000007ffc710084ull, 0x00000110}, {0x1000007ffc70a084ull, 0x00000000},
    {0x1000007ffc708084ull, 0x00000004}, {0x1000007ffc70c084ull, 0x00000001}, {0x1000007ffc710088ull, 0x00000000}, {0x1000007ffc70a088ull, 0x1000007f},
    {0x1000007ffc708088ull, 0xfc701404}, {0x1000007ffc70c088ull, 0x80000001}, {0x1000007ffc71008cull, 0x00000000}, {0x1000007ffc70a08cull, 0x1000007f},
    {0x1000007ffc70808cull, 0xfce88580}, {0x1000007ffc70c08cull, 0x00060809}, {0x1000007ffc70e080ull, 0x8001fea0}, {0x1000007ffc710090ull, 0x00000060},
    {0x1000007ffc70a090ull, 0x1000007f}, {0x1000007ffc708090ull, 0xfc701740}, {0x1000007ffc70c090ull, 0x81000001}, {0x1000007ffc710094ull, 0x00000110},
    {0x1000007ffc70a094ull, 0x00000000}, {0x1000007ffc708094ull, 0x00000004}, {0x1000007ffc70c094ull, 0x00000001}, {0x1000007ffc710098ull, 0x00000000},
    {0x1000007ffc70a098ull, 0x1000007f}, {0x1000007ffc708098ull, 0xfc701408}, {0x1000007ffc70c098ull, 0x80000001}, {0x1000007ffc71009cull, 0x00000000},
    {0x1000007ffc70a09cull, 0x1000007f}, {0x1000007ffc70809cull, 0xfce88580}, {0x1000007ffc70c09cull, 0x000e0909}, {0x1000007ffc70e090ull, 0x8001fda0},
    {0x1000007ffc710fbcull, 0x00020040}, {0x1000007ffc70afbcull, 0x1000007f}, {0x1000007ffc708fbcull, 0xfc704008}, {0x1000007ffc70cfbcull, 0x8000ffff},
    {0x1000007ffc710fc0ull, 0x00020040}, {0x1000007ffc70afc0ull, 0x1000007f}, {0x1000007ffc708fc0ull, 0xfc70efbc}, {0x1000007ffc70cfc0ull, 0x0002fb00},
    {0x1000007ffc710fc4ull, 0x00000010}, {0x1000007ffc70afc4ull, 0x00000000}, {0x1000007ffc708fc4ull, 0x00000005}, {0x1000007ffc70cfc4ull, 0x00000001},
    {0x1000007ffc70efbcull, 0x0002fb00}, {0x1000007ffc510520ull, 0x00000040}, {0x1000007ffc50a520ull, 0x1000007f}, {0x1000007ffc508520ull, 0xfc500210},
    {0x1000007ffc50c520ull, 0x8000fffe}, {0x1000007ffc510524ull, 0x00000040}, {0x1000007ffc50a524ull, 0x1000007f}, {0x1000007ffc508524ull, 0xfc500214},
    {0x1000007ffc50c524ull, 0x8000fffe}, {0x1000007ffc510528ull, 0x00000040}, {0x1000007ffc50a528ull, 0x1000007f}, {0x1000007ffc508528ull, 0xfc500294},
    {0x1000007ffc50c528ull, 0x80000001}, {0x1000007ffc50e520ull, 0x0004cf10}, {0x1000007ffc51052cull, 0x00000040}, {0x1000007ffc50a52cull, 0x1000007f},
    {0x1000007ffc50852cull, 0xfc500218}, {0x1000007ffc50c52cull, 0x8000ffff}, {0x1000007ffc510530ull, 0x00000040}, {0x1000007ffc50a530ull, 0x1000007f},
    {0x1000007ffc508530ull, 0xfc50021c}, {0x1000007ffc50c530ull, 0x8000ffff}, {0x1000007ffc510534ull, 0x00000040}, {0x1000007ffc50a534ull, 0x1000007f},
    {0x1000007ffc508534ull, 0xfc500294}, {0x1000007ffc50c534ull, 0x80000001}, {0x1000007ffc50e52cull, 0x00023f10}, {0x1000007ffc510538ull, 0x00000060},
    {0x1000007ffc50a538ull, 0x1000007f}, {0x1000007ffc508538ull, 0xfc500220}, {0x1000007ffc50c538ull, 0x8000ffff}, {0x1000007ffc51053cull, 0x00000060},
    {0x1000007ffc50a53cull, 0x1000007f}, {0x1000007ffc50853cull, 0xfc500224}, {0x1000007ffc50c53cull, 0x8000ffff}, {0x1000007ffc510540ull, 0x00000060},
    {0x1000007ffc50a540ull, 0x1000007f}, {0x1000007ffc508540ull, 0xfc500228}, {0x1000007ffc50c540ull, 0x8000ffff}, {0x1000007ffc510544ull, 0x00000060},
    {0x1000007ffc50a544ull, 0x1000007f}, {0x1000007ffc508544ull, 0xfc500294}, {0x1000007ffc50c544ull, 0x80000001}, {0x1000007ffc50e538ull, 0x0002f811},
    {0x1000007ffc510548ull, 0x00000060}, {0x1000007ffc50a548ull, 0x1000007f}, {0x1000007ffc508548ull, 0xfc50022c}, {0x1000007ffc50c548ull, 0x8000ffff},
    {0x1000007ffc51054cull, 0x00000060}, {0x1000007ffc50a54cull, 0x1000007f}, {0x1000007ffc50854cull, 0xfc500230}, {0x1000007ffc50c54cull, 0x8000ffff},
    {0x1000007ffc510550ull, 0x00000060}, {0x1000007ffc50a550ull, 0x1000007f}, {0x1000007ffc508550ull, 0xfc500234}, {0x1000007ffc50c550ull, 0x8000ffff},
    {0x1000007ffc510554ull, 0x00000060}, {0x1000007ffc50a554ull, 0x1000007f}, {0x1000007ffc508554ull, 0xfc500294}, {0x1000007ffc50c554ull, 0x80000001},
    {0x1000007ffc50e548ull, 0x0002c711}, {0x1000007ffc510558ull, 0x00000040}, {0x1000007ffc50a558ull, 0x1000007f}, {0x1000007ffc508558ull, 0xfc500238},
    {0x1000007ffc50c558ull, 0x8000ffff}, {0x1000007ffc51055cull, 0x00000040}, {0x1000007ffc50a55cull, 0x1000007f}, {0x1000007ffc50855cull, 0xfc50023c},
    {0x1000007ffc50c55cull, 0x8000ffff}, {0x1000007ffc510560ull, 0x00000040}, {0x1000007ffc50a560ull, 0x1000007f}, {0x1000007ffc508560ull, 0xfc500294},
    {0x1000007ffc50c560ull, 0x80000001}, {0x1000007ffc50e558ull, 0x00023f11}, {0x1000007ffc510564ull, 0x00000060}, {0x1000007ffc50a564ull, 0x1000007f},
    {0x1000007ffc508564ull, 0xfc500240}, {0x1000007ffc50c564ull, 0x8000ffff}, {0x1000007ffc510568ull, 0x00000060}, {0x1000007ffc50a568ull, 0x1000007f},
    {0x1000007ffc508568ull, 0xfc500244}, {0x1000007ffc50c568ull, 0x8000ffff}, {0x1000007ffc51056cull, 0x00000060}, {0x1000007ffc50a56cull, 0x1000007f},
    {0x1000007ffc50856cull, 0xfc500248}, {0x1000007ffc50c56cull, 0x8000ffff}, {0x1000007ffc510570ull, 0x00000060}, {0x1000007ffc50a570ull, 0x1000007f},
    {0x1000007ffc508570ull, 0xfc500294}, {0x1000007ffc50c570ull, 0x80000001}, {0x1000007ffc50e564ull, 0x0002f812}, {0x1000007ffc510574ull, 0x00000060},
    {0x1000007ffc50a574ull, 0x1000007f}, {0x1000007ffc508574ull, 0xfc50024c}, {0x1000007ffc50c574ull, 0x8000ffff}, {0x1000007ffc510578ull, 0x00000060},
    {0x1000007ffc50a578ull, 0x1000007f}, {0x1000007ffc508578ull, 0xfc500250}, {0x1000007ffc50c578ull, 0x8000ffff}, {0x1000007ffc51057cull, 0x00000060},
    {0x1000007ffc50a57cull, 0x1000007f}, {0x1000007ffc50857cull, 0xfc500254}, {0x1000007ffc50c57cull, 0x8000ffff}, {0x1000007ffc510580ull, 0x00000060},
    {0x1000007ffc50a580ull, 0x1000007f}, {0x1000007ffc508580ull, 0xfc500294}, {0x1000007ffc50c580ull, 0x80000001}, {0x1000007ffc50e574ull, 0x0002c712},
    {0x1000007ffc510584ull, 0x00000040}, {0x1000007ffc50a584ull, 0x1000007f}, {0x1000007ffc508584ull, 0xfc500258}, {0x1000007ffc50c584ull, 0x8000ffff},
    {0x1000007ffc510588ull, 0x00000040}, {0x1000007ffc50a588ull, 0x1000007f}, {0x1000007ffc508588ull, 0xfc50025c}, {0x1000007ffc50c588ull, 0x8000ffff},
    {0x1000007ffc51058cull, 0x00000040}, {0x1000007ffc50a58cull, 0x1000007f}, {0x1000007ffc50858cull, 0xfc500294}, {0x1000007ffc50c58cull, 0x80000001},
    {0x1000007ffc50e584ull, 0x00023f12}, {0x1000007ffc510590ull, 0x00000060}, {0x1000007ffc50a590ull, 0x1000007f}, {0x1000007ffc508590ull, 0xfc500260},
    {0x1000007ffc50c590ull, 0x8000ffff}, {0x1000007ffc510594ull, 0x00000060}, {0x1000007ffc50a594ull, 0x1000007f}, {0x1000007ffc508594ull, 0xfc500264},
    {0x1000007ffc50c594ull, 0x8000ffff}, {0x1000007ffc510598ull, 0x00000060}, {0x1000007ffc50a598ull, 0x1000007f}, {0x1000007ffc508598ull, 0xfc500268},
    {0x1000007ffc50c598ull, 0x8000ffff}, {0x1000007ffc51059cull, 0x00000060}, {0x1000007ffc50a59cull, 0x1000007f}, {0x1000007ffc50859cull, 0xfc500294},
    {0x1000007ffc50c59cull, 0x80000001}, {0x1000007ffc50e590ull, 0x0002f813}, {0x1000007ffc5105a0ull, 0x00000060}, {0x1000007ffc50a5a0ull, 0x1000007f},
    {0x1000007ffc5085a0ull, 0xfc50026c}, {0x1000007ffc50c5a0ull, 0x8000ffff}, {0x1000007ffc5105a4ull, 0x00000060}, {0x1000007ffc50a5a4ull, 0x1000007f},
    {0x1000007ffc5085a4ull, 0xfc500270}, {0x1000007ffc50c5a4ull, 0x8000ffff}, {0x1000007ffc5105a8ull, 0x00000060}, {0x1000007ffc50a5a8ull, 0x1000007f},
    {0x1000007ffc5085a8ull, 0xfc500274}, {0x1000007ffc50c5a8ull, 0x8000ffff}, {0x1000007ffc5105acull, 0x00000060}, {0x1000007ffc50a5acull, 0x1000007f},
    {0x1000007ffc5085acull, 0xfc500294}, {0x1000007ffc50c5acull, 0x80000001}, {0x1000007ffc50e5a0ull, 0x0002c713}, {0x1000007ffc5105b0ull, 0x00000040},
    {0x1000007ffc50a5b0ull, 0x1000007f}, {0x1000007ffc5085b0ull, 0xfc500278}, {0x1000007ffc50c5b0ull, 0x8000ffff}, {0x1000007ffc5105b4ull, 0x00000040},
    {0x1000007ffc50a5b4ull, 0x1000007f}, {0x1000007ffc5085b4ull, 0xfc50027c}, {0x1000007ffc50c5b4ull, 0x8000ffff}, {0x1000007ffc5105b8ull, 0x00000040},
    {0x1000007ffc50a5b8ull, 0x1000007f}, {0x1000007ffc5085b8ull, 0xfc500294}, {0x1000007ffc50c5b8ull, 0x80000001}, {0x1000007ffc50e5b0ull, 0x00023f13},
    {0x1000007ffc5105bcull, 0x00000060}, {0x1000007ffc50a5bcull, 0x1000007f}, {0x1000007ffc5085bcull, 0xfc500280}, {0x1000007ffc50c5bcull, 0x8000ffff},
    {0x1000007ffc5105c0ull, 0x00000060}, {0x1000007ffc50a5c0ull, 0x1000007f}, {0x1000007ffc5085c0ull, 0xfc500284}, {0x1000007ffc50c5c0ull, 0x8000ffff},
    {0x1000007ffc5105c4ull, 0x00000060}, {0x1000007ffc50a5c4ull, 0x1000007f}, {0x1000007ffc5085c4ull, 0xfc500288}, {0x1000007ffc50c5c4ull, 0x8000ffff},
    {0x1000007ffc5105c8ull, 0x00000060}, {0x1000007ffc50a5c8ull, 0x1000007f}, {0x1000007ffc5085c8ull, 0xfc500294}, {0x1000007ffc50c5c8ull, 0x80000001},
    {0x1000007ffc50e5bcull, 0x0002f814}, {0x1000007ffc5105ccull, 0x00000040}, {0x1000007ffc50a5ccull, 0x1000007f}, {0x1000007ffc5085ccull, 0xfc50028c},
    {0x1000007ffc50c5ccull, 0x8000ffff}, {0x1000007ffc5105d0ull, 0x00000040}, {0x1000007ffc50a5d0ull, 0x1000007f}, {0x1000007ffc5085d0ull, 0xfc500290},
    {0x1000007ffc50c5d0ull, 0x8000ffff}, {0x1000007ffc5105d4ull, 0x00000040}, {0x1000007ffc50a5d4ull, 0x1000007f}, {0x1000007ffc5085d4ull, 0xfc500294},
    {0x1000007ffc50c5d4ull, 0x80000001}, {0x1000007ffc50e5ccull, 0x0002e714}, {0x1000007ffc5105d8ull, 0x00000040}, {0x1000007ffc50a5d8ull, 0x1000007f},
    {0x1000007ffc5085d8ull, 0xfc500294}, {0x1000007ffc50c5d8ull, 0x8000fff3}, {0x1000007ffc5105dcull, 0x00000040}, {0x1000007ffc50a5dcull, 0x1000007f},
    {0x1000007ffc5085dcull, 0xfc701740}, {0x1000007ffc50c5dcull, 0x81000001}, {0x1000007ffc711880ull, 0x00000130}, {0x1000007ffc70b880ull, 0x00000000},
    {0x1000007ffc709880ull, 0x00000004}, {0x1000007ffc70d880ull, 0x00000001}, {0x1000007ffc711884ull, 0x00000020}, {0x1000007ffc70b884ull, 0x1000007f},
    {0x1000007ffc709884ull, 0xfc500298}, {0x1000007ffc70d884ull, 0x80000001}, {0x1000007ffc5105e0ull, 0x00000040}, {0x1000007ffc50a5e0ull, 0x1000007f},
    {0x1000007ffc5085e0ull, 0xfc70f880}, {0x1000007ffc50c5e0ull, 0x00000000}, {0x1000007ffc50e5d8ull, 0x001adf14}, {0x1000007ffc5105e4ull, 0x00000040},
    {0x1000007ffc50a5e4ull, 0x1000007f}, {0x1000007ffc5085e4ull, 0xfc500298}, {0x1000007ffc50c5e4ull, 0x8000ffff}, {0x1000007ffc5105e8ull, 0x00000040},
    {0x1000007ffc50a5e8ull, 0x1000007f}, {0x1000007ffc5085e8ull, 0xfc50e5e4}, {0x1000007ffc50c5e8ull, 0x0002bf14}, {0x1000007ffc50e5e4ull, 0x0002bf14},
    {0x1000007ffc5105f0ull, 0x00000060}, {0x1000007ffc50a5f0ull, 0x1000007f}, {0x1000007ffc5085f0ull, 0xfc50e520}, {0x1000007ffc50c5f0ull, 0x0004cf10},
    {0x1000007ffc5105f4ull, 0x00000060}, {0x1000007ffc50a5f4ull, 0x1000007f}, {0x1000007ffc5085f4ull, 0xfc50e52c}, {0x1000007ffc50c5f4ull, 0x00023f10},
    {0x1000007ffc5105f8ull, 0x00000060}, {0x1000007ffc50a5f8ull, 0x1000007f}, {0x1000007ffc5085f8ull, 0xfc50e538}, {0x1000007ffc50c5f8ull, 0x0002f811},
    {0x1000007ffc5105ecull, 0x00000060}, {0x1000007ffc50a5ecull, 0x1000007f}, {0x1000007ffc5085ecull, 0xfc50e5f0}, {0x1000007ffc50c5ecull, 0x0000bf14},
    {0x1000007ffc510600ull, 0x00000060}, {0x1000007ffc50a600ull, 0x1000007f}, {0x1000007ffc508600ull, 0xfc50e548}, {0x1000007ffc50c600ull, 0x0002c711},
    {0x1000007ffc510604ull, 0x00000060}, {0x1000007ffc50a604ull, 0x1000007f}, {0x1000007ffc508604ull, 0xfc50e558}, {0x1000007ffc50c604ull, 0x00023f11},
    {0x1000007ffc510608ull, 0x00000060}, {0x1000007ffc50a608ull, 0x1000007f}, {0x1000007ffc508608ull, 0xfc50e564}, {0x1000007ffc50c608ull, 0x0002f812},
    {0x1000007ffc5105fcull, 0x00000060}, {0x1000007ffc50a5fcull, 0x1000007f}, {0x1000007ffc5085fcull, 0xfc50e600}, {0x1000007ffc50c5fcull, 0x0000bf14},
    {0x1000007ffc510610ull, 0x00000060}, {0x1000007ffc50a610ull, 0x1000007f}, {0x1000007ffc508610ull, 0xfc50e574}, {0x1000007ffc50c610ull, 0x0002c712},
    {0x1000007ffc510614ull, 0x00000060}, {0x1000007ffc50a614ull, 0x1000007f}, {0x1000007ffc508614ull, 0xfc50e584}, {0x1000007ffc50c614ull, 0x00023f12},
    {0x1000007ffc510618ull, 0x00000060}, {0x1000007ffc50a618ull, 0x1000007f}, {0x1000007ffc508618ull, 0xfc50e590}, {0x1000007ffc50c618ull, 0x0002f813},
    {0x1000007ffc51060cull, 0x00000060}, {0x1000007ffc50a60cull, 0x1000007f}, {0x1000007ffc50860cull, 0xfc50e610}, {0x1000007ffc50c60cull, 0x0000bf14},
    {0x1000007ffc510620ull, 0x00000060}, {0x1000007ffc50a620ull, 0x1000007f}, {0x1000007ffc508620ull, 0xfc50e5a0}, {0x1000007ffc50c620ull, 0x0002c713},
    {0x1000007ffc510624ull, 0x00000060}, {0x1000007ffc50a624ull, 0x1000007f}, {0x1000007ffc508624ull, 0xfc50e5b0}, {0x1000007ffc50c624ull, 0x00023f13},
    {0x1000007ffc510628ull, 0x00000060}, {0x1000007ffc50a628ull, 0x1000007f}, {0x1000007ffc508628ull, 0xfc50e5bc}, {0x1000007ffc50c628ull, 0x0002f814},
    {0x1000007ffc51061cull, 0x00000060}, {0x1000007ffc50a61cull, 0x1000007f}, {0x1000007ffc50861cull, 0xfc50e620}, {0x1000007ffc50c61cull, 0x0000bf14},
    {0x1000007ffc510630ull, 0x00000020}, {0x1000007ffc50a630ull, 0x1000007f}, {0x1000007ffc508630ull, 0xfc50e5cc}, {0x1000007ffc50c630ull, 0x0002e714},
    {0x1000007ffc510634ull, 0x00000020}, {0x1000007ffc50a634ull, 0x1000007f}, {0x1000007ffc508634ull, 0xfc50e5d8}, {0x1000007ffc50c634ull, 0x001adf14},
    {0x1000007ffc51062cull, 0x00000020}, {0x1000007ffc50a62cull, 0x1000007f}, {0x1000007ffc50862cull, 0xfc50e630}, {0x1000007ffc50c62cull, 0x0000bf14},
    {0x1000007ffc701760ull, 0x01000000}, {0x1000007ffc706060ull, 0x00000001}, {0x1000007ffc710ea0ull, 0x00030060}, {0x1000007ffc70aea0ull, 0x1000007f},
    {0x1000007ffc708ea0ull, 0xfc701760}, {0x1000007ffc70cea0ull, 0x81000001}, {0x1000007ffc710ea4ull, 0x00000110}, {0x1000007ffc70aea4ull, 0x00000000},
    {0x1000007ffc708ea4ull, 0x00000006}, {0x1000007ffc70cea4ull, 0x00000001}, {0x1000007ffc710ea8ull, 0x00030000}, {0x1000007ffc70aea8ull, 0x1000007f},
    {0x1000007ffc708ea8ull, 0xfc706064}, {0x1000007ffc70cea8ull, 0x80000001}, {0x1000007ffc710eacull, 0x00000000}, {0x1000007ffc70aeacull, 0x1000007f},
    {0x1000007ffc708eacull, 0xfce88580}, {0x1000007ffc70ceacull, 0x0006ea0d}, {0x1000007ffc70eea0ull, 0x8001fe03}, {0x1000007ffc710eb0ull, 0x00030060},
    {0x1000007ffc70aeb0ull, 0x1000007f}, {0x1000007ffc708eb0ull, 0xfc701760}, {0x1000007ffc70ceb0ull, 0x81000001}, {0x1000007ffc710eb4ull, 0x00000110},
    {0x1000007ffc70aeb4ull, 0x00000000}, {0x1000007ffc708eb4ull, 0x00000006}, {0x1000007ffc70ceb4ull, 0x00000001}, {0x1000007ffc710eb8ull, 0x00030000},
    {0x1000007ffc70aeb8ull, 0x1000007f}, {0x1000007ffc708eb8ull, 0xfc706068}, {0x1000007ffc70ceb8ull, 0x80000001}, {0x1000007ffc710ebcull, 0x00000000},
    {0x1000007ffc70aebcull, 0x1000007f}, {0x1000007ffc708ebcull, 0xfce88580}, {0x1000007ffc70cebcull, 0x000eeb0d}, {0x1000007ffc70eeb0ull, 0x8001fd03},
    {0x1000007ffc710fc8ull, 0x00020040}, {0x1000007ffc70afc8ull, 0x1000007f}, {0x1000007ffc708fc8ull, 0xfc70400c}, {0x1000007ffc70cfc8ull, 0x8000ffff},
    {0x1000007ffc710fccull, 0x00020040}, {0x1000007ffc70afccull, 0x1000007f}, {0x1000007ffc708fccull, 0xfc70efc8}, {0x1000007ffc70cfccull, 0x0002f700},
    {0x1000007ffc710fd0ull, 0x00000010}, {0x1000007ffc70afd0ull, 0x00000000}, {0x1000007ffc708fd0ull, 0x00000007}, {0x1000007ffc70cfd0ull, 0x00000001},
    {0x1000007ffc70efc8ull, 0x0002f700}, {0x1000007ffc701780ull, 0x01000000}, {0x1000007ffc706070ull, 0x00000001}, {0x1000007ffc710ec0ull, 0x00030060},
    {0x1000007ffc70aec0ull, 0x1000007f}, {0x1000007ffc708ec0ull, 0xfc701780}, {0x1000007ffc70cec0ull, 0x81000001}, {0x1000007ffc710ec4ull, 0x00000110},
    {0x1000007ffc70aec4ull, 0x00000000}, {0x1000007ffc708ec4ull, 0x00000008}, {0x1000007ffc70cec4ull, 0x00000001}, {0x1000007ffc710ec8ull, 0x00030000},
    {0x1000007ffc70aec8ull, 0x1000007f}, {0x1000007ffc708ec8ull, 0xfc706074}, {0x1000007ffc70cec8ull, 0x80000001}, {0x1000007ffc710eccull, 0x00000000},
    {0x1000007ffc70aeccull, 0x1000007f}, {0x1000007ffc708eccull, 0xfce88580}, {0x1000007ffc70ceccull, 0x0006ec11}, {0x1000007ffc70eec0ull, 0x8001ef03},
    {0x1000007ffc710ed0ull, 0x00030060}, {0x1000007ffc70aed0ull, 0x1000007f}, {0x1000007ffc708ed0ull, 0xfc701780}, {0x1000007ffc70ced0ull, 0x81000001},
    {0x1000007ffc710ed4ull, 0x00000110}, {0x1000007ffc70aed4ull, 0x00000000}, {0x1000007ffc708ed4ull, 0x00000008}, {0x1000007ffc70ced4ull, 0x00000001},
    {0x1000007ffc710ed8ull, 0x00030000}, {0x1000007ffc70aed8ull, 0x1000007f}, {0x1000007ffc708ed8ull, 0xfc706078}, {0x1000007ffc70ced8ull, 0x80000001},
    {0x1000007ffc710edcull, 0x00000000}, {0x1000007ffc70aedcull, 0x1000007f}, {0x1000007ffc708edcull, 0xfce88580}, {0x1000007ffc70cedcull, 0x000eed11},
    {0x1000007ffc70eed0ull, 0x8001df03}, {0x1000007ffc710fd4ull, 0x00020040}, {0x1000007ffc70afd4ull, 0x1000007f}, {0x1000007ffc708fd4ull, 0xfc704010},
    {0x1000007ffc70cfd4ull, 0x8000ffff}, {0x1000007ffc710fd8ull, 0x00020040}, {0x1000007ffc70afd8ull, 0x1000007f}, {0x1000007ffc708fd8ull, 0xfc70efd4},
    {0x1000007ffc70cfd8ull, 0x0002ef00}, {0x1000007ffc710fdcull, 0x00000010}, {0x1000007ffc70afdcull, 0x00000000}, {0x1000007ffc708fdcull, 0x00000009},
    {0x1000007ffc70cfdcull, 0x00000001}, {0x1000007ffc70efd4ull, 0x0002ef00}, {0x1000007ffc7017a0ull, 0x01000000}, {0x1000007ffc706080ull, 0x00000001},
    {0x1000007ffc710ee0ull, 0x00030060}, {0x1000007ffc70aee0ull, 0x1000007f}, {0x1000007ffc708ee0ull, 0xfc7017a0}, {0x1000007ffc70cee0ull, 0x81000001},
    {0x1000007ffc710ee4ull, 0x00000110}, {0x1000007ffc70aee4ull, 0x00000000}, {0x1000007ffc708ee4ull, 0x0000000a}, {0x1000007ffc70cee4ull, 0x00000001},
    {0x1000007ffc710ee8ull, 0x00030000}, {0x1000007ffc70aee8ull, 0x1000007f}, {0x1000007ffc708ee8ull, 0xfc706084}, {0x1000007ffc70cee8ull, 0x80000001},
    {0x1000007ffc710eecull, 0x00000000}, {0x1000007ffc70aeecull, 0x1000007f}, {0x1000007ffc708eecull, 0xfce88580}, {0x1000007ffc70ceecull, 0x0006ee15},
    {0x1000007ffc70eee0ull, 0x8001fe04}, {0x1000007ffc710ef0ull, 0x00030060}, {0x1000007ffc70aef0ull, 0x1000007f}, {0x1000007ffc708ef0ull, 0xfc7017a0},
    {0x1000007ffc70cef0ull, 0x81000001}, {0x1000007ffc710ef4ull, 0x00000110}, {0x1000007ffc70aef4ull, 0x00000000}, {0x1000007ffc708ef4ull, 0x0000000a},
    {0x1000007ffc70cef4ull, 0x00000001}, {0x1000007ffc710ef8ull, 0x00030000}, {0x1000007ffc70aef8ull, 0x1000007f}, {0x1000007ffc708ef8ull, 0xfc706088},
    {0x1000007ffc70cef8ull, 0x80000001}, {0x1000007ffc710efcull, 0x00000000}, {0x1000007ffc70aefcull, 0x1000007f}, {0x1000007ffc708efcull, 0xfce88580},
    {0x1000007ffc70cefcull, 0x000eef15}, {0x1000007ffc70eef0ull, 0x8001fd04}, {0x1000007ffc710fe0ull, 0x00020040}, {0x1000007ffc70afe0ull, 0x1000007f},
    {0x1000007ffc708fe0ull, 0xfc704014}, {0x1000007ffc70cfe0ull, 0x8000ffff}, {0x1000007ffc710fe4ull, 0x00020040}, {0x1000007ffc70afe4ull, 0x1000007f},
    {0x1000007ffc708fe4ull, 0xfc70efe0}, {0x1000007ffc70cfe4ull, 0x0002df00}, {0x1000007ffc710fe8ull, 0x00000010}, {0x1000007ffc70afe8ull, 0x00000000},
    {0x1000007ffc708fe8ull, 0x0000000b}, {0x1000007ffc70cfe8ull, 0x00000001}, {0x1000007ffc70efe0ull, 0x0002df00}, {0x1000007ffc7017c0ull, 0x01000000},
    {0x1000007ffc706000ull, 0x00000001}, {0x1000007ffc710de0ull, 0x00030060}, {0x1000007ffc70ade0ull, 0x1000007f}, {0x1000007ffc708de0ull, 0xfc7017c0},
    {0x1000007ffc70cde0ull, 0x81000001}, {0x1000007ffc710de4ull, 0x00000110}, {0x1000007ffc70ade4ull, 0x00000000}, {0x1000007ffc708de4ull, 0x0000000c},
    {0x1000007ffc70cde4ull, 0x00000001}, {0x1000007ffc710de8ull, 0x00030000}, {0x1000007ffc70ade8ull, 0x1000007f}, {0x1000007ffc708de8ull, 0xfc706004},
    {0x1000007ffc70cde8ull, 0x80000001}, {0x1000007ffc710decull, 0x00000000}, {0x1000007ffc70adecull, 0x1000007f}, {0x1000007ffc708decull, 0xfce88580},
    {0x1000007ffc70cdecull, 0x0006de19}, {0x1000007ffc70ede0ull, 0x8001fe00}, {0x1000007ffc710df0ull, 0x00030060}, {0x1000007ffc70adf0ull, 0x1000007f},
    {0x1000007ffc708df0ull, 0xfc7017c0}, {0x1000007ffc70cdf0ull, 0x81000001}, {0x1000007ffc710df4ull, 0x00000110}, {0x1000007ffc70adf4ull, 0x00000000},
    {0x1000007ffc708df4ull, 0x0000000c}, {0x1000007ffc70cdf4ull, 0x00000001}, {0x1000007ffc710df8ull, 0x00030000}, {0x1000007ffc70adf8ull, 0x1000007f},
    {0x1000007ffc708df8ull, 0xfc706008}, {0x1000007ffc70cdf8ull, 0x80000001}, {0x1000007ffc710dfcull, 0x00000000}, {0x1000007ffc70adfcull, 0x1000007f},
    {0x1000007ffc708dfcull, 0xfce88580}, {0x1000007ffc70cdfcull, 0x000edf19}, {0x1000007ffc70edf0ull, 0x8001fd00}, {0x1000007ffc710fecull, 0x00020040},
    {0x1000007ffc70afecull, 0x1000007f}, {0x1000007ffc708fecull, 0xfc704018}, {0x1000007ffc70cfecull, 0x8000ffff}, {0x1000007ffc710ff0ull, 0x00020040},
    {0x1000007ffc70aff0ull, 0x1000007f}, {0x1000007ffc708ff0ull, 0xfc70efec}, {0x1000007ffc70cff0ull, 0x0002bf00}, {0x1000007ffc710ff4ull, 0x00000010},
    {0x1000007ffc70aff4ull, 0x00000000}, {0x1000007ffc708ff4ull, 0x0000000d}, {0x1000007ffc70cff4ull, 0x00000001}, {0x1000007ffc70efecull, 0x0002bf00},
    {0x1000007ffc7017e0ull, 0x01000000}, {0x1000007ffc706010ull, 0x00000001}, {0x1000007ffc710e00ull, 0x00030060}, {0x1000007ffc70ae00ull, 0x1000007f},
    {0x1000007ffc708e00ull, 0xfc7017e0}, {0x1000007ffc70ce00ull, 0x81000001}, {0x1000007ffc710e04ull, 0x00000110}, {0x1000007ffc70ae04ull, 0x00000000},
    {0x1000007ffc708e04ull, 0x0000000e}, {0x1000007ffc70ce04ull, 0x00000001}, {0x1000007ffc710e08ull, 0x00030000}, {0x1000007ffc70ae08ull, 0x1000007f},
    {0x1000007ffc708e08ull, 0xfc706014}, {0x1000007ffc70ce08ull, 0x80000001}, {0x1000007ffc710e0cull, 0x00000000}, {0x1000007ffc70ae0cull, 0x1000007f},
    {0x1000007ffc708e0cull, 0xfce88580}, {0x1000007ffc70ce0cull, 0x0006e01d}, {0x1000007ffc70ee00ull, 0x8001ef00}, {0x1000007ffc710e10ull, 0x00030060},
    {0x1000007ffc70ae10ull, 0x1000007f}, {0x1000007ffc708e10ull, 0xfc7017e0}, {0x1000007ffc70ce10ull, 0x81000001}, {0x1000007ffc710e14ull, 0x00000110},
    {0x1000007ffc70ae14ull, 0x00000000}, {0x1000007ffc708e14ull, 0x0000000e}, {0x1000007ffc70ce14ull, 0x00000001}, {0x1000007ffc710e18ull, 0x00030000},
    {0x1000007ffc70ae18ull, 0x1000007f}, {0x1000007ffc708e18ull, 0xfc706018}, {0x1000007ffc70ce18ull, 0x80000001}, {0x1000007ffc710e1cull, 0x00000000},
    {0x1000007ffc70ae1cull, 0x1000007f}, {0x1000007ffc708e1cull, 0xfce88580}, {0x1000007ffc70ce1cull, 0x000ee11d}, {0x1000007ffc70ee10ull, 0x8001df00},
    {0x1000007ffc710ff8ull, 0x00020040}, {0x1000007ffc70aff8ull, 0x1000007f}, {0x1000007ffc708ff8ull, 0xfc70401c}, {0x1000007ffc70cff8ull, 0x8000ffff},
    {0x1000007ffc710ffcull, 0x00020040}, {0x1000007ffc70affcull, 0x1000007f}, {0x1000007ffc708ffcull, 0xfc70eff8}, {0x1000007ffc70cffcull, 0x00027f00},
    {0x1000007ffc711000ull, 0x00000010}, {0x1000007ffc70b000ull, 0x00000000}, {0x1000007ffc709000ull, 0x0000000f}, {0x1000007ffc70d000ull, 0x00000001},
    {0x1000007ffc70eff8ull, 0x00027f00}, {0x1000007ffc701800ull, 0x01000000}, {0x1000007ffc706020ull, 0x00000001}, {0x1000007ffc710e20ull, 0x00030060},
    {0x1000007ffc70ae20ull, 0x1000007f}, {0x1000007ffc708e20ull, 0xfc701800}, {0x1000007ffc70ce20ull, 0x81000001}, {0x1000007ffc710e24ull, 0x00000110},
    {0x1000007ffc70ae24ull, 0x00000000}, {0x1000007ffc708e24ull, 0x00000010}, {0x1000007ffc70ce24ull, 0x00000001}, {0x1000007ffc710e28ull, 0x00030000},
    {0x1000007ffc70ae28ull, 0x1000007f}, {0x1000007ffc708e28ull, 0xfc706024}, {0x1000007ffc70ce28ull, 0x80000001}, {0x1000007ffc710e2cull, 0x00000000},
    {0x1000007ffc70ae2cull, 0x1000007f}, {0x1000007ffc708e2cull, 0xfce88580}, {0x1000007ffc70ce2cull, 0x0006e221}, {0x1000007ffc70ee20ull, 0x8001fe01},
    {0x1000007ffc710e30ull, 0x00030060}, {0x1000007ffc70ae30ull, 0x1000007f}, {0x1000007ffc708e30ull, 0xfc701800}, {0x1000007ffc70ce30ull, 0x81000001},
    {0x1000007ffc710e34ull, 0x00000110}, {0x1000007ffc70ae34ull, 0x00000000}, {0x1000007ffc708e34ull, 0x00000010}, {0x1000007ffc70ce34ull, 0x00000001},
    {0x1000007ffc710e38ull, 0x00030000}, {0x1000007ffc70ae38ull, 0x1000007f}, {0x1000007ffc708e38ull, 0xfc706028}, {0x1000007ffc70ce38ull, 0x80000001},
    {0x1000007ffc710e3cull, 0x00000000}, {0x1000007ffc70ae3cull, 0x1000007f}, {0x1000007ffc708e3cull, 0xfce88580}, {0x1000007ffc70ce3cull, 0x000ee321},
    {0x1000007ffc70ee30ull, 0x8001fd01}, {0x1000007ffc711004ull, 0x00020040}, {0x1000007ffc70b004ull, 0x1000007f}, {0x1000007ffc709004ull, 0xfc704020},
    {0x1000007ffc70d004ull, 0x8000ffff}, {0x1000007ffc711008ull, 0x00020040}, {0x1000007ffc70b008ull, 0x1000007f}, {0x1000007ffc709008ull, 0xfc70f004},
    {0x1000007ffc70d008ull, 0x0002fe01}, {0x1000007ffc71100cull, 0x00000010}, {0x1000007ffc70b00cull, 0x00000000}, {0x1000007ffc70900cull, 0x00000011},
    {0x1000007ffc70d00cull, 0x00000001}, {0x1000007ffc70f004ull, 0x0002fe01}, {0x1000007ffc701820ull, 0x01000000}, {0x1000007ffc706030ull, 0x00000001},
    {0x1000007ffc710e40ull, 0x00030060}, {0x1000007ffc70ae40ull, 0x1000007f}, {0x1000007ffc708e40ull, 0xfc701820}, {0x1000007ffc70ce40ull, 0x81000001},
    {0x1000007ffc710e44ull, 0x00000110}, {0x1000007ffc70ae44ull, 0x00000000}, {0x1000007ffc708e44ull, 0x00000012}, {0x1000007ffc70ce44ull, 0x00000001},
    {0x1000007ffc710e48ull, 0x00030000}, {0x1000007ffc70ae48ull, 0x1000007f}, {0x1000007ffc708e48ull, 0xfc706034}, {0x1000007ffc70ce48ull, 0x80000001},
    {0x1000007ffc710e4cull, 0x00000000}, {0x1000007ffc70ae4cull, 0x1000007f}, {0x1000007ffc708e4cull, 0xfce88580}, {0x1000007ffc70ce4cull, 0x0006e425},
    {0x1000007ffc70ee40ull, 0x8001ef01}, {0x1000007ffc710e50ull, 0x00030060}, {0x1000007ffc70ae50ull, 0x1000007f}, {0x1000007ffc708e50ull, 0xfc701820},
    {0x1000007ffc70ce50ull, 0x81000001}, {0x1000007ffc710e54ull, 0x00000110}, {0x1000007ffc70ae54ull, 0x00000000}, {0x1000007ffc708e54ull, 0x00000012},
    {0x1000007ffc70ce54ull, 0x00000001}, {0x1000007ffc710e58ull, 0x00030000}, {0x1000007ffc70ae58ull, 0x1000007f}, {0x1000007ffc708e58ull, 0xfc706038},
    {0x1000007ffc70ce58ull, 0x80000001}, {0x1000007ffc710e5cull, 0x00000000}, {0x1000007ffc70ae5cull, 0x1000007f}, {0x1000007ffc708e5cull, 0xfce88580},
    {0x1000007ffc70ce5cull, 0x000ee525}, {0x1000007ffc70ee50ull, 0x8001df01}, {0x1000007ffc711010ull, 0x00020040}, {0x1000007ffc70b010ull, 0x1000007f},
    {0x1000007ffc709010ull, 0xfc704024}, {0x1000007ffc70d010ull, 0x8000ffff}, {0x1000007ffc711014ull, 0x00020040}, {0x1000007ffc70b014ull, 0x1000007f},
    {0x1000007ffc709014ull, 0xfc70f010}, {0x1000007ffc70d014ull, 0x0002fd01}, {0x1000007ffc711018ull, 0x00000010}, {0x1000007ffc70b018ull, 0x00000000},
    {0x1000007ffc709018ull, 0x00000013}, {0x1000007ffc70d018ull, 0x00000001}, {0x1000007ffc70f010ull, 0x0002fd01}, {0x1000007ffc701840ull, 0x01000000},
    {0x1000007ffc706040ull, 0x00000001}, {0x1000007ffc710e60ull, 0x00030060}, {0x1000007ffc70ae60ull, 0x1000007f}, {0x1000007ffc708e60ull, 0xfc701840},
    {0x1000007ffc70ce60ull, 0x81000001}, {0x1000007ffc710e64ull, 0x00000110}, {0x1000007ffc70ae64ull, 0x00000000}, {0x1000007ffc708e64ull, 0x00000014},
    {0x1000007ffc70ce64ull, 0x00000001}, {0x1000007ffc710e68ull, 0x00030000}, {0x1000007ffc70ae68ull, 0x1000007f}, {0x1000007ffc708e68ull, 0xfc706044},
    {0x1000007ffc70ce68ull, 0x80000001}, {0x1000007ffc710e6cull, 0x00000000}, {0x1000007ffc70ae6cull, 0x1000007f}, {0x1000007ffc708e6cull, 0xfce88580},
    {0x1000007ffc70ce6cull, 0x0006e629}, {0x1000007ffc70ee60ull, 0x8001fe02}, {0x1000007ffc710e70ull, 0x00030060}, {0x1000007ffc70ae70ull, 0x1000007f},
    {0x1000007ffc708e70ull, 0xfc701840}, {0x1000007ffc70ce70ull, 0x81000001}, {0x1000007ffc710e74ull, 0x00000110}, {0x1000007ffc70ae74ull, 0x00000000},
    {0x1000007ffc708e74ull, 0x00000014}, {0x1000007ffc70ce74ull, 0x00000001}, {0x1000007ffc710e78ull, 0x00030000}, {0x1000007ffc70ae78ull, 0x1000007f},
    {0x1000007ffc708e78ull, 0xfc706048}, {0x1000007ffc70ce78ull, 0x80000001}, {0x1000007ffc710e7cull, 0x00000000}, {0x1000007ffc70ae7cull, 0x1000007f},
    {0x1000007ffc708e7cull, 0xfce88580}, {0x1000007ffc70ce7cull, 0x000ee729}, {0x1000007ffc70ee70ull, 0x8001fd02}, {0x1000007ffc71101cull, 0x00020040},
    {0x1000007ffc70b01cull, 0x1000007f}, {0x1000007ffc70901cull, 0xfc704028}, {0x1000007ffc70d01cull, 0x8000ffff}, {0x1000007ffc711020ull, 0x00020040},
    {0x1000007ffc70b020ull, 0x1000007f}, {0x1000007ffc709020ull, 0xfc70f01c}, {0x1000007ffc70d020ull, 0x0002fb01}, {0x1000007ffc711024ull, 0x00000010},
    {0x1000007ffc70b024ull, 0x00000000}, {0x1000007ffc709024ull, 0x00000015}, {0x1000007ffc70d024ull, 0x00000001}, {0x1000007ffc70f01cull, 0x0002fb01},
    {0x1000007ffc701860ull, 0x01000000}, {0x1000007ffc706050ull, 0x00000001}, {0x1000007ffc710e80ull, 0x00030060}, {0x1000007ffc70ae80ull, 0x1000007f},
    {0x1000007ffc708e80ull, 0xfc701860}, {0x1000007ffc70ce80ull, 0x81000001}, {0x1000007ffc710e84ull, 0x00000110}, {0x1000007ffc70ae84ull, 0x00000000},
    {0x1000007ffc708e84ull, 0x00000016}, {0x1000007ffc70ce84ull, 0x00000001}, {0x1000007ffc710e88ull, 0x00030000}, {0x1000007ffc70ae88ull, 0x1000007f},
    {0x1000007ffc708e88ull, 0xfc706054}, {0x1000007ffc70ce88ull, 0x80000001}, {0x1000007ffc710e8cull, 0x00000000}, {0x1000007ffc70ae8cull, 0x1000007f},
    {0x1000007ffc708e8cull, 0xfce88580}, {0x1000007ffc70ce8cull, 0x0006e82d}, {0x1000007ffc70ee80ull, 0x8001ef02}, {0x1000007ffc710e90ull, 0x00030060},
    {0x1000007ffc70ae90ull, 0x1000007f}, {0x1000007ffc708e90ull, 0xfc701860}, {0x1000007ffc70ce90ull, 0x81000001}, {0x1000007ffc710e94ull, 0x00000110},
    {0x1000007ffc70ae94ull, 0x00000000}, {0x1000007ffc708e94ull, 0x00000016}, {0x1000007ffc70ce94ull, 0x00000001}, {0x1000007ffc710e98ull, 0x00030000},
    {0x1000007ffc70ae98ull, 0x1000007f}, {0x1000007ffc708e98ull, 0xfc706058}, {0x1000007ffc70ce98ull, 0x80000001}, {0x1000007ffc710e9cull, 0x00000000},
    {0x1000007ffc70ae9cull, 0x1000007f}, {0x1000007ffc708e9cull, 0xfce88580}, {0x1000007ffc70ce9cull, 0x000ee92d}, {0x1000007ffc70ee90ull, 0x8001df02},
    {0x1000007ffc711028ull, 0x00020040}, {0x1000007ffc70b028ull, 0x1000007f}, {0x1000007ffc709028ull, 0xfc70402c}, {0x1000007ffc70d028ull, 0x8000ffff},
    {0x1000007ffc71102cull, 0x00020040}, {0x1000007ffc70b02cull, 0x1000007f}, {0x1000007ffc70902cull, 0xfc70f028}, {0x1000007ffc70d02cull, 0x0002f701},
    {0x1000007ffc711030ull, 0x00000010}, {0x1000007ffc70b030ull, 0x00000000}, {0x1000007ffc709030ull, 0x00000017}, {0x1000007ffc70d030ull, 0x00000001},
    {0x1000007ffc70f028ull, 0x0002f701}, {0x1000007ffc701880ull, 0x01000000}, {0x1000007ffc7060d0ull, 0x00000001}, {0x1000007ffc710f40ull, 0x00030060},
    {0x1000007ffc70af40ull, 0x1000007f}, {0x1000007ffc708f40ull, 0xfc701880}, {0x1000007ffc70cf40ull, 0x81000001}, {0x1000007ffc710f44ull, 0x00000110},
    {0x1000007ffc70af44ull, 0x00000000}, {0x1000007ffc708f44ull, 0x00000018}, {0x1000007ffc70cf44ull, 0x00000001}, {0x1000007ffc710f48ull, 0x00030000},
    {0x1000007ffc70af48ull, 0x1000007f}, {0x1000007ffc708f48ull, 0xfc7060d4}, {0x1000007ffc70cf48ull, 0x80000001}, {0x1000007ffc710f4cull, 0x00000000},
    {0x1000007ffc70af4cull, 0x1000007f}, {0x1000007ffc708f4cull, 0xfce88580}, {0x1000007ffc70cf4cull, 0x0006f431}, {0x1000007ffc70ef40ull, 0x8001ef06},
    {0x1000007ffc710f50ull, 0x00030060}, {0x1000007ffc70af50ull, 0x1000007f}, {0x1000007ffc708f50ull, 0xfc701880}, {0x1000007ffc70cf50ull, 0x81000001},
    {0x1000007ffc710f54ull, 0x00000110}, {0x1000007ffc70af54ull, 0x00000000}, {0x1000007ffc708f54ull, 0x00000018}, {0x1000007ffc70cf54ull, 0x00000001},
    {0x1000007ffc710f58ull, 0x00030000}, {0x1000007ffc70af58ull, 0x1000007f}, {0x1000007ffc708f58ull, 0xfc7060d8}, {0x1000007ffc70cf58ull, 0x80000001},
    {0x1000007ffc710f5cull, 0x00000000}, {0x1000007ffc70af5cull, 0x1000007f}, {0x1000007ffc708f5cull, 0xfce88580}, {0x1000007ffc70cf5cull, 0x000ef531},
    {0x1000007ffc70ef50ull, 0x8001df06}, {0x1000007ffc711034ull, 0x00020040}, {0x1000007ffc70b034ull, 0x1000007f}, {0x1000007ffc709034ull, 0xfc704030},
    {0x1000007ffc70d034ull, 0x8000ffff}, {0x1000007ffc711038ull, 0x00020040}, {0x1000007ffc70b038ull, 0x1000007f}, {0x1000007ffc709038ull, 0xfc70f034},
    {0x1000007ffc70d038ull, 0x0002ef01}, {0x1000007ffc71103cull, 0x00000010}, {0x1000007ffc70b03cull, 0x00000000}, {0x1000007ffc70903cull, 0x00000019},
    {0x1000007ffc70d03cull, 0x00000001}, {0x1000007ffc70f034ull, 0x0002ef01}, {0x1000007ffc7018a0ull, 0x01000000}, {0x1000007ffc7060e0ull, 0x00000001},
    {0x1000007ffc710f60ull, 0x00030060}, {0x1000007ffc70af60ull, 0x1000007f}, {0x1000007ffc708f60ull, 0xfc7018a0}, {0x1000007ffc70cf60ull, 0x81000001},
    {0x1000007ffc710f64ull, 0x00000110}, {0x1000007ffc70af64ull, 0x00000000}, {0x1000007ffc708f64ull, 0x0000001a}, {0x1000007ffc70cf64ull, 0x00000001},
    {0x1000007ffc710f68ull, 0x00030000}, {0x1000007ffc70af68ull, 0x1000007f}, {0x1000007ffc708f68ull, 0xfc7060e4}, {0x1000007ffc70cf68ull, 0x80000001},
    {0x1000007ffc710f6cull, 0x00000000}, {0x1000007ffc70af6cull, 0x1000007f}, {0x1000007ffc708f6cull, 0xfce88580}, {0x1000007ffc70cf6cull, 0x0006f635},
    {0x1000007ffc70ef60ull, 0x8001fe07}, {0x1000007ffc710f70ull, 0x00030060}, {0x1000007ffc70af70ull, 0x1000007f}, {0x1000007ffc708f70ull, 0xfc7018a0},
    {0x1000007ffc70cf70ull, 0x81000001}, {0x1000007ffc710f74ull, 0x00000110}, {0x1000007ffc70af74ull, 0x00000000}, {0x1000007ffc708f74ull, 0x0000001a},
    {0x1000007ffc70cf74ull, 0x00000001}, {0x1000007ffc710f78ull, 0x00030000}, {0x1000007ffc70af78ull, 0x1000007f}, {0x1000007ffc708f78ull, 0xfc7060e8},
    {0x1000007ffc70cf78ull, 0x80000001}, {0x1000007ffc710f7cull, 0x00000000}, {0x1000007ffc70af7cull, 0x1000007f}, {0x1000007ffc708f7cull, 0xfce88580},
    {0x1000007ffc70cf7cull, 0x000ef735}, {0x1000007ffc70ef70ull, 0x8001fd07}, {0x1000007ffc711040ull, 0x00020040}, {0x1000007ffc70b040ull, 0x1000007f},
    {0x1000007ffc709040ull, 0xfc704034}, {0x1000007ffc70d040ull, 0x8000ffff}, {0x1000007ffc711044ull, 0x00020040}, {0x1000007ffc70b044ull, 0x1000007f},
    {0x1000007ffc709044ull, 0xfc70f040}, {0x1000007ffc70d044ull, 0x0002df01}, {0x1000007ffc711048ull, 0x00000010}, {0x1000007ffc70b048ull, 0x00000000},
    {0x1000007ffc709048ull, 0x0000001b}, {0x1000007ffc70d048ull, 0x00000001}, {0x1000007ffc70f040ull, 0x0002df01}, {0x1000007ffc7018c0ull, 0x01000000},
    {0x1000007ffc7060f0ull, 0x00000001}, {0x1000007ffc710f80ull, 0x00030060}, {0x1000007ffc70af80ull, 0x1000007f}, {0x1000007ffc708f80ull, 0xfc7018c0},
    {0x1000007ffc70cf80ull, 0x81000001}, {0x1000007ffc710f84ull, 0x00000110}, {0x1000007ffc70af84ull, 0x00000000}, {0x1000007ffc708f84ull, 0x0000001c},
    {0x1000007ffc70cf84ull, 0x00000001}, {0x1000007ffc710f88ull, 0x00030000}, {0x1000007ffc70af88ull, 0x1000007f}, {0x1000007ffc708f88ull, 0xfc7060f4},
    {0x1000007ffc70cf88ull, 0x80000001}, {0x1000007ffc710f8cull, 0x00000000}, {0x1000007ffc70af8cull, 0x1000007f}, {0x1000007ffc708f8cull, 0xfce88580},
    {0x1000007ffc70cf8cull, 0x0006f839}, {0x1000007ffc70ef80ull, 0x8001ef07}, {0x1000007ffc710f90ull, 0x00030060}, {0x1000007ffc70af90ull, 0x1000007f},
    {0x1000007ffc708f90ull, 0xfc7018c0}, {0x1000007ffc70cf90ull, 0x81000001}, {0x1000007ffc710f94ull, 0x00000110}, {0x1000007ffc70af94ull, 0x00000000},
    {0x1000007ffc708f94ull, 0x0000001c}, {0x1000007ffc70cf94ull, 0x00000001}, {0x1000007ffc710f98ull, 0x00030000}, {0x1000007ffc70af98ull, 0x1000007f},
    {0x1000007ffc708f98ull, 0xfc7060f8}, {0x1000007ffc70cf98ull, 0x80000001}, {0x1000007ffc710f9cull, 0x00000000}, {0x1000007ffc70af9cull, 0x1000007f},
    {0x1000007ffc708f9cull, 0xfce88580}, {0x1000007ffc70cf9cull, 0x000ef939}, {0x1000007ffc70ef90ull, 0x8001df07}, {0x1000007ffc71104cull, 0x00020040},
    {0x1000007ffc70b04cull, 0x1000007f}, {0x1000007ffc70904cull, 0xfc704038}, {0x1000007ffc70d04cull, 0x8000ffff}, {0x1000007ffc711050ull, 0x00020040},
    {0x1000007ffc70b050ull, 0x1000007f}, {0x1000007ffc709050ull, 0xfc70f04c}, {0x1000007ffc70d050ull, 0x0002bf01}, {0x1000007ffc711054ull, 0x00000010},
    {0x1000007ffc70b054ull, 0x00000000}, {0x1000007ffc709054ull, 0x0000001d}, {0x1000007ffc70d054ull, 0x00000001}, {0x1000007ffc70f04cull, 0x0002bf01},
};

// captured the dcore3 mon-960 set: 14 MsgLong register writes (payload 7, 224 B)
static const sm_replay_pair k_sm_replay_7[] = {
    {0x1000007ffc7018e0ull, 0x01000000}, {0x1000007ffc710f00ull, 0x00030040}, {0x1000007ffc70af00ull, 0x1000007f}, {0x1000007ffc708f00ull, 0xfc7018e0},
    {0x1000007ffc70cf00ull, 0x81000001}, {0x1000007ffc710f04ull, 0x00000110}, {0x1000007ffc70af04ull, 0x00000000}, {0x1000007ffc708f04ull, 0x0000001e},
    {0x1000007ffc70cf04ull, 0x00000001}, {0x1000007ffc710f08ull, 0x00000000}, {0x1000007ffc70af08ull, 0x1000007f}, {0x1000007ffc708f08ull, 0xfcee8580},
    {0x1000007ffc70cf08ull, 0x0006f011}, {0x1000007ffc70ef00ull, 0x8001ef04},
};

// captured dcore2 monitors: 224 MsgLong register writes (payload 8, 3584 B)
static const sm_replay_pair k_sm_replay_8[] = {
    {0x1000007ffc500000ull, 0x01000000}, {0x1000007ffc5108e8ull, 0x00000040}, {0x1000007ffc50a8e8ull, 0x1000007f}, {0x1000007ffc5088e8ull, 0xfc5004f8},
    {0x1000007ffc50c8e8ull, 0x8000ffff}, {0x1000007ffc5108f0ull, 0x00000040}, {0x1000007ffc50a8f0ull, 0x1000007f}, {0x1000007ffc5088f0ull, 0xfc50e8e8},
    {0x1000007ffc50c8f0ull, 0x0002bf27}, {0x1000007ffc5108ecull, 0x00000050}, {0x1000007ffc50a8ecull, 0x00000000}, {0x1000007ffc5088ecull, 0x00000000},
    {0x1000007ffc50c8ecull, 0x00000001}, {0x1000007ffc50e8e8ull, 0x0002bf27}, {0x1000007ffc500000ull, 0x01000000}, {0x1000007ffc5108f4ull, 0x00000040},
    {0x1000007ffc50a8f4ull, 0x1000007f}, {0x1000007ffc5088f4ull, 0xfc5004fc}, {0x1000007ffc50c8f4ull, 0x8000ffff}, {0x1000007ffc5108fcull, 0x00000040},
    {0x1000007ffc50a8fcull, 0x1000007f}, {0x1000007ffc5088fcull, 0xfc50e8f4}, {0x1000007ffc50c8fcull, 0x00027f27}, {0x1000007ffc5108f8ull, 0x00000050},
    {0x1000007ffc50a8f8ull, 0x00000000}, {0x1000007ffc5088f8ull, 0x00000001}, {0x1000007ffc50c8f8ull, 0x00000001}, {0x1000007ffc50e8f4ull, 0x00027f27},
    {0x1000007ffc500000ull, 0x01000000}, {0x1000007ffc510900ull, 0x00000040}, {0x1000007ffc50a900ull, 0x1000007f}, {0x1000007ffc508900ull, 0xfc500500},
    {0x1000007ffc50c900ull, 0x8000ffff}, {0x1000007ffc510908ull, 0x00000040}, {0x1000007ffc50a908ull, 0x1000007f}, {0x1000007ffc508908ull, 0xfc50e900},
    {0x1000007ffc50c908ull, 0x0002fe28}, {0x1000007ffc510904ull, 0x00000050}, {0x1000007ffc50a904ull, 0x00000000}, {0x1000007ffc508904ull, 0x00000002},
    {0x1000007ffc50c904ull, 0x00000001}, {0x1000007ffc50e900ull, 0x0002fe28}, {0x1000007ffc500000ull, 0x01000000}, {0x1000007ffc51090cull, 0x00000040},
    {0x1000007ffc50a90cull, 0x1000007f}, {0x1000007ffc50890cull, 0xfc500504}, {0x1000007ffc50c90cull, 0x8000ffff}, {0x1000007ffc510914ull, 0x00000040},
    {0x1000007ffc50a914ull, 0x1000007f}, {0x1000007ffc508914ull, 0xfc50e90c}, {0x1000007ffc50c914ull, 0x0002fd28}, {0x1000007ffc510910ull, 0x00000050},
    {0x1000007ffc50a910ull, 0x00000000}, {0x1000007ffc508910ull, 0x00000003}, {0x1000007ffc50c910ull, 0x00000001}, {0x1000007ffc50e90cull, 0x0002fd28},
    {0x1000007ffc500000ull, 0x01000000}, {0x1000007ffc510918ull, 0x00000040}, {0x1000007ffc50a918ull, 0x1000007f}, {0x1000007ffc508918ull, 0xfc500508},
    {0x1000007ffc50c918ull, 0x8000ffff}, {0x1000007ffc510920ull, 0x00000040}, {0x1000007ffc50a920ull, 0x1000007f}, {0x1000007ffc508920ull, 0xfc50e918},
    {0x1000007ffc50c920ull, 0x0002fb28}, {0x1000007ffc51091cull, 0x00000050}, {0x1000007ffc50a91cull, 0x00000000}, {0x1000007ffc50891cull, 0x00000004},
    {0x1000007ffc50c91cull, 0x00000001}, {0x1000007ffc50e918ull, 0x0002fb28}, {0x1000007ffc500000ull, 0x01000000}, {0x1000007ffc510924ull, 0x00000040},
    {0x1000007ffc50a924ull, 0x1000007f}, {0x1000007ffc508924ull, 0xfc50050c}, {0x1000007ffc50c924ull, 0x8000ffff}, {0x1000007ffc51092cull, 0x00000040},
    {0x1000007ffc50a92cull, 0x1000007f}, {0x1000007ffc50892cull, 0xfc50e924}, {0x1000007ffc50c92cull, 0x0002f728}, {0x1000007ffc510928ull, 0x00000050},
    {0x1000007ffc50a928ull, 0x00000000}, {0x1000007ffc508928ull, 0x00000005}, {0x1000007ffc50c928ull, 0x00000001}, {0x1000007ffc50e924ull, 0x0002f728},
    {0x1000007ffc500000ull, 0x01000000}, {0x1000007ffc510930ull, 0x00000040}, {0x1000007ffc50a930ull, 0x1000007f}, {0x1000007ffc508930ull, 0xfc500510},
    {0x1000007ffc50c930ull, 0x8000ffff}, {0x1000007ffc510938ull, 0x00000040}, {0x1000007ffc50a938ull, 0x1000007f}, {0x1000007ffc508938ull, 0xfc50e930},
    {0x1000007ffc50c938ull, 0x0002ef28}, {0x1000007ffc510934ull, 0x00000050}, {0x1000007ffc50a934ull, 0x00000000}, {0x1000007ffc508934ull, 0x00000006},
    {0x1000007ffc50c934ull, 0x00000001}, {0x1000007ffc50e930ull, 0x0002ef28}, {0x1000007ffc500000ull, 0x01000000}, {0x1000007ffc51093cull, 0x00000040},
    {0x1000007ffc50a93cull, 0x1000007f}, {0x1000007ffc50893cull, 0xfc500514}, {0x1000007ffc50c93cull, 0x8000ffff}, {0x1000007ffc510944ull, 0x00000040},
    {0x1000007ffc50a944ull, 0x1000007f}, {0x1000007ffc508944ull, 0xfc50e93c}, {0x1000007ffc50c944ull, 0x0002df28}, {0x1000007ffc510940ull, 0x00000050},
    {0x1000007ffc50a940ull, 0x00000000}, {0x1000007ffc508940ull, 0x00000007}, {0x1000007ffc50c940ull, 0x00000001}, {0x1000007ffc50e93cull, 0x0002df28},
    {0x1000007ffc500000ull, 0x01000000}, {0x1000007ffc510948ull, 0x00000040}, {0x1000007ffc50a948ull, 0x1000007f}, {0x1000007ffc508948ull, 0xfc500518},
    {0x1000007ffc50c948ull, 0x8000ffff}, {0x1000007ffc510950ull, 0x00000040}, {0x1000007ffc50a950ull, 0x1000007f}, {0x1000007ffc508950ull, 0xfc50e948},
    {0x1000007ffc50c950ull, 0x0002bf28}, {0x1000007ffc51094cull, 0x00000050}, {0x1000007ffc50a94cull, 0x00000000}, {0x1000007ffc50894cull, 0x00000008},
    {0x1000007ffc50c94cull, 0x00000001}, {0x1000007ffc50e948ull, 0x0002bf28}, {0x1000007ffc500000ull, 0x01000000}, {0x1000007ffc510954ull, 0x00000040},
    {0x1000007ffc50a954ull, 0x1000007f}, {0x1000007ffc508954ull, 0xfc50051c}, {0x1000007ffc50c954ull, 0x8000ffff}, {0x1000007ffc51095cull, 0x00000040},
    {0x1000007ffc50a95cull, 0x1000007f}, {0x1000007ffc50895cull, 0xfc50e954}, {0x1000007ffc50c95cull, 0x00027f28}, {0x1000007ffc510958ull, 0x00000050},
    {0x1000007ffc50a958ull, 0x00000000}, {0x1000007ffc508958ull, 0x00000009}, {0x1000007ffc50c958ull, 0x00000001}, {0x1000007ffc50e954ull, 0x00027f28},
    {0x1000007ffc500000ull, 0x01000000}, {0x1000007ffc510960ull, 0x00000040}, {0x1000007ffc50a960ull, 0x1000007f}, {0x1000007ffc508960ull, 0xfc500520},
    {0x1000007ffc50c960ull, 0x8000ffff}, {0x1000007ffc510968ull, 0x00000040}, {0x1000007ffc50a968ull, 0x1000007f}, {0x1000007ffc508968ull, 0xfc50e960},
    {0x1000007ffc50c968ull, 0x0002fe29}, {0x1000007ffc510964ull, 0x00000050}, {0x1000007ffc50a964ull, 0x00000000}, {0x1000007ffc508964ull, 0x0000000a},
    {0x1000007ffc50c964ull, 0x00000001}, {0x1000007ffc50e960ull, 0x0002fe29}, {0x1000007ffc500000ull, 0x01000000}, {0x1000007ffc51096cull, 0x00000040},
    {0x1000007ffc50a96cull, 0x1000007f}, {0x1000007ffc50896cull, 0xfc500524}, {0x1000007ffc50c96cull, 0x8000ffff}, {0x1000007ffc510974ull, 0x00000040},
    {0x1000007ffc50a974ull, 0x1000007f}, {0x1000007ffc508974ull, 0xfc50e96c}, {0x1000007ffc50c974ull, 0x0002fd29}, {0x1000007ffc510970ull, 0x00000050},
    {0x1000007ffc50a970ull, 0x00000000}, {0x1000007ffc508970ull, 0x0000000b}, {0x1000007ffc50c970ull, 0x00000001}, {0x1000007ffc50e96cull, 0x0002fd29},
    {0x1000007ffc500000ull, 0x01000000}, {0x1000007ffc510978ull, 0x00000040}, {0x1000007ffc50a978ull, 0x1000007f}, {0x1000007ffc508978ull, 0xfc500528},
    {0x1000007ffc50c978ull, 0x8000ffff}, {0x1000007ffc510980ull, 0x00000040}, {0x1000007ffc50a980ull, 0x1000007f}, {0x1000007ffc508980ull, 0xfc50e978},
    {0x1000007ffc50c980ull, 0x0002fb29}, {0x1000007ffc51097cull, 0x00000050}, {0x1000007ffc50a97cull, 0x00000000}, {0x1000007ffc50897cull, 0x0000000c},
    {0x1000007ffc50c97cull, 0x00000001}, {0x1000007ffc50e978ull, 0x0002fb29}, {0x1000007ffc500000ull, 0x01000000}, {0x1000007ffc510984ull, 0x00000040},
    {0x1000007ffc50a984ull, 0x1000007f}, {0x1000007ffc508984ull, 0xfc50052c}, {0x1000007ffc50c984ull, 0x8000ffff}, {0x1000007ffc51098cull, 0x00000040},
    {0x1000007ffc50a98cull, 0x1000007f}, {0x1000007ffc50898cull, 0xfc50e984}, {0x1000007ffc50c98cull, 0x0002f729}, {0x1000007ffc510988ull, 0x00000050},
    {0x1000007ffc50a988ull, 0x00000000}, {0x1000007ffc508988ull, 0x0000000d}, {0x1000007ffc50c988ull, 0x00000001}, {0x1000007ffc50e984ull, 0x0002f729},
    {0x1000007ffc500000ull, 0x01000000}, {0x1000007ffc510990ull, 0x00000040}, {0x1000007ffc50a990ull, 0x1000007f}, {0x1000007ffc508990ull, 0xfc500530},
    {0x1000007ffc50c990ull, 0x8000ffff}, {0x1000007ffc510998ull, 0x00000040}, {0x1000007ffc50a998ull, 0x1000007f}, {0x1000007ffc508998ull, 0xfc50e990},
    {0x1000007ffc50c998ull, 0x0002ef29}, {0x1000007ffc510994ull, 0x00000050}, {0x1000007ffc50a994ull, 0x00000000}, {0x1000007ffc508994ull, 0x0000000e},
    {0x1000007ffc50c994ull, 0x00000001}, {0x1000007ffc50e990ull, 0x0002ef29}, {0x1000007ffc500000ull, 0x01000000}, {0x1000007ffc51099cull, 0x00000040},
    {0x1000007ffc50a99cull, 0x1000007f}, {0x1000007ffc50899cull, 0xfc500534}, {0x1000007ffc50c99cull, 0x8000ffff}, {0x1000007ffc5109a4ull, 0x00000040},
    {0x1000007ffc50a9a4ull, 0x1000007f}, {0x1000007ffc5089a4ull, 0xfc50e99c}, {0x1000007ffc50c9a4ull, 0x0002df29}, {0x1000007ffc5109a0ull, 0x00000050},
    {0x1000007ffc50a9a0ull, 0x00000000}, {0x1000007ffc5089a0ull, 0x0000000f}, {0x1000007ffc50c9a0ull, 0x00000001}, {0x1000007ffc50e99cull, 0x0002df29},
};

static const sm_replay_program k_sm_replay[] = {
    { 56, k_sm_replay_5, 944 },
    { 60, k_sm_replay_6, 1644 },
    { 72, k_sm_replay_7, 14 },
    { 96, k_sm_replay_8, 224 },
};

const sm_replay_program * scal_sm_replay(uint32_t * n) {
    if (n != nullptr) {
        *n = (uint32_t) (sizeof(k_sm_replay) / sizeof(k_sm_replay[0]));
    }
    return k_sm_replay;
}

std::vector<uint8_t> build_sm_replay_program(const sm_replay_program & p) {
    std::vector<uint8_t> out;
    out.reserve(p.count * 16);
    cb::builder b;
    for (uint32_t i = 0; i < p.count; i++) {
        b.msg_long(p.pairs[i].addr, p.pairs[i].value, cb::barrier::none);
    }
    return b.bytes();
}

// replay a captured scheduler core-config program, substituting only the
// values that are ours: the HBM pool (hbm0 + every unconfigured memory
// extension), the PCI aperture, arc_num, and SP0/SP1/SP2. Everything else -
// above all the DUP_ENG tail that enables the LBW fork - stays scal's.
bringup_program build_scheduler_program_replay(const uint8_t * bytes, uint32_t size,
                                               const core_config & c) {
    bringup_program out = {};
    if (bytes == nullptr || size == 0 || size > sizeof(out.bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: scheduler replay size %u B\n", size);
        return out;
    }
    memcpy(out.bytes, bytes, size);

    const uint64_t ext = c.ext_base_va != 0 ? c.ext_base_va : c.hbm_base_va;
    const uint64_t pci = c.pci_region_va;
    uint32_t       off = 0;
    while (off + 8 <= size) {
        uint32_t d0 = 0, d1 = 0;
        memcpy(&d0, out.bytes + off, 4);
        memcpy(&d1, out.bytes + off + 4, 4);
        const uint8_t op  = (uint8_t) ((d1 >> 24) & 0x1F);
        uint32_t      len = 0;
        switch (op) {
            case 0x1: len = 8; break;    // WReg32
            case 0x3: len = 16; break;   // MsgLong
            case 0x4: len = 8; break;    // MsgShort
            case 0x8: len = 8; break;    // Fence
            case 0xD: len = 8; break;    // Wait
            case 0x2:                    // WRegBulk
            case 0x10: len = 8 + 8 * (d0 & 0xFFFF); break;
            default: len = 0; break;
        }
        if (len == 0 || off + len > size) {
            GGML_LOG_ERROR("ggml-gaudi: scheduler replay desync at %u\n", off);
            out.size = 0;
            return out;
        }
        if (op == 0x4 && ((d1 >> 22) & 0x3) == AUX_MSG_BASE_INDEX) {
            const uint16_t reg = (uint16_t) (d1 & 0xFFFF);
            uint32_t       v   = d0;
            switch (reg) {
                case AUX_REG_HBM0_MSB: v = (uint32_t) (c.hbm_base_va >> 32); break;
                case AUX_REG_HBM0_LSB:
                    v = (uint32_t) ((c.hbm_base_va & 0xFFFFFFFFull) >> 28);
                    break;
                case AUX_REG_HBM0_OFFSET: v = c.hbm_offset; break;
                case AUX_REG_SRAM_MSB:
                case AUX_REG_GP_MSB(0):
                case AUX_REG_HBM1_MSB:
                case AUX_REG_HBM2_MSB:
                case AUX_REG_HBM3_MSB:
                case AUX_REG_GP_MSB(1):
                case AUX_REG_GP_MSB(2):
                case AUX_REG_GP_MSB(3):
                case AUX_REG_GP_MSB(4):
                case AUX_REG_GP_MSB(5): v = (uint32_t) (ext >> 32); break;
                case AUX_REG_SRAM_LSB:
                case AUX_REG_GP_LSB(0):
                case AUX_REG_HBM1_LSB:
                case AUX_REG_HBM2_LSB:
                case AUX_REG_HBM3_LSB:
                case AUX_REG_GP_LSB(1):
                case AUX_REG_GP_LSB(2):
                case AUX_REG_GP_LSB(3):
                case AUX_REG_GP_LSB(4):
                case AUX_REG_GP_LSB(5): v = (uint32_t) ((ext & 0xFFFFFFFFull) >> 28); break;
                case AUX_REG_HBM1_OFFSET:
                case AUX_REG_HBM2_OFFSET:
                case AUX_REG_HBM3_OFFSET: v = 0; break;
                case AUX_REG_PCIE_MSB: v = (uint32_t) (pci >> 32); break;
                case AUX_REG_PCIE_LSB: v = (uint32_t) ((pci & 0xFFFFFFFFull) >> 28); break;
                case AUX_REG_ARC_NUM: v = c.core_id; break;
                case AUX_REG_SCRATCHPAD + 0: v = scal_init_fence_sp_value(c); break;
                case AUX_REG_SCRATCHPAD + 4: v = c.config_addr; break;
                case AUX_REG_SCRATCHPAD + 8: v = c.config_size; break;
                default: break;
            }
            memcpy(out.bytes + off, &v, 4);
        }
        off += len;
    }
    out.size = size;
    return out;
}

const std::vector<uint8_t> & scal_scheduler_program(uint32_t sched_arc) {
    static const std::vector<uint8_t> empty;
    static const std::vector<uint8_t> arc0(reinterpret_cast<const uint8_t *>(k_sched_arc0_program),
                                           reinterpret_cast<const uint8_t *>(k_sched_arc0_program) +
                                               k_sched_arc0_program_bytes);
    return sched_arc == 0 ? arc0 : empty;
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

// scal's own scheduler_config for arc 0 (compute_media), same capture:
// 15 csgs / 16 so-sets on dcore3 (the compute completion groups the engine
// configs name) and the 24-TPC engine group - the scheduler the engine
// path depends on.
static const uint32_t k_scheduler_config_ref_arc0[sizeof(fwcfg::scheduler_config) / 4] = {
    0x0000001a, 0x00006400, 0x00000080, 0x00000000, 0x00000004, 0x00000002, 0x00000000, 0x00000001,
    0x00000002, 0x00000000, 0xfc704000, 0x00006480, 0x00000080, 0x00000000, 0x00000004, 0x00000002,
    0x00000000, 0x00000001, 0x00000002, 0x00000000, 0xfc704004, 0x00006500, 0x00000080, 0x00000000,
    0x00000004, 0x00000002, 0x00000000, 0x00000001, 0x00000002, 0x00000000, 0xfc704008, 0x00007818,
    0x00000004, 0x00000000, 0x00000004, 0x00000002, 0x00000000, 0x00000001, 0x00000002, 0x00000000,
    0xfc70400c, 0x0000781c, 0x00000004, 0x00000000, 0x00000004, 0x00000002, 0x00000000, 0x00000001,
    0x00000002, 0x00000000, 0xfc704010, 0x00007820, 0x00000004, 0x00000000, 0x00000004, 0x00000002,
    0x00000000, 0x00000001, 0x00000002, 0x00000000, 0xfc704014, 0x00007800, 0x00000004, 0x00000000,
    0x00000004, 0x00000002, 0x00000000, 0x00000001, 0x00000002, 0x00000000, 0xfc704018, 0x00007804,
    0x00000004, 0x00000000, 0x00000004, 0x00000002, 0x00000000, 0x00000001, 0x00000002, 0x00000000,
    0xfc70401c, 0x00007808, 0x00000004, 0x00000000, 0x00000004, 0x00000002, 0x00000000, 0x00000001,
    0x00000002, 0x00000000, 0xfc704020, 0x0000780c, 0x00000004, 0x00000000, 0x00000004, 0x00000002,
    0x00000000, 0x00000001, 0x00000002, 0x00000000, 0xfc704024, 0x00007810, 0x00000004, 0x00000000,
    0x00000004, 0x00000002, 0x00000000, 0x00000001, 0x00000002, 0x00000000, 0xfc704028, 0x00007814,
    0x00000004, 0x00000000, 0x00000004, 0x00000002, 0x00000000, 0x00000001, 0x00000002, 0x00000000,
    0xfc70402c, 0x00007834, 0x00000004, 0x00000000, 0x00000004, 0x00000002, 0x00000000, 0x00000001,
    0x00000002, 0x00000000, 0xfc704030, 0x00007838, 0x00000004, 0x00000000, 0x00000004, 0x00000002,
    0x00000000, 0x00000001, 0x00000002, 0x00000000, 0xfc704034, 0x0000783c, 0x00000004, 0x00000000,
    0x00000004, 0x00000002, 0x00000000, 0x00000001, 0x00000002, 0x00000000, 0xfc704038, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000010, 0x00006800, 0x00001800, 0x00006880, 0x00001801, 0x00006900, 0x00001802,
    0x00006980, 0x00001803, 0x00006a00, 0x00001804, 0x00006a80, 0x00001805, 0x00006b00, 0x00001806,
    0x00006b80, 0x00001807, 0x00006c00, 0x00001808, 0x00006c80, 0x00001809, 0x00006d00, 0x0000180a,
    0x00006d80, 0x0000180b, 0x00006e00, 0x0000180c, 0x00006e80, 0x0000180d, 0x00006f00, 0x0000180e,
    0x00006f80, 0x0000180f, 0x00000002, 0x00000000, 0x00000000, 0xf4a0923c, 0x00000000, 0x00000000,
    0x00000000, 0x00000018, 0x00000000, 0x00000000, 0xf4a09238, 0x00000000, 0x00000000, 0x00000000,
    0x00000005, 0x00000000, 0x00000000, 0xf4a09240, 0x00000000, 0x00000000, 0x00000000, 0x00000002,
    0x00000000, 0x00000000, 0xf4a09248, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000,
    0x00000000, 0xf4a092ac, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x00000000,
    0xf4a09244, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x00000000, 0xf4a09254,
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
static_assert(sizeof(k_scheduler_config_ref_arc0) == sizeof(fwcfg::scheduler_config),
              "captured arc-0 scheduler config must be one struct");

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

bool fill_scheduler_config_ref(uint8_t * dst, uint32_t size, uint32_t sched_arc) {
    // arc 0 = compute_media (the master, whose completion groups the engine
    // configs name); every other arc falls back to arc 1's blob
    const uint32_t * src = sched_arc == 0 ? k_scheduler_config_ref_arc0 : k_scheduler_config_ref;
    if (dst == nullptr || size < sizeof(fwcfg::scheduler_config)) {
        return false;
    }
    memset(dst, 0, size);
    memcpy(dst, src, sizeof(fwcfg::scheduler_config));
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

bringup_program build_scheduler_program(const core_config & c, bool captured_tail) {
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
    if (captured_tail) {
        for (const msg_long_pair & w : k_sched_cluster_head) {
            b.msg_long(w.addr, w.value, cb::barrier::none);
        }
    }
    b.raw_bytes(core.bytes, core.size);
    if (captured_tail) {
        for (const msg_short_pair & w : k_sched_dup_tail) {
            b.msg_short_raw(AUX_MSG_BASE_INDEX, w.offset, w.value, cb::barrier::none);
        }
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
