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
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

// gaudi-completion.cpp — pure-HW completion DB for the sched-ARC transport
// (see gaudi-completion.h). Register addresses are vendored in
// vendor/asic_reg/gaudi2/dcore0_sync_mngr_regs.h; packet shapes come from the
// pin's gaudi2_add_cq_config_pkt / gaudi2_add_monitor / add_write_to_sob_pkt
// (MIT), cross-referenced in docs/h3-oracle-notes.md §11.

#include "gaudi-completion.h"

#include "gaudi-cb.h"
#include "gaudi-scal-stream.h"
#include "ggml-impl.h"

#include "vendor/asic_reg/gaudi2/dcore0_sync_mngr_regs.h"

#include <chrono>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#ifndef _WIN32
#    include <sys/mman.h>
#endif

namespace ggml::gaudi {

completion_db::~completion_db() {
    if (cq_host_ != nullptr) {
#ifndef _WIN32
        if (!gaudi_hlthunk_is_stub()) {
            munmap(cq_host_, cq_size_);
        }
#endif
        cq_host_ = nullptr;
    }
    if (cq_handle_ != 0 && fd_ >= 0) {
        hlthunk_destroy_command_buffer(fd_, cq_handle_);
        cq_handle_ = 0;
    }
    fd_ = -1;
}

bool completion_db::init_cq_buffer(int fd) {
    cq_size_ = 8;  // one 64-bit counter

    if (hlthunk_request_mapped_command_buffer(fd, (uint32_t) cq_size_, &cq_handle_) != 0) {
        return false;
    }

    // host view: the real driver maps the CB handle through the fd; under the
    // CI stub the handle already is the host pointer (identity VA space)
    if (gaudi_hlthunk_is_stub()) {
        cq_host_ = (void *) (uintptr_t) cq_handle_;
    } else {
#ifndef _WIN32
        cq_host_ = mmap(nullptr, cq_size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) cq_handle_);
        if (cq_host_ == MAP_FAILED) {
            cq_host_ = nullptr;
            hlthunk_destroy_command_buffer(fd, cq_handle_);
            cq_handle_ = 0;
            return false;
        }
#else
        return false;
#endif
    }

    if (hlthunk_get_mapped_cb_device_va_by_handle(fd, cq_handle_, &cq_dev_va_) != 0) {
        return false;
    }
    memset(cq_host_, 0, cq_size_);
    return true;
}

// MSG_LONG CQ-config writes (gaudi2_add_cq_config_pkt shape): base/size/doorbell
static void emit_cq_config(cb::builder & b, uint32_t cq_id, uint64_t cq_dev_va, uint32_t cq_size_log2,
                           uint32_t intid, bool counter_mode) {
    const uint32_t off = cq_id * 4;
    b.msg_long(GAUDI2_CFG_BASE + mmDCORE0_SYNC_MNGR_GLBL_CQ_BASE_ADDR_L_0 + off,
               (uint32_t) (cq_dev_va & 0xFFFFFFFFull), cb::barrier::eng_msg);
    b.msg_long(GAUDI2_CFG_BASE + mmDCORE0_SYNC_MNGR_GLBL_CQ_BASE_ADDR_H_0 + off,
               (uint32_t) (cq_dev_va >> 32), cb::barrier::eng_msg);
    b.msg_long(GAUDI2_CFG_BASE + mmDCORE0_SYNC_MNGR_GLBL_CQ_SIZE_LOG2_0 + off, cq_size_log2, cb::barrier::eng_msg);
    // completion notification: the SM pokes the virtual-MSIX doorbell with the
    // interrupt id — what wakes hlthunk_wait_for_interrupt
    b.msg_long(GAUDI2_CFG_BASE + mmDCORE0_SYNC_MNGR_GLBL_LBW_ADDR_L_0 + off,
               (uint32_t) (GAUDI2_RESERVED_VA_FOR_VIRTUAL_MSIX_DOORBELL_START & 0xFFFFFFFFull), cb::barrier::eng_msg);
    b.msg_long(GAUDI2_CFG_BASE + mmDCORE0_SYNC_MNGR_GLBL_LBW_ADDR_H_0 + off,
               (uint32_t) (GAUDI2_RESERVED_VA_FOR_VIRTUAL_MSIX_DOORBELL_START >> 32), cb::barrier::eng_msg);
    b.msg_long(GAUDI2_CFG_BASE + mmDCORE0_SYNC_MNGR_GLBL_LBW_DATA_0 + off, intid, cb::barrier::eng_msg);
    b.msg_long(GAUDI2_CFG_BASE + mmDCORE0_SYNC_MNGR_GLBL_CQ_INC_MODE_0 + off, counter_mode ? 1 : 0,
               cb::barrier::eng_msg);
}

// arm = msg_short at MON_ARM + mon_id*4; the watched SOB is selected by
// group id (sob_id/8) + a one-hot-clear mask (arm_monitor pkt in the pin)
static void arm_monitor(cb::builder & b, uint32_t mon_id, uint32_t sob_id, uint16_t sob_val) {
    b.msg_short_monitor_arm((uint16_t) (mmDCORE0_SYNC_MNGR_OBJS_MON_ARM_0 + mon_id * 4 -
                                        mmDCORE0_SYNC_MNGR_OBJS_MON_PAY_ADDRL_0),
                            (uint8_t) (sob_id / 8), (uint8_t) ~(1u << (sob_id & 7)), sob_val, cb::barrier::msg);
}

// monitor setup (gaudi2_add_monitor shape, short mode): config word, payload
// address (= the CQ id when cq-targeted), payload value, then the arm
static void emit_monitor(cb::builder & b, uint32_t mon_id, uint32_t cq_id, uint32_t sob_id, uint16_t sob_val,
                         uint32_t payload) {
    const uint32_t mon4 = mon_id * 4;

    b.msg_short_mon_config((uint16_t) (mmDCORE0_SYNC_MNGR_OBJS_MON_CONFIG_0 + mon4 -
                                       mmDCORE0_SYNC_MNGR_OBJS_MON_PAY_ADDRL_0),
                           /*wr_num*/ 0, /*msb_sid*/ 0, /*long_sob*/ false, /*cq_enable*/ true,
                           /*lbw_enable*/ true, cb::barrier::none);
    b.msg_short_raw(/*base*/ 0, (uint16_t) (mmDCORE0_SYNC_MNGR_OBJS_MON_PAY_ADDRL_0 + mon4 -
                                            mmDCORE0_SYNC_MNGR_OBJS_MON_PAY_ADDRL_0),
                    cq_id, cb::barrier::none);  // cq_enable: address = CQ id
    b.msg_short_raw(0, (uint16_t) (mmDCORE0_SYNC_MNGR_OBJS_MON_PAY_ADDRH_0 + mon4 -
                                   mmDCORE0_SYNC_MNGR_OBJS_MON_PAY_ADDRL_0),
                    0, cb::barrier::none);
    b.msg_short_raw(0, (uint16_t) (mmDCORE0_SYNC_MNGR_OBJS_MON_PAY_DATA_0 + mon4 -
                                   mmDCORE0_SYNC_MNGR_OBJS_MON_PAY_ADDRL_0),
                    payload, cb::barrier::none);
    arm_monitor(b, mon_id, sob_id, sob_val);
}

bool completion_db::ensure_init(int fd, const hlthunk_hw_ip_info & hw_ip, uint32_t init_qid) {
    if (fd_ == fd) {
        return true;  // already initialized for this fd
    }
    if (fd_ >= 0 || fd < 0) {
        return false;
    }

    hlthunk_sync_manager_info sm{};
    if (hlthunk_get_sync_manager_info(fd, /*dcore*/ 0, &sm) != 0) {
        GGML_LOG_ERROR("ggml-gaudi: completion: get_sync_manager_info failed\n");
        return false;
    }

    // the sync-manager pools are DEVICE-global: two sessions of ours (device
    // fd + launcher fd) must not reuse one SOB/monitor/CQ — the second init
    // would re-point the CQ and the first session's waits would never fire.
    // Hand out consecutive slots from the first-available ids instead.
    static std::mutex          slot_mu;
    static uint32_t            next_slot = 0;
    uint32_t                   slot;
    {
        std::lock_guard<std::mutex> lock(slot_mu);
        slot = next_slot++;
    }
    sob_   = sm.first_available_sync_object + slot;
    mon_   = sm.first_available_monitor + slot;
    cq_    = sm.first_available_cq + slot;
    intid_ = hw_ip.first_available_interrupt_id + slot;  // one doorbell each
    GGML_LOG_DEBUG("ggml-gaudi: completion: slot %u -> sob=%u mon=%u cq=%u intid=%u\n", slot, sob_, mon_, cq_, intid_);

    if (!init_cq_buffer(fd)) {
        GGML_LOG_ERROR("ggml-gaudi: completion: CQ buffer alloc/map failed\n");
        return false;
    }

    // init CB: configure the counter CQ, then prove the whole loop by firing
    // the monitor once ourselves (reset -> arm -> inc) — completion of THIS
    // CB is observed by polling the mapped CQ memory (bootstrap: no prior
    // wait path exists yet)
    cb::builder b;
    emit_cq_config(b, cq_, cq_dev_va_, /*log2(8)*/ 3, intid_, /*counter_mode*/ true);
    b.msg_short_sob((uint16_t) (sob_ * 4), 0, cb::sob_op::set, cb::barrier::none);  // known-zero
    emit_monitor(b, mon_, cq_, sob_, /*EQ*/ 1, /*payload*/ 1);
    b.msg_short_sob((uint16_t) (sob_ * 4), 1, cb::sob_op::inc, cb::barrier::eng_msg);
    b.align_to(64);

    // the init CB itself rides the envelope: map the stack bytes into the
    // device MMU for the dispatch, then drop the mapping
    std::vector<uint8_t> bytes = b.bytes();
    const uint64_t init_va = hlthunk_host_memory_map(fd, bytes.data(), /*hint*/ 0, bytes.size());
    if (init_va == 0) {
        GGML_LOG_ERROR("ggml-gaudi: completion: init CB map failed\n");
        return false;
    }
    // the init CB rides the selected transport (GAUDI_SUBMIT): the debug
    // envelope, or the scal ccb ring when the production FW serves it
    const bool dispatched = gaudi_dispatch_ecb(fd, init_va, (uint32_t) bytes.size(), init_qid);
    hlthunk_memory_unmap(fd, init_va);
    if (!dispatched) {
        GGML_LOG_ERROR("ggml-gaudi: completion: init CB dispatch failed\n");
        return false;
    }

    // bootstrap poll: counter must reach 1
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(5ull * 1000 * 1000);
    while (cq_counter() < 1) {
        if (std::chrono::steady_clock::now() >= deadline) {
            GGML_LOG_ERROR("ggml-gaudi: completion: init CB never completed (counter=%llu, sob=%u mon=%u cq=%u)\n",
                           (unsigned long long) cq_counter(), sob_, mon_, cq_);
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }

    fd_         = fd;
    init_count_ = cq_counter();  // includes the init CB's own monitor fire
    GGML_LOG_DEBUG("ggml-gaudi: completion DB ready (sob=%u mon=%u cq=%u intid=%u)\n", sob_, mon_, cq_, intid_);
    return true;
}

uint32_t completion_db::patch_group_tail(uint8_t * cb_host, size_t capacity, uint32_t payload_bytes,
                                         bool first_in_group, uint32_t group_chunks) {
    cb::builder b;
    if (first_in_group) {
        // reset (the previous group's monitor already fired — we waited),
        // then arm for `group_chunks` increments
        b.msg_short_sob((uint16_t) (sob_ * 4), 0, cb::sob_op::set, cb::barrier::none);
        arm_monitor(b, mon_, sob_, (uint16_t) group_chunks);
    }
    b.msg_short_sob((uint16_t) (sob_ * 4), 1, cb::sob_op::inc, cb::barrier::eng_msg);

    const auto & tail = b.bytes();
    if (payload_bytes + tail.size() > capacity) {
        return 0;
    }
    memcpy(cb_host + payload_bytes, tail.data(), tail.size());
    return (uint32_t) (payload_bytes + tail.size());
}

uint64_t completion_db::next_seq() {
    return ++submissions_;
}

uint64_t completion_db::cq_counter() const {
    return cq_host_ != nullptr ? *(volatile uint64_t *) cq_host_ : 0;
}

bool completion_db::wait(uint64_t seq, uint64_t timeout_us, uint32_t * status) {
    if (!ok() || seq == 0) {
        return false;
    }

    // the wait target includes the init CB's own fire(s): the counter never
    // resets on hardware, so submission N completes at init_count_ + N
    const uint64_t target = init_count_ + seq;

    // primary: interrupt wait on the counter CQ (the MSIX doorbell wakes it);
    // on any non-completed result fall through to the host-memory poll for
    // the remaining budget — the poll is also the stub's path
    uint32_t st = 0xFFFF;
    if (!gaudi_hlthunk_is_stub() &&
        hlthunk_wait_for_interrupt_by_handle(fd_, cq_handle_, /*offset*/ 0, target, intid_, timeout_us, &st) == 0 &&
        st == GAUDI_HL_WAIT_CS_STATUS_COMPLETED) {
        if (status != nullptr) {
            *status = st;
        }
        return true;
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(timeout_us);
    while (cq_counter() < target) {
        if (std::chrono::steady_clock::now() >= deadline) {
            if (status != nullptr) {
                *status = GAUDI_HL_WAIT_CS_STATUS_BUSY;
            }
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    if (status != nullptr) {
        *status = GAUDI_HL_WAIT_CS_STATUS_COMPLETED;
    }
    return true;
}

} // namespace ggml::gaudi
