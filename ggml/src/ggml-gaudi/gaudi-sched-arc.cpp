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

// gaudi-sched-arc.cpp — rung-1 v2 submission transport (see gaudi-sched-arc.h).

#include "gaudi-sched-arc.h"

#include "gaudi-hlthunk-session.h"  // h612: the per-fd session owns the debug state
#include "gaudi-session-knobs.h"    // h1466: GGML_GAUDI_ARC_DEBUG (read once)

#include "ggml-impl.h"

#include <mutex>

namespace ggml::gaudi {

// h612: the debug-mode state is a member of the long-standing per-fd session
// (hlthunk_session::debug()). hlthunk_debug's SET_MODE gate is per fd, so a
// per-fd count is the correct model — the old process-global map made one
// device-wide flag stand in for it and was freed by an exit handler that could
// run after its own static was destroyed.

sched_arc_debug::~sched_arc_debug() {
    // RAII backstop: the session destroys this after the scal ring, whose
    // teardown has already released its hold; anything left is cleared here.
    std::lock_guard<std::mutex> lock(mutex_);
    if (refs_ != 0 && fd_ >= 0) {
        hl_debug_args debug{};
        debug.op     = GAUDI_HL_DEBUG_OP_SET_MODE;
        debug.enable = 0;
        hlthunk_debug(fd_, &debug);
    }
}

bool sched_arc_debug::enter(int fd) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (refs_ == 0) {
        hl_debug_args debug{};
        debug.op     = GAUDI_HL_DEBUG_OP_SET_MODE;
        debug.enable = 1;
        if (hlthunk_debug(fd, &debug) != 0) {
            GGML_LOG_ERROR("ggml-gaudi: sched-arc: SET_MODE enter failed (errno-ish rc)\n");
            return false;
        }
        fd_ = fd;
        GGML_LOG_DEBUG("ggml-gaudi: sched-arc: device in debug mode\n");
    }
    refs_++;
    return true;
}

void sched_arc_debug::release(int fd) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (refs_ == 0 || fd_ != fd) {
        return;
    }
    if (--refs_ != 0) {
        return;
    }
    hl_debug_args debug{};
    debug.op     = GAUDI_HL_DEBUG_OP_SET_MODE;
    debug.enable = 0;
    hlthunk_debug(fd_, &debug);  // best-effort; a failure leaves the mode on
    fd_ = -1;
}

bool sched_arc_debug::active() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return refs_ != 0;
}

bool gaudi_sched_arc_debug_mode_enter(int fd) {
    return gaudi_session_for_fd(fd).debug().enter(fd);
}

void gaudi_sched_arc_debug_mode_release(int fd) {
    if (hlthunk_session * s = gaudi_session_peek(fd)) {
        s->debug().release(fd);
    }
}

bool gaudi_sched_arc_debug_mode_active(int fd) {
    hlthunk_session * s = gaudi_session_peek(fd);
    return s != nullptr && s->debug().active();
}

bool gaudi_sched_arc_dispatch_ecb(int fd, uint64_t cb_dev_va, uint32_t cb_size, uint32_t qid) {
    // h1466: the sched-arc envelope needs ARC debug mode (SET_MODE enable=1,
    // then SCHED_SUBMIT_BUF); that mode is strict opt-in behind
    // GGML_GAUDI_ARC_DEBUG (default OFF). Refuse before any debug ioctl rather
    // than entering debug mode itself.
    if (!session_knobs::instance().arc_debug()) {
        GGML_LOG_ERROR("ggml-gaudi: sched-arc: dispatch refused: GGML_GAUDI_ARC_DEBUG is off "
                       "(ARC debug mode disabled; set GGML_GAUDI_ARC_DEBUG=1 to enable the "
                       "sched-arc transport)\n");
        return false;
    }
    const uint32_t cpu   = gaudi2_queue_to_arc_cpu(qid);
    const uint32_t group = gaudi2_arc_cpu_to_eng_group(cpu);
    if (cpu == GAUDI2_ARC_CPU_INVALID || group == ENG_GROUP_INVALID) {
        GGML_LOG_ERROR("ggml-gaudi: sched-arc: qid %u has no engine-ARC mapping\n", qid);
        return false;
    }
    if (cb_dev_va == 0 || cb_size == 0) {
        return false;
    }

    if (!gaudi_sched_arc_debug_mode_active(fd) && !gaudi_sched_arc_debug_mode_enter(fd)) {
        return false;
    }

    const sched_arc_dispatch_cmd cmd = make_sched_arc_dispatch_cmd(cb_dev_va, cb_size, cpu, group);

    hl_debug_params_scheduler sched{};
    sched.cpu_id   = 0;  // scheduler ARC0 owns the DCCM command queue
    sched.queue_id = 0;  // SCHED_QUEUES_IN_USE = 1
    sched.buffer   = (uint64_t) (uintptr_t) &cmd;
    sched.size     = sizeof(cmd);

    hl_debug_args debug{};
    debug.op         = GAUDI_HL_DEBUG_OP_SCHED_SUBMIT_BUF;
    debug.input_ptr  = (uint64_t) (uintptr_t) &sched;
    debug.input_size = sizeof(sched);

    // the tests serialize every envelope under fw_info[0].submission_lock —
    // one FIFO producer slot for the whole process; the fd's session owns
    // that lock now that the state lives on the object
    std::lock_guard<std::mutex> lock(gaudi_session_for_fd(fd).submit_mutex());
    if (hlthunk_debug(fd, &debug) != 0) {
        GGML_LOG_ERROR("ggml-gaudi: sched-arc: dispatch failed (qid %u -> cpu %u group %u addr 0x%llx size %u)\n",
                       qid, cpu, group, (unsigned long long) cb_dev_va, cb_size);
        return false;
    }
    return true;
}

} // namespace ggml::gaudi
