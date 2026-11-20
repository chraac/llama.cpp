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

#include "ggml-impl.h"

#include <map>
#include <mutex>

namespace ggml::gaudi {

// debug-mode bookkeeping: the mode bit is device-wide, our process reaches
// the device through several fds (device session, launcher) — refcount per
// fd and only the last one out actually clears the mode
struct sched_arc_debug_state {
    std::map<int, uint32_t> refs;
    bool                    device_in_debug = false;
};

// h612: both singletons are HEAP-allocated and never freed — the same pattern
// as gaudi-launch-hlthunk.cpp:109. The scal-stream atexit teardown calls
// release() from an exit handler, which can run after another TU's
// function-local static has already been destroyed; a destroyed std::map turns
// `refs.erase` into a double free of its node (tcache 2, h612's interposer
// stack: teardown -> debug_mode_release -> refs.erase). Leaking the state keeps
// the exit path's calls valid.
static sched_arc_debug_state & sched_arc_debug() {
    static sched_arc_debug_state * st = new sched_arc_debug_state();
    return *st;
}

static std::mutex & sched_arc_mutex() {
    static std::mutex * mu = new std::mutex();
    return *mu;
}

bool gaudi_sched_arc_debug_mode_enter(int fd) {
    std::lock_guard<std::mutex> lock(sched_arc_mutex());
    sched_arc_debug_state &     st = sched_arc_debug();

    st.refs[fd]++;
    if (st.device_in_debug) {
        return true;  // already on (another fd of ours)
    }

    hl_debug_args debug{};
    debug.op     = GAUDI_HL_DEBUG_OP_SET_MODE;
    debug.enable = 1;
    if (hlthunk_debug(fd, &debug) != 0) {
        GGML_LOG_ERROR("ggml-gaudi: sched-arc: SET_MODE enter failed (errno-ish rc)\n");
        st.refs[fd]--;
        if (st.refs[fd] == 0) {
            st.refs.erase(fd);
        }
        return false;
    }
    st.device_in_debug = true;
    GGML_LOG_DEBUG("ggml-gaudi: sched-arc: device in debug mode\n");
    return true;
}

void gaudi_sched_arc_debug_mode_release(int fd) {
    std::lock_guard<std::mutex> lock(sched_arc_mutex());
    sched_arc_debug_state &     st = sched_arc_debug();

    auto it = st.refs.find(fd);
    if (it == st.refs.end()) {
        return;
    }
    if (--it->second != 0) {
        return;
    }
    st.refs.erase(it);
    if (!st.refs.empty() || !st.device_in_debug) {
        return;  // another fd still wants it
    }

    hl_debug_args debug{};
    debug.op     = GAUDI_HL_DEBUG_OP_SET_MODE;
    debug.enable = 0;
    hlthunk_debug(fd, &debug);  // best-effort; a failure leaves the mode on
    st.device_in_debug = false;
}

bool gaudi_sched_arc_debug_mode_active(int fd) {
    std::lock_guard<std::mutex> lock(sched_arc_mutex());
    return sched_arc_debug().refs.count(fd) != 0;
}

bool gaudi_sched_arc_dispatch_ecb(int fd, uint64_t cb_dev_va, uint32_t cb_size, uint32_t qid) {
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
    // one FIFO producer slot for the whole process
    std::lock_guard<std::mutex> lock(sched_arc_mutex());
    if (hlthunk_debug(fd, &debug) != 0) {
        GGML_LOG_ERROR("ggml-gaudi: sched-arc: dispatch failed (qid %u -> cpu %u group %u addr 0x%llx size %u)\n",
                       qid, cpu, group, (unsigned long long) cb_dev_va, cb_size);
        return false;
    }
    return true;
}

} // namespace ggml::gaudi
