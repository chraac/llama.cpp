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

// gaudi-completion.h — pure-HW completion for the sched-ARC transport (rung-1
// v2). There is no CS sequence number on the debug-ioctl path, so completion
// rides the same SOB/monitor/CQ machinery the pin's own tests use
// (tests/common/hlthunk_completion.c, SPDX-MIT):
//
//   - one 8-byte mapped CQ in counter mode (CQ_INC_MODE=1): every monitor
//     payload adds to a 64-bit counter, so counter == submissions completed
//   - one SOB + one monitor: each submission group's first CB resets the SOB
//     and arms the monitor (SOB_EQUAL, threshold = chunks in the group);
//     every CB of the group ends with a SOB increment — the monitor fires on
//     the last one and bumps the counter
//   - wait: hlthunk_wait_for_interrupt_by_handle on the counter CQ (MSIX
//     doorbell configured at init), host-memory poll as fallback
//
// Minimal vs the reference: no payload CQ / per-entry SOB pool — that
// machinery identifies out-of-order completions across submitters; this
// backend is single-in-flight (submit → wait → submit), so the counter alone
// is exact. The init CB is itself dispatched through the envelope; its own
// completion is observed by polling the mapped CQ memory (bootstrap).
//
// GNU/Clang only, like gaudi-cb.cpp (builds CB packets + POSIX mmap).

#pragma once

#include "gaudi-hlthunk-shim.h"

#include <cstddef>
#include <cstdint>

namespace ggml::gaudi {

class completion_db {
  public:
    completion_db() = default;
    ~completion_db();  // unmaps the CQ; never closes the fd

    // Configure the CQ + clear/arm sync objects. `init_qid' carries the init
    // CB (the copy qid — MSG_LONG/MSG_SHORT config packets are QMAN-generic);
    // `dcore' selects which dcore's SM pools the ids come from and which SM
    // the config writes target — it must match the submitting QMAN's dcore
    // (§17.2: SM-global writes only retire from a QMAN of the same dcore).
    // Idempotent; false = no completion path (transport unusable).
    bool ensure_init(int fd, const hlthunk_hw_ip_info & hw_ip, uint32_t init_qid, uint32_t dcore = 0);

    bool ok() const { return fd_ >= 0; }

    // Append the group tail into the CB host buffer at payload_bytes:
    //   first_in_group: [SOB set 0][monitor arm EQ group_chunks]
    //   every chunk:    [SOB inc 1, eng+msg barrier]
    // Returns the grown payload size, or 0 when it would overflow capacity.
    uint32_t patch_group_tail(uint8_t * cb_host, size_t capacity, uint32_t payload_bytes, bool first_in_group,
                              uint32_t group_chunks);

    // the wait target for a fresh submission group (1-based counter)
    uint64_t next_seq();

    // block until the counter reaches seq (interrupt wait, poll fallback);
    // status gets HL_WAIT_CS_STATUS_* semantics like hlthunk_wait_for_cs
    bool wait(uint64_t seq, uint64_t timeout_us, uint32_t * status = nullptr);

    // diagnostics (bringup prints these on failure)
    uint32_t sob_id() const { return sob_; }
    uint32_t mon_id() const { return mon_; }
    uint32_t cq_id() const { return cq_; }
    uint64_t cq_counter() const;

  private:
    bool init_cq_buffer(int fd);

    int      fd_         = -1;
    uint32_t dcore_      = 0;
    uint64_t cq_handle_  = 0;
    uint64_t cq_dev_va_  = 0;
    void *   cq_host_    = nullptr;
    size_t   cq_size_    = 0;
    uint32_t sob_        = 0;
    uint32_t mon_        = 0;
    uint32_t cq_         = 0;
    uint32_t intid_      = 0;
    uint64_t init_count_ = 0;   // counter after the init CB's own monitor fire
    uint64_t submissions_ = 0;  // counter target handed out by next_seq()
};

} // namespace ggml::gaudi
