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

// gaudi-sched-arc.h — the rung-1 v2 submission transport: hand a user CB to
// the firmware scal scheduler instead of the (dead-on-this-platform) legacy
// direct TPC-queue CS. The carrier is the debug ioctl:
//
//   1. hlthunk_debug(SET_MODE enable=1)  — gate; SCHED_SUBMIT_BUF is EPERM
//      without it (kernel hl_debug_op_requires_debug, 1.24.1 deb)
//   2. hlthunk_debug(SCHED_SUBMIT_BUF, hl_debug_params_scheduler{cpu_id=0,
//      queue_id=0, buffer=&cmd, size=20}) — the kernel pushes the envelope
//      dword-by-dword into sched ARC0's DCCM command FIFO
//   3. the 20-byte envelope is a dispatch-static-ECB command (gaudi-arc-cmds.h)
//      naming our CB's device VA + size + the engine ARC (cpu, group) that
//      must fetch and execute it
//
// Mirror of hltests_sched_arc_send_cb (tests/common/hlthunk_tests_arc.c,
// SPDX-MIT): same SET_MODE gate, same params, queue_id always 0.

#pragma once

#include "gaudi-arc-cmds.h"
#include "gaudi-hlthunk-shim.h"

#include <cstdint>

namespace ggml::gaudi {

// Put the device into debug mode (idempotent, refcounted per fd: the device
// session and the launcher own separate fds but share the one device-wide
// mode bit). Returns false when the ioctl fails — treat as "no sched-ARC
// transport". The matching release() drops the refcount and leaves debug
// mode when the last holder is gone; sessions release from their dtor.
bool gaudi_sched_arc_debug_mode_enter(int fd);
void gaudi_sched_arc_debug_mode_release(int fd);
bool gaudi_sched_arc_debug_mode_active(int fd);

// Dispatch a user CB (device VA + payload size) to the engine ARC owning
// `qid` through the scheduler envelope. Thread-safe (the envelope carries a
// single FIFO producer slot; the tests serialize submissions the same way).
// Returns false on ioctl failure or when the qid has no engine-ARC mapping.
bool gaudi_sched_arc_dispatch_ecb(int fd, uint64_t cb_dev_va, uint32_t cb_size, uint32_t qid);

} // namespace ggml::gaudi
