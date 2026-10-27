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

// hlthunk_stub_journal.h — query API for the CI stub's command-submission
// journal: a Tier-1 record of every submitted CB (parsed with the vendored
// gaudi2 packet layouts, see h3-oracle-notes.md §5). Test-only; the stub
// MODULE exports these via dlsym, nothing in the backend runtime binds them.

#pragma once

#include <cstdint>

#define GGML_GAUDI_STUB_JOURNAL_MAX_PACKETS 64

struct ggml_gaudi_stub_journal_entry {
    uint64_t seq;         // 0 = rejected before seq assignment
    uint32_t qid;
    uint32_t cb_size;
    uint32_t num_packets; // valid entries in opcodes[]
    uint16_t chunk_index; // position of this CB inside its CS (0 for single)
    uint16_t chunk_count; // execute chunks of the CS this CB belongs to
    uint8_t  opcodes[GGML_GAUDI_STUB_JOURNAL_MAX_PACKETS];
    // interpreted LIN_DMA (Tier-2): the last one in this CB, ~0 when none
    uint64_t lin_dma_src;
    uint64_t lin_dma_dst;
    uint64_t lin_dma_size;
    uint8_t  malformed;   // parse failed -> the submission was rejected
    // sched-ARC envelope (rung-1 v2): this CB arrived via the debug-ioctl
    // SCHED_SUBMIT_BUF carrier instead of a CS; qid stays 0 and the engine
    // ARC routing is recorded explicitly
    uint8_t  sched_arc;       // 1 = envelope submission
    uint32_t arc_cpu_id;      // engine ARC cpu the envelope named
    uint32_t arc_eng_group;   // engine group of the broadcast
    // scal-ccb stream (rung-1 v3): this CB was reached through a ccb-ring
    // dispatch (UPDATE_RECIPE_BASE_V2 + DISPATCH_COMPUTE_ECB_LIST_V3 chain)
    uint8_t  scal_stream;     // 1 = discovered through a ccb ring
    uint32_t scal_stream_id;  // the ring's stream id
};

#ifdef __cplusplus
extern "C" {
#endif

uint32_t ggml_gaudi_stub_journal_count(void);
const ggml_gaudi_stub_journal_entry * ggml_gaudi_stub_journal_get(uint32_t index);
void     ggml_gaudi_stub_journal_reset(void);

// device debug-mode flag as driven by HL_DEBUG_OP_SET_MODE (the SCHED_SUBMIT_BUF
// carrier rejects submissions while it is off, like the real EPERM gate)
uint32_t ggml_gaudi_stub_debug_mode(void);

// --- Tier-3: scal-ccb stream emulation --------------------------------------
//
// The stub's scheduler "firmware" runs only when a test asks it to: step()
// ticks the heartbeat once and consumes every registered ccb ring from its
// recorded CI up to the PI the host rang, journaling each dispatched CB (with
// scal_stream = 1) after running it through the Tier-2 interpreter. Commands
// it does not model (LBW writes, barriers) are skipped by their encoded length;
// an unknown opcode stops consumption at that packet so the test can see it.
uint32_t ggml_gaudi_stub_scal_step(int fd);                 // returns commands consumed
uint32_t ggml_gaudi_stub_fw_step(int fd);                   // one tick of the stepped FW model
uint32_t ggml_gaudi_stub_scal_pi(int fd, uint32_t stream_id);
uint32_t ggml_gaudi_stub_scal_ci(int fd, uint32_t stream_id);
void     ggml_gaudi_stub_scal_reset(void);                  // zero the ARC blocks + CIs

#ifdef __cplusplus
}
#endif
