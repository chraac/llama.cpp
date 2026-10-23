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
// gaudi2 packet layouts, see docs/h3-oracle-notes.md §5). Test-only; the stub
// MODULE exports these via dlsym, nothing in the backend runtime binds them.

#pragma once

#include <cstdint>

#define GGML_GAUDI_STUB_JOURNAL_MAX_PACKETS 64

struct ggml_gaudi_stub_journal_entry {
    uint64_t seq;         // 0 = rejected before seq assignment
    uint32_t qid;
    uint32_t cb_size;
    uint32_t num_packets; // valid entries in opcodes[]
    uint8_t  opcodes[GGML_GAUDI_STUB_JOURNAL_MAX_PACKETS];
    // interpreted LIN_DMA (Tier-2): the last one in this CB, ~0 when none
    uint64_t lin_dma_src;
    uint64_t lin_dma_dst;
    uint64_t lin_dma_size;
    uint8_t  malformed;   // parse failed -> the submission was rejected
};

#ifdef __cplusplus
extern "C" {
#endif

uint32_t ggml_gaudi_stub_journal_count(void);
const ggml_gaudi_stub_journal_entry * ggml_gaudi_stub_journal_get(uint32_t index);
void     ggml_gaudi_stub_journal_reset(void);

#ifdef __cplusplus
}
#endif
