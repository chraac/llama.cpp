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

// hlthunk_stub.cpp — the CI stand-in for libhlthunk (design-notes §6): one
// fake device whose "device memory" is an anonymous mmap pool, so a device VA
// is a host pointer and copies are memcpy. Loaded via GGML_GAUDI_FAKE; the
// real backend then runs its full scheduler->buffer->launch path hardware-free
// (compute comes from the mock launcher under GGML_GAUDI_STUB_COMPUTE=1).
//
// Built as a plain MODULE sharing gaudi-hlthunk-shim.h with the consumer, so
// the fake stays in ABI lockstep by construction.

#include "../gaudi-hlthunk-shim.h"
#include "../vendor/gaudi2_packets.h"
#include "hlthunk_stub_journal.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifndef _WIN32
#    include <sys/mman.h>
#endif

#define STUB_POOL_SIZE ((uint64_t) 2 << 30)  // 2 GiB
#define STUB_ALIGNMENT ((uint64_t) 256)

struct hlthunk_stub_pool {
    uint64_t base   = 0;
    uint64_t offset = STUB_ALIGNMENT;  // handle 0 means failure, keep it unused
};

static hlthunk_stub_pool & hlthunk_stub_pool_get() {
    static hlthunk_stub_pool pool = [] {
        hlthunk_stub_pool p;
#ifdef _WIN32
        // not a supported test path, but keep the module loadable
        p.base = 0;
#else
        void * mapping =
            mmap(nullptr, STUB_POOL_SIZE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        p.base = mapping == MAP_FAILED ? 0 : (uint64_t) mapping;
#endif
        return p;
    }();
    return pool;
}

static uint64_t hlthunk_stub_bump(uint64_t size) {
    hlthunk_stub_pool & pool = hlthunk_stub_pool_get();
    if (pool.base == 0) {
        return 0;
    }

    uint64_t handle = (pool.offset + STUB_ALIGNMENT - 1) & ~(STUB_ALIGNMENT - 1);
    uint64_t end    = handle + size;
    if (end > STUB_POOL_SIZE) {
        return 0;
    }
    pool.offset = end;
    return handle;
}

// --- device lifecycle -------------------------------------------------------

int hlthunk_get_device_count(enum hlthunk_device_name device_name) {
    return (device_name == HLTHUNK_DEVICE_GAUDI2 || device_name == HLTHUNK_DEVICE_DONT_CARE) ? 1 : 0;
}

int hlthunk_open(enum hlthunk_device_name device_name, const char * busid) {
    if (device_name != HLTHUNK_DEVICE_GAUDI2 && device_name != HLTHUNK_DEVICE_DONT_CARE) {
        return -1;
    }
    // busid selects a specific card on real hardware; the stub has exactly one
    (void) busid;

    hlthunk_stub_pool_get();  // make sure the pool exists before any "device" use
    return 42;                // opaque non-negative fd stand-in
}

int hlthunk_close(int fd) {
    (void) fd;
    return 0;
}

uint32_t hlthunk_get_device_id_from_fd(int fd) {
    (void) fd;
    return 0x1025;  // Gaudi2
}

int hlthunk_get_hw_ip_info(int fd, struct hlthunk_hw_ip_info * hw_ip) {
    (void) fd;

    memset(hw_ip, 0, sizeof(*hw_ip));
    hw_ip->dram_base_address                  = 0;
    hw_ip->dram_size                          = STUB_POOL_SIZE;
    hw_ip->dram_enabled                       = 1;
    hw_ip->device_mem_alloc_default_page_size = 2 << 20;
    // fake engine geometry so launcher/session code paths are uniform on the
    // stub (docs/h3-oracle-notes.md §4): 25 TPCs, PDMA channel 0 user-owned
    hw_ip->tpc_enabled_mask_ext               = 0x1FFFFFF;
    hw_ip->pdma_user_owned_ch_mask            = 0x1;
    strncpy((char *) hw_ip->card_name, "GAUDI2-STUB", GAUDI_HL_INFO_CARD_NAME_MAX_LEN - 1);
    return 0;
}

// --- memory -----------------------------------------------------------------

uint64_t hlthunk_device_memory_alloc(int fd, uint64_t size, uint64_t page_size, bool contiguous, bool shared) {
    (void) fd;
    (void) page_size;  // the pool is one contiguous mapping already
    (void) contiguous;
    (void) shared;

    if (size == 0) {
        size = STUB_ALIGNMENT;
    }

    uint64_t handle = hlthunk_stub_bump(size);
    if (handle == 0) {
        return 0;  // 0 means failure per the hlthunk contract
    }

    // commit-on-touch (MAP_NORESERVE): clear so buffers read back zeros
    memset((void *) (hlthunk_stub_pool_get().base + handle), 0, size);
    return handle;
}

int hlthunk_device_memory_free(int fd, uint64_t handle) {
    (void) fd;
    (void) handle;  // pool lives for the process; no reclaim needed
    return 0;
}

uint64_t hlthunk_device_memory_map(int fd, uint64_t handle, uint64_t hint_addr) {
    (void) fd;
    (void) hint_addr;  // deterministic VAs for CB patch-points: H3 concern

    const hlthunk_stub_pool & pool = hlthunk_stub_pool_get();
    if (pool.base == 0 || handle == 0 || handle >= STUB_POOL_SIZE) {
        return 0;
    }

    return pool.base + handle;  // the VA *is* a host pointer under the stub
}

uint64_t hlthunk_host_memory_map(int fd, void * host_virt_addr, uint64_t hint_addr, uint64_t host_size) {
    (void) fd;
    (void) hint_addr;
    (void) host_size;

    return (uint64_t) host_virt_addr;  // identity: host memory needs no pin here
}

int hlthunk_memory_unmap(int fd, uint64_t device_virt_addr) {
    (void) fd;
    (void) device_virt_addr;
    return 0;
}

// --- command buffers ---------------------------------------------------------

// CBs under the stub are plain host memory; the "handle" IS the pointer (the
// identity mapping matches hlthunk_host_memory_map). Allocation keeps the
// oracle-notes §2 shape: 64-byte aligned payload + reserved ARC-suffix
// headroom, so consumer size math matches the real G2 model.
int hlthunk_request_command_buffer(int fd, uint32_t cb_size, uint64_t * cb_handle) {
    (void) fd;
    if (!cb_handle) return -1;

    uint64_t total = ((uint64_t) cb_size + 4096 + 63) & ~(uint64_t) 63;
    void *   cb    = malloc(total);
    if (!cb) return -1;
    memset(cb, 0, total);
    *cb_handle = (uint64_t) cb;
    return 0;
}

int hlthunk_request_mapped_command_buffer(int fd, uint32_t cb_size, uint64_t * cb_handle) {
    return hlthunk_request_command_buffer(fd, cb_size, cb_handle);
}

int hlthunk_destroy_command_buffer(int fd, uint64_t cb_handle) {
    (void) fd;
    free((void *) cb_handle);
    return 0;
}

int hlthunk_get_mapped_cb_device_va_by_handle(int fd, uint64_t cb_handle, uint64_t * device_va) {
    (void) fd;
    if (!device_va) return -1;
    *device_va = cb_handle;  // identity: the stub's device VA space is host memory
    return 0;
}

uint64_t hlthunk_host_memory_map_flags(int fd, void * host_virt_addr, uint64_t hint_addr, uint64_t host_size,
                                       uint32_t flags) {
    (void) fd; (void) hint_addr; (void) host_size; (void) flags;
    return (uint64_t) host_virt_addr;
}

// --- command submission: Tier-1 journal + Tier-2 interpretation --------------
//
// The stub does NOT model the QMAN/TPC engines (design-notes §6). It parses
// every submitted CB with the vendored gaudi2 packet layouts, rejects
// malformed streams, journals opcode sequences for the tests, and interprets
// exactly the packet classes that have host-side meaning under the identity
// mapping: LIN_DMA moves bytes (or memsets), everything else is a journaled
// no-op. CP_DMA / LOAD_AND_EXE / WREG_* are counted, never simulated.

struct hlthunk_stub_journal {
    std::vector<ggml_gaudi_stub_journal_entry> entries;
    uint64_t                                   next_seq = 1;
};

static hlthunk_stub_journal & hlthunk_stub_journal_get() {
    static hlthunk_stub_journal journal;
    return journal;
}

static bool hlthunk_stub_parse_cb(uint64_t cb_addr, uint32_t cb_size, ggml_gaudi_stub_journal_entry & e) {
    const uint8_t * p   = (const uint8_t *) cb_addr;
    uint32_t        off = 0;

    while (off < cb_size) {
        if ((off & 7) != 0 || off + 8 > cb_size) {
            return false;  // packets are 8-byte units; truncated header
        }

        uint64_t hdr;
        memcpy(&hdr, p + off, sizeof(hdr));
        uint8_t opcode = (uint8_t) ((hdr >> 56) & 0x1F);

        uint32_t w0;
        memcpy(&w0, p + off, sizeof(w0));

        uint32_t len = 0;
        switch (opcode) {
            case PACKET_WREG_32:
            case PACKET_MSG_SHORT:
            case PACKET_FENCE:
            case PACKET_NOP:
            case PACKET_STOP:
            case PACKET_ARB_POINT:
            case PACKET_REPEAT:
            case PACKET_WAIT:
            case PACKET_WREG_64_SHORT:
                len = 8;
                break;
            case PACKET_MSG_LONG:
            case PACKET_MSG_PROT:
            case PACKET_CP_DMA:
            case PACKET_LOAD_AND_EXE:
            case PACKET_WREG_64_LONG:
                len = 16;
                break;
            case PACKET_LIN_DMA:
            case PACKET_CB_LIST:
                len = 24;
                break;
            case PACKET_WREG_BULK:
            case PACKET_WRITE_ARC_STREAM:
                len = 8 + 8 * (uint64_t) (w0 & 0xFFFF);  // size64:16
                break;
            default:
                return false;  // unknown opcode — same reject the hw QM would do
        }

        if (off + len > cb_size) {
            return false;  // truncated payload
        }

        if (opcode == PACKET_LIN_DMA) {
            uint32_t tsize, ctl;
            uint64_t src, dst;
            memcpy(&tsize, p + off, 4);
            memcpy(&ctl, p + off + 4, 4);
            memcpy(&src, p + off + 8, 8);
            memcpy(&dst, p + off + 16, 8);

            e.lin_dma_src  = src;
            e.lin_dma_dst  = dst;
            e.lin_dma_size = tsize;

            // memset flag is bit 4 of ctl (packet_lin_dma); value = low byte of src
            if (ctl & (1u << 4)) {
                memset((void *) dst, (uint8_t) src, tsize);
            } else {
                memcpy((void *) dst, (const void *) src, tsize);
            }
        }

        if (e.num_packets < GGML_GAUDI_STUB_JOURNAL_MAX_PACKETS) {
            e.opcodes[e.num_packets] = opcode;
        }
        e.num_packets++;
        off += len;
    }
    return true;
}

static int hlthunk_stub_do_submission(struct hlthunk_cs_in * in, struct hlthunk_cs_out * out) {
    if (!in || !out) return -1;
    if (in->num_chunks_restore != 0) return -1;  // restore chunks unused by this backend
    if (in->num_chunks_execute != 0 && !in->chunks_execute) return -1;

    hlthunk_stub_journal & j  = hlthunk_stub_journal_get();
    const uint64_t        seq = j.next_seq;
    bool                  ok  = true;

    for (uint32_t i = 0; i < in->num_chunks_execute; i++) {
        struct hl_cs_chunk * c = ((struct hl_cs_chunk *) in->chunks_execute) + i;

        ggml_gaudi_stub_journal_entry e;
        memset(&e, 0, sizeof(e));
        e.qid     = c->queue_index;
        e.cb_size = c->cb_size;
        if (!hlthunk_stub_parse_cb(c->cb_handle, c->cb_size, e)) {
            e.malformed = 1;
            ok          = false;
        } else {
            e.seq = seq;
        }
        j.entries.push_back(e);
    }

    if (!ok) {
        out->seq = 0;
        return -1;
    }

    j.next_seq++;
    out->seq    = seq;
    out->status = 0;
    return 0;
}

int hlthunk_command_submission(int fd, struct hlthunk_cs_in * in, struct hlthunk_cs_out * out) {
    (void) fd;
    return hlthunk_stub_do_submission(in, out);
}

int hlthunk_command_submission_timeout(int fd, struct hlthunk_cs_in * in, struct hlthunk_cs_out * out,
                                       uint32_t timeout_sec) {
    (void) fd; (void) timeout_sec;
    return hlthunk_stub_do_submission(in, out);
}

int hlthunk_wait_for_cs(int fd, uint64_t seq, uint64_t timeout_us, uint32_t * status) {
    (void) fd; (void) timeout_us;
    if (!status) return -1;

    const hlthunk_stub_journal & j = hlthunk_stub_journal_get();
    if (seq == 0 || seq >= j.next_seq) {
        return -1;  // unknown sequence number
    }
    *status = GAUDI_HL_WAIT_CS_STATUS_COMPLETED;  // everything "completes" instantly
    return 0;
}

char * hlthunk_get_version() {
    // mirrors the pinned hl-thunk-open build's self-identification
    static char version[] = "hl-thunk stub (1.24.1-2a06732)";
    return version;
}

// --- journal query API (dlsym'd by the tests) --------------------------------

extern "C" uint32_t ggml_gaudi_stub_journal_count(void) {
    return (uint32_t) hlthunk_stub_journal_get().entries.size();
}

extern "C" const ggml_gaudi_stub_journal_entry * ggml_gaudi_stub_journal_get(uint32_t index) {
    const hlthunk_stub_journal & j = hlthunk_stub_journal_get();
    if (index >= j.entries.size()) return nullptr;
    return &j.entries[index];
}

extern "C" void ggml_gaudi_stub_journal_reset(void) {
    hlthunk_stub_journal_get().entries.clear();
}
