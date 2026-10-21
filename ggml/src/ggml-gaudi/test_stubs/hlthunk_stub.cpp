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

#include <cstdint>
#include <cstring>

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
    return device_name == HLTHUNK_DEVICE_GAUDI2 ? 1 : 0;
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
