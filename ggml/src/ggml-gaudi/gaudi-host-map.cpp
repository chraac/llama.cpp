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

// gaudi-host-map.cpp — see the header. One mapping per host buffer, cached
// across launches; the ioctl is never on the steady-state launch path.

#include "gaudi-host-map.h"

#include "gaudi-hlthunk-shim.h"
#include "gaudi-ops.h"  // h1266: knob_getenv (hugepage/op-trace reads)
#include "ggml-impl.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

#include <sys/mman.h>

namespace ggml::gaudi {

namespace {

struct host_map_entry {
    int          fd     = -1;
    uint64_t     base   = 0;  // host address `va` refers to
    uint64_t     va     = 0;  // device VA for `base`
    uint64_t     size   = 0;  // bytes covered from `base`
    uint64_t     map_va = 0;  // VA hlthunk returned (may be below `base`)
    const void * owner  = nullptr;  // the ggml_backend_buffer it was made for
};

using registry_t = std::unordered_map<uint64_t, host_map_entry>;

// keyed by host base; one entry per buffer
registry_t & registry() {
    static registry_t m;
    return m;
}

std::mutex & registry_mu() {
    static std::mutex mu;
    return mu;
}

// the entry with the largest base <= addr when it contains [addr, addr + size), or end()
registry_t::iterator find_covering(uint64_t addr, uint64_t size) {
    auto & reg  = registry();
    auto   best = reg.end();
    for (auto it = reg.begin(); it != reg.end(); ++it) {
        if (it->first <= addr && (best == reg.end() || it->first > best->first)) {
            best = it;
        }
    }
    if (best != reg.end() && addr >= best->second.base && addr + size <= best->second.base + best->second.size) {
        return best;
    }
    return reg.end();
}

constexpr uint64_t kPage = 4096;

}  // namespace

uint64_t gaudi_host_map(int fd, const void * ptr, size_t size, const void * owner) {
    if (fd < 0 || ptr == nullptr || size == 0) {
        return 0;
    }
    const uint64_t addr = (uint64_t) ptr;

    std::lock_guard<std::mutex> lock(registry_mu());
    auto & reg = registry();

    if (auto it = find_covering(addr, size); it != reg.end() && it->second.owner == owner) {
        if (it->second.fd == fd) {
            return it->second.va + (addr - it->second.base);
        }
        GGML_LOG_WARN("ggml-gaudi: host range %p already mapped on fd %d, requested on fd %d\n", ptr,
                      it->second.fd, fd);
        return it->second.va + (addr - it->second.base);
    }

    // Exact range first. If the KMD insists on page alignment (unknown until
    // the host_map rung runs on a card), retry with the range rounded down —
    // never up, the tail page may not be backed. The entry always keeps the
    // caller's base; only the VA carries the alignment delta.
    //
    // h31: under -nkvo 1 the KV cache is a host buffer the TPC streams over
    // PCIe, and its host-page backing moves 1B decode by 28 % with the device
    // VA held fixed — the 4 KiB-page hypothesis. GGML_GAUDI_HOST_HUGEPAGE=1
    // asks the kernel for 2 MiB pages (COLLAPSE folds already-faulted ranges;
    // kernels before 6.1 lack it and only HUGEPAGE applies).
    if (const char * hv = knob_getenv("GGML_GAUDI_HOST_HUGEPAGE");
        hv != nullptr && hv[0] != '\0' && hv[0] != '0') {
        const uint64_t lo = addr & ~(kPage - 1);
        const size_t   sz = size + (size_t) (addr - lo);
        madvise(reinterpret_cast<void *>(lo), sz, MADV_HUGEPAGE);
#ifdef MADV_COLLAPSE
        madvise(reinterpret_cast<void *>(lo), sz, MADV_COLLAPSE);
#endif
    }
    uint64_t map_va = hlthunk_host_memory_map(fd, const_cast<void *>(ptr), /*hint*/ 0, size);
    uint64_t va     = map_va;
    if (map_va == 0) {
        const uint64_t floor_addr = addr & ~(kPage - 1);
        if (floor_addr != addr) {
            const uint64_t delta  = addr - floor_addr;
            const uint64_t mapped = ((size + delta + kPage - 1) / kPage) * kPage;
            map_va = hlthunk_host_memory_map(fd, reinterpret_cast<void *>(floor_addr), /*hint*/ 0, mapped);
            va     = map_va != 0 ? map_va + delta : 0;
        }
    }
    if (map_va == 0) {
        GGML_LOG_ERROR("ggml-gaudi: host map failed (%zu B at %p, fd %d)\n", size, ptr, fd);
        return 0;
    }

    // A mapping with the same base is either a shorter sub-range from before
    // the buffer was known, or a freed buffer whose host address was reused.
    // Either way replace it rather than overwriting the entry: the old
    // mapping would otherwise pin host memory nobody owns any more (and its VA
    // covers the old, possibly shorter size).
    if (auto old = reg.find(addr); old != reg.end()) {
        hlthunk_memory_unmap(old->second.fd, old->second.map_va);
        reg.erase(old);
    }

    reg[addr] = host_map_entry{ fd, addr, va, size, map_va, owner };
    // h31: the -nkvo 1 decode speed depends on where this mapping lands (and on
    // the host address, which argv/env size shifts). Trace both under OP_TRACE.
    if (const char * t = knob_getenv("GGML_GAUDI_OP_TRACE"); t != nullptr && t[0] != '\0') {
        fprintf(stderr, "[gaudi-hostmap] host %p %zu B -> va 0x%llx (map 0x%llx) owner %p\n", ptr,
                size, (unsigned long long) va, (unsigned long long) map_va, owner);
    }
    return va;
}

uint64_t gaudi_host_va(const void * ptr, size_t size, const void * owner) {
    if (ptr == nullptr) {
        return 0;
    }
    const uint64_t addr = (uint64_t) ptr;

    std::lock_guard<std::mutex> lock(registry_mu());
    auto it = find_covering(addr, size != 0 ? size : 1);
    if (it == registry().end() || it->second.owner != owner) {
        return 0;
    }
    return it->second.va + (addr - it->second.base);
}

void gaudi_host_unmap(const void * ptr) {
    if (ptr == nullptr) {
        return;
    }
    const uint64_t addr = (uint64_t) ptr;

    std::lock_guard<std::mutex> lock(registry_mu());
    auto & reg = registry();
    // the entry may have been stored under a page-floored base when the KMD
    // required an aligned mapping, so accept any pointer inside the range
    auto it = find_covering(addr, 1);
    if (it == reg.end()) {
        return;
    }
    hlthunk_memory_unmap(it->second.fd, it->second.map_va);
    reg.erase(it);
}

void gaudi_host_map_clear() {
    std::lock_guard<std::mutex> lock(registry_mu());
    for (auto & [base, e] : registry()) {
        GGML_UNUSED(base);
        hlthunk_memory_unmap(e.fd, e.map_va);
    }
    registry().clear();
}

size_t gaudi_host_map_count() {
    std::lock_guard<std::mutex> lock(registry_mu());
    return registry().size();
}

uint64_t gaudi_host_map_bytes() {
    std::lock_guard<std::mutex> lock(registry_mu());
    uint64_t bytes = 0;
    for (const auto & [base, e] : registry()) {
        GGML_UNUSED(base);
        bytes += e.size;
    }
    return bytes;
}

}  // namespace ggml::gaudi
