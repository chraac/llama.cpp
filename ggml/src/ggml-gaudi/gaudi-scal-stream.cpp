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

// gaudi-scal-stream.cpp — see gaudi-scal-stream.h.

#include "gaudi-scal-stream.h"

#include "gaudi-scal-operands.h"
#include "gaudi-hlthunk-shim.h"
#include "gaudi-arc-cmds.h"
#include "gaudi-ecb-list.h"
#include "gaudi-hlthunk-session.h"
#include "gaudi-launch.h"  // h292: gaudi_raw_dispatch (the launcher contract)
#include "gaudi-sched-arc.h"
#include "gaudi-ops.h"  // h1266: knob_getenv (the scal/MME stream knobs)

#include "ggml-impl.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <utility>

#if defined(__unix__) || defined(__APPLE__)
#    include <dlfcn.h>
#    include <sys/mman.h>
#    include <unistd.h>
#endif

namespace ggml::gaudi {

namespace {

void set_err(std::string * err, const char * what) {
    if (err != nullptr) {
        *err = what;
    }
}

void put_u32(uint8_t * p, uint32_t offset, uint32_t value) {
    memcpy(p + offset, &value, sizeof(value));
}

// h798 — GGML_GAUDI_LIST_AREA=host_shared moves ONLY the MME claim's ECB-list
// area off the hlthunk host map onto a scal `host_shared` buffer (region 9, the
// window h788 A4 proved fetchable). The ring stays hlthunk-mapped. OFF unless
// the env is exactly "host_shared": then ecb_area_ keeps host_+ring_size_ and
// the shipped path is unchanged byte for byte.
bool list_area_host_shared_on() {
    const char * v = knob_getenv("GGML_GAUDI_LIST_AREA");
    return v != nullptr && strcmp(v, "host_shared") == 0;
}

// h799 — GGML_GAUDI_CCB_AREA=host_shared moves the WHOLE 128 KB host buffer
// (ring + ECB lists) onto one scal `host_shared` buffer (region 9). h798 proved
// the list aperture alone is not the gate: with only the list moved the MME
// still stalls, because the ring/CCB -- which the FW DMAs the launch program
// from -- is still at core 0xa0000000 (region 10), a region the FW overwrites
// with its binary image. This knob moves that ring too. OFF unless exactly
// "host_shared".
bool ccb_area_host_shared_on() {
    const char * v = knob_getenv("GGML_GAUDI_CCB_AREA");
    return v != nullptr && strcmp(v, "host_shared") == 0;
}

// map one ARC block (DCCM / ACP) through the hw-block ioctl. On a device the
// block handle is used as an mmap offset — the hlthunk debug convention
// (h3-oracle-notes.md §9). Under the CI stub the handle IS the block, so
// no mmap is involved (and fd 42 would not take one).
uint8_t * map_arc_block(int fd, uint64_t block_addr, uint32_t * out_size) {
    uint32_t block_size = 0;
    uint64_t handle     = 0;
    const int rc        = hlthunk_get_hw_block(fd, block_addr, &block_size, &handle);
    if (rc != 0 || block_size == 0 || handle == 0) {
        GGML_LOG_WARN("ggml-gaudi: scal-stream: get_hw_block 0x%llx rc=%d size=0x%x handle=0x%llx\n",
                      (unsigned long long) block_addr, rc, block_size, (unsigned long long) handle);
        return nullptr;
    }
    if (gaudi_hlthunk_is_stub()) {
        *out_size = block_size;
        return reinterpret_cast<uint8_t *>(uintptr_t(handle));
    }
    void * p = mmap(nullptr, block_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) handle);
    if (p == MAP_FAILED) {
        GGML_LOG_WARN("ggml-gaudi: scal-stream: mmap block 0x%llx (handle 0x%llx, %u B) failed\n",
                      (unsigned long long) block_addr, (unsigned long long) handle, block_size);
        return nullptr;
    }
    *out_size = block_size;
    return static_cast<uint8_t *>(p);
}

}  // namespace

scal_stream::scal_stream(int fd, uint8_t * host, uint32_t map_size) :
    fd_(fd), host_(host), map_size_(map_size) {}

scal_stream::~scal_stream() {
    teardown();
}

scal_stream * scal_stream::acquire(int fd, std::string * err) {
    // h612: the ring belongs to the fd's long-standing session object, which
    // owns it (RAII) and tears it down in member order — no process-exit
    // handler, no process-global registry.
    return gaudi_session_for_fd(fd).stream(true, err);
}

std::unique_ptr<scal_stream> scal_stream::create(int fd, sched_arc_debug * dbg, std::string * err) {
    std::unique_ptr<scal_stream> stream(new scal_stream(fd, nullptr, 0));
    stream->dbg_ = dbg;
    if (!stream->init(err)) {
        return nullptr;
    }
    return stream;
}

void scal_stream::release(int fd) {
    if (hlthunk_session * s = gaudi_session_peek(fd)) {
        s->release_stream();  // the unique_ptr destructor runs teardown()
    }
}

scal_stream * scal_stream::find(int fd) {
    hlthunk_session * s = gaudi_session_peek(fd);
    return s == nullptr ? nullptr : s->stream(false, nullptr);
}

bool scal_stream::init(std::string * err) {
    // get_hw_block is debug-mode gated on this driver — enter before mapping
    if (dbg_ != nullptr && !dbg_->enter(fd_)) {
        set_err(err, "debug-mode enter failed");
        return false;
    }
    debug_held_ = dbg_ != nullptr;

    dccm_ = map_arc_block(fd_, ARC0_DCCM0_BASE, &dccm_size_);
    if (dccm_ == nullptr) {
        set_err(err, "ARC0 DCCM map failed");
        teardown();
        return false;
    }
    if (dccm_size_ < SCHED_REG_DCCM_BYTES) {
        GGML_LOG_WARN("ggml-gaudi: scal-stream: DCCM0 mapping is only 0x%x bytes\n", dccm_size_);
    }

    // the ACP block carries the per-stream PI doorbells; without it we can
    // still read FW state (useful triage) but cannot submit
    acp_ = map_arc_block(fd_, ARC0_ACP_ENG_BASE, &acp_size_);
    if (acp_ == nullptr || acp_size_ < SCHED_ARC_MAX_STREAMS * 4) {
        GGML_LOG_WARN("ggml-gaudi: scal-stream: ACP block not mappable — submission disabled\n");
        acp_ = nullptr;
    }

    // 128 KB host buffer: 64 KB ring + 64 KB ECB lists
    map_size_ = CCB_MIN_SIZE * 2;
    const int rc = posix_memalign(reinterpret_cast<void **>(&host_), 65536, map_size_);
    if (rc != 0 || host_ == nullptr) {
        host_ = nullptr;
        set_err(err, "host buffer allocation failed");
        teardown();
        return false;
    }
    memset(host_, 0, map_size_);

    // the DRIVER reserves the ARC-on-host VA windows; scal maps its host pool
    // at window + (core address) so the low 32 bits already are the core
    // address, and scal ASSERTS the returned VA equals the hint. Try the
    // hugepage window first, then the plain one, and unmap each placement the
    // KMD chose elsewhere — the last one is re-tested below and accepted when
    // its low 32 bits are a safe core address (h298; see the block after the
    // loop).
    //
    // h292: with scal's FW up (raw_mme) the front of core region 9 is already
    // scal's `host_shared` pool (128 MB at 0x90000000), so the two zero-bias
    // hints collide. The pool ends at 0x98000000; the second half of the
    // region is free, so retry there before giving up.
    const uint64_t hints[4] = { ARC_HOST_WINDOW_HPAGE + CORE_REGION_PCI,
                                ARC_HOST_WINDOW + CORE_REGION_PCI,
                                ARC_HOST_WINDOW_HPAGE + CORE_REGION_PCI + 0x8000000ull,
                                ARC_HOST_WINDOW + CORE_REGION_PCI + 0x8000000ull };
    uint64_t driver_va = 0;  // the last placement the KMD chose on its own
    for (uint64_t hint : hints) {
        const uint64_t va = hlthunk_host_memory_map(fd_, host_, hint, map_size_);
        if (va == hint) {
            ring_dev_va_ = va;
            break;
        }
        if (va != 0) {
            driver_va = va;
            GGML_LOG_WARN("ggml-gaudi: scal-stream: host map ignored hint 0x%llx (got 0x%llx) — retrying\n",
                          (unsigned long long) hint, (unsigned long long) va);
            hlthunk_memory_unmap(fd_, va);
        }
    }
    // h298: this KMD ignores every ARC-on-host hint and places the mapping
    // itself; the h292 rule above assumed such a placement is unusable. It is
    // not: the reserved window still encodes the core address in the low 32
    // bits (all four hints returned 0xfff07800a0000000, i.e. core 0xa0000000,
    // immediately past scal's pool). Accept the driver's placement when it is
    // an aligned core address in the PCIe window that does not overlap scal's
    // `host_shared` pool (0x90000000..0x98000000, owned by the FW after
    // scal_init); otherwise reject it and fail as before.
    auto usable = [this](uint64_t va) {
        if (va == 0) {
            return false;
        }
        const uint64_t win  = va & ~0xFFFFFFFFull;
        const uint32_t core = static_cast<uint32_t>(va & 0xFFFFFFFFull);
        const bool     window_ok = win == ARC_HOST_WINDOW_HPAGE || win == ARC_HOST_WINDOW;
        const bool     aligned   = (core & 0xFFFFu) == 0;
        const bool     in_pci    = core >= CORE_REGION_PCI;
        const bool     clear_of_pool =
            core >= CORE_REGION_PCI + 0x8000000u ||
            static_cast<uint64_t>(core) + map_size_ <= CORE_REGION_PCI;
        return window_ok && aligned && in_pci && clear_of_pool;
    };
    if (ring_dev_va_ == 0 && driver_va != 0) {
        const uint64_t again = hlthunk_host_memory_map(fd_, host_, driver_va, map_size_);
        if (usable(again)) {
            ring_dev_va_ = again;
            GGML_LOG_INFO("ggml-gaudi: scal-stream: accepted the driver-placed host map 0x%llx (core 0x%x)\n",
                          (unsigned long long) again, static_cast<unsigned>(again & 0xFFFFFFFFull));
        } else {
            GGML_LOG_WARN("ggml-gaudi: scal-stream: driver-placed host map 0x%llx rejected "
                          "(not an aligned core address clear of scal's pool)\n",
                          (unsigned long long) driver_va);
            if (again != 0) {
                hlthunk_memory_unmap(fd_, again);
            }
        }
    }
    if (ring_dev_va_ == 0) {
        set_err(err, "host map failed (the KMD ignored all 4 ARC host VA hints and its own placement was unusable)");
        teardown();
        return false;
    }

    ring_                 = host_;
    ring_size_            = CCB_MIN_SIZE;
    // both reserved windows end in ...+0x10000000*9, so a stamp at the hint
    // means the low 32 bits of the VA are the core address scal would use
    ring_core_addr_       = static_cast<uint32_t>(ring_dev_va_ & 0xFFFFFFFFull);
    ecb_area_             = host_ + ring_size_;
    ecb_area_size_        = map_size_ - ring_size_;
    ecb_area_core_addr_   = ring_core_addr_ + ring_size_;

    // h798/h799 — host_shared apertures. LIST_AREA moves ONLY the ECB-list area
    // (region 9, the window h788 A4 proved fetchable), ring untouched; CCB_AREA
    // moves the WHOLE 128 KB buffer (ring + lists) so the FW DMAs the launch
    // program from region 9 rather than region 10. Both need scal_init
    // (GGML_GAUDI_SCAL_OPERANDS=1); absent that we keep the default and WARN
    // (never fail init). CCB_AREA takes precedence over LIST_AREA.
    if (ccb_area_host_shared_on() || list_area_host_shared_on()) {
#if defined(__unix__) || defined(__APPLE__)
        const bool     ccb   = ccb_area_host_shared_on();
        const uint64_t bytes = ccb ? map_size_ : CCB_MIN_SIZE;  // 128 KB (ring+list) or 64 KB (list)
        const char *   knob  = ccb ? "GGML_GAUDI_CCB_AREA" : "GGML_GAUDI_LIST_AREA";
        hlthunk_session * sess = gaudi_session_peek(fd_);
        scal_operands *   ops  = sess != nullptr ? sess->scal() : nullptr;
        void *            sh   = ops != nullptr ? ops->scal_handle() : nullptr;
        void *            lib  = dlopen("libscal.so", RTLD_NOW | RTLD_GLOBAL);
        auto sym = [lib](const char * n) -> void * { return lib != nullptr ? dlsym(lib, n) : nullptr; };
        auto get_pool  = (int (*)(void *, const char *, void **)) sym("scal_get_pool_handle_by_name");
        auto alloc_buf = (int (*)(void *, uint64_t, void **)) sym("scal_allocate_buffer");
        auto buf_info  = (int (*)(void *, void *)) sym("scal_buffer_get_info");
        auto free_buf  = (int (*)(void *)) sym("scal_free_buffer");
        // scal_buffer_info layout (scal.h:176-182), redeclared here so this
        // pre-namespace function can read it before scal_buffer_info_c exists.
        struct { void * pool; uint32_t core_address; void * host_address; uint64_t device_address; } bi {};
        void * hp  = nullptr;
        void * buf = nullptr;
        const bool ok =
            sh != nullptr && get_pool != nullptr && alloc_buf != nullptr && buf_info != nullptr &&
            free_buf != nullptr && get_pool(sh, "host_shared", &hp) == 0 && hp != nullptr &&
            alloc_buf(hp, bytes, &buf) == 0 && buf != nullptr && buf_info(buf, &bi) == 0 &&
            bi.host_address != nullptr && bi.core_address != 0;
        if (ok) {
            memset(bi.host_address, 0, bytes);
            if (ccb) {
                // ring_ becomes the scal buffer; ecb_area_ its second half. The
                // ring no longer lives in the hlthunk host map (ring_dev_va_ is
                // left set only so teardown unmaps it); ring_core_addr_ is now
                // region 9, which the FW's CCB DMA can read.
                ring_               = static_cast<uint8_t *>(bi.host_address);
                ring_core_addr_     = bi.core_address;
                ecb_area_           = ring_ + ring_size_;
                ecb_area_size_      = bytes - ring_size_;
                ecb_area_core_addr_ = bi.core_address + ring_size_;
            } else {
                ecb_area_           = static_cast<uint8_t *>(bi.host_address);
                ecb_area_size_      = CCB_MIN_SIZE;  // == kScalCcbBytes (64 KB)
                ecb_area_core_addr_ = bi.core_address;
            }
            ecb_list_buf_         = buf;
            ecb_list_free_        = free_buf;
            ecb_list_host_shared_ = true;
        } else {
            GGML_LOG_WARN("ggml-gaudi: scal-stream: %s=host_shared but the scal host_shared window "
                          "is unavailable (set GGML_GAUDI_SCAL_OPERANDS=1) — keeping the host-map default\n", knob);
        }
#else
        GGML_LOG_WARN("ggml-gaudi: scal-stream: host_shared aperture ignored on this host\n");
#endif
    }

    pi_                   = 0;
    ready_                = true;

    refresh_fw();
    GGML_LOG_DEBUG("ggml-gaudi: scal-stream: fd %d ready (ring va 0x%llx core 0x%x, ecb_area=%s core 0x%x)\n",
                   fd_, (unsigned long long) ring_dev_va_, ring_core_addr_,
                   ecb_list_host_shared_ ? "host_shared" : "host_map", ecb_area_core_addr_);
    return true;
}

void scal_stream::teardown() {
    if (registered_) {
        unregister_ring();
    }
    if (ring_dev_va_ != 0) {
        hlthunk_memory_unmap(fd_, ring_dev_va_);
        ring_dev_va_ = 0;
    }
    if (host_ != nullptr) {
        free(host_);
        host_ = nullptr;
    }
    // h798 — reclaim the host_shared ECB-list buffer while scal is still alive:
    // a scal_free_buffer after scal_destroy is UB. The shim clears the session's
    // scal pointer in the device dtor before scal_destroy, so a null scal() here
    // means skip the free (as scal_copy/scal_mme_stream do — the pool dies with
    // the context). No-op on the shipped path (both fields stay null).
    if (ecb_list_buf_ != nullptr) {
        hlthunk_session * sess = gaudi_session_peek(fd_);
        if (ecb_list_free_ != nullptr && sess != nullptr && sess->scal() != nullptr) {
            ecb_list_free_(ecb_list_buf_);
        }
        ecb_list_buf_         = nullptr;
        ecb_list_host_shared_ = false;
    }
    // h1317 Item 2: reclaim the scal-DRAM list home on the same rule — free it
    // while the shim (and therefore scal) is alive; when the session has already
    // been erased from the cache (the device dtor's gaudi_session_release), skip
    // the free and let scal_destroy reclaim the whole pool. Never free after
    // scal_destroy (UB).
    if (list_home_buf_ != nullptr) {
        hlthunk_session * sess = gaudi_session_peek(fd_);
        scal_operands *   ops  = sess != nullptr ? sess->scal() : nullptr;
        if (ops != nullptr) {
            ops->free(list_home_buf_);
        }
        list_home_buf_   = nullptr;
        list_home_va_    = 0;
        list_home_core_  = 0;
        list_home_bytes_ = 0;
    }
    // h1317: reclaim the vendor compute0 route state (its 64 KiB host_shared
    // command buffer) on the same rule — free while the shim (scal) is alive,
    // skip when the session has already been erased; never free after
    // scal_destroy.
    vendor_teardown();
    ring_ = nullptr;
    ecb_area_ = nullptr;
#if defined(__unix__) || defined(__APPLE__)
    // under the stub the "blocks" are the stub's own memory, not mappings
    if (!gaudi_hlthunk_is_stub()) {
        if (dccm_ != nullptr) {
            munmap(dccm_, dccm_size_);
        }
        if (acp_ != nullptr) {
            munmap(acp_, acp_size_);
        }
    }
    dccm_ = nullptr;
    acp_  = nullptr;
#endif
    if (debug_held_) {
        if (dbg_ != nullptr) {
            dbg_->release(fd_);  // the owner's holder, alive by member order
        }
        debug_held_ = false;
    }
    ready_ = false;
}

bool scal_stream::read_dccm(uint32_t offset, void * dst, uint32_t size) const {
    if (!ready_ || dccm_ == nullptr || dst == nullptr || offset + size > dccm_size_) {
        return false;
    }
    memcpy(dst, dccm_ + offset, size);
    return true;
}

bool scal_stream::write_dccm32(uint32_t offset, uint32_t value) {
    if (!ready_ || dccm_ == nullptr || offset + 4 > dccm_size_) {
        return false;
    }
    memcpy(dccm_ + offset, &value, sizeof(value));
    return true;
}

bool scal_stream::read_acp(uint32_t offset, uint32_t * value) const {
    if (acp_ == nullptr || value == nullptr || acp_size_ < 4 || offset + 4 > acp_size_) {
        return false;
    }
    memcpy(value, acp_ + offset, sizeof(*value));
    return true;
}

bool scal_stream::refresh_fw() {
    if (!ready_ || dccm_ == nullptr) {
        return false;
    }
    scal_fw_state & s = fw_;
    s.mapped          = true;
    memcpy(&s.canary, dccm_ + SCHED_REG_CANARY, sizeof(uint32_t));
    memcpy(&s.heartbeat, dccm_ + SCHED_REG_HEARTBEAT, sizeof(uint32_t));
    memcpy(&s.sched_type, dccm_ + SCHED_REG_SCHED_TYPE, sizeof(uint32_t));
    memcpy(&s.last_so_set_alloc_start_id, dccm_ + SCHED_REG_LAST_SOSET, sizeof(uint32_t));
    memcpy(&s.assert_code, dccm_ + SCHED_REG_ASSERT_CODE, sizeof(uint32_t));
    memcpy(&s.exception_code, dccm_ + SCHED_REG_EXCEPTION, sizeof(uint32_t));
    memcpy(&s.checkpoint_index, dccm_ + SCHED_REG_CHECKPOINT_IX, sizeof(uint32_t));
    for (uint32_t i = 0; i < SCHED_ARC_MAX_STREAMS; i++) {
        const uint32_t base = i * CCB_T_DWORDS * 4;
        if (base + CCB_T_DWORDS * 4 > dccm_size_) {
            s.ccb_addr[i] = 0;  // short mapping: no stale values across refreshes
            s.ccb_size[i] = 0;
            continue;
        }
        memcpy(&s.ccb_addr[i], dccm_ + base + CCB_FIELD_ADDR, sizeof(uint32_t));
        memcpy(&s.ccb_size[i], dccm_ + base + CCB_FIELD_SIZE, sizeof(uint32_t));
    }
    return true;
}

bool scal_stream::fw_alive(uint32_t wait_ms) {
    if (!refresh_fw()) {
        return false;
    }
    const uint32_t before = fw_.heartbeat;
#if defined(__unix__) || defined(__APPLE__)
    if (wait_ms != 0) {
        usleep(wait_ms * 1000);
    }
#else
    (void) wait_ms;
#endif
    if (!refresh_fw()) {
        return false;
    }
    return fw_.heartbeat != before;
}

bool scal_stream::register_ring(uint32_t stream_id, std::string * err, uint32_t ring_core, uint32_t ring_bytes) {
    if (!ready_) {
        set_err(err, "ring registration: stream not initialized");
        GGML_LOG_ERROR("ggml-gaudi: scal-stream: %s\n", err != nullptr ? err->c_str() : "ring registration failed");
        return false;
    }
    if (stream_id >= SCHED_ARC_MAX_STREAMS) {
        set_err(err, "ring registration: stream id out of range");
        GGML_LOG_ERROR("ggml-gaudi: scal-stream: %s (id %u)\n", err != nullptr ? err->c_str() : "ring registration failed",
                       stream_id);
        return false;
    }
    const uint32_t base   = stream_id * CCB_T_DWORDS * 4;
    const uint32_t core   = ring_core != 0 ? ring_core : ring_core_addr_;
    const uint32_t bytes  = ring_bytes != 0 ? ring_bytes : ring_size_;
    // ccb_addr is a core (32-bit) address; ccb_size must be a power of two
    // between 2^16 and 2^24 (scal setStreamBuffer). The ctxt dword is the FW's
    // per-stream context offset (h301: 0x55a0 + id*0x38) — scal never writes
    // it, so leave it alone rather than clobbering FW state (h308).
    if (!write_dccm32(base + CCB_FIELD_ADDR, core) || !write_dccm32(base + CCB_FIELD_SIZE, bytes)) {
        set_err(err, "ring registration: ccb write past the DCCM mapping");
        GGML_LOG_ERROR("ggml-gaudi: scal-stream: %s (base 0x%x, dccm 0x%x B)\n",
                       err != nullptr ? err->c_str() : "ring registration failed", base, dccm_size_);
        return false;
    }
    stream_id_  = stream_id;
    pi_         = 0;
    registered_ = true;
    refresh_fw();
    if (fw_.ccb_addr[stream_id] != core || fw_.ccb_size[stream_id] != bytes) {
        GGML_LOG_WARN("ggml-gaudi: scal-stream: ccb[%u] readback 0x%x/%u (wrote 0x%x/%u)\n", stream_id,
                      fw_.ccb_addr[stream_id], fw_.ccb_size[stream_id], core, bytes);
    }
    GGML_LOG_DEBUG("ggml-gaudi: scal-stream: stream %u registered at core 0x%x (%u bytes)\n", stream_id, core, bytes);
    return true;
}

void scal_stream::unregister_ring() {
    if (dccm_ != nullptr) {
        const uint32_t base = stream_id_ * CCB_T_DWORDS * 4;
        write_dccm32(base + CCB_FIELD_ADDR, 0);
        write_dccm32(base + CCB_FIELD_SIZE, 0);
        write_dccm32(base + CCB_FIELD_CTXT, 0);
    }
    registered_ = false;
}

bool scal_stream::activate_fw(std::string * err) {
    if (!ready_) {
        set_err(err, "stream not initialized");
        return false;
    }
    if (!write_dccm32(SCHED_REG_CANARY, SCAL_INIT_COMPLETED)) {
        set_err(err, "canary write failed");
        return false;
    }
    refresh_fw();
    if (!fw_.init_complete()) {
        set_err(err, "canary did not read back as SCAL_INIT_COMPLETED");
        return false;
    }
    return true;
}

void scal_stream::ring_write(uint32_t ring_offset, const void * src, uint32_t size) {
    memcpy(ring_ + ring_offset, src, size);
}

bool scal_stream::doorbell(uint32_t pi_bytes, std::string * err) {
    if (acp_ == nullptr || acp_size_ < SCHED_ARC_MAX_STREAMS * 4) {
        set_err(err, "ACP block not mapped — no PI doorbell");
        return false;
    }
    // PI is expressed in ring units: (pi % ring_size) / (ring_size >> 16),
    // which is plain bytes for a 64 KB ring (scal streamSubmit).
    const uint32_t unit  = ccb_pi_unit(ring_size_);
    const uint32_t value = (pi_bytes % ring_size_) / (unit == 0 ? 1 : unit);
    put_u32(acp_, acp_pi_block_offset(stream_id_), value);
    return true;
}

bool scal_stream::submit_packet(const void * pkt, uint32_t size, std::string * err) {
    if (!ready_ || !registered_) {
        set_err(err, "stream not registered");
        return false;
    }
    if (pkt == nullptr || size == 0 || (size & 3) != 0) {
        set_err(err, "packet must be a non-empty dword multiple");
        return false;
    }
    if (size > SCHED_ARC_CCB_STREAM_BUFF_SIZE) {
        set_err(err, "packet larger than one FW stream window");
        return false;
    }

    uint32_t offset = pi_ % ring_size_;
    // the FW DMAs the ring in SCHED_ARC_CCB_STREAM_BUFF_SIZE windows; a
    // command may not straddle one — pad with a sched NOP to the boundary
    if (offset % SCHED_ARC_CCB_STREAM_BUFF_SIZE + size > SCHED_ARC_CCB_STREAM_BUFF_SIZE) {
        const uint32_t pad = SCHED_ARC_CCB_STREAM_BUFF_SIZE - offset % SCHED_ARC_CCB_STREAM_BUFF_SIZE;
        uint8_t        nop[SCHED_ARC_CCB_STREAM_BUFF_SIZE] = {};
        put_u32(nop, 0, sched_nop_word((pad - 4) / 4));
        ring_write(offset, nop, pad);
        pi_ += pad;
        offset = pi_ % ring_size_;
    }
    // ring_size is a multiple of the window size, and the packet fits inside
    // its window, so it can never wrap the ring end
    ring_write(offset, pkt, size);
    pi_ += size;

    GGML_LOG_DEBUG("ggml-gaudi: scal-stream: submit %u bytes at 0x%x (pi %u)\n", size, offset, pi_);
    return doorbell(pi_, err);
}

// h1317 Item 2: the scal-DRAM home for a pass's static lists. The card proved a
// TPC static list in the stream's ECB area is never fetched (U1: SOB 0 -> 0, no
// fault), while the same bytes in a scal DRAM image retire (U0). Allocate once
// per fd from the operand shim's `hbm_shared` pool (region 5) and expose both
// the device VA (the staging copy's destination) and the core address (the
// dispatch's list address). `hbm_shared`, not `global_hbm`: the latter is not
// addressable by the cores, so its "core address" is only a pool offset. The
// buffer belongs to this object so teardown() reclaims it while scal is alive.
bool scal_stream::list_home(uint32_t bytes, uint64_t * va, uint32_t * core, std::string * err) {
    if (va != nullptr) {
        *va = 0;
    }
    if (core != nullptr) {
        *core = 0;
    }
    if (bytes == 0 || (bytes & 0xFFu) != 0) {
        set_err(err, "list home: size must be a non-zero multiple of 256 bytes");
        GGML_LOG_ERROR("ggml-gaudi: scal-stream: %s (%u B)\n",
                       err != nullptr ? err->c_str() : "list home size", bytes);
        return false;
    }
    if (list_home_buf_ != nullptr) {
        if (bytes > list_home_bytes_) {
            set_err(err, "list home: the per-fd buffer is smaller than this pass needs");
            GGML_LOG_ERROR("ggml-gaudi: scal-stream: %s (%u B asked, %u B held)\n",
                           err != nullptr ? err->c_str() : "list home too small", bytes, list_home_bytes_);
            return false;
        }
        if (va != nullptr) {
            *va = list_home_va_;
        }
        if (core != nullptr) {
            *core = list_home_core_;
        }
        return true;
    }

    // The shim is the per-fd device owner of scal's pools (scal_init must have
    // run — GGML_GAUDI_SCAL_OPERANDS). Refuse by name rather than falling back
    // to the ECB area, the known-broken home.
    hlthunk_session * sess = gaudi_session_peek(fd_);
    scal_operands *   ops  = sess != nullptr ? sess->scal() : nullptr;
    if (ops == nullptr) {
        set_err(err, "list home: the scal operand shim is unavailable (set GGML_GAUDI_SCAL_OPERANDS=1 so "
                     "scal_init runs); refusing rather than using the ECB area");
        GGML_LOG_ERROR("ggml-gaudi: scal-stream: %s\n",
                       err != nullptr ? err->c_str() : "list home: no operand shim");
        return false;
    }

    uint64_t dev_va = 0;
    // region 5: the pool the card proved core-addressable (U0, core 0x52019000).
    void * buf = ops->alloc(scal_operands::pool::hbm_shared, bytes, &dev_va, "scal-pass-lists");
    if (buf == nullptr || dev_va == 0) {
        set_err(err, "list home: allocating the scal-DRAM list buffer failed");
        GGML_LOG_ERROR("ggml-gaudi: scal-stream: %s (%u B from hbm_shared)\n",
                       err != nullptr ? err->c_str() : "list home allocation failed", bytes);
        return false;
    }
    uint32_t core_addr = 0;
    if (!ops->buffer_core_address(buf, &core_addr) || core_addr == 0) {
        ops->free(buf);
        set_err(err, "list home: scal did not report a core address for the list buffer");
        GGML_LOG_ERROR("ggml-gaudi: scal-stream: %s\n",
                       err != nullptr ? err->c_str() : "list home: no core address");
        return false;
    }
    if ((core_addr & 0xFFu) != 0) {
        ops->free(buf);
        set_err(err, "list home: the core address is not 256-byte aligned");
        GGML_LOG_ERROR("ggml-gaudi: scal-stream: %s (0x%x)\n",
                       err != nullptr ? err->c_str() : "list home: unaligned core address", core_addr);
        return false;
    }

    list_home_buf_   = buf;
    list_home_va_    = dev_va;
    list_home_core_  = core_addr;
    list_home_bytes_ = bytes;
    GGML_LOG_INFO("ggml-gaudi: scal-stream: list home ready (va 0x%llx core 0x%08x, %u B)\n",
                  (unsigned long long) list_home_va_, list_home_core_, list_home_bytes_);
    if (va != nullptr) {
        *va = list_home_va_;
    }
    if (core != nullptr) {
        *core = list_home_core_;
    }
    return true;
}

// ---------------------------------------------------------------------------
// transport-routing dispatch
// ---------------------------------------------------------------------------

namespace {

// h626 arm S: the ring's stream id is a variable. `CCB_DEFAULT_STREAM_ID = 31`
// is a legal index in the FW's 32-entry ccb[] table, but the Gaudi2 config only
// instantiates ids 0..14 on compute_media_scheduler (scal/configs/gaudi2/
// default.json:456-518), so there is no ccb[31] for the FW to stage — the PI
// write is accepted and nothing is fetched. This lets a run name an *instantiated*
// stream instead. Opt-in and absent/empty by default, so the shipped program and
// every existing byte are unchanged.
static uint32_t ring_stream_id() {
    const char * v = knob_getenv("GGML_GAUDI_MME_STREAM");
    if (v != nullptr && v[0] != '\0') {
        char *              end = nullptr;
        const unsigned long id  = std::strtoul(v, &end, 0);
        if (end != v && id < SCHED_ARC_MAX_STREAMS) {
            return (uint32_t) id;
        }
        GGML_LOG_WARN("ggml-gaudi: scal-stream: ignoring GGML_GAUDI_MME_STREAM='%s' (need 0..%u)\n", v,
                      SCHED_ARC_MAX_STREAMS - 1);
    }
    return CCB_DEFAULT_STREAM_ID;
}

// The fields one ccb-ring dispatch needs. `target_value == 0` = no barrier
// packets (today's TPC program); otherwise the ALLOC/DISPATCH barrier pair is
// spliced in with `engine_group` as its only group.
struct ecb_dispatch_cfg {
    uint64_t cb_dev_va        = 0;
    uint32_t cb_size          = 0;
    uint32_t cpu              = CPU_ID_INVALID;
    uint32_t group            = ecb::SCHED_GROUP_NONE;
    uint32_t target_value     = 0;
    uint32_t cmpt_group_index = 0;
    uint32_t recipe_base_index = RECIPE_IDX_PATCHING;
    uint32_t recipe_base_offset = 0;
    // The static descriptor's cpu_index is group-relative (0..N-1, 0xFE = all,
    // 0xFF = ignored), NOT the engine ARC cpu id `cpu` above. The legacy TPC
    // path keeps its historical value (`cpu`) so its bytes do not move; the
    // raw form supplies its own.
    uint32_t static_cpu_index = 0xFFFFFFFFu;  // unset -> use `cpu` (legacy form)
    // h586 — the MME's two-chunk carrier (§11.108). 0 keeps today's one 128-B
    // static chunk byte for byte; 2 publishes two 256-B chunks, each one
    // STATIC_DESC_V2 tagged cpu_index 0 / 1, pointing at recipe_base_offset and
    // recipe_base_offset + 0x400 (CB at +0x820 / +0xC20).
    uint32_t static_chunks = 0;
    uint32_t static_ecb_list_eng_offset_chunks = 0;
    uint32_t single_static_chunk = ecb::SSC_DERIVE;
};

// h772 — map the launcher's raw dispatch into the ccb-ring cfg. Shared by BOTH
// transports (our ring and scal compute0) so the program bytes are the ONE
// variable in this lane: the same qid->group check and the same field copy.
bool raw_to_cfg(const gaudi_raw_dispatch & raw, ecb_dispatch_cfg * cfg) {
    if (raw.present == 0 || cfg == nullptr) {
        return false;
    }
    const uint32_t cpu   = gaudi2_queue_to_arc_cpu(raw.qid);
    const uint32_t group = ecb::sched_group_for_arc_cpu(cpu);
    if (cpu == GAUDI2_ARC_CPU_INVALID || group == ecb::SCHED_GROUP_NONE) {
        GGML_LOG_ERROR("ggml-gaudi: scal-stream: raw qid %u is not a TPC/MME launch queue\n", raw.qid);
        return false;
    }
    if (raw.engine_group != group) {
        GGML_LOG_ERROR("ggml-gaudi: scal-stream: raw qid %u maps to group %u, contract says %u\n", raw.qid, group,
                       raw.engine_group);
        return false;
    }
    if (raw.recipe_base_index > 7 || raw.cb_bytes == 0) {
        GGML_LOG_ERROR("ggml-gaudi: scal-stream: raw form out of range (index %u, cb %u B)\n",
                       raw.recipe_base_index, raw.cb_bytes);
        return false;
    }
    ecb_dispatch_cfg out;
    out.cb_dev_va                         = raw.cb_dev_va;
    out.cb_size                           = raw.cb_bytes;
    out.cpu                               = cpu;
    out.group                             = group;
    out.target_value                      = raw.target_value;
    out.cmpt_group_index                  = raw.cmpt_group_index;
    out.recipe_base_index                 = raw.recipe_base_index;
    out.recipe_base_offset                = raw.recipe_base_offset;
    out.static_cpu_index                  = raw.cpu_index;
    out.static_chunks                     = raw.static_chunks;
    out.static_ecb_list_eng_offset_chunks = raw.static_ecb_list_eng_offset_chunks;
    out.single_static_chunk               = raw.single_static_chunk;
    *cfg = out;
    return true;
}

// h772 — build the ECB lists into [area, area+area_size) whose core address
// starts at `area_core`, and the launch program into `program`. BOTH transports
// submit these exact bytes; only the ring they land in differs. Returns the
// program byte count (0 on failure). This is the old dispatch_ecb_stream build
// body moved verbatim (return false == return 0), so the our-ring path is
// byte-identical.
uint32_t build_launch(const ecb_dispatch_cfg & c, uint8_t * area, uint32_t area_size, uint32_t area_core,
                      uint8_t * program, uint32_t program_capacity) {
    // the pair sits in the ECB area: dynamic list first, the static list
    // exactly one 256-byte chunk later (the offset field's unit)
    const uint32_t dyn_core  = area_core;
    const uint32_t stat_core = dyn_core + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
    const bool     two_chunk = c.static_chunks >= 2;
    // h616 arm D — the production launch-program SHAPE (the PROGRAM ONLY; the
    // ECB lists stay where the caller put them, in [area, area+area_size)).
    // Absent/empty = today's bytes exactly. "production" = 4 recipe bases over 2
    // groups, an alloc barrier of target 36 over 4 group types, a 4-group
    // dispatch barrier, and two dispatches MME-then-TPC (the second pair is
    // inert: the static list carries ZERO descriptors, so it names no kernel and
    // the TPC CP has nothing to execute). "production-fence" additionally appends
    // Item 2's FENCE_INC_IMMEDIATE + trailing release-only barrier.
    // h772 — scope the alternate program forms to the MME claim. build_launch
    // is shared with EVERY dispatch (the TPC cast included); a global MME_SHAPE=e1
    // would make the cast's dispatch return 0 (`!two_chunk`) and break it before
    // the MME runs. Only the MME engine group may see an alternate program; every
    // other group reads the shipped default. Env-gated, so OFF (unset/empty) is
    // byte-identical (shape_env stays nullptr either way when the env is unset).
    const bool   shape_ok         = c.group == SCHED_GROUP_MME_COMPUTE;
    const char * shape_env        = shape_ok ? knob_getenv("GGML_GAUDI_MME_SHAPE") : nullptr;
    const bool   shape_production = shape_env != nullptr &&
                                  (std::strcmp(shape_env, "production") == 0 ||
                                   std::strcmp(shape_env, "production-fence") == 0);
    const bool   shape_fence = shape_env != nullptr && std::strcmp(shape_env, "production-fence") == 0;
    // h627 — the E1 launch-program form (§11.104.1): the two-chunk, two-engine
    // MME carrier's proven packet sequence (h495 append_launch_formA / h402
    // append_launch). Opt-in only; absent/empty leaves every byte unchanged.
    const bool   shape_e1 = shape_env != nullptr && std::strcmp(shape_env, "e1") == 0;
    if (two_chunk) {
        // h586: the MME pair — two 256-B static chunks, one descriptor each,
        // chunk 0 tagged cpu_index 0 at recipe_base_offset (CB +0x820) and
        // chunk 1 tagged cpu_index 1 at +0x400 (CB +0xC20). The dynamic list
        // is the 256-B shell; the dispatch carries single_static_chunk = 1 and
        // static_ecb_list_eng_offset = 1 (256-B units), the vendor pair.
        if (area_size < 3 * STATIC_COMPUTE_ECB_LIST_BUFF_SIZE) {
            GGML_LOG_ERROR("ggml-gaudi: scal-stream: ECB area too small for the two-chunk carrier (%u B)\n",
                           area_size);
            return false;
        }
        if (ecb::build_dynamic_ecb_list_2chunk(area, area_size) == 0) {
            return false;
        }
        // h817/h824 — the static descriptor's word0 command nibble. The
        // vendored header spells byte 5 "ECB_CMD_SFG", but that is the OLD
        // enum: the FW the card runs inserts SCHED_DMA_V2=4 and shifts the
        // rest, so nibble 5 is STATIC_DESC_V2 ("push a descriptor buffer") —
        // the byte every card-proven MME carrier emits (h336's golden, h495's
        // hard-forced `(w0&~0xF)|5`, the captured h383_base.bin static chunk,
        // and the vendor list that computed bit-exact 1536.0, §11.95).
        // GGML_GAUDI_MME_STATIC_OPCODE =sfg|5 selects 5 (kStaticDescV2Fw, the
        // shipped carrier); =6|sfg6 selects 6 (kSfgFw = the FW's SFG), the
        // negative control that must NOT execute; unset/any other => 4 (the
        // old-enum static-desc byte, the byte-identical shipped default).
        const char * sfg  = knob_getenv("GGML_GAUDI_MME_STATIC_OPCODE");
        const bool   sel5 = sfg != nullptr && (std::strcmp(sfg, "sfg") == 0 || std::strcmp(sfg, "5") == 0);
        const bool   sel6 = sfg != nullptr && (std::strcmp(sfg, "sfg6") == 0 || std::strcmp(sfg, "6") == 0);
        const uint32_t static_op = sel6   ? ecb::kSfgFw
                                 : sel5   ? ecb::kStaticDescV2Fw
                                          : ggml::gaudi::ECB_CMD_STATIC_DESC_V2;
        if (ecb::build_static_pair_2chunk(area + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE,
                                          area_size - STATIC_COMPUTE_ECB_LIST_BUFF_SIZE, c.cb_size,
                                          c.recipe_base_index, c.recipe_base_offset, static_op) == 0) {
            return false;
        }
    } else {
        if (ecb::build_dynamic_ecb_list(area, area_size) == 0) {
            return false;
        }
        const ecb::static_desc desc = { c.cb_size, c.recipe_base_index, c.recipe_base_offset,
                                        c.static_cpu_index != 0xFFFFFFFFu ? c.static_cpu_index : c.cpu };
        if (ecb::build_static_ecb_list(area + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE,
                                       area_size - STATIC_COMPUTE_ECB_LIST_BUFF_SIZE, &desc, 1) == 0) {
            return false;
        }
    }

    // h616 arm D — the second (TPC) dynamic/static pair, in the SAME ECB area,
    // past the 512-B two-chunk MME static pair: dyn @ +0x400, stat @ +0x500.
    // The static list carries ZERO descriptors (LIST_SIZE + NOP only) so it is
    // inert; the dynamic list is the plain 128-B header.
    uint32_t dyn2_core  = 0;
    uint32_t stat2_core = 0;
    if (shape_production) {
        if (area_size < 6 * STATIC_COMPUTE_ECB_LIST_BUFF_SIZE) {
            GGML_LOG_ERROR("ggml-gaudi: scal-stream: ECB area too small for the production shape (%u B)\n",
                           area_size);
            return false;
        }
        uint8_t *      area2       = area + 4 * STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
        const uint32_t area2_bytes = area_size - 4 * STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
        if (ecb::build_dynamic_ecb_list(area2, area2_bytes) == 0 ||
            ecb::build_static_ecb_list(area2 + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE,
                                       area2_bytes - STATIC_COMPUTE_ECB_LIST_BUFF_SIZE, nullptr, 0) == 0) {
            return false;
        }
        dyn2_core  = dyn_core + 4 * STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
        stat2_core = dyn2_core + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
    }

    ecb::compute_launch launch = {};
    launch.recipe_base            = c.cb_dev_va - c.recipe_base_offset;
    launch.recipe_base_index      = c.recipe_base_index;
    launch.engine_group           = c.group;
    launch.dynamic_list_core_addr = dyn_core;
    launch.static_list_core_addr  = stat_core;
    launch.static_list_bytes      = two_chunk ? 2 * STATIC_COMPUTE_ECB_LIST_BUFF_SIZE : ECB_CHUNK_SIZE;
    launch.dynamic_list_bytes     = two_chunk ? ecb::DYNAMIC_LIST_SIZE_2CHUNK : ecb::DYNAMIC_LIST_SIZE;
    launch.static_ecb_list_eng_offset_chunks = c.static_ecb_list_eng_offset_chunks;
    launch.single_static_chunk               = c.single_static_chunk;
    if (c.target_value != 0) {
        // scal's AddAllocBarrierForLaunch + AddDispatchBarrier: the count is
        // the stream's engine total (MME 5 = 2 engines x 2 signals +
        // force_order; TPC 25 = 24 engines + force_order), the SO set is
        // allocated and released in the same packet, and the dispatch barrier
        // carries no watchdog (production's TDR value is not ours).
        launch.barriers.present                        = 1;
        launch.barriers.alloc.comp_group_index         = c.cmpt_group_index;
        launch.barriers.alloc.target_value             = c.target_value;
        launch.barriers.alloc.rel_so_set               = 1;
        launch.barriers.alloc.allocate_so_set          = 1;
        launch.barriers.alloc.num_engine_group_type    = 1;
        launch.barriers.alloc.engine_group_type[0]     = c.group;
        launch.barriers.dispatch.num_engine_group_type = 1;
        launch.barriers.dispatch.engine_group_type[0]  = c.group;
    }

    if (shape_production) {
        // arm D overrides the seam's target-5 / one-group barriers with
        // production's: alloc target 36 over the four engine-group types
        // {0,1,2,3}, a 4-group dispatch barrier, and the second (TPC) pair.
        launch.barriers.present                        = 1;
        launch.barriers.alloc.comp_group_index         = c.cmpt_group_index;
        launch.barriers.alloc.target_value             = 36;
        launch.barriers.alloc.rel_so_set               = 1;
        launch.barriers.alloc.allocate_so_set          = 1;
        launch.barriers.alloc.num_engine_group_type    = 4;
        launch.barriers.dispatch.num_engine_group_type = 4;
        for (uint32_t i = 0; i < 4; ++i) {
            launch.barriers.alloc.engine_group_type[i]    = (uint8_t) i;
            launch.barriers.dispatch.engine_group_type[i] = (uint8_t) i;
        }
        launch.production.present                = 1;
        launch.production.engine_group           = SCHED_GROUP_TPC_COMPUTE;
        launch.production.dynamic_list_core_addr = dyn2_core;
        launch.production.static_list_core_addr  = stat2_core;
        launch.production.static_list_bytes      = ECB_CHUNK_SIZE;
        launch.production.dynamic_list_bytes     = ecb::DYNAMIC_LIST_SIZE;
    }

    if (shape_e1) {
        // h627 — the E1 form needs the two-chunk, two-engine carrier the recipe
        // was proven on. The program owns its barrier packets (a (rel=0,
        // alloc=1) alloc barrier, FENCE_INC, and a release-only barrier), so
        // the seam's target/one-group barrier config is overwritten with the
        // E1 lifecycle; the CG index and target come from the caller.
        if (!two_chunk || c.target_value == 0) {
            GGML_LOG_ERROR("ggml-gaudi: scal-stream: MME_SHAPE=e1 needs the two-chunk carrier and a barrier "
                           "target (chunks %u, target %u)\n",
                           c.static_chunks, c.target_value);
            return false;
        }
        launch.e1.present              = 1;
        launch.e1.recipe_base2         = launch.recipe_base;
        launch.e1.recipe_base_index2   = RECIPE_IDX_DYNAMIC;  // 2 = ARC_FW_IDX_DYNAMIC_ADDR_BASE
        launch.e1.release_cg_index     = c.cmpt_group_index;
        launch.e1.release_target_value = c.target_value;
        launch.barriers.present                    = 1;
        launch.barriers.alloc.comp_group_index     = c.cmpt_group_index;
        launch.barriers.alloc.target_value         = c.target_value;
        launch.barriers.alloc.rel_so_set           = 0;  // E1: allocate, never free here
        launch.barriers.alloc.allocate_so_set      = 1;
        launch.barriers.alloc.num_engine_group_type = 1;
        launch.barriers.alloc.engine_group_type[0] = c.group;
        launch.barriers.dispatch.num_engine_group_type = 1;
        launch.barriers.dispatch.engine_group_type[0]  = c.group;
    }

    // The production program is 84 B; the fence arm adds 4 (FENCE_INC) + 12
    // (release-only barrier) = 100 B. The smaller default forms (28 / 76 B)
    // emit exactly their own byte count from this buffer, unchanged. The h627
    // E1 form is 80 B.
    uint32_t       n = ecb::build_compute_launch(program, program_capacity, launch);
    if (n == 0) {
        return false;
    }
    if (shape_fence) {
        // Item 2 (§11.104.1's recipe): SCHED_CMD_FENCE_INC_IMMEDIATE (opcode 4,
        // fence 0) after the dispatch barrier, then the trailing release-only
        // barrier — dword0 0x10800A06 (opcode 6, target 5, rel=1, alloc=0, one
        // MME group), dword2 = the Gaudi3 trailer 1.
        put_u32(program, n, SCHED_CMD_FENCE_INC_IMMEDIATE & 0x1Fu);
        n += 4;
        ecb::alloc_barrier rel{};
        rel.comp_group_index      = 0;
        rel.target_value          = 5;
        rel.rel_so_set            = 1;
        rel.allocate_so_set       = 0;
        rel.num_engine_group_type = 1;
        rel.engine_group_type[0]  = SCHED_GROUP_MME_COMPUTE;
        const uint32_t nr = ecb::build_alloc_barrier_v2(program + n, program_capacity - n, rel);
        if (nr == 0) {
            return false;
        }
        n += nr;
        GGML_LOG_INFO("ggml-gaudi: scal-stream: arm D fence+release appended, program %u B\n", n);
    }
    return n;
}

bool dispatch_ecb_stream(int fd, const ecb_dispatch_cfg & c) {
    if (c.cb_dev_va == 0 || c.cb_size == 0 || c.cb_size > 0x1FFF) {
        GGML_LOG_ERROR("ggml-gaudi: scal-stream: bad ECB (va 0x%llx size %u)\n", (unsigned long long) c.cb_dev_va,
                       c.cb_size);
        return false;
    }
    if (c.cb_dev_va < c.recipe_base_offset) {
        GGML_LOG_ERROR("ggml-gaudi: scal-stream: cb va 0x%llx below recipe offset 0x%x\n",
                       (unsigned long long) c.cb_dev_va, c.recipe_base_offset);
        return false;
    }

    std::string acquire_err;
    scal_stream * ss = scal_stream::acquire(fd, &acquire_err);
    if (ss == nullptr) {
        GGML_LOG_ERROR("ggml-gaudi: scal-stream: stream acquire failed: %s\n",
                       acquire_err.empty() ? "(no reason reported)" : acquire_err.c_str());
        return false;
    }
    if (!ss->registered()) {
        std::string reg_err;
        if (!ss->register_ring(ring_stream_id(), &reg_err)) {
            GGML_LOG_ERROR("ggml-gaudi: scal-stream: ring registration failed: %s\n",
                           reg_err.empty() ? "(no reason reported)" : reg_err.c_str());
            return false;
        }
    }

    uint8_t  program[ecb::LAUNCH_PROGRAM_PRODUCTION_SIZE + 16] = {};
    uint32_t n = build_launch(c, ss->ecb_area(), ss->ecb_area_size(), ss->ecb_area_core_addr(), program,
                              sizeof(program));
    if (n == 0) {
        return false;
    }
    std::string submit_err;
    if (!ss->submit_packet(program, n, &submit_err)) {
        GGML_LOG_ERROR("ggml-gaudi: scal-stream: submit failed: %s\n",
                       submit_err.empty() ? "(no reason reported)" : submit_err.c_str());
        return false;
    }
    return true;
}

}  // namespace

bool gaudi_dispatch_ecb(int fd, uint64_t cb_dev_va, uint32_t cb_size, uint32_t qid) {
    if (gaudi_submit_transport_from_env() != submit_transport::stream) {
        return gaudi_sched_arc_dispatch_ecb(fd, cb_dev_va, cb_size, qid);
    }

    // h292: the group is derived from the queue (qid -> engine ARC -> scal
    // group) instead of being pinned to TPC. The TPC range is unchanged —
    // ARC6..ARC30 including the isolated 25th TPC; the MME engine QMANs
    // (ARC31/32) are now accepted, everything else (PDMA/EDMA/scheduler ARCs)
    // is still rejected. The program itself is today's 28-byte form.
    const uint32_t cpu   = gaudi2_queue_to_arc_cpu(qid);
    const uint32_t group = ecb::sched_group_for_arc_cpu(cpu);
    if (cpu == GAUDI2_ARC_CPU_INVALID || group == ecb::SCHED_GROUP_NONE) {
        GGML_LOG_ERROR("ggml-gaudi: scal-stream: qid %u is not a TPC/MME launch queue\n", qid);
        return false;
    }

    ecb_dispatch_cfg cfg;
    cfg.cb_dev_va = cb_dev_va;
    cfg.cb_size   = cb_size;
    cfg.cpu       = cpu;
    cfg.group     = group;
    return dispatch_ecb_stream(fd, cfg);
}

bool gaudi_dispatch_ecb_raw(int fd, const gaudi_raw_dispatch & raw) {
    if (raw.present == 0) {
        return false;
    }
    // h607 arm B (h606's ladder): the delivery TRANSPORT is a variable. The TPC
    // carrier that executes goes through gaudi_sched_arc_dispatch_ecb; the raw
    // MME form has always used the scal ring at CCB_DEFAULT_STREAM_ID=31. This
    // submits the SAME CB through the sched-arc path — one variable, opt-in
    // only, so the shipped default is unchanged.
    if (const char * t = knob_getenv("GGML_GAUDI_MME_TRANSPORT");
        t != nullptr && std::strcmp(t, "sched") == 0) {
        GGML_LOG_INFO("ggml-gaudi: scal-stream: raw dispatch via sched-arc (arm B) qid %u cb 0x%llx/%u B\n",
                      raw.qid, (unsigned long long) raw.cb_dev_va, raw.cb_bytes);
        return gaudi_sched_arc_dispatch_ecb(fd, raw.cb_dev_va, raw.cb_bytes, raw.qid);
    }
    ecb_dispatch_cfg cfg;
    if (!raw_to_cfg(raw, &cfg)) {
        return false;
    }
    GGML_LOG_INFO("ggml-gaudi: scal-stream: raw dispatch qid %u cpu %u group %u cb 0x%llx/%u B "
                  "target %u static_cpu %u recipe[%u]+0x%x chunks %u eng_offset %u ssc %d\n",
                  raw.qid, cfg.cpu, cfg.group, (unsigned long long) raw.cb_dev_va, raw.cb_bytes, raw.target_value,
                  raw.cpu_index, raw.recipe_base_index, raw.recipe_base_offset, raw.static_chunks,
                  raw.static_ecb_list_eng_offset_chunks,
                  raw.single_static_chunk == ecb::SSC_DERIVE ? -1 : (int) raw.single_static_chunk);
    return dispatch_ecb_stream(fd, cfg);
}

// ===========================================================================
// GGML_GAUDI_SCAL_COPY — a host<->device copy carried by scal's own PDMA.
// Route proven by the vendor (scal_test_pdma.cpp:134-386) and by our h628/h666
// rungs: one `sched_arc_cmd_pdma_batch_transfer_t` chain + one zero-size
// signal_to_cg packet, ONE scal_stream_submit and ONE scal_completion_group_wait
// credit per copy; both operands are scal VAs (a host_shared bounce buffer on
// the host side, the scalar pool VA on the device side). The seam is OFF by
// default; `enabled()` is the only code the OFF path evaluates here.
// ===========================================================================

bool scal_copy::enabled() {
    // OFF when unset, empty, or exactly "0" (compose forwards "" for an unset
    // knob and an A/B can set "0"). Same pattern as the operands seam.
    static const bool on = [] {
        const char * v = knob_getenv("GGML_GAUDI_SCAL_COPY");
        return v != nullptr && v[0] != '\0' && strcmp(v, "0") != 0;
    }();
    return on;
}

#if defined(__unix__) || defined(__APPLE__)

namespace {

// scal C ABI layouts (scal.h:102-182). scal.h is not installed in the image, so
// the ABI is redeclared here exactly as gaudi-scal-operands.cpp and the h295/h628
// probes do. Keep these byte-for-byte with the vendor header.
struct scal_stream_info_c {
    const char * name;
    void *       scheduler_handle;
    unsigned     index;
    unsigned     type;
    unsigned     current_pi;
    void *       control_core_buffer;
    unsigned     submission_alignment;
    unsigned     command_alignment;
    unsigned     priority;
    bool         is_direct_mode;
    uint64_t     fence_counter_address;
};
struct scal_cg_info_c {
    void *   scheduler_handle;
    unsigned index_in_scheduler;
    unsigned dcore;
    unsigned sos_base;
    unsigned sos_num;
    unsigned long_so_dcore;
    unsigned long_so_index;
    uint64_t current_value;
    bool     force_order;
    unsigned num_slave_schedulers;
    void *   slave_schedulers[5];  // MAX_SLAVES_PER_CQ
    unsigned index_in_slave_schedulers[5];
};
struct scal_buffer_info_c {
    void *   pool;
    uint32_t core_address;
    void *   host_address;
    uint64_t device_address;
};
// sched_arc_cmd_pdma_batch_transfer_t (36 B): the SIZE comes FIRST, then src,
// then dst (gaudi2_arc_sched_packets.h:432-445; the h274 field-order trap).
struct scal_pdma_pkt_c {
    uint32_t d0;        // opcode:5 | engine_group:4 | wd:1 | signal_to_cg:1
    uint32_t d1;        // batch_count at bits 18-20
    uint32_t pay_data;
    uint32_t pay_addr;
    uint32_t transfer_size;
    uint64_t src_addr;
    uint64_t dst_addr;
} __attribute__ ((aligned(4), __packed__));
static_assert(sizeof(scal_pdma_pkt_c) == 36, "PDMA batch packet is 36 B");

constexpr uint32_t kScalCcbBytes      = 0x10000;   // 64 KB command buffer (the rungs')
constexpr size_t   kScalCopyMaxChunk  = 4u << 20;  // one credit per <= 4 MiB chunk
constexpr uint64_t kScalCopyTimeoutUs = 5000000;   // 5 s, the rungs' budget

}  // namespace

// ---------------------------------------------------------------------------
// h1317: the vendor compute0 submit route (GGML_GAUDI_SCAL_PASS_ROUTE=vendor).
// The card proved the raw ccb ring does not deliver the pass's barrier-less TPC
// program (§11.213 U7), while scal_stream_submit on compute0 retires it
// (§11.206/§11.209 U0–U3, §11.212 U6). This mirrors scal_copy / scal_mme_stream's
// proven open shape: the vendor ABI, ONE host_shared 64 KiB command buffer bound
// once, and a submit at the cumulative pi.
// ---------------------------------------------------------------------------
struct scal_vendor_route {
    void *    sh  = nullptr;   // scal_handle_t (borrowed from the operands shim)
    void *    hp  = nullptr;   // host_shared scal_pool_handle_t
    void *    st  = nullptr;   // scal compute0 stream handle
    void *    ccb = nullptr;   // the 64 KiB command buffer
    uint8_t * host          = nullptr;  // its host address
    uint32_t  core_address  = 0;
    uint32_t  cmd_align     = 0;  // scal_stream_info_t.command_alignment
    uint32_t  sub_align     = 0;  // scal_stream_info_t.submission_alignment
    uint64_t  off           = 0;  // cumulative published bytes (pi)
    int (*free_buf)(void *) = nullptr;
    int (*setbuf)(void *, void *) = nullptr;
    int (*submit)(void *, unsigned, unsigned) = nullptr;
};

void scal_stream::vendor_teardown() {
    if (vendor_ == nullptr) {
        return;
    }
    // Free while scal is alive. The device dtor clears the session's scal pointer
    // before scal_destroy, so a null scal() means skip the free (the same rule
    // list_home_buf_ follows — the pool dies with the context).
    if (vendor_->ccb != nullptr && vendor_->free_buf != nullptr) {
        hlthunk_session * sess = gaudi_session_peek(fd_);
        if (sess != nullptr && sess->scal() != nullptr) {
            vendor_->free_buf(vendor_->ccb);
        }
    }
    delete vendor_;
    vendor_ = nullptr;
}

bool scal_stream::submit_vendor_program(const void * program, uint32_t program_bytes, std::string * err) {
    if (!ready_) {
        set_err(err, "vendor route: the scal stream is not initialized");
        return false;
    }
    if (program == nullptr || program_bytes == 0 || (program_bytes & 3) != 0) {
        set_err(err, "vendor route: program must be a non-empty dword multiple");
        return false;
    }
    // The scal handle is borrowed from the per-fd operand shim (scal_init runs
    // under GGML_GAUDI_SCAL_OPERANDS). Refuse by name, never fall back.
    hlthunk_session * sess = gaudi_session_peek(fd_);
    scal_operands *   ops  = sess != nullptr ? sess->scal() : nullptr;
    void *            sh   = ops != nullptr ? ops->scal_handle() : nullptr;
    if (sh == nullptr) {
        set_err(err, "vendor route needs the scal operand shim (set GGML_GAUDI_SCAL_OPERANDS=1 so scal_init runs)");
        return false;
    }

    if (vendor_ == nullptr) {
        void * lib = dlopen("libscal.so", RTLD_NOW | RTLD_GLOBAL);
        if (lib == nullptr) {
            set_err(err, "vendor route: libscal.so not loadable");
            return false;
        }
        std::unique_ptr<scal_vendor_route> v(new scal_vendor_route());
        v->sh = sh;
        auto sym = [&](const char * n) -> void * { return dlsym(lib, n); };
        auto alloc_buf   = (int (*)(void *, uint64_t, void **)) sym("scal_allocate_buffer");
        auto buf_info    = (int (*)(void *, scal_buffer_info_c *)) sym("scal_buffer_get_info");
        auto get_stream  = (int (*)(void *, const char *, void **)) sym("scal_get_stream_handle_by_name");
        auto stream_info = (int (*)(void *, scal_stream_info_c *)) sym("scal_stream_get_info");
        auto get_pool    = (int (*)(void *, const char *, void **)) sym("scal_get_pool_handle_by_name");
        v->free_buf      = (decltype(v->free_buf)) sym("scal_free_buffer");
        v->setbuf        = (decltype(v->setbuf)) sym("scal_stream_set_commands_buffer");
        v->submit        = (decltype(v->submit)) sym("scal_stream_submit");
        if (alloc_buf == nullptr || buf_info == nullptr || get_stream == nullptr || stream_info == nullptr ||
            get_pool == nullptr || v->free_buf == nullptr || v->setbuf == nullptr || v->submit == nullptr) {
            set_err(err, "vendor route: libscal.so lacks the compute0 stream symbols");
            return false;
        }
        if (get_pool(sh, "host_shared", &v->hp) != 0 || v->hp == nullptr) {
            set_err(err, "vendor route: host_shared pool unavailable");
            return false;
        }
        if (get_stream(sh, "compute0", &v->st) != 0 || v->st == nullptr) {
            set_err(err, "vendor route: compute0 stream not found");
            return false;
        }
        scal_buffer_info_c bi{};
        scal_stream_info_c si{};
        if (alloc_buf(v->hp, kScalCcbBytes, &v->ccb) != 0 || v->ccb == nullptr ||
            buf_info(v->ccb, &bi) != 0 || bi.host_address == nullptr) {
            if (v->ccb != nullptr) {
                v->free_buf(v->ccb);  // the pool dies with scal; do not leak a refused open
            }
            set_err(err, "vendor route: compute0 64 KiB command buffer allocation failed");
            return false;
        }
        v->host         = (uint8_t *) bi.host_address;
        v->core_address = bi.core_address;
        memset(v->host, 0, kScalCcbBytes);
        // Bind EXACTLY ONCE. setStreamBuffer writes only ccb_addr/ccb_size and
        // does NOT reset the firmware's per-stream consumer index; a second
        // binding strands every later submit on a stale index (trap 63).
        if (v->setbuf(v->st, v->ccb) != 0 || stream_info(v->st, &si) != 0) {
            v->free_buf(v->ccb);
            set_err(err, "vendor route: compute0 set_commands_buffer/get_info failed");
            return false;
        }
        v->cmd_align = si.command_alignment;
        v->sub_align = si.submission_alignment;
        v->off       = 0;
        vendor_      = v.release();
        GGML_LOG_INFO("ggml-gaudi: scal-stream: vendor route ready (compute0 sub_align %u cmd_align %u, ccb core "
                      "0x%08x)\n", vendor_->sub_align, vendor_->cmd_align, vendor_->core_address);
    }

    scal_vendor_route & v         = *vendor_;
    uint8_t *           P         = v.host;
    const uint32_t      align     = v.cmd_align ? v.cmd_align : 256u;
    const uint32_t      sub_align = v.sub_align ? v.sub_align : 1u;
    const uint32_t      start     = (uint32_t) (v.off % kScalCcbBytes);
    uint32_t            w         = start;
    // A command may not cross an FW buffer (command_alignment): pad a sched NOP
    // to the next window when the program would straddle one.
    if ((w % align) + program_bytes > align) {
        const uint32_t rem = align - (w % align);
        memset(P + w, 0, rem);
        if (rem >= 4) {
            const uint32_t nop = sched_nop_word((rem - 4) / 4);
            memcpy(P + w, &nop, 4);
        }
        w += rem;
    }
    w %= kScalCcbBytes;
    if (w + program_bytes > kScalCcbBytes) {  // pad to the ring end if the program crosses it
        const uint32_t rem = kScalCcbBytes - w;
        memset(P + w, 0, rem);
        if (rem >= 4) {
            const uint32_t nop = sched_nop_word((rem - 4) / 4);
            memcpy(P + w, &nop, 4);
        }
        w = 0;
    }
    memcpy(P + w, program, program_bytes);
    w += program_bytes;
    w %= kScalCcbBytes;
    v.off += (w >= start) ? (w - start) : (kScalCcbBytes - start + w);

    const int rc = v.submit(v.st, (unsigned) v.off, sub_align);
    if (rc != 0) {
        GGML_LOG_WARN("ggml-gaudi: scal-stream: vendor compute0 submit rc=%d (%u B at pi %llu)\n", rc,
                      program_bytes, (unsigned long long) v.off);
        set_err(err, "vendor compute0 submit was rejected");
        return false;
    }
    GGML_LOG_DEBUG("ggml-gaudi: scal-stream: vendor compute0 submitted %u B at pi %llu\n", program_bytes,
                   (unsigned long long) v.off);
    return true;
}

struct scal_copy::impl {
    void * sh = nullptr;   // scal_handle_t (borrowed from the operands shim)
    void * hp = nullptr;   // host_shared scal_pool_handle_t

    int (*alloc_buf)(void *, uint64_t, void **)            = nullptr;
    int (*free_buf)(void *)                                = nullptr;
    int (*buf_info)(void *, void *)                        = nullptr;
    int (*get_stream)(void *, const char *, void **)       = nullptr;
    int (*setbuf)(void *, void *)                          = nullptr;
    int (*stream_info)(void *, void *)                     = nullptr;
    int (*get_cg)(void *, const char *, void **)           = nullptr;
    int (*cg_info)(void *, void *)                         = nullptr;
    int (*submit)(void *, unsigned, unsigned)              = nullptr;
    int (*cg_wait)(void *, uint64_t, uint64_t)             = nullptr;

    // one direction: stream + completion group + its command buffer + the
    // monotone published-byte counter (`off`, the pi) and credit target.
    struct chan {
        void *               st = nullptr;
        void *               cg = nullptr;
        scal_stream_info_c   si{};
        scal_cg_info_c       cgi{};
        void *               ccb = nullptr;
        scal_buffer_info_c   ccb_bi{};
        uint32_t             group  = 0;
        uint64_t             off    = 0;  // cumulative published bytes (pi)
        uint64_t             target = 0;  // cumulative completion credit target
        uint8_t * ring() const { return (uint8_t *) ccb_bi.host_address; }
    };
    chan tx;  // h2d: pdma_tx0 / SCHED_GROUP_PDMA_TX_DATA
    chan rx;  // d2h: pdma_rx0 / SCHED_GROUP_PDMA_RX

    // the host side of every copy: a host_shared buffer whose `.device_address`
    // is a scal VA, so BOTH PDMA operands are scal VAs (the proven h628 shape).
    void *             bounce = nullptr;
    scal_buffer_info_c bounce_bi{};
    size_t             bounce_cap = 0;

    std::mutex mu;

    bool ensure_bounce(size_t size);
    bool transfer(chan & ch, uint64_t src, uint64_t dst, uint32_t n);
    void destroy();
};

bool scal_copy::impl::ensure_bounce(size_t size) {
    const size_t want = std::min(size, kScalCopyMaxChunk);
    if (bounce != nullptr && bounce_cap >= want) {
        return true;
    }
    if (bounce != nullptr) {
        free_buf(bounce);
        bounce     = nullptr;
        bounce_cap = 0;
    }
    void * b = nullptr;
    if (alloc_buf(hp, want, &b) != 0 || b == nullptr) {
        return false;
    }
    scal_buffer_info_c bi{};
    if (buf_info(b, &bi) != 0 || bi.host_address == nullptr || bi.device_address == 0) {
        free_buf(b);
        return false;
    }
    bounce        = b;
    bounce_bi     = bi;
    bounce_cap    = want;
    return true;
}

// one PDMA batch-transfer packet + one zero-size signal_to_cg packet, ONE submit
// and ONE completion credit (the h628 `emit`, run_copy's shape).
bool scal_copy::impl::transfer(chan & ch, uint64_t src, uint64_t dst, uint32_t n) {
    uint8_t * P = ch.ring();
    if (P == nullptr) {
        return false;
    }
    const unsigned align     = ch.si.command_alignment ? ch.si.command_alignment : 256u;
    const unsigned sub_align = ch.si.submission_alignment ? ch.si.submission_alignment : 1u;
    const unsigned psz       = (unsigned) sizeof(scal_pdma_pkt_c);
    const uint32_t start     = (uint32_t) (ch.off % kScalCcbBytes);
    uint32_t       w         = start;

    auto put = [&](uint32_t d0, uint32_t d1, uint32_t pay_addr, uint32_t size_field, uint64_t sa,
                   uint64_t da) {
        // pad with a sched NOP when a packet would straddle a command window or
        // the ring end (inert while off < ring size — the h746 arm never wraps)
        uint32_t rem = 0;
        if ((w % align) + psz > align) {
            rem = align - (w % align);
        } else if (w + psz > kScalCcbBytes) {
            rem = kScalCcbBytes - w;
        }
        if (rem != 0) {
            memset(P + w, 0, rem);
            if (rem >= 4) {
                const uint32_t nop = sched_nop_word((rem - 4) / 4);
                memcpy(P + w, &nop, 4);
            }
            w = (w + rem) % kScalCcbBytes;
        }
        scal_pdma_pkt_c t{};
        t.d0            = d0;
        t.d1            = d1;
        t.pay_data      = 0;
        t.pay_addr      = pay_addr;
        t.transfer_size = size_field;
        t.src_addr      = sa;
        t.dst_addr      = da;
        memcpy(P + w, &t, psz);
        w = (w + psz) % kScalCcbBytes;
    };

    put(SCHED_CMD_PDMA_BATCH_TRANSFER | (ch.group << 5), 1u << 18, 0, n, src, dst);
    put(SCHED_CMD_PDMA_BATCH_TRANSFER | (ch.group << 5) | (1u << 10), 1u << 18,
        ch.cgi.index_in_scheduler, 0, 0, 0);
    const uint32_t adv = (w >= start) ? (w - start) : (kScalCcbBytes - start + w);
    ch.off += adv;

    const int rc = submit(ch.st, (unsigned) ch.off, sub_align);
    if (rc != 0) {
        GGML_LOG_WARN("ggml-gaudi: scal-copy: submit rc=%d (%u B at pi %llu)\n", rc, n,
                      (unsigned long long) ch.off);
        return false;
    }
    ch.target += 1;
    const int wr = cg_wait(ch.cg, ch.target, kScalCopyTimeoutUs);
    if (wr != 0) {
        GGML_LOG_WARN("ggml-gaudi: scal-copy: completion wait=%d (target %llu, %u B)\n", wr,
                      (unsigned long long) ch.target, n);
        return false;
    }
    return true;
}

void scal_copy::impl::destroy() {
    if (free_buf == nullptr) {
        return;
    }
    if (bounce != nullptr) {
        free_buf(bounce);
        bounce = nullptr;
    }
    if (tx.ccb != nullptr) {
        free_buf(tx.ccb);
        tx.ccb = nullptr;
    }
    if (rx.ccb != nullptr) {
        free_buf(rx.ccb);
        rx.ccb = nullptr;
    }
}

scal_copy::scal_copy() = default;
scal_copy::~scal_copy() {
    if (p_) {
        p_->destroy();
    }
}

std::unique_ptr<scal_copy> scal_copy::open(void * scal_handle, std::string * err) {
    if (!enabled() || scal_handle == nullptr) {
        set_err(err, "seam off or scal_init has not run");
        return nullptr;
    }
    void * lib = dlopen("libscal.so", RTLD_NOW | RTLD_GLOBAL);
    if (lib == nullptr) {
        set_err(err, "libscal.so not loadable");
        GGML_LOG_WARN("ggml-gaudi: scal-copy: %s\n", err != nullptr ? err->c_str() : "libscal");
        return nullptr;
    }
    std::unique_ptr<scal_copy> c(new scal_copy());
    c->p_.reset(new impl());
    impl &              m   = *c->p_;
    auto                sym = [&](const char * n) -> void * { return dlsym(lib, n); };
    m.sh          = scal_handle;
    m.alloc_buf   = (decltype(m.alloc_buf)) sym("scal_allocate_buffer");
    m.free_buf    = (decltype(m.free_buf)) sym("scal_free_buffer");
    m.buf_info    = (decltype(m.buf_info)) sym("scal_buffer_get_info");
    m.get_stream  = (decltype(m.get_stream)) sym("scal_get_stream_handle_by_name");
    m.setbuf      = (decltype(m.setbuf)) sym("scal_stream_set_commands_buffer");
    m.stream_info = (decltype(m.stream_info)) sym("scal_stream_get_info");
    m.get_cg      = (decltype(m.get_cg)) sym("scal_get_completion_group_handle_by_name");
    m.cg_info     = (decltype(m.cg_info)) sym("scal_completion_group_get_info");
    m.submit      = (decltype(m.submit)) sym("scal_stream_submit");
    m.cg_wait     = (decltype(m.cg_wait)) sym("scal_completion_group_wait");
    auto get_pool = (int (*)(void *, const char *, void **)) sym("scal_get_pool_handle_by_name");

    auto fail = [&](const char * what) -> std::unique_ptr<scal_copy> {
        set_err(err, what);
        GGML_LOG_WARN("ggml-gaudi: scal-copy: %s\n", what);
        return nullptr;
    };
    if (m.alloc_buf == nullptr || m.free_buf == nullptr || m.buf_info == nullptr ||
        m.get_stream == nullptr || m.setbuf == nullptr || m.stream_info == nullptr ||
        m.get_cg == nullptr || m.cg_info == nullptr || m.submit == nullptr ||
        m.cg_wait == nullptr || get_pool == nullptr) {
        return fail("libscal.so lacks the stream/cg copy symbols");
    }
    if (get_pool(scal_handle, "host_shared", &m.hp) != 0 || m.hp == nullptr) {
        return fail("host_shared pool unavailable");
    }

    // resolve one stream + its completion group + a 64 KB command buffer
    auto init_chan = [&](impl::chan & ch, const char * stream_name, const char * cg_name,
                         uint32_t group) -> bool {
        if (m.get_stream(scal_handle, stream_name, &ch.st) != 0 || ch.st == nullptr) {
            return false;
        }
        if (m.alloc_buf(m.hp, kScalCcbBytes, &ch.ccb) != 0 || ch.ccb == nullptr) {
            return false;
        }
        if (m.buf_info(ch.ccb, &ch.ccb_bi) != 0 || ch.ccb_bi.host_address == nullptr) {
            return false;
        }
        memset(ch.ccb_bi.host_address, 0, kScalCcbBytes);
        if (m.setbuf(ch.st, ch.ccb) != 0 || m.stream_info(ch.st, &ch.si) != 0) {
            return false;
        }
        if (m.get_cg(scal_handle, cg_name, &ch.cg) != 0 || ch.cg == nullptr ||
            m.cg_info(ch.cg, &ch.cgi) != 0) {
            return false;
        }
        ch.group  = group;
        ch.off    = 0;
        ch.target = ch.cgi.current_value;
        return true;
    };
    // Streams: the vendor's own H2D/D2H pair (scal_test_pdma.cpp:127-130,
    // is_supported_by_gaudi2). pdma_tx0/pdma_rx0 are non-direct on Gaudi2
    // (scal_cfg.cpp:228 forces isDirectMode=false), so the 36-B batch-transfer
    // packet is correct — and using them, not compute0, keeps the copy OFF the
    // stream the MME carrier re-assigns its command buffer on.
    if (!init_chan(m.tx, "pdma_tx0", "pdma_tx_completion_queue0", SCHED_GROUP_PDMA_TX_DATA)) {
        return fail("pdma_tx0 stream / completion group");
    }
    if (!init_chan(m.rx, "pdma_rx0", "pdma_rx_completion_queue0", SCHED_GROUP_PDMA_RX)) {
        return fail("pdma_rx0 stream / completion group");
    }
    GGML_LOG_INFO("ggml-gaudi: scal-copy: ready (h2d pdma_tx0 cg %u, d2h pdma_rx0 cg %u)\n",
                  m.tx.cgi.index_in_scheduler, m.rx.cgi.index_in_scheduler);
    return c;
}

bool scal_copy::h2d(uint64_t dst_va, const void * src, size_t size) {
    if (!p_ || size == 0 || src == nullptr || dst_va == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lk(p_->mu);
    if (!p_->ensure_bounce(size)) {
        return false;
    }
    const size_t cap = p_->bounce_cap;
    for (size_t o = 0; o < size; o += cap) {
        const size_t n = std::min(cap, size - o);
        memcpy(p_->bounce_bi.host_address, (const uint8_t *) src + o, n);
        if (!p_->transfer(p_->tx, p_->bounce_bi.device_address, dst_va + o, (uint32_t) n)) {
            return false;
        }
    }
    return true;
}

bool scal_copy::d2h(void * dest, uint64_t src_va, size_t size) {
    if (!p_ || size == 0 || dest == nullptr || src_va == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lk(p_->mu);
    if (!p_->ensure_bounce(size)) {
        return false;
    }
    const size_t cap = p_->bounce_cap;
    for (size_t o = 0; o < size; o += cap) {
        const size_t n = std::min(cap, size - o);
        if (!p_->transfer(p_->rx, src_va + o, p_->bounce_bi.device_address, (uint32_t) n)) {
            return false;
        }
        memcpy((uint8_t *) dest + o, p_->bounce_bi.host_address, n);
    }
    return true;
}

// ===========================================================================
// h772 — GGML_GAUDI_MME_STREAM_SUBMIT: carry the MME claim's launch program on
// scal's OWN compute0 stream (the h627 carrier route, §11.122), submitted with
// scal_stream_submit and awaited by the caller on compute_completion_queue0
// (gaudi-ops's existing scal_cg_seed/wait, unchanged). Sibling of scal_copy:
// the same host_shared 64 KiB CCB, the same command_alignment straddle padding,
// the same submission_alignment submit. The ONE difference from
// gaudi_dispatch_ecb_raw is WHICH ring the IDENTICAL program lands in — the
// bytes come from build_launch(), so the transport is the single variable.
//
// OFF when GGML_GAUDI_MME_STREAM_SUBMIT is unset / empty / exactly "0": the
// class is never acquired and no scal symbol is touched, so the shipped
// gaudi_dispatch_ecb_raw path is byte-for-byte unchanged (a string compare, not
// env_on whose "0" arm is ON). Use together with GGML_GAUDI_MME_CG=1: compute0
// submits the launch, the ALLOC_BARRIER still publishes into
// compute_completion_queue0 (cmpt_group_index 0), and gaudi-ops seeds+waits it.
//
// The name matters: GGML_GAUDI_MME_STREAM is ALREADY the ccb-ring stream-id
// selector (ring_stream_id, h626 arm S), so this transport takes its own knob —
// reusing that name with value "1" would move the TPC cast's ring to stream 1.
// ===========================================================================
static bool mme_stream_submit_on() {
    static const bool on = [] {
        const char * v = knob_getenv("GGML_GAUDI_MME_STREAM_SUBMIT");
        return v != nullptr && v[0] != '\0' && strcmp(v, "0") != 0;
    }();
    return on;
}

class scal_mme_stream {
  public:
    static bool enabled() { return mme_stream_submit_on(); }
    static scal_mme_stream * acquire(int fd, std::string * err);
    ~scal_mme_stream();
    scal_mme_stream(const scal_mme_stream &)             = delete;
    scal_mme_stream & operator=(const scal_mme_stream &) = delete;

    // raw dispatch -> cfg -> program, on compute0. Same validation and bytes as
    // gaudi_dispatch_ecb_raw.
    bool submit_raw(const gaudi_raw_dispatch & raw);
    bool submit_cfg(const ecb_dispatch_cfg & c);
    // one credit on compute_completion_queue0 via the existing resolver.
    bool wait(int fd, uint64_t target, uint64_t timeout_us, std::string * err) const {
        return scal_cg_wait_compute(fd, target, timeout_us, err);
    }

  private:
    explicit scal_mme_stream(int fd) : fd_(fd) {}
    struct impl;
    std::unique_ptr<impl> p_;
    int fd_;
};

struct scal_mme_stream::impl {
    int    fd = -1;
    void * sh = nullptr;  // scal_handle_t (borrowed from the operands shim)
    void * hp = nullptr;  // host_shared scal_pool_handle_t
    void * st = nullptr;  // scal compute0
    scal_stream_info_c si{};
    void *             ccb = nullptr;  scal_buffer_info_c ccb_bi{};
    void *             lists = nullptr; scal_buffer_info_c lists_bi{};
    uint64_t off = 0;  // cumulative published bytes (sub_align == 1 for a 64 KiB CCB)

    int (*alloc_buf)(void *, uint64_t, void **)      = nullptr;
    int (*buf_info)(void *, void *)                  = nullptr;
    int (*get_stream)(void *, const char *, void **) = nullptr;
    int (*setprio)(void *, unsigned)                 = nullptr;
    int (*setbuf)(void *, void *)                    = nullptr;
    int (*stream_info)(void *, void *)               = nullptr;
    int (*submit)(void *, unsigned, unsigned)        = nullptr;

    std::mutex mu;
};

// One lazily built scal_mme_stream per fd, re-built only when the scal handle
// changes (a fresh scal_init). The buffers live in scal's host_shared pool and
// are reclaimed by scal_destroy / process exit; this cache never frees them (a
// free_buf after scal_destroy would be UB), so a re-init leaks one 128 KiB entry
// per scal context — acceptable, one scal_init per process.
//
// h1165: at namespace scope (not the anonymous namespace) so scal_mme_caches,
// which is named in the session header, does not get -Wsubobject-linkage for a
// field of internal-linkage type. Both types stay TU-local in practice.
struct mme_cache_entry {
    void *                            sh = nullptr;
    std::unique_ptr<scal_mme_stream>  ms;
};

// h766: the completion-group handle + its two entry points (see cg_resolve).
// Declared here (above the per-fd cache holder) so the holder can name it.
struct scal_cg_c {
    void * cg = nullptr;
    int (*info)(void *, scal_cg_info_c *) = nullptr;
    int (*wait)(void *, uint64_t, uint64_t) = nullptr;
};

// h1165: the per-fd MME-stream + completion-group caches. They were the
// file-lifetime maps `mme_cache()` / `cg_cache()` keyed by the hlthunk fd; they
// are now a member of the per-fd hlthunk_session (one session per fd, so one
// entry each, no map). Lifetime is unchanged (the fd is process-lifetime) while
// the fd_globals debt the static maps carried is gone.
struct scal_mme_caches {
    std::mutex      mu;
    bool            mme_have = false;
    mme_cache_entry mme;
    bool            cg_have  = false;
    scal_cg_c       cg;
};

void scal_mme_caches_deleter::operator()(scal_mme_caches * p) const { delete p; }

scal_mme_caches & hlthunk_session::scal_caches() {
    std::call_once(scal_caches_once_, [this] { scal_mme_caches_.reset(new scal_mme_caches()); });
    return *scal_mme_caches_;
}

scal_mme_stream::~scal_mme_stream() = default;

scal_mme_stream * scal_mme_stream::acquire(int fd, std::string * err) {
    if (!enabled()) {
        set_err(err, "seam off (GGML_GAUDI_MME_STREAM_SUBMIT unset/empty/0)");
        return nullptr;
    }
    if (fd < 0) {
        set_err(err, "no device fd");
        return nullptr;
    }
    hlthunk_session * sess = gaudi_session_peek(fd);
    scal_operands *   ops  = sess != nullptr ? sess->scal() : nullptr;
    void *            sh   = ops != nullptr ? ops->scal_handle() : nullptr;
    if (sh == nullptr) {
        set_err(err, "scal_init has not run (set GGML_GAUDI_SCAL_OPERANDS=1)");
        return nullptr;
    }
    scal_mme_caches & caches = sess->scal_caches();
    {
        std::lock_guard<std::mutex> lk(caches.mu);
        if (caches.mme_have && caches.mme.sh == sh && caches.mme.ms != nullptr) {
            return caches.mme.ms.get();
        }
    }
    std::unique_ptr<scal_mme_stream> ms(new scal_mme_stream(fd));
    ms->p_.reset(new impl());
    impl &              m   = *ms->p_;
    m.fd = fd;
    m.sh = sh;
    void * lib = dlopen("libscal.so", RTLD_NOW | RTLD_GLOBAL);
    if (lib == nullptr) {
        set_err(err, "libscal.so not loadable");
        return nullptr;
    }
    auto sym = [&](const char * n) -> void * { return dlsym(lib, n); };
    m.alloc_buf   = (decltype(m.alloc_buf)) sym("scal_allocate_buffer");
    m.buf_info    = (decltype(m.buf_info)) sym("scal_buffer_get_info");
    m.get_stream  = (decltype(m.get_stream)) sym("scal_get_stream_handle_by_name");
    m.setprio     = (decltype(m.setprio)) sym("scal_stream_set_priority");
    m.setbuf      = (decltype(m.setbuf)) sym("scal_stream_set_commands_buffer");
    m.stream_info = (decltype(m.stream_info)) sym("scal_stream_get_info");
    m.submit      = (decltype(m.submit)) sym("scal_stream_submit");
    auto get_pool = (int (*)(void *, const char *, void **)) sym("scal_get_pool_handle_by_name");
    auto fail = [&](const char * what) -> scal_mme_stream * {
        set_err(err, what);
        GGML_LOG_WARN("ggml-gaudi: scal-mme-stream: %s\n", what);
        return nullptr;
    };
    if (m.alloc_buf == nullptr || m.buf_info == nullptr || m.get_stream == nullptr ||
        m.setprio == nullptr || m.setbuf == nullptr || m.stream_info == nullptr ||
        m.submit == nullptr || get_pool == nullptr) {
        return fail("libscal.so lacks the compute0 stream symbols");
    }
    if (get_pool(sh, "host_shared", &m.hp) != 0 || m.hp == nullptr) {
        return fail("host_shared pool unavailable");
    }
    if (m.get_stream(sh, "compute0", &m.st) != 0 || m.st == nullptr) {
        return fail("compute0 stream not found");
    }
    if (m.setprio(m.st, 1 /* SCAL_HIGH_PRIORITY */) != 0) {
        return fail("compute0 set_priority failed");
    }
    if (m.alloc_buf(m.hp, kScalCcbBytes, &m.ccb) != 0 || m.ccb == nullptr ||
        m.buf_info(m.ccb, &m.ccb_bi) != 0 || m.ccb_bi.host_address == nullptr) {
        return fail("compute0 CCB allocation failed");
    }
    memset(m.ccb_bi.host_address, 0, kScalCcbBytes);
    if (m.alloc_buf(m.hp, kScalCcbBytes, &m.lists) != 0 || m.lists == nullptr ||
        m.buf_info(m.lists, &m.lists_bi) != 0 || m.lists_bi.host_address == nullptr) {
        return fail("compute0 ECB-list allocation failed");
    }
    memset(m.lists_bi.host_address, 0, kScalCcbBytes);
    if (m.setbuf(m.st, m.ccb) != 0 || m.stream_info(m.st, &m.si) != 0) {
        return fail("compute0 set_commands_buffer/get_info failed");
    }
    m.off = 0;
    GGML_LOG_INFO("ggml-gaudi: scal-mme-stream: compute0 ready (sub_align %u cmd_align %u, ccb core 0x%08x, "
                  "lists core 0x%08x)\n",
                  m.si.submission_alignment, m.si.command_alignment, m.ccb_bi.core_address,
                  m.lists_bi.core_address);
    {
        std::lock_guard<std::mutex> lk(caches.mu);
        caches.mme      = mme_cache_entry{ sh, std::move(ms) };
        caches.mme_have = true;
        return caches.mme.ms.get();
    }
}

bool scal_mme_stream::submit_cfg(const ecb_dispatch_cfg & c) {
    if (c.cb_dev_va == 0 || c.cb_size == 0 || c.cb_size > 0x1FFF || c.cb_dev_va < c.recipe_base_offset) {
        GGML_LOG_ERROR("ggml-gaudi: scal-mme-stream: bad ECB (va 0x%llx size %u off 0x%x)\n",
                       (unsigned long long) c.cb_dev_va, c.cb_size, c.recipe_base_offset);
        return false;
    }
    if (!p_) {
        return false;
    }
    impl &                      m = *p_;
    std::lock_guard<std::mutex> lk(m.mu);
    if (m.st == nullptr || m.ccb_bi.host_address == nullptr || m.lists_bi.host_address == nullptr) {
        return false;
    }

    uint8_t        program[ecb::LAUNCH_PROGRAM_PRODUCTION_SIZE + 16] = {};
    const uint32_t n = build_launch(c, (uint8_t *) m.lists_bi.host_address, kScalCcbBytes,
                                    m.lists_bi.core_address, program, sizeof(program));
    if (n == 0) {
        return false;
    }

    uint8_t *      P         = (uint8_t *) m.ccb_bi.host_address;
    const uint32_t align     = m.si.command_alignment ? m.si.command_alignment : 256u;
    const uint32_t sub_align = m.si.submission_alignment ? m.si.submission_alignment : 1u;
    const uint32_t start     = (uint32_t) (m.off % kScalCcbBytes);
    uint32_t       w         = start;
    // a command may not cross an FW buffer (command_alignment): pad a sched NOP
    // to the next window when the program would straddle one (h627.12's rule).
    if ((w % align) + n > align) {
        const uint32_t rem = align - (w % align);
        memset(P + w, 0, rem);
        if (rem >= 4) {
            const uint32_t nop = sched_nop_word((rem - 4) / 4);
            memcpy(P + w, &nop, 4);
        }
        w += rem;
    }
    w %= kScalCcbBytes;
    if (w + n > kScalCcbBytes) {  // only if a program could exceed one window
        const uint32_t rem = kScalCcbBytes - w;
        memset(P + w, 0, rem);
        if (rem >= 4) {
            const uint32_t nop = sched_nop_word((rem - 4) / 4);
            memcpy(P + w, &nop, 4);
        }
        w = 0;
    }
    memcpy(P + w, program, n);
    w += n;
    w %= kScalCcbBytes;
    m.off += (w >= start) ? (w - start) : (kScalCcbBytes - start + w);

    const int rc = m.submit(m.st, (unsigned) m.off, sub_align);
    if (rc != 0) {
        GGML_LOG_WARN("ggml-gaudi: scal-mme-stream: compute0 submit rc=%d (%u B at pi %llu)\n", rc, n,
                      (unsigned long long) m.off);
        return false;
    }
    GGML_LOG_INFO("ggml-gaudi: scal-mme-stream: launch %u B on compute0 submit rc=0 pi %llu\n", n,
                  (unsigned long long) m.off);
    return true;
}

bool scal_mme_stream::submit_raw(const gaudi_raw_dispatch & raw) {
    ecb_dispatch_cfg cfg;
    if (!raw_to_cfg(raw, &cfg)) {
        return false;
    }
    return submit_cfg(cfg);
}

// ===========================================================================
// h766 — GGML_GAUDI_MME_CG: the MME claim's completion on scal's own group.
//
// The claim's 48-B launch publishes into a scal completion group through its
// ALLOC_BARRIER_V2 `comp_group_index` (0 = `compute_completion_queue0`, h295's
// runtime assertion and default.json:948-959's first CQ of compute_media_
// scheduler). The wait is the vendor's own object: h627's `mme_scal_carrier`
// waits on this group at this MME pair and reads C with full coverage after
// (§11.122). The group's counter is host-mapped and written by the KMD's CQ
// completion (scal_rt.cpp:106-190, pCounter), i.e. it moves when the barrier
// RETIRES, not when the packet is submitted. Resolution is cached per fd; a
// failed resolution is NOT cached (scal_init may come later). The OFF path
// never enters this block.
// ===========================================================================

namespace {

bool cg_resolve(int fd, scal_cg_c * out, std::string * err) {
    if (out == nullptr) {
        set_err(err, "no output");
        return false;
    }
    if (fd < 0) {
        set_err(err, "no device fd");
        return false;
    }
    hlthunk_session * sess = gaudi_session_peek(fd);
    if (sess != nullptr) {
        scal_mme_caches &           caches = sess->scal_caches();
        std::lock_guard<std::mutex> lk(caches.mu);
        if (caches.cg_have) {
            *out = caches.cg;
            return true;
        }
    }
    scal_operands *   ops  = sess != nullptr ? sess->scal() : nullptr;
    if (ops == nullptr || ops->scal_handle() == nullptr) {
        set_err(err, "scal_init has not run (set GGML_GAUDI_SCAL_OPERANDS=1)");
        return false;
    }
    void * lib = dlopen("libscal.so", RTLD_NOW | RTLD_GLOBAL);
    if (lib == nullptr) {
        set_err(err, "libscal.so not loadable");
        return false;
    }
    auto get_cg = (int (*)(void *, const char *, void **)) dlsym(lib,
                                                                  "scal_get_completion_group_handle_by_name");
    auto info   = (int (*)(void *, scal_cg_info_c *)) dlsym(lib, "scal_completion_group_get_info");
    auto wait   = (int (*)(void *, uint64_t, uint64_t)) dlsym(lib, "scal_completion_group_wait");
    if (get_cg == nullptr || info == nullptr || wait == nullptr) {
        set_err(err, "libscal.so lacks the completion-group symbols");
        return false;
    }
    // the object the alloc barrier publishes into (h295 asserts its index is 0)
    scal_cg_c h;
    if (get_cg(ops->scal_handle(), "compute_completion_queue0", &h.cg) != 0 || h.cg == nullptr) {
        set_err(err, "compute_completion_queue0 not found");
        return false;
    }
    h.info = info;
    h.wait = wait;
    {
        scal_mme_caches &           caches = sess->scal_caches();
        std::lock_guard<std::mutex> lk(caches.mu);
        caches.cg      = h;
        caches.cg_have = true;
    }
    *out = h;
    return true;
}

}  // namespace

bool scal_cg_seed_compute(int fd, uint64_t * seed, std::string * err) {
    if (seed == nullptr) {
        set_err(err, "no seed output");
        return false;
    }
    scal_cg_c h;
    if (!cg_resolve(fd, &h, err)) {
        return false;
    }
    scal_cg_info_c cgi{};
    if (h.info(h.cg, &cgi) != 0) {
        set_err(err, "scal_completion_group_get_info failed");
        return false;
    }
    *seed = cgi.current_value;
    return true;
}

bool scal_cg_wait_compute(int fd, uint64_t target, uint64_t timeout_us, std::string * err) {
    scal_cg_c h;
    if (!cg_resolve(fd, &h, err)) {
        return false;
    }
    using cg_clock = std::chrono::steady_clock;
    const cg_clock::time_point t0 = cg_clock::now();
    const int                  rc = h.wait(h.cg, target, timeout_us);
    const unsigned long long   us = (unsigned long long) std::chrono::duration_cast<std::chrono::microseconds>(
        cg_clock::now() - t0).count();
    if (rc != 0) {
        char b[160];
        snprintf(b, sizeof(b),
                 "scal_completion_group_wait(target %llu) rc=%d after %llu us",
                 (unsigned long long) target, rc, us);
        set_err(err, b);
        return false;
    }
    fprintf(stderr, "[gaudi-h766-cg] compute_completion_queue0 credit %llu after %llu us\n",
            (unsigned long long) target, us);
    return true;
}

// h772 — the transport switch. Reads the env only; false keeps today's path.
bool gaudi_mme_stream_enabled() {
    return scal_mme_stream::enabled();
}

bool gaudi_dispatch_ecb_raw_stream(int fd, const gaudi_raw_dispatch & raw) {
    if (raw.present == 0) {
        return false;
    }
    ecb_dispatch_cfg cfg;
    if (!raw_to_cfg(raw, &cfg)) {
        return false;
    }
    GGML_LOG_INFO("ggml-gaudi: scal-stream: raw dispatch via scal compute0 qid %u cpu %u group %u cb "
                  "0x%llx/%u B target %u static_cpu %u recipe[%u]+0x%x chunks %u eng_offset %u ssc %d\n",
                  raw.qid, cfg.cpu, cfg.group, (unsigned long long) raw.cb_dev_va, raw.cb_bytes, raw.target_value,
                  raw.cpu_index, raw.recipe_base_index, raw.recipe_base_offset, raw.static_chunks,
                  raw.static_ecb_list_eng_offset_chunks,
                  raw.single_static_chunk == ecb::SSC_DERIVE ? -1 : (int) raw.single_static_chunk);
    std::string       err;
    scal_mme_stream * ms = scal_mme_stream::acquire(fd, &err);
    if (ms == nullptr) {
        GGML_LOG_ERROR("ggml-gaudi: scal-stream: compute0 stream unavailable: %s\n",
                       err.empty() ? "(no reason reported)" : err.c_str());
        return false;
    }
    return ms->submit_cfg(cfg);
}

#else  // non-unix: the seam cannot exist, but the type must too

struct scal_copy::impl {};
scal_copy::scal_copy() = default;
scal_copy::~scal_copy() = default;
std::unique_ptr<scal_copy> scal_copy::open(void *, std::string * err) {
    set_err(err, "scal copy transport needs a unix host");
    return nullptr;
}
bool scal_copy::h2d(uint64_t, const void *, size_t) { return false; }
bool scal_copy::d2h(void *, uint64_t, size_t) { return false; }

void scal_stream::vendor_teardown() {}
bool scal_stream::submit_vendor_program(const void *, uint32_t, std::string * err) {
    set_err(err, "the vendor compute0 route needs a unix host");
    return false;
}

bool scal_cg_seed_compute(int, uint64_t *, std::string * err) {
    set_err(err, "the scal completion group needs a unix host");
    return false;
}
bool scal_cg_wait_compute(int, uint64_t, uint64_t, std::string * err) {
    set_err(err, "the scal completion group needs a unix host");
    return false;
}

bool gaudi_mme_stream_enabled() {
    const char * v = knob_getenv("GGML_GAUDI_MME_STREAM_SUBMIT");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}
bool gaudi_dispatch_ecb_raw_stream(int, const gaudi_raw_dispatch &) {
    return false;
}

#endif

}  // namespace ggml::gaudi
