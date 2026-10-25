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

#include "gaudi-hlthunk-shim.h"
#include "gaudi-arc-cmds.h"
#include "gaudi-ecb-list.h"
#include "gaudi-hlthunk-session.h"
#include "gaudi-sched-arc.h"

#include "ggml-impl.h"

#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>

#if defined(__unix__) || defined(__APPLE__)
#    include <sys/mman.h>
#    include <unistd.h>
#endif

namespace ggml::gaudi {

namespace {

std::mutex & registry_mutex() {
    static std::mutex mu;
    return mu;
}

std::map<int, std::unique_ptr<scal_stream>> & registry() {
    static std::map<int, std::unique_ptr<scal_stream>> reg;
    return reg;
}

void set_err(std::string * err, const char * what) {
    if (err != nullptr) {
        *err = what;
    }
}

void put_u32(uint8_t * p, uint32_t offset, uint32_t value) {
    memcpy(p + offset, &value, sizeof(value));
}

// map one ARC block (DCCM / ACP) through the hw-block ioctl. On a device the
// block handle is used as an mmap offset — the hlthunk debug convention
// (docs/h3-oracle-notes.md §9). Under the CI stub the handle IS the block, so
// no mmap is involved (and fd 42 would not take one).
uint8_t * map_arc_block(int fd, uint64_t block_addr, uint32_t * out_size) {
    uint32_t block_size = 0;
    uint64_t handle     = 0;
    if (hlthunk_get_hw_block(fd, block_addr, &block_size, &handle) != 0 || block_size == 0 || handle == 0) {
        return nullptr;
    }
    if (gaudi_hlthunk_is_stub()) {
        *out_size = block_size;
        return reinterpret_cast<uint8_t *>(uintptr_t(handle));
    }
    void * p = mmap(nullptr, block_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) handle);
    if (p == MAP_FAILED) {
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
    // Tear every stream down from an atexit handler rather than from the
    // registry's static destructor: teardown calls back into hlthunk (unmap,
    // debug-mode release), and under the stub those land in another shared
    // object's statics that may already be gone. Registering here — after the
    // registry static exists, before any other late atexit — means the handler
    // runs first, while everything is still alive; the registry is empty by
    // the time it is destroyed.
    static const bool atexit_hooked = [] {
        std::atexit([] {
            std::lock_guard<std::mutex> lock(registry_mutex());
            registry().clear();
        });
        return true;
    }();
    (void) atexit_hooked;

    std::lock_guard<std::mutex> lock(registry_mutex());

    auto it = registry().find(fd);
    if (it != registry().end()) {
        return it->second.get();
    }

    std::unique_ptr<scal_stream> stream(new scal_stream(fd, nullptr, 0));
    if (!stream->init(err)) {
        return nullptr;
    }
    scal_stream * raw = stream.get();
    registry()[fd]     = std::move(stream);
    return raw;
}

void scal_stream::release(int fd) {
    std::lock_guard<std::mutex> lock(registry_mutex());
    registry().erase(fd);  // the unique_ptr destructor runs teardown()
}

scal_stream * scal_stream::find(int fd) {
    std::lock_guard<std::mutex> lock(registry_mutex());
    auto it = registry().find(fd);
    return it == registry().end() ? nullptr : it->second.get();
}

bool scal_stream::init(std::string * err) {
    // get_hw_block is debug-mode gated on this driver — enter before mapping
    if (!gaudi_sched_arc_debug_mode_enter(fd_)) {
        set_err(err, "SET_MODE (debug) failed");
        return false;
    }
    debug_held_ = true;

    dccm_ = map_arc_block(fd_, ARC0_DCCM0_BASE, &dccm_size_);
    if (dccm_ == nullptr) {
        set_err(err, "cannot map scheduler ARC0 DCCM0");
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
    // address. Try the hugepage window first, then the plain one.
    const uint64_t hints[2] = { ARC_HOST_WINDOW_HPAGE + CORE_REGION_PCI, ARC_HOST_WINDOW + CORE_REGION_PCI };
    for (uint64_t hint : hints) {
        const uint64_t va = hlthunk_host_memory_map(fd_, host_, hint, map_size_);
        if (va != 0) {
            ring_dev_va_ = va;
            if (va != hint) {
                GGML_LOG_WARN("ggml-gaudi: scal-stream: host map returned VA 0x%llx (hint 0x%llx)\n",
                              (unsigned long long) va, (unsigned long long) hint);
            }
            break;
        }
    }
    if (ring_dev_va_ == 0) {
        set_err(err, "hlthunk_host_memory_map failed for both ARC host VA windows");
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
    pi_                   = 0;
    ready_                = true;

    refresh_fw();
    GGML_LOG_DEBUG("ggml-gaudi: scal-stream: fd %d ready (ring va 0x%llx core 0x%x, ecb 0x%x)\n", fd_,
                   (unsigned long long) ring_dev_va_, ring_core_addr_, ecb_area_core_addr_);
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
        gaudi_sched_arc_debug_mode_release(fd_);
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

bool scal_stream::register_ring(uint32_t stream_id, std::string * err) {
    if (!ready_) {
        set_err(err, "stream not initialized");
        return false;
    }
    if (stream_id >= SCHED_ARC_MAX_STREAMS) {
        set_err(err, "stream id out of range");
        return false;
    }
    const uint32_t base = stream_id * CCB_T_DWORDS * 4;
    // ccb_addr is a core (32-bit) address; ccb_size must be a power of two
    // between 2^16 and 2^24 (scal setStreamBuffer). cortex stays 0.
    if (!write_dccm32(base + CCB_FIELD_ADDR, ring_core_addr_) ||
        !write_dccm32(base + CCB_FIELD_SIZE, ring_size_) || !write_dccm32(base + CCB_FIELD_CTXT, 0)) {
        set_err(err, "ccb write past the DCCM mapping");
        return false;
    }
    stream_id_  = stream_id;
    pi_         = 0;
    registered_ = true;
    refresh_fw();
    if (fw_.ccb_addr[stream_id] != ring_core_addr_ || fw_.ccb_size[stream_id] != ring_size_) {
        GGML_LOG_WARN("ggml-gaudi: scal-stream: ccb[%u] readback 0x%x/%u (wrote 0x%x/%u)\n", stream_id,
                      fw_.ccb_addr[stream_id], fw_.ccb_size[stream_id], ring_core_addr_, ring_size_);
    }
    GGML_LOG_DEBUG("ggml-gaudi: scal-stream: stream %u registered at core 0x%x (%u bytes)\n", stream_id,
                   ring_core_addr_, ring_size_);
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

// ---------------------------------------------------------------------------
// transport-routing dispatch
// ---------------------------------------------------------------------------

bool gaudi_dispatch_ecb(int fd, uint64_t cb_dev_va, uint32_t cb_size, uint32_t qid) {
    if (gaudi_submit_transport_from_env() != submit_transport::stream) {
        return gaudi_sched_arc_dispatch_ecb(fd, cb_dev_va, cb_size, qid);
    }

    // the ccb path launches on TPC groups only: SCHED_GROUP_* and the BFM
    // ENG_GROUP_* numbering disagree for PDMA (4 vs 8), and nothing in this
    // backend dispatches there today
    const uint32_t cpu = gaudi2_queue_to_arc_cpu(qid);
    if (cpu < CPU_ID_TPC_QMAN_ARC0 || cpu > CPU_ID_TPC_QMAN_ARC24) {
        GGML_LOG_ERROR("ggml-gaudi: scal-stream: qid %u is not a TPC launch queue\n", qid);
        return false;
    }
    if (cb_dev_va == 0 || cb_size == 0 || cb_size > 0x1FFF) {
        GGML_LOG_ERROR("ggml-gaudi: scal-stream: bad ECB (va 0x%llx size %u)\n", (unsigned long long) cb_dev_va,
                       cb_size);
        return false;
    }

    scal_stream * ss = scal_stream::acquire(fd);
    if (ss == nullptr || (!ss->registered() && !ss->register_ring(CCB_DEFAULT_STREAM_ID))) {
        return false;
    }

    // the pair sits in the stream's ECB area: dynamic list first, the static
    // list exactly one 256-byte chunk later (the offset field's unit)
    const uint32_t dyn_core  = ss->ecb_area_core_addr();
    const uint32_t stat_core = dyn_core + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
    uint8_t *      area      = ss->ecb_area();
    if (ecb::build_dynamic_ecb_list(area, ss->ecb_area_size()) == 0) {
        return false;
    }
    const ecb::static_desc desc = { cb_size, RECIPE_IDX_PATCHING, /*addr_offset=*/0, cpu };
    if (ecb::build_static_ecb_list(area + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE,
                                   ss->ecb_area_size() - STATIC_COMPUTE_ECB_LIST_BUFF_SIZE, &desc, 1) == 0) {
        return false;
    }

    ecb::compute_launch launch = {};
    launch.recipe_base            = cb_dev_va;
    launch.recipe_base_index      = RECIPE_IDX_PATCHING;
    launch.engine_group           = SCHED_GROUP_TPC_COMPUTE;
    launch.dynamic_list_core_addr = dyn_core;
    launch.static_list_core_addr  = stat_core;
    launch.static_list_bytes      = ECB_CHUNK_SIZE;
    launch.dynamic_list_bytes     = ecb::DYNAMIC_LIST_SIZE;

    uint8_t program[ecb::LAUNCH_PROGRAM_SIZE] = {};
    if (ecb::build_compute_launch(program, sizeof(program), launch) != sizeof(program)) {
        return false;
    }
    return ss->submit_packet(program, sizeof(program));
}

}  // namespace ggml::gaudi
