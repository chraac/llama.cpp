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
#include "gaudi-launch.h"  // h292: gaudi_raw_dispatch (the launcher contract)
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
    const char * v = std::getenv("GGML_GAUDI_MME_STREAM");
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

    // the pair sits in the stream's ECB area: dynamic list first, the static
    // list exactly one 256-byte chunk later (the offset field's unit)
    const uint32_t dyn_core  = ss->ecb_area_core_addr();
    const uint32_t stat_core = dyn_core + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
    uint8_t *      area      = ss->ecb_area();
    const bool     two_chunk = c.static_chunks >= 2;
    // h616 arm D — the production launch-program SHAPE (the PROGRAM ONLY; the
    // ECB lists stay where the seam put them, in ss->ecb_area()). Absent/empty
    // = today's bytes exactly. "production" = 4 recipe bases over 2 groups, an
    // alloc barrier of target 36 over 4 group types, a 4-group dispatch
    // barrier, and two dispatches MME-then-TPC (the second pair is inert: the
    // static list carries ZERO descriptors, so it names no kernel and the TPC
    // CP has nothing to execute). "production-fence" additionally appends
    // Item 2's FENCE_INC_IMMEDIATE + trailing release-only barrier.
    const char * shape_env        = std::getenv("GGML_GAUDI_MME_SHAPE");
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
        if (ss->ecb_area_size() < 3 * STATIC_COMPUTE_ECB_LIST_BUFF_SIZE) {
            GGML_LOG_ERROR("ggml-gaudi: scal-stream: ECB area too small for the two-chunk carrier (%u B)\n",
                           ss->ecb_area_size());
            return false;
        }
        if (ecb::build_dynamic_ecb_list_2chunk(area, ss->ecb_area_size()) == 0) {
            return false;
        }
        if (ecb::build_static_pair_2chunk(area + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE,
                                          ss->ecb_area_size() - STATIC_COMPUTE_ECB_LIST_BUFF_SIZE, c.cb_size,
                                          c.recipe_base_index, c.recipe_base_offset) == 0) {
            return false;
        }
    } else {
        if (ecb::build_dynamic_ecb_list(area, ss->ecb_area_size()) == 0) {
            return false;
        }
        const ecb::static_desc desc = { c.cb_size, c.recipe_base_index, c.recipe_base_offset,
                                        c.static_cpu_index != 0xFFFFFFFFu ? c.static_cpu_index : c.cpu };
        if (ecb::build_static_ecb_list(area + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE,
                                       ss->ecb_area_size() - STATIC_COMPUTE_ECB_LIST_BUFF_SIZE, &desc, 1) == 0) {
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
        if (ss->ecb_area_size() < 6 * STATIC_COMPUTE_ECB_LIST_BUFF_SIZE) {
            GGML_LOG_ERROR("ggml-gaudi: scal-stream: ECB area too small for the production shape (%u B)\n",
                           ss->ecb_area_size());
            return false;
        }
        uint8_t *      area2       = area + 4 * STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
        const uint32_t area2_bytes = ss->ecb_area_size() - 4 * STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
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
    uint8_t        program[ecb::LAUNCH_PROGRAM_PRODUCTION_SIZE + 16] = {};
    uint32_t       n = ecb::build_compute_launch(program, sizeof(program), launch);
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
        const uint32_t nr = ecb::build_alloc_barrier_v2(program + n, sizeof(program) - n, rel);
        if (nr == 0) {
            return false;
        }
        n += nr;
        GGML_LOG_INFO("ggml-gaudi: scal-stream: arm D fence+release appended, program %u B\n", n);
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
    if (const char * t = std::getenv("GGML_GAUDI_MME_TRANSPORT");
        t != nullptr && std::strcmp(t, "sched") == 0) {
        GGML_LOG_INFO("ggml-gaudi: scal-stream: raw dispatch via sched-arc (arm B) qid %u cb 0x%llx/%u B\n",
                      raw.qid, (unsigned long long) raw.cb_dev_va, raw.cb_bytes);
        return gaudi_sched_arc_dispatch_ecb(fd, raw.cb_dev_va, raw.cb_bytes, raw.qid);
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

    ecb_dispatch_cfg cfg;
    cfg.cb_dev_va          = raw.cb_dev_va;
    cfg.cb_size            = raw.cb_bytes;
    cfg.cpu                = cpu;
    cfg.group              = group;
    cfg.target_value       = raw.target_value;
    cfg.cmpt_group_index   = raw.cmpt_group_index;
    cfg.recipe_base_index  = raw.recipe_base_index;
    cfg.recipe_base_offset = raw.recipe_base_offset;
    cfg.static_cpu_index   = raw.cpu_index;
    cfg.static_chunks                    = raw.static_chunks;
    cfg.static_ecb_list_eng_offset_chunks = raw.static_ecb_list_eng_offset_chunks;
    cfg.single_static_chunk              = raw.single_static_chunk;
    GGML_LOG_INFO("ggml-gaudi: scal-stream: raw dispatch qid %u cpu %u group %u cb 0x%llx/%u B "
                  "target %u static_cpu %u recipe[%u]+0x%x chunks %u eng_offset %u ssc %d\n",
                  raw.qid, cpu, group, (unsigned long long) raw.cb_dev_va, raw.cb_bytes, raw.target_value,
                  raw.cpu_index, raw.recipe_base_index, raw.recipe_base_offset, raw.static_chunks,
                  raw.static_ecb_list_eng_offset_chunks,
                  raw.single_static_chunk == ecb::SSC_DERIVE ? -1 : (int) raw.single_static_chunk);
    return dispatch_ecb_stream(fd, cfg);
}

}  // namespace ggml::gaudi
