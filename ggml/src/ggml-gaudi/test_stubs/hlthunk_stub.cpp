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
#include "../gaudi-qids.h"
#include "../gaudi-scal-init.h"
#include "../vendor/asic_reg/gaudi2/gaudi2_blocks.h"
#include "../vendor/asic_reg/gaudi2/sob_glbl_regs.h"
#include "../vendor/asic_reg/gaudi2/sob_objs_regs.h"
// vendored HabanaLabs uapi layout: anonymous struct/union members trip
// -Wpedantic; suppress at the include, keep the file upstream-verbatim
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#endif
#include "../vendor/gaudi2_packets.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
#include "../vendor/scal/gaudi2_stream_pkts.h"
#include "hlthunk_stub_journal.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
#    include <sys/mman.h>
#endif

// 16 GiB of MAP_NORESERVE virtual space: the op-level suites need a few MB,
// but the e2e smoke (`llama-bench` on a 1.2 GB Q8_0 model + its ~1.3 GB of
// repacks) does not fit in the old 2 GiB pool.
#define STUB_POOL_SIZE ((uint64_t) 16 << 30)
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

// the stub's VA space is host memory, so "SRAM" is a static host buffer: the
// TPC launch stages its command buffer there and the journal parses it in place
static uint8_t g_stub_sram[1u << 20] __attribute__((aligned(4096)));

int hlthunk_get_hw_ip_info(int fd, struct hlthunk_hw_ip_info * hw_ip) {
    (void) fd;

    memset(hw_ip, 0, sizeof(*hw_ip));
    hw_ip->sram_base_address                  = (uint64_t) (uintptr_t) g_stub_sram;
    hw_ip->sram_size                          = sizeof(g_stub_sram);
    hw_ip->dram_base_address                  = 0;
    hw_ip->dram_size                          = STUB_POOL_SIZE;
    hw_ip->dram_enabled                       = 1;
    hw_ip->device_mem_alloc_default_page_size = 2 << 20;
    // fake engine geometry so launcher/session code paths are uniform on the
    // stub (h3-oracle-notes.md §4): 25 TPCs, PDMA channel 0 user-owned
    hw_ip->tpc_enabled_mask_ext               = 0x1FFFFFF;
    hw_ip->pdma_user_owned_ch_mask            = 0x1;
    hw_ip->first_available_interrupt_id       = 1;  // completion DB doorbell id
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

// --- host memory reachable by the ARCs --------------------------------------
//
// The real driver maps host pages into a reserved VA window whose low 32 bits
// are the ARC-visible "core" address (scal's region-9 scheme). The stub keeps
// the same shape: a map hint becomes the device VA verbatim, and the registry
// below resolves core addresses back to the host pages so the scheduler
// emulator can read ccb rings and ECB lists.

struct hlthunk_stub_host_map {
    uint64_t dev_va;
    void *   host;
    uint64_t size;
};

static std::vector<hlthunk_stub_host_map> & hlthunk_stub_host_maps_get() {
    static std::vector<hlthunk_stub_host_map> maps;
    return maps;
}

// core address -> host pointer (nullptr when outside every mapping)
static void * hlthunk_stub_host_from_core(uint32_t core_addr) {
    for (const hlthunk_stub_host_map & m : hlthunk_stub_host_maps_get()) {
        const uint32_t base = (uint32_t) (m.dev_va & 0xFFFFFFFFull);
        if (core_addr >= base && (uint64_t) (core_addr - base) < m.size) {
            return (uint8_t *) m.host + (core_addr - base);
        }
    }
    return nullptr;
}

uint64_t hlthunk_host_memory_map(int fd, void * host_virt_addr, uint64_t hint_addr, uint64_t host_size) {
    (void) fd;

    if (host_virt_addr == nullptr) {
        return 0;
    }
    // honor the hint like the driver's ARC-on-host windows do (the caller's
    // core addressing depends on it); fall back to identity when unhinted
    const uint64_t dev_va = hint_addr != 0 ? hint_addr : (uint64_t) host_virt_addr;

    for (hlthunk_stub_host_map & m : hlthunk_stub_host_maps_get()) {
        if (m.dev_va == dev_va) {
            m.host = host_virt_addr;
            m.size = host_size;
            return dev_va;
        }
    }
    hlthunk_stub_host_maps_get().push_back({ dev_va, host_virt_addr, host_size });
    return dev_va;
}

int hlthunk_memory_unmap(int fd, uint64_t device_virt_addr) {
    (void) fd;
    std::vector<hlthunk_stub_host_map> & maps = hlthunk_stub_host_maps_get();
    for (size_t i = 0; i < maps.size(); i++) {
        if (maps[i].dev_va == device_virt_addr) {
            maps.erase(maps.begin() + (std::ptrdiff_t) i);
            break;
        }
    }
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
    (void) flags;
    return hlthunk_host_memory_map(fd, host_virt_addr, hint_addr, host_size);
}

// --- command submission: Tier-1 journal + Tier-2 interpretation --------------
//
// The stub does NOT model the QMAN/TPC engines (design-notes §6). It parses
// every submitted CB with the vendored gaudi2 packet layouts, rejects
// malformed streams, journals opcode sequences for the tests, and interprets
// exactly the packet classes that have host-side meaning under the identity
// mapping: LIN_DMA moves bytes (or memsets), MSG_LONG writes to device
// memory, and the sync-manager packet classes (SOB writes, monitor config/
// arm, CQ config) run against the small SM model below — so a sched-ARC
// submission's completion (SOB inc -> monitor fire -> CQ counter bump) is
// observable in the mapped CQ memory exactly like on hardware. CP_DMA /
// LOAD_AND_EXE / WREG_* are counted, never simulated.

// --- mini sync manager (SOBs, monitors, CQs) — the rung-1 v2 completion path

namespace gsc_glbl = ggml::gaudi::sm_glbl;  // per-dcore SM block constants
namespace gsc_objs = ggml::gaudi::sm_objs;
namespace gsc      = ggml::gaudi;           // FW/DCCM register offsets (scal headers)
using gsc::ENGINE_ARC_REG_CANARY;
using gsc::ENGINE_ARC_REG_ENG_TYPE;
using gsc::ENGINE_ARC_REG_HEARTBEAT;

struct hlthunk_stub_sm {
    struct mon {
        uint32_t config = 0;    // mon_config word (cq_en bit 4, lbw_en bit 8)
        uint32_t pay_addrl = 0; // cq_enable: the target CQ id
        uint32_t pay_addrh = 0;
        uint32_t pay_data  = 0; // payload: counter increment / stored word
        bool     armed     = false;
        uint32_t sob_id    = 0;
        uint8_t  mode      = 0;  // 1 = SOB_EQUAL
        uint16_t val       = 0;  // arm threshold
    };
    struct cq {
        uint64_t base      = 0;  // device VA of the CQ buffer (host ptr here)
        uint32_t size_log2 = 0;
        uint32_t intid     = 0;
        bool     inc_mode  = false;
        uint64_t pi        = 0;  // payload-mode write cursor
    };

    // keyed by (dcore << 24) | id — the same numeric ids mean different
    // pools per dcore on hardware, and the rungs use dcore1-3
    static uint32_t key(uint32_t dcore, uint32_t id) { return (dcore << 24) | id; }

    std::unordered_map<uint32_t, uint16_t> sobs;
    std::unordered_map<uint32_t, mon>      mons;
    std::unordered_map<uint32_t, cq>       cqs;
};

static hlthunk_stub_sm & hlthunk_stub_sm_get() {
    static hlthunk_stub_sm sm;
    return sm;
}

static bool hlthunk_stub_debug_mode_val = false;

static bool hlthunk_stub_debug_mode_get() {
    return hlthunk_stub_debug_mode_val;
}

// register-shadow buffers: on the card, dcore1-3's OBJS and GLBL blocks are
// user-mappable, so the rungs read back what they programmed. The stub keeps
// the same shadow (and still routes the writes through the model).
static uint8_t * hlthunk_stub_shadow(uint32_t dcore, bool glbl) {
    static uint8_t * objs[4] = {};
    static uint8_t * glbls[4] = {};
    uint8_t *&         p    = glbl ? glbls[dcore] : objs[dcore];
    if (p == nullptr) {
        p = (uint8_t *) calloc(1, 0x20000);
    }
    return p;
}

static void hlthunk_stub_sm_fire(hlthunk_stub_sm & sm, uint32_t dcore, hlthunk_stub_sm::mon & m) {
    const bool cq_en = (m.config & (1u << 4)) != 0;
    if (!cq_en) {
        return;
    }
    auto it = sm.cqs.find(hlthunk_stub_sm::key(dcore, m.pay_addrl));
    if (it == sm.cqs.end()) {
        return;  // unconfigured CQ: the write is dropped, like on HW
    }
    hlthunk_stub_sm::cq & c = it->second;
    if (getenv("GAUDI_STUB_TRACE") != nullptr) {
        fprintf(stderr, "stub: monitor fire -> cq base=0x%llx inc=%d data=%u\n",
                (unsigned long long) c.base, (int) c.inc_mode, m.pay_data);
    }
    if (c.inc_mode) {
        *(volatile uint64_t *) (uintptr_t) c.base += m.pay_data;
    } else {
        const uint64_t mask = (1ull << (c.size_log2 - 2)) - 1;  // u32 entries
        *(volatile uint32_t *) (uintptr_t) (c.base + (c.pi & mask) * 4) = m.pay_data;
        c.pi++;
    }
    m.armed = false;  // fires once per arm
}

static void hlthunk_stub_sm_sob_write(hlthunk_stub_sm & sm, uint32_t dcore, uint32_t sob_id,
                                      uint16_t value, bool inc) {
    const uint32_t        key = hlthunk_stub_sm::key(dcore, sob_id);
    const uint16_t        v   = inc ? (uint16_t) (sm.sobs[key] + value) : value;
    sm.sobs[key]              = v;

    for (auto & kv : sm.mons) {
        if ((kv.first >> 24) != dcore) {
            continue;
        }
        hlthunk_stub_sm::mon & m = kv.second;
        if (!m.armed || m.sob_id != sob_id) {
            continue;
        }
        const bool eq = m.mode != 0 && v == m.val;
        const bool ge = m.mode == 0 && v >= m.val;
        if (eq || ge) {
            hlthunk_stub_sm_fire(sm, dcore, m);
        }
    }
}

// MSG_LONG into the SM CQ-config register banks records CQ geometry instead
// of writing "device memory" (the register space is not real memory). Only
// dcore1-3 blocks are decoded, like the card (§17.2: dcore0's is dark).
static bool hlthunk_stub_sm_cq_config(hlthunk_stub_sm & sm, uint64_t addr, uint32_t value) {
    // a dcore's stride holds its OBJS block first and GLBL 0x1E000 in; index
    // by the stride base so every dcore resolves
    const uint64_t base0 = gsc_glbl::OBJS_DCORE0_BASE;
    if (addr < base0 || addr >= base0 + 4 * gsc_glbl::DCORE_STRIDE) {
        return false;
    }
    // all four dcores are modelled: on the card dcore0's GLBL block is dark
    // (§17.2), which the rungs respect by targeting dcore1-3; the CI
    // completion path still programs dcore0 and must see its CQ fire
    const uint64_t rel     = addr - base0;
    const uint32_t dcore   = (uint32_t) (rel / gsc_glbl::DCORE_STRIDE);
    uint64_t       in_dcore = rel % gsc_glbl::DCORE_STRIDE;
    const uint64_t glbl_off = gsc_glbl::GLBL_DCORE0_BASE - gsc_glbl::OBJS_DCORE0_BASE;  // 0x1E000
    if (in_dcore < glbl_off) {
        return false;  // OBJS block: monitor/SOB registers, not CQ config
    }
    const uint64_t off = in_dcore - glbl_off;
    struct bank { uint32_t base; uint8_t kind; };
    static const bank banks[] = {
        {gsc_glbl::CQ_BASE_ADDR_L, 0},
        {gsc_glbl::CQ_BASE_ADDR_H, 1},
        {gsc_glbl::CQ_SIZE_LOG2, 2},
        {gsc_glbl::LBW_DATA, 5},
        {gsc_glbl::CQ_INC_MODE, 6},
        {gsc_glbl::LBW_ADDR_L, 3},
        {gsc_glbl::LBW_ADDR_H, 4},
    };
    for (const bank & bk : banks) {
        if (off >= bk.base && off < bk.base + gsc_glbl::CQS_PER_SM * 4 && ((off - bk.base) & 3) == 0) {
            const uint32_t id = (uint32_t) ((off - bk.base) / 4);
            if (off < 0x20000) {
                memcpy(hlthunk_stub_shadow(dcore, /*glbl*/ true) + off, &value, sizeof(value));
            }
            hlthunk_stub_sm::cq & c = sm.cqs[hlthunk_stub_sm::key(dcore, id)];
            switch (bk.kind) {
                case 0: c.base = (c.base & 0xFFFFFFFF00000000ull) | value; break;
                case 1: c.base = (c.base & 0xFFFFFFFFull) | ((uint64_t) value << 32); break;
                case 2: c.size_log2 = value; break;
                case 5: c.intid = value; break;
                case 6: c.inc_mode = value != 0; break;
                default: break;  // LBW doorbell addr: no host-side effect
            }
            return true;
        }
    }
    return false;
}

// one MSG_SHORT against the SM model (base 0 = monitor regs, 1 = SOB array).
// msg_short reaches the *executing QMAN's own dcore* SM; the stub has no
// per-QMAN context, so dcore comes from the submission (hlthunk_stub_sm_msg_short
// callers pass the chunk's qid-derived dcore, defaulting to dcore0).
static void hlthunk_stub_sm_msg_short(hlthunk_stub_sm & sm, uint32_t dcore, uint32_t ctl, uint32_t value) {
    const uint16_t off  = (uint16_t) (ctl & 0xFFFF);
    const uint8_t  base = (uint8_t) ((ctl >> 22) & 0x3);  // base:2 sits below opcode:5

    if (base == 1) {
        // so_upd: sync_value:15 | long_mode@24 | mode@31 (SET=0, INC=1)
        const uint16_t v = value & 0x7FFF;
        const bool     inc = (value & (1u << 31)) != 0;
        hlthunk_stub_sm_sob_write(sm, dcore, off / 4, v, inc);
        return;
    }
    if (base != 0) {
        return;
    }
    // monitor registers, offsets relative to MON_PAY_ADDRL_0
    const uint32_t rel = (uint32_t) off;
    if (rel < 0x2000 && (rel & 3) == 0) {  // PAY_ADDRL + mon*4
        sm.mons[hlthunk_stub_sm::key(dcore, rel / 4)].pay_addrl = value;
    } else if (rel >= 0x2000 && rel < 0x4000 && ((rel - 0x2000) & 3) == 0) {  // PAY_ADDRH
        sm.mons[hlthunk_stub_sm::key(dcore, (rel - 0x2000) / 4)].pay_addrh = value;
    } else if (rel >= 0x4000 && rel < 0x6000 && ((rel - 0x4000) & 3) == 0) {  // PAY_DATA
        sm.mons[hlthunk_stub_sm::key(dcore, (rel - 0x4000) / 4)].pay_data = value;
    } else if (rel >= 0x6000 && rel < 0x8000 && ((rel - 0x6000) & 3) == 0) {  // MON_ARM
        hlthunk_stub_sm::mon & m   = sm.mons[hlthunk_stub_sm::key(dcore, (rel - 0x6000) / 4)];
        const uint8_t         grp  = value & 0xFF;
        const uint8_t         mask = (value >> 8) & 0xFF;
        int                   bit  = -1;
        for (int i = 0; i < 8; i++) {
            if ((mask & (1u << i)) == 0) {
                bit = i;
                break;
            }
        }
        m.sob_id = grp * 8 + (bit >= 0 ? (uint32_t) bit : 0);
        m.mode   = (value >> 16) & 0x1;
        m.val    = (uint16_t) ((value >> 17) & 0x7FFF);
        m.armed  = true;
    } else if (rel >= 0x8000 && ((rel - 0x8000) & 3) == 0) {  // MON_CONFIG
        sm.mons[hlthunk_stub_sm::key(dcore, (rel - 0x8000) / 4)].config = value;
    }
}

// MSG_LONG into a dcore's OBJS block (the long-form monitor/SOB path in
// gaudi-scal-sync) — routed into the same model as the msg_short writes.
// Returns false when the address is not an SM objects register.
static bool hlthunk_stub_sm_msg_long(hlthunk_stub_sm & sm, uint64_t addr, uint32_t value) {
    if (getenv("GAUDI_STUB_TRACE") != nullptr) {
        fprintf(stderr, "stub: sm_msg_long addr=0x%llx val=0x%08x\n", (unsigned long long) addr, value);
    }
    const uint64_t base0 = gsc_glbl::OBJS_DCORE0_BASE;
    if (addr < base0 || addr >= base0 + 4 * gsc_glbl::DCORE_STRIDE) {
        return false;
    }
    const uint64_t rel   = addr - base0;
    const uint32_t dcore = (uint32_t) (rel / gsc_glbl::DCORE_STRIDE);
    const uint64_t off   = rel % gsc_glbl::DCORE_STRIDE;
    const uint32_t key   = hlthunk_stub_sm::key(dcore, (uint32_t) (off / 4));
    if (off < 0x20000) {  // the modelled OBJS register area, not a hole in the stride
        memcpy(hlthunk_stub_shadow(dcore, /*glbl*/ false) + off, &value, sizeof(value));
    }

    if (off < 4 * gsc_objs::SOBS_PER_SM) {
        const uint32_t sob_id = (uint32_t) (off / 4);
        const bool     inc    = (value & gsc_objs::SOB_INC_BIT) != 0;
        const uint16_t v      = (uint16_t) (value & gsc_objs::SOB_VAL_MASK);
        hlthunk_stub_sm_sob_write(sm, dcore, sob_id, v, inc);
        return true;
    }
    if (off >= 0x8000 && off < 0x10000 + 4 * gsc_objs::MONITORS_PER_SM) {  // 5 banks
        // monitor banks: MON_PAY_ADDRL / ADDRH / DATA / ARM / CONFIG
        const uint32_t mon = (uint32_t) ((off - 0x8000) & 0x1FFF) / 4;
        const uint32_t bank = (uint32_t) ((off - 0x8000) >> 13);  // 0..4
        hlthunk_stub_sm::mon & m = sm.mons[hlthunk_stub_sm::key(dcore, mon)];
        switch (bank) {
            case 0: m.pay_addrl = value; break;
            case 1: m.pay_addrh = value; break;
            case 2: m.pay_data = value; break;
            case 3: {
                const uint8_t grp  = value & 0xFF;
                const uint8_t mask = (value >> 8) & 0xFF;
                int           bit  = -1;
                for (int i = 0; i < 8; i++) {
                    if ((mask & (1u << i)) == 0) {
                        bit = i;
                        break;
                    }
                }
                m.sob_id = grp * 8 + (bit >= 0 ? (uint32_t) bit : 0);
                m.mode   = (value >> 16) & 0x1;
                m.val    = (uint16_t) ((value >> 17) & 0x7FFF);
                m.armed  = true;
                break;
            }
            default: m.config = value; break;
        }
        return true;
    }
    (void) key;
    return false;
}

struct hlthunk_stub_journal {
    std::vector<ggml_gaudi_stub_journal_entry> entries;
    uint64_t                                   next_seq = 1;
};

static hlthunk_stub_journal & hlthunk_stub_journal_get() {
    static hlthunk_stub_journal journal;
    return journal;
}

static bool hlthunk_stub_parse_cb(uint64_t cb_addr, uint32_t cb_size, ggml_gaudi_stub_journal_entry & e,
                                  uint32_t dcore = 0) {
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

            if (getenv("GAUDI_STUB_TRACE") != nullptr) {
                fprintf(stderr, "stub: lin_dma src=0x%llx dst=0x%llx size=%u\n",
                        (unsigned long long) src, (unsigned long long) dst, tsize);
            }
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

        if (opcode == PACKET_MSG_SHORT) {
            // packet layout {value:u32, ctl:u32} — value first (vendor header)
            uint32_t value, ctl;
            memcpy(&value, p + off, 4);
            memcpy(&ctl, p + off + 4, 4);
            hlthunk_stub_sm_msg_short(hlthunk_stub_sm_get(), dcore, ctl, value);
        }

        if (opcode == PACKET_MSG_LONG) {
            uint32_t value, ctl;
            uint64_t addr;
            memcpy(&value, p + off, 4);
            memcpy(&ctl, p + off + 4, 4);
            memcpy(&addr, p + off + 8, 8);
            // a full-address write: SM registers configure the model, anything
            // else lands in (identity-mapped) device memory
            if (getenv("GAUDI_STUB_TRACE") != nullptr) {
                fprintf(stderr, "stub: msg_long addr=0x%llx val=0x%08x\n", (unsigned long long) addr,
                        value);
            }
            if (!hlthunk_stub_sm_cq_config(hlthunk_stub_sm_get(), addr, value) &&
                !hlthunk_stub_sm_msg_long(hlthunk_stub_sm_get(), addr, value) &&
                addr < 0x1000000000000ull) {  // device-fabric addresses are not host memory
                *(volatile uint32_t *) (uintptr_t) addr = value;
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
        e.chunk_index = (uint16_t) i;  // position inside this CS (S1 evidence)
        e.chunk_count = (uint16_t) in->num_chunks_execute;
        // msg_short SM writes reach the *submitting QMAN's own dcore* SM
        // (§17.2); derive it from the queue id like the driver does
        const uint32_t dcore = ggml::gaudi::gaudi2_qid_dcore(e.qid);
        if (!hlthunk_stub_parse_cb(c->cb_handle, c->cb_size, e, dcore < 4 ? dcore : 0)) {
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

// --- sched-ARC transport (rung-1 v2) ------------------------------------------
//
// HL_DEBUG_OP_SET_MODE flips the device debug-mode gate; SCHED_SUBMIT_BUF is
// the envelope carrier: params must name queue 0 and a 4-byte-multiple
// buffer <= MAX_SCHEDULER_BUF_SIZE (128), and while debug mode is off the
// call fails exactly like the real EPERM gate. A dispatch-static-ECB
// envelope is decoded, journaled (sched_arc=1 + cpu/group), and its ECB runs
// through the Tier-2 interpreter above — so the completion machinery (SOB ->
// monitor -> CQ counter) plays out in stub memory.

int hlthunk_debug(int fd, struct hl_debug_args * debug) {
    (void) fd;
    if (!debug) return -1;

    if (debug->op == GAUDI_HL_DEBUG_OP_SET_MODE) {
        hlthunk_stub_debug_mode_val = debug->enable != 0;
        return 0;
    }

    if (debug->op != GAUDI_HL_DEBUG_OP_SCHED_SUBMIT_BUF) {
        return -1;  // no other debug op is modeled
    }
    if (!hlthunk_stub_debug_mode_get()) {
        return -1;  // the EPERM gate
    }
    if (debug->input_size != sizeof(struct hl_debug_params_scheduler) || debug->input_ptr == 0) {
        return -1;
    }

    struct hl_debug_params_scheduler sched;
    memcpy(&sched, (const void *) (uintptr_t) debug->input_ptr, sizeof(sched));
    if (sched.cpu_id != 0 || sched.queue_id != 0 || sched.buffer == 0) {
        return -1;
    }
    if (sched.size == 0 || (sched.size & 3) != 0 || sched.size > 128) {
        return -1;
    }

    uint32_t words[5] = {};
    if (sched.size > sizeof(words)) {
        return -1;
    }
    memcpy(words, (const void *) (uintptr_t) sched.buffer, sched.size);
    const uint32_t opcode = words[0] & 0x1F;

    hlthunk_stub_journal & j = hlthunk_stub_journal_get();
    ggml_gaudi_stub_journal_entry e;
    memset(&e, 0, sizeof(e));
    e.sched_arc = 1;

    if (opcode == 0) {  // SCHED_ARC_CMD_DISPATCH_STATIC_ECB
        if (sched.size != 20) {
            return -1;  // the dispatch envelope is exactly 20 bytes
        }
        e.arc_cpu_id     = words[2];
        e.arc_eng_group  = (words[0] >> 10) & 0xF;
        e.cb_size        = words[1];
        const uint64_t addr = (uint64_t) words[3] | ((uint64_t) words[4] << 32);
        if (!hlthunk_stub_parse_cb(addr, e.cb_size, e)) {
            e.malformed = 1;
            j.entries.push_back(e);
            return -1;
        }
    } else if (opcode == 1) {  // SCHED_ARC_CMD_NOP
        e.cb_size = sched.size;
    } else {
        return -1;
    }

    e.seq = j.next_seq++;
    j.entries.push_back(e);
    return 0;
}

int hlthunk_get_sync_manager_info(int fd, int dcore_id, struct hlthunk_sync_manager_info * info) {
    (void) fd;
    (void) dcore_id;
    if (!info) return -1;
    // first user-available ids in each pool (matches what the real driver
    // reports for dcore0; the completion DB takes these verbatim)
    info->first_available_sync_object = 1;
    info->first_available_monitor     = 1;
    info->first_available_cq          = 1;
    info->reserved                    = 0;
    return 0;
}

// §H4 FW bring-up: core halt/run is modelled only for the stepped FW
// emulator below (ggml_gaudi_stub_fw_step) — RUN arms a core, the step writes
// its pre-init state and then keeps the heartbeat ticking once the host has
// written the canary, exactly the timeline scal's capture shows (§17).
struct hlthunk_stub_core {
    bool     running  = false;
    bool     is_sched = false;
    uint32_t eng_type = 0;
};
static std::unordered_map<uint32_t, hlthunk_stub_core> & hlthunk_stub_cores_get() {
    static std::unordered_map<uint32_t, hlthunk_stub_core> cores;
    return cores;
}

static bool hlthunk_stub_is_scheduler_core(uint32_t cpu) {
    return cpu <= 5;  // 0-3 ARC farm, 4/5 the MME-slave schedulers
}

int hlthunk_engines_command(int fd, const uint32_t * engine_ids, uint32_t num_engines,
                            enum hl_engine_command command) {
    (void) fd;
    if (engine_ids == nullptr || num_engines == 0) {
        return -1;
    }
    auto & cores = hlthunk_stub_cores_get();
    for (uint32_t i = 0; i < num_engines; i++) {
        hlthunk_stub_core & c = cores[engine_ids[i]];
        c.is_sched            = hlthunk_stub_is_scheduler_core(engine_ids[i]);
        c.running             = command == HL_ENGINE_CORE_RUN;
        if (command == HL_ENGINE_CORE_HALT) {
            c.eng_type = 0;
        }
    }
    return 0;
}

// one FW tick: pre-init (eng_type/sched_type) then post-init (heartbeat, once
// the host has written the canary). Exported so the rungs can step it in
// their poll loops instead of relying on a background thread.
extern "C" uint32_t ggml_gaudi_stub_fw_step(int fd) {
    (void) fd;
    constexpr uint32_t CANARY_VAL = 0x00010000;  // SCAL_INIT_COMPLETED
    uint32_t           ticks      = 0;
    for (auto & kv : hlthunk_stub_cores_get()) {
        hlthunk_stub_core & c = kv.second;
        if (!c.running) {
            continue;
        }
        const uint64_t block = ggml::gaudi::scal_init_dccm_block(kv.first);
        uint32_t       size  = 0;
        uint64_t       handle = 0;
        if (block == 0 || hlthunk_get_hw_block(fd, block, &size, &handle) != 0 || handle == 0) {
            continue;
        }
        uint8_t * dccm = (uint8_t *) (uintptr_t) handle;
        if (c.is_sched) {
            uint32_t type = 0;
            memcpy(&type, dccm + gsc::SCHED_REG_SCHED_TYPE, sizeof(type));
            if (type == 0) {
                type = 1;  // scheduler_type_t: alive
                memcpy(dccm + gsc::SCHED_REG_SCHED_TYPE, &type, sizeof(type));
                ticks++;
                continue;
            }
            uint32_t canary = 0;
            memcpy(&canary, dccm + gsc::SCHED_REG_CANARY, sizeof(canary));
            if (canary == CANARY_VAL) {
                uint32_t hb = 0;
                memcpy(&hb, dccm + gsc::SCHED_REG_HEARTBEAT, sizeof(hb));
                memcpy(dccm + gsc::SCHED_REG_HEARTBEAT, &(++hb), sizeof(hb));
                ticks++;
            }
            continue;
        }
        uint32_t type = 0;
        memcpy(&type, dccm + gsc::ENGINE_ARC_REG_ENG_TYPE, sizeof(type));
        if (type == 0) {
            // pre-init: TPC (6-29) reports 1, PDMA (41/42) 2, others 1
            type = (kv.first == 41 || kv.first == 42) ? 2 : 1;
            memcpy(dccm + gsc::ENGINE_ARC_REG_ENG_TYPE, &type, sizeof(type));
            ticks++;
            continue;
        }
        uint32_t canary = 0;
        memcpy(&canary, dccm + gsc::ENGINE_ARC_REG_CANARY, sizeof(canary));
        if (canary == CANARY_VAL) {
            uint32_t hb = 0;
            memcpy(&hb, dccm + gsc::ENGINE_ARC_REG_HEARTBEAT, sizeof(hb));
            memcpy(dccm + gsc::ENGINE_ARC_REG_HEARTBEAT, &(++hb), sizeof(hb));
            ticks++;
        }
    }
    return ticks;
}

int hlthunk_wait_for_interrupt(int fd, void * addr, uint64_t target_value, uint32_t interrupt_id,
                               uint64_t timeout_us, uint32_t * status) {
    (void) fd; (void) interrupt_id; (void) timeout_us;
    if (!addr || !status) return -1;
    *status = *(volatile uint64_t *) addr >= target_value ? GAUDI_HL_WAIT_CS_STATUS_COMPLETED :
                                                            GAUDI_HL_WAIT_CS_STATUS_BUSY;
    return 0;
}

int hlthunk_wait_for_interrupt_by_handle(int fd, uint64_t cq_counters_handle, uint64_t cq_counters_offset,
                                         uint64_t target_value, uint32_t interrupt_id, uint64_t timeout_us,
                                         uint32_t * status) {
    // under the stub the handle IS the host pointer of the mapped CQ
    return hlthunk_wait_for_interrupt(fd, (void *) (uintptr_t) (cq_counters_handle + cq_counters_offset),
                                      target_value, interrupt_id, timeout_us, status);
}

// --- Tier-3: ARC block maps + the scheduler ccb emulator --------------------
//
// The production scheduler FW is reached through two mmap'd ARC blocks (its
// DCCM registers and the ACP PI doorbells) plus host memory mapped into the
// ARC's PCI window. The stub keeps all three as plain memory so the transport
// code under test runs unmodified; the "firmware" itself runs only inside
// ggml_gaudi_stub_scal_step().

namespace gsc = ggml::gaudi;

struct hlthunk_stub_scal {
    uint8_t * dccm = nullptr;  // sched_registers_t image (ccb[32] + regs)
    uint8_t * acp  = nullptr;  // ACP block: PI doorbells
    uint8_t * aux  = nullptr;  // AUX block: scratchpads + region registers
    uint32_t  ci[gsc::SCHED_ARC_MAX_STREAMS] = {};  // per-stream consumer index (bytes)
    uint64_t  recipe_base[8] = {};                  // UPDATE_RECIPE_BASE_V2 image
};

static hlthunk_stub_scal & hlthunk_stub_scal_get() {
    static hlthunk_stub_scal state = [] {
        hlthunk_stub_scal s;
        s.dccm = (uint8_t *) calloc(1, 0x10000);  // a full ARC DCCM (a scheduler image is 64 KB)
        s.acp  = (uint8_t *) calloc(1, 0x1000);
        s.aux  = (uint8_t *) calloc(1, 0x1000);
        if (s.dccm != nullptr) {
            const uint32_t type = 1;  // a plausible scheduler_type_t
            memcpy(s.dccm + gsc::SCHED_REG_SCHED_TYPE, &type, sizeof(type));
        }
        return s;
    }();
    return state;
}

// the FW bring-up path maps every DCCM block it loads (schedulers, TPC/MME/
// PDMA QMAN ARCs); lazily allocate one buffer per known block address
struct hlthunk_stub_dccm_block {
    uint8_t * host = nullptr;
    uint32_t  size = 0;
};

static std::unordered_map<uint64_t, hlthunk_stub_dccm_block> & hlthunk_stub_dccm_blocks_get() {
    static std::unordered_map<uint64_t, hlthunk_stub_dccm_block> blocks;
    return blocks;
}

// a DCCM block address this stub models (any core scal_init_dccm_block knows)
static bool hlthunk_stub_dccm_addr_known(uint64_t addr) {
    for (uint32_t core = 0; core <= 42; core++) {
        if (ggml::gaudi::scal_init_dccm_block(core) == addr) {
            return true;
        }
    }
    return false;
}

static uint8_t * hlthunk_stub_dccm_block_for(uint64_t addr, uint32_t * size) {
    auto & blocks = hlthunk_stub_dccm_blocks_get();
    auto   it     = blocks.find(addr);
    if (it == blocks.end()) {
        hlthunk_stub_dccm_block b;
        b.size = 0x10000;  // one ARC DCCM, 64 KB
        b.host = (uint8_t *) calloc(1, b.size);
        if (b.host == nullptr) {
            return nullptr;
        }
        it = blocks.emplace(addr, b).first;
    }
    *size = it->second.size;
    return it->second.host;
}

int hlthunk_get_hw_block(int fd, uint64_t block_address, uint32_t * block_size, uint64_t * handle) {
    (void) fd;
    if (block_size == nullptr || handle == nullptr) {
        return -1;
    }
    // h1466: the real driver maps the ARC0 DCCM0 / ACP blocks without debug
    // mode (card evidence: scal_stream acquire succeeds with
    // GGML_GAUDI_ARC_DEBUG off, so the hw-block ioctl is not gated for these
    // two blocks). Keep the debug-mode gate for the other modelled blocks
    // (the card does not cover them).
    const bool arc0_stream_block = block_address == gsc::ARC0_DCCM0_BASE || block_address == gsc::ARC0_ACP_ENG_BASE;
    if (!hlthunk_stub_debug_mode_get() && !arc0_stream_block) {
        return -1;
    }

    hlthunk_stub_scal & st     = hlthunk_stub_scal_get();
    uint8_t *           block  = nullptr;
    uint32_t            size   = 0x1000;
    if (block_address == gsc::ARC0_DCCM0_BASE) {
        block = st.dccm;      // shared with the ccb-transport emulator
        size  = 0x10000;      // a scheduler image covers the full 64 KB DCCM
    } else if (block_address == gsc::ARC0_ACP_ENG_BASE) {
        block = st.acp;
    } else if (block_address == gsc::ARC0_AUX_BASE) {
        block = st.aux;
    } else if (hlthunk_stub_dccm_addr_known(block_address + 0x1000)) {
        // scal's AUX window is DCCM-0x1000, 4096 B (API-level oracle trace,
        // notes §22); the stub shares ARC0's shadow for every core
        block = st.aux;
    } else if (hlthunk_stub_dccm_addr_known(block_address)) {
        block = hlthunk_stub_dccm_block_for(block_address, &size);
    } else if (block_address >= gsc_glbl::OBJS_DCORE0_BASE &&
               block_address < gsc_glbl::OBJS_DCORE0_BASE + 4 * gsc_glbl::DCORE_STRIDE) {
        const uint32_t dcore = (uint32_t) ((block_address - gsc_glbl::OBJS_DCORE0_BASE) /
                                           gsc_glbl::DCORE_STRIDE);
        block = hlthunk_stub_shadow(dcore, /*glbl*/ false);
        size  = 0x20000;
    } else if (block_address >= gsc_glbl::GLBL_DCORE0_BASE &&
               block_address < gsc_glbl::GLBL_DCORE0_BASE + 4 * gsc_glbl::DCORE_STRIDE) {
        const uint32_t dcore = (uint32_t) ((block_address - gsc_glbl::GLBL_DCORE0_BASE) /
                                           gsc_glbl::DCORE_STRIDE);
        block = hlthunk_stub_shadow(dcore, /*glbl*/ true);
        size  = 0x20000;
    }
    if (block == nullptr) {
        return -1;  // only the ARC DCCM/ACP/AUX blocks are modelled
    }

    *block_size = size;
    *handle     = (uint64_t) (uintptr_t) block;  // the handle IS the block pointer (stub convention)
    return 0;
}

char * hlthunk_get_version() {
    // mirrors the pinned hl-thunk-open build's self-identification
    static char version[] = "hl-thunk stub (1.24.1-2a06732)";
    return version;
}

// --- Tier-3: the scheduler ccb emulator -------------------------------------

// walk the static ECB list a dispatch points at and run every static
// descriptor through the Tier-2 CB interpreter
static void hlthunk_stub_scal_run_static_list(const uint8_t * list, uint32_t stream_id, uint32_t engine_group,
                                              hlthunk_stub_scal & st, hlthunk_stub_journal & j) {
    uint32_t list_size = 0;
    memcpy(&list_size, list, sizeof(list_size));
    list_size = (list_size >> 8) & 0xFFFFFF;  // eng_arc_cmd_list_size_t.list_size

    uint32_t off = 4;  // past LIST_SIZE
    while (off + 4 <= list_size) {
        uint32_t word = 0;
        memcpy(&word, list + off, sizeof(word));
        const uint32_t cmd = word & 0xF;
        if (cmd == gsc::ECB_CMD_LIST_SIZE) {
            off += 4;
            continue;
        }
        // The engine FW decodes STATIC_DESC_V2 on nibble 5: Intel's FW inserts
        // SCHED_DMA_V2 = 4 and shifts the rest, so the vendored enum's 4 is
        // SCHED_DMA_V2 on the card (record §11.159, §11.180). Accept both the
        // FW-faithful 5 (what gaudi-scal-tpc-pass now emits via
        // ecb::kStaticDescV2Fw) and the stale vendored 4, so the stub models
        // both builders and the shipped MME carrier stays decodable.
        if (cmd == gsc::ECB_CMD_STATIC_DESC_V2 || cmd == 5u) {
            uint32_t addr_offset = 0;
            memcpy(&addr_offset, list + off + 4, sizeof(addr_offset));
            const uint32_t cpu_index  = (word >> 8) & 0xFF;
            const uint32_t cb_size    = (word >> 16) & 0x1FFF;
            const uint32_t addr_index = (word >> 29) & 0x7;
            const uint64_t target     = st.recipe_base[addr_index] + addr_offset;

            ggml_gaudi_stub_journal_entry e;
            memset(&e, 0, sizeof(e));
            e.qid           = 20;  // DCORE0_TPC_0_0 — the queue this backend launches on
            e.cb_size       = cb_size;
            e.scal_stream   = 1;
            e.scal_stream_id = stream_id;
            e.arc_cpu_id    = cpu_index;
            e.arc_eng_group = engine_group;
            if (hlthunk_stub_parse_cb(target, cb_size, e)) {
                e.seq = j.next_seq++;
            } else {
                e.malformed = 1;
            }
            j.entries.push_back(e);
            off += 8;
            continue;
        }
        if (cmd == gsc::ECB_CMD_NOP) {
            off += 4 + 4 * ((word >> 9) & 0x7FFFFF);
            continue;
        }
        return;  // a command class the stub does not model
    }
}

extern "C" uint32_t ggml_gaudi_stub_scal_step(int fd) {
    (void) fd;
    hlthunk_stub_scal & st = hlthunk_stub_scal_get();
    if (st.dccm == nullptr || st.acp == nullptr) {
        return 0;
    }

    // the FW heartbeat: one tick per step
    uint32_t heartbeat = 0;
    memcpy(&heartbeat, st.dccm + gsc::SCHED_REG_HEARTBEAT, sizeof(heartbeat));
    heartbeat++;
    memcpy(st.dccm + gsc::SCHED_REG_HEARTBEAT, &heartbeat, sizeof(heartbeat));

    hlthunk_stub_journal & j        = hlthunk_stub_journal_get();
    uint32_t               consumed = 0;

    for (uint32_t stream = 0; stream < gsc::SCHED_ARC_MAX_STREAMS; stream++) {
        const uint32_t ccb = stream * gsc::CCB_T_DWORDS * 4;
        uint32_t       ring_core = 0;
        uint32_t       ring_size = 0;
        memcpy(&ring_core, st.dccm + ccb + gsc::CCB_FIELD_ADDR, sizeof(ring_core));
        memcpy(&ring_size, st.dccm + ccb + gsc::CCB_FIELD_SIZE, sizeof(ring_size));
        if (ring_core == 0 || ring_size == 0) {
            continue;
        }

        const uint8_t * ring = (const uint8_t *) hlthunk_stub_host_from_core(ring_core);
        if (ring == nullptr) {
            continue;
        }

        // PI is (ring bytes) / (ring_size >> 16) — plain bytes for 64 KB
        uint32_t unit = ring_size >> 16;
        if (unit == 0) {
            unit = 1;
        }
        uint32_t pi = 0;
        memcpy(&pi, st.acp + stream * gsc::ACP_PI_REG_STRIDE, sizeof(pi));
        pi *= unit;

        uint32_t ci = st.ci[stream];
        for (uint32_t i = 0; i < ring_size / 4 && ci != pi; i++) {
            const uint32_t off = ci % ring_size;
            uint32_t       d0 = 0;
            memcpy(&d0, ring + off, sizeof(d0));
            const uint32_t opcode = d0 & 0x1F;
            uint32_t       len    = 0;

            if (opcode == gsc::SCHED_CMD_NOP) {
                len = 4 + 4 * ((d0 >> 5) & 0x7FFFFFF);
            } else if (opcode == gsc::SCHED_CMD_UPDATE_RECIPE_BASE_V2) {
                const uint32_t n_addrs = (d0 >> 5) & 0x7;
                len                    = (gsc::SCHED_PKT_UPDATE_RECIPE_HEADER_WORDS + 2 * n_addrs) * 4;
                for (uint32_t a = 0; a < n_addrs && a < 8; a++) {
                    uint32_t lo = 0;
                    uint32_t hi = 0;
                    memcpy(&lo, ring + (off + 8 + 8 * a) % ring_size, sizeof(lo));
                    memcpy(&hi, ring + (off + 12 + 8 * a) % ring_size, sizeof(hi));
                    const uint32_t index = (d0 >> (16 + 4 * a)) & 0xF;
                    if (index < 8) {
                        st.recipe_base[index] = (uint64_t) lo | ((uint64_t) hi << 32);
                    }
                }
            } else if (opcode == gsc::SCHED_CMD_DISPATCH_COMPUTE_ECB_LIST_V3) {
                len = gsc::SCHED_PKT_DISPATCH_ECB_LIST_WORDS * 4;
                uint32_t w1 = 0;
                uint32_t w2 = 0;
                memcpy(&w1, ring + (off + 4) % ring_size, sizeof(w1));
                memcpy(&w2, ring + (off + 8) % ring_size, sizeof(w2));
                // h627: reserved2:8 precedes the 24-bit field; the wire dword already
                // carries the address in bits 8..31 (scal: addr >> 8 into that field)
                const uint32_t dynamic_core = w2 & 0xFFFFFF00u;
                const uint32_t static_core  = dynamic_core + ((w1 & 0xFFFF) << 8);
                const uint32_t engine_group = (d0 >> 10) & 0xF;

                const uint8_t * static_list = (const uint8_t *) hlthunk_stub_host_from_core(static_core);
                if (static_list == nullptr) {
                    // the dispatch named memory we do not have: stop before it
                    break;
                }
                hlthunk_stub_scal_run_static_list(static_list, stream, engine_group, st, j);
            } else {
                break;  // unmodelled command: leave CI on it for triage
            }

            ci += len;
            consumed++;
        }
        st.ci[stream] = ci % ring_size;
    }

    return consumed;
}

extern "C" uint32_t ggml_gaudi_stub_scal_pi(int fd, uint32_t stream_id) {
    (void) fd;
    hlthunk_stub_scal & st = hlthunk_stub_scal_get();
    if (st.acp == nullptr || stream_id >= gsc::SCHED_ARC_MAX_STREAMS) {
        return 0;
    }
    uint32_t pi = 0;
    memcpy(&pi, st.acp + stream_id * gsc::ACP_PI_REG_STRIDE, sizeof(pi));
    return pi;
}

extern "C" uint32_t ggml_gaudi_stub_scal_ci(int fd, uint32_t stream_id) {
    (void) fd;
    hlthunk_stub_scal & st = hlthunk_stub_scal_get();
    if (stream_id >= gsc::SCHED_ARC_MAX_STREAMS) {
        return 0;
    }
    return st.ci[stream_id];
}

extern "C" void ggml_gaudi_stub_scal_reset(void) {
    hlthunk_stub_scal & st = hlthunk_stub_scal_get();
    if (st.dccm != nullptr) {
        memset(st.dccm, 0, 0x10000);
        const uint32_t type = 1;
        memcpy(st.dccm + gsc::SCHED_REG_SCHED_TYPE, &type, sizeof(type));
    }
    if (st.acp != nullptr) {
        memset(st.acp, 0, 0x1000);
    }
    if (st.aux != nullptr) {
        memset(st.aux, 0, 0x1000);
    }
    memset(st.ci, 0, sizeof(st.ci));
    memset(st.recipe_base, 0, sizeof(st.recipe_base));
    // the FW bring-up state: cores back to halted, per-core DCCMs cleared
    hlthunk_stub_cores_get().clear();
    for (auto & kv : hlthunk_stub_dccm_blocks_get()) {
        memset(kv.second.host, 0, kv.second.size);
    }
    // host-memory maps are owned by the map/unmap API contract, not the "FW"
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

extern "C" uint32_t ggml_gaudi_stub_debug_mode(void) {
    return hlthunk_stub_debug_mode_get() ? 1 : 0;
}
