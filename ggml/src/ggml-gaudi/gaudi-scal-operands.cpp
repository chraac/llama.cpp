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

// gaudi-scal-operands.cpp — h700: dlopen the scal ABI and hand the device to it
// (scal_init), so the operand path can allocate from scal's global_hbm pool.
// The seam is ON by default (h1332: 2026-12-10; only an explicit
// GGML_GAUDI_SCAL_OPERANDS=0 turns it off), and when off, this TU makes no
// dlopen and touches no scal symbol. On non-GNU hosts the whole body is a
// link-only stub.

#include "gaudi-scal-operands.h"

#if defined(__GNUC__) || defined(__clang__)

#include "gaudi-hlthunk-session.h"  // gaudi_session_for_fd: register the shim
#include "gaudi-sched-arc.h"        // gaudi_sched_arc_debug_mode_enter/release
#include "gaudi-ops.h"              // h1266: knob_getenv (the seam knob)
#include "gaudi-session-knobs.h"    // h1466: GGML_GAUDI_ARC_DEBUG (read once)
#include "vendor/scal/gaudi2_fw_config.h"  // h1317 Item 15: ARC_FW_* synapse config

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ggml::gaudi {

// h1317 Item 15: the ARC-FW synapse config for scal_init. Function-local static
// so it outlives the call (libscal copies it in its constructor). OFF passes
// nullptr exactly as every recorded arm did.
void * scal_fw_sync_config_arg(std::string * err) {
    if (err != nullptr) {
        err->clear();
    }
    const char * v = knob_getenv("GGML_GAUDI_SCAL_FW_SYNC_SCHEME");
    if (v == nullptr || v[0] == '\0') {
        return nullptr;  // OFF: the legacy scheme 0, nullptr exactly as today
    }
    if (std::strcmp(v, "1") != 0) {
        if (err != nullptr) {
            *err = std::string("GGML_GAUDI_SCAL_FW_SYNC_SCHEME must be unset/empty or exactly \"1\" (got \"") +
                   v + "\"); refusing scal_init rather than falling back to the legacy scheme 0";
        }
        return nullptr;
    }
    static fwcfg::arc_fw_synapse_config cfg{};
    static_assert(sizeof(cfg) == (size_t) fwcfg::ARC_FW_SYNAPSE_CONFIG_DWORDS * sizeof(uint32_t),
                  "arc_fw_synapse_config must be ARC_FW_SYNAPSE_CONFIG_DWORDS (16) dwords");
    cfg.params[0] = fwcfg::ARC_FW_GAUDI2_SYNC_SCHEME;  // sync_scheme_mode = 1 (Synapse's Gaudi2 value)
    fprintf(stderr,
            "ggml-gaudi: scal: ARC-FW sync scheme 1 (Gaudi2) passed to scal_init "
            "(GGML_GAUDI_SCAL_FW_SYNC_SCHEME)\n");
    return &cfg;
}

namespace {

// h1332: unset or empty is ON (the seam is the default). Exactly "0" is OFF,
// and any other value is ON. Shared with session_knobs' GGML_GAUDI_SCAL_COPY
// (gaudi-ops.h).
bool seam_on() {
    return scal_knob_follows_pass("GGML_GAUDI_SCAL_OPERANDS");
}

// scal's C structs (scal_buffer_info_t, scal_memory_pool_info) are declared in
// gaudi-scal-iface.h with the exact scal.h prototypes; the local spelling is
// kept for the existing call sites.
using scal_buffer_info = scal_buffer_info_t;

}  // namespace

scal_operands::~scal_operands() {
    destroy();
}

void scal_operands::destroy() {
    // An adopted handle (owned_ == false) is BORROWED: the caller made the
    // scal_init and holds the debug-mode refcount, so neither teardown runs
    // here. scal_destroy on it would be a second teardown of a live handle, and
    // releasing a debug hold adopt() never took would underflow the refcount.
    if (owned_ && scal_ != nullptr && iface_ != nullptr && iface_->destroy != nullptr) {
        iface_->destroy(scal_);
        scal_ = nullptr;
    }
    // libscal is intentionally NOT dlclose'd: other code may still hold
    // pointers into it, and a device is opened once per process (the probes
    // keep it loaded the same way).
    if (owned_ && fd_ >= 0) {
        // h1466: release only the debug-mode hold this handle actually took
        // (debug_held_); an open() with GGML_GAUDI_ARC_DEBUG off took none.
        if (debug_held_) {
            gaudi_sched_arc_debug_mode_release(fd_);
            debug_held_ = false;
        }
        fd_ = -1;
    }
}

std::unique_ptr<scal_operands> scal_operands::open(int fd) {
    // SEAM OFF: the only executed statements are this getenv and the return —
    // no dlopen, no scal symbol, no device call.
    if (!seam_on() || fd < 0) {
        return nullptr;
    }

    // h1466: the debug-mode enter is behind GGML_GAUDI_ARC_DEBUG (strict
    // opt-in, default OFF; read once in session_knobs). h295 recorded that
    // scal_init required the device in debug mode (debug mode, then the
    // production FW); with the knob OFF this enter is skipped and scal_init
    // still runs — the OFF arm is therefore an experiment, not a proven path.
    // Idempotent / refcounted per fd. The handle records whether it took the
    // hold so destroy() releases only a hold it owns.
    const bool arc_debug = session_knobs::instance().arc_debug();
    if (arc_debug && !gaudi_sched_arc_debug_mode_enter(fd)) {
        return nullptr;
    }

    std::unique_ptr<scal_operands> ops(new scal_operands());
    ops->fd_ = fd;  // so destroy() releases the debug hold this handle took on any failure
    ops->debug_held_ = arc_debug;

    // one dlopen + symbol resolve per scal context (kept on the shim, borrowed
    // by the stream / copy / MME-stream / completion helpers)
    std::string ierr;
    ops->iface_ = scal_iface::load(&ierr);
    if (ops->iface_ == nullptr) {
        return nullptr;  // destructor releases the debug hold
    }
    const scal_iface & sc = *ops->iface_;
    if (sc.scal_init == nullptr || sc.get_pool == nullptr || sc.alloc_aligned == nullptr ||
        sc.free_buf == nullptr || sc.buf_info == nullptr || sc.pool_info == nullptr || sc.destroy == nullptr) {
        return nullptr;
    }
    auto scal_init = sc.scal_init;
    auto get_pool  = sc.get_pool;

    // scal_init claims the whole DRAM for FullPool, so it must run before the
    // first hlthunk_device_memory_alloc on this fd. In the device ctor it runs
    // right after open_fd() and before memory_total. fwCfg is nullptr (the
    // probes' proven call) unless GGML_GAUDI_SCAL_FW_SYNC_SCHEME=1 selects the
    // Gaudi2 ARC-FW sync scheme 1 (h1317 Item 15); an invalid value refuses the
    // seam by name, never a silent fallback to OFF (parsed before the call).
    std::string fwerr;
    void *      fwcfg = scal_fw_sync_config_arg(&fwerr);
    if (!fwerr.empty()) {
        fprintf(stderr, "ggml-gaudi: scal: %s\n", fwerr.c_str());
        return nullptr;
    }
    void * sh = nullptr;
    if (scal_init(fd, ":/default.json", &sh, fwcfg) != 0 || sh == nullptr) {
        return nullptr;
    }
    ops->scal_ = sh;

    if (get_pool(sh, "global_hbm", &ops->pool_) != 0 || ops->pool_ == nullptr) {
        return nullptr;  // destructor scal_destroy's sh
    }

    // h738: the second pool (region 5, 128 MB) for the ELF/LUT and batch-mailbox
    // classes. Non-fatal: a card whose config omits it leaves it null, so only
    // those sites fail (and the seam-ON smoke names them) while the operand
    // class still comes up. get_pool may leave the out param untouched on
    // failure, so clear it explicitly.
    if (get_pool(sh, "hbm_shared", &ops->pool_shared_) != 0) {
        ops->pool_shared_ = nullptr;
    }

    // let the per-fd session (launch scratch) reach the pool by fd
    gaudi_session_for_fd(fd).set_scal_operands(ops.get());
    return ops;
}

std::unique_ptr<scal_operands> scal_operands::adopt(int fd, void * sh) {
    // ADOPT: the caller already ran scal_init (e.g. a bring-up rung's raw
    // handle) and only needs the operand shim + pools bound to it. scal_init is
    // NOT called here — a second init on an initialised device returns -5 (the
    // h628 trap) — and the caller keeps ownership of `sh` (owned_ stays false
    // so destroy() neither scal_destroy's it nor releases a debug hold).
    if (fd < 0 || sh == nullptr) {
        return nullptr;
    }

    std::unique_ptr<scal_operands> ops(new scal_operands());
    ops->fd_    = fd;      // recorded for diagnostics; owned_ == false gates teardown
    ops->owned_ = false;   // borrowed handle: the caller destroys it

    std::string ierr;
    ops->iface_ = scal_iface::load(&ierr);
    if (ops->iface_ == nullptr) {
        return nullptr;  // destructor touches neither scal nor debug
    }
    const scal_iface & sc = *ops->iface_;
    if (sc.get_pool == nullptr || sc.alloc_aligned == nullptr || sc.free_buf == nullptr ||
        sc.buf_info == nullptr || sc.pool_info == nullptr || sc.destroy == nullptr) {
        return nullptr;
    }
    auto get_pool = sc.get_pool;

    // the caller's already-initialised handle — no scal_init, no canary
    ops->scal_ = sh;

    if (get_pool(sh, "global_hbm", &ops->pool_) != 0 || ops->pool_ == nullptr) {
        return nullptr;  // destructor leaves sh alone (owned_ == false)
    }
    // the second pool (region 5, 128 MB) that carries the ELF/LUT class — this is
    // the pool gaudi-kernel-loader's upload takes when session_.scal() is set.
    // Non-fatal as in open(): a config that omits it leaves it null.
    if (get_pool(sh, "hbm_shared", &ops->pool_shared_) != 0) {
        ops->pool_shared_ = nullptr;
    }

    // NB: unlike open(), this does NOT bind the per-fd session — the caller does
    // gaudi_session_for_fd(fd).set_scal_operands(ops.get()) explicitly so the
    // binding is visible at the adoption site.
    return ops;
}

std::unique_ptr<scal_operands> scal_operands_open(int fd) {
    return scal_operands::open(fd);
}

void * scal_operands::alloc(pool p, size_t size, uint64_t * va, const char * tag) {
    (void) tag;
    if (va != nullptr) {
        *va = 0;
    }
    void * h = p == pool::hbm_shared ? pool_shared_ : pool_;
    if (h == nullptr || iface_ == nullptr || iface_->alloc_aligned == nullptr || iface_->buf_info == nullptr ||
        iface_->free_buf == nullptr) {
        return nullptr;
    }
    void * buf = nullptr;
    if (iface_->alloc_aligned(h, size, /*alignment*/ 256, &buf) != 0 || buf == nullptr) {
        return nullptr;
    }
    scal_buffer_info info = {};
    if (iface_->buf_info(buf, &info) != 0 || info.device_address == 0) {
        iface_->free_buf(buf);
        return nullptr;
    }
    if (va != nullptr) {
        *va = info.device_address;
    }
    // h738 dev print (seam-ON only; OFF never reaches alloc): one line per
    // site so the smoke can assert a non-zero VA for each of the five groups.
    // Compiled ONLY in a profiling build: with the scal pass as the default
    // route a release run printed one line per allocation (the user's request,
    // 2026-12-10).
#if defined(GGML_GAUDI_PROFILING)
    if (tag != nullptr) {
        fprintf(stderr, "[h738] scal alloc site=%s pool=%s size=%zu va=0x%llx\n", tag,
                p == pool::hbm_shared ? "hbm_shared" : "global_hbm", size,
                (unsigned long long) info.device_address);
    }
#endif
    return buf;
}

void scal_operands::free(void * buff) {
    if (buff != nullptr && iface_ != nullptr && iface_->free_buf != nullptr) {
        iface_->free_buf(buff);
    }
}

bool scal_operands::buffer_core_address(void * buff, uint32_t * core) const {
    if (core != nullptr) {
        *core = 0;
    }
    if (buff == nullptr || iface_ == nullptr || iface_->buf_info == nullptr) {
        return false;
    }
    scal_buffer_info info = {};
    if (iface_->buf_info(buff, &info) != 0 || info.core_address == 0) {
        return false;
    }
    if (core != nullptr) {
        *core = info.core_address;
    }
    return true;
}

bool scal_operands::pool_info(size_t * free_bytes, size_t * total_bytes) const {
    if (pool_ == nullptr || iface_ == nullptr || iface_->pool_info == nullptr) {
        return false;
    }
    scal_memory_pool_info info = {};
    if (iface_->pool_info(pool_, &info) != 0) {
        return false;
    }
    if (free_bytes != nullptr) {
        *free_bytes = (size_t) info.freeSize;
    }
    if (total_bytes != nullptr) {
        *total_bytes = (size_t) info.totalSize;
    }
    return true;
}

// h1479 L2: resolve the SRAM code pool once. Called with sram_mu_ held.
void scal_operands::resolve_sram_plan_locked(uint64_t sram_base, uint32_t sram_size) {
    if (sram_planned_) {
        return;
    }
    sram_planned_ = true;
    sram_pool_.reset(sram_code_pool_plan{});
    sram_code_pool_plan plan{};
    plan.data_bytes = sram_size;
    const bool on = session_knobs::instance().tpc_code_sram();
    if (!on) {
        return;  // knob off: byte for byte today's placement, nothing queried or logged
    }
    const char * why = nullptr;
    if (scal_ == nullptr || iface_ == nullptr) {
        why = "no scal handle";
    } else if (iface_->get_sram_size == nullptr) {
        why = "scal_get_sram_size unavailable";
    }
    if (why == nullptr) {
        uint32_t usable = iface_->get_sram_size(scal_);
        if (usable > sram_size) {
            usable = sram_size;  // never beyond the hardware aperture
        }
        plan = plan_sram_code_pool(sram_base, usable);
        if (plan.base == 0) {
            why = "no room for a code pool beside the data regions";
        }
    }
    if (why != nullptr) {
        fprintf(stderr, "ggml-gaudi: TPC code SRAM pool unavailable (%s, SRAM 0x%x at 0x%llx); "
                        "kernel text stays in HBM\n", why, sram_size, (unsigned long long) sram_base);
        return;
    }
    sram_pool_.reset(plan);
    fprintf(stderr,
            "ggml-gaudi: TPC code SRAM pool 0x%llx (%u B, %.1f KiB) below the scal nop slot; data below "
            "0x%llx (%u B of %u B SRAM)\n",
            (unsigned long long) plan.base, plan.size, (double) plan.size / 1024.0,
            (unsigned long long) (sram_base + plan.data_bytes), plan.data_bytes, sram_size);
}

bool scal_operands::sram_code_pool_info(uint64_t sram_base, uint32_t sram_size,
                                         sram_code_pool_plan * plan) {
    if (plan != nullptr) {
        *plan = {};
    }
    std::lock_guard<std::mutex> lock(sram_mu_);
    resolve_sram_plan_locked(sram_base, sram_size);
    if (sram_pool_.empty()) {
        return false;
    }
    if (plan != nullptr) {
        *plan = sram_pool_.plan();
    }
    return true;
}

bool scal_operands::sram_code_alloc(uint64_t sram_base, uint32_t sram_size, size_t size, uint64_t * va) {
    if (va != nullptr) {
        *va = 0;
    }
    std::lock_guard<std::mutex> lock(sram_mu_);
    resolve_sram_plan_locked(sram_base, sram_size);
    if (sram_pool_.empty()) {
        return false;
    }
    if (sram_pool_.alloc(size, va)) {
        return true;
    }
    if (!sram_exhausted_logged_) {
        sram_exhausted_logged_ = true;
        fprintf(stderr, "ggml-gaudi: TPC code SRAM pool exhausted (%u of %u B used, request %zu B); "
                        "falling back to HBM for this and later kernels\n", sram_pool_.used(),
                sram_pool_.plan().size, size);
    }
    return false;
}

} // namespace ggml::gaudi

#else  // non-GNU hosts: there is no dlopen/scal — link-only stubs, seam always off

namespace ggml::gaudi {

// h1317 Item 15: no scal on these hosts — always OFF (nullptr, empty error).
void * scal_fw_sync_config_arg(std::string * err) {
    if (err != nullptr) {
        err->clear();
    }
    return nullptr;
}

scal_operands::~scal_operands() = default;

std::unique_ptr<scal_operands> scal_operands::open(int) {
    return nullptr;
}

std::unique_ptr<scal_operands> scal_operands::adopt(int, void *) {
    return nullptr;
}

std::unique_ptr<scal_operands> scal_operands_open(int) {
    return nullptr;
}

void * scal_operands::alloc(pool, size_t, uint64_t *, const char *) {
    return nullptr;
}

void scal_operands::free(void *) {}

bool scal_operands::buffer_core_address(void *, uint32_t * core) const {
    if (core != nullptr) {
        *core = 0;
    }
    return false;
}

bool scal_operands::pool_info(size_t *, size_t *) const {
    return false;
}

bool scal_operands::sram_code_pool_info(uint64_t, uint32_t, sram_code_pool_plan * plan) {
    if (plan != nullptr) {
        *plan = {};
    }
    return false;
}

bool scal_operands::sram_code_alloc(uint64_t, uint32_t, size_t, uint64_t * va) {
    if (va != nullptr) {
        *va = 0;
    }
    return false;
}

} // namespace ggml::gaudi

#endif
