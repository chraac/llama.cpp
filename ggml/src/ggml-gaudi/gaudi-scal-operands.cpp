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
// The seam follows GGML_GAUDI_SCAL_PASS (h1332: ON by default since 2026-12-10;
// only an explicit GGML_GAUDI_SCAL_OPERANDS=0, or GGML_GAUDI_SCAL_PASS=0 with the
// seam unset, turns it off), and when off, this TU makes no dlopen and touches
// no scal symbol. On non-GNU hosts the whole body is a link-only stub.

#include "gaudi-scal-operands.h"

#if defined(__GNUC__) || defined(__clang__)

#include "gaudi-hlthunk-session.h"  // gaudi_session_for_fd: register the shim
#include "gaudi-sched-arc.h"        // gaudi_sched_arc_debug_mode_enter/release
#include "gaudi-ops.h"              // h1266: knob_getenv (the seam knob)
#include "vendor/scal/gaudi2_fw_config.h"  // h1317 Item 15: ARC_FW_* synapse config

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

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

// h1332: unset or empty FOLLOWS GGML_GAUDI_SCAL_PASS: the seam is ON unless
// the pass knob is exactly "0" (the legacy opt-out). Exactly "0" is OFF, and
// any other value is ON. An explicit value is never overridden by the pass
// knob. Shared with session_knobs' GGML_GAUDI_SCAL_COPY (gaudi-ops.h).
bool seam_on() {
    return scal_knob_follows_pass("GGML_GAUDI_SCAL_OPERANDS");
}

// scal's C structs we read. scal.h is not installed in the image, so the ABI is
// declared here (the h295/h649 probes do the same).
struct scal_buffer_info {
    void *   pool;
    uint32_t core_address;
    void *   host_address;
    uint64_t device_address;
};

struct scal_memory_pool_info {
    void *       scal;
    const char * name;
    unsigned     idx;
    uint64_t     device_base_address;
    void *       host_base_address;
    uint32_t     core_base_address;
    uint64_t     totalSize;
    uint64_t     freeSize;
};

}  // namespace

scal_operands::~scal_operands() {
    destroy();
}

void scal_operands::destroy() {
    // An adopted handle (owned_ == false) is BORROWED: the caller made the
    // scal_init and holds the debug-mode refcount, so neither teardown runs
    // here. scal_destroy on it would be a second teardown of a live handle, and
    // releasing a debug hold adopt() never took would underflow the refcount.
    if (owned_ && scal_ != nullptr && fn_destroy_ != nullptr) {
        fn_destroy_(scal_);
        scal_ = nullptr;
    }
    // libscal is intentionally NOT dlclose'd: other code may still hold
    // pointers into it, and a device is opened once per process (the probes
    // keep it loaded the same way).
    if (owned_ && fd_ >= 0) {
        gaudi_sched_arc_debug_mode_release(fd_);
        fd_ = -1;
    }
}

std::unique_ptr<scal_operands> scal_operands::open(int fd) {
    // SEAM OFF: the only executed statements are this getenv and the return —
    // no dlopen, no scal symbol, no device call.
    if (!seam_on() || fd < 0) {
        return nullptr;
    }

    // scal_init requires the device in debug mode (h295's order: debug mode,
    // then the production FW). Idempotent / refcounted per fd.
    if (!gaudi_sched_arc_debug_mode_enter(fd)) {
        return nullptr;
    }

    std::unique_ptr<scal_operands> ops(new scal_operands());
    ops->fd_ = fd;  // so destroy() releases the debug-mode hold on any failure

    (void) dlopen("libhl_logger.so", RTLD_NOW | RTLD_GLOBAL);  // optional logger
    ops->lib_ = dlopen("libscal.so", RTLD_NOW | RTLD_GLOBAL);
    if (ops->lib_ == nullptr) {
        return nullptr;  // destructor releases the debug hold
    }

    using scal_init_fn    = int (*)(int, const char *, void **, void *);
    using scal_get_pool_fn = int (*)(void *, const char *, void **);
    auto scal_init     = (scal_init_fn) dlsym(ops->lib_, "scal_init");
    auto get_pool      = (scal_get_pool_fn) dlsym(ops->lib_, "scal_get_pool_handle_by_name");
    ops->fn_alloc_     = (void * (*)(void *, uint64_t, uint64_t, void **)) dlsym(ops->lib_, "scal_allocate_aligned_buffer");
    ops->fn_free_      = (int (*)(void *)) dlsym(ops->lib_, "scal_free_buffer");
    ops->fn_buf_info_  = (int (*)(void *, void *)) dlsym(ops->lib_, "scal_buffer_get_info");
    ops->fn_pool_info_ = (int (*)(void *, void *)) dlsym(ops->lib_, "scal_pool_get_info");
    ops->fn_destroy_   = (void (*)(void *)) dlsym(ops->lib_, "scal_destroy");
    if (scal_init == nullptr || get_pool == nullptr || ops->fn_alloc_ == nullptr || ops->fn_free_ == nullptr ||
        ops->fn_buf_info_ == nullptr || ops->fn_pool_info_ == nullptr || ops->fn_destroy_ == nullptr) {
        return nullptr;
    }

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

    (void) dlopen("libhl_logger.so", RTLD_NOW | RTLD_GLOBAL);  // optional logger
    ops->lib_ = dlopen("libscal.so", RTLD_NOW | RTLD_GLOBAL);
    if (ops->lib_ == nullptr) {
        return nullptr;  // destructor touches neither scal nor debug
    }

    using scal_get_pool_fn = int (*)(void *, const char *, void **);
    auto get_pool      = (scal_get_pool_fn) dlsym(ops->lib_, "scal_get_pool_handle_by_name");
    ops->fn_alloc_     = (void * (*)(void *, uint64_t, uint64_t, void **)) dlsym(ops->lib_, "scal_allocate_aligned_buffer");
    ops->fn_free_      = (int (*)(void *)) dlsym(ops->lib_, "scal_free_buffer");
    ops->fn_buf_info_  = (int (*)(void *, void *)) dlsym(ops->lib_, "scal_buffer_get_info");
    ops->fn_pool_info_ = (int (*)(void *, void *)) dlsym(ops->lib_, "scal_pool_get_info");
    ops->fn_destroy_   = (void (*)(void *)) dlsym(ops->lib_, "scal_destroy");
    if (get_pool == nullptr || ops->fn_alloc_ == nullptr || ops->fn_free_ == nullptr ||
        ops->fn_buf_info_ == nullptr || ops->fn_pool_info_ == nullptr || ops->fn_destroy_ == nullptr) {
        return nullptr;
    }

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
    if (h == nullptr || fn_alloc_ == nullptr || fn_buf_info_ == nullptr) {
        return nullptr;
    }
    void * buf = nullptr;
    if (fn_alloc_(h, size, /*alignment*/ 256, &buf) != 0 || buf == nullptr) {
        return nullptr;
    }
    scal_buffer_info info = {};
    if (fn_buf_info_(buf, &info) != 0 || info.device_address == 0) {
        fn_free_(buf);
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
    if (buff != nullptr && fn_free_ != nullptr) {
        fn_free_(buff);
    }
}

bool scal_operands::buffer_core_address(void * buff, uint32_t * core) const {
    if (core != nullptr) {
        *core = 0;
    }
    if (buff == nullptr || fn_buf_info_ == nullptr) {
        return false;
    }
    scal_buffer_info info = {};
    if (fn_buf_info_(buff, &info) != 0 || info.core_address == 0) {
        return false;
    }
    if (core != nullptr) {
        *core = info.core_address;
    }
    return true;
}

bool scal_operands::pool_info(size_t * free_bytes, size_t * total_bytes) const {
    if (pool_ == nullptr || fn_pool_info_ == nullptr) {
        return false;
    }
    scal_memory_pool_info info = {};
    if (fn_pool_info_(pool_, &info) != 0) {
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

} // namespace ggml::gaudi

#endif
