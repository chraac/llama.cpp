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

// gaudi-scal-iface.h — one resolved libscal.so symbol table per scal context.
//
// libscal.so is dlopen'd once when the scal operand shim is opened (device /
// session init, GGML_GAUDI_SCAL_OPERANDS) and adopted handles are bound; the
// stream, copy, MME-stream, vendor-route and completion-group helpers borrow
// this table instead of each calling dlopen/dlsym. The library handle is never
// dlclose'd (process lifetime), matching scal_operands' lifetime rules.
//
// The prototypes below copy Intel_Gaudi3_Software/scal/include/scal.h (the
// vendor header is not installed in the build image). The opaque handle types
// are the backend's void* aliases of scal.h's DECLARE_HANDLE pointers; the C
// ABI is the same. A symbol missing from the loaded library stays null: each
// user validates the subset it needs, so a library that lacks e.g. a stream
// entry point still lets the operand shim come up and fails the stream by name
// rather than refusing every scal feature.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#if defined(__unix__) || defined(__APPLE__)
#    include <dlfcn.h>
#endif

namespace ggml::gaudi {

// scal.h DECLARE_HANDLE types (opaque pointers, void* in this codebase).
using scal_handle_t               = void *;
using scal_stream_handle_t        = void *;
using scal_pool_handle_t          = void *;
using scal_core_handle_t          = void *;
using scal_buffer_handle_t        = void *;
using scal_comp_group_handle_t    = void *;
using scal_arc_fw_config_handle_t = void *;

// scal.h:102-113
struct scal_stream_info_t {
    const char *          name;
    scal_core_handle_t    scheduler_handle;
    unsigned              index;
    unsigned              type;
    unsigned              current_pi;
    scal_buffer_handle_t  control_core_buffer;
    unsigned              submission_alignment;
    unsigned              command_alignment;
    unsigned              priority;
    bool                  isDirectMode;
    uint64_t              fenceCounterAddress;
};

// scal.h:133-147
static constexpr unsigned kScalMaxSlavesPerCq = 5;  // MAX_SLAVES_PER_CQ
struct scal_completion_group_info_t {
    scal_core_handle_t scheduler_handle;
    unsigned           index_in_scheduler;
    unsigned           dcore;
    unsigned           sos_base;
    unsigned           sos_num;
    unsigned           long_so_dcore;
    unsigned           long_so_index;
    uint64_t           current_value;
    bool               force_order;
    unsigned           num_slave_schedulers;
    scal_core_handle_t slave_schedulers[kScalMaxSlavesPerCq];
    unsigned           index_in_slave_schedulers[kScalMaxSlavesPerCq];
};

// scal.h:176-182
struct scal_buffer_info_t {
    scal_pool_handle_t pool;
    uint32_t           core_address;
    void *             host_address;
    uint64_t           device_address;
};

// scal.h:210-219
struct scal_memory_pool_info {
    scal_handle_t scal;
    const char *  name;
    unsigned      idx;
    uint64_t      device_base_address;
    void *        host_base_address;
    uint32_t      core_base_address;
    uint64_t      totalSize;
    uint64_t      freeSize;
};

// Natural alignment/padding pins: verified against scal.h with g++ on the
// 64-bit host ABI (no packed attribute in scal.h; do not add one here). The
// padding falls after a 4-byte field before an 8-byte field and after the bools.
#if defined(_WIN64) || defined(__LP64__)
static_assert(sizeof(scal_stream_info_t) == 64, "scal_stream_info_t layout vs scal.h");
static_assert(offsetof(scal_stream_info_t, control_core_buffer) == 32, "scal_stream_info_t padding");
static_assert(offsetof(scal_stream_info_t, fenceCounterAddress) == 56, "scal_stream_info_t tail");
static_assert(sizeof(scal_completion_group_info_t) == 112, "scal_completion_group_info_t layout vs scal.h");
static_assert(offsetof(scal_completion_group_info_t, current_value) == 32, "scal_completion_group_info_t padding");
static_assert(offsetof(scal_completion_group_info_t, num_slave_schedulers) == 44,
              "scal_completion_group_info_t bool padding");
static_assert(offsetof(scal_completion_group_info_t, slave_schedulers) == 48,
              "scal_completion_group_info_t array offset");
static_assert(sizeof(scal_buffer_info_t) == 32, "scal_buffer_info_t layout vs scal.h");
static_assert(offsetof(scal_buffer_info_t, host_address) == 16, "scal_buffer_info_t padding");
static_assert(sizeof(scal_memory_pool_info) == 64, "scal_memory_pool_info layout vs scal.h");
static_assert(offsetof(scal_memory_pool_info, device_base_address) == 24, "scal_memory_pool_info padding 1");
static_assert(offsetof(scal_memory_pool_info, totalSize) == 48, "scal_memory_pool_info padding 2");
#endif

class scal_iface {
  public:
    // Prototypes copied from Intel_Gaudi3_Software/scal/include/scal.h.
    using init_fn          = int (*)(int fd, const char * config_file_path, scal_handle_t * scal,
                                     scal_arc_fw_config_handle_t fwCfg);
    using get_pool_fn      = int (*)(const scal_handle_t scal, const char * pool_name, scal_pool_handle_t * pool);
    using alloc_aligned_fn = int (*)(const scal_pool_handle_t pool, const uint64_t size, const uint64_t alignment,
                                     scal_buffer_handle_t * buff);
    using alloc_buf_fn     = int (*)(const scal_pool_handle_t pool, const uint64_t size, scal_buffer_handle_t * buff);
    using free_buf_fn      = int (*)(const scal_buffer_handle_t buff);
    using buf_info_fn      = int (*)(const scal_buffer_handle_t buff, scal_buffer_info_t * info);
    using pool_info_fn     = int (*)(const scal_pool_handle_t pool, scal_memory_pool_info * info);
    using destroy_fn       = void (*)(const scal_handle_t scal);
    using get_stream_fn    = int (*)(const scal_handle_t scal, const char * stream_name,
                                     scal_stream_handle_t * stream);
    using setbuf_fn        = int (*)(const scal_stream_handle_t stream, const scal_buffer_handle_t buffer);
    using stream_info_fn   = int (*)(const scal_stream_handle_t stream, scal_stream_info_t * info);
    using setprio_fn       = int (*)(const scal_stream_handle_t stream, const unsigned priority);
    using submit_fn        = int (*)(const scal_stream_handle_t stream, const unsigned pi,
                                     const unsigned submission_alignment);
    using get_cg_fn        = int (*)(const scal_handle_t scal, const char * cg_name,
                                     scal_comp_group_handle_t * comp_grp);
    using cg_info_fn       = int (*)(const scal_comp_group_handle_t comp_grp, scal_completion_group_info_t * info);
    using cg_wait_fn       = int (*)(const scal_comp_group_handle_t comp_grp, const uint64_t target,
                                     const uint64_t timeout);
    // h1479 L2: scal_get_sram_size (scal.h:297) — the usable user-SRAM size the
    // handle sees (scal subtracts the 2 KiB it reserves at the top for its TPC
    // nop kernel). Optional: a library without it leaves the SRAM code pool
    // unavailable and the kernel loader on its HBM path.
    using sram_size_fn     = uint32_t (*)(const scal_handle_t scal);

    // Load libscal.so (and the optional libhl_logger.so) and resolve every
    // symbol the backend uses. Returns nullptr and fills *err only when the
    // library itself is not loadable; individual missing symbols stay null for
    // the callers to validate with their own named reason.
    static std::unique_ptr<scal_iface> load(std::string * err = nullptr);

    scal_iface(const scal_iface &)             = delete;
    scal_iface & operator=(const scal_iface &) = delete;

    init_fn          scal_init     = nullptr;
    get_pool_fn      get_pool      = nullptr;
    alloc_aligned_fn alloc_aligned = nullptr;
    alloc_buf_fn     alloc_buf     = nullptr;
    free_buf_fn      free_buf      = nullptr;
    buf_info_fn      buf_info      = nullptr;
    pool_info_fn     pool_info     = nullptr;
    destroy_fn       destroy       = nullptr;
    get_stream_fn    get_stream    = nullptr;
    setbuf_fn        setbuf        = nullptr;
    stream_info_fn   stream_info   = nullptr;
    setprio_fn       setprio       = nullptr;
    submit_fn        submit        = nullptr;
    get_cg_fn        get_cg        = nullptr;
    cg_info_fn       cg_info       = nullptr;
    cg_wait_fn       cg_wait       = nullptr;
    sram_size_fn     get_sram_size = nullptr;

  private:
    scal_iface() = default;
};

inline std::unique_ptr<scal_iface> scal_iface::load(std::string * err) {
#if defined(__unix__) || defined(__APPLE__)
    (void) dlopen("libhl_logger.so", RTLD_NOW | RTLD_GLOBAL);  // optional logger
    void * lib = dlopen("libscal.so", RTLD_NOW | RTLD_GLOBAL);
    if (lib == nullptr) {
        if (err != nullptr) {
            *err = "libscal.so not loadable";
        }
        return nullptr;
    }
    std::unique_ptr<scal_iface> f(new scal_iface());
    auto                        sym = [lib](const char * n) -> void * { return dlsym(lib, n); };
    f->scal_init     = (init_fn) sym("scal_init");
    f->get_pool      = (get_pool_fn) sym("scal_get_pool_handle_by_name");
    f->alloc_aligned = (alloc_aligned_fn) sym("scal_allocate_aligned_buffer");
    f->alloc_buf     = (alloc_buf_fn) sym("scal_allocate_buffer");
    f->free_buf      = (free_buf_fn) sym("scal_free_buffer");
    f->buf_info      = (buf_info_fn) sym("scal_buffer_get_info");
    f->pool_info     = (pool_info_fn) sym("scal_pool_get_info");
    f->destroy       = (destroy_fn) sym("scal_destroy");
    f->get_stream    = (get_stream_fn) sym("scal_get_stream_handle_by_name");
    f->setbuf        = (setbuf_fn) sym("scal_stream_set_commands_buffer");
    f->stream_info   = (stream_info_fn) sym("scal_stream_get_info");
    f->setprio       = (setprio_fn) sym("scal_stream_set_priority");
    f->submit        = (submit_fn) sym("scal_stream_submit");
    f->get_cg        = (get_cg_fn) sym("scal_get_completion_group_handle_by_name");
    f->cg_info       = (cg_info_fn) sym("scal_completion_group_get_info");
    f->cg_wait       = (cg_wait_fn) sym("scal_completion_group_wait");
    f->get_sram_size = (sram_size_fn) sym("scal_get_sram_size");
    return f;
#else
    if (err != nullptr) {
        *err = "libscal.so not loadable on this host";
    }
    return nullptr;
#endif
}

}  // namespace ggml::gaudi
