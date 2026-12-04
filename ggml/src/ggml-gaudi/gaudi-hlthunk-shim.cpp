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

// gaudi-hlthunk-shim.cpp — dlopen the hlthunk library and resolve the pfn set
// (ggml-hexagon htp-drv pattern). The library is either the real
// hl-thunk-open lib (device host) or the CI stub from GGML_GAUDI_FAKE.

#include "gaudi-hlthunk-shim.h"

#include "gaudi-prof.h"
#include "gaudi-ops.h"  // h1266: knob_getenv (GGML_GAUDI_FAKE / _LIBRARY)

#include "ggml-backend-dl.h"
#include "ggml-impl.h"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>

// pfn types derive from the header's own declarations — no hand-written
// signatures to drift
using hlthunk_open_pfn_t                  = decltype(&hlthunk_open);
using hlthunk_close_pfn_t                 = decltype(&hlthunk_close);
using hlthunk_get_device_count_pfn_t      = decltype(&hlthunk_get_device_count);
using hlthunk_get_device_id_from_fd_pfn_t = decltype(&hlthunk_get_device_id_from_fd);
using hlthunk_get_hw_ip_info_pfn_t        = decltype(&hlthunk_get_hw_ip_info);
using hlthunk_device_memory_alloc_pfn_t   = decltype(&hlthunk_device_memory_alloc);
using hlthunk_device_memory_free_pfn_t    = decltype(&hlthunk_device_memory_free);
using hlthunk_device_memory_map_pfn_t     = decltype(&hlthunk_device_memory_map);
using hlthunk_host_memory_map_pfn_t       = decltype(&hlthunk_host_memory_map);
using hlthunk_memory_unmap_pfn_t          = decltype(&hlthunk_memory_unmap);
using hlthunk_request_command_buffer_pfn_t     = decltype(&hlthunk_request_command_buffer);
using hlthunk_request_mapped_command_buffer_pfn_t = decltype(&hlthunk_request_mapped_command_buffer);
using hlthunk_destroy_command_buffer_pfn_t     = decltype(&hlthunk_destroy_command_buffer);
using hlthunk_command_submission_pfn_t         = decltype(&hlthunk_command_submission);
using hlthunk_command_submission_timeout_pfn_t = decltype(&hlthunk_command_submission_timeout);
using hlthunk_wait_for_cs_pfn_t                = decltype(&hlthunk_wait_for_cs);
using hlthunk_host_memory_map_flags_pfn_t      = decltype(&hlthunk_host_memory_map_flags);
using hlthunk_get_version_pfn_t                = decltype(&hlthunk_get_version);
using hlthunk_get_mapped_cb_device_va_pfn_t    = decltype(&hlthunk_get_mapped_cb_device_va_by_handle);
using hlthunk_debug_pfn_t                      = decltype(&hlthunk_debug);
using hlthunk_get_sync_manager_info_pfn_t      = decltype(&hlthunk_get_sync_manager_info);
using hlthunk_wait_for_interrupt_pfn_t         = decltype(&hlthunk_wait_for_interrupt);
using hlthunk_wait_for_interrupt_by_handle_pfn_t = decltype(&hlthunk_wait_for_interrupt_by_handle);
using hlthunk_get_hw_block_pfn_t               = decltype(&hlthunk_get_hw_block);
using hlthunk_engines_command_pfn_t            = decltype(&hlthunk_engines_command);

static hlthunk_open_pfn_t                  hlthunk_open_pfn;
static hlthunk_close_pfn_t                 hlthunk_close_pfn;
static hlthunk_get_device_count_pfn_t      hlthunk_get_device_count_pfn;
static hlthunk_get_device_id_from_fd_pfn_t hlthunk_get_device_id_from_fd_pfn;
static hlthunk_get_hw_ip_info_pfn_t        hlthunk_get_hw_ip_info_pfn;
static hlthunk_device_memory_alloc_pfn_t   hlthunk_device_memory_alloc_pfn;
static hlthunk_device_memory_free_pfn_t    hlthunk_device_memory_free_pfn;
static hlthunk_device_memory_map_pfn_t     hlthunk_device_memory_map_pfn;
static hlthunk_host_memory_map_pfn_t       hlthunk_host_memory_map_pfn;
static hlthunk_memory_unmap_pfn_t          hlthunk_memory_unmap_pfn;
static hlthunk_request_command_buffer_pfn_t     hlthunk_request_command_buffer_pfn;
static hlthunk_request_mapped_command_buffer_pfn_t hlthunk_request_mapped_command_buffer_pfn;
static hlthunk_destroy_command_buffer_pfn_t     hlthunk_destroy_command_buffer_pfn;
static hlthunk_command_submission_pfn_t         hlthunk_command_submission_pfn;
static hlthunk_command_submission_timeout_pfn_t hlthunk_command_submission_timeout_pfn;
static hlthunk_wait_for_cs_pfn_t                hlthunk_wait_for_cs_pfn;
static hlthunk_host_memory_map_flags_pfn_t      hlthunk_host_memory_map_flags_pfn;
static hlthunk_get_version_pfn_t                hlthunk_get_version_pfn;
static hlthunk_get_mapped_cb_device_va_pfn_t    hlthunk_get_mapped_cb_device_va_by_handle_pfn;
static hlthunk_debug_pfn_t                      hlthunk_debug_pfn;
static hlthunk_get_sync_manager_info_pfn_t      hlthunk_get_sync_manager_info_pfn;
static hlthunk_wait_for_interrupt_pfn_t         hlthunk_wait_for_interrupt_pfn;
static hlthunk_wait_for_interrupt_by_handle_pfn_t hlthunk_wait_for_interrupt_by_handle_pfn;
static hlthunk_get_hw_block_pfn_t               hlthunk_get_hw_block_pfn;
static hlthunk_engines_command_pfn_t            hlthunk_engines_command_pfn;

// resolved wrappers; reachable only after a successful gaudi_hlthunk_load()
// (callers gate device creation on it), a null pfn here is a programming error

int hlthunk_open(enum hlthunk_device_name device_name, const char * busid) {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_open", -1, -1, -1);
    return hlthunk_open_pfn(device_name, busid);
}

int hlthunk_close(int fd) {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_close", fd, -1, -1);
    return hlthunk_close_pfn(fd);
}

int hlthunk_get_device_count(enum hlthunk_device_name device_name) {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_get_device_count", -1, -1, -1);
    return hlthunk_get_device_count_pfn(device_name);
}

uint32_t hlthunk_get_device_id_from_fd(int fd) {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_get_device_id_from_fd", fd, -1, -1);
    return hlthunk_get_device_id_from_fd_pfn(fd);
}

int hlthunk_get_hw_ip_info(int fd, struct hlthunk_hw_ip_info * hw_ip) {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_get_hw_ip_info", fd, -1, -1);
    return hlthunk_get_hw_ip_info_pfn(fd, hw_ip);
}

uint64_t hlthunk_device_memory_alloc(int fd, uint64_t size, uint64_t page_size, bool contiguous, bool shared) {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_device_memory_alloc", size, (long) page_size, (long) contiguous);
    return hlthunk_device_memory_alloc_pfn(fd, size, page_size, contiguous, shared);
}

int hlthunk_device_memory_free(int fd, uint64_t handle) {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_device_memory_free", -1, -1, -1);
    return hlthunk_device_memory_free_pfn(fd, handle);
}

uint64_t hlthunk_device_memory_map(int fd, uint64_t handle, uint64_t hint_addr) {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_device_memory_map", -1, -1, -1);
    return hlthunk_device_memory_map_pfn(fd, handle, hint_addr);
}

uint64_t hlthunk_host_memory_map(int fd, void * host_virt_addr, uint64_t hint_addr, uint64_t host_size) {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_host_memory_map", (long) host_size, -1, -1);
    return hlthunk_host_memory_map_pfn(fd, host_virt_addr, hint_addr, host_size);
}

int hlthunk_memory_unmap(int fd, uint64_t device_virt_addr) {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_memory_unmap", -1, -1, -1);
    return hlthunk_memory_unmap_pfn(fd, device_virt_addr);
}

int hlthunk_request_command_buffer(int fd, uint32_t cb_size, uint64_t * cb_handle) {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_request_command_buffer", cb_size, -1, -1);
    return hlthunk_request_command_buffer_pfn(fd, cb_size, cb_handle);
}

int hlthunk_request_mapped_command_buffer(int fd, uint32_t cb_size, uint64_t * cb_handle) {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_request_mapped_command_buffer", cb_size, -1, -1);
    return hlthunk_request_mapped_command_buffer_pfn(fd, cb_size, cb_handle);
}

int hlthunk_destroy_command_buffer(int fd, uint64_t cb_handle) {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_destroy_command_buffer", -1, -1, -1);
    return hlthunk_destroy_command_buffer_pfn(fd, cb_handle);
}

int hlthunk_get_mapped_cb_device_va_by_handle(int fd, uint64_t cb_handle, uint64_t * device_va) {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_get_mapped_cb_device_va_by_handle", -1, -1, -1);
    return hlthunk_get_mapped_cb_device_va_by_handle_pfn(fd, cb_handle, device_va);
}

int hlthunk_command_submission(int fd, struct hlthunk_cs_in * in, struct hlthunk_cs_out * out) {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_command_submission", in ? (long) in->num_chunks_execute : -1, in && in->chunks_execute ? (long) ((const hl_cs_chunk *) in->chunks_execute)[0].queue_index : -1, -1);
    return hlthunk_command_submission_pfn(fd, in, out);
}

int hlthunk_command_submission_timeout(int fd, struct hlthunk_cs_in * in, struct hlthunk_cs_out * out,
                                        uint32_t timeout_sec) {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_command_submission_timeout", in ? (long) in->num_chunks_execute : -1, in && in->chunks_execute ? (long) ((const hl_cs_chunk *) in->chunks_execute)[0].queue_index : -1, -1);
    return hlthunk_command_submission_timeout_pfn(fd, in, out, timeout_sec);
}

int hlthunk_wait_for_cs(int fd, uint64_t seq, uint64_t timeout_us, uint32_t * status) {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_wait_for_cs", (long) seq, -1, -1);
    return hlthunk_wait_for_cs_pfn(fd, seq, timeout_us, status);
}

uint64_t hlthunk_host_memory_map_flags(int fd, void * host_virt_addr, uint64_t hint_addr, uint64_t host_size,
                                       uint32_t flags) {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_host_memory_map_flags", (long) host_size, -1, -1);
    return hlthunk_host_memory_map_flags_pfn(fd, host_virt_addr, hint_addr, host_size, flags);
}

char * hlthunk_get_version() {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_get_version", -1, -1, -1);
    return hlthunk_get_version_pfn();
}

int hlthunk_debug(int fd, struct hl_debug_args * debug) {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_debug", -1, -1, -1);
    return hlthunk_debug_pfn(fd, debug);
}

int hlthunk_get_sync_manager_info(int fd, int dcore_id, struct hlthunk_sync_manager_info * info) {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_get_sync_manager_info", dcore_id, -1, -1);
    return hlthunk_get_sync_manager_info_pfn(fd, dcore_id, info);
}

int hlthunk_engines_command(int fd, const uint32_t * engine_ids, uint32_t num_engines,
                            enum hl_engine_command command) {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_engines_command", (long) num_engines, -1, -1);
    return hlthunk_engines_command_pfn(fd, engine_ids, num_engines, command);
}

int hlthunk_wait_for_interrupt(int fd, void * addr, uint64_t target_value, uint32_t interrupt_id,
                               uint64_t timeout_us, uint32_t * status) {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_wait_for_interrupt", (long) target_value, -1, -1);
    return hlthunk_wait_for_interrupt_pfn(fd, addr, target_value, interrupt_id, timeout_us, status);
}

int hlthunk_wait_for_interrupt_by_handle(int fd, uint64_t cq_counters_handle, uint64_t cq_counters_offset,
                                         uint64_t target_value, uint32_t interrupt_id, uint64_t timeout_us,
                                         uint32_t * status) {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_wait_for_interrupt_by_handle", (long) target_value, -1, -1);
    return hlthunk_wait_for_interrupt_by_handle_pfn(fd, cq_counters_handle, cq_counters_offset, target_value,
                                                    interrupt_id, timeout_us, status);
}

int hlthunk_get_hw_block(int fd, uint64_t block_address, uint32_t * block_size, uint64_t * handle) {
    // host-API span: every call into libhl-thunk is visible in the profile
    GGML_GAUDI_PROF_SPAN(_api_span, "api", "hlthunk_get_hw_block", -1, -1, -1);
    return hlthunk_get_hw_block_pfn(fd, block_address, block_size, handle);
}

// library loading

struct gaudi_hlthunk_state {
    dl_handle_ptr handle;
    bool          is_stub = false;
    std::string   path;
};

static const gaudi_hlthunk_state & gaudi_hlthunk_state_get() {
    static gaudi_hlthunk_state state = [] {
        gaudi_hlthunk_state s;

        // candidate paths in priority order: the CI stub, an explicit
        // override, then the plain SONAMEs (the builder image installs
        // libhl-thunk.so with a libhlthunk.so symlink)
        // NB: env vars set-but-empty are ignored — dlopen("") returns the
        // main program's own handle, which would (before the wrappers went
        // hidden) resolve every pfn to our own wrappers = infinite recursion
        // TODO(h888): std::array<std::string, 4> (or a std::vector) -- filled
        // once at load, so the fixed array buys nothing.
        std::string candidates[4];
        int         ncandidates = 0;

        if (const char * fake = ggml::gaudi::knob_getenv("GGML_GAUDI_FAKE"); fake != nullptr && *fake != '\0') {
            candidates[ncandidates++] = fake;
            s.is_stub                 = true;
        }
        if (const char * lib = ggml::gaudi::knob_getenv("GGML_GAUDI_LIBRARY"); lib != nullptr && *lib != '\0') {
            candidates[ncandidates++] = lib;
        }
        candidates[ncandidates++] = "libhlthunk.so";
        candidates[ncandidates++] = "libhl-thunk.so";

        for (int i = 0; i < ncandidates; i++) {
            dl_handle_ptr handle{ dl_load_library(fs::path(candidates[i])) };
            if (!handle) {
                GGML_LOG_DEBUG("ggml-gaudi: could not load %s (%s)\n", candidates[i].c_str(), dl_error());
                continue;
            }

#define GAUDI_DLSYM(type, pfn, symbol)                                                             \
    do {                                                                                           \
        pfn = (type) dl_get_sym(handle.get(), #symbol);                                            \
        if (nullptr == pfn) {                                                                      \
            GGML_LOG_ERROR("ggml-gaudi: %s: missing symbol %s\n", candidates[i].c_str(), #symbol); \
            return s; /* leaves handle empty -> dlclose via unique_ptr */                          \
        }                                                                                          \
    } while (0)

            GAUDI_DLSYM(hlthunk_open_pfn_t, hlthunk_open_pfn, hlthunk_open);
            GAUDI_DLSYM(hlthunk_close_pfn_t, hlthunk_close_pfn, hlthunk_close);
            GAUDI_DLSYM(hlthunk_get_device_count_pfn_t, hlthunk_get_device_count_pfn, hlthunk_get_device_count);
            GAUDI_DLSYM(hlthunk_get_device_id_from_fd_pfn_t, hlthunk_get_device_id_from_fd_pfn,
                        hlthunk_get_device_id_from_fd);
            GAUDI_DLSYM(hlthunk_get_hw_ip_info_pfn_t, hlthunk_get_hw_ip_info_pfn, hlthunk_get_hw_ip_info);
            GAUDI_DLSYM(hlthunk_device_memory_alloc_pfn_t, hlthunk_device_memory_alloc_pfn,
                        hlthunk_device_memory_alloc);
            GAUDI_DLSYM(hlthunk_device_memory_free_pfn_t, hlthunk_device_memory_free_pfn, hlthunk_device_memory_free);
            GAUDI_DLSYM(hlthunk_device_memory_map_pfn_t, hlthunk_device_memory_map_pfn, hlthunk_device_memory_map);
            GAUDI_DLSYM(hlthunk_host_memory_map_pfn_t, hlthunk_host_memory_map_pfn, hlthunk_host_memory_map);
            GAUDI_DLSYM(hlthunk_memory_unmap_pfn_t, hlthunk_memory_unmap_pfn, hlthunk_memory_unmap);
            GAUDI_DLSYM(hlthunk_request_command_buffer_pfn_t, hlthunk_request_command_buffer_pfn,
                        hlthunk_request_command_buffer);
            GAUDI_DLSYM(hlthunk_request_mapped_command_buffer_pfn_t, hlthunk_request_mapped_command_buffer_pfn,
                        hlthunk_request_mapped_command_buffer);
            GAUDI_DLSYM(hlthunk_destroy_command_buffer_pfn_t, hlthunk_destroy_command_buffer_pfn,
                        hlthunk_destroy_command_buffer);
            GAUDI_DLSYM(hlthunk_get_mapped_cb_device_va_pfn_t, hlthunk_get_mapped_cb_device_va_by_handle_pfn,
                        hlthunk_get_mapped_cb_device_va_by_handle);
            GAUDI_DLSYM(hlthunk_command_submission_pfn_t, hlthunk_command_submission_pfn, hlthunk_command_submission);
            GAUDI_DLSYM(hlthunk_command_submission_timeout_pfn_t, hlthunk_command_submission_timeout_pfn,
                        hlthunk_command_submission_timeout);
            GAUDI_DLSYM(hlthunk_wait_for_cs_pfn_t, hlthunk_wait_for_cs_pfn, hlthunk_wait_for_cs);
            GAUDI_DLSYM(hlthunk_host_memory_map_flags_pfn_t, hlthunk_host_memory_map_flags_pfn,
                        hlthunk_host_memory_map_flags);
            GAUDI_DLSYM(hlthunk_get_version_pfn_t, hlthunk_get_version_pfn, hlthunk_get_version);
            GAUDI_DLSYM(hlthunk_debug_pfn_t, hlthunk_debug_pfn, hlthunk_debug);
            GAUDI_DLSYM(hlthunk_get_sync_manager_info_pfn_t, hlthunk_get_sync_manager_info_pfn,
                        hlthunk_get_sync_manager_info);
            GAUDI_DLSYM(hlthunk_engines_command_pfn_t, hlthunk_engines_command_pfn, hlthunk_engines_command);
            GAUDI_DLSYM(hlthunk_wait_for_interrupt_pfn_t, hlthunk_wait_for_interrupt_pfn,
                        hlthunk_wait_for_interrupt);
            GAUDI_DLSYM(hlthunk_wait_for_interrupt_by_handle_pfn_t, hlthunk_wait_for_interrupt_by_handle_pfn,
                        hlthunk_wait_for_interrupt_by_handle);
            GAUDI_DLSYM(hlthunk_get_hw_block_pfn_t, hlthunk_get_hw_block_pfn, hlthunk_get_hw_block);
#undef GAUDI_DLSYM

            s.path   = candidates[i];
            s.handle = std::move(handle);
            return s;
        }

        return s;
    }();

    return state;
}

bool gaudi_hlthunk_load() {
    return gaudi_hlthunk_state_get().handle != nullptr;
}

bool gaudi_hlthunk_available() {
    return gaudi_hlthunk_state_get().handle != nullptr;
}

bool gaudi_hlthunk_is_stub() {
    return gaudi_hlthunk_state_get().is_stub;
}

const char * gaudi_hlthunk_loaded_path() {
    return gaudi_hlthunk_state_get().path.c_str();
}

// library version probe (risk register: FW-vintage sensitivity). The real
// hlthunk version string embeds the suite train; a mismatch vs the pinned
// train warns, and GGML_GAUDI_STRICT_VERSION=1 makes it fatal.
const char * gaudi_hlthunk_version() {
    static const std::string version = [] {
        if (!gaudi_hlthunk_available() || !hlthunk_get_version_pfn) {
            return std::string();
        }
        const char * v = hlthunk_get_version_pfn();
        return v ? std::string(v) : std::string();
    }();
    return version.c_str();
}

bool gaudi_hlthunk_version_check() {
    static const bool ok = [] {
        const char * v         = gaudi_hlthunk_version();
        const bool   matches   = v && strstr(v, GAUDI_HLTHUNK_EXPECTED_TRAIN) != nullptr;
        if (!matches) {
            GGML_LOG_ERROR("ggml-gaudi: hlthunk version '%s' does not contain the pinned train '%s'\n", v ? v : "?",
                           GAUDI_HLTHUNK_EXPECTED_TRAIN);
        }
        return matches;
    }();
    return ok;
}

// copies — stub-only in H1 (device VAs are host pointers there); the real
// LIN_DMA submission arrives with the H3 CB ladder

bool gaudi_hlthunk_copy_h2d(uint64_t dst_va, const void * src, size_t size) {
    if (!gaudi_hlthunk_is_stub()) {
        GGML_LOG_ERROR("ggml-gaudi: host->device copies need the H3 DMA path (stub-only for now)\n");
        return false;
    }

    memcpy((void *) dst_va, src, size);
    return true;
}

bool gaudi_hlthunk_copy_d2h(void * dst, uint64_t src_va, size_t size) {
    if (!gaudi_hlthunk_is_stub()) {
        GGML_LOG_ERROR("ggml-gaudi: device->host copies need the H3 DMA path (stub-only for now)\n");
        return false;
    }

    memcpy(dst, (const void *) src_va, size);
    return true;
}

bool gaudi_hlthunk_memset_dev(uint64_t dst_va, uint8_t value, size_t size) {
    if (!gaudi_hlthunk_is_stub()) {
        GGML_LOG_ERROR("ggml-gaudi: device memset needs the H3 DMA path (stub-only for now)\n");
        return false;
    }

    memset((void *) dst_va, value, size);
    return true;
}
