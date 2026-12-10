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

// gaudi-scal-operands.h — h700: the per-fd scal operand shim.
//
// The MME seam executes only when the device has been handed to scal via
// scal_init, which also claims the whole DRAM for scal's `global_hbm` pool
// (FullPool, scal_init_gaudi2.cpp:317-325). This shim lets the backend move its
// *operand* allocations onto that pool behind one env seam:
//
//   GGML_GAUDI_SCAL_OPERANDS   default: FOLLOWS GGML_GAUDI_SCAL_PASS (ON since
//                              the 2026-12-10 flip). Unset or empty takes the
//                              pass knob's value (ON unless it is exactly "0");
//                              exactly "0" is OFF; any other value is ON. An
//                              explicit value is never overridden. With the seam
//                              OFF open() returns nullptr BEFORE any dlopen or
//                              scal symbol: the shipped path is the old one,
//                              byte for byte. With GGML_GAUDI_SCAL_PASS=0 (and
//                              this knob unset) the seam is OFF too, so the
//                              process is the pre-flip backend exactly.
//
// Owned by the device impl (one per fd). The per-fd hlthunk_session borrows a
// raw pointer (set once, cleared by the device dtor before scal_destroy) so the
// launch/scratch paths can reach the pool by fd.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace ggml::gaudi {

// h1317 Item 15: the fourth argument to scal_init — the ARC-FW synapse config
// selected by GGML_GAUDI_SCAL_FW_SYNC_SCHEME.
//
//   unset / empty      -> nullptr and an empty *err: the legacy scheme 0, every
//                         byte and call exactly as before.
//   exactly "1"        -> a pointer to a static, zero-initialised
//                         arc_fw_synapse_config_t with sync_scheme_mode = 1
//                         (ARC_FW_GAUDI2_SYNC_SCHEME, what Synapse passes on
//                         Gaudi2); one INFO line. The object outlives the call
//                         (libscal copies it in its constructor).
//   any other value    -> nullptr and a non-empty *err: the caller MUST refuse
//                         the init by name, never fall back to OFF.
void * scal_fw_sync_config_arg(std::string * err);

class scal_operands {
  public:
    // Returns nullptr when the seam is OFF or scal cannot be brought up. With
    // the seam OFF this returns before any dlopen or scal_* symbol is touched.
    static std::unique_ptr<scal_operands> open(int fd);

    // h798: adopt an ALREADY-initialised scal handle that the caller obtained
    // itself (a bring-up rung's raw scal_init). It resolves the same dl symbols
    // and the global_hbm / hbm_shared pools as open() but does NOT call
    // scal_init — a second init on an initialised device returns -5 (the h628
    // trap). The adopted handle is BORROWED: the destructor neither scal_destroy's
    // it nor touches the debug-mode refcount (the caller owns both), so bind it
    // to the per-fd session yourself. Returns nullptr when the symbols or the
    // global_hbm pool cannot be resolved.
    static std::unique_ptr<scal_operands> adopt(int fd, void * sh);

    ~scal_operands();
    scal_operands(const scal_operands &)             = delete;
    scal_operands & operator=(const scal_operands &) = delete;

    // h738: the two scal HBM pools the device-DRAM sites allocate from.
    // `global_hbm` (region 0, the FullPool remainder) is the operand pool;
    // `hbm_shared` (region 5, 128 MB) carries the ELF/LUT and batch-mailbox
    // classes. Both are resolved at open(); a missing `hbm_shared` is
    // non-fatal (only its sites fail, and the smoke names them).
    enum class pool { global_hbm, hbm_shared };

    // Allocate `size` bytes, 256 B aligned, from the named scal HBM pool. On
    // success writes the device VA to *va and returns an opaque buffer handle;
    // nullptr on failure. free() takes that handle back.
    //
    // h738 dev print, compiled ONLY in a `-DGGML_GAUDI_PROFILING=on` build (the
    // user's request, 2026-12-10: a release run must not print one line per
    // allocation now that the scal pass is the default route). When `tag` is
    // non-null (every seam-ON site passes its name), a successful allocation
    // prints ONE line
    //     [h738] scal alloc site=<tag> pool=<pool> size=<n> va=0x<hex>
    // so the model-free smoke can check each site returned a non-zero VA. The
    // seam-OFF path never calls alloc(), so the print is inert there.
    void * alloc(pool p, size_t size, uint64_t * va, const char * tag = nullptr);
    void   free(void * buff);

    // h1317 Item 2: the 32-bit scal core address recorded for a buffer alloc()
    // returned (scal_buffer_info::core_address). A scheduler dispatch carries a
    // core address, not a device VA, so the scal-DRAM list home needs this.
    // Returns false on a null handle, an unavailable scal_buffer_get_info, a
    // refusal, or a zero core address; *core is 0 on every false return.
    bool buffer_core_address(void * buff, uint32_t * core) const;

    // free/total bytes of the `global_hbm` pool (for ggml_backend_dev
    // get_memory). false when the pool info is unavailable.
    bool pool_info(size_t * free_bytes, size_t * total_bytes) const;

    // h746: the live `scal_handle_t` from scal_init (nullptr when the seam is
    // off). The GGML_GAUDI_SCAL_COPY transport resolves its streams/command
    // buffers against it — it does NOT call scal_init itself.
    void * scal_handle() const { return scal_; }

  private:
    scal_operands() = default;
    void destroy();

    int    fd_   = -1;
    bool   owned_ = true;    // false when adopt() borrowed the handle (no destroy)
    void * lib_  = nullptr;  // dlopen("libscal.so") — never dlclose'd
    void * scal_        = nullptr;  // scal_handle_t
    void * pool_        = nullptr;  // scal_pool_handle_t (global_hbm)
    void * pool_shared_ = nullptr;  // scal_pool_handle_t (hbm_shared)

    // the scal C symbols, resolved by open(). void* so the header does not need
    // scal.h (it is not installed in the image).
    void * (*fn_alloc_)(void * pool, uint64_t size, uint64_t align, void ** buff) = nullptr;
    int    (*fn_free_)(void * buff)                                               = nullptr;
    int    (*fn_buf_info_)(void * buff, void * info)                              = nullptr;
    int    (*fn_pool_info_)(void * pool, void * info)                             = nullptr;
    void   (*fn_destroy_)(void * scal)                                            = nullptr;
};

// free-function form of scal_operands::open (the plan's `scal_operands_open`)
std::unique_ptr<scal_operands> scal_operands_open(int fd);

} // namespace ggml::gaudi
