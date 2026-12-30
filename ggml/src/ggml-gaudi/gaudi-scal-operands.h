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
//   GGML_GAUDI_SCAL_OPERANDS   default ON: unset or empty is ON; exactly "0"
//                              is OFF; any other value is ON. With the seam OFF
//                              open() returns nullptr BEFORE any dlopen or scal
//                              symbol, so the legacy path is byte for byte what
//                              it was before the seam.
//
// Owned by the device impl (one per fd). The per-fd hlthunk_session borrows a
// raw pointer (set once, cleared by the device dtor before scal_destroy) so the
// launch/scratch paths can reach the pool by fd.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <string>

#include "gaudi-scal-iface.h"

namespace ggml::gaudi {

// ---- h1479 L2: the on-chip SRAM TPC code pool ------------------------------
//
// Gaudi2 TPC hardware flushes its whole 64 KiB I-cache whenever the kernel base
// address's upper 32 bits (the 4 GiB VA window, HI) change on that core, and
// every launch invalidates the I-cache anyway; instruction refill from on-chip
// SRAM costs 0.188 us/KiB against 0.307 us/KiB from HBM2e (GaudiRT
// docs/gaudi2-pitfalls.md #41, Apache-2.0 documentation). scal's idle-core nop
// kernel lives in on-chip SRAM (HI 0x1000ffff) while HBM-staged kernels are
// HI 0x1001xxxx.
//
// The user SRAM aperture is [sram_base, sram_base + sram_size) (hw_ip). scal
// keeps the top 2 KiB (SCAL_RESERVED_SRAM_SIZE_H6) for its TPC nop kernel and
// scal_get_sram_size() already excludes it. The code pool is a slice at the
// top of that quoted size, 0x2000-aligned (the vendor icache prefetch mask),
// sharing the nop kernel's HI window, with the rest of the aperture left to
// the launcher's per-launch CB ring and batch/pass images (the launcher ends
// its data regions at `data_bytes` when a pool exists).
inline constexpr uint32_t kSramCodePoolAlign   = 0x2000u;   // icache prefetch mask / alloc granule
inline constexpr uint32_t kSramCodePoolTarget  = 2u << 20;  // 2 MiB default code pool
// The launcher's data layout needs at least its 256 KiB per-launch CB ring
// region plus the 8 MiB pass image ensure_batch() requires; a pool is only
// carved when the aperture still leaves that much below it (no pool on the CI
// stub's 1 MiB SRAM or any small aperture).
inline constexpr uint32_t kSramCodePoolMinData = 0x40000u + (8u << 20);

struct sram_code_pool_plan {
    uint64_t base       = 0;  // pool base device VA; 0 = no pool
    uint32_t size       = 0;  // pool capacity in bytes (a multiple of kSramCodePoolAlign)
    uint32_t data_bytes = 0;  // bytes from the aperture base left below the pool
};

// Pure planner: `sram_size` is the usable (nop-slot-excluded) aperture size the
// caller quoted; the pool is carved from its top, aligned down to the
// allocation granule. Never more than a quarter of the aperture and never
// leaving less than `min_data_bytes` below the pool. Returns a zero-base plan
// (data_bytes = sram_size) when no pool fits or when the pool would straddle a
// 4 GiB HI window (it could then itself flip the I-cache between kernels).
inline sram_code_pool_plan plan_sram_code_pool(uint64_t sram_base, uint32_t sram_size,
                                               uint32_t target_bytes = kSramCodePoolTarget,
                                               uint32_t min_data_bytes = kSramCodePoolMinData) {
    sram_code_pool_plan plan{};
    plan.data_bytes = sram_size;
    if (sram_base == 0 || (sram_base & (uint64_t) (kSramCodePoolAlign - 1u)) != 0 ||
        sram_size < kSramCodePoolAlign * 4 || target_bytes < kSramCodePoolAlign ||
        sram_base > std::numeric_limits<uint64_t>::max() - sram_size) {
        return plan;
    }
    const uint32_t gran  = kSramCodePoolAlign;
    const uint32_t raw   = sram_size & ~(gran - 1u);
    uint32_t       want  = std::min(target_bytes & ~(gran - 1u), (raw / 4u) & ~(gran - 1u));
    if (raw <= min_data_bytes) {
        want = 0;
    } else {
        want = std::min(want, (raw - min_data_bytes) & ~(gran - 1u));
    }
    if (want < gran || want >= raw) {
        return plan;
    }
    const uint64_t data_end = sram_base + (uint64_t) raw;
    const uint64_t base     = data_end - (uint64_t) want;
    if (base <= sram_base) {
        return plan;
    }
    // The pool must sit inside one 4 GiB HI window and share the HI window of
    // the region just below the quoted top (where scal's nop kernel lives when
    // tpc_barrier_in_sram is on; this also holds for the un-reduced aperture).
    const uint32_t hi_ref  = (uint32_t) ((sram_base + (uint64_t) sram_size - 1u) >> 32);
    const uint32_t hi_base = (uint32_t) (base >> 32);
    const uint32_t hi_end  = (uint32_t) ((base + (uint64_t) want - 1u) >> 32);
    if (hi_base != hi_end || hi_base != hi_ref) {
        return plan;
    }
    plan.base       = base;
    plan.size       = want;
    plan.data_bytes = (uint32_t) (base - sram_base);
    return plan;
}

// The bump allocator over one plan. Kernel text is process-lifetime (the
// loader's cache never frees), so there is no free list: every request is
// rounded up to kSramCodePoolAlign and placed at the next address; an
// oversized request returns false (the loader falls back to HBM) without
// consuming capacity.
class sram_code_pool {
  public:
    void reset(const sram_code_pool_plan & plan) {
        plan_ = plan;
        used_ = 0;
    }
    const sram_code_pool_plan & plan() const { return plan_; }
    uint32_t                    used() const { return used_; }
    bool                        empty() const { return plan_.base == 0 || plan_.size == 0; }

    bool alloc(size_t bytes, uint64_t * va) {
        if (va != nullptr) {
            *va = 0;
        }
        if (empty() || bytes == 0 || bytes > (size_t) std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        const uint64_t step =
            ((uint64_t) bytes + (kSramCodePoolAlign - 1u)) & ~(uint64_t) (kSramCodePoolAlign - 1u);
        if (step > (uint64_t) plan_.size || (uint64_t) used_ > (uint64_t) plan_.size - step) {
            return false;
        }
        if (va != nullptr) {
            *va = plan_.base + used_;
        }
        used_ += (uint32_t) step;
        return true;
    }

  private:
    sram_code_pool_plan plan_{};
    uint32_t            used_ = 0;
};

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

    // h1479 L2: the on-chip SRAM TPC code pool (see the plan type above).
    // `sram_code_pool_info` resolves the pool once from the Scal handle's
    // quoted SRAM size (scal_get_sram_size) and the hardware aperture: false
    // when GGML_GAUDI_TPC_CODE_SRAM is off, scal is absent, the queried size is
    // unavailable, or the aperture cannot hold a pool beside the launcher's
    // data floor. Never reads the environment (the knob is the session_knobs
    // member). `data_bytes` is the aperture bytes left below the pool; the
    // launcher ends its CB ring and pass images there.
    bool sram_code_pool_info(uint64_t sram_base, uint32_t sram_size, sram_code_pool_plan * plan);

    // Bump-allocate `size` bytes from the pool and return the device VA. false
    // (and *va = 0) when the pool is off/unavailable or the request does not
    // fit: the loader then keeps today's HBM placement.
    bool sram_code_alloc(uint64_t sram_base, uint32_t sram_size, size_t size, uint64_t * va);

    // h746: the live `scal_handle_t` from scal_init (nullptr when the seam is
    // off). The GGML_GAUDI_SCAL_COPY transport resolves its streams/command
    // buffers against it — it does NOT call scal_init itself.
    void * scal_handle() const { return scal_; }

    // The libscal.so symbol table bound once by open()/adopt(). Borrowed by the
    // session's scal-stream/copy/MME-stream/completion helpers so none of them
    // repeats the dlopen/dlsym (nullptr only when the seam is off).
    const scal_iface * iface() const { return iface_.get(); }

  private:
    scal_operands() = default;
    void destroy();
    void resolve_sram_plan_locked(uint64_t sram_base, uint32_t sram_size);

    int    fd_   = -1;
    bool   owned_ = true;    // false when adopt() borrowed the handle (no destroy)
    bool   debug_held_ = false;  // h1466: open() took the ARC debug-mode hold
    std::unique_ptr<scal_iface> iface_;  // libscal.so dlopen + symbols, once
    void * scal_        = nullptr;  // scal_handle_t
    void * pool_        = nullptr;  // scal_pool_handle_t (global_hbm)
    void * pool_shared_ = nullptr;  // scal_pool_handle_t (hbm_shared)
    // h1479 L2: the SRAM code pool state, resolved on the first query (load
    // path only: the kernel loader's upload and the launcher's one-time SRAM
    // sizing). Guarded by sram_mu_ like the other lazy load-path state.
    std::mutex      sram_mu_;
    bool            sram_planned_ = false;
    sram_code_pool  sram_pool_{};
    bool            sram_exhausted_logged_ = false;
};

// free-function form of scal_operands::open (the plan's `scal_operands_open`)
std::unique_ptr<scal_operands> scal_operands_open(int fd);

} // namespace ggml::gaudi
