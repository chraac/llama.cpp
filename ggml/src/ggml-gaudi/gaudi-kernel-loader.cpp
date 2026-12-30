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

// gaudi-kernel-loader.cpp — GNU/Clang only (shares the cb/session layer).

#include "gaudi-kernel-loader.h"

#include "gaudi-scal-operands.h"  // h738: seam-on ELF/LUT allocations from hbm_shared
#include "gaudi-ops.h"  // h1266: knob_getenv (load-path knobs)
#include "gaudi-session-knobs.h"  // h1479 L2: GGML_GAUDI_TPC_CODE_SRAM (read once)
#include "ggml-impl.h"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <vector>

namespace ggml::gaudi {

static bool read_whole_file(const std::string & path, std::vector<uint8_t> & out) {
    FILE * f = fopen(path.c_str(), "rb");
    if (f == nullptr) {
        return false;
    }
    fseek(f, 0, SEEK_END);
    const long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (size <= 0) {
        fclose(f);
        return false;
    }
    out.resize((size_t) size);
    const bool ok = fread(out.data(), 1, out.size(), f) == out.size();
    fclose(f);
    return ok;
}

bool kernel_loader::upload(const std::string & name) {
    // dispatch names carry a ggml_ prefix (gaudi-ops); kernel files don't
    std::string file_name = name;
    if (file_name.rfind("ggml_", 0) == 0) {
        file_name.erase(0, 5);
    }

    const char *       dir  = knob_getenv("GGML_GAUDI_KERNEL_PATH");
    const std::string path = std::string(dir ? dir : "./kernels") + "/" + file_name + "_gaudi2.o";

    std::vector<uint8_t> elf;
    if (!read_whole_file(path, elf)) {
        GGML_LOG_ERROR("ggml-gaudi: kernel ELF not found: %s (set GGML_GAUDI_KERNEL_PATH)\n", path.c_str());
        return false;
    }

    tpc_elf    kernel;
    std::string error;
    if (!load_tpc_elf(elf.data(), elf.size(), kernel, error)) {
        GGML_LOG_ERROR("ggml-gaudi: %s: %s\n", path.c_str(), error.c_str());
        return false;
    }

    // one device allocation per kernel; the handle is intentionally leaked
    // with the process (the cache is process-lifetime, like the G1 recipe's
    // program buffer). h738: seam-on the ELF comes from scal's hbm_shared pool
    // (likewise never freed); seam-off the two hlthunk calls are the old path
    // verbatim. h1317 Item 12d: GGML_GAUDI_KERNEL_POOL=global_hbm selects
    // scal's global_hbm pool instead (Synapse keeps TPC code in global HBM and
    // only the ECB lists in hbm_shared; exact string compare, unset/empty/"0"
    // keeps hbm_shared).
    const char * pool_env     = knob_getenv("GGML_GAUDI_KERNEL_POOL");
    const bool   want_global  = pool_env != nullptr && std::strcmp(pool_env, "global_hbm") == 0;
    const auto   which_pool   = want_global ? ggml::gaudi::scal_operands::pool::global_hbm
                                            : ggml::gaudi::scal_operands::pool::hbm_shared;
    const char * pool_name    = want_global ? "global_hbm" : "hbm_shared";
    ggml::gaudi::scal_operands * scal   = session_.scal();
    uint64_t                     handle = 0;
    uint64_t                     va     = 0;
    uint32_t                     core   = 0;
    if (scal != nullptr) {
        // h1479 L2: GGML_GAUDI_TPC_CODE_SRAM (default ON, "0" opts out; read once in
        // session_knobs) stages the text in scal's on-chip SRAM code pool (the
        // top 2 MiB below scal's nop slot: the same 4 GiB HI window as the
        // idle-core nop kernel, and the faster instruction refill). The pool
        // is process-lifetime like every other kernel allocation; when it is
        // unavailable or exhausted this falls through to today's placement
        // byte for byte (hbm_shared / global_hbm, or the hlthunk path below
        // when scal itself is absent).
        bool placed = false;
        if (session_knobs::instance().tpc_code_sram()) {
            const hlthunk_hw_ip_info & hw      = session_.hw_ip();
            uint64_t                   sram_va = 0;
            if (scal->sram_code_alloc(hw.sram_base_address, hw.sram_size, kernel.tpc_binary_size, &sram_va)) {
                va        = sram_va;
                pool_name = "sram";
                placed    = true;
            }
        }
        if (!placed) {
            void * buf = scal->alloc(which_pool, kernel.tpc_binary_size, &va, "elf");
            if (buf != nullptr) {
                (void) scal->buffer_core_address(buf, &core);
            }
        }
    } else {
        pool_name = "hlthunk";
        handle = hlthunk_device_memory_alloc(session_.fd(), kernel.tpc_binary_size, 0, true, false);
        va     = handle != 0 ? hlthunk_device_memory_map(session_.fd(), handle, 0) : 0;
    }
    if (va == 0) {
        GGML_LOG_ERROR("ggml-gaudi: device alloc/map failed for %s (%u bytes)\n", name.c_str(), kernel.tpc_binary_size);
        return false;
    }
    GGML_LOG_INFO("ggml-gaudi: kernel %s: pool=%s size=%u va=0x%llx core=0x%x%s\n", name.c_str(), pool_name,
                  kernel.tpc_binary_size, (unsigned long long) va, core,
                  (va & 0x1FFFull) == 0 ? " (0x2000-aligned)" : " (NOT 0x2000-aligned)");

    // the bounce path (copy_h2d): one d2d DMA out of the session's mapped copy
    // staging buffer, so the upload costs no hlthunk_host_memory_map/unmap --
    // that unmap is ~200 us and there is one per kernel here and per LUT arena
    if (!session_.copy_h2d(va, kernel.tpc_binary, kernel.tpc_binary_size)) {
        GGML_LOG_ERROR("ggml-gaudi: kernel upload failed for %s\n", name.c_str());
        return false;
    }

    loaded_kernel & k = cache_[name];
    k.device_addr = va;
    k.size        = kernel.tpc_binary_size;
    k.core_addr   = core;
    k.pool_name   = pool_name;
    k.header      = kernel.header;
    uploads_++;
    return true;
}

const loaded_kernel * kernel_loader::get(const char * kernel_name) {
    // h455: the cache may be shared by several launchers on one fd.
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = cache_.find(kernel_name);
    if (it != cache_.end()) {
        return &it->second;
    }
    if (!upload(kernel_name)) {
        cache_.erase(kernel_name);
        return nullptr;
    }
    return &cache_[kernel_name];
}

// §27: the four TPC function-LUT tables. Captured from the HCK test core
// (oracle dump of a gemv_f32 run): one arena holds all four tables end to end,
// [func256][func128][func64][func32], with sizes 0x68000 / 0x34000 / 0x1c000 /
// 0x1c000 bytes — i.e. 26624 entries of 16 B, 26624 of 8 B, 28672 of 4 B each
// (the func32 region is 0x1c000 B). The test core stages tpc_func_lut32.bin
// (64 KB, runtime-generated, regenerable) at the func32 base. Kernels with
// cross-lane reductions (v_f32_reduce_add lowers to lookup_1c/2c) read these
// through the lut_func* base registers — without the bases programmed the
// lookup reads garbage and faults the device (tpc_hbw_rresp_err + PMMU page
// fault, §27).
namespace {
constexpr uint64_t lut_func128_off = 0x68000;  // from func256
constexpr uint64_t lut_func64_off  = 0x9C000;  // from func256 (0x68000 + 0x34000)
constexpr uint64_t lut_func32_off  = 0xB8000;  // from func256 (0x9C000 + 0x1c000)
constexpr uint64_t lut_arena_size  = 0xD4000;  // func32_off + its 0x1c000
} // namespace

std::uint64_t stage_func_luts(hlthunk_session & session, const std::string & dir, uint64_t bases[4]) {
    bases[0] = bases[1] = bases[2] = bases[3] = 0;

    // preferred: the complete arena (all four tables), captured from the HCK
    // test core's mapped buffers; fallback: the 64 KB func32 payload only
    std::vector<uint8_t> full;
    const bool           have_full = read_whole_file(dir + "/tpc_func_lut.bin", full) && full.size() >= lut_arena_size;

    std::vector<uint8_t> blob;
    if (!have_full && !read_whole_file(dir + "/tpc_func_lut32.bin", blob)) {
        return 0;
    }

    std::vector<uint8_t> arena(lut_arena_size, 0);
    const bool           replicate =
        !have_full && knob_getenv("GGML_GAUDI_LUT_REPLICATE") != nullptr;
    auto place = [&](uint64_t off, uint64_t cap) {
        memcpy(arena.data() + off, blob.data(), blob.size() < cap ? blob.size() : cap);
    };
    if (have_full) {
        memcpy(arena.data(), full.data(), lut_arena_size);
    } else {
        // partial staging is a probe path, not a correct launch: the f32
        // reduction pattern lives outside the 64 KB func32 payload, so a
        // reduce would silently sum the wrong lane count. Refuse unless the
        // operator explicitly asks for the probe form. (Empty-string check:
        // docker compose forwards unset knobs as "".)
        const char * partial = knob_getenv("GGML_GAUDI_LUT_PARTIAL");
        if ((partial == nullptr || partial[0] == '\0') && !replicate) {
            GGML_LOG_ERROR("ggml-gaudi: only the 64 KB func32 LUT payload is present; "
                           "reduction kernels need the full arena (tpc_func_lut.bin). "
                           "Set GGML_GAUDI_LUT_PARTIAL=1 to stage it anyway (probe only)\n");
            return 0;
        }
        GGML_LOG_WARN("ggml-gaudi: partial LUT arena (64 KB func32 only) — reduction "
                      "kernels will compute wrong sums; use tpc_func_lut.bin\n");
        if (replicate) {
            place(0,               0x68000);
            place(lut_func128_off, 0x34000);
            place(lut_func64_off,  0x1c000);
        }
        place(lut_func32_off, 0x1c000);
    }

    // h738: seam-on the LUT arena comes from scal's hbm_shared pool (never
    // freed, like the hlthunk handle); seam-off the two hlthunk calls are the
    // old path verbatim.
    ggml::gaudi::scal_operands * scal   = session.scal();
    uint64_t                     handle = 0;
    uint64_t                     va     = 0;
    if (scal != nullptr) {
        (void) scal->alloc(ggml::gaudi::scal_operands::pool::hbm_shared, arena.size(), &va, "lut");
    } else {
        handle = hlthunk_device_memory_alloc(session.fd(), arena.size(), 0, true, false);
        va     = handle != 0 ? hlthunk_device_memory_map(session.fd(), handle, 0) : 0;
    }
    if (va == 0) {
        GGML_LOG_ERROR("ggml-gaudi: LUT alloc/map failed (%zu bytes)\n", arena.size());
        return 0;
    }
    if (!session.copy_h2d(va, arena.data(), (uint32_t) arena.size())) {
        GGML_LOG_ERROR("ggml-gaudi: LUT upload failed\n");
        return 0;
    }

    // base-register VAs (func32, func64, func128, func256) — the order
    // tpc::build_program writes them
    bases[0] = va + lut_func32_off;
    bases[1] = va + lut_func64_off;
    bases[2] = va + lut_func128_off;
    bases[3] = va;
    GGML_LOG_INFO("ggml-gaudi: TPC function LUT arena 0x%llx (%zu B), tables 32/64/128/256 at "
                  "0x%llx/0x%llx/0x%llx/0x%llx%s\n", (unsigned long long) va, arena.size(),
                  (unsigned long long) bases[0], (unsigned long long) bases[1],
                  (unsigned long long) bases[2], (unsigned long long) bases[3],
                  replicate ? " (replicated)" : "");
    return va;
}

const uint64_t * kernel_loader::func_luts() {
    // h455: one staged arena per fd, shared by every launcher on it.
    std::lock_guard<std::mutex> lock(mu_);
    if (lut_tried_) {
        return lut_vas_[0] != 0 ? lut_vas_ : nullptr;
    }
    lut_tried_ = true;

    const char * dir = knob_getenv("GGML_GAUDI_KERNEL_PATH");
    if (stage_func_luts(session_, dir ? dir : "./kernels", lut_vas_) == 0) {
        GGML_LOG_WARN("ggml-gaudi: no TPC function LUTs in %s; kernels that lower to "
                      "lookup_1c/2c (reduce/shuffle) will fault — see h3-oracle-notes §27\n",
                      dir ? dir : "./kernels");
        return nullptr;
    }
    return lut_vas_;
}

// h624/D11: the cache is a member of the long-standing session object it is
// keyed by (it used to be a file-scope map<int, unique_ptr<kernel_loader>>).
// Creation is still lazy and thread-safe on first use; entries are never
// erased — the device pages are intentionally leaked with the session (see
// upload()). One session per fd means one loader per fd, as before.
kernel_loader & hlthunk_session::kernels() {
    static std::mutex mu;

    std::lock_guard<std::mutex> lock(mu);
    if (!kernels_) {
        kernels_.reset(new kernel_loader(*this));
    }
    return *kernels_;
}

kernel_loader & gaudi_kernel_loader_for(hlthunk_session & session) {
    return session.kernels();
}

} // namespace ggml::gaudi
