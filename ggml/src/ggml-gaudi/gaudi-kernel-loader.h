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

// gaudi-kernel-loader.h — the H3 kernel-ELF cache (route plan §6.4): decode
// (gaudi-tpc-elf, v20) → upload to device DRAM once (LIN_DMA via the session)
// → cache the device address by kernel name. The G1 PrepareProgBuff/
// DownloadProgram2Device recipe on the modern artifact path. File lookup:
// $GGML_GAUDI_KERNEL_PATH/<name>_gaudi2.o (default: ./kernels).

#pragma once

#include "gaudi-hlthunk-session.h"
#include "gaudi-tpc-elf.h"

#include <mutex>
#include <string>
#include <unordered_map>

namespace ggml::gaudi {

// §27: stage the four TPC function-LUT tables from <dir>/tpc_func_lut32.bin
// into one device arena ([func256][func128][func64][func32]) and return the
// arena VA (0 when the artifact is missing/failed). `bases` receives the four
// base-register VAs in tpc::build_program order (32, 64, 128, 256). Shared by
// the launcher and the bring-up rungs.
uint64_t stage_func_luts(hlthunk_session & session, const std::string & dir, uint64_t bases[4]);

struct loaded_kernel {
    uint64_t               device_addr = 0;  // device VA of the TPC binary
    uint32_t               size        = 0;
    // h1317 Item 12d: the pool the ELF came from and the buffer's core address
    // (0 when the shim does not report one). Synapse keeps TPC code in global
    // HBM and only the ECB lists in hbm_shared; GGML_GAUDI_KERNEL_POOL selects.
    // h1479 L2: "sram" when GGML_GAUDI_TPC_CODE_SRAM placed the text in the
    // on-chip SRAM code pool.
    uint32_t               core_addr   = 0;
    const char *           pool_name   = "hbm_shared";
    tpc_program_header_v20 header;
};

class kernel_loader {
  public:
    explicit kernel_loader(hlthunk_session & session) : session_(session) {}

    // cached upload; nullptr on any failure (logged)
    const loaded_kernel * get(const char * kernel_name);

    // the TPC function-LUT tables, staged once (§27): tpc-clang lowers
    // cross-lane reductions (v_f32_reduce_add) to lookup_1c/2c, which read
    // tables through the four lut_func{32,64,128,256} base registers — the
    // launch must stage real content and program the bases, or the kernel
    // faults the device (tpc_hbw_rresp_err). tpc_func_lut32.bin is the 64 KB
    // payload the HCK test core stages (runtime artifact from the oracle
    // capture, regenerable; never committed). Returns the 4 base VAs
    // (func32, func64, func128, func256) or nullptr when unavailable —
    // kernels that never issue lookups (add_f32) don't need it.
    const uint64_t * func_luts();

    size_t cache_size() const { return cache_.size(); }
    size_t upload_count() const { return uploads_; }

  private:
    bool upload(const std::string & name);

    hlthunk_session &                              session_;
    std::unordered_map<std::string, loaded_kernel> cache_;
    size_t                             uploads_ = 0;
    uint64_t                           lut_vas_[4] = {0, 0, 0, 0};
    bool                               lut_tried_  = false;
    // h455 item 1: one loader may now serve every launcher on the fd, so the
    // lazy upload and LUT staging are serialized. Steady state is one unlocked
    // map hit per launch under the launcher's own single-thread contract; the
    // lock only matters when two contexts share the cache.
    std::mutex mu_;
};

// h455 item 1: the per-fd kernel-ELF + LUT-arena cache. Every launcher on one
// device fd shares it, so the 13 ELF uploads and the 266 KiB LUT arena cost
// 14 x 768 MiB pool pages ONCE per process instead of once per launcher — five
// launchers plus the model and the repack arena exhausted the 126-page pool and
// the KMD refused the fifth launcher's kernels.
//
// h624/D11: the cache is a member of the hlthunk_session it is keyed by (see
// hlthunk_session::kernels), created lazily on first use and released by the
// session's destructor. It used to be a file-scope map<int, unique_ptr<...>>
// keyed by session.fd() — the same "state keyed by fd" debt as the session
// cache itself, and the one fd_globals_gate used to flag.
//
// Why the shared VA is legal: the uploads are read-only after upload(); there
// is one session per device fd (gaudi-session-cache: one entry per fd, and the
// device object opens its fd once), so a hlthunk_device_memory_map VA on it is
// addressable by every CB any launcher submits through that same fd. This
// changes no kernel's VA contract (each kernel still gets its own allocation
// and its own base register), no dispatch and no numerics — only which
// launcher paid for the pages. A standalone launcher that opens its own fd gets
// its own session, hence its own cache.
kernel_loader & gaudi_kernel_loader_for(hlthunk_session & session);

} // namespace ggml::gaudi
