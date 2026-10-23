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

#include <map>
#include <string>

namespace ggml::gaudi {

struct loaded_kernel {
    uint64_t               device_addr = 0;  // device DRAM VA of the TPC binary
    uint32_t               size        = 0;
    tpc_program_header_v20 header;
};

class kernel_loader {
  public:
    explicit kernel_loader(hlthunk_session & session) : session_(session) {}

    // cached upload; nullptr on any failure (logged)
    const loaded_kernel * get(const char * kernel_name);

    size_t cache_size() const { return cache_.size(); }
    size_t upload_count() const { return uploads_; }

  private:
    bool upload(const std::string & name);

    hlthunk_session &                  session_;
    std::map<std::string, loaded_kernel> cache_;
    size_t                             uploads_ = 0;
};

} // namespace ggml::gaudi
