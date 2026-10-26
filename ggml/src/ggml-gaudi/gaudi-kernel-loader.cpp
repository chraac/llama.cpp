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

#include "ggml-impl.h"

#include <cstdio>
#include <cstdlib>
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

    const char *       dir  = getenv("GGML_GAUDI_KERNEL_PATH");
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
    // program buffer)
    const uint64_t handle = hlthunk_device_memory_alloc(session_.fd(), kernel.tpc_binary_size, 0, true, false);
    const uint64_t va     = handle != 0 ? hlthunk_device_memory_map(session_.fd(), handle, 0) : 0;
    if (va == 0) {
        GGML_LOG_ERROR("ggml-gaudi: device alloc/map failed for %s (%u bytes)\n", name.c_str(), kernel.tpc_binary_size);
        return false;
    }

    if (!session_.copy_h2d_direct(va, kernel.tpc_binary, kernel.tpc_binary_size)) {
        GGML_LOG_ERROR("ggml-gaudi: kernel upload failed for %s\n", name.c_str());
        return false;
    }

    loaded_kernel & k = cache_[name];
    k.device_addr = va;
    k.size        = kernel.tpc_binary_size;
    k.header      = kernel.header;
    uploads_++;
    return true;
}

const loaded_kernel * kernel_loader::get(const char * kernel_name) {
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

} // namespace ggml::gaudi
