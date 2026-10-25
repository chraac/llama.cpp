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

// gaudi-scal-init.cpp — M1 of the FW bring-up port (see gaudi-scal-init.h).

#include "gaudi-scal-init.h"

#include "gaudi-cb.h"
#include "gaudi-hlthunk-shim.h"

#include <cstring>
#include <fstream>
#include <utility>

#if defined(__unix__) || defined(__APPLE__)
#    include <sys/mman.h>
#endif

namespace ggml::gaudi {

namespace {

qman_reset_program wrap(const cb::builder & b) {
    qman_reset_program prog = {};
    const std::vector<uint8_t> & bytes = b.bytes();
    if (bytes.size() > sizeof(prog.bytes)) {
        return prog;  // size 0: caller treats as failure
    }
    memcpy(prog.bytes, bytes.data(), bytes.size());
    prog.size = (uint32_t) bytes.size();
    return prog;
}

}  // namespace

qman_reset_program build_qman_reset_program(bool pdma) {
    // scal resetQMANs(): the same four writes on every active QMAN; the PDMA
    // queues additionally get their arbiter enabled. No barriers — these are
    // register writes the CP retires in order.
    cb::builder b;
    b.wreg32(QMAN_REG_CP_EXT_SWITCH, 0, cb::barrier::none);
    b.wreg32(QMAN_REG_CP_EXT_SWITCH, 0, cb::barrier::none);  // hardware quirk: twice
    b.wreg32(QMAN_REG_ARC_CQ_CFG0, 1, cb::barrier::none);    // shadow CI/ICI off
    b.wreg32(QMAN_REG_CQ_CFG0_4, 1, cb::barrier::none);
    if (pdma) {
        b.wreg32(QMAN_REG_ARB_CFG_0, QMAN_ARB_CFG_PDMA, cb::barrier::none);
    }
    return wrap(b);
}

qman_reset_program build_qman_fence_probe_program() {
    cb::builder b;
    b.wreg32(QMAN_REG_CP_FENCE0_CNT, 0, cb::barrier::none);
    return wrap(b);
}

bool scal_init_halt_cores(int fd, const uint32_t * core_ids, uint32_t n, std::string * err) {
    if (fd < 0 || core_ids == nullptr || n == 0) {
        if (err != nullptr) {
            *err = "halt: bad arguments";
        }
        return false;
    }
    // HL_ENGINE_CORE_HALT comes from the driver UAPI (drm/habanalabs_accel.h)
    if (hlthunk_engines_command(fd, core_ids, n, HL_ENGINE_CORE_HALT) != 0) {
        if (err != nullptr) {
            *err = "hlthunk_engines_command(HALT) failed";
        }
        return false;
    }
    return true;
}

bool scal_init_run_cores(int fd, const uint32_t * core_ids, uint32_t n, std::string * err) {
    if (fd < 0 || core_ids == nullptr || n == 0) {
        if (err != nullptr) {
            *err = "run: bad arguments";
        }
        return false;
    }
    if (hlthunk_engines_command(fd, core_ids, n, HL_ENGINE_CORE_RUN) != 0) {
        if (err != nullptr) {
            *err = "hlthunk_engines_command(RUN) failed";
        }
        return false;
    }
    return true;
}

bool scal_init_load_fw_image(const std::string & path, fw_image & out, std::string * err) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        if (err != nullptr) {
            *err = "cannot open " + path;
        }
        return false;
    }
    const std::streamsize file_size = file.tellg();
    if (file_size < (std::streamsize) sizeof(arc_fw_metadata)) {
        if (err != nullptr) {
            *err = path + ": shorter than the FW metadata header";
        }
        return false;
    }
    file.seekg(0, std::ios::beg);

    fw_image img;
    file.read(reinterpret_cast<char *>(&img.meta), sizeof(img.meta));
    if (!file) {
        if (err != nullptr) {
            *err = path + ": metadata read failed";
        }
        return false;
    }

    const arc_fw_metadata & m = img.meta;
    img.scheduler = m.uuid[0] == SCHED_FW_UUID[0] && m.uuid[1] == SCHED_FW_UUID[1] &&
                    m.uuid[2] == SCHED_FW_UUID[2] && m.uuid[3] == SCHED_FW_UUID[3];
    img.engine = m.uuid[0] == ENG_FW_UUID[0] && m.uuid[1] == ENG_FW_UUID[1] && m.uuid[2] == ENG_FW_UUID[2] &&
                 m.uuid[3] == ENG_FW_UUID[3];
    if (!img.scheduler && !img.engine) {
        if (err != nullptr) {
            *err = path + ": neither a scheduler nor an engine FW uuid";
        }
        return false;
    }
    if (m.specs_version != ARC_FW_INIT_CONFIG_VER) {
        if (err != nullptr) {
            *err = path + ": specs_version mismatch (image " + std::to_string(m.specs_version) + ", expected " +
                   std::to_string(ARC_FW_INIT_CONFIG_VER) + ")";
        }
        return false;
    }
    // the router reads whole sections; anything beyond the file is a corrupt bin
    if ((uint64_t) m.dccm_section_offset + m.dccm_section_size > (uint64_t) file_size ||
        (uint64_t) m.hbm_section_offset + m.hbm_section_size > (uint64_t) file_size) {
        if (err != nullptr) {
            *err = path + ": section extends past the file end";
        }
        return false;
    }

    img.dccm.assign(m.dccm_section_size, 0);
    file.seekg(m.dccm_section_offset, std::ios::beg);
    file.read(reinterpret_cast<char *>(img.dccm.data()), (std::streamsize) img.dccm.size());
    if (!file) {
        if (err != nullptr) {
            *err = path + ": dccm section read failed";
        }
        return false;
    }

    img.hbm.assign(m.hbm_section_size, 0);
    if (m.hbm_section_size != 0) {
        file.seekg(m.hbm_section_offset, std::ios::beg);
        file.read(reinterpret_cast<char *>(img.hbm.data()), (std::streamsize) img.hbm.size());
        if (!file) {
            if (err != nullptr) {
                *err = path + ": hbm section read failed";
            }
            return false;
        }
    }

    // schedulers occupy both 32 KB DCCM halves, engine ARCs one
    img.dccm_chunks = img.scheduler ? 2 : 1;
    out             = std::move(img);
    return true;
}

uint64_t scal_init_dccm_block(uint32_t core_id) {
    // driver table (gaudi2_arc_dccm_bases[] + CFG_BASE) for the cores this
    // backend drives: sched ARC0-3, dcore0's TPC QMAN ARCs (TPC0 = cpu 6),
    // and the dcore0 MME/PDMA ARCs. Everything else is not tabulated yet.
    switch (core_id) {
        case 0:  return 0x1000007FFCE90000ull;  // ARC_FARM_ARC0_DCCM0
        case 1:  return 0x1000007FFCEB0000ull;  // ARC_FARM_ARC1_DCCM0
        case 2:  return 0x1000007FFCED0000ull;  // ARC_FARM_ARC2_DCCM0
        case 3:  return 0x1000007FFCEF0000ull;  // ARC_FARM_ARC3_DCCM0
        default: break;
    }
    if (core_id >= 6 && core_id <= 11) {           // dcore0 TPC0..TPC5, 0x10000 apart
        return 0x1000007FFC000000ull + (uint64_t) (core_id - 6) * 0x10000ull;
    }
    return 0;
}

bool scal_init_load_dccm(int fd, uint32_t core_id, const fw_image & img, bool verify, std::string * err) {
    const uint64_t block = scal_init_dccm_block(core_id);
    if (fd < 0 || block == 0 || img.dccm.empty()) {
        if (err != nullptr) {
            *err = "dccm load: unsupported core or empty image";
        }
        return false;
    }

    uint32_t block_size = 0;
    uint64_t handle     = 0;
    if (hlthunk_get_hw_block(fd, block, &block_size, &handle) != 0 || handle == 0) {
        if (err != nullptr) {
            *err = "dccm load: get_hw_block failed for core " + std::to_string(core_id);
        }
        return false;
    }
    if (img.dccm.size() > block_size) {
        if (err != nullptr) {
            *err = "dccm load: image (" + std::to_string(img.dccm.size()) + " B) exceeds the " +
                   std::to_string(block_size) + " B block";
        }
        return false;
    }

    uint8_t * base = nullptr;
    bool      mapped = false;
    if (gaudi_hlthunk_is_stub()) {
        base = reinterpret_cast<uint8_t *>(uintptr_t(handle));
    } else {
        void * p = mmap(nullptr, block_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) handle);
        if (p == MAP_FAILED) {
            if (err != nullptr) {
                *err = "dccm load: mmap failed";
            }
            return false;
        }
        base   = static_cast<uint8_t *>(p);
        mapped = true;
    }

    memcpy(base, img.dccm.data(), img.dccm.size());
    bool ok = true;
    if (verify) {
        const int cmp = memcmp(base, img.dccm.data(), img.dccm.size());
        if (cmp != 0) {
            size_t at = 0;
            while (at + 1 < img.dccm.size() && base[at] == img.dccm[at]) {
                at++;
            }
            if (err != nullptr) {
                *err = "dccm load: readback differs at byte " + std::to_string(at) + " (wrote 0x" +
                       std::to_string(img.dccm[at]) + ", read " + std::to_string(base[at]) + ")";
            }
            ok = false;
        }
    }

    if (mapped) {
        munmap(base, block_size);
    }
    return ok;
}

}  // namespace ggml::gaudi
