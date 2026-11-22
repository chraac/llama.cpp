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
#include "gaudi-hlthunk-session.h"
#include "vendor/asic_reg/gaudi2/qman_arc_aux_regs.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#    include <sys/mman.h>
#endif

namespace ggml::gaudi {

namespace {

qman_reset_program wrap(const cb::builder & b) {
    qman_reset_program prog = {};
    const std::vector<uint8_t> & bytes = b.bytes();
    if (bytes.size() > sizeof(prog.bytes)) {
        // loud, not just size-0: a silently dropped program reads as "build
        // failed" in the rungs, which hides the real cause (capacity)
        GGML_LOG_ERROR("ggml-gaudi: qman program overflow (%zu B > %zu B)\n", bytes.size(),
                       sizeof(prog.bytes));
        return prog;  // size 0: caller treats as failure
    }
    memcpy(prog.bytes, bytes.data(), bytes.size());
    prog.size = (uint32_t) bytes.size();
    return prog;
}

bringup_program wrap_program(const cb::builder & b) {
    bringup_program prog = {};
    const std::vector<uint8_t> & bytes = b.bytes();
    if (bytes.size() > sizeof(prog.bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: bringup program overflow (%zu B > %zu B)\n", bytes.size(),
                       sizeof(prog.bytes));
        return prog;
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

bool scal_init_read_dccm(int fd, uint32_t core_id, uint32_t offset, void * dst, uint32_t size,
                         std::string * err) {
    const uint64_t block = scal_init_dccm_block(core_id);
    if (fd < 0 || block == 0 || dst == nullptr || size == 0) {
        if (err != nullptr) {
            *err = "dccm read: bad arguments";
        }
        return false;
    }
    uint32_t block_size = 0;
    uint64_t handle     = 0;
    if (hlthunk_get_hw_block(fd, block, &block_size, &handle) != 0 || handle == 0 ||
        offset + size > block_size) {
        if (err != nullptr) {
            *err = "dccm read: block map failed or range out of bounds";
        }
        return false;
    }
    if (gaudi_hlthunk_is_stub()) {
        memcpy(dst, reinterpret_cast<const uint8_t *>(uintptr_t(handle)) + offset, size);
        return true;
    }
    void * p = mmap(nullptr, block_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) handle);
    if (p == MAP_FAILED) {
        if (err != nullptr) {
            *err = "dccm read: mmap failed";
        }
        return false;
    }
    memcpy(dst, static_cast<const uint8_t *>(p) + offset, size);
    munmap(p, block_size);
    return true;
}

bool scal_init_write_dccm(int fd, uint32_t core_id, uint32_t offset, const void * src, uint32_t size,
                          std::string * err) {
    const uint64_t block = scal_init_dccm_block(core_id);
    if (fd < 0 || block == 0 || src == nullptr || size == 0) {
        if (err != nullptr) {
            *err = "dccm write: bad arguments";
        }
        return false;
    }
    uint32_t block_size = 0;
    uint64_t handle     = 0;
    if (hlthunk_get_hw_block(fd, block, &block_size, &handle) != 0 || handle == 0 ||
        offset + size > block_size) {
        if (err != nullptr) {
            *err = "dccm write: block map failed or range out of bounds";
        }
        return false;
    }
    if (gaudi_hlthunk_is_stub()) {
        memcpy(reinterpret_cast<uint8_t *>(uintptr_t(handle)) + offset, src, size);
        return true;
    }
    void * p = mmap(nullptr, block_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) handle);
    if (p == MAP_FAILED) {
        if (err != nullptr) {
            *err = "dccm write: mmap failed";
        }
        return false;
    }
    memcpy(static_cast<uint8_t *>(p) + offset, src, size);
    munmap(p, block_size);
    return true;
}

uint64_t scal_init_dccm_block(uint32_t core_id) {
    // driver table (gaudi2_arc_dccm_bases[] + CFG_BASE; gaudi2_blocks.h):
    // ARC-farm schedulers 0-3, every TPC QMAN ARC (6-29, 30 = the isolated
    // 25th TPC), the MME QM ARCs (31 = dcore0 and 32 = dcore2 engines, 4/5
    // the dcore1/dcore3 MME-slave schedulers) and the PDMA QM ARCs.
    switch (core_id) {
        case 0:  return 0x1000007FFCE90000ull;  // ARC_FARM_ARC0_DCCM0
        case 1:  return 0x1000007FFCEB0000ull;  // ARC_FARM_ARC1_DCCM0
        case 2:  return 0x1000007FFCED0000ull;  // ARC_FARM_ARC2_DCCM0
        case 3:  return 0x1000007FFCEF0000ull;  // ARC_FARM_ARC3_DCCM0
        case 4:  return 0x1000007FFC2C0000ull;  // DCORE1_MME_QM_ARC (scheduler ARC4)
        case 5:  return 0x1000007FFC6C0000ull;  // DCORE3_MME_QM_ARC (scheduler ARC5)
        case 31: return 0x1000007FFC0C0000ull;  // DCORE0_MME0
        case 32: return 0x1000007FFC4C0000ull;  // DCORE2_MME0
        case 41: return 0x1000007FFCC80000ull;  // DCORE0_PDMA0
        case 42: return 0x1000007FFCC90000ull;  // DCORE0_PDMA1
        default: break;
    }
    // TPC QM ARCs: dcore0 hosts TPC0-5 (cores 6-11) plus the isolated TPC6
    // (core 30); dcore1-3 host TPC0-5 each (cores 12-29), 0x10000 apart
    constexpr uint64_t tpc_dcore_base[4] = { 0x1000007FFC000000ull, 0x1000007FFC200000ull,
                                              0x1000007FFC400000ull, 0x1000007FFC600000ull };
    if (core_id >= 6 && core_id <= 11) {  // dcore0 TPC0..TPC5
        return tpc_dcore_base[0] + (uint64_t) (core_id - 6) * 0x10000ull;
    }
    if (core_id == 30) {  // the isolated 25th TPC (dcore0/tpc6)
        return 0x1000007FFC060000ull;
    }
    if (core_id >= 12 && core_id <= 29) {  // dcore1-3 TPC0..TPC5 (ARC12..ARC29)
        const uint32_t dcore    = 1 + (core_id - 12) / 6;
        const uint32_t instance = (core_id - 12) % 6;
        return tpc_dcore_base[dcore] + (uint64_t) instance * 0x10000ull;
    }
    return 0;
}

bool scal_init_map_context(int fd, std::string * err) {
    // The exact block set scal maps at init (its hlthunk_get_hw_block trace,
    // notes §22): every engine ARC DCCM (32 KB), the four farm scheduler
    // DCCMs (64 KB) with their AUX windows, the two MME-slave DCCMs + AUX,
    // and dcore1-3's OBJS (81920) + GLBL (4096). Device-side accesses by the
    // FW resolve in this user context, so the set has to match scal's before
    // anything is RUN. GLBL is mapped but never read: user reads of that
    // block are a privileged access the driver treats as fatal.
    static const struct {
        uint64_t addr;
        uint32_t size;
    } k_blocks[] = {
        { 0x1000007ffc000000ull, 32768 },
        { 0x1000007ffc010000ull, 32768 },
        { 0x1000007ffc020000ull, 32768 },
        { 0x1000007ffc030000ull, 32768 },
        { 0x1000007ffc040000ull, 32768 },
        { 0x1000007ffc050000ull, 32768 },
        { 0x1000007ffc0c0000ull, 32768 },
        { 0x1000007ffc1c0000ull, 32768 },
        { 0x1000007ffc1d0000ull, 32768 },
        { 0x1000007ffc200000ull, 32768 },
        { 0x1000007ffc210000ull, 32768 },
        { 0x1000007ffc220000ull, 32768 },
        { 0x1000007ffc230000ull, 32768 },
        { 0x1000007ffc240000ull, 32768 },
        { 0x1000007ffc250000ull, 32768 },
        { 0x1000007ffc2c0000ull, 32768 },
        { 0x1000007ffc2cf000ull, 4096 },
        { 0x1000007ffc300000ull, 81920 },
        { 0x1000007ffc31e000ull, 4096 },
        { 0x1000007ffc3c0000ull, 32768 },
        { 0x1000007ffc3d0000ull, 32768 },
        { 0x1000007ffc400000ull, 32768 },
        { 0x1000007ffc410000ull, 32768 },
        { 0x1000007ffc420000ull, 32768 },
        { 0x1000007ffc430000ull, 32768 },
        { 0x1000007ffc440000ull, 32768 },
        { 0x1000007ffc450000ull, 32768 },
        { 0x1000007ffc4c0000ull, 32768 },
        { 0x1000007ffc500000ull, 81920 },
        { 0x1000007ffc51e000ull, 4096 },
        { 0x1000007ffc5c0000ull, 32768 },
        { 0x1000007ffc5d0000ull, 32768 },
        { 0x1000007ffc600000ull, 32768 },
        { 0x1000007ffc610000ull, 32768 },
        { 0x1000007ffc620000ull, 32768 },
        { 0x1000007ffc630000ull, 32768 },
        { 0x1000007ffc640000ull, 32768 },
        { 0x1000007ffc650000ull, 32768 },
        { 0x1000007ffc6c0000ull, 32768 },
        { 0x1000007ffc6cf000ull, 4096 },
        { 0x1000007ffc700000ull, 81920 },
        { 0x1000007ffc71e000ull, 4096 },
        { 0x1000007ffc7c0000ull, 32768 },
        { 0x1000007ffc7d0000ull, 32768 },
        { 0x1000007ffcc80000ull, 32768 },
        { 0x1000007ffcc90000ull, 32768 },
        // NOT mapped: 0x1000007ffca00000 is the local 64 KB QMAN window every
        // engine config program names as c_local_address (cp_msg_base2[4], AUX
        // at +0x8000). A 2026-11-08 capture of scal shows it is the SAME
        // constant for dcore0-3 and every TPC/PDMA/MME, so it is not per-QMAN -
        // and scal never calls get_hw_block on it. hlthunk_get_hw_block refuses
        // it here even in debug mode, so it cannot be added to this set; the
        // engine FW's write to it stays the open question (§11.12a).
        { 0x1000007ffce00000ull, 32768 },
        { 0x1000007ffce10000ull, 32768 },
        { 0x1000007ffce8f000ull, 4096 },
        { 0x1000007ffce90000ull, 65536 },
        { 0x1000007ffceaf000ull, 4096 },
        { 0x1000007ffceb0000ull, 65536 },
        { 0x1000007ffcecf000ull, 4096 },
        { 0x1000007ffced0000ull, 65536 },
        { 0x1000007ffceef000ull, 4096 },
        { 0x1000007ffcef0000ull, 65536 },
        { 0x1000007ffd410000ull, 32768 },
        { 0x1000007ffd430000ull, 32768 },
        { 0x1000007ffd490000ull, 32768 },
        { 0x1000007ffd4b0000ull, 32768 },
        { 0x1000007ffd510000ull, 32768 },
        { 0x1000007ffd530000ull, 32768 },
        { 0x1000007ffd590000ull, 32768 },
        { 0x1000007ffd5b0000ull, 32768 },
        { 0x1000007ffd610000ull, 32768 },
        { 0x1000007ffd630000ull, 32768 },
        { 0x1000007ffd690000ull, 32768 },
        { 0x1000007ffd6b0000ull, 32768 },
        { 0x1000007ffd710000ull, 32768 },
        { 0x1000007ffd730000ull, 32768 },
        { 0x1000007ffd790000ull, 32768 },
        { 0x1000007ffd7b0000ull, 32768 },
        { 0x1000007ffd810000ull, 32768 },
        { 0x1000007ffd830000ull, 32768 },
        { 0x1000007ffd890000ull, 32768 },
        { 0x1000007ffd8b0000ull, 32768 },
        { 0x1000007ffd910000ull, 32768 },
        { 0x1000007ffd930000ull, 32768 },
        { 0x1000007ffd990000ull, 32768 },
        { 0x1000007ffd9b0000ull, 32768 },
    };
    static std::vector<void *> keep;  // process-lifetime mappings
    for (const auto & b : k_blocks) {
        uint32_t size   = 0;
        uint64_t handle = 0;
        if (hlthunk_get_hw_block(fd, b.addr, &size, &handle) != 0 || handle == 0 || size == 0) {
            if (gaudi_hlthunk_is_stub()) {
                continue;  // the CI model covers the ARC blocks it needs, not all 80
            }
            if (err != nullptr) {
                char msg[96];
                snprintf(msg, sizeof(msg), "context map: block 0x%llx failed",
                         (unsigned long long) b.addr);
                *err = msg;
            }
            return false;
        }
        if (gaudi_hlthunk_is_stub()) {
            continue;  // the stub's handle is the shadow pointer already
        }
        void * p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) handle);
        if (p == MAP_FAILED) {
            if (err != nullptr) {
                char msg[96];
                snprintf(msg, sizeof(msg), "context map: block 0x%llx mmap failed",
                         (unsigned long long) b.addr);
                *err = msg;
            }
            return false;
        }
        keep.push_back(p);
    }
    return true;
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

    // Dword stores, not a bulk memcpy: on this card a 32 KB memcpy into a
    // device BAR window lands only its first ~8 KB (measured on the MME QMAN
    // ARC, byte 8264), while the same bytes written as dword stores read back
    // byte-exact through a fresh mapping. Keep the tail byte-safe.
    {
        const size_t n_dw = img.dccm.size() / 4;
        volatile uint32_t * dst = reinterpret_cast<volatile uint32_t *>(base);
        const uint8_t * src = img.dccm.data();
        for (size_t i = 0; i < n_dw; i++) {
            uint32_t w = 0;
            memcpy(&w, src + 4 * i, 4);
            dst[i] = w;
        }
        for (size_t i = 4 * n_dw; i < img.dccm.size(); i++) {
            base[i] = src[i];
        }
    }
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

// The MME-slave schedulers (ARCs 4/5) expose only a 32 KB DCCM window; the
// upper half is selected by AUX.MME_ARC_UPPER_DCCM_EN. scal's LoadFWDccm
// copies the low half, writes 1 to the enable, copies the high half, then
// writes 0 back. The AUX block is not host-mappable, so the switch rides a
// QMAN MsgLong; the copies ride the QMAN's msg_short window with cp_msg_base3
// pointed at the DCCM (scal's genLowerCpFWLoad form).
namespace {

bool submit_qman_program(hlthunk_session & s, const std::vector<uint8_t> & bytes, uint32_t qid,
                         bool fence_after, std::string * err) {
    hlthunk_session::cb_buffer cb;
    if (!s.alloc_cb(cb, 128 + bytes.size() + 64)) {  // inline form appends wait+fence
        if (err != nullptr) {
            *err = "mme dccm load: cb alloc";
        }
        return false;
    }
    // a 64 KB program rides scal's CpDma form on hardware (the fetched payload
    // at cb+128); the CI stub does not execute CpDma, so it gets the bytes
    // inline
    uint32_t submit_bytes = (uint32_t) bytes.size();
    memset(cb.host, 0, 128 + bytes.size() + 64);
    // GAUDI_DCCM_SUBMIT=inline submits the program straight from the CB
    // instead of fetching it with CpDma; the config program needed the same
    // escape on this card, and the MME loader's CB never completes on the
    // fetched form.
    static const bool inline_submit = []{
        const char * v = getenv("GAUDI_DCCM_SUBMIT");
        return v != nullptr && v[0] != '\0' && strcmp(v, "inline") == 0;
    }();
    if (!gaudi_hlthunk_is_stub() && !inline_submit) {
        cb::builder w;
        w.cp_dma(cb.device_va + 128, (uint32_t) bytes.size(), cb::barrier::none);
        if (fence_after) {
            // a bare fence can never retire: PACKET_FENCE waits on CP_FENCE0_CNT and
            // only PACKET_WAIT increments it (the pairing gaudi-cb.h documents). Without
            // the wait this CB stalls forever and the load is reported as failed.
            w.wait(0, 1, 0, cb::barrier::none);
            w.fence(0, 1, 1, cb::barrier::none);
        }
        memcpy(cb.host, w.bytes().data(), w.bytes().size());
        memcpy((uint8_t *) cb.host + 128, bytes.data(), bytes.size());
        submit_bytes = (uint32_t) w.bytes().size();
    } else if (inline_submit && !gaudi_hlthunk_is_stub()) {
        cb::builder w;
        w.raw_bytes(bytes.data(), (uint32_t) bytes.size());
        if (fence_after) {
            w.wait(0, 1, 0, cb::barrier::none);
            w.fence(0, 1, 1, cb::barrier::none);
        }
        memcpy(cb.host, w.bytes().data(), w.bytes().size());
        submit_bytes = (uint32_t) w.bytes().size();
        memcpy(cb.host, bytes.data(), bytes.size());
    }
    const uint64_t seq    = s.submit(cb, submit_bytes, qid);
    uint32_t       status = 0xFFFF;
    const bool     ok     = seq != 0 && s.wait(seq, hlthunk_session::default_timeout_us(), &status);
    s.free_cb(cb);
    if (!ok && err != nullptr) {
        *err = "mme dccm load: program did not complete (status " + std::to_string(status) + ")";
    }
    return ok;
}

}  // namespace

// scal's LoadFWDccm, transcribed (scal/src/platform/gaudi2/scal_init_gaudi2.cpp
// :1705-1880 and :1679 genLowerCpFWLoad). Differences from
// scal_init_load_dccm_mme, each taken from that source:
//   * the copy program is serialized into a buffer and CpDma'd, never inlined
//     into the submitting CB;
//   * it is submitted from the UPPER CP on Gaudi2, so every cp index in the
//     program is 0 (scal: `cpIdx = upperCP ? 0 : 4`), not 4;
//   * the per-core program is one program: fence-count reset, base3, a
//     Wait(32,1,0)/Fence(0,1,1) pair, the CpDma, then a Fence with the message
//     barrier;
//   * genLowerCpFWLoad ends by writing cp_fence0_rdata[cp], which is what the
//     outer Fence retires against.
bool scal_init_load_dccm_scal(int fd, uint32_t core_id, uint32_t qid, const fw_image & img,
                              bool upper_cp, std::string * err) {
    const uint64_t dccm = scal_init_dccm_block(core_id);
    const uint32_t half = 0x8000;
    if (fd < 0 || dccm == 0 || img.dccm.empty() || qid == 0) {
        if (err != nullptr) {
            *err = "scal dccm: unsupported core, image or qid";
        }
        return false;
    }
    hlthunk_session & s = gaudi_session_for_fd(fd);
    if (!s.ok()) {
        if (err != nullptr) {
            *err = "scal dccm: no session for fd";
        }
        return false;
    }
    // scal uses TWO different indices here, not one:
    //   cp_fence0_cnt / cp_fence0_rdata -> [0] when submitted from the upper CP
    //     (scal_init_gaudi2.cpp:1798, genLowerCpFWLoad :1688);
    //   cp_msg_base3_addr -> [4] ALWAYS, hardcoded at :1801-1804
    //     ("config base3 of the lower CP"), whatever the submission form.
    // Applying one index to both is what made this program stall.
    const uint8_t fence_idx = upper_cp ? 0 : 4;
    const uint8_t base3_idx = 4;
    const uint32_t n_halves = img.dccm.size() > half ? 2 : 1;
    const uint64_t aux      = dccm + 0x8000;

    auto build_copy = [&](const uint8_t * src) {
        cb::builder b;
        // GAUDI_SCAL_DCCM_N copies only the first N dwords (default: the whole
        // half). It bisects a stall: a 1-dword copy that completes means the
        // program structure is right and the stall is execution length or LBW
        // throughput; if even 1 stalls, the structure is still wrong.
        uint32_t n = half / 4;
        if (const char * v = getenv("GAUDI_SCAL_DCCM_N"); v != nullptr && v[0] != '\0') {
            const unsigned long want = strtoul(v, nullptr, 0);
            if (want >= 1 && want <= n) {
                n = (uint32_t) want;
            }
        }
        for (uint32_t i = 0; i < n; i++) {
            uint32_t w = 0;
            memcpy(&w, src + 4 * i, 4);
            b.msg_short_raw(AUX_MSG_BASE_INDEX, (uint16_t) (4 * i), w, cb::barrier::none);
        }
        b.wreg32(qman_fence0_rdata(fence_idx), 1, cb::barrier::msg);  // scal: setMb = true
        return b.bytes();
    };
    const std::vector<uint8_t> copy0 = build_copy(img.dccm.data());
    const std::vector<uint8_t> copy1 =
        n_halves == 2 ? build_copy(img.dccm.data() + half) : std::vector<uint8_t>{};

    // the copy programs ride at a fixed offset in the same buffer (scal keeps
    // them in HBM; the CpDma form is the same either way)
    constexpr uint32_t kCopyOff = 4096;
    const uint32_t     total    = kCopyOff + (uint32_t) copy0.size() + (uint32_t) copy1.size();
    hlthunk_session::cb_buffer cb;
    if (!s.alloc_cb(cb, total)) {
        if (err != nullptr) {
            *err = "scal dccm: cb alloc";
        }
        return false;
    }
    memset(cb.host, 0, total);

    cb::builder w;
    w.wreg32(qman_fence0_cnt(fence_idx), 0, cb::barrier::none);  // CSMR protocol: reset before the wait
    // scal: `dccmAddress = localMode ? c_local_address : core->dccmDevAddress`.
    // A core driven by its own co-located QMAN is local, and base3 must then be
    // the local 64 KB aperture, not the DCCM block address.
    const uint64_t base3 = upper_cp ? QMAN_LOCAL_ADDRESS : dccm;
    w.wreg32(qman_msg_base3_lo(base3_idx), (uint32_t) (base3 & 0xFFFFFFFFull), cb::barrier::none);
    w.wreg32(qman_msg_base3_hi(base3_idx), (uint32_t) (base3 >> 32), cb::barrier::none);
    w.wait(32, 1, 0, cb::barrier::none);
    w.fence(0, 1, 1, cb::barrier::none);
    // GAUDI_SCAL_DCCM_STRUCT=1 stops here: fence reset + base3 + Wait/Fence only,
    // no CpDma and no trailing Fence. It separates the two readings of the stall
    // - if this retires, the fence pair on the upper CP is sound and the CpDma
    // path is at fault; if it stalls, the pair itself is.
    const bool struct_only = [] {
        const char * v = getenv("GAUDI_SCAL_DCCM_STRUCT");
        return v != nullptr && v[0] != '\0' && strcmp(v, "0") != 0;
    }();
    if (!struct_only) {
    w.cp_dma(cb.device_va + kCopyOff, (uint32_t) copy0.size(), cb::barrier::none, /*upper_cp=*/false);
    w.fence(0, 1, 1, cb::barrier::msg);  // scal: Fence(0,1,1,mb=true)
    if (n_halves == 2) {
        w.msg_long(aux + qman_arc_aux::MME_ARC_UPPER_DCCM_EN, 1, cb::barrier::none);
        w.wait(32, 1, 0, cb::barrier::none);
        w.fence(0, 1, 1, cb::barrier::none);
        w.cp_dma(cb.device_va + kCopyOff + copy0.size(), (uint32_t) copy1.size(), cb::barrier::none,
                 /*upper_cp=*/false);
        w.fence(0, 1, 1, cb::barrier::msg);
        w.msg_long(aux + qman_arc_aux::MME_ARC_UPPER_DCCM_EN, 0, cb::barrier::none);
    }
    }
    const uint32_t outer = (uint32_t) w.bytes().size();
    if (outer + 64 > kCopyOff) {
        if (err != nullptr) {
            *err = "scal dccm: outer program overruns the copy offset";
        }
        s.free_cb(cb);
        return false;
    }
    memcpy(cb.host, w.bytes().data(), outer);
    memcpy((uint8_t *) cb.host + kCopyOff, copy0.data(), copy0.size());
    if (n_halves == 2) {
        memcpy((uint8_t *) cb.host + kCopyOff + copy0.size(), copy1.data(), copy1.size());
    }
    const uint64_t seq    = s.submit(cb, outer, qid);
    uint32_t       status = 0xFFFF;
    const bool     ok     = seq != 0 && s.wait(seq, hlthunk_session::default_timeout_us(), &status);
    s.free_cb(cb);
    if (!ok && err != nullptr) {
        *err = "scal dccm: program did not complete (status " + std::to_string(status) + ")";
    }
    if (ok) {
        GGML_LOG_DEBUG("ggml-gaudi: scal dccm: core %u (%u halves, cp %u, qid %u) loaded, outer %u B\n",
                       core_id, n_halves, fence_idx, qid, outer);
        // "the program retired" only proves the QMAN executed it: the fence is
        // raised by the copy program's final WReg32, so the MsgShort writes could
        // all be dropped and the program would still complete. Verify the bytes
        // actually landed before letting the core RUN on them.
        std::vector<uint8_t> rb(img.dccm.size());
        std::string          rerr;
        if (scal_init_read_dccm(fd, core_id, 0, rb.data(), (uint32_t) rb.size(), &rerr)) {
            const size_t n = std::min(img.dccm.size(), rb.size());
            size_t       first_bad = n;
            for (size_t i = 0; i < n; i++) {
                if (rb[i] != img.dccm[i]) {
                    first_bad = i;
                    break;
                }
            }
            if (first_bad != n) {
                GGML_LOG_ERROR("ggml-gaudi: scal dccm: core %u readback MISMATCH at byte %zu "
                               "(read 0x%02x, image 0x%02x) — the copy program retired without "
                               "writing\n",
                               core_id, first_bad, rb[first_bad], img.dccm[first_bad]);
            } else {
                GGML_LOG_DEBUG("ggml-gaudi: scal dccm: core %u readback verified (%zu B)\n", core_id, n);
            }
        } else {
            GGML_LOG_DEBUG("ggml-gaudi: scal dccm: core %u readback unavailable: %s\n", core_id,
                           rerr.c_str());
        }
    }
    return ok;
}

bool scal_init_load_dccm_mme(int fd, uint32_t core_id, uint32_t qid, const fw_image & img,
                             std::string * err) {
    const uint64_t dccm = scal_init_dccm_block(core_id);
    const uint32_t half = 0x8000;  // the MME DCCM window
    if (fd < 0 || dccm == 0 || img.dccm.empty() || img.dccm.size() > 2 * half || qid == 0) {
        if (err != nullptr) {
            *err = "mme dccm load: unsupported core, image or qid";
        }
        return false;
    }
    hlthunk_session & s = gaudi_session_for_fd(fd);
    if (!s.ok()) {
        if (err != nullptr) {
            *err = "mme dccm load: no session for fd";
        }
        return false;
    }

    // the AUX block sits 0x8000 above the DCCM for the MME QMAN ARCs
    const uint64_t aux = dccm + 0x8000;

    auto copy_half = [&](uint32_t offset) -> bool {
        cb::builder b;
        // scal's LoadFWDccm: a *local* core (the MME slaves are co-located with
        // their QMAN) points cp_msg_base3 at the local 64 KB aperture, not at
        // the DCCM device address — the DCCM window sits at local+0 and AUX at
        // local+0x8000
        b.wreg32(qman_msg_base3_lo(4), (uint32_t) (QMAN_LOCAL_ADDRESS & 0xFFFFFFFFull), cb::barrier::none);
        b.wreg32(qman_msg_base3_hi(4), (uint32_t) (QMAN_LOCAL_ADDRESS >> 32), cb::barrier::none);
        const uint32_t n_dwords =
            std::min<uint32_t>(half, (uint32_t) (img.dccm.size() - std::min<size_t>(offset, img.dccm.size()))) /
            4;
        const uint8_t * src = img.dccm.data() + std::min<size_t>(offset, img.dccm.size());
        for (uint32_t i = 0; i < n_dwords; i++) {
            uint32_t w = 0;
            memcpy(&w, src + 4 * i, 4);
            b.msg_short_raw(AUX_MSG_BASE_INDEX, (uint16_t) (4 * i), w, cb::barrier::none);
        }
        // scal's payload increments the fence counter at its end so the CB's
        // trailing Fence(0,1,1) has something to retire against
        b.wreg32(qman_fence0_rdata(4), 1, cb::barrier::none);
        return submit_qman_program(s, b.bytes(), qid, /*fence_after*/ true, err);
    };
    auto switch_half = [&](uint32_t upper) -> bool {
        cb::builder b;
        b.msg_long(aux + qman_arc_aux::MME_ARC_UPPER_DCCM_EN, upper, cb::barrier::none);
        return submit_qman_program(s, b.bytes(), qid, /*fence_after*/ false, err);
    };

    if (!copy_half(0)) {
        return false;
    }
    if (img.dccm.size() > half) {
        if (!switch_half(1)) return false;
        if (!copy_half(half)) return false;
        if (!switch_half(0)) return false;
    }
    GGML_LOG_DEBUG("ggml-gaudi: mme dccm: core %u (%zu B, %s) loaded via qid %u\n", core_id,
                   img.dccm.size(), img.dccm.size() > half ? "two halves" : "one half", qid);
    return true;
}

// The same MME-slave load with plain host writes: the AUX window maps at
// DCCM+0xF000 (notes §22), so the half-select bit is a mapped write instead of
// a QMAN MsgLong — the QMAN form stalls on this KMD, which kept the MME slaves
// out of every RUN. scal's order is low half -> select 1 -> high half ->
// select 0; verify by reading each half back through the same window.
bool scal_init_load_dccm_mme_direct(int fd, uint32_t core_id, const fw_image & img, bool verify,
                                    std::string * err) {
    const uint64_t dccm = scal_init_dccm_block(core_id);
    uint64_t       aux  = 0;
    switch (core_id) {
        case 4: aux = 0x1000007FFC2CF000ull; break;  // DCORE1 MME-slave AUX
        case 5: aux = 0x1000007FFC6CF000ull; break;  // DCORE3 MME-slave AUX
        default: break;
    }
    constexpr uint32_t half = 32768;
    if (fd < 0 || dccm == 0 || aux == 0 || img.dccm.size() != 2 * half) {
        if (err != nullptr) {
            *err = "mme dccm (direct): unsupported core or image size";
        }
        return false;
    }
    auto map_block = [&](uint64_t block, uint8_t ** out) -> bool {
        uint32_t size   = 0;
        uint64_t handle = 0;
        if (hlthunk_get_hw_block(fd, block, &size, &handle) != 0 || handle == 0 || size == 0) {
            if (err != nullptr) {
                *err = "mme dccm (direct): block map failed";
            }
            return false;
        }
        void * p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) handle);
        if (p == MAP_FAILED) {
            if (err != nullptr) {
                *err = "mme dccm (direct): mmap failed";
            }
            return false;
        }
        *out = static_cast<uint8_t *>(p);
        return true;
    };
    uint8_t * dccm_p = nullptr;
    uint8_t * aux_p  = nullptr;
    uint32_t  size   = 0;
    uint64_t  handle = 0;
    if (!map_block(dccm, &dccm_p) || !map_block(aux, &aux_p)) {
        return false;  // mappings are process-lifetime; leaking them is harmless here
    }
    (void) size;
    (void) handle;
    auto * sel = reinterpret_cast<uint32_t *>(aux_p + qman_arc_aux::MME_ARC_UPPER_DCCM_EN);

    const uint8_t * halves[2] = { img.dccm.data(), img.dccm.data() + half };
    bool            ok        = true;
    for (uint32_t h = 0; h < 2 && ok; h++) {
        *sel = h;  // 0 = low half in the 32 KB window, 1 = high half
        // Dword stores, not a bulk memcpy: the same defect the generic loader
        // hit (ba452bfd2) — a 32 KB memcpy into this BAR window lands only its
        // first ~8 KB, while the same bytes written as dword stores read back
        // byte-exact through the very same mapping. Keep the tail byte-safe.
        {
            const size_t n_dw = half / 4;
            volatile uint32_t * dst = reinterpret_cast<volatile uint32_t *>(dccm_p);
            const uint8_t * src = halves[h];
            for (size_t i = 0; i < n_dw; i++) {
                uint32_t w = 0;
                memcpy(&w, src + 4 * i, 4);
                dst[i] = w;
            }
            for (size_t i = 4 * n_dw; i < half; i++) {
                dccm_p[i] = src[i];
            }
        }
        if (verify && memcmp(dccm_p, halves[h], half) != 0) {
            ok = false;
        }
    }
    *sel = 0;
    if (!ok && err != nullptr) {
        *err = "mme dccm (direct): readback mismatch";
    }
    if (ok) {
        GGML_LOG_DEBUG("ggml-gaudi: mme dccm: core %u (65536 B, host-written) loaded\n", core_id);
    }
    return ok;  // the mappings stay (they are part of the context scal maps)
}

bool scal_init_host_aperture_for(int fd, uint64_t * aperture, std::string * err) {
    static uint8_t  buf[4096] __attribute__((aligned(4096)));
    static uint64_t cached;
    if (aperture == nullptr) {
        return false;
    }
    if (cached == 0) {
        const uint64_t va = hlthunk_host_memory_map(fd, buf, 0, sizeof(buf));
        if (va == 0) {
            if (err != nullptr) {
                *err = "host aperture: host_memory_map failed";
            }
            return false;
        }
        cached = scal_init_host_aperture(va);  // stays mapped for the process
    }
    *aperture = cached;
    return true;
}

bool scal_init_alloc_hbm_pool(int fd, hbm_pool & pool, std::string * err) {
    const uint32_t size = HBM_POOL_SLOTS * HBM_SLOT_BYTES;  // 8 * 256 KB = 2 MB

    if (fd < 0) {
        if (err != nullptr) {
            *err = "hbm pool: bad fd";
        }
        return false;
    }

    const uint64_t handle =
        hlthunk_device_memory_alloc(fd, size, /*page_size*/ 0x200000, /*contiguous*/ true, /*shared*/ false);
    if (handle == 0) {
        if (err != nullptr) {
            *err = "hbm pool: device_memory_alloc failed";
        }
        return false;
    }

    // The hint must be ARC-encodable (region base in the low 32 bits) AND
    // DRAM-page aligned; scal searches for such an offset 4 GB at a time
    // because DRAM pages are large while only the low word must stay put.
    hlthunk_hw_ip_info hw_ip{};
    uint64_t           page = 0x200000;
    if (hlthunk_get_hw_ip_info(fd, &hw_ip) == 0 && hw_ip.device_mem_alloc_default_page_size != 0) {
        page = hw_ip.device_mem_alloc_default_page_size;
    }
    uint64_t offset = (uint64_t) HBM_REGION_INDEX << 28;
    while (((ARC_HBM_WINDOW + offset) & 0xFFFFFFFFFFFFull) % page != 0) {
        offset += 0x100000000ull;
    }
    const uint64_t hint = ARC_HBM_WINDOW + offset;

    uint64_t va = hlthunk_device_memory_map(fd, handle, hint);
    // the CI stub has no ARC address space (device VAs ARE host pointers), so
    // it cannot honour the hint — the pool is still usable because the stub's
    // copies are identity maps; a real driver must honour it exactly
    if (va != hint && gaudi_hlthunk_is_stub() && va != 0) {
        GGML_LOG_DEBUG("ggml-gaudi: hbm pool: stub ignores the ARC hint (0x%llx), using 0x%llx\n",
                       (unsigned long long) hint, (unsigned long long) va);
        pool.handle    = handle;
        pool.device_va = va;
        pool.core_addr = (uint32_t) (va & 0xFFFFFFFFull);
        pool.size      = size;
        return true;
    }
    if (va != hint) {
        if (va != 0) {
            hlthunk_memory_unmap(fd, va);
        }
        hlthunk_device_memory_free(fd, handle);
        if (err != nullptr) {
            char buf[220];
            snprintf(buf, sizeof(buf),
                     "hbm pool: driver ignored the hint (page 0x%llx, hint 0x%llx, got 0x%llx) — the VA is not "
                     "ARC-encodable",
                     (unsigned long long) page, (unsigned long long) hint, (unsigned long long) va);
            *err = buf;
        }
        return false;
    }

    pool.handle    = handle;
    pool.device_va = va;
    pool.core_addr = (uint32_t) (va & 0xFFFFFFFFull);
    pool.size      = size;
    return true;
}

void scal_init_release_hbm(int fd, hbm_pool & pool) {
    if (pool.device_va != 0) {
        hlthunk_memory_unmap(fd, pool.device_va);
        pool.device_va = 0;
    }
    if (pool.handle != 0) {
        hlthunk_device_memory_free(fd, pool.handle);
        pool.handle = 0;
    }
}

bool scal_init_write_hbm(int fd, const hbm_pool & pool, uint32_t core_id, const fw_image & img,
                         std::string * err) {
    if (fd < 0 || pool.device_va == 0 || core_id >= HBM_POOL_SLOTS || img.hbm.empty()) {
        if (err != nullptr) {
            *err = "hbm write: bad arguments";
        }
        return false;
    }
    if (img.hbm.size() > HBM_SLOT_BYTES) {
        if (err != nullptr) {
            *err = "hbm write: image exceeds one 256 KB slot";
        }
        return false;
    }
    const uint64_t slot_va = pool.device_va + (uint64_t) core_id * HBM_SLOT_BYTES;

    if (gaudi_hlthunk_is_stub()) {
        memcpy(reinterpret_cast<void *>(uintptr_t(slot_va)), img.hbm.data(), img.hbm.size());
        return true;
    }

    // h244: map a page-aligned staging copy, not the image vector. A
    // std::vector block is only 16-byte aligned, and the 256 KB
    // eng_mme_cmpt.bin HBM section is the first source large enough for
    // hlthunk_host_memory_map to reject it ("host map of the source failed"
    // on core 31); smaller TPC images have always worked.
    constexpr size_t kPage = 4096;
    const size_t     padded = (img.hbm.size() + kPage - 1) & ~(kPage - 1);
    void *           aligned = nullptr;
    if (posix_memalign(&aligned, kPage, padded) != 0 || aligned == nullptr) {
        if (err != nullptr) {
            *err = "hbm write: aligned staging alloc failed";
        }
        return false;
    }
    memcpy(aligned, img.hbm.data(), img.hbm.size());
    const uint64_t src_va = hlthunk_host_memory_map(fd, aligned, 0, padded);
    if (src_va == 0) {
        free(aligned);
        if (err != nullptr) {
            *err = "hbm write: host map of the source failed";
        }
        return false;
    }
    hlthunk_session & s = gaudi_session_for_fd(fd);
    cb::builder      b;
    b.lin_dma(src_va, slot_va, (uint32_t) img.hbm.size(), cb::barrier::none);

    bool ok = false;
    hlthunk_session::cb_buffer cb;
    if (s.alloc_cb(cb, b.bytes().size())) {
        memcpy(cb.host, b.bytes().data(), b.bytes().size());
        const uint64_t seq = s.submit(cb, (uint32_t) b.bytes().size(), s.copy_qid());
        ok                 = seq != 0 && s.wait(seq, hlthunk_session::default_timeout_us());
        s.free_cb(cb);
    }
    hlthunk_memory_unmap(fd, src_va);
    free(aligned);
    if (!ok && err != nullptr) {
        *err = "hbm write: LIN_DMA failed";
    }
    return ok;
}

bool scal_init_read_back(int fd, void * dst, uint64_t device_va, uint32_t size, std::string * err) {
    if (fd < 0 || dst == nullptr || device_va == 0 || size == 0) {
        if (err != nullptr) {
            *err = "read back: bad arguments";
        }
        return false;
    }    if (gaudi_hlthunk_is_stub()) {
        memcpy(dst, reinterpret_cast<const void *>(uintptr_t(device_va)), size);
        return true;
    }

    const uint64_t dst_va = hlthunk_host_memory_map(fd, dst, 0, size);
    if (dst_va == 0) {
        if (err != nullptr) {
            *err = "read back: host map failed";
        }
        return false;
    }
    hlthunk_session & s = gaudi_session_for_fd(fd);
    cb::builder      b;
    b.lin_dma(device_va, dst_va, size, cb::barrier::none);

    bool ok = false;
    hlthunk_session::cb_buffer cb;
    if (s.alloc_cb(cb, b.bytes().size())) {
        memcpy(cb.host, b.bytes().data(), b.bytes().size());
        const uint64_t seq = s.submit(cb, (uint32_t) b.bytes().size(), s.copy_qid());
        ok                 = seq != 0 && s.wait(seq, hlthunk_session::default_timeout_us());
        s.free_cb(cb);
    }
    hlthunk_memory_unmap(fd, dst_va);
    if (!ok && err != nullptr) {
        *err = "read back: LIN_DMA failed";
    }
    return ok;
}

// ---------------------------------------------------------------------------
// loadTPCNopKernel — the synthesized DRAM blob (see the header)
//
// DISPOSITION (h742): SUPERSEDED, kept only for its two test-side callers.
// This reproduces the vendor's DISABLED `HARD_CODED_NOP_KERNEL` variant:
// scal/src/platform/gaudi2/scal_init_gaudi2.cpp:32 has that define commented
// out (`//#define HARD_CODED_NOP_KERNEL`), and the production branch instead
// copies the 224-B `tpc_nop_kernel[]` blob (gaudi2_nop.cpp:5-21, 14 x 16 B).
// h727 inlined those exact production bytes in the rung as `k_nop7` at
// tests/gaudi-bringup.cpp:24348 (the comment block; the array is :24353),
// staged at NOP_OFF and registered as recipe base[7].
//
// No shipped path consumes this synth: `engine_cfg_params::nop_kernel`
// defaults to 0, and the only non-test fill caller
// (tests/gaudi-bringup.cpp:12831) never sets it. The two callers are:
//   - tests/gaudi-bringup.cpp:14396  the [FWB-NOP] arm, gated on GAUDI_FW_NOP;
//     `[FWB-NOP PASS]` has never printed a card log (h742 — not measured).
//   - tests/test-gaudi-scal-sync.cpp:429  a unit test of these 288 B.
// Do NOT add a consumer: anything the FW executes must use the 224-B blob.
// ---------------------------------------------------------------------------

void scal_init_build_nop_kernel(uint8_t * dst) {
    // scal's HARD_CODED_NOP_KERNEL path (disabled upstream, see above):
    // tpc_assembler output for NOP and HALT (32 bytes each), assembled as
    // 4x NOP, HALT, 4x NOP
    static const uint8_t k_nop[32] = { 0x3f, 0x00, 0x00, 0x00, 0x00, 0xf8, 0x01, 0x00,
                                       0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x0f,
                                       0x00, 0xf0, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
                                       0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 };
    static const uint8_t k_halt[32] = { 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
                                        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x0f,
                                        0x00, 0xf0, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
                                        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 };
    memset(dst, 0, TPC_NOP_KERNEL_BYTES);
    for (uint32_t i = 0; i < 4; i++) {
        memcpy(dst + 32 * i, k_nop, sizeof(k_nop));
    }
    memcpy(dst + 32 * 4, k_halt, sizeof(k_halt));
    for (uint32_t i = 4; i < 8; i++) {
        memcpy(dst + 32 + 32 * i, k_nop, sizeof(k_nop));  // after the HALT
    }
}

// ---------------------------------------------------------------------------
// M3b — per-core config program
// ---------------------------------------------------------------------------

uint64_t scal_init_aux_addr(const core_config & c) {
    // The AUX block sits 0x8000 below the scheduler's DCCM (mmARC_FARM_ARC0_
    // AUX_BASE - mmARC_FARM_ARC0_DCCM0_BASE = -0x8000) and 0x8000 above the
    // local 64 KB QMAN window for a co-located QMAN.
    // GAUDI_SCAL_AUX=phys selects the physical AUX block (dcore0/tpc0 ->
    // 0x1000007FFC008000) instead of the local-aperture form; the aperture one
    // stalls the QMAN on this KMD (card-observed), so both are probeable.
    static const bool aux_phys = [] {
        const char * v = getenv("GAUDI_SCAL_AUX");
        return v != nullptr && strcmp(v, "phys") == 0;
    }();
    if (c.local) {
        return aux_phys ? (c.dccm_block + 0x8000) : (QMAN_LOCAL_ADDRESS + 0x8000);
    }
    return c.dccm_block - 0x8000;
}

uint32_t scal_init_fence_sp_value(const core_config & c) {
    // SP0 tells the FW where to publish its completion fence: the submitting
    // QMAN's cp_fence0_rdata[4], rebased into the 27-bit local aperture and
    // stamped with the LBU memory-extension index (scal: lower_27_bits(fenceAddr)
    // | (MemoryExtensionRange::LBU * 256MB) = 0xF4A0A2A0 for dcore0/tpc0)
    const uint64_t fence = c.qman_dccm + qman_fence0_rdata(4);
    return (uint32_t) (fence & AUX_SP0_LOCAL_MASK) | AUX_SP0_LBU_BASE;
}

// scal's packet sequence, byte-for-byte: the program scal submits for a TPC
// engine is 376 B and this is the same 376 B (h3-oracle-notes.md §16 has
// the decoded dump). Notably scal sets NO barrier bits anywhere in it — an
// eng_barrier on the base3 writes was our own invention and is what made the
// packet after it wait for an ack a halted ARC never sends.
bringup_program scal_init_build_config_program(const core_config & c) {
    cb::builder b;
    const uint32_t cp = 4;  // lower CP index (upperCP=false)

    // aux write: msg_short through cp_msg_base3 (the reference path), or a
    // plain msg_long to the full 64-bit aux address (bisect alternative)
    const uint64_t aux_base = scal_init_aux_addr(c);
    auto aux_write = [&](uint32_t reg_off, uint32_t value) {
        if ((c.stages & CFG_STAGE_MSG_LONG) != 0) {
            b.msg_long(aux_base + reg_off, value, cb::barrier::none);
        } else {
            b.msg_short_raw(AUX_MSG_BASE_INDEX, (uint16_t) reg_off, value, cb::barrier::none);
        }
    };
    // one memory-extension entry: msb, lsb (32-bit address / 256MB range), and
    // for HBM1-3 the slot offset
    auto ext_write = [&](uint32_t lsb_reg, uint32_t msb_reg, uint64_t addr, int offset_reg = -1,
                         uint32_t offset = 0) {
        aux_write(msb_reg, (uint32_t) (addr >> 32));
        aux_write(lsb_reg, (uint32_t) ((addr & 0xFFFFFFFFull) >> 28));
        if (offset_reg >= 0) {
            aux_write((uint32_t) offset_reg, offset);
        }
    };

    // (0) seed each CP's message base pointer: the core's DCCM (local CP gets
    // the 64 KB local window; scal: cp == c_cps_nr-1 -> c_local_address)
    if ((c.stages & CFG_STAGE_BASE2) != 0) for (uint32_t i = 0; i < 5; i++) {
        const uint64_t addr = (c.local && i == cp) ? QMAN_LOCAL_ADDRESS : c.dccm_block;
        b.wreg32(qman_msg_base2_lo(i), (uint32_t) (addr & 0xFFFFFFFFull), cb::barrier::none);
        b.wreg32(qman_msg_base2_hi(i), (uint32_t) (addr >> 32), cb::barrier::none);
    }

    // (1) point cp_msg_base3 at the core's AUX block, so every msg_short below
    // with base index 3 lands on an aux register
    const uint64_t aux = scal_init_aux_addr(c);
    if ((c.stages & CFG_STAGE_BASE3) != 0) {
        b.wreg32(qman_msg_base3_lo(cp), (uint32_t) (aux & 0xFFFFFFFFull), cb::barrier::none);
        b.wreg32(qman_msg_base3_hi(cp), (uint32_t) (aux >> 32), cb::barrier::none);
    }
    if ((c.stages & CFG_STAGE_FLUSH) != 0) {
        // zero the fence counter, bump it from a 32-cycle wait, then retire a
        // fence against it. The Wait is load-bearing: a Fence(0,1,1) with no
        // increment behind it never retires and stalls the queue.
        b.wreg32(qman_fence0_cnt(cp), 0, cb::barrier::none);
        b.wait(32, 1, 0, cb::barrier::none);
        b.fence(0, 1, 1, cb::barrier::none);
    }
    if ((c.stages & (CFG_STAGE_ARC_NUM | CFG_STAGE_HBM0 | CFG_STAGE_SP | CFG_STAGE_REGIONS)) == 0) {
        return wrap_program(b);
    }

    // (2) HBM0 region: msb = high 32 bits of the pool VA, lsb = low 32 / 256MB,
    // offset = the image slot inside the pool
    if ((c.stages & CFG_STAGE_HBM0) != 0) {
        // scal writes m_coresBinaryDeviceAddress (a 0x1001... reserved-va) here;
        // the reserved range is an ARC-on-HBM alias whose low word equals the HBM
        // physical offset (pool.core_addr is that low word). GAUDI_SCAL_HBM0_BASE
        // overrides the base to probe whether this build's ARC fetch path wants
        // the physical form (0x50000000) rather than the reserved-va form.
        uint64_t hbm0_base = c.hbm_base_va;
        if (const char * v = getenv("GAUDI_SCAL_HBM0_BASE"); v != nullptr && v[0] != '\0') {
            hbm0_base = strtoull(v, nullptr, 0);
        }
        aux_write(AUX_REG_HBM0_MSB, (uint32_t) (hbm0_base >> 32));
        aux_write(AUX_REG_HBM0_LSB, (uint32_t) ((hbm0_base & 0xFFFFFFFFull) >> 28));
        aux_write(AUX_REG_HBM0_OFFSET, c.hbm_offset);
    }

    // (3) the remaining memory extensions, in scal's MemoryExtensionRange order
    // (SRAM, GP0, HBM1, HBM2, HBM3, PCI, GP1..GP5). Every pool without its own
    // base is pointed at the cores-binary pool; PCI at the host aperture.
    if ((c.stages & CFG_STAGE_REGIONS) != 0) {
        const uint64_t ext = c.ext_base_va != 0 ? c.ext_base_va : c.hbm_base_va;
        ext_write(AUX_REG_SRAM_LSB, AUX_REG_SRAM_MSB, ext);
        ext_write(AUX_REG_GP_LSB(0), AUX_REG_GP_MSB(0), ext);
        ext_write(AUX_REG_HBM1_LSB, AUX_REG_HBM1_MSB, ext, (int) AUX_REG_HBM1_OFFSET, 0);
        ext_write(AUX_REG_HBM2_LSB, AUX_REG_HBM2_MSB, ext, (int) AUX_REG_HBM2_OFFSET, 0);
        ext_write(AUX_REG_HBM3_LSB, AUX_REG_HBM3_MSB, ext, (int) AUX_REG_HBM3_OFFSET, 0);
        ext_write(AUX_REG_PCIE_LSB, AUX_REG_PCIE_MSB, c.pci_region_va);
        for (uint32_t i = 1; i <= 5; i++) {
            ext_write(AUX_REG_GP_LSB(i), AUX_REG_GP_MSB(i), ext);
        }
    }

    // (4) identity
    if ((c.stages & CFG_STAGE_ARC_NUM) != 0) {
        aux_write(AUX_REG_ARC_NUM, c.core_id);
    }

    // (5) scratchpads: SP0 = completion fence, SP1/SP2 = config address + size
    if ((c.stages & CFG_STAGE_SP) != 0) {
        aux_write(AUX_REG_SCRATCHPAD + 0, scal_init_fence_sp_value(c));
        aux_write(AUX_REG_SCRATCHPAD + 4, c.config_addr);
        aux_write(AUX_REG_SCRATCHPAD + 8, c.config_size);
        // SP3 is SCHED_SOB_LBU_VALUE: what the ARC writes to the address in SP0
        // when run-init completes (hl-thunk-open gaudi2_arc_host_packets.h:31,
        // hlthunk_tests_gaudi2.c:2630 -> SOB_OBJ_INC_MASK | 1 = 0x80000001).
        // We never wrote it, so SP3 stayed 0 and the ARC had nothing to write -
        // which is why every post-RUN fence never retired.
        // GAUDI_SCAL_SP3=<value> probes it; 0x80000001 is the vendor's value.
        if (const char * v = getenv("GAUDI_SCAL_SP3"); v != nullptr && v[0] != '\0') {
            const unsigned long sp3 = strtoul(v, nullptr, 0);
            aux_write(AUX_REG_SCRATCHPAD + 12, (uint32_t) sp3);
        }
    }

    return wrap_program(b);
}

void scal_init_fill_engine_config(fwcfg::engine_config & cfg, const engine_cfg_params & p) {
    memset(&cfg, 0, sizeof(cfg));
    cfg.version                                  = fwcfg::ARC_FW_INIT_CONFIG_VER;
    cfg.psoc_arc_intr_addr                       = p.psoc_intr_addr;
    cfg.engine_count_in_asic[fwcfg::VIRTUAL_SOB_INDEX_TPC] = p.asic_engines;
    cfg.engine_index                             = p.engine_index;
    cfg.num_engines_in_group                     = p.group_size;
    cfg.dccm_queue_count                         = 1;
    cfg.eng_resp_config[0].sob_start_id          = p.sob_first;
    cfg.mon_start_id                             = p.mon_first;
    // 4 monitors for the sync scheme, then the back-to-back monitor, then the
    // 4 debug monitors (SCHED_CMPT_ENG_* in the FW header)
    cfg.b2b_mon_id           = p.mon_first + fwcfg::SCHED_CMPT_ENG_SYNC_SCHEME_MON_COUNT;
    cfg.soset_dbg_mon_start_id = cfg.b2b_mon_id + fwcfg::SCHED_CMPT_ENG_B2B_MON_COUNT;
    cfg.soset_pool_start_sob_id = p.sob_first + 2;  // after the engine's response pair
    cfg.tpc_nop_kernel_addr_lo  = (uint32_t) (p.nop_kernel & 0xFFFFFFFFull);
    cfg.tpc_nop_kernel_addr_hi  = (uint32_t) (p.nop_kernel >> 32);
    // sfg_*, nic_edma_*, synapse (legacy sync scheme) stay zero
}

// scal's own engine config for dcore0/tpc0 (arc 6, SP1 0x52000000), verbatim
// from the CB oracle capture of 2026-10-26. Field offsets differ from our
// 176-byte vendored struct (version 0x0, soset_pool_start 0x4, mon_start 0x8,
// dbg_mon 0xc, b2b_mon 0x10, dccm_queue_count 0x20, eng_resp_config[] 0x24,
// engine_count_in_asic[5] 0x38, engine_index 0x4c, num_engines_in_group 0x50,
// cmpt_csg_sob_base/count 0x54/0x58, psoc_arc_intr_addr 0x68,
// synapse_params[16] 0x6c — [0] = sync_scheme_mode = 1, the G2 scheme).
static const uint32_t k_engine_config_ref_tpc[63] = {
    0x0000001a, 0x00006800, 0x00001828, 0x00001968, 0x00001928, 0x00001e2c, 0xfffff800,
    0x1000ffff, 0x00000001, 0x00004002, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000018, 0x00000002, 0x00000005, 0x00000002, 0x00000000, 0x00000000, 0x00000018,
    0x00006400, 0x00001ff8, 0x00000180, 0x00004040, 0x00000023, 0xfcc4b13c, 0x00000001,
    0x00010001, 0x00010001, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00007000, 0x00007001, 0x00007002, 0x00007003,
    0x00007004, 0x00007005, 0x00007006, 0x00007007, 0x00007008, 0x00007009, 0x0000700a,
    0x0000700b, 0x0000700c, 0x0000700d, 0x0000700e, 0x00000000, 0x00000000, 0x00000000,
};

// Same capture, DCORE0_PDMA0 (arc 41, SP1 0x52002200) — a non-compute engine.
// Differences from the TPC blob are exactly the per-core fields: no mon ids
// (mon_start_id = illegal for non-compute), dccm_queue_count 2, engine_index 0,
// num_engines_in_group 1, the cmpt-csg fields zero.
static const uint32_t k_engine_config_ref_pdma[63] = {
    0x0000001a, 0x00000000, 0xffffffff, 0x00000000, 0x00000000, 0x00000000, 0xfffff800,
    0x1000ffff, 0x00000002, 0x00004006, 0x00004012, 0x00000000, 0x00000000, 0x00000000,
    0x00000018, 0x00000002, 0x00000005, 0x00000002, 0x00000000, 0x00000000, 0x00000001,
    0x00006400, 0x00001ff8, 0x00000180, 0x00000000, 0x00000000, 0xfcc4b13c, 0x00000001,
    0x00010001, 0x00010001, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00007000, 0x00007001, 0x00007002, 0x00007003,
    0x00007004, 0x00007005, 0x00007006, 0x00007007, 0x00007008, 0x00007009, 0x0000700a,
    0x0000700b, 0x0000700c, 0x0000700d, 0x0000700e, 0x00000000, 0x00000000, 0x00000000,
};

bool scal_init_fill_engine_config_ref(uint8_t * dst, uint32_t size, uint32_t core_id) {
    // PDMA0/1 are the only non-compute blobs captured so far
    const uint32_t * src = (core_id == 41 || core_id == 42) ? k_engine_config_ref_pdma
                                                           : k_engine_config_ref_tpc;
    if (dst == nullptr || size < sizeof(k_engine_config_ref_tpc)) {
        return false;
    }
    memset(dst, 0, size);
    memcpy(dst, src, sizeof(k_engine_config_ref_tpc));
    return true;
}

}  // namespace ggml::gaudi
