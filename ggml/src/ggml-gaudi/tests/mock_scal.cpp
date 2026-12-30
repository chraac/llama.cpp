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

// mock_scal.cpp — h1479 L2: a minimal mock libscal.so for the host-side SRAM
// code-pool test (test-gaudi-sram-code-pool.cpp). It exports only the scal
// symbols scal_iface::load() resolves and scal_operands::open() requires, plus
// two test controls:
//   mock_scal_set_sram_size(bytes)   the size scal_get_sram_size() reports
//   mock_scal_sram_query_count()     how many times scal_get_sram_size() ran
// The ABI structs mirror gaudi-scal-iface.h field for field (scal.h layout).

#include <cstdint>
#include <cstring>
#include <cstdlib>

namespace {

struct mock_state {
    uint32_t sram_size    = 0x2FFF800u;  // 48 MiB - scal's 2 KiB nop slot
    uint32_t sram_queries = 0;

    uint32_t last_pool = 0;  // 1 = global_hbm, 2 = hbm_shared (last allocation)
    uint32_t next_core = 0x52000000u;

    struct entry {
        void *   buf  = nullptr;
        uint32_t core = 0;
        uint32_t pool = 0;
    };
    entry entries[64] = {};
};

mock_state & state() {
    static mock_state s;
    return s;
}

struct mock_handle {
    int tag;
};
mock_handle g_scal{ 0 };
mock_handle g_hbm{ 1 };
mock_handle g_shared{ 2 };

}  // namespace

extern "C" {

__attribute__((visibility("default"))) void mock_scal_set_sram_size(uint32_t bytes) {
    state().sram_size = bytes;
}

__attribute__((visibility("default"))) uint32_t mock_scal_sram_query_count() {
    return state().sram_queries;
}

// 1 = global_hbm, 2 = hbm_shared: the pool of the last allocation.
__attribute__((visibility("default"))) uint32_t mock_scal_last_pool() {
    return state().last_pool;
}

__attribute__((visibility("default"))) int scal_init(int fd, const char * cfg, void ** scal, void * fw_cfg) {
    (void) fd;
    (void) cfg;
    (void) fw_cfg;
    if (scal == nullptr) {
        return -1;
    }
    *scal = &g_scal;
    return 0;
}

__attribute__((visibility("default"))) int scal_get_pool_handle_by_name(const void * scal, const char * name,
                                                                        void ** pool) {
    (void) scal;
    if (pool == nullptr || name == nullptr) {
        return -1;
    }
    if (std::strcmp(name, "global_hbm") == 0) {
        *pool = &g_hbm;
        return 0;
    }
    if (std::strcmp(name, "hbm_shared") == 0) {
        *pool = &g_shared;
        return 0;
    }
    *pool = nullptr;
    return -1;
}

__attribute__((visibility("default"))) int scal_allocate_aligned_buffer(const void * pool, uint64_t size,
                                                                        uint64_t alignment, void ** buff) {
    if (pool == nullptr || buff == nullptr) {
        return -1;
    }
    const size_t align = alignment < 16 ? 16 : (size_t) alignment;
    void *       p     = nullptr;
    if (posix_memalign(&p, align, size == 0 ? 1 : (size_t) size) != 0) {
        return -1;
    }
    mock_state & st = state();
    st.last_pool    = pool == &g_shared ? 2u : 1u;
    const uint32_t core = st.next_core;
    st.next_core += (uint32_t) ((size + 255ull) & ~255ull);
    uint32_t idx = 64;
    for (uint32_t i = 0; i < 64; i++) {
        if (st.entries[i].buf == nullptr) {
            idx = i;
            break;
        }
    }
    if (idx == 64) {
        std::free(p);
        return -1;
    }
    st.entries[idx].buf  = p;
    st.entries[idx].core = core;
    st.entries[idx].pool = st.last_pool;
    *buff = p;
    return 0;
}

__attribute__((visibility("default"))) int scal_allocate_buffer(const void * pool, uint64_t size, void ** buff) {
    return scal_allocate_aligned_buffer(pool, size, 256, buff);
}

__attribute__((visibility("default"))) int scal_free_buffer(void * buff) {
    mock_state & st = state();
    for (uint32_t i = 0; i < 64; i++) {
        if (st.entries[i].buf == buff) {
            st.entries[i] = {};
            break;
        }
    }
    std::free(buff);
    return 0;
}

__attribute__((visibility("default"))) int scal_buffer_get_info(void * buff, void * info) {
    if (buff == nullptr || info == nullptr) {
        return -1;
    }
    mock_state & st = state();
    for (uint32_t i = 0; i < 64; i++) {
        if (st.entries[i].buf != buff) {
            continue;
        }
        // scal_buffer_info_t layout (gaudi-scal-iface.h: 32 B). The device VA
        // is the host pointer: the CI stub's identity MMU then executes the
        // loader's LIN_DMA upload into this buffer for real.
        uint8_t * out = static_cast<uint8_t *>(info);
        std::memset(out, 0, 32);
        void *     pool_h = st.entries[i].pool == 2u ? &g_shared : &g_hbm;
        uint32_t   core   = st.entries[i].core;
        void *     host   = buff;
        uint64_t   dev    = (uint64_t) (uintptr_t) buff;
        std::memcpy(out + 0, &pool_h, sizeof(pool_h));
        std::memcpy(out + 8, &core, sizeof(core));
        std::memcpy(out + 16, &host, sizeof(host));
        std::memcpy(out + 24, &dev, sizeof(dev));
        return 0;
    }
    return -1;
}

__attribute__((visibility("default"))) int scal_pool_get_info(const void * pool, void * info) {
    if (pool == nullptr || info == nullptr) {
        return -1;
    }
    // scal_memory_pool_info layout (gaudi-scal-iface.h: 64 B)
    uint8_t * out = static_cast<uint8_t *>(info);
    std::memset(out, 0, 64);
    void *        scal_h = &g_scal;
    const char *  name   = pool == &g_shared ? "hbm_shared" : "global_hbm";
    unsigned      idx    = 0;
    uint64_t      base   = 0x100160015a000000ull;
    void *        host   = nullptr;
    uint32_t      core   = 0x5a000000u;
    uint64_t      total  = 1ull << 30;
    uint64_t      freeb  = 1ull << 30;
    std::memcpy(out + 0, &scal_h, sizeof(scal_h));
    std::memcpy(out + 8, &name, sizeof(name));
    std::memcpy(out + 16, &idx, sizeof(idx));
    std::memcpy(out + 24, &base, sizeof(base));
    std::memcpy(out + 32, &host, sizeof(host));
    std::memcpy(out + 40, &core, sizeof(core));
    std::memcpy(out + 48, &total, sizeof(total));
    std::memcpy(out + 56, &freeb, sizeof(freeb));
    return 0;
}

__attribute__((visibility("default"))) void scal_destroy(void * scal) {
    (void) scal;
}

__attribute__((visibility("default"))) uint32_t scal_get_sram_size(const void * scal) {
    (void) scal;
    mock_state & st = state();
    st.sram_queries++;
    return st.sram_size;
}

}  // extern "C"
