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

// test-gaudi-host-map.cpp — P1a's host-VA registry, against the CI stub
// (Linux-only: dlopen + procfs). The stub's host_memory_map is identity, so
// the test pins the registry semantics, not driver behaviour: one mapping per
// buffer, views translate by offset, unmap by base. The card-side alignment
// and rate questions belong to the `host_map` bring-up rung.

#include "knob_env.h"
#include "../gaudi-hlthunk-shim.h"
#include "../gaudi-host-map.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>

namespace {

using namespace ggml::gaudi;

std::string stub_module_path() {
    if (const char * p = getenv("GGML_GAUDI_STUB_SO")) {
        return p;
    }
    char    buf[4096];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) {
        return "libggml-gaudi-stub.so";
    }
    buf[n] = '\0';
    std::string path(buf);
    return path.substr(0, path.find_last_of('/') + 1) + "libggml-gaudi-stub.so";
}

class HostMapTest : public ::testing::Test {
  protected:
    void SetUp() override {
        env_writer::setenv("GGML_GAUDI_FAKE", stub_module_path().c_str(), 1);
        ASSERT_TRUE(gaudi_hlthunk_load());
        fd = hlthunk_open(HLTHUNK_DEVICE_GAUDI2, nullptr);
        ASSERT_GE(fd, 0);
        gaudi_host_map_clear();
        ASSERT_EQ(gaudi_host_map_count(), 0u);
    }

    void TearDown() override {
        gaudi_host_map_clear();
        if (fd >= 0) {
            hlthunk_close(fd);
            fd = -1;
        }
    }

    int fd = -1;
};

TEST_F(HostMapTest, MapsOneBufferOnceAndTranslatesViews) {
    constexpr size_t size = 64 * 1024;
    void *           buf  = nullptr;
    ASSERT_EQ(posix_memalign(&buf, 256, size), 0);

    const uint64_t va = gaudi_host_map(fd, buf, size, nullptr);
    ASSERT_NE(va, 0u);
    // the stub maps host memory by identity, so descriptor addresses stay
    // host pointers in the CI path
    EXPECT_EQ(va, (uint64_t) buf);
    EXPECT_EQ(gaudi_host_map_count(), 1u);

    // a view inside the buffer translates by offset, without another ioctl
    EXPECT_EQ(gaudi_host_va((char *) buf + 1234, 1, nullptr), va + 1234);
    // mapping a sub-range of an already-mapped buffer returns the same VA
    EXPECT_EQ(gaudi_host_map(fd, (char *) buf + 4096, 4096, nullptr), va + 4096);
    EXPECT_EQ(gaudi_host_map_count(), 1u);

    gaudi_host_unmap(buf);
    EXPECT_EQ(gaudi_host_map_count(), 0u);
    EXPECT_EQ(gaudi_host_va(buf, 1, nullptr), 0u);

    free(buf);
}

TEST_F(HostMapTest, UnmappedPointerIsZeroAndMapRejectsBadInput) {
    EXPECT_EQ(gaudi_host_va(nullptr, 1, nullptr), 0u);
    EXPECT_EQ(gaudi_host_va((void *) 0x1000, 1, nullptr), 0u);
    EXPECT_EQ(gaudi_host_map(-1, (void *) 0x1000, 64, nullptr), 0u);
    EXPECT_EQ(gaudi_host_map(fd, nullptr, 64, nullptr), 0u);
    EXPECT_EQ(gaudi_host_map(fd, (void *) 0x1000, 0, nullptr), 0u);
}

TEST_F(HostMapTest, SeparateBuffersGetSeparateEntries) {
    constexpr size_t size = 4096;
    void *           a    = nullptr;
    void *           b    = nullptr;
    ASSERT_EQ(posix_memalign(&a, 256, size), 0);
    ASSERT_EQ(posix_memalign(&b, 256, size), 0);

    const uint64_t va_a = gaudi_host_map(fd, a, size, nullptr);
    const uint64_t va_b = gaudi_host_map(fd, b, size, nullptr);
    ASSERT_NE(va_a, 0u);
    ASSERT_NE(va_b, 0u);
    EXPECT_EQ(gaudi_host_map_count(), 2u);

    gaudi_host_unmap(b);
    EXPECT_EQ(gaudi_host_va(a, 1, nullptr), va_a);
    EXPECT_EQ(gaudi_host_va(b, 1, nullptr), 0u);
    EXPECT_EQ(gaudi_host_map_count(), 1u);

    gaudi_host_map_clear();
    EXPECT_EQ(gaudi_host_map_count(), 0u);

    free(a);
    free(b);
}

// h30 audit: with `-nkvo 1` the KV cache is a *foreign* (CPU-buft) buffer whose
// mapping we only drop when the host address is reused. A reused address must
// not inherit the old mapping: the old VA was sized for the old buffer, and a
// larger new buffer would be read past the pinned pages by the TPC.
TEST_F(HostMapTest, ReusedAddressWithNewOwnerRemaps) {
    constexpr size_t old_size = 4096;
    constexpr size_t new_size = 16384;
    void *           p        = nullptr;
    ASSERT_EQ(posix_memalign(&p, 256, new_size), 0);

    int owner_a = 1;
    int owner_b = 2;

    const uint64_t va_a = gaudi_host_map(fd, p, old_size, &owner_a);
    ASSERT_NE(va_a, 0u);
    EXPECT_EQ(gaudi_host_map_count(), 1u);
    // the old mapping covers the old extent and is keyed to owner_a
    EXPECT_EQ(gaudi_host_va(p, old_size, &owner_a), va_a);
    EXPECT_EQ(gaudi_host_va(p, new_size, &owner_a), 0u);  // not covered
    EXPECT_EQ(gaudi_host_va(p, 1, &owner_b), 0u);         // wrong owner

    // the same host address, a new buffer (glibc reuses large blocks) and a
    // bigger extent: the entry is replaced, not inherited
    const uint64_t va_b = gaudi_host_map(fd, p, new_size, &owner_b);
    ASSERT_NE(va_b, 0u);
    EXPECT_EQ(gaudi_host_map_count(), 1u);
    EXPECT_EQ(gaudi_host_va(p, new_size, &owner_b), va_b);
    EXPECT_EQ(gaudi_host_va(p, 1, &owner_a), 0u);

    gaudi_host_map_clear();
    free(p);
}

}  // namespace
