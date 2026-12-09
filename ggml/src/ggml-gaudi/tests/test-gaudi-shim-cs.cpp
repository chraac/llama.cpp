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

// test-gaudi-shim-cs.cpp — shim + stub integration for the H3 command-
// submission API: pfn resolution through the shim's dlopen path, pinned CS
// struct layout, Tier-1 journal of submitted CBs, Tier-2 LIN_DMA
// interpretation, malformed-CB rejection. The stub module is dlopen'd exactly
// the way the backend loads it ($GGML_GAUDI_FAKE), so symbol visibility is
// under test too. Linux-only (procfs + mmap stub) — runs in the builder
// container under GGML_GAUDI_TESTS.

#include "knob_env.h"
#include "../gaudi-hlthunk-shim.h"
#include "../test_stubs/hlthunk_stub_journal.h"
// vendored HabanaLabs uapi layout: anonymous struct/union members trip
// -Wpedantic; suppress at the include, keep the file upstream-verbatim
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#endif
#include "../vendor/gaudi2_packets.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <unistd.h>

namespace {

// the build stages libggml-gaudi-stub.so beside the test binaries
std::string stub_module_path() {
    if (const char * p = getenv("GGML_GAUDI_STUB_SO")) {
        return p;
    }
    char   buf[4096];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) {
        return "libggml-gaudi-stub.so";
    }
    buf[n] = '\0';
    std::string path(buf);
    return path.substr(0, path.find_last_of('/') + 1) + "libggml-gaudi-stub.so";
}

// journal query API, dlsym'd from the loaded stub module
struct stub_journal_api {
    decltype(&ggml_gaudi_stub_journal_count) count;
    decltype(&ggml_gaudi_stub_journal_get)   get;
    decltype(&ggml_gaudi_stub_journal_reset) reset;
};

class ShimCsTest : public ::testing::Test {
protected:
    void SetUp() override {
        env_writer::setenv("GGML_GAUDI_FAKE", stub_module_path().c_str(), 1 /* overwrite */);
        ASSERT_TRUE(gaudi_hlthunk_load()) << "stub module: " << stub_module_path();
        ASSERT_TRUE(gaudi_hlthunk_is_stub());

        if (fd < 0) {
            fd = hlthunk_open(HLTHUNK_DEVICE_GAUDI2, nullptr);
            ASSERT_GE(fd, 0);
        }

        if (!journal.count) {
            void * h = dlopen(gaudi_hlthunk_loaded_path(), RTLD_NOLOAD | RTLD_NOW);
            ASSERT_NE(h, nullptr) << "stub not resident: " << dlerror();
            journal.count = (decltype(journal.count)) dlsym(h, "ggml_gaudi_stub_journal_count");
            journal.get   = (decltype(journal.get)) dlsym(h, "ggml_gaudi_stub_journal_get");
            journal.reset = (decltype(journal.reset)) dlsym(h, "ggml_gaudi_stub_journal_reset");
            ASSERT_NE(journal.count, nullptr);
            ASSERT_NE(journal.get, nullptr);
            ASSERT_NE(journal.reset, nullptr);
        }
        journal.reset();
    }

    // submit one hand-built CB on the given qid; returns the seq (0 on failure)
    uint64_t submit(uint8_t * cb, uint32_t size, uint32_t qid) {
        struct hl_cs_chunk chunk{};
        chunk.cb_handle      = (uint64_t) cb;  // user CB: identity-mapped host ptr
        chunk.queue_index    = qid;
        chunk.cb_size        = size;
        chunk.cs_chunk_flags = GAUDI_HL_CS_CHUNK_FLAGS_USER_ALLOC_CB;

        struct hlthunk_cs_in  in{};
        struct hlthunk_cs_out out{};
        in.chunks_execute     = &chunk;
        in.num_chunks_execute = 1;

        if (hlthunk_command_submission(fd, &in, &out) != 0) {
            return 0;
        }
        return out.seq;
    }

    static int fd;
    static stub_journal_api journal;
};

int                  ShimCsTest::fd      = -1;
stub_journal_api     ShimCsTest::journal = {};

TEST_F(ShimCsTest, StructLayoutPinnedToUapi) {
    // compile-time static_asserts live in gaudi-hlthunk-shim.h; mirror the
    // pinned widths here so a failure names the struct. hl_cs_chunk is the
    // full 64-B UAPI object (union + pad[10]): the kernel parses chunk
    // arrays at this stride, and a short struct desyncs every chunk after
    // the first (card: "Queue index <garbage> is invalid", 2026-10-27).
    EXPECT_EQ(sizeof(hl_cs_chunk), 64u);
    EXPECT_EQ(offsetof(hl_cs_chunk, cb_handle), 0u);
    EXPECT_EQ(offsetof(hl_cs_chunk, queue_index), 8u);
    EXPECT_EQ(offsetof(hl_cs_chunk, cb_size), 12u);
    EXPECT_EQ(offsetof(hl_cs_chunk, cs_chunk_flags), 16u);
    EXPECT_EQ(sizeof(hlthunk_cs_in), 32u);
    EXPECT_EQ(sizeof(hlthunk_cs_out), 16u);
    EXPECT_EQ(GAUDI_HL_WAIT_CS_STATUS_COMPLETED, 0);
    EXPECT_EQ(GAUDI_HL_CS_CHUNK_FLAGS_USER_ALLOC_CB, 0x1);
}

TEST_F(ShimCsTest, StubResolvesFullPfnSetAndGeometry) {
    struct hlthunk_hw_ip_info hw_ip{};
    ASSERT_EQ(hlthunk_get_hw_ip_info(fd, &hw_ip), 0);

    // fake-but-uniform engine geometry (h3-oracle-notes.md §4)
    EXPECT_EQ(hw_ip.tpc_enabled_mask_ext, 0x1FFFFFFu);  // 25 TPCs
    EXPECT_EQ(hw_ip.pdma_user_owned_ch_mask, 0x1u);

    const char * v = gaudi_hlthunk_version();
    ASSERT_NE(v, nullptr);
    EXPECT_NE(strstr(v, "1.24.1"), nullptr) << "version: " << v;
    EXPECT_TRUE(gaudi_hlthunk_version_check());
}

TEST_F(ShimCsTest, NopCbSubmissionIsJournaled) {
    struct packet_nop nop;
    memset(&nop, 0, sizeof(nop));
    nop.opcode = PACKET_NOP;

    alignas(8) uint8_t cb[8];
    memcpy(cb, &nop, sizeof(nop));

    const uint64_t seq = submit(cb, sizeof(nop), 42);
    ASSERT_NE(seq, 0u);

    uint32_t status = 0xFF;
    ASSERT_EQ(hlthunk_wait_for_cs(fd, seq, 1000, &status), 0);
    EXPECT_EQ(status, GAUDI_HL_WAIT_CS_STATUS_COMPLETED);

    ASSERT_EQ(journal.count(), 1u);
    const ggml_gaudi_stub_journal_entry * e = journal.get(0);
    ASSERT_NE(e, nullptr);
    EXPECT_EQ(e->seq, seq);
    EXPECT_EQ(e->qid, 42u);
    EXPECT_EQ(e->cb_size, 8u);
    EXPECT_EQ(e->num_packets, 1u);
    EXPECT_EQ(e->opcodes[0], PACKET_NOP);
    EXPECT_EQ(e->malformed, 0);
}

TEST_F(ShimCsTest, MultiPacketCbParsesWregBulk) {
    // WREG_BULK header (size64=3 -> 8 + 24 bytes) followed by a NOP
    struct packet_wreg_bulk bulk;
    memset(&bulk, 0, sizeof(bulk));
    bulk.opcode     = PACKET_WREG_BULK;
    bulk.size64     = 3;
    bulk.reg_offset = 0x100;

    struct packet_nop nop;
    memset(&nop, 0, sizeof(nop));
    nop.opcode = PACKET_NOP;

    alignas(8) uint8_t cb[64];
    memset(cb, 0, sizeof(cb));
    memcpy(cb, &bulk, 8);
    // bulk payload: 3 x u64 register values
    for (int i = 0; i < 3; i++) {
        uint64_t v = 0xDEAD0000 + i;
        memcpy(cb + 8 + 8 * i, &v, 8);
    }
    memcpy(cb + 32, &nop, sizeof(nop));

    const uint32_t size = 8 + 24 + 8;
    const uint64_t seq  = submit(cb, size, 7);
    ASSERT_NE(seq, 0u);

    ASSERT_EQ(journal.count(), 1u);
    const ggml_gaudi_stub_journal_entry * e = journal.get(0);
    ASSERT_NE(e, nullptr);
    EXPECT_EQ(e->num_packets, 2u);
    EXPECT_EQ(e->opcodes[0], PACKET_WREG_BULK);
    EXPECT_EQ(e->opcodes[1], PACKET_NOP);
}

TEST_F(ShimCsTest, LinDmaMovesDataAndIsJournaled) {
    // src: plain host buffer mapped identity; dst: pool-backed device VA
    uint32_t src_data[8];
    for (int i = 0; i < 8; i++) {
        src_data[i] = 0x600D0000 + i;
    }
    const uint64_t src_va = hlthunk_host_memory_map(fd, src_data, 0, sizeof(src_data));
    ASSERT_NE(src_va, 0u);

    const uint64_t dst_handle = hlthunk_device_memory_alloc(fd, sizeof(src_data), 0, true, false);
    ASSERT_NE(dst_handle, 0u);
    const uint64_t dst_va = hlthunk_device_memory_map(fd, dst_handle, 0);
    ASSERT_NE(dst_va, 0u);

    struct packet_lin_dma dma;
    memset(&dma, 0, sizeof(dma));
    dma.opcode  = PACKET_LIN_DMA;
    dma.tsize   = sizeof(src_data);
    dma.src_addr = src_va;
    dma.dst_addr = dst_va;

    alignas(8) uint8_t cb[24];
    memcpy(cb, &dma, sizeof(dma));

    const uint64_t seq = submit(cb, sizeof(dma), 3);
    ASSERT_NE(seq, 0u);

    // Tier-2 interpretation actually moved the bytes
    EXPECT_EQ(memcmp(src_data, (const void *) dst_va, sizeof(src_data)), 0);

    const ggml_gaudi_stub_journal_entry * e = journal.get(0);
    ASSERT_NE(e, nullptr);
    EXPECT_EQ(e->lin_dma_src, src_va);
    EXPECT_EQ(e->lin_dma_dst, dst_va);
    EXPECT_EQ(e->lin_dma_size, sizeof(src_data));
}

TEST_F(ShimCsTest, MalformedCbIsRejected) {
    alignas(8) uint8_t cb[8];
    memset(cb, 0, sizeof(cb));
    cb[7] = 0x1F;  // opcode 31: not a valid packet id

    EXPECT_EQ(submit(cb, 8, 1), 0u);

    ASSERT_EQ(journal.count(), 1u);
    const ggml_gaudi_stub_journal_entry * e = journal.get(0);
    ASSERT_NE(e, nullptr);
    EXPECT_EQ(e->malformed, 1);

    // truncated WREG_BULK (claims 3 payload words, cb stops after the header)
    struct packet_wreg_bulk bulk;
    memset(&bulk, 0, sizeof(bulk));
    bulk.opcode = PACKET_WREG_BULK;
    bulk.size64 = 3;
    memcpy(cb, &bulk, 8);
    EXPECT_EQ(submit(cb, 8, 1), 0u);
    EXPECT_EQ(journal.get(1)->malformed, 1);
}

TEST_F(ShimCsTest, UnknownSeqWaitFails) {
    uint32_t status = 0;
    EXPECT_EQ(hlthunk_wait_for_cs(fd, 999999, 1000, &status), -1);
}

} // namespace
