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

// test-gaudi-launch-hlthunk.cpp — the real launcher (H3 A6) against the CI
// stub: factory dispatch, kernel-ELF upload-once caching, and the journaled
// per-op launch sequence (TCL writes + CP_DMA + SOB). Numeric ADD execution
// stays card-only by design — the stub deliberately does not model TPCs.

#include "../gaudi-launch.h"

#include "../gaudi-hlthunk-shim.h"
#include "../gaudi-qids.h"
#include "../gaudi-tpc-elf.h"
#include "../test_stubs/hlthunk_stub_journal.h"
#include "../vendor/gaudi2_packets.h"

#include <gtest/gtest.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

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

struct stub_journal_api {
    decltype(&ggml_gaudi_stub_journal_count) count;
    decltype(&ggml_gaudi_stub_journal_get)   get;
    decltype(&ggml_gaudi_stub_journal_reset) reset;
};

uint32_t count_opcodes(const ggml_gaudi_stub_journal_entry * e, uint8_t opcode) {
    const uint32_t n = e->num_packets < GGML_GAUDI_STUB_JOURNAL_MAX_PACKETS ? e->num_packets :
                                                                                 GGML_GAUDI_STUB_JOURNAL_MAX_PACKETS;
    uint32_t c = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (e->opcodes[i] == opcode) {
            c++;
        }
    }
    return c;
}

class HlthunkLauncherTest : public ::testing::Test {
  protected:
    void SetUp() override {
        setenv("GGML_GAUDI_FAKE", stub_module_path().c_str(), 1);
        setenv("GGML_GAUDI_KERNEL_PATH", GAUDI_KERNEL_ELF_DIR, 1);
        ASSERT_TRUE(gaudi_hlthunk_load());

        if (!journal.count) {
            void * h = dlopen(gaudi_hlthunk_loaded_path(), RTLD_NOLOAD | RTLD_NOW);
            ASSERT_NE(h, nullptr);
            journal.count = (decltype(journal.count)) dlsym(h, "ggml_gaudi_stub_journal_count");
            journal.get   = (decltype(journal.get)) dlsym(h, "ggml_gaudi_stub_journal_get");
            journal.reset = (decltype(journal.reset)) dlsym(h, "ggml_gaudi_stub_journal_reset");
            ASSERT_NE(journal.count, nullptr);
            ASSERT_NE(journal.get, nullptr);
            ASSERT_NE(journal.reset, nullptr);
        }
        journal.reset();
    }

    static stub_journal_api journal;
};

stub_journal_api HlthunkLauncherTest::journal = {};

TEST_F(HlthunkLauncherTest, LaunchSequenceJournaledAndUploadHappensOnce) {
    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    ASSERT_NE(l, nullptr);

    // operand VAs from the stub pool, like the backend's device buffers
    gaudi_launch_desc d = {};
    d.kernel_name        = "ggml_add_f32";
    d.index_space[0]     = 4096;
    d.n_inputs           = 2;
    d.n_outputs          = 1;
    for (int i = 0; i < 3; i++) {
        d.tensors[i].device_addr  = 0xA0000000ull + (uint64_t) i * 0x100000;
        d.tensors[i].dims[0]      = 4096;
        d.tensors[i].element_size = 4;
    }

    ASSERT_EQ(l->launch(d), 0);
    ASSERT_EQ(l->launch(d), 0);
    EXPECT_EQ(l->synchronize(), 0);
    l->debug_dump();

    // expected ELF .text size (what the kernel upload LIN_DMA carries)
    tpc_elf    probe;
    std::string err;
    const std::string elf_path = std::string(GAUDI_KERNEL_ELF_DIR) + "/add_f32_gaudi2.o";
    FILE *           f         = fopen(elf_path.c_str(), "rb");
    ASSERT_NE(f, nullptr);
    fseek(f, 0, SEEK_END);
    std::vector<uint8_t> buf(ftell(f));
    fseek(f, 0, SEEK_SET);
    ASSERT_EQ(fread(buf.data(), 1, buf.size(), f), buf.size());
    fclose(f);
    ASSERT_TRUE(load_tpc_elf(buf.data(), buf.size(), probe, err)) << err;

    // journal: exactly one kernel-upload LIN_DMA of the .text size, two
    // launch CBs each carrying 3 (WREG_BULK, WREG_32) TCL pairs + CP_DMA +
    // the SOB completion tail — all riding the sched-ARC envelope (default
    // transport) — plus one completion-DB init CB (CQ config MSG_LONGs)
    uint32_t uploads = 0, launches = 0, inits = 0;
    for (uint32_t i = 0; i < journal.count(); i++) {
        const ggml_gaudi_stub_journal_entry * e = journal.get(i);
        ASSERT_NE(e, nullptr);
        if (e->opcodes[0] == PACKET_LIN_DMA && e->lin_dma_size == probe.tpc_binary_size) {
            uploads++;
        } else if (count_opcodes(e, PACKET_CP_DMA) == 0) {
            // completion-DB init CB: MSG_LONG CQ-config block first
            EXPECT_EQ(e->sched_arc, 1u);
            EXPECT_GE(count_opcodes(e, PACKET_MSG_LONG), 7u);
            inits++;
        } else {
            EXPECT_EQ(e->sched_arc, 1u) << "default transport rides the envelope";
            EXPECT_EQ(e->arc_cpu_id, 6u) << "launch CB must target the TPC engine ARC";
            EXPECT_EQ(e->arc_eng_group, 1u);
            EXPECT_EQ(count_opcodes(e, PACKET_WREG_BULK), 3u);
            EXPECT_EQ(count_opcodes(e, PACKET_WREG_32), 3u);
            EXPECT_GE(count_opcodes(e, PACKET_CP_DMA), 1u);
            EXPECT_GE(count_opcodes(e, PACKET_MSG_SHORT), 1u);
            launches++;
        }
    }
    EXPECT_EQ(uploads, 1u) << "kernel ELF must upload once across launches";
    EXPECT_EQ(launches, 2u);
    EXPECT_EQ(inits, 1u);
}

TEST_F(HlthunkLauncherTest, UnknownKernelFailsCleanly) {
    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    ASSERT_NE(l, nullptr);

    gaudi_launch_desc d = {};
    d.kernel_name    = "ggml_nonexistent_f32";
    d.n_inputs       = 1;
    d.n_outputs      = 1;
    EXPECT_EQ(l->launch(d), -1);
}

} // namespace
