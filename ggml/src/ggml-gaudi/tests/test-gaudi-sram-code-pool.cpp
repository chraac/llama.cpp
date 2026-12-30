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

// test-gaudi-sram-code-pool.cpp — h1479 L2 host test: the on-chip SRAM TPC
// code pool (GGML_GAUDI_TPC_CODE_SRAM, default OFF), card-free.
//
//   1. the pure plan/allocator arms: the 48 MiB Gaudi2 geometry (2 MiB pool at
//      the top of the 48 MiB - 2 KiB usable aperture, 0x2000-aligned, in the
//      nop kernel's HI window, data below it), the small-aperture refusals,
//      the 4 GiB HI-window straddle refusal, and the bump allocator's
//      alignment/exhaustion;
//   2. source census: the knob is read once in session_knobs, the loader tries
//      sram_code_alloc and keeps the hbm_shared/global_hbm fallback, and the
//      launcher ends its SRAM data regions below the pool;
//   3. a child process against a MOCK libscal.so (tests/mock_scal.cpp) plus the
//      CI hlthunk stub: scal_operands::open() with the mock, the pool plan and
//      bump allocations under the knob on, the Scal SRAM-size query never made
//      under the knob off, and kernel_loader::get() with a synthesized TPC v20
//      ELF falling back to hbm_shared (or global_hbm) when the stub's 1 MiB
//      SRAM cannot hold a pool — the same placement with the knob on and off.
//
// Linux-only (fork/exec + /proc/self/exe), built under GGML_GAUDI_TESTS with
// the mock libscal.so target beside the test binary.

#include "knob_env.h"
#include "../gaudi-hlthunk-session.h"
#include "../gaudi-hlthunk-shim.h"
#include "../gaudi-kernel-loader.h"
#include "../gaudi-scal-operands.h"
#include "../gaudi-session-knobs.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

using namespace ggml::gaudi;

constexpr uint64_t kRealSramBase = 0x1000fffffd000000ull;  // Gaudi2 48 MiB window
constexpr uint32_t kRealSramSize = 0x3000000u;             // 48 MiB
constexpr uint32_t kRealUsable   = 0x2FFF800u;             // - scal's 2 KiB nop slot

std::string exe_path() {
    char    buf[4096];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) {
        return "";
    }
    buf[n] = '\0';
    return std::string(buf);
}

std::string exe_dir() {
    const std::string p = exe_path();
    const size_t      s = p.find_last_of('/');
    return s == std::string::npos ? std::string(".") : p.substr(0, s);
}

std::string read_file(const std::string & path) {
    std::ifstream f(path);
    if (!f) {
        return "";
    }
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

std::string strip_cc_comments(std::string s) {
    std::string out;
    out.reserve(s.size());
    bool line = false, block = false, str = false;
    for (size_t i = 0; i < s.size(); i++) {
        const char c = s[i], n = i + 1 < s.size() ? s[i + 1] : '\0';
        if (line) {
            if (c == '\n') {
                line = false;
                out += c;
            }
            continue;
        }
        if (block) {
            if (c == '*' && n == '/') {
                block = false;
                i++;
            }
            continue;
        }
        if (str) {
            out += c;
            if (c == '\\' && i + 1 < s.size()) {
                out += s[++i];
            } else if (c == '"') {
                str = false;
            }
            continue;
        }
        if (c == '/' && n == '/') {
            line = true;
            i++;
            continue;
        }
        if (c == '/' && n == '*') {
            block = true;
            i++;
            continue;
        }
        if (c == '"') {
            str = true;
        }
        out += c;
    }
    return out;
}

// A minimal tpc-clang v20 ELF32 (little-endian) the production loader parses:
// .tpc_metadata (version 20, march 4), .text (512 B), .KernelInfo,
// .shstrtab and the section table.
std::vector<uint8_t> make_probe_elf() {
    struct sec {
        std::string          name;
        std::vector<uint8_t> data;
    };
    std::vector<uint8_t> meta(264, 0);
    const uint32_t       version = 20, march = 4;
    memcpy(meta.data() + 0x00, &version, 4);
    memcpy(meta.data() + 0x08, &march, 4);
    std::vector<uint8_t> text(512, 0xAA);
    const std::string    kinfo = "KERNELINFOBEGIN KernelName:[probe_test] #KERNELINFOEND";
    std::vector<sec>     secs;
    secs.push_back(sec{ ".tpc_metadata", meta });
    secs.push_back(sec{ ".text", text });
    secs.push_back(sec{ ".KernelInfo", std::vector<uint8_t>(kinfo.begin(), kinfo.end()) });
    secs.push_back(sec{ ".shstrtab", {} });
    std::vector<uint8_t>  name_tab;
    std::vector<uint32_t> name_off;
    for (auto & s : secs) {
        name_off.push_back((uint32_t) name_tab.size());
        name_tab.insert(name_tab.end(), s.name.begin(), s.name.end());
        name_tab.push_back('\0');
    }
    secs.back().data = name_tab;
    const size_t n_secs = secs.size() + 1;  // + SHT_NULL
    const size_t eh_size = 0x34;
    const size_t sh_off  = eh_size;
    std::vector<uint8_t> elf(sh_off + n_secs * 0x28, 0);
    // data area after the section table, 16-byte aligned
    size_t data_off = (elf.size() + 15) & ~(size_t) 15;
    std::vector<uint32_t> offs(secs.size()), sizes(secs.size());
    for (size_t i = 0; i < secs.size(); i++) {
        offs[i]  = (uint32_t) data_off;
        sizes[i] = (uint32_t) secs[i].data.size();
        data_off = (data_off + sizes[i] + 15) & ~(size_t) 15;
    }
    elf.resize(data_off, 0);
    for (size_t i = 0; i < secs.size(); i++) {
        if (!secs[i].data.empty()) {
            memcpy(elf.data() + offs[i], secs[i].data.data(), sizes[i]);
        }
    }
    // ELF header
    elf[0] = 0x7F;
    elf[1] = 'E';
    elf[2] = 'L';
    elf[3] = 'F';
    elf[4] = 1;  // ELFCLASS32
    elf[5] = 1;  // little-endian
    elf[6] = 1;
    const uint32_t shoff32 = (uint32_t) sh_off;
    const uint16_t shent   = 0x28;
    const uint16_t shnum   = (uint16_t) n_secs;
    const uint16_t shstr   = (uint16_t) n_secs - 1;
    memcpy(elf.data() + 0x20, &shoff32, 4);
    memcpy(elf.data() + 0x2e, &shent, 2);
    memcpy(elf.data() + 0x30, &shnum, 2);
    memcpy(elf.data() + 0x32, &shstr, 2);
    // section headers: 0 is NULL; 1..n are secs
    for (size_t i = 0; i < secs.size(); i++) {
        uint8_t * sh = elf.data() + sh_off + (i + 1) * shent;
        const uint32_t name = name_off[i], type = 1, off = offs[i], size = sizes[i];
        memcpy(sh + 0x00, &name, 4);
        memcpy(sh + 0x04, &type, 4);
        memcpy(sh + 0x10, &off, 4);
        memcpy(sh + 0x14, &size, 4);
    }
    return elf;
}

}  // namespace

// ---- 1. pure planner arms ---------------------------------------------------
TEST(SramCodePool, PlanMatchesTheGaudi2Geometry) {
    const sram_code_pool_plan p = plan_sram_code_pool(kRealSramBase, kRealUsable);
    ASSERT_NE(p.base, 0u);
    EXPECT_EQ(p.size, kSramCodePoolTarget);
    EXPECT_EQ(p.base, 0x1000ffffffdfe000ull) << "2 MiB pool at the top of the usable aperture";
    EXPECT_EQ(p.base & (kSramCodePoolAlign - 1u), 0u) << "0x2000-aligned (the vendor icache mask)";
    EXPECT_EQ(p.size & (kSramCodePoolAlign - 1u), 0u);
    EXPECT_EQ(((kRealSramBase + kRealUsable - 1u) >> 32), (p.base >> 32))
        << "same 4 GiB HI window as the scal nop kernel at the aperture top";
    EXPECT_EQ(((p.base + p.size - 1u) >> 32), (p.base >> 32)) << "the pool never straddles a 4 GiB window";
    EXPECT_EQ((uint32_t) (p.data_bytes), (uint32_t) (p.base - kRealSramBase));
    EXPECT_GE(p.data_bytes, kSramCodePoolMinData);
    EXPECT_LE(p.data_bytes + p.size, kRealUsable);
}

TEST(SramCodePool, PlanRefusesWhenNoRoomOrWindowStraddle) {
    // small apertures: the CI stub's 1 MiB, an 8 MiB card: no room for a pool
    // beside the launcher's 8.25 MiB data floor
    for (uint32_t sz : { 0u, 0x8000u, 1u << 20, 4u << 20, 8u << 20 }) {
        const sram_code_pool_plan p = plan_sram_code_pool(kRealSramBase, sz);
        EXPECT_EQ(p.base, 0u) << "size " << sz;
        EXPECT_EQ(p.size, 0u);
        EXPECT_EQ(p.data_bytes, sz);
    }
    // base 0, a misaligned base, zero target, a sub-granule target
    EXPECT_EQ(plan_sram_code_pool(0, kRealUsable).base, 0u);
    EXPECT_EQ(plan_sram_code_pool(kRealSramBase + 0x1000, kRealUsable).base, 0u);
    EXPECT_EQ(plan_sram_code_pool(kRealSramBase, kRealUsable, 0u).base, 0u);
    EXPECT_EQ(plan_sram_code_pool(kRealSramBase, kRealUsable, kSramCodePoolAlign / 2).base, 0u);
    // ten MiB: the 2 MiB target would leave less than the data floor, so the
    // pool shrinks to what fits (raw - min_data) and keeps the floor
    const sram_code_pool_plan m10 = plan_sram_code_pool(kRealSramBase, 10u << 20);
    ASSERT_NE(m10.base, 0u);
    EXPECT_EQ(m10.size, (10u << 20) - kSramCodePoolMinData);
    EXPECT_EQ(m10.data_bytes, kSramCodePoolMinData);
    EXPECT_EQ(m10.base & (kSramCodePoolAlign - 1u), 0u);
    // twelve MiB still leaves the data floor: a full 2 MiB pool
    const sram_code_pool_plan m12 = plan_sram_code_pool(kRealSramBase, 12u << 20);
    ASSERT_NE(m12.base, 0u);
    EXPECT_EQ(m12.size, kSramCodePoolTarget);
    EXPECT_GE(m12.data_bytes, kSramCodePoolMinData);

    // a quoted usable size that pushes the nop slot (top of the quoted size)
    // into the next 4 GiB window while the aligned pool ends below it: the
    // pool cannot share the nop kernel's HI window, so it is refused
    const sram_code_pool_plan s = plan_sram_code_pool(kRealSramBase, kRealUsable + 0x8000u);
    EXPECT_EQ(s.base, 0u);
    EXPECT_EQ(s.data_bytes, kRealUsable + 0x8000u);
}

TEST(SramCodePool, BumpAllocatorAlignsAndExhausts) {
    sram_code_pool pool;
    EXPECT_TRUE(pool.empty());
    uint64_t va = 123;
    EXPECT_FALSE(pool.alloc(4096, &va));
    EXPECT_EQ(va, 0u);

    const sram_code_pool_plan plan = plan_sram_code_pool(kRealSramBase, kRealUsable);
    ASSERT_NE(plan.base, 0u);
    pool.reset(plan);
    EXPECT_FALSE(pool.empty());

    // requests round up to the 0x2000 allocation granule
    ASSERT_TRUE(pool.alloc(5424, &va));
    EXPECT_EQ(va, plan.base);
    uint64_t va2 = 0;
    ASSERT_TRUE(pool.alloc(38000, &va2));
    EXPECT_EQ(va2, plan.base + 0x2000);  // 38000 -> 0xA000
    uint64_t va3 = 0;
    ASSERT_TRUE(pool.alloc(0x2000, &va3));
    EXPECT_EQ(va3, plan.base + 0xC000);
    EXPECT_EQ(pool.used(), 0xE000u);

    // zero-size and oversized requests fail without consuming capacity
    uint64_t bad = 0;
    EXPECT_FALSE(pool.alloc(0, &bad));
    EXPECT_FALSE(pool.alloc((size_t) kSramCodePoolTarget + 1, &bad));
    EXPECT_EQ(bad, 0u);
    EXPECT_EQ(pool.used(), 0xE000u);

    // fill the rest; the request past the end fails and leaves `used` alone
    while (pool.used() + 0x2000 <= plan.size) {
        uint64_t v = 0;
        ASSERT_TRUE(pool.alloc(0x2000, &v));
        EXPECT_GE(v, plan.base);
        EXPECT_LT(v + 0x2000, plan.base + plan.size + 1);
    }
    EXPECT_EQ(pool.used(), plan.size);
    EXPECT_FALSE(pool.alloc(0x2000, &bad));
    EXPECT_EQ(bad, 0u);
    EXPECT_EQ(pool.used(), plan.size);
}

// ---- 2. source census --------------------------------------------------------
TEST(SramCodePool, KnobIsReadOnceAndWiredThroughLoaderAndLauncher) {
    const std::string dir = GAUDI_SOURCE_DIR;
    const std::string sk  = strip_cc_comments(read_file(dir + "/gaudi-session-knobs.h"));
    ASSERT_FALSE(sk.empty());
    EXPECT_NE(sk.find("tpc_code_sram_     = not_zero(\"GGML_GAUDI_TPC_CODE_SRAM\")"), std::string::npos)
        << "the knob is read once in session_knobs";
    EXPECT_NE(sk.find("bool tpc_code_sram() const"), std::string::npos) << "the knob getter exists";
    EXPECT_EQ(sk.find("knob_getenv(\"GGML_GAUDI_TPC_CODE_SRAM\")"), std::string::npos)
        << "only the table's not_zero helper reads the knob";

    const std::string loader = strip_cc_comments(read_file(dir + "/gaudi-kernel-loader.cpp"));
    ASSERT_FALSE(loader.empty());
    EXPECT_NE(loader.find("session_knobs::instance().tpc_code_sram()"), std::string::npos)
        << "the loader gates the pool on the cached knob";
    EXPECT_EQ(loader.find("knob_getenv(\"GGML_GAUDI_TPC_CODE_SRAM\")"), std::string::npos);
    EXPECT_NE(loader.find("scal->sram_code_alloc(hw.sram_base_address, hw.sram_size"), std::string::npos);
    EXPECT_NE(loader.find("pool_name = \"sram\""), std::string::npos);
    // the fallback call site is intact: a failed/off pool placement still runs
    // today's scal->alloc(which_pool, ...) with the same buffers
    EXPECT_NE(loader.find("scal->alloc(which_pool, kernel.tpc_binary_size, &va, \"elf\")"), std::string::npos);
    EXPECT_NE(loader.find("if (!placed)"), std::string::npos);

    const std::string ops = strip_cc_comments(read_file(dir + "/gaudi-scal-operands.cpp"));
    ASSERT_FALSE(ops.empty());
    EXPECT_NE(ops.find("session_knobs::instance().tpc_code_sram()"), std::string::npos);
    EXPECT_EQ(ops.find("knob_getenv(\"GGML_GAUDI_TPC_CODE_SRAM\")"), std::string::npos);
    EXPECT_NE(ops.find("iface_->get_sram_size(scal_)"), std::string::npos)
        << "the SRAM size comes from the Scal API query";
    EXPECT_NE(ops.find("plan_sram_code_pool(sram_base, usable)"), std::string::npos);

    const std::string launcher = strip_cc_comments(read_file(dir + "/gaudi-launch-hlthunk.cpp"));
    ASSERT_FALSE(launcher.empty());
    EXPECT_EQ(launcher.find("knob_getenv(\"GGML_GAUDI_TPC_CODE_SRAM\")"), std::string::npos);
    EXPECT_NE(launcher.find("sram_code_top_used()"), std::string::npos);
    EXPECT_NE(launcher.find("sram_code_pool_info(hw.sram_base_address, hw.sram_size"), std::string::npos);
    EXPECT_NE(launcher.find("(hw.sram_size - 0x40000 - sram_top_used)"), std::string::npos)
        << "the batch CB arena ends below the code pool";
}

// ---- 3. mock libscal.so child probes -----------------------------------------
namespace {

// Runs one child probe: fork/exec this binary with the mock libscal.so on
// LD_LIBRARY_PATH and the CI stub as GGML_GAUDI_FAKE, filtered to the child
// test; asserts clean exit and the child marker line.
void run_child(const char * mode) {
    const std::string exe = exe_path();
    ASSERT_FALSE(exe.empty());
    const char * old_lp = getenv("LD_LIBRARY_PATH");
    const std::string lp = std::string(GAUDI_MOCK_SCAL_DIR) + ":" + exe_dir() +
                           (old_lp != nullptr && old_lp[0] != '\0' ? std::string(":") + old_lp : std::string());

    char tmpl[]     = "/tmp/h1479-sram-XXXXXX";
    const int  lfd  = mkstemp(tmpl);
    ASSERT_GE(lfd, 0);
    close(lfd);
    const std::string log_path(tmpl);

    const pid_t pid = fork();
    ASSERT_GE(pid, 0);
    if (pid == 0) {
        // child: fresh process sees the mock libscal.so and the knob state
        env_writer::setenv("LD_LIBRARY_PATH", lp.c_str(), 1);
        env_writer::setenv("H1479_CHILD_MODE", mode, 1);
        const int out = open(log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (out >= 0) {
            dup2(out, STDOUT_FILENO);
            dup2(out, STDERR_FILENO);
            if (out > STDERR_FILENO) {
                close(out);
            }
        }
        char * const argv[] = { const_cast<char *>(exe.c_str()),
                                const_cast<char *>("--gtest_filter=SramCodePool.ChildProbe"),
                                const_cast<char *>("--gtest_color=no"), nullptr };
        execv(exe.c_str(), argv);
        _exit(127);
    }
    int status = 0;
    ASSERT_EQ(waitpid(pid, &status, 0), pid);
    const std::string out = read_file(log_path);
    unlink(log_path.c_str());
    ASSERT_TRUE(WIFEXITED(status)) << out;
    EXPECT_EQ(WEXITSTATUS(status), 0) << out;
    EXPECT_NE(out.find("[h1479-sram-child] executed"), std::string::npos) << out;
}

}  // namespace

TEST(SramCodePool, ChildWithMockScalKnobOnPoolPlansAllocatesAndExhausts) { run_child("knob_on"); }
TEST(SramCodePool, ChildWithMockScalKnobOffNeverQueriesOrAllocates) { run_child("knob_off"); }
TEST(SramCodePool, ChildWithMockScalLoaderFallsBackToHbmShared) { run_child("loader_on"); }
TEST(SramCodePool, ChildWithMockScalLoaderFallbackMatchesKnobOff) { run_child("loader_off"); }
TEST(SramCodePool, ChildWithMockScalLoaderGlobalHbmFallback) { run_child("loader_global"); }

// Child-only: skipped in the normal gate run; the parent reruns this binary
// with H1479_CHILD_MODE set.
TEST(SramCodePool, ChildProbe) {
    const char * mode_env = getenv("H1479_CHILD_MODE");
    if (mode_env == nullptr) {
        GTEST_SKIP() << "child-only probe (see run_child)";
    }
    const std::string mode(mode_env);

    env_writer::setenv("GGML_GAUDI_FAKE", (exe_dir() + "/libggml-gaudi-stub.so").c_str(), 1);
    env_writer::setenv("GGML_GAUDI_SCAL_OPERANDS", "1", 1);
    // the mock libscal has no PDMA/copy transport: keep the copy path on its
    // direct LIN_DMA route (the stub executes it); the pool logic under test
    // does not depend on the copy transport
    env_writer::setenv("GGML_GAUDI_SCAL_COPY", "0", 1);
    env_writer::unsetenv("GGML_GAUDI_KERNEL_POOL");
    if (mode == "knob_on" || mode == "loader_on" || mode == "loader_global") {
        env_writer::setenv("GGML_GAUDI_TPC_CODE_SRAM", "1", 1);
    } else {
        env_writer::setenv("GGML_GAUDI_TPC_CODE_SRAM", "0", 1);
    }
    if (mode == "loader_global") {
        env_writer::setenv("GGML_GAUDI_KERNEL_POOL", "global_hbm", 1);
    }
    ASSERT_TRUE(gaudi_hlthunk_load());
    // The backend's shim keeps its hlthunk_* wrappers hidden; the loaded CI
    // stub module exports them, so open/close the fake device through the
    // module the backend itself loaded (same pattern as test-gaudi-session).
    void * stub = dlopen(gaudi_hlthunk_loaded_path(), RTLD_NOLOAD | RTLD_NOW);
    ASSERT_NE(stub, nullptr);
    auto hl_open  = (int (*)(enum hlthunk_device_name, const char *)) dlsym(stub, "hlthunk_open");
    auto hl_close = (int (*)(int)) dlsym(stub, "hlthunk_close");
    ASSERT_NE(hl_open, nullptr);
    ASSERT_NE(hl_close, nullptr);
    const int fd = hl_open(HLTHUNK_DEVICE_GAUDI2, nullptr);
    ASSERT_GE(fd, 0);

    std::unique_ptr<scal_operands> ops = scal_operands::open(fd);
    ASSERT_NE(ops, nullptr) << "the mock libscal.so did not come up (LD_LIBRARY_PATH?)";
    const bool knob_on = mode == "knob_on" || mode == "loader_on" || mode == "loader_global";
    EXPECT_EQ(session_knobs::instance().tpc_code_sram(), knob_on) << "the child must see its knob state";
    hlthunk_session & sess = gaudi_session_for_fd(fd);

    auto * mock_set_sram   = (void (*)(uint32_t)) dlsym(RTLD_DEFAULT, "mock_scal_set_sram_size");
    auto * mock_query_cnt  = (uint32_t (*)()) dlsym(RTLD_DEFAULT, "mock_scal_sram_query_count");
    auto * mock_last_pool  = (uint32_t (*)()) dlsym(RTLD_DEFAULT, "mock_scal_last_pool");
    ASSERT_NE(mock_set_sram, nullptr);
    ASSERT_NE(mock_query_cnt, nullptr);
    ASSERT_NE(mock_last_pool, nullptr);

    if (mode == "knob_on") {
        mock_set_sram(kRealUsable);  // scal_get_sram_size: 48 MiB - the 2 KiB nop slot
        sram_code_pool_plan plan{};
        ASSERT_TRUE(ops->sram_code_pool_info(kRealSramBase, kRealSramSize, &plan));
        EXPECT_EQ(plan.base, 0x1000ffffffdfe000ull);
        EXPECT_EQ(plan.size, kSramCodePoolTarget);
        EXPECT_EQ(plan.data_bytes, (uint32_t) (plan.base - kRealSramBase));
        EXPECT_EQ(mock_query_cnt(), 1u) << "the Scal SRAM size query runs once and is cached";

        uint64_t va1 = 0, va2 = 0, va3 = 0;
        EXPECT_TRUE(ops->sram_code_alloc(kRealSramBase, kRealSramSize, 5424, &va1));
        EXPECT_EQ(va1, plan.base);
        EXPECT_TRUE(ops->sram_code_alloc(kRealSramBase, kRealSramSize, 38000, &va2));
        EXPECT_EQ(va2, plan.base + 0x2000);
        EXPECT_TRUE(ops->sram_code_alloc(kRealSramBase, kRealSramSize, 0x2000, &va3));
        EXPECT_EQ(va3, plan.base + 0xC000);
        EXPECT_EQ(mock_query_cnt(), 1u) << "allocations reuse the cached plan";
        // an oversized request falls back without consuming capacity
        uint64_t bad = 7;
        EXPECT_FALSE(ops->sram_code_alloc(kRealSramBase, kRealSramSize, plan.size, &bad));
        EXPECT_EQ(bad, 0u);
        EXPECT_TRUE(ops->sram_code_alloc(kRealSramBase, kRealSramSize, 0x2000, &bad));
        EXPECT_EQ(bad, plan.base + 0xE000);
        // exhaust the rest of the pool: every later request is refused
        uint32_t used = 0x10000u;
        while (used + 0x2000u <= plan.size) {
            uint64_t v = 0;
            ASSERT_TRUE(ops->sram_code_alloc(kRealSramBase, kRealSramSize, 0x2000, &v));
            EXPECT_GE(v, plan.base);
            EXPECT_LT((uint32_t) (v - plan.base) + 0x2000u, plan.size + 1u);
            used += 0x2000u;
        }
        uint64_t v = 99;
        EXPECT_FALSE(ops->sram_code_alloc(kRealSramBase, kRealSramSize, 0x2000, &v));
        EXPECT_EQ(v, 0u);
    } else if (mode == "knob_off") {
        // the knob-off path never queries the Scal SRAM size and never allocates
        const uint32_t before = mock_query_cnt();
        sram_code_pool_plan plan{};
        EXPECT_FALSE(ops->sram_code_pool_info(kRealSramBase, kRealSramSize, &plan));
        EXPECT_EQ(plan.base, 0u);
        uint64_t va = 5;
        EXPECT_FALSE(ops->sram_code_alloc(kRealSramBase, kRealSramSize, 4096, &va));
        EXPECT_EQ(va, 0u);
        EXPECT_EQ(mock_query_cnt(), before) << "knob off: scal_get_sram_size is never called";
    } else {
        // loader modes: the CI stub reports a 1 MiB SRAM aperture, too small
        // for a pool, so the production loader must fall back to today's
        // placement (hbm_shared, or global_hbm with GGML_GAUDI_KERNEL_POOL)
        // whether the knob is on or off.
        char tmpl[] = "/tmp/h1479-elf-XXXXXX";
        ASSERT_NE(mkdtemp(tmpl), nullptr);
        const std::string dir(tmpl);
        const std::vector<uint8_t> elf = make_probe_elf();
        {
            std::ofstream f(dir + "/probe_test_gaudi2.o", std::ios::binary);
            ASSERT_TRUE(f.good());
            f.write((const char *) elf.data(), (std::streamsize) elf.size());
        }
        env_writer::setenv("GGML_GAUDI_KERNEL_PATH", dir.c_str(), 1);
        ASSERT_FALSE(ops->sram_code_pool_info(sess.hw_ip().sram_base_address, sess.hw_ip().sram_size,
                                              nullptr))
            << "the stub's 1 MiB SRAM cannot hold a code pool";

        kernel_loader &      kl = gaudi_kernel_loader_for(sess);
        const loaded_kernel * k = kl.get("probe_test");
        ASSERT_NE(k, nullptr);
        ASSERT_NE(k->device_addr, 0u);
        EXPECT_EQ(k->size, 512u);
        const std::string want = mode == "loader_global" ? "global_hbm" : "hbm_shared";
        EXPECT_STREQ(k->pool_name, want.c_str());
        EXPECT_NE(k->core_addr, 0u);
        if (knob_on) {
            // the knob-on path queried the Scal size once before falling back
            EXPECT_EQ(mock_query_cnt(), 1u);
        } else {
            EXPECT_EQ(mock_query_cnt(), 0u);
        }
        // the mock records which scal pool the loader's allocation came from
        // (1 = global_hbm, 2 = hbm_shared)
        EXPECT_EQ(mock_last_pool(), want == "global_hbm" ? 1u : 2u);
        unlink((dir + "/probe_test_gaudi2.o").c_str());
        rmdir(dir.c_str());
    }

    gaudi_session_release(fd);
    ops.reset();
    hl_close(fd);
    printf("[h1479-sram-child] executed mode=%s\n", mode.c_str());
    fflush(stdout);
}
