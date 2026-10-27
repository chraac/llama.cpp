// kernels/tests/elf_extract_test.cpp — the H3 loader's artifact path over the
// built kernel ELFs (design-notes §9.5, Container-B row): the MIT-clean
// gaudi-tpc-elf decoder (v20: header == .tpc_metadata section, established
// empirically 2026-10-23) cross-checked against the 1.24.2 libTpcElfReader
// oracle on the same bytes. Validates against real tpc-clang output of the
// pinned toolchain.

#include <cstdlib>
#include <gtest/gtest.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../../gaudi-tpc-elf.h"
// vendored probe header: it pulls in the proprietary gc_interface.h, whose
// anonymous structs trip -Wpedantic; suppress at the include, keep vendor verbatim
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#endif
#include "../../vendor/tpc_elf_api.hpp"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace {

std::vector<unsigned char> read_file(const char * path) {
    FILE * f = fopen(path, "rb");
    if (f == nullptr) {
        return {};
    }
    fseek(f, 0, SEEK_END);
    const long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<unsigned char> buf(size);
    if (fread(buf.data(), 1, size, f) != (size_t) size) {
        buf.clear();
    }
    fclose(f);
    return buf;
}

void check_elf(const char * path, bool expect_special_function) {
    const auto elf = read_file(path);
    ASSERT_FALSE(elf.empty()) << "cannot read " << path << " (kernel not built?)";

    // oracle: the 1.24.2 reader .so
    void *    oracle_binary = nullptr;
    uint32_t  oracle_len    = 0;
    ASSERT_EQ(TpcElfTools::ExtractTpcBinaryFromElf(elf.data(), (uint32_t) elf.size(), oracle_binary, oracle_len),
              TpcElfTools::TPC_ELF_SUCCESS);
    ASSERT_GT(oracle_len, 0u) << "empty TPC binary in " << path;

    TpcElfTools::TPCProgramHeader oracle_header = {};
    ASSERT_EQ(TpcElfTools::ExtractTpcProgramHeaderFromElf(elf.data(), (uint32_t) elf.size(), oracle_header),
              TpcElfTools::TPC_ELF_SUCCESS);

    // ours: MIT-clean decoder (v20)
    ggml::gaudi::tpc_elf kernel;
    std::string          error;
    ASSERT_TRUE(ggml::gaudi::load_tpc_elf(elf.data(), elf.size(), kernel, error)) << error;

    // binary: identical view of the uploadable TPC code
    EXPECT_EQ(kernel.tpc_binary_size, oracle_len) << path;
    ASSERT_EQ(memcmp(kernel.tpc_binary, oracle_binary, oracle_len), 0) << path;

    // header: the .so copies .tpc_metadata verbatim, so the full struct must
    // be byte-identical to our raw view (the reconciliation proof)
    ASSERT_EQ(sizeof(oracle_header), sizeof(kernel.header.raw));
    EXPECT_EQ(memcmp(kernel.header.raw, &oracle_header, sizeof(kernel.header.raw)), 0) << path;

    // decoded v20 fields
    EXPECT_EQ(kernel.header.version(), 20u) << path;
    EXPECT_EQ(kernel.header.march(), ggml::gaudi::tpc_program_header_v20::march_gaudi2) << path;
    EXPECT_EQ(kernel.header.special_function_used(), expect_special_function) << path;
    EXPECT_FALSE(kernel.header.mmio_use()) << path;  // safe-default by construction
    EXPECT_NE(kernel.kernel_name.find("gaudi2"), std::string::npos) << path;

    printf("%s: %s — binary %u bytes, v20 header (version=%u march=%u sf=%d)\n", path, kernel.kernel_name.c_str(),
           kernel.tpc_binary_size, kernel.header.version(), kernel.header.march(),
           (int) kernel.header.special_function_used());
}

}  // namespace

// ELF paths come from kernels/CMakeLists.txt (GAUDI_KERNEL_ELF_DIR compile
// definition pointing at the kernels build dir); the bool is the expected
// special-function flag (the gemv kernels use reduce_add, add does not).
TEST(TpcElfExtract, AddF32)    { check_elf(GAUDI_KERNEL_ELF_DIR "/add_f32_gaudi2.o", false); }
TEST(TpcElfExtract, GemvF32)   { check_elf(GAUDI_KERNEL_ELF_DIR "/gemv_f32_gaudi2.o", true); }
TEST(TpcElfExtract, GemvBf16)  { check_elf(GAUDI_KERNEL_ELF_DIR "/gemv_bf16_gaudi2.o", true); }

TEST(TpcElfExtract, RejectsGarbage) {
    unsigned char junk[64] = {1, 2, 3, 4};
    void *        binary   = nullptr;
    uint32_t      len      = 0;
    EXPECT_NE(TpcElfTools::ExtractTpcBinaryFromElf(junk, sizeof(junk), binary, len),
              TpcElfTools::TPC_ELF_SUCCESS);

    ggml::gaudi::tpc_elf kernel;
    std::string          error;
    EXPECT_FALSE(ggml::gaudi::load_tpc_elf(junk, sizeof(junk), kernel, error)) << "decoder accepted garbage";
}
