// kernels/tests/elf_extract_test.cpp — ExtractTpcBinaryFromElf over the
// built kernel ELFs (design-notes §9.5, Container-B row). This is the exact
// artifact path the H3 hlthunk loader consumes: ELF → TPC binary → device
// upload. Validates the vendored tpc_elf_api.hpp against real tpc-clang
// output of the pinned 1.24.2 toolchain.

#include <cstdlib>
#include <gtest/gtest.h>

#include <cstdio>
#include <string>
#include <vector>

#include "../../vendor/tpc_elf_api.hpp"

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

void check_elf(const char * path) {
    const auto elf = read_file(path);
    ASSERT_FALSE(elf.empty()) << "cannot read " << path << " (kernel not built?)";

    void *    binary     = nullptr;
    uint32_t  binary_len = 0;
    ASSERT_EQ(TpcElfTools::ExtractTpcBinaryFromElf(elf.data(), (uint32_t) elf.size(), binary, binary_len),
              TpcElfTools::TPC_ELF_SUCCESS);
    ASSERT_NE(binary, nullptr);
    ASSERT_GT(binary_len, 0u) << "empty TPC binary in " << path;

    TpcElfTools::TPCProgramHeader header = {};
    ASSERT_EQ(TpcElfTools::ExtractTpcProgramHeaderFromElf(elf.data(), (uint32_t) elf.size(), header),
              TpcElfTools::TPC_ELF_SUCCESS);

    // header sanity. NOTE: the vendored tpc_elf_api.hpp is the archived
    // G1-era layout (SynapseAI_Core) — its flag bitfields do NOT match
    // current tpc-clang (v20) ELFs (e.g. mmioUse reads a G2-reserved bit).
    // H3 must reconcile the header layout against the 1.24.2 reader before
    // the loader honors any flag; here we only assert version readability
    // and log the raw flags.
    printf("%s: tpc binary %u bytes, header version %u (G1-layout flags: "
           "specialFunctionUsed=%d printfUsed=%d lockUnlock=%d mmioUse=%d "
           "rmwStore=%u scalarLoad=%u)\n",
           path, binary_len, header.version, (int) header.specialFunctionUsed, (int) header.printfUsed,
           (int) header.lockUnlock, (int) header.mmioUse, (unsigned) header.rmwStore,
           (unsigned) header.scalarLoad);
    EXPECT_GT(header.version, 0u) << path;
}

}  // namespace

// ELF paths come from kernels/CMakeLists.txt (GAUDI_KERNEL_ELF_DIR compile
// definition pointing at the kernels build dir).
TEST(TpcElfExtract, AddF32)    { check_elf(GAUDI_KERNEL_ELF_DIR "/add_f32_gaudi2.o"); }
TEST(TpcElfExtract, GemvF32)   { check_elf(GAUDI_KERNEL_ELF_DIR "/gemv_f32_gaudi2.o"); }
TEST(TpcElfExtract, GemvBf16)  { check_elf(GAUDI_KERNEL_ELF_DIR "/gemv_bf16_gaudi2.o"); }

TEST(TpcElfExtract, RejectsGarbage) {
    unsigned char junk[64] = {1, 2, 3, 4};
    void *        binary   = nullptr;
    uint32_t      len      = 0;
    EXPECT_NE(TpcElfTools::ExtractTpcBinaryFromElf(junk, sizeof(junk), binary, len),
              TpcElfTools::TPC_ELF_SUCCESS);
}
