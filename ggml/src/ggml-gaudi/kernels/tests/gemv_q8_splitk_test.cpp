// kernels/tests/gemv_q8_splitk_test.cpp — K22 golden test: the split-K Q8 GEMV
// plus its partial reduce must reproduce the plain GEMV.
//
// The card caught a real bug here that the mock could not (the mock computes the
// same slicing on the host and passed 296/296 while every device shape failed),
// so this case exists to make the sim the first oracle again: it builds the same
// repacked planes as gemv_q8_0_test, runs gemv_q8_0_lanes_splitk4 into an
// {N, S, n} partial plane, runs reduce_splitk over it, and compares the result
// with the plain integer-dot reference.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_Q8_SPLITK;
// K44: the column-tiled split-K bodies. tok1 is the control (the shipped K2
// body plus the tile scaffolding), tok2 the shipping candidate.
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK1;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2;
// h82: the tok2 body with the K21 walker on the weight index (own ELF).
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2_DIET;
// h100: the tok2 diet body with the K21 walker on the activation index (own ELF).
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2_ADIET;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_REDUCE_SPLITK;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;
using ggml::gaudi::simtest::sim_act_slack_bytes;

namespace {

uint16_t f16_bits_for(uint32_t i) {
    switch (i % 3) {
        case 0: return 0x3800;  // 0.5
        case 1: return 0x3C00;  // 1.0
        default: return 0x3E00;  // 1.5
    }
}

float f16_value(uint32_t i) {
    switch (i % 3) {
        case 0: return 0.5f;
        case 1: return 1.0f;
        default: return 1.5f;
    }
}

uint64_t pos_of_row(uint64_t loc) {
    return 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
}

// `splitk_kernel` selects the body under test; K44's tile shares the geometry
// and partial plane, so only the ELF differs.
void run_splitk_case(uint64_t k, uint64_t n, uint64_t nc = 1,
                     uint32_t splitk_kernel = GGML_GAUDI2_KERNEL_Q8_SPLITK) {
    const uint64_t S     = 4;
    const uint64_t nb    = k / 32;
    const uint64_t n_pad = (n + 255) / 256 * 256;

    SimTensor xq_t({k, nc}, tpc_lib_api::DATA_I8, sim_act_slack_bytes());
    SimTensor xd_t({nb, nc}, tpc_lib_api::DATA_F32);
    SimTensor wq_t({k * n_pad}, tpc_lib_api::DATA_I8);
    SimTensor wd_t({n_pad, nb}, tpc_lib_api::DATA_F16);
    SimTensor pt_t({n, S, nc}, tpc_lib_api::DATA_F32);
    SimTensor o_t({n, nc}, tpc_lib_api::DATA_F32);

    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t kk = 0; kk < k; kk++) {
            xq_t.i8()[c * k + kk] = (int8_t) (((kk * 7 + 11 + c * 5) % 61) - 30);
        }
        for (uint64_t b = 0; b < nb; b++) {
            xd_t.f32()[c * nb + b] = f16_value(b + c + 1);
        }
    }

    std::vector<int> qw((size_t) k * n);
    for (uint64_t row = 0; row < n; row++) {
        for (uint64_t kk = 0; kk < k; kk++) {
            qw[(size_t) row * k + kk] = (int) (((row * 3 + kk * 5) % 121) - 60);
        }
    }
    for (uint64_t row = 0; row < n; row++) {
        const uint64_t blk = row / 256;
        const uint64_t pos = pos_of_row(row % 256);
        for (uint64_t b = 0; b < nb; b++) {
            wd_t.bf16()[b * n_pad + row] = f16_bits_for(row + b);
            for (uint64_t kk = 0; kk < 32; kk++) {
                wq_t.i8()[(size_t) (b * 32 + kk) * n_pad + blk * 256 + pos] =
                    (int8_t) qw[(size_t) row * k + b * 32 + kk];
            }
        }
    }

    std::vector<double> ref(n * nc, 0.0);
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t row = 0; row < n; row++) {
            double acc = 0.0;
            for (uint64_t b = 0; b < nb; b++) {
                int32_t isum = 0;
                for (uint64_t kk = 0; kk < 32; kk++) {
                    isum += qw[(size_t) row * k + b * 32 + kk] * (int) xq_t.i8()[c * k + b * 32 + kk];
                }
                acc += (double) isum * (double) f16_value(row + b) * (double) xd_t.f32()[c * nb + b];
            }
            ref[c * n + row] = acc;
        }
    }

    // 1) split-K: partials
    {
        SimHarness h;
        h.in_defs.inputTensorNr = 4;
        h.load_tensor(&h.in_defs.inputTensors[0], xq_t);
        h.load_tensor(&h.in_defs.inputTensors[1], xd_t);
        h.load_tensor(&h.in_defs.inputTensors[2], wq_t);
        h.load_tensor(&h.in_defs.inputTensors[3], wd_t);
        h.in_defs.outputTensorNr = 1;
        h.load_tensor(&h.in_defs.outputTensors[0], pt_t);

        ASSERT_EQ(h.instantiate(splitk_kernel), tpc_lib_api::GLUE_SUCCESS);

        std::vector<tpc_tests::TensorDesc2> descs = { xq_t.descriptor(), xd_t.descriptor(),
                                                      wq_t.descriptor(), wd_t.descriptor(),
                                                      pt_t.descriptor() };
        h.run(descs);
    }

    // 2) reduce: partials -> out
    {
        SimHarness h;
        h.in_defs.inputTensorNr = 1;
        h.load_tensor(&h.in_defs.inputTensors[0], pt_t);
        h.in_defs.outputTensorNr = 1;
        h.load_tensor(&h.in_defs.outputTensors[0], o_t);

        ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_REDUCE_SPLITK), tpc_lib_api::GLUE_SUCCESS);

        std::vector<tpc_tests::TensorDesc2> descs = { pt_t.descriptor(), o_t.descriptor() };
        h.run(descs);
    }

    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t row = 0; row < n; row++) {
            EXPECT_NEAR(o_t.f32()[c * n + row], ref[c * n + row],
                        1e-5 * std::fabs(ref[c * n + row]) + 1e-2)
                << "column " << c << " row " << row;
        }
    }
}

// h100 (h79 rule): the blob a glue id actually carries. instantiate() runs the
// glue's own copy_elf(), so the returned bytes are exactly what RunSimulation
// would execute for that id -- the registration is what is under test, not the
// source file on disk.
std::vector<unsigned char> glue_blob(uint32_t kernel) {
    SimTensor xq_t({32, 1}, tpc_lib_api::DATA_I8, sim_act_slack_bytes());
    SimTensor xd_t({1, 1}, tpc_lib_api::DATA_F32);
    SimTensor wq_t({32 * 256}, tpc_lib_api::DATA_I8);
    SimTensor wd_t({256, 1}, tpc_lib_api::DATA_F16);
    SimTensor pt_t({256, 4, 1}, tpc_lib_api::DATA_F32);

    SimHarness h;
    h.in_defs.inputTensorNr = 4;
    h.load_tensor(&h.in_defs.inputTensors[0], xq_t);
    h.load_tensor(&h.in_defs.inputTensors[1], xd_t);
    h.load_tensor(&h.in_defs.inputTensors[2], wq_t);
    h.load_tensor(&h.in_defs.inputTensors[3], wd_t);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], pt_t);

    EXPECT_EQ(h.instantiate(kernel), tpc_lib_api::GLUE_SUCCESS);
    const unsigned char * p = (const unsigned char *) h.out_defs.kernel.kernelElf;
    return std::vector<unsigned char>(p, p + h.out_defs.kernel.elfSize);
}

}  // namespace

TEST(GemvQ8SplitkGaudi2, K32N256)     { run_splitk_case(32, 256); }
TEST(GemvQ8SplitkGaudi2, K64N512)     { run_splitk_case(64, 512); }
// tail: N is not a 256 multiple, so the last block's partial stores are predicated
TEST(GemvQ8SplitkGaudi2, K96N300Tail) { run_splitk_case(96, 300); }
// columns: partials are {N, S, n}
TEST(GemvQ8SplitkGaudi2, K64N300T3)   { run_splitk_case(64, 300, 3); }
// the decode shape: one row block
TEST(GemvQ8SplitkGaudi2, K256N16)     { run_splitk_case(256, 16); }

// K44: the split-K column tile. Same partials as K2 (the tile is internal to
// the nest), and the last tile is short whenever nc % K2_TOK != 0 -- nc=3 with
// T=2, nc=5 with T=2 and nc=1 with T=2 are the clamp/predicate cases.
TEST(GemvQ8SplitkGaudi2, Tok1K64N300T3) { run_splitk_case(64, 300, 3, GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK1); }
TEST(GemvQ8SplitkGaudi2, Tok1K64N512T1) { run_splitk_case(64, 512, 1, GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK1); }
TEST(GemvQ8SplitkGaudi2, Tok2K64N300T3) { run_splitk_case(64, 300, 3, GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2); }
TEST(GemvQ8SplitkGaudi2, Tok2K64N300T5) { run_splitk_case(64, 300, 5, GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2); }
TEST(GemvQ8SplitkGaudi2, Tok2K64N512T1) { run_splitk_case(64, 512, 1, GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2); }
TEST(GemvQ8SplitkGaudi2, Tok2K32N256T2) { run_splitk_case(32, 256, 2, GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2); }

// h82: the same geometry with the walked weight index. The walker only changes
// how each load's coordinate is formed, so the partials must be exact against
// the same reference -- and the multi-block cases (K64/K96, nb=2/3) are what
// prove the walker re-initializes per b block instead of running off the row.
TEST(GemvQ8SplitkGaudi2, DietK64N300T3)   { run_splitk_case(64, 300, 3, GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2_DIET); }
TEST(GemvQ8SplitkGaudi2, DietK64N512T1)   { run_splitk_case(64, 512, 1, GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2_DIET); }
TEST(GemvQ8SplitkGaudi2, DietK96N300Tail) { run_splitk_case(96, 300, 1, GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2_DIET); }
TEST(GemvQ8SplitkGaudi2, DietK256N16)     { run_splitk_case(256, 16, 1, GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2_DIET); }

// h100: the activation-side K21 walker (h99's variant, own ELF). It advances
// dim0 by 2 per j step inside each 32-element block, so the load-bearing shape
// is several blocks (K=256 -> nb=8, the full 32-element chain walked 8 times)
// with more than one column and a non-256-multiple N (masked tail store).
// Any mismatch here is a walker bug, not numeric noise: the reorder is exact.
TEST(GemvQ8SplitkGaudi2, AdietK256N300T3) { run_splitk_case(256, 300, 3, GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2_ADIET); }
// same shape as the shipped diet's tail control (nb=2, N not a 256 multiple)
TEST(GemvQ8SplitkGaudi2, AdietK64N300Tail) { run_splitk_case(64, 300, 1, GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2_ADIET); }
// the exact geometry of the existing DietK64N512T1 case, so the pair is direct
TEST(GemvQ8SplitkGaudi2, AdietK64N512T1) { run_splitk_case(64, 512, 1, GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2_ADIET); }

// h100 (h79 blob-identity proof): the new cases above are only meaningful if the
// ADIET id resolves to the activation-walker ELF and not to the shipped diet.
// copy_elf() copies the registered blob verbatim, and `_binary___<k>_o_start/end`
// is the whole `.<k>.o` file (the objcopy -I binary wrap), so these three
// comparisons pin the registration: adiet == its own .o, diet == its own .o,
// and adiet != diet.
// h100 (h79 blob-identity proof): the new cases above are only meaningful if the
// ADIET id resolves to the activation-walker ELF and not to the shipped diet.
// The objcopy symbols are reached through dlsym, NOT a direct extern: a direct
// reference from this executable turns them into size-0 copy relocations that
// interpose on the glue .so's own definitions, which zeroes blobs[52]/[55] and
// makes every Diet/Adiet sim case abort with "march parameter doesn't match"
// (the linker warns "type and size of dynamic symbol ... are not defined").
TEST(GemvQ8SplitkGaudi2, AdietBlobIdentity) {
    const std::vector<unsigned char> adiet = glue_blob(GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2_ADIET);
    const std::vector<unsigned char> diet  = glue_blob(GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2_DIET);

    auto sym = [](const char * n) { return (const unsigned char *) dlsym(RTLD_DEFAULT, n); };

    const unsigned char * adiet_start = sym("_binary___gemv_q8_0_lanes_splitk4_tok2_adiet_gaudi2_o_start");
    const unsigned char * adiet_end   = sym("_binary___gemv_q8_0_lanes_splitk4_tok2_adiet_gaudi2_o_end");
    ASSERT_NE(adiet_start, nullptr) << "adiet .o symbols not found in the glue .so";
    ASSERT_NE(adiet_end, nullptr);
    const size_t adiet_len = (size_t) (adiet_end - adiet_start);
    ASSERT_EQ(adiet.size(), adiet_len) << "ADIET id did not resolve to adiet's .o";
    EXPECT_EQ(memcmp(adiet.data(), adiet_start, adiet_len), 0);

    const unsigned char * diet_start = sym("_binary___gemv_q8_0_lanes_splitk4_tok2_diet_gaudi2_o_start");
    const unsigned char * diet_end   = sym("_binary___gemv_q8_0_lanes_splitk4_tok2_diet_gaudi2_o_end");
    ASSERT_NE(diet_start, nullptr) << "diet .o symbols not found in the glue .so";
    ASSERT_NE(diet_end, nullptr);
    const size_t diet_len = (size_t) (diet_end - diet_start);
    ASSERT_EQ(diet.size(), diet_len) << "DIET id did not resolve to diet's .o";
    EXPECT_EQ(memcmp(diet.data(), diet_start, diet_len), 0);

    EXPECT_TRUE(adiet.size() != diet.size() || memcmp(adiet.data(), diet.data(), adiet.size()) != 0)
        << "adiet and diet are the same blob -- the new cases would run the old body";
}
