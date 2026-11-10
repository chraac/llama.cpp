// kernels/tests/gemv_q8_0_lanes_tok4_bc_test.cpp — h156/W-D: simulator oracle
// for gemv_q8_0_lanes_tok4_bc_gaudi2, the 4-column q8_0 prefill tile whose
// activation bytes are minted from packed 4-byte loads (the h155 W-A chain)
// instead of one scalar load per byte per column.
//
// Same fixture as the tile cases in tests/gemv_q8_0_test.cpp — the repacked
// weight planes, the 7-bit signed activation, exact fp16 scales — with ONE
// difference: x_q is a DATA_I32 tensor of {K/4, n}, because the kernel reads the
// activation as an i32 view and lets the descriptor's 4-byte element size
// deliver a whole packed word per load. The raw bytes are filled exactly as the
// i8 fixture fills them, so word w of a column is [x[4w], x[4w+1], x[4w+2],
// x[4w+3]] (little endian) and the shuffle's byte j is x[4w+j].
//
// The body is arithmetically identical to the shipped tile (same int32 MAC
// chain, same block convert, same accumulation order), and every scale here is
// an exact fp16 value (0.5 / 1.0 / 1.5), so the reference agrees bit-for-bit:
// there is no tolerance to argue about.
//
// Cases are the shipped tile's (gemv_q8_0_test.cpp): nc 5/7/9 put the last
// tile in its short form, N=300 puts the last row block in its tail, and nc=1
// covers the fully clamped tile.

#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0_TOK4_BC;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

uint16_t f16_bits_0_5() { return 0x3800; }  // 0.5
uint16_t f16_bits_1_0() { return 0x3C00; }  // 1.0
uint16_t f16_bits_1_5() { return 0x3E00; }  // 1.5

float f16_value(uint32_t i) {
    switch (i % 3) {
        case 0: return 0.5f;
        case 1: return 1.0f;
        default: return 1.5f;
    }
}

uint16_t f16_bits_for_value(uint32_t i) {
    switch (i % 3) {
        case 0: return f16_bits_0_5();
        case 1: return f16_bits_1_0();
        default: return f16_bits_1_5();
    }
}

// weight-window byte that the x2 MAC deinterleaves back to accumulator lane
// `loc`: lane L <- 4*(L&63) + 2*((L>>7)&1) + ((L>>6)&1)
uint64_t pos_of_row(uint64_t loc) {
    return 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
}

void run_tok4_bc_case(uint64_t k, uint64_t n, uint64_t nc = 4) {
    ASSERT_EQ(k % 32, 0u);
    const uint64_t nb    = k / 32;
    const uint64_t n_pad = (n + 255) / 256 * 256;

    // x_q is the same K-byte-per-column activation, declared as an i32 view:
    // dim0 = K/4 words, 4-byte elements, column stride = K bytes.
    SimTensor xq_t({k / 4, nc}, tpc_lib_api::DATA_I32);
    SimTensor xd_t({nb, nc}, tpc_lib_api::DATA_F32);
    SimTensor wq_t({k * n_pad}, tpc_lib_api::DATA_I8);
    SimTensor wd_t({n_pad, nb}, tpc_lib_api::DATA_F16);
    SimTensor o_t({n, nc}, tpc_lib_api::DATA_F32);

    // activation: 7-bit signed, varying per element and per column. The raw
    // bytes go in exactly as the i8 fixture fills them; word w = bytes
    // [x[4w] .. x[4w+3]].
    std::vector<int8_t> xq(k * nc);
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t kk = 0; kk < k; kk++) {
            xq[c * k + kk] = (int8_t) (((kk * 7 + 11 + c * 5) % 61) - 30);
        }
        std::memcpy(xq_t.u8() + c * k, xq.data() + c * k, k);
        for (uint64_t b = 0; b < nb; b++) {
            xd_t.f32()[c * nb + b] = f16_value(b + c + 1);
        }
    }

    // weights in [-60, 60] per (row, k), same fill as the shipped fixture
    std::vector<int> qw((size_t) k * n);
    for (uint64_t row = 0; row < n; row++) {
        for (uint64_t kk = 0; kk < k; kk++) {
            qw[(size_t) row * k + kk] = (int) (((row * 3 + kk * 5) % 121) - 60);
        }
    }

    for (uint64_t row = 0; row < n; row++) {
        const uint64_t blk = row / 256;
        const uint64_t loc = row % 256;
        const uint64_t pos = pos_of_row(loc);
        for (uint64_t b = 0; b < nb; b++) {
            // w_d: natural row order, block-major
            wd_t.bf16()[b * n_pad + row] = f16_bits_for_value(row + b);
            for (uint64_t kk = 0; kk < 32; kk++) {
                wq_t.i8()[(size_t) (b * 32 + kk) * n_pad + blk * 256 + pos] =
                    (int8_t) qw[(size_t) row * k + b * 32 + kk];
            }
        }
    }

    // reference: the exact integer dot, then the block scales in double; every
    // term is an exact dyadic value here, so this is bit-for-bit reproducible
    std::vector<double> ref(n * nc, 0.0);
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t row = 0; row < n; row++) {
            double acc = 0.0;
            for (uint64_t b = 0; b < nb; b++) {
                int32_t isum = 0;
                for (uint64_t kk = 0; kk < 32; kk++) {
                    isum += qw[(size_t) row * k + b * 32 + kk] * (int) xq[c * k + b * 32 + kk];
                }
                acc += (double) isum * (double) f16_value(row + b) * (double) xd_t.f32()[c * nb + b];
            }
            ref[c * n + row] = acc;
        }
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 4;
    h.load_tensor(&h.in_defs.inputTensors[0], xq_t);
    h.load_tensor(&h.in_defs.inputTensors[1], xd_t);
    h.load_tensor(&h.in_defs.inputTensors[2], wq_t);
    h.load_tensor(&h.in_defs.inputTensors[3], wd_t);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o_t);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GEMV_Q8_0_TOK4_BC), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { xq_t.descriptor(), xd_t.descriptor(), wq_t.descriptor(),
                                                  wd_t.descriptor(), o_t.descriptor() };
    h.run(descs);

    // exact: the int32 accumulator is exact and every scale is a dyadic value
    int bad = 0;
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t row = 0; row < n; row++) {
            const double want = ref[c * n + row];
            const double got  = (double) o_t.f32()[c * n + row];
            if (got != want) {
                bad++;
                if (bad <= 16) {
                    printf("[tok4-bc] column %llu row %llu: got %.17g want %.17g\n",
                           (unsigned long long) c, (unsigned long long) row, got, want);
                }
            }
        }
    }
    EXPECT_EQ(bad, 0) << "packed-broadcast tile differs from the CPU reference";
}

}  // namespace

TEST(GemvQ8_0Tok4BcGaudi2, K32N256T4)  { run_tok4_bc_case(32, 256, 4); }
TEST(GemvQ8_0Tok4BcGaudi2, K64N512T8)  { run_tok4_bc_case(64, 512, 8); }
TEST(GemvQ8_0Tok4BcGaudi2, K64N300T5)  { run_tok4_bc_case(64, 300, 5); }
TEST(GemvQ8_0Tok4BcGaudi2, K96N512T7)  { run_tok4_bc_case(96, 512, 7); }
TEST(GemvQ8_0Tok4BcGaudi2, K96N300T9)  { run_tok4_bc_case(96, 300, 9); }
TEST(GemvQ8_0Tok4BcGaudi2, K64N300T1)  { run_tok4_bc_case(64, 300, 1); }
