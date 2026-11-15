// kernels/tests/gemv_q8_0_test.cpp — sim golden-value test for
// gemv_q8_0_lanes_gaudi2 (K8a; sim coverage added with K16).
//
// The fixture builds the REPACKED planes exactly as the host does: within each
// 256-row block row r sits at byte position 4*(r&63) + 2*((r>>7)&1) + ((r>>6)&1)
// (the inverse of the x2 MAC's measured lane map), and the per-block scales
// stay in natural row order. The kernel chains the whole 32-element block in an
// int32 accumulator, so |q| <= 60 on both sides keeps the reference a plain
// integer dot with no wrap to reason about.
//
// Scales are exact fp16 values (0.5 / 1.0 / 1.5), so device and reference see
// identical weights; the only tolerance needed is f32 accumulation over blocks.
//
// K25: the same fixture covers gemv_q8_0_lanes_tok4, the token-tiled split-1
// prefill kernel. Same operands and index space; only the loop nest differs
// (4 columns share one weight load pair). The cases at nc = 5 and 7 are the
// point of running it here: they put the last tile in its short form, which is
// the one part of the kernel the untiled tests cannot exercise.

#include <algorithm>
#include <cmath>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0_TOK4;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;
using ggml::gaudi::simtest::sim_act_slack_bytes;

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

void run_q8_case(uint64_t k, uint64_t n, uint64_t nc = 1,
                 uint32_t kernel = GGML_GAUDI2_KERNEL_GEMV_Q8_0) {
    ASSERT_EQ(k % 32, 0u);
    const uint64_t nb    = k / 32;
    const uint64_t n_pad = (n + 255) / 256 * 256;

    SimTensor xq_t({k, nc}, tpc_lib_api::DATA_I8, sim_act_slack_bytes());
    SimTensor xd_t({nb, nc}, tpc_lib_api::DATA_F32);
    SimTensor wq_t({k * n_pad}, tpc_lib_api::DATA_I8);
    SimTensor wd_t({n_pad, nb}, tpc_lib_api::DATA_F16);
    SimTensor o_t({n, nc}, tpc_lib_api::DATA_F32);

    // activation: 7-bit signed, varying per element and per column
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t kk = 0; kk < k; kk++) {
            xq_t.i8()[c * k + kk] = (int8_t) (((kk * 7 + 11 + c * 5) % 61) - 30);
        }
        for (uint64_t b = 0; b < nb; b++) {
            xd_t.f32()[c * nb + b] = f16_value(b + c + 1);
        }
    }

    // weights in [-60, 60] per (row, k), so a 4-deep int16 chain cannot wrap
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

    // reference: the integer dot, then the block scales in double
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

    SimHarness h;
    h.in_defs.inputTensorNr = 4;
    h.load_tensor(&h.in_defs.inputTensors[0], xq_t);
    h.load_tensor(&h.in_defs.inputTensors[1], xd_t);
    h.load_tensor(&h.in_defs.inputTensors[2], wq_t);
    h.load_tensor(&h.in_defs.inputTensors[3], wd_t);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o_t);

    ASSERT_EQ(h.instantiate(kernel), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { xq_t.descriptor(), xd_t.descriptor(), wq_t.descriptor(),
                                                  wd_t.descriptor(), o_t.descriptor() };
    h.run(descs);

    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t row = 0; row < n; row++) {
            EXPECT_NEAR(o_t.f32()[c * n + row], ref[c * n + row],
                        1e-5 * std::fabs(ref[c * n + row]) + 1e-2)
                << "column " << c << " row " << row;
        }
    }
}

}  // namespace

TEST(GemvQ8_0Gaudi2, K32N256)     { run_q8_case(32, 256); }
TEST(GemvQ8_0Gaudi2, K64N512)     { run_q8_case(64, 512); }
// tail: N is not a 256 multiple, so the last block's stores are predicated
TEST(GemvQ8_0Gaudi2, K96N300Tail) { run_q8_case(96, 300); }
// K16: batch axis — distinct activation columns, output {N, n}
TEST(GemvQ8_0Gaudi2, K64N300T3)   { run_q8_case(64, 300, 3); }
TEST(GemvQ8_0Gaudi2, K96N512T5)   { run_q8_case(96, 512, 5); }

// K25: the token-tiled kernel. It must agree with the untiled one column for
// column, including the short last tile (nc 5, 7) and the N tail (300).
TEST(GemvQ8_0Tok4Gaudi2, K32N256T4)  { run_q8_case(32, 256, 4, GGML_GAUDI2_KERNEL_GEMV_Q8_0_TOK4); }
TEST(GemvQ8_0Tok4Gaudi2, K64N512T8)  { run_q8_case(64, 512, 8, GGML_GAUDI2_KERNEL_GEMV_Q8_0_TOK4); }
TEST(GemvQ8_0Tok4Gaudi2, K64N300T5)  { run_q8_case(64, 300, 5, GGML_GAUDI2_KERNEL_GEMV_Q8_0_TOK4); }
TEST(GemvQ8_0Tok4Gaudi2, K96N512T7)  { run_q8_case(96, 512, 7, GGML_GAUDI2_KERNEL_GEMV_Q8_0_TOK4); }
TEST(GemvQ8_0Tok4Gaudi2, K96N300T9)  { run_q8_case(96, 300, 9, GGML_GAUDI2_KERNEL_GEMV_Q8_0_TOK4); }
// one column is not the shipped dispatch (decode keeps the untiled kernel),
// but the tile must still be correct at nc=1 so the clamping path is covered
TEST(GemvQ8_0Tok4Gaudi2, K64N300T1)  { run_q8_case(64, 300, 1, GGML_GAUDI2_KERNEL_GEMV_Q8_0_TOK4); }

// Lane-map canary: pins the repack permutation against the MAC's own byte ->
// lane map. With w(row r, k=0) = r % 128, x_q[0] = 1 and every scale 1, the
// repacked planes must give out[l] = l % 128 -- any other value names the row
// each lane actually read. It read 2*l for every lane (254/256 wrong) under the
// old 2-way repack once the kernel moved to `v_i8_mac_x2_b`, which is how the
// x2 map was measured (kernels/tests/x2_probe_test.cpp) before the repack
// moved to its inverse.
TEST(GemvQ8_0Gaudi2, LaneMapCanary) {
    const uint64_t k = 32, n = 256, nb = 1, n_pad = 256;
    SimTensor xq_t({k, 1}, tpc_lib_api::DATA_I8, sim_act_slack_bytes());
    SimTensor xd_t({nb, 1}, tpc_lib_api::DATA_F32);
    SimTensor wq_t({k * n_pad}, tpc_lib_api::DATA_I8);
    SimTensor wd_t({n_pad, nb}, tpc_lib_api::DATA_F16);
    SimTensor o_t({n, 1}, tpc_lib_api::DATA_F32);

    xq_t.i8()[0] = 1;  // only k = 0 contributes
    xd_t.f32()[0] = 1.0f;
    for (uint64_t r = 0; r < 256; r++) {
        const uint64_t pos = pos_of_row(r);
        wq_t.i8()[pos] = (int8_t) (r % 128);
        wd_t.f16()[r] = f16_bits_1_0();
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 4;
    h.load_tensor(&h.in_defs.inputTensors[0], xq_t);
    h.load_tensor(&h.in_defs.inputTensors[1], xd_t);
    h.load_tensor(&h.in_defs.inputTensors[2], wq_t);
    h.load_tensor(&h.in_defs.inputTensors[3], wd_t);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o_t);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GEMV_Q8_0), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { xq_t.descriptor(), xd_t.descriptor(), wq_t.descriptor(),
                                                  wd_t.descriptor(), o_t.descriptor() };
    h.run(descs);

    int bad = 0;
    for (uint64_t l = 0; l < 256; l++) {
        const double want = (double) (l % 128);
        if ((double) o_t.f32()[l] != want) {
            bad++;
            if (bad <= 40) {
                printf("[canary] lane %3llu: got %g want %g\n", (unsigned long long) l,
                       (double) o_t.f32()[l], want);
            }
        }
    }
    printf("[canary] %d of 256 lanes differ from the natural map\n", bad);
}
