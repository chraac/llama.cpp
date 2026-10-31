// kernels/tests/gemv_q5_k_test.cpp — sim golden-value test for
// gemv_q5_k_lanes and its token tile (K37, h25).
//
// The fixture builds the REPACKED planes exactly as the host repack does: the
// code plane is one byte per element (the 5-bit code with qh's bit folded in),
// row-interleaved inside each 256-row block at
// 4*(r&63) + 2*((r>>7)&1) + ((r>>6)&1) — the x2 MAC's measured lane map — and
// the two fp16 planes hold `d*sc6` and `dmin*m6` per (row, 32-element
// sub-block), the same ones Q4_K reads.
//
// What separates this from the Q4_0/Q4_K tests is the 5-bit code: a kernel that
// dropped the high bit (or read the wrong qh bit for an odd sub-block) still
// produces plausible magnitudes, so every code value 0..31 appears in the
// fixture and the reference is per-element.
//
// Scales and mins are exact fp16 values (0.5 / 1.0 / 1.5), so device and
// reference see identical weights; the only tolerance needed is f32
// accumulation.

#include <algorithm>
#include <cmath>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q5_K;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q5_K_TOK4;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

float f16_value(uint32_t i) {
    switch (i % 3) {
        case 0: return 0.5f;
        case 1: return 1.0f;
        default: return 1.5f;
    }
}

uint16_t f16_bits_for_value(uint32_t i) {
    switch (i % 3) {
        case 0: return 0x3800;  // 0.5
        case 1: return 0x3C00;  // 1.0
        default: return 0x3E00;  // 1.5
    }
}

// weight-window byte that the x2 MAC deinterleaves back to accumulator lane
// `loc`: lane L <- 4*(L&63) + 2*((L>>7)&1) + ((L>>6)&1)
uint64_t pos_of_row(uint64_t loc) {
    return 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
}

void run_q5_k_case(uint64_t k, uint64_t n, uint64_t nc = 1,
                   uint32_t kernel = GGML_GAUDI2_KERNEL_GEMV_Q5_K) {
    ASSERT_EQ(k % 256, 0u);
    const uint64_t nsb   = k / 32;
    const uint64_t n_pad = (n + 255) / 256 * 256;

    SimTensor xq_t({k, nc}, tpc_lib_api::DATA_I8);
    SimTensor xd_t({nsb, nc}, tpc_lib_api::DATA_F32);
    SimTensor xs_t({nsb, nc}, tpc_lib_api::DATA_F32);
    SimTensor wq_t({k * n_pad}, tpc_lib_api::DATA_I8);
    SimTensor wd_t({n_pad, nsb}, tpc_lib_api::DATA_F16);
    SimTensor wm_t({n_pad, nsb}, tpc_lib_api::DATA_F16);
    SimTensor o_t({n, nc}, tpc_lib_api::DATA_F32);

    // activation: 7-bit signed, varying per element and per column; the block
    // sum is the exact sum of those int8 values (the quantizer's contract)
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t kk = 0; kk < k; kk++) {
            xq_t.i8()[c * k + kk] = (int8_t) (((kk * 7 + 11 + c * 5) % 61) - 30);
        }
        for (uint64_t b = 0; b < nsb; b++) {
            xd_t.f32()[c * nsb + b] = f16_value(b + c + 1);
            int sum = 0;
            for (uint64_t i = 0; i < 32; i++) {
                sum += xq_t.i8()[c * k + b * 32 + i];
            }
            xs_t.f32()[c * nsb + b] = (float) sum;
        }
    }

    // weights: raw 5-bit codes per (row, k), covering 0..31
    std::vector<int> qw((size_t) k * n);
    for (uint64_t row = 0; row < n; row++) {
        for (uint64_t kk = 0; kk < k; kk++) {
            qw[(size_t) row * k + kk] = (int) ((row * 3 + kk * 5) % 32);
        }
    }

    for (uint64_t row = 0; row < n; row++) {
        const uint64_t blk = row / 256;
        const uint64_t loc = row % 256;
        const uint64_t pos = pos_of_row(loc);
        for (uint64_t s = 0; s < nsb; s++) {
            wd_t.f16()[s * n_pad + row] = f16_bits_for_value(row + s);      // d * sc6
            wm_t.f16()[s * n_pad + row] = f16_bits_for_value(row + s + 1);  // dmin * m6
            for (uint64_t j = 0; j < 32; j++) {
                wq_t.i8()[(size_t) (s * 32 + j) * n_pad + blk * 256 + pos] =
                    (int8_t) qw[(size_t) row * k + s * 32 + j];
            }
        }
    }

    // reference: per sub-block, (int dot * scale - min * block sum) * act scale
    std::vector<double> ref(n * nc, 0.0);
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t row = 0; row < n; row++) {
            double acc = 0.0;
            for (uint64_t s = 0; s < nsb; s++) {
                int32_t isum = 0;
                for (uint64_t kk = 0; kk < 32; kk++) {
                    isum += qw[(size_t) row * k + s * 32 + kk] *
                            (int) xq_t.i8()[c * k + s * 32 + kk];
                }
                const double wd = f16_value(row + s);
                const double wm = f16_value(row + s + 1);
                acc += ((double) isum * wd - wm * (double) xs_t.f32()[c * nsb + s]) *
                       (double) xd_t.f32()[c * nsb + s];
            }
            ref[c * n + row] = acc;
        }
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 6;
    h.load_tensor(&h.in_defs.inputTensors[0], xq_t);
    h.load_tensor(&h.in_defs.inputTensors[1], xd_t);
    h.load_tensor(&h.in_defs.inputTensors[2], xs_t);
    h.load_tensor(&h.in_defs.inputTensors[3], wq_t);
    h.load_tensor(&h.in_defs.inputTensors[4], wd_t);
    h.load_tensor(&h.in_defs.inputTensors[5], wm_t);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o_t);

    ASSERT_EQ(h.instantiate(kernel), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { xq_t.descriptor(), xd_t.descriptor(), xs_t.descriptor(),
                                                  wq_t.descriptor(), wd_t.descriptor(), wm_t.descriptor(),
                                                  o_t.descriptor() };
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

TEST(GemvQ5_KGaudi2, K256N256)     { run_q5_k_case(256, 256); }
TEST(GemvQ5_KGaudi2, K512N512)     { run_q5_k_case(512, 512); }
// tail: N is not a 256 multiple, so the last block's stores are clipped
TEST(GemvQ5_KGaudi2, K256N300Tail) { run_q5_k_case(256, 300); }
// K16: batch axis — distinct activation columns, output {N, n}
TEST(GemvQ5_KGaudi2, K256N300T3)   { run_q5_k_case(256, 300, 3); }
TEST(GemvQ5_KGaudi2, K512N512T5)   { run_q5_k_case(512, 512, 5); }
// several super-blocks, so the sub-block index crosses 8 and 16
TEST(GemvQ5_KGaudi2, K1024N256T2)  { run_q5_k_case(1024, 256, 2); }
// K37: the token-tiled kernel (4 columns per tile), full tile and the short
// tail tile (dead lanes clamp onto the last real column and are not stored)
TEST(GemvQ5_KGaudi2, Tok4K256N300T4)  { run_q5_k_case(256, 300, 4, GGML_GAUDI2_KERNEL_GEMV_Q5_K_TOK4); }
TEST(GemvQ5_KGaudi2, Tok4K512N512T5)  { run_q5_k_case(512, 512, 5, GGML_GAUDI2_KERNEL_GEMV_Q5_K_TOK4); }
TEST(GemvQ5_KGaudi2, Tok4K512N512T7)  { run_q5_k_case(512, 512, 7, GGML_GAUDI2_KERNEL_GEMV_Q5_K_TOK4); }
TEST(GemvQ5_KGaudi2, Tok4K1024N256T8) { run_q5_k_case(1024, 256, 8, GGML_GAUDI2_KERNEL_GEMV_Q5_K_TOK4); }
