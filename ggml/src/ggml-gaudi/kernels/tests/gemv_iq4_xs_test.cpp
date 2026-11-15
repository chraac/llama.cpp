// kernels/tests/gemv_iq4_xs_test.cpp — sim golden-value test for
// gemv_iq4_xs_lanes and its token tile (K38, h25).
//
// The fixture builds the REPACKED planes exactly as the host does: the packed
// nibble plane is byte-identical to Q4_0's (row interleaved inside 256-row
// blocks, low nibble = element k0+j, high = k0+j+16), the per-block scale is
// f32 and SIGNED (`d * (ls - 32)`, including negative values, which a clamp
// would silently break), and the 256-byte table is kvalues_iq4nl replicated
// 16x.
//
// Reference: integer dot of kvalues_iq4nl[nibble] * x_q scaled by the block
// scale and the activation scale — the exact arithmetic the kernel performs,
// since 32 * 127 * 63 = 256032 leaves the int32 accumulator no room to wrap.

#include <algorithm>
#include <cmath>
#include <cstring>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_IQ4_XS;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_IQ4_XS_TOK4;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;
using ggml::gaudi::simtest::sim_act_slack_bytes;

namespace {

// ggml's kvalues_iq4nl (ggml-common.h)
const int8_t k_iq4nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10,
                             1,    13,   25,   38,  53,  69,  89,  113 };

void run_iq4_xs_case(uint64_t k, uint64_t n, uint64_t nc = 1,
                     uint32_t kernel = GGML_GAUDI2_KERNEL_GEMV_IQ4_XS) {
    ASSERT_EQ(k % 256, 0u);
    const uint64_t nb    = k / 32;
    const uint64_t n_pad = (n + 255) / 256 * 256;

    SimTensor xq_t({k, nc}, tpc_lib_api::DATA_I8, sim_act_slack_bytes());
    SimTensor xd_t({nb, nc}, tpc_lib_api::DATA_F32);
    SimTensor wq_t({(k / 2) * n_pad}, tpc_lib_api::DATA_I8);
    SimTensor wd_t({n_pad, nb}, tpc_lib_api::DATA_F32);
    SimTensor lut_t({256}, tpc_lib_api::DATA_I8);
    SimTensor o_t({n, nc}, tpc_lib_api::DATA_F32);

    // the host LUT: 16 signed entries replicated over 256 bytes
    for (uint64_t i = 0; i < 256; i++) {
        lut_t.i8()[i] = k_iq4nl[i & 15];
    }

    // activation: 7-bit signed, varying per element AND per column
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t kk = 0; kk < k; kk++) {
            xq_t.i8()[c * k + kk] = (int8_t) (((kk * 7 + 11 + c * 5) % 61) - 30);
        }
        for (uint64_t b = 0; b < nb; b++) {
            // exact powers of two: 0.5, 1, 2, 4 (never zero, never subnormal)
            xd_t.f32()[c * nb + b] = std::ldexp(1.0f, (int) ((b + c) % 4) - 1);
        }
    }

    // weight nibble codes per (row, k): exercise the whole 0..15 table
    std::vector<uint8_t> qw((size_t) k * n);
    for (uint64_t row = 0; row < n; row++) {
        for (uint64_t kk = 0; kk < k; kk++) {
            qw[(size_t) row * k + kk] = (uint8_t) ((row * 5 + kk * 3) & 0x0F);
        }
    }

    // per-row block scales: signed, varying per (row, block). The sign is the
    // part IQ4_XS has and MXFP4 does not.
    std::vector<float> wd_val((size_t) n * nb);
    for (uint64_t row = 0; row < n; row++) {
        const uint64_t blk = row / 256;
        const uint64_t loc = row % 256;
        const uint64_t pos = 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
        for (uint64_t b = 0; b < nb; b++) {
            const float d = ((row + b) & 1 ? -1.0f : 1.0f) * std::ldexp(1.0f, (int) ((row + b) % 5) - 8);
            wd_val[(size_t) row * nb + b] = d;
            wd_t.f32()[b * n_pad + row] = d;
            for (uint64_t j = 0; j < 16; j++) {
                const uint8_t lo = qw[(size_t) row * k + b * 32 + j];
                const uint8_t hi = qw[(size_t) row * k + b * 32 + j + 16];
                wq_t.i8()[(size_t) (b * 16 + j) * n_pad + blk * 256 + pos] = (int8_t) ((hi << 4) | lo);
            }
        }
    }

    // reference: integer sums, then the block scales in double
    std::vector<double> ref(n * nc, 0.0);
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t row = 0; row < n; row++) {
            double acc = 0.0;
            for (uint64_t b = 0; b < nb; b++) {
                int32_t isum = 0;
                for (uint64_t kk = 0; kk < 32; kk++) {
                    isum += (int32_t) k_iq4nl[qw[(size_t) row * k + b * 32 + kk]] *
                            (int32_t) xq_t.i8()[c * k + b * 32 + kk];
                }
                acc += (double) isum * (double) wd_val[(size_t) row * nb + b] * (double) xd_t.f32()[c * nb + b];
            }
            ref[c * n + row] = acc;
        }
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 5;
    h.load_tensor(&h.in_defs.inputTensors[0], xq_t);
    h.load_tensor(&h.in_defs.inputTensors[1], xd_t);
    h.load_tensor(&h.in_defs.inputTensors[2], wq_t);
    h.load_tensor(&h.in_defs.inputTensors[3], wd_t);
    h.load_tensor(&h.in_defs.inputTensors[4], lut_t);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o_t);

    ASSERT_EQ(h.instantiate(kernel), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { xq_t.descriptor(), xd_t.descriptor(), wq_t.descriptor(),
                                                  wd_t.descriptor(), lut_t.descriptor(), o_t.descriptor() };
    h.run(descs);

    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t row = 0; row < n; row++) {
            EXPECT_NEAR(o_t.f32()[c * n + row], ref[c * n + row],
                        1e-5 * std::fabs(ref[c * n + row]) + 1e-3)
                << "column " << c << " row " << row;
        }
    }
}

}  // namespace

TEST(GemvIq4XsGaudi2, K256N256)     { run_iq4_xs_case(256, 256); }
TEST(GemvIq4XsGaudi2, K512N512)     { run_iq4_xs_case(512, 512); }
TEST(GemvIq4XsGaudi2, K256N300Tail) { run_iq4_xs_case(256, 300); }
TEST(GemvIq4XsGaudi2, K256N300T3)   { run_iq4_xs_case(256, 300, 3); }
TEST(GemvIq4XsGaudi2, K512N512T5)   { run_iq4_xs_case(512, 512, 5); }
TEST(GemvIq4XsGaudi2, K1024N256T2)  { run_iq4_xs_case(1024, 256, 2); }
// K38: the token-tiled kernel (4 columns per tile), full tile and tail tile
TEST(GemvIq4XsGaudi2, Tok4K256N300T4) { run_iq4_xs_case(256, 300, 4, GGML_GAUDI2_KERNEL_GEMV_IQ4_XS_TOK4); }
TEST(GemvIq4XsGaudi2, Tok4K512N512T5) { run_iq4_xs_case(512, 512, 5, GGML_GAUDI2_KERNEL_GEMV_IQ4_XS_TOK4); }
TEST(GemvIq4XsGaudi2, Tok4K512N512T7) { run_iq4_xs_case(512, 512, 7, GGML_GAUDI2_KERNEL_GEMV_IQ4_XS_TOK4); }
TEST(GemvIq4XsGaudi2, Tok4K1024N256T8) { run_iq4_xs_case(1024, 256, 8, GGML_GAUDI2_KERNEL_GEMV_IQ4_XS_TOK4); }
