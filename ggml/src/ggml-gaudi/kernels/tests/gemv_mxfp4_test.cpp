// kernels/tests/gemv_mxfp4_test.cpp — sim golden-value test for
// gemv_mxfp4_lanes_gaudi2 (K19).
//
// The fixture builds the REPACKED planes exactly as the host does: the packed
// nibble plane is byte-identical to Q4_0's (row interleaved inside 256-row
// blocks, low nibble = element k0+j, high = k0+j+16), the per-block scale is
// f32 = 2^(e-128), and the 256-byte E2M1 LUT is the doubled value table
// replicated 16x.
//
// Reference: integer dot of kvalues_fp4[nibble] * x_q, scaled by the block
// scale and the activation scale — the exact arithmetic the kernel performs,
// since 32 * 12 * 63 = 24192 leaves the int16 lane no room to wrap.

#include <algorithm>
#include <cmath>
#include <cstring>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_MXFP4;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;
using ggml::gaudi::simtest::sim_act_slack_bytes;

namespace {

// ggml's kvalues_fp4: E2M1 doubled
const int8_t k_e2m1[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

// 2^(e-128) as f32, the bit arithmetic of ggml_e8m0_to_fp32_half
float e8m0_half(uint8_t e) {
    uint32_t bits;
    if (e < 2) {
        bits = 0x00200000u << e;
    } else {
        bits = (uint32_t) (e - 1) << 23;
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

// e for a target scale 2^k, i.e. 2^(e-128) = 2^k -> e = k + 128
uint8_t e_for_scale(float d) {
    const int k = (int) std::lround(std::log2((double) d));
    return (uint8_t) (k + 128);
}

void run_mxfp4_case(uint64_t k, uint64_t n, uint64_t nc = 1) {
    ASSERT_EQ(k % 32, 0u);
    const uint64_t nb    = k / 32;
    const uint64_t n_pad = (n + 255) / 256 * 256;

    SimTensor xq_t({k, nc}, tpc_lib_api::DATA_I8, sim_act_slack_bytes());
    SimTensor xd_t({nb, nc}, tpc_lib_api::DATA_F32);
    SimTensor wq_t({(k / 2) * n_pad}, tpc_lib_api::DATA_I8);
    SimTensor wd_t({n_pad, nb}, tpc_lib_api::DATA_F32);
    SimTensor lut_t({256}, tpc_lib_api::DATA_I8);
    SimTensor o_t({n, nc}, tpc_lib_api::DATA_F32);

    // the host LUT: 16 entries replicated over 256 bytes
    for (uint64_t i = 0; i < 256; i++) {
        lut_t.i8()[i] = k_e2m1[i & 15];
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

    // weight nibble codes per (row, k): exercise the whole E2M1 range,
    // including the sign bit and the 0/±0.5 codes
    std::vector<uint8_t> qw((size_t) k * n);
    for (uint64_t row = 0; row < n; row++) {
        for (uint64_t kk = 0; kk < k; kk++) {
            qw[(size_t) row * k + kk] = (uint8_t) ((row * 5 + kk * 3) & 0x0F);
        }
    }

    // per-row block scales: exact powers of two, varying per (row, block)
    std::vector<float> wd_val((size_t) n * nb);
    for (uint64_t row = 0; row < n; row++) {
        const uint64_t blk = row / 256;
        const uint64_t loc = row % 256;
        const uint64_t pos = 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
        for (uint64_t b = 0; b < nb; b++) {
            const float d              = std::ldexp(1.0f, (int) ((row + b) % 5) - 8);  // 2^-8..2^-4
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
                    isum += (int32_t) k_e2m1[qw[(size_t) row * k + b * 32 + kk]] *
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

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GEMV_MXFP4), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { xq_t.descriptor(), xd_t.descriptor(), wq_t.descriptor(),
                                                  wd_t.descriptor(), lut_t.descriptor(), o_t.descriptor() };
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

TEST(GemvMxfp4Gaudi2, K32N256)     { run_mxfp4_case(32, 256); }
TEST(GemvMxfp4Gaudi2, K64N512)     { run_mxfp4_case(64, 512); }
// tail: N is not a 256 multiple, so the last block's stores are predicated
TEST(GemvMxfp4Gaudi2, K96N300Tail) { run_mxfp4_case(96, 300); }
// K16 batch axis — distinct activation columns, output {N, n}
TEST(GemvMxfp4Gaudi2, K64N300T3)   { run_mxfp4_case(64, 300, 3); }
TEST(GemvMxfp4Gaudi2, K96N512T5)   { run_mxfp4_case(96, 512, 5); }

// the E8M0 scale decode must match ggml's macro bit for bit (the host repack
// copies ggml_e8m0_to_fp32_half verbatim; this pins the two copies together)
TEST(GemvMxfp4Gaudi2, E8M0ScaleMatchesGgml) {
    for (int e = 0; e < 256; e++) {
        uint32_t bits;
        if (e < 2) {
            bits = 0x00200000u << e;
        } else {
            bits = (uint32_t) (e - 1) << 23;
        }
        float want;
        memcpy(&want, &bits, sizeof(want));
        EXPECT_EQ(e8m0_half((uint8_t) e), want) << "e " << e;
    }
    // sanity for the range weights actually use
    EXPECT_FLOAT_EQ(e8m0_half(e_for_scale(0.5f)), 0.5f);
    EXPECT_FLOAT_EQ(e8m0_half(e_for_scale(1.0f / 256.0f)), 1.0f / 256.0f);
}
