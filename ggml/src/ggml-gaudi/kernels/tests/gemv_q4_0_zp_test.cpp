// kernels/tests/gemv_q4_0_zp_test.cpp — h1245 sim OUTPUT test for
// gemv_q4_0_zp_gaudi2: the shipped Q4_0 lanes GEMV with the zero point moved
// out of the nibble unpack and into the MAC (v_i8_mac_x2_zp_b, zp = -8).
//
//   dst[row, c] = sum_k x_q[k, c] * d_x[k/32, c] * (q_w[row,k] - 8) * d_w[row, k/32]
//
// Same operands, repack, x2 lane map and index space as gemv_q4_0_lanes; only
// the MAC differs. Until h1245 it was SIM_GLUE=0 -- `sim-gemv_q4_0` runs
// gemv_q4_0_lanes -- so the zero-point MAC had never been simulated, while the
// 27B decode sample launches it 144 times (the n=48 hold's unpaired flush).
// Oracles:
//   1. the CPU reference: the plain Q4_0 integer dot per (row, 32-k block)
//      with the documented nibble pairing (low -> k0+j, high -> k0+j+16),
//      fp16-exact weight scales and block sums in double (tolerance = f32
//      accumulation) -- gemv_q4_0_test.cpp's reference, so a zp MAC that
//      dropped or doubled the -8, or applied it to the activation, fails;
//   2. the shipped gemv_q4_0_lanes body's output, BITWISE: the int32 block
//      sum and the float epilogue are the same, so x*(w-8) in the MAC must
//      reproduce the unpack-and-subtract body exactly;
//   3. REGISTRATION: the blob is non-empty and byte-distinct from the shipped
//      body's (h79 / h1237 item 4's vacuous-compare lesson).
//
// BITE HOOK (SIM_PLANT_REF=1): the reference's per-row weight codes are
// shifted by one element inside each 32-k block; q varies with k, so the
// comparator must FAIL, naming the column / row. The shipped body is compared
// against the same planted reference so both oracles bite.
// Running unset restores the true reference.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_ZP;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;
using ggml::gaudi::simtest::sim_act_slack_bytes;

namespace {

bool plant_ref() {
    const char * p = getenv("SIM_PLANT_REF");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0;
}

// fp16 bit patterns for the three exact scales the fixture uses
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

// one fixture (gemv_q4_0_test.cpp's), runnable by either body
struct Q4 {
    uint64_t           k, n, nc, nb, n_pad;
    SimTensor          xq_t, xd_t, wq_t, wd_t, o_t;
    std::vector<int>   qw;  // the per-(row, k) signed Q4_0 codes
    std::vector<double> ref;

    Q4(uint64_t k_, uint64_t n_, uint64_t nc_)
        : k(k_), n(n_), nc(nc_), nb(k_ / 32), n_pad((n_ + 255) / 256 * 256),
          xq_t({k_, nc_}, tpc_lib_api::DATA_I8, sim_act_slack_bytes()),
          xd_t({nb, nc_}, tpc_lib_api::DATA_F32), wq_t({(k_ / 2) * n_pad}, tpc_lib_api::DATA_I8),
          wd_t({n_pad, nb}, tpc_lib_api::DATA_F16), o_t({n_, nc_}, tpc_lib_api::DATA_F32) {
        // activation: 7-bit signed, varies per element AND per column
        for (uint64_t c = 0; c < nc; c++) {
            for (uint64_t kk = 0; kk < k; kk++) {
                xq_t.i8()[c * k + kk] = (int8_t) (((kk * 7 + 11 + c * 5) % 61) - 30);
            }
            for (uint64_t b = 0; b < nb; b++) {
                xd_t.f32()[c * nb + b] = f16_value(b + c + 1);
            }
        }
        // weights per (row, k) in the Q4_0 signed range [-8, 7]
        qw.assign((size_t) k * n, 0);
        for (uint64_t row = 0; row < n; row++) {
            for (uint64_t kk = 0; kk < k; kk++) {
                qw[(size_t) row * k + kk] = (int) (((row * 3 + kk * 5) % 16) - 8);
            }
        }
        // the repacked plane: row-interleaved inside 256-row blocks, the
        // x2 MAC's lane map, low nibble = element j, high = j + 16
        for (uint64_t row = 0; row < n; row++) {
            const uint64_t blk = row / 256;
            const uint64_t loc = row % 256;
            const uint64_t pos = 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
            for (uint64_t b = 0; b < nb; b++) {
                wd_t.bf16()[b * n_pad + row] = f16_bits_for_value(row + b);
                for (uint64_t j = 0; j < 16; j++) {
                    const int qlo = qw[(size_t) row * k + b * 32 + j];
                    const int qhi = qw[(size_t) row * k + b * 32 + j + 16];
                    const uint8_t byte = (uint8_t) (((qhi + 8) << 4) | (qlo + 8));
                    wq_t.i8()[(size_t) (b * 16 + j) * n_pad + blk * 256 + pos] = (int8_t) byte;
                }
            }
        }
        build_ref();
    }

    // the reference: integer sums per block, scales in double. Planted: each
    // row's codes shifted by one element inside the block.
    void build_ref() {
        const bool plant = plant_ref();
        ref.assign((size_t) n * nc, 0.0);
        for (uint64_t c = 0; c < nc; c++) {
            for (uint64_t row = 0; row < n; row++) {
                double acc = 0.0;
                for (uint64_t b = 0; b < nb; b++) {
                    int32_t isum = 0;
                    for (uint64_t kk = 0; kk < 32; kk++) {
                        const uint64_t e  = plant ? ((kk + 1) % 32) : kk;
                        isum += qw[(size_t) row * k + b * 32 + e] * (int) xq_t.i8()[c * k + b * 32 + kk];
                    }
                    acc += (double) isum * (double) f16_value(row + b) * (double) xd_t.f32()[c * nb + b];
                }
                ref[c * n + row] = acc;
            }
        }
    }

    std::vector<float> run(uint32_t id) {
        std::fill(o_t.f32(), o_t.f32() + (size_t) n * nc, -777.0f);
        SimHarness h;
        h.in_defs.inputTensorNr = 4;
        h.load_tensor(&h.in_defs.inputTensors[0], xq_t);
        h.load_tensor(&h.in_defs.inputTensors[1], xd_t);
        h.load_tensor(&h.in_defs.inputTensors[2], wq_t);
        h.load_tensor(&h.in_defs.inputTensors[3], wd_t);
        h.in_defs.outputTensorNr = 1;
        h.load_tensor(&h.in_defs.outputTensors[0], o_t);
        EXPECT_EQ(h.instantiate(id), tpc_lib_api::GLUE_SUCCESS) << "instantiate id " << id;
        std::vector<tpc_tests::TensorDesc2> descs = { xq_t.descriptor(), xd_t.descriptor(), wq_t.descriptor(),
                                                      wd_t.descriptor(), o_t.descriptor() };
        h.run(descs);
        return std::vector<float>(o_t.f32(), o_t.f32() + (size_t) n * nc);
    }
};

void run_zp_case(uint64_t k, uint64_t n, uint64_t nc = 1) {
    ASSERT_EQ(k % 32, 0u);
    Q4 f(k, n, nc);
    const std::vector<float> zp      = f.run(GGML_GAUDI2_KERNEL_GEMV_Q4_0_ZP);
    const std::vector<float> shipped = f.run(GGML_GAUDI2_KERNEL_GEMV_Q4_0);

    // 2) bitwise the shipped unpack-and-subtract body (both bodies' claims)
    ASSERT_EQ(memcmp(zp.data(), shipped.data(), sizeof(float) * n * nc), 0)
        << "gemv_q4_0_zp is not bitwise gemv_q4_0_lanes";

    // 1) the CPU reference, for both bodies (planted: codes shifted by one)
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t row = 0; row < n; row++) {
            const double want = f.ref[c * n + row];
            EXPECT_NEAR(zp[c * n + row], want, 1e-5 * std::fabs(want) + 1e-2)
                << "zp column " << c << " row " << row;
            EXPECT_NEAR(shipped[c * n + row], want, 1e-5 * std::fabs(want) + 1e-2)
                << "shipped column " << c << " row " << row;
        }
    }
}

}  // namespace

TEST(GemvQ4_0ZpGaudi2, K32N256) { run_zp_case(32, 256); }
TEST(GemvQ4_0ZpGaudi2, K64N256) { run_zp_case(64, 256); }
TEST(GemvQ4_0ZpGaudi2, K64N512) { run_zp_case(64, 512); }
// tail: N is not a 256 multiple, so the last block's stores are clipped
TEST(GemvQ4_0ZpGaudi2, K96N300Tail) { run_zp_case(96, 300); }
// the batch axis -- distinct activation columns, output {N, n}
TEST(GemvQ4_0ZpGaudi2, K64N300T3)   { run_zp_case(64, 300, 3); }
TEST(GemvQ4_0ZpGaudi2, K96N512T5)   { run_zp_case(96, 512, 5); }

// REGISTRATION: the zp blob is non-empty and byte-distinct from the shipped
// body's (a refused instantiate must fail loudly, never pass on two empties)
TEST(GemvQ4_0ZpGaudi2, BlobDistinctFromShipped) {
    Q4 f(64, 256, 1);
    std::vector<unsigned char> blobs[2];
    const uint32_t ids[2] = { GGML_GAUDI2_KERNEL_GEMV_Q4_0_ZP, GGML_GAUDI2_KERNEL_GEMV_Q4_0 };
    for (int i = 0; i < 2; i++) {
        SimHarness h;
        h.in_defs.inputTensorNr = 4;
        h.load_tensor(&h.in_defs.inputTensors[0], f.xq_t);
        h.load_tensor(&h.in_defs.inputTensors[1], f.xd_t);
        h.load_tensor(&h.in_defs.inputTensors[2], f.wq_t);
        h.load_tensor(&h.in_defs.inputTensors[3], f.wd_t);
        h.in_defs.outputTensorNr = 1;
        h.load_tensor(&h.in_defs.outputTensors[0], f.o_t);
        EXPECT_EQ(h.instantiate(ids[i]), tpc_lib_api::GLUE_SUCCESS) << "instantiate id " << ids[i];
        const unsigned char * base = (const unsigned char *) h.out_defs.kernel.kernelElf;
        blobs[i].assign(base, base + h.out_defs.kernel.elfSize);
        ASSERT_FALSE(blobs[i].empty()) << "empty blob for id " << ids[i] << " (a refused instantiate)";
        ASSERT_GT(blobs[i].size(), 64u);
    }
    if (plant_ref()) {
        EXPECT_TRUE(blobs[0] == blobs[1]) << "PLANT: the zp and shipped blobs should be identical";
    } else {
        EXPECT_FALSE(blobs[0] == blobs[1]) << "the zp blob is the shipped body's (h79)";
    }
}
