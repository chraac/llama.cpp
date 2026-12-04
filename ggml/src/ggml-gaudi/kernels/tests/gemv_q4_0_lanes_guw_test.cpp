// kernels/tests/gemv_q4_0_lanes_guw_test.cpp — h1269 executing-OUTPUT twin for
// gemv_q4_0_lanes_guw_gaudi2, the shipped D4 Q4_0 gate/up pair with the weight
// index WALKED (h35; GGML_GAUDI_D4_Q4_KERNEL=ggml_gemv_q4_0_lanes_guw).
//
//   out_p[row, c] = sum_b ( sum_kk x_q[b*32+kk, c] * (q_w_p[row, b*32+kk] - 8) )
//                          * w_d_p[row, b] * x_d[b, c]      p in {up, gate}
//
// The reference decodes the SAME repacked plane the body reads: the 256-row
// block is x2-lane interleaved (position 4*(loc&63) + 2*((loc>>7)&1) +
// ((loc>>6)&1)), each packed byte carries element j in the low nibble and
// element j+16 in the high nibble (the Q4_0 pairing), and the MAC applies the
// zero point (-8) to the weight. Scales are fp16-exact; block sums in double.
//
// Oracles:
//   1. the CPU reference above -- a body that mis-walked the packed offset
//      (one slot off), dropped the -8, or mis-paired the nibbles fails;
//   2. REGISTRATION: own glue id (96) instantiates a non-empty blob
//      byte-distinct from the shipped pair body gemv_q4_0_lanes_gu (id 78).
//
// BITE HOOK (SIM_PLANT_REF=1): the reference's packed-byte slot is shifted by
// one along the walked k axis (slot = (b*16+jj+1) % (K/2)); q and w vary, so
// every comparator FAILs. The blob arm's distinctness assertion is inverted.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_LANES_GU;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_LANES_GUW;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;
using ggml::gaudi::simtest::sim_act_slack_bytes;

namespace {

bool plant_ref() {
    const char * p = getenv("SIM_PLANT_REF");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0;
}

uint16_t f16_bits_for_value(uint32_t i) {
    switch (i % 3) {
        case 0: return 0x3800;  // 0.5
        case 1: return 0x3C00;  // 1.0
        default: return 0x3E00; // 1.5
    }
}
float f16_value(uint32_t i) {
    switch (i % 3) {
        case 0: return 0.5f;
        case 1: return 1.0f;
        default: return 1.5f;
    }
}

// gate/up Q4_0 pair fixture: same 6-in/2-out operand contract as
// gemv_q4_0_lanes_gu.
struct GU4 {
    uint64_t  k, n, np, nb, nc;
    SimTensor xq_t, xd_t, wqa_t, wda_t, wqb_t, wdb_t, oa_t, ob_t;

    GU4(uint64_t k_, uint64_t n_, uint64_t nc_)
        : k(k_), n(n_), np((n_ + 255) / 256 * 256), nb(k_ / 32), nc(nc_),
          xq_t({k_, nc_}, tpc_lib_api::DATA_I8, sim_act_slack_bytes()),
          xd_t({nb, nc_}, tpc_lib_api::DATA_F32),
          wqa_t({(k_ / 2) * np}, tpc_lib_api::DATA_I8), wda_t({np, nb}, tpc_lib_api::DATA_F16),
          wqb_t({(k_ / 2) * np}, tpc_lib_api::DATA_I8), wdb_t({np, nb}, tpc_lib_api::DATA_F16),
          oa_t({n_, nc_}, tpc_lib_api::DATA_F32), ob_t({n_, nc_}, tpc_lib_api::DATA_F32) {
        for (uint64_t c = 0; c < nc; c++) {
            for (uint64_t kk = 0; kk < k; kk++) {
                xq_t.i8()[c * k + kk] = (int8_t) (((kk * 7 + 11 + c * 5) % 7) - 3);
            }
            for (uint64_t b = 0; b < nb; b++) {
                xd_t.f32()[c * nb + b] = f16_value(b + c + 1);
            }
        }
        for (uint64_t row = 0; row < n; row++) {
            const uint64_t blk = row / 256;
            const uint64_t loc = row % 256;
            const uint64_t pos = 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
            for (uint64_t b = 0; b < nb; b++) {
                wda_t.f16()[b * np + row] = f16_bits_for_value(row + b);
                wdb_t.f16()[b * np + row] = f16_bits_for_value(row * 2 + b + 1);
                for (uint64_t jj = 0; jj < 16; jj++) {
                    const int qa_lo = (int) (((row * 3 + (b * 32 + jj) * 5) % 16)) - 8;
                    const int qa_hi = (int) (((row * 3 + (b * 32 + jj + 16) * 5) % 16)) - 8;
                    const int qb_lo = (int) (((row * 5 + (b * 32 + jj) * 3 + 1) % 16)) - 8;
                    const int qb_hi = (int) (((row * 5 + (b * 32 + jj + 16) * 3 + 1) % 16)) - 8;
                    const uint8_t ba = (uint8_t) (((qa_hi + 8) << 4) | (qa_lo + 8));
                    const uint8_t bb = (uint8_t) (((qb_hi + 8) << 4) | (qb_lo + 8));
                    wqa_t.i8()[(b * 16 + jj) * np + blk * 256 + pos] = (int8_t) ba;
                    wqb_t.i8()[(b * 16 + jj) * np + blk * 256 + pos] = (int8_t) bb;
                }
            }
        }
    }

    void run_pair(uint32_t id) {
        std::fill(oa_t.f32(), oa_t.f32() + (size_t) n * nc, -777.0f);
        std::fill(ob_t.f32(), ob_t.f32() + (size_t) n * nc, -777.0f);
        SimHarness h;
        h.in_defs.inputTensorNr = 6;
        h.load_tensor(&h.in_defs.inputTensors[0], xq_t);
        h.load_tensor(&h.in_defs.inputTensors[1], xd_t);
        h.load_tensor(&h.in_defs.inputTensors[2], wqa_t);
        h.load_tensor(&h.in_defs.inputTensors[3], wda_t);
        h.load_tensor(&h.in_defs.inputTensors[4], wqb_t);
        h.load_tensor(&h.in_defs.inputTensors[5], wdb_t);
        h.in_defs.outputTensorNr = 2;
        h.load_tensor(&h.in_defs.outputTensors[0], oa_t);
        h.load_tensor(&h.in_defs.outputTensors[1], ob_t);
        EXPECT_EQ(h.instantiate(id), tpc_lib_api::GLUE_SUCCESS) << "instantiate id " << id;
        std::vector<tpc_tests::TensorDesc2> d = {
            xq_t.descriptor(),  xd_t.descriptor(),  wqa_t.descriptor(), wda_t.descriptor(),
            wqb_t.descriptor(), wdb_t.descriptor(), oa_t.descriptor(),  ob_t.descriptor(),
        };
        h.run(d);
    }

    // the CPU integer dot over the stored packed bytes (gate = projection 1).
    // Non-const: SimTensor's element accessors are non-const (h1245).
    double acc(bool gate, uint64_t c, uint64_t row) {
        SimTensor & wq = gate ? wqb_t : wqa_t;
        SimTensor & wd = gate ? wdb_t : wda_t;
        const uint64_t    blk = row / 256;
        const uint64_t    loc = row % 256;
        const uint64_t    pos = 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
        double total = 0.0;
        for (uint64_t b = 0; b < nb; b++) {
            int32_t isum = 0;
            for (uint64_t jj = 0; jj < 16; jj++) {
                const uint64_t slot =
                    plant_ref() ? (b * 16 + jj + 1) % (k / 2) : (b * 16 + jj);
                const uint8_t byte = (uint8_t) wq.i8()[slot * np + blk * 256 + pos];
                const int     qlo  = (int) (byte & 0x0F) - 8;
                const int     qhi  = (int) ((byte >> 4) & 0x0F) - 8;
                isum += (int) xq_t.i8()[c * k + b * 32 + jj] * qlo;
                isum += (int) xq_t.i8()[c * k + b * 32 + jj + 16] * qhi;
            }
            total += (double) isum * (double) simtest::f16_bits_to_f32(wd.f16()[b * np + row]) *
                     (double) xd_t.f32()[c * nb + b];
        }
        return total;
    }
};

void run_gu4_case(uint64_t k, uint64_t n, uint64_t nc = 1) {
    ASSERT_EQ(k % 32, 0u);
    GU4 f(k, n, nc);
    f.run_pair(GGML_GAUDI2_KERNEL_GEMV_Q4_0_LANES_GUW);
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t row = 0; row < n; row++) {
            ASSERT_NE(f.oa_t.f32()[c * n + row], -777.0f) << "out_a unwritten " << row;
            ASSERT_NE(f.ob_t.f32()[c * n + row], -777.0f) << "out_b unwritten " << row;
            const double want_a = f.acc(false, c, row);
            const double want_b = f.acc(true, c, row);
            EXPECT_NEAR((double) f.oa_t.f32()[c * n + row], want_a,
                        1e-5 * std::fabs(want_a) + 1e-2) << "up column " << c << " row " << row;
            EXPECT_NEAR((double) f.ob_t.f32()[c * n + row], want_b,
                        1e-5 * std::fabs(want_b) + 1e-2) << "gate column " << c << " row " << row;
        }
    }
}

std::vector<unsigned char> blob_of(uint32_t id) {
    GU4 f(64, 256, 1);
    SimHarness h;
    h.in_defs.inputTensorNr = 6;
    h.load_tensor(&h.in_defs.inputTensors[0], f.xq_t);
    h.load_tensor(&h.in_defs.inputTensors[1], f.xd_t);
    h.load_tensor(&h.in_defs.inputTensors[2], f.wqa_t);
    h.load_tensor(&h.in_defs.inputTensors[3], f.wda_t);
    h.load_tensor(&h.in_defs.inputTensors[4], f.wqb_t);
    h.load_tensor(&h.in_defs.inputTensors[5], f.wdb_t);
    h.in_defs.outputTensorNr = 2;
    h.load_tensor(&h.in_defs.outputTensors[0], f.oa_t);
    h.load_tensor(&h.in_defs.outputTensors[1], f.ob_t);
    EXPECT_EQ(h.instantiate(id), tpc_lib_api::GLUE_SUCCESS) << "instantiate id " << id;
    const unsigned char * base = (const unsigned char *) h.out_defs.kernel.kernelElf;
    return std::vector<unsigned char>(base, base + h.out_defs.kernel.elfSize);
}

}  // namespace

TEST(GemvQ4_0LanesGuwGaudi2, K32N256) { run_gu4_case(32, 256); }
TEST(GemvQ4_0LanesGuwGaudi2, K64N256) { run_gu4_case(64, 256); }
TEST(GemvQ4_0LanesGuwGaudi2, K64N256T3) { run_gu4_case(64, 256, 3); }

TEST(GemvQ4_0LanesGuwGaudi2, BlobDistinctFromShippedGu) {
    const std::vector<unsigned char> a   = blob_of(GGML_GAUDI2_KERNEL_GEMV_Q4_0_LANES_GUW);
    const std::vector<unsigned char> ref = blob_of(GGML_GAUDI2_KERNEL_GEMV_Q4_0_LANES_GU);
    ASSERT_FALSE(a.empty()) << "empty guw blob (a refused instantiate)";
    ASSERT_FALSE(ref.empty()) << "empty shipped-gu reference blob";
    ASSERT_GT(a.size(), 64u);
    if (plant_ref()) {
        EXPECT_TRUE(a == ref) << "PLANT: the guw and shipped q4_0 pair blobs should be identical";
    } else {
        EXPECT_FALSE(a == ref) << "the guw blob is the shipped pair body's";
    }
}
