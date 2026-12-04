// kernels/tests/gemv_q8_0_lanes_gu_hoist_test.cpp — h1269 executing-OUTPUT twin
// for gemv_q8_0_lanes_gu_hoist_gaudi2, the shipped Q8_0 gate/up pair with the
// K21 activation walker hoisted (h161; h1255's live q8_0 route).
//
//   out_p[row, c] = sum_b  ( sum_kk x_q[b*32+kk, c] * w_q_p[(b*32+kk)*NP+row] )
//                          * w_d_p[row, b] * x_d[b, c]      p in {up, gate}
//
// Oracles:
//   1. a CPU dot over the EXACT stored i8 codes and f16 scale bits the body
//      reads (one byte per (k, row), the Q8_0 plane), scales in double -- a body
//      that dropped/doubled a term, read the wrong row, or applied the activation
//      scale per k instead of per block fails;
//   2. REGISTRATION: the body's OWN glue id (93) instantiates a non-empty blob
//      byte-distinct from the shipped pair body gemv_q8_0_lanes_gu (id 81).
//
// BITE HOOK (SIM_PLANT_REF=1): the reference flips the f16 EXPONENT of block
// b==0's weight scale (bits ^ 0x4000), so every comparator FAILs. The blob
// arm's distinctness assertion is inverted so it also fails. Unset restores.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_GU;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_GU_HOIST;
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

// gate/up pair fixture: same 6-in/2-out operand contract as
// gemv_q8_0_lanes_gu (x_q, x_d, wq_a, wd_a, wq_b, wd_b -> out_a, out_b).
struct GU8 {
    uint64_t  k, n, np, nb, nc;
    SimTensor xq_t, xd_t, wqa_t, wda_t, wqb_t, wdb_t, oa_t, ob_t;

    GU8(uint64_t k_, uint64_t n_, uint64_t nc_)
        : k(k_), n(n_), np((n_ + 255) / 256 * 256), nb(k_ / 32), nc(nc_),
          xq_t({k_, nc_}, tpc_lib_api::DATA_I8, sim_act_slack_bytes()),
          xd_t({nb, nc_}, tpc_lib_api::DATA_F32),
          wqa_t({k_ * np}, tpc_lib_api::DATA_I8), wda_t({np, nb}, tpc_lib_api::DATA_F16),
          wqb_t({k_ * np}, tpc_lib_api::DATA_I8), wdb_t({np, nb}, tpc_lib_api::DATA_F16),
          oa_t({n_, nc_}, tpc_lib_api::DATA_F32), ob_t({n_, nc_}, tpc_lib_api::DATA_F32) {
        for (uint64_t c = 0; c < nc; c++) {
            for (uint64_t kk = 0; kk < k; kk++) {
                xq_t.i8()[c * k + kk] = (int8_t) (((kk * 7 + 11 + c * 5) % 7) - 3);  // small, exact
            }
            for (uint64_t b = 0; b < nb; b++) {
                xd_t.f32()[c * nb + b] = f16_value(b + c + 1);
            }
        }
        for (uint64_t row = 0; row < n; row++) {
            // the Q8_0 plane is row-INTERLEAVED: row r sits at byte position
            // 4*(r&63) + 2*((r>>7)&1) + ((r>>6)&1) inside its 256-row block
            // (the x2 MAC deinterleaves it back to natural row order).
            const uint64_t blk = row / 256;
            const uint64_t loc = row % 256;
            const uint64_t pos = 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
            for (uint64_t kk = 0; kk < k; kk++) {
                wqa_t.i8()[kk * np + blk * 256 + pos] = (int8_t) (((kk * 5 + row * 3) % 9) - 4);
                wqb_t.i8()[kk * np + blk * 256 + pos] = (int8_t) (((kk * 3 + row * 7 + 2) % 9) - 4);
            }
            for (uint64_t b = 0; b < nb; b++) {
                wda_t.f16()[b * np + row] = f16_bits_for_value(row + b);
                wdb_t.f16()[b * np + row] = f16_bits_for_value(row * 2 + b + 1);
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

    // the CPU dot over the stored plane bytes (gate = projection 1). The plane
    // is row-interleaved, so the byte for row r lives at ...+blk*256+pos.
    // Non-const: SimTensor's element accessors are non-const (h1245's chain_ref note).
    double acc(bool gate, uint64_t c, uint64_t row) {
        SimTensor & wq = gate ? wqb_t : wqa_t;
        SimTensor & wd = gate ? wdb_t : wda_t;
        const uint64_t blk = row / 256;
        const uint64_t loc = row % 256;
        const uint64_t pos = 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
        double total = 0.0;
        for (uint64_t b = 0; b < nb; b++) {
            int32_t isum = 0;
            for (uint64_t kk = 0; kk < 32; kk++) {
                isum += (int) wq.i8()[(b * 32 + kk) * np + blk * 256 + pos] *
                        (int) xq_t.i8()[c * k + b * 32 + kk];
            }
            uint16_t bits = wd.f16()[b * np + row];
            if (plant_ref() && b == 0) {
                bits ^= 0x4000;  // flip the f16 exponent of one block's scale
            }
            total += (double) isum * (double) simtest::f16_bits_to_f32(bits) *
                     (double) xd_t.f32()[c * nb + b];
        }
        return total;
    }
};

void run_gu8_case(uint64_t k, uint64_t n, uint64_t nc = 1) {
    ASSERT_EQ(k % 32, 0u);
    GU8 f(k, n, nc);
    f.run_pair(GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_GU_HOIST);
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
    GU8 f(64, 256, 1);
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

TEST(GemvQ8_0LanesGuHoistGaudi2, K32N256) { run_gu8_case(32, 256); }
TEST(GemvQ8_0LanesGuHoistGaudi2, K64N256) { run_gu8_case(64, 256); }
TEST(GemvQ8_0LanesGuHoistGaudi2, K64N256T3) { run_gu8_case(64, 256, 3); }

TEST(GemvQ8_0LanesGuHoistGaudi2, BlobDistinctFromShippedGu) {
    const std::vector<unsigned char> a   = blob_of(GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_GU_HOIST);
    const std::vector<unsigned char> ref = blob_of(GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_GU);
    ASSERT_FALSE(a.empty()) << "empty hoist blob (a refused instantiate)";
    ASSERT_FALSE(ref.empty()) << "empty shipped-gu reference blob";
    ASSERT_GT(a.size(), 64u);
    if (plant_ref()) {
        EXPECT_TRUE(a == ref) << "PLANT: the hoist and shipped q8_0 pair blobs should be identical";
    } else {
        EXPECT_FALSE(a == ref) << "the hoist blob is the shipped pair body's";
    }
}
