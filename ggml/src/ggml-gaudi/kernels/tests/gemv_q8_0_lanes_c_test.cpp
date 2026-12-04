// kernels/tests/gemv_q8_0_lanes_c_test.cpp — h1264 item 2: the sim exactness
// gate for gemv_q8_0_lanes_c_gaudi2, the shipped Q8_0 decode GEMV with the
// per-block x_d scalar load replaced by ONE 64-lane f32 tensor read per group
// of 64 blocks (in the group header, outside the block loop) plus
// v_broadcast_element_f32 with the runtime block index (h1237 form C).
//
// The contract: for every block b the broadcast lane is b - 64*g, the block's
// own offset in its group, so xs carries exactly the f32 bits the shipped
// scalar load read. Assertions:
//
//   1. BlobIdentity -- the C glue id resolves to its OWN .o (dlsym on the
//      objcopy symbols) and its bytes differ from the shipped q8_0 blob.
//   2. Bitwise -- on the shipped plane the C output is BITWISE the shipped
//      body's at the model-free probe shape k=2048 n=8192 (nb=64 = 1 full
//      group) and at k=14336 n=512 (nb=448 = 7 full groups), plus a small
//      reference-bearing shape.
//   3. Reference -- the C output matches a CPU reference at a small shape, so a
//      body wrong in the SAME way as a broken control still fails.
//      SIM_PLANT_REF=1 makes the reference want*2+1; the reference-bearing case
//      MUST then FAIL (the bite hook).
//
// x_d slack: the group read covers 64 f32 at x_d + 64*g, so the last partial
// group reads up to 63 floats past nb; the block loop stops at B so those lanes
// are never broadcast. The fixture models 64 floats of slack and POISONS it
// (-777): a body that ever broadcast a past-nb lane would show it.

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_C;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;
using ggml::gaudi::simtest::sim_act_slack_bytes;

namespace {

constexpr uint64_t XD_SLACK_FLOATS = 64;
constexpr float    XD_SLACK_POISON = -777.0f;

bool plant_ref() {
    const char * p = getenv("SIM_PLANT_REF");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0;
}

int act_of(uint64_t kk) {
    return (int) (((kk * 7 + 11) % 61) - 30);
}
int code_of(uint64_t row, uint64_t kk) {
    return (int) (((row * 3 + kk * 5) % 61) - 30);
}
// NON-periodic in b and not a function of b % 64 (a 16-periodic pattern masks a
// group-relative extract; h1236)
float xd_value(uint64_t b) {
    return 0.25f + 0.00390625f * (float) ((b * 37 + 11) % 251) + 0.5f * (float) (b / 64);
}
float scale_of(uint64_t row, uint64_t b) {
    switch ((row + b) % 4) {
        case 0: return 0.25f;
        case 1: return 0.5f;
        case 2: return 0.75f;
        default: return 1.0f;
    }
}
uint64_t pos_of_row(uint64_t loc) {
    return 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
}

struct Fixture {
    uint64_t  nb, k, n, n_pad;
    bool      fast;  // deterministic byte pattern, no decoded matrix/reference
    SimTensor xq, xd, wq, wd;

    Fixture(uint64_t k_, uint64_t n_, bool fast_)
        : nb(k_ / 32), k(k_), n(n_), n_pad((n_ + 255) / 256 * 256), fast(fast_),
          xq({k_, 1}, tpc_lib_api::DATA_I8, sim_act_slack_bytes()),
          xd({nb, 1}, tpc_lib_api::DATA_F32, XD_SLACK_FLOATS * 4),
          wq({k_ * n_pad}, tpc_lib_api::DATA_I8),
          wd({n_pad, nb}, tpc_lib_api::DATA_F16) {
        for (uint64_t kk = 0; kk < k; kk++) {
            xq.i8()[kk] = (int8_t) act_of(kk);
        }
        for (uint64_t b = 0; b < nb; b++) {
            xd.f32()[b] = xd_value(b);
        }
        for (uint64_t i = 0; i < XD_SLACK_FLOATS; i++) {
            xd.f32()[nb + i] = XD_SLACK_POISON;
        }
        if (fast) {
            const size_t nw = (size_t) k * n_pad;
            for (size_t i = 0; i < nw; i++) {
                wq.i8()[i] = (int8_t) (((i * 37 + 11) % 61) - 30);
            }
            for (uint64_t row = 0; row < n_pad; row++) {
                for (uint64_t b = 0; b < nb; b++) {
                    wd.f16()[b * n_pad + row] =
                        ggml::gaudi::simtest::f32_to_f16_bits(scale_of(row, b));
                }
            }
            return;
        }
        for (uint64_t row = 0; row < n_pad; row++) {
            const uint64_t blk = row / 256;
            const uint64_t pos = pos_of_row(row % 256);
            // w_d lane loc IS logical row loc (not permuted); w_q is permuted.
            for (uint64_t b = 0; b < nb; b++) {
                wd.f16()[b * n_pad + row] =
                    ggml::gaudi::simtest::f32_to_f16_bits(scale_of(row, b));
            }
            if (row >= n) {
                continue;
            }
            for (uint64_t kk = 0; kk < k; kk++) {
                wq.i8()[(size_t) kk * n_pad + blk * 256 + pos] = (int8_t) code_of(row, kk);
            }
        }
    }

    std::vector<float> run(uint32_t kernel_id) {
        SimTensor o({n, 1}, tpc_lib_api::DATA_F32);
        SimHarness h;
        h.in_defs.inputTensorNr = 4;
        h.load_tensor(&h.in_defs.inputTensors[0], xq);
        h.load_tensor(&h.in_defs.inputTensors[1], xd);
        h.load_tensor(&h.in_defs.inputTensors[2], wq);
        h.load_tensor(&h.in_defs.inputTensors[3], wd);
        h.in_defs.outputTensorNr = 1;
        h.load_tensor(&h.in_defs.outputTensors[0], o);
        EXPECT_EQ(h.instantiate(kernel_id), tpc_lib_api::GLUE_SUCCESS);
        std::vector<tpc_tests::TensorDesc2> d = { xq.descriptor(), xd.descriptor(),
                                                  wq.descriptor(), wd.descriptor(),
                                                  o.descriptor() };
        h.run(d);
        return std::vector<float>(o.f32(), o.f32() + n);
    }

    std::vector<float> reference() {
        const bool plant = plant_ref();
        std::vector<float> want(n);
        for (uint64_t row = 0; row < n; row++) {
            double acc = 0.0;
            for (uint64_t kk = 0; kk < k; kk++) {
                const uint64_t b = kk / 32;
                acc += (double) act_of(kk) * (double) xd_value(b) *
                       (double) code_of(row, kk) * (double) scale_of(row, b);
            }
            want[row] = plant ? (float) (acc * 2.0 + 1.0) : (float) acc;
        }
        return want;
    }
};

// Bitwise C == shipped on the same fixture; small shapes also check the CPU
// reference (the planted one under SIM_PLANT_REF).
void check_pair(uint64_t k, uint64_t n, bool fast) {
    Fixture f(k, n, fast);
    const std::vector<float> c   = f.run(GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_C);
    const std::vector<float> ref = f.run(GGML_GAUDI2_KERNEL_GEMV_Q8_0);
    ASSERT_EQ(c.size(), ref.size());
    ASSERT_EQ(memcmp(c.data(), ref.data(), sizeof(float) * n), 0)
        << "C and the shipped body differ (k=" << k << " n=" << n
        << ", nb=" << f.nb << ", last group " << f.nb - 64 * (f.nb / 64) << " blocks)";
    if (!fast) {
        const std::vector<float> want = f.reference();
        for (uint64_t row = 0; row < n; row++) {
            EXPECT_NEAR(c[row], want[row], 1e-4 * std::fabs(want[row]) + 1e-2)
                << "row " << row
                << (plant_ref() ? " (SIM_PLANT_REF=1: reference is planted)"
                                : " (true reference)");
        }
    }
}

std::vector<unsigned char> glue_blob(uint32_t kernel) {
    SimTensor xq_t({256, 1}, tpc_lib_api::DATA_I8);
    SimTensor xd_t({8, 1}, tpc_lib_api::DATA_F32);
    SimTensor wq_t({256 * 256}, tpc_lib_api::DATA_I8);
    SimTensor wd_t({256, 8}, tpc_lib_api::DATA_F16);
    SimTensor o_t({256, 1}, tpc_lib_api::DATA_F32);

    SimHarness h;
    h.in_defs.inputTensorNr = 4;
    h.load_tensor(&h.in_defs.inputTensors[0], xq_t);
    h.load_tensor(&h.in_defs.inputTensors[1], xd_t);
    h.load_tensor(&h.in_defs.inputTensors[2], wq_t);
    h.load_tensor(&h.in_defs.inputTensors[3], wd_t);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o_t);

    EXPECT_EQ(h.instantiate(kernel), tpc_lib_api::GLUE_SUCCESS);
    const unsigned char * p = (const unsigned char *) h.out_defs.kernel.kernelElf;
    return std::vector<unsigned char>(p, p + h.out_defs.kernel.elfSize);
}

bool same_blob(const std::vector<unsigned char> & a, const std::vector<unsigned char> & b) {
    return a.size() == b.size() && memcmp(a.data(), b.data(), a.size()) == 0;
}

}  // namespace

TEST(GemvQ8_0_LanesCGaudi2, BlobIdentity) {
    const std::vector<unsigned char> c       = glue_blob(GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_C);
    const std::vector<unsigned char> shipped = glue_blob(GGML_GAUDI2_KERNEL_GEMV_Q8_0);
    ASSERT_FALSE(c.empty());
    ASSERT_FALSE(shipped.empty()) << "the shipped blob came back empty (instantiate refused)";

    auto sym = [](const char * n) { return (const unsigned char *) dlsym(RTLD_DEFAULT, n); };
    const unsigned char * cs = sym("_binary___gemv_q8_0_lanes_c_gaudi2_o_start");
    const unsigned char * ce = sym("_binary___gemv_q8_0_lanes_c_gaudi2_o_end");
    ASSERT_NE(cs, nullptr) << "C .o symbols not found in the glue .so";
    ASSERT_NE(ce, nullptr);
    const size_t clen = (size_t) (ce - cs);
    ASSERT_GT(clen, 0u);
    ASSERT_EQ(c.size(), clen) << "the C id did not resolve to the C .o";
    EXPECT_EQ(memcmp(c.data(), cs, clen), 0);
    EXPECT_FALSE(same_blob(c, shipped))
        << "the C and shipped ids carry the same blob -- the bitwise cases would be vacuous";
}

// the model-free probe shape: nb=64 = one full group
TEST(GemvQ8_0_LanesCGaudi2, K2048N8192Prod) { check_pair(2048, 8192, /*fast=*/true); }
// nb=448 = 7 full groups (the residual GEMV's K)
TEST(GemvQ8_0_LanesCGaudi2, K14336N512) { check_pair(14336, 512, /*fast=*/false); }
// nb=64 and nb=65: a full group and a 1-block tail group that reads 63 poisoned
// lanes past nb (never broadcast)
TEST(GemvQ8_0_LanesCGaudi2, K2048N64)  { check_pair(2048, 64, /*fast=*/false); }
TEST(GemvQ8_0_LanesCGaudi2, K2080N64)  { check_pair(2080, 64, /*fast=*/false); }
