// kernels/tests/gemv_q8_0_lanes_const_test.cpp — h1264 item 0: the sim exactness
// gate for gemv_q8_0_lanes_const_gaudi2, the shipped Q8_0 decode GEMV with the
// per-block x_d activation-scale load replaced by the constant 1.0.
//
// The contract:
//   1. BlobIdentity -- the const glue id resolves to its OWN .o (dlsym on the
//      objcopy symbols) and its bytes differ from the shipped q8_0 blob. A twin
//      that silently carried the shipped blob would make the timing control the
//      shipped body.
//   2. Reference at xs=1 -- with x_d POISONED (-777, a value that is never a
//      scale) the const output matches a CPU integer-dot reference summed with
//      xs = 1 and IGNORING x_d. A body that still read x_d would carry -777
//      through the fold and fail by orders of magnitude; this is the proof the
//      x_d load is gone.
//   3. The shipped body on the SAME planes (real scales) differs from the const
//      body, so the twin is a real timing control, not an alias.
//
// SIM_PLANT_REF=1 corrupts the reference (want*2+1) so the reference case MUST
// fail: a gate that has never failed is not a gate.

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_CONST;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;
using ggml::gaudi::simtest::sim_act_slack_bytes;

namespace {

constexpr float XD_POISON = -777.0f;

bool plant_ref() {
    const char * p = getenv("SIM_PLANT_REF");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0;
}

// activation code: 7-bit signed, matches the bring-up fixture's discipline
int act_of(uint64_t kk) {
    return (int) (((kk * 7 + 11) % 61) - 30);
}

// signed weight code, small enough that 32 products per block stay in int32
int code_of(uint64_t row, uint64_t kk) {
    return (int) (((row * 3 + kk * 5) % 61) - 30);
}

// f16 weight scale, exactly representable (cycled by (row, block))
float scale_of(uint64_t row, uint64_t b) {
    switch ((row + b) % 4) {
        case 0: return 0.25f;
        case 1: return 0.5f;
        case 2: return 0.75f;
        default: return 1.0f;
    }
}

// weight-window byte that the x2 MAC deinterleaves back to accumulator lane
// `loc`: lane L <- 4*(L&63) + 2*((L>>7)&1) + ((L>>6)&1)
uint64_t pos_of_row(uint64_t loc) {
    return 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
}

struct Fixture {
    uint64_t  nb, k, n, n_pad;
    SimTensor xq, xd, wq, wd;

    Fixture(uint64_t k_, uint64_t n_)
        : nb(k_ / 32), k(k_), n(n_), n_pad((n_ + 255) / 256 * 256),
          xq({k_, 1}, tpc_lib_api::DATA_I8, sim_act_slack_bytes()),
          xd({nb, 1}, tpc_lib_api::DATA_F32),
          wq({k_ * n_pad}, tpc_lib_api::DATA_I8),
          wd({n_pad, nb}, tpc_lib_api::DATA_F16) {
        for (uint64_t kk = 0; kk < k; kk++) {
            xq.i8()[kk] = (int8_t) act_of(kk);
        }
        // x_d is present only to be IGNORED; poison it so a residual read shows.
        for (uint64_t b = 0; b < nb; b++) {
            xd.f32()[b] = XD_POISON;
        }
        for (uint64_t row = 0; row < n_pad; row++) {
            const uint64_t blk = row / 256;
            const uint64_t pos = pos_of_row(row % 256);
            // w_d lane loc IS logical row loc: the f16 plane is NOT permuted;
            // only w_q is (the x2 MAC deinterleaves it back to lane loc).
            for (uint64_t b = 0; b < nb; b++) {
                wd.f16()[b * n_pad + row] =
                    ggml::gaudi::simtest::f32_to_f16_bits(scale_of(row, b));
            }
            if (row >= n) {
                continue;  // padded rows: the kernel reads them; zero is fine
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

    // the CPU reference at xs = 1: x_d is NOT read
    std::vector<float> reference() {
        const bool plant = plant_ref();
        std::vector<float> want(n);
        for (uint64_t row = 0; row < n; row++) {
            double acc = 0.0;
            for (uint64_t kk = 0; kk < k; kk++) {
                const uint64_t b = kk / 32;
                acc += (double) act_of(kk) * (double) code_of(row, kk) *
                       (double) scale_of(row, b) * 1.0;  // xs = 1
            }
            want[row] = plant ? (float) (acc * 2.0 + 1.0) : (float) acc;
        }
        return want;
    }
};

void check_reference(uint64_t k, uint64_t n) {
    Fixture f(k, n);
    const std::vector<float> got  = f.run(GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_CONST);
    const std::vector<float> want = f.reference();
    for (uint64_t row = 0; row < n; row++) {
        // The device accumulates each 32-block term in f32, the reference in
        // double; 1e-4 relative still rejects the planted (want*2+1) reference.
        EXPECT_NEAR(got[row], want[row], 1e-4 * std::fabs(want[row]) + 1e-2)
            << "row " << row
            << (plant_ref() ? " (SIM_PLANT_REF=1: reference is planted)"
                            : " (true xs=1 reference)");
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

TEST(GemvQ8_0_LanesConstGaudi2, BlobIdentity) {
    const std::vector<unsigned char> c       = glue_blob(GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_CONST);
    const std::vector<unsigned char> shipped = glue_blob(GGML_GAUDI2_KERNEL_GEMV_Q8_0);
    ASSERT_FALSE(c.empty());
    ASSERT_FALSE(shipped.empty()) << "the shipped blob came back empty (instantiate refused)";

    auto sym = [](const char * n) { return (const unsigned char *) dlsym(RTLD_DEFAULT, n); };
    const unsigned char * cs = sym("_binary___gemv_q8_0_lanes_const_gaudi2_o_start");
    const unsigned char * ce = sym("_binary___gemv_q8_0_lanes_const_gaudi2_o_end");
    ASSERT_NE(cs, nullptr) << "const .o symbols not found in the glue .so";
    ASSERT_NE(ce, nullptr);
    const size_t clen = (size_t) (ce - cs);
    ASSERT_GT(clen, 0u);
    ASSERT_EQ(c.size(), clen) << "the const id did not resolve to the const .o";
    EXPECT_EQ(memcmp(c.data(), cs, clen), 0);
    EXPECT_FALSE(same_blob(c, shipped))
        << "the const and shipped ids carry the same blob -- the twin would be the shipped body";
}

// xs=1 reference with a poisoned x_d: proves the x_d load is gone.
TEST(GemvQ8_0_LanesConstGaudi2, K2048N64)  { check_reference(2048, 64); }
TEST(GemvQ8_0_LanesConstGaudi2, K2048N512) { check_reference(2048, 512); }
TEST(GemvQ8_0_LanesConstGaudi2, K14336N256) { check_reference(14336, 256); }

// On the same planes with REAL scales the const body differs from the shipped
// body -- the twin is a genuine timing control (skipped under the plant: it has
// no reference oracle and the plant arm must stay fast).
TEST(GemvQ8_0_LanesConstGaudi2, DiffersFromShippedOnRealScales) {
    if (plant_ref()) {
        return;
    }
    Fixture f(2048, 512);
    // restore real scales so the shipped body is meaningful
    for (uint64_t b = 0; b < f.nb; b++) {
        f.xd.f32()[b] = 0.5f + (float) (b % 5) * 0.25f;
    }
    const std::vector<float> c       = f.run(GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_CONST);
    const std::vector<float> shipped = f.run(GGML_GAUDI2_KERNEL_GEMV_Q8_0);
    ASSERT_EQ(c.size(), shipped.size());
    EXPECT_NE(0, memcmp(c.data(), shipped.data(), sizeof(float) * f.n))
        << "const and shipped agree on non-unit scales -- xs is not pinned to 1";
}
