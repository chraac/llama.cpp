// kernels/tests/gemv_q8_0_lanes_xdp_test.cpp — h1413: the sim exactness gate for
// gemv_q8_0_lanes_xdp_gaudi2, the Q8_0 decode GEMV reading a packed activation plane
// x_pack (activation bytes come from x_q, only the block scale comes from x_pack).
//
// The plane is built exactly as the producer contract writes it (see
// kernels/tests/quantize_q8_1_packprobe_gaudi2.c): per 32-k block b, four
// 256-B vectors at dim0 offsets b*1024 + j*256 (j = 0..3); byte l of vector j
// is x_q[b*32 + 8*j + (l & 7)]; the block's x_d f32 bits sit at f32 element 2
// of every 64-B group of all four vectors (bytes 8..11, 72..75, 136..139,
// 200..203). x_d is NON-periodic in b (no 16/64-block pattern), so a body that
// reads the wrong lane's scale cannot pass.
//
// Assertions:
//   1. BlobIdentity -- the glue id resolves to its OWN .o (dlsym on the objcopy
//      symbols) and its bytes differ from the shipped `_lanes` blob.
//   2. Bitwise -- on the contract plane the body's output is BITWISE the
//      shipped gemv_q8_0_lanes body's output. The candidate is handed POISONED
//      x_d (x_q stays live: the bytes come from x_q) to prove x_d is never
//      read: the scale comes from the plane.
//   3. Shapes cover multiple full 64-block groups and a partial tail group
//      (nb = 65) plus a non-256-multiple row tail (n = 320).

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_XDP;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;
using ggml::gaudi::simtest::sim_act_slack_bytes;

namespace {

constexpr float XD_POISON = -777.0f;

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
    SimTensor xq, xd, xd_poison, xq_poison, xpack, wq, wd;

    Fixture(uint64_t k_, uint64_t n_, bool fast_)
        : nb(k_ / 32), k(k_), n(n_), n_pad((n_ + 255) / 256 * 256), fast(fast_),
          xq({k_, 1}, tpc_lib_api::DATA_I8, sim_act_slack_bytes()),
          xd({nb, 1}, tpc_lib_api::DATA_F32),
          xd_poison({nb, 1}, tpc_lib_api::DATA_F32),
          xq_poison({k_, 1}, tpc_lib_api::DATA_I8),
          xpack({nb * 1024, 1}, tpc_lib_api::DATA_I8),
          wq({k_ * n_pad}, tpc_lib_api::DATA_I8),
          wd({n_pad, nb}, tpc_lib_api::DATA_F16) {
        for (uint64_t kk = 0; kk < k; kk++) {
            xq.i8()[kk]       = (int8_t) act_of(kk);
            xq_poison.i8()[kk] = (int8_t) 100;  // xp-body poison copy (unused by this test)
        }
        for (uint64_t b = 0; b < nb; b++) {
            xd.f32()[b]        = xd_value(b);
            xd_poison.f32()[b] = XD_POISON;
        }
        // the packed activation plane, verbatim per the producer contract
        for (uint64_t b = 0; b < nb; b++) {
            for (uint64_t j = 0; j < 4; j++) {
                for (uint64_t l = 0; l < 256; l++) {
                    xpack.i8()[b * 1024 + j * 256 + l] = xq.i8()[b * 32 + 8 * j + (l & 7)];
                }
            }
            // the scale's exact f32 bits at f32 element 2 of every 64-B group
            // of every 256-B vector (overwrites the dead bytes 8..11 etc.)
            for (uint64_t j = 0; j < 4; j++) {
                for (uint64_t t = 0; t < 4; t++) {
                    const size_t off = (size_t) b * 1024 + (size_t) j * 256 + 8 + 64 * t;
                    memcpy(&xpack.u8()[off], &xd.f32()[b], 4);
                }
            }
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

    // the candidate body: five inputs, x_d poisoned (never read); the xp body
    // also gets a poisoned x_q (activation bytes come from the plane).
    std::vector<float> run_candidate() {
        SimTensor o({n, 1}, tpc_lib_api::DATA_F32);
        SimHarness h;
        h.in_defs.inputTensorNr = 5;
        h.load_tensor(&h.in_defs.inputTensors[0], xq);
        h.load_tensor(&h.in_defs.inputTensors[1], xd_poison);
        h.load_tensor(&h.in_defs.inputTensors[2], xpack);
        h.load_tensor(&h.in_defs.inputTensors[3], wq);
        h.load_tensor(&h.in_defs.inputTensors[4], wd);
        h.in_defs.outputTensorNr = 1;
        h.load_tensor(&h.in_defs.outputTensors[0], o);
        EXPECT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_XDP), tpc_lib_api::GLUE_SUCCESS);
        std::vector<tpc_tests::TensorDesc2> d = { xq.descriptor(), xd_poison.descriptor(),
                                                  xpack.descriptor(), wq.descriptor(),
                                                  wd.descriptor(), o.descriptor() };
        h.run(d);
        return std::vector<float>(o.f32(), o.f32() + n);
    }

    // the shipped `_lanes` oracle: four inputs, real x_q/x_d
    std::vector<float> run_shipped() {
        SimTensor o({n, 1}, tpc_lib_api::DATA_F32);
        SimHarness h;
        h.in_defs.inputTensorNr = 4;
        h.load_tensor(&h.in_defs.inputTensors[0], xq);
        h.load_tensor(&h.in_defs.inputTensors[1], xd);
        h.load_tensor(&h.in_defs.inputTensors[2], wq);
        h.load_tensor(&h.in_defs.inputTensors[3], wd);
        h.in_defs.outputTensorNr = 1;
        h.load_tensor(&h.in_defs.outputTensors[0], o);
        EXPECT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GEMV_Q8_0), tpc_lib_api::GLUE_SUCCESS);
        std::vector<tpc_tests::TensorDesc2> d = { xq.descriptor(), xd.descriptor(),
                                                  wq.descriptor(), wd.descriptor(),
                                                  o.descriptor() };
        h.run(d);
        return std::vector<float>(o.f32(), o.f32() + n);
    }
};

// Bitwise candidate == shipped on the contract plane.
void check_pair(uint64_t k, uint64_t n, bool fast) {
    Fixture f(k, n, fast);
    const std::vector<float> cand = f.run_candidate();
    const std::vector<float> ref  = f.run_shipped();
    ASSERT_EQ(cand.size(), ref.size());
    ASSERT_EQ(memcmp(cand.data(), ref.data(), sizeof(float) * n), 0)
        << "gemv_q8_0_lanes_xdp and the shipped _lanes body differ (k=" << k << " n=" << n
        << ", nb=" << f.nb << ", last group " << f.nb - 64 * (f.nb / 64) << " blocks)";
}

std::vector<unsigned char> glue_blob(uint32_t kernel, bool with_plane) {
    SimTensor xq_t({256, 1}, tpc_lib_api::DATA_I8);
    SimTensor xd_t({8, 1}, tpc_lib_api::DATA_F32);
    SimTensor xp_t({8 * 1024, 1}, tpc_lib_api::DATA_I8);
    SimTensor wq_t({256 * 256}, tpc_lib_api::DATA_I8);
    SimTensor wd_t({256, 8}, tpc_lib_api::DATA_F16);
    SimTensor o_t({256, 1}, tpc_lib_api::DATA_F32);

    SimHarness h;
    if (with_plane) {
        h.in_defs.inputTensorNr = 5;
        h.load_tensor(&h.in_defs.inputTensors[0], xq_t);
        h.load_tensor(&h.in_defs.inputTensors[1], xd_t);
        h.load_tensor(&h.in_defs.inputTensors[2], xp_t);
        h.load_tensor(&h.in_defs.inputTensors[3], wq_t);
        h.load_tensor(&h.in_defs.inputTensors[4], wd_t);
    } else {
        h.in_defs.inputTensorNr = 4;
        h.load_tensor(&h.in_defs.inputTensors[0], xq_t);
        h.load_tensor(&h.in_defs.inputTensors[1], xd_t);
        h.load_tensor(&h.in_defs.inputTensors[2], wq_t);
        h.load_tensor(&h.in_defs.inputTensors[3], wd_t);
    }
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

TEST(GemvQ8_0LanesXdpGaudi2, BlobIdentity) {
    const std::vector<unsigned char> own     = glue_blob(GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_XDP, /*with_plane=*/true);
    const std::vector<unsigned char> shipped = glue_blob(GGML_GAUDI2_KERNEL_GEMV_Q8_0, /*with_plane=*/false);
    ASSERT_FALSE(own.empty());
    ASSERT_FALSE(shipped.empty()) << "the shipped blob came back empty (instantiate refused)";

    auto sym = [](const char * n) { return (const unsigned char *) dlsym(RTLD_DEFAULT, n); };
    const unsigned char * os = sym("_binary___gemv_q8_0_lanes_xdp_gaudi2_o_start");
    const unsigned char * oe = sym("_binary___gemv_q8_0_lanes_xdp_gaudi2_o_end");
    ASSERT_NE(os, nullptr) << "gemv_q8_0_lanes_xdp .o symbols not found in the glue .so";
    ASSERT_NE(oe, nullptr);
    const size_t olen = (size_t) (oe - os);
    ASSERT_GT(olen, 0u);
    ASSERT_EQ(own.size(), olen) << "the GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_XDP id did not resolve to the gemv_q8_0_lanes_xdp .o";
    EXPECT_EQ(memcmp(own.data(), os, olen), 0);
    EXPECT_FALSE(same_blob(own, shipped))
        << "the gemv_q8_0_lanes_xdp and shipped ids carry the same blob -- the bitwise cases would be vacuous";
}

TEST(GemvQ8_0LanesXdpGaudi2, K1024N512)        { check_pair(1024, 512, /*fast=*/false); }
TEST(GemvQ8_0LanesXdpGaudi2, K2048N512)        { check_pair(2048, 512, /*fast=*/true); }
TEST(GemvQ8_0LanesXdpGaudi2, K2080N320Tail)    { check_pair(2080, 320, /*fast=*/false); }
