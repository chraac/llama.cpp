// kernels/tests/gemv_q4_0_blk128shuf_xp_test.cpp — h1234 sim proof for
// gemv_q4_0_blk128shuf_xp_gaudi2: the shipped blk128 decode body with the
// per-block x_d scalar load replaced by one f32 shuffle from the packed
// activation plane's dead bytes.
//
// The plane is built exactly as the XD_IN_PLANE producer writes it: the code
// layout documented in gemv_q4_0_blk128shuf_gaudi2.c's prologue, plus the
// block's f32 scale (the same bits stored in x_d) at f32 element 2 of every
// 64-byte group of all four 256-B vectors (bytes 8..11, 72..75, 136..139,
// 200..203). Bytes 0..7 of each group remain the i8-gather codes.
//
// Two assertions:
//   1. ON (stuffed plane): the xp body and gemv_q4_0_blk128bias with a zero
//      bias (the shipped arithmetic body, scale from x_d) produce BITWISE
//      identical output on the same plane, and match the CPU reference.
//   2. OFF (knob off = no stuffing): the shipped-arithmetic body is bitwise
//      identical on the stuffed and unstuffed planes -- the 16 positions are
//      dead to every blk128 i8 gather, so the shipped path cannot be perturbed.
//
// Same fixture shapes as gemv_q4_0_blk128bias_test.cpp; nc == 1 only (the
// simulator does not model this body's nc > 1 activation column -- see the
// DISABLED_BatchAxisSimGap case there).

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128BIAS;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128SHUF_XP;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;
using ggml::gaudi::simtest::sim_act_slack_bytes;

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
        case 0: return 0x3800;
        case 1: return 0x3C00;
        default: return 0x3E00;
    }
}

int act_of(uint64_t kk) {
    return (int) (((kk * 7 + 11) % 61) - 30);  // 7-bit signed
}

int qsig_of(uint64_t row, uint64_t kk) {
    return (int) (((row * 3 + kk * 5) % 16) - 8);  // q4_0 signed [-8, 7]
}

struct Fixture {
    uint64_t nb, k, n, n_pad;
    SimTensor xq, xd, wq, wd, bias;

    Fixture(uint64_t k_, uint64_t n_, bool stuff)
        : nb(k_ / 32), k(k_), n(n_), n_pad((n_ + 511) / 512 * 512),
          xq({nb * 1024, 1}, tpc_lib_api::DATA_I8, sim_act_slack_bytes()),
          xd({nb, 1}, tpc_lib_api::DATA_F32),
          wq({(k / 2) * n_pad}, tpc_lib_api::DATA_I8),
          wd({n_pad, nb}, tpc_lib_api::DATA_F16),
          bias({n}, tpc_lib_api::DATA_F32) {
        // packed plane: byte l of vector j = code 8j + (l & 7), then the scale
        for (uint64_t b = 0; b < nb; b++) {
            for (uint64_t j = 0; j < 4; j++) {
                for (uint64_t l = 0; l < 256; l++) {
                    xq.i8()[b * 1024 + j * 256 + l] = (int8_t) act_of(b * 32 + 8 * j + (l & 7));
                }
            }
            xd.f32()[b] = f16_value(b + 1);
            if (stuff) {
                // the scale's exact f32 bits at f32 element 2 of every
                // 64-byte group of every 256-B vector
                for (uint64_t j = 0; j < 4; j++) {
                    for (uint64_t t = 0; t < 4; t++) {
                        const size_t off = (size_t) b * 1024 + (size_t) j * 256 + 8 + 64 * t;
                        memcpy(&xq.u8()[off], &xd.f32()[b], 4);
                    }
                }
            }
        }
        for (uint64_t row = 0; row < n; row++) {
            bias.f32()[row] = 0.0f;
        }
        for (uint64_t row = 0; row < n_pad; row++) {
            for (uint64_t b = 0; b < nb; b++) {
                wd.f16()[b * n_pad + row] = f16_bits_for_value(row + b);
            }
        }
        std::vector<uint8_t> qplane((size_t) (k / 2) * n_pad, 0);
        for (uint64_t row = 0; row < n_pad; row++) {
            const uint64_t rb = row / 512;
            const uint64_t r  = row % 128;
            const uint64_t bi = (row % 512) / 128;
            for (uint64_t kk = 0; kk < k; kk++) {
                const uint64_t b    = kk / 32;
                const uint64_t e    = kk % 32;
                const uint64_t cc   = e / 4;
                const uint64_t ee   = e % 4;
                const uint64_t pos  = 2 * r + ee / 2;
                const uint64_t idx  = rb * (nb * 8192) + b * 8192 + bi * 2048 + cc * 256 + pos;
                const uint8_t  code = (uint8_t) (qsig_of(row, kk) + 8);
                qplane[(size_t) idx] |= (ee & 1) ? (uint8_t) ((code & 0x0F) << 4)
                                                 : (uint8_t) (code & 0x0F);
            }
        }
        memcpy(wq.u8(), qplane.data(), qplane.size());
    }

    std::vector<float> run_xp() {
        SimTensor o({n, 1}, tpc_lib_api::DATA_F32);
        SimHarness h;
        h.in_defs.inputTensorNr = 4;
        h.load_tensor(&h.in_defs.inputTensors[0], xq);
        h.load_tensor(&h.in_defs.inputTensors[1], xd);
        h.load_tensor(&h.in_defs.inputTensors[2], wq);
        h.load_tensor(&h.in_defs.inputTensors[3], wd);
        h.in_defs.outputTensorNr = 1;
        h.load_tensor(&h.in_defs.outputTensors[0], o);
        EXPECT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128SHUF_XP),
                  tpc_lib_api::GLUE_SUCCESS);
        std::vector<tpc_tests::TensorDesc2> d = { xq.descriptor(), xd.descriptor(),
                                                  wq.descriptor(), wd.descriptor(),
                                                  o.descriptor() };
        h.run(d);
        return std::vector<float>(o.f32(), o.f32() + n);
    }

    std::vector<float> run_shipped() {
        SimTensor o({n, 1}, tpc_lib_api::DATA_F32);
        SimHarness h;
        h.in_defs.inputTensorNr = 5;
        h.load_tensor(&h.in_defs.inputTensors[0], xq);
        h.load_tensor(&h.in_defs.inputTensors[1], xd);
        h.load_tensor(&h.in_defs.inputTensors[2], wq);
        h.load_tensor(&h.in_defs.inputTensors[3], wd);
        h.load_tensor(&h.in_defs.inputTensors[4], bias);
        h.in_defs.outputTensorNr = 1;
        h.load_tensor(&h.in_defs.outputTensors[0], o);
        EXPECT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128BIAS),
                  tpc_lib_api::GLUE_SUCCESS);
        std::vector<tpc_tests::TensorDesc2> d = { xq.descriptor(), xd.descriptor(),
                                                  wq.descriptor(), wd.descriptor(),
                                                  bias.descriptor(), o.descriptor() };
        h.run(d);
        return std::vector<float>(o.f32(), o.f32() + n);
    }
};

void run_on_case(uint64_t k, uint64_t n) {
    Fixture f(k, n, /*stuff=*/true);
    const std::vector<float> xp  = f.run_xp();
    const std::vector<float> ref = f.run_shipped();

    // 1) both bodies agree bit-for-bit on the same stuffed plane
    ASSERT_EQ(memcmp(xp.data(), ref.data(), sizeof(float) * n), 0)
        << "xp and shipped-arithmetic outputs differ";

    // 2) the CPU reference: integer dot per block, fp16 weight scale, f32
    //    activation scale, no bias (tolerance = f32 block accumulation)
    for (uint64_t row = 0; row < n; row++) {
        double want = 0.0;
        for (uint64_t b = 0; b < f.nb; b++) {
            int32_t isum = 0;
            for (uint64_t e = 0; e < 32; e++) {
                isum += qsig_of(row, b * 32 + e) * act_of(b * 32 + e);
            }
            want += (double) isum * (double) f16_value(row + b) * (double) f.xd.f32()[b];
        }
        EXPECT_NEAR(xp[row], want, 1e-5 * std::fabs(want) + 1e-2)
            << "row " << row;
    }
}

}  // namespace

// one 512-row item, one 32-k block
TEST(GemvQ4_0Blk128ShufXpGaudi2, K32N512Stuffed)  { run_on_case(32, 512); }
// two 512-row items and two 32-k blocks
TEST(GemvQ4_0Blk128ShufXpGaudi2, K64N1024Stuffed) { run_on_case(64, 1024); }
// tail: the 2nd 512-row item is only partly in the output
TEST(GemvQ4_0Blk128ShufXpGaudi2, K64N768Tail)     { run_on_case(64, 768); }

// knob OFF: the shipped-arithmetic body is bitwise identical with and without
// the plane's dead-byte stuffing.
TEST(GemvQ4_0Blk128ShufXpGaudi2, ShippedBodyDeadBytesIgnored) {
    Fixture stuffed(64, 1024, /*stuff=*/true);
    Fixture plain(64, 1024, /*stuff=*/false);
    const std::vector<float> a = stuffed.run_shipped();
    const std::vector<float> b = plain.run_shipped();
    ASSERT_EQ(memcmp(a.data(), b.data(), sizeof(float) * 1024), 0)
        << "the shipped arithmetic body moved when the dead bytes were stuffed";
}
