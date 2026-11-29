// kernels/tests/gemv_q4_0_blk128bias_test.cpp — sim golden-value test for
// gemv_q4_0_blk128bias_gaudi2 (h1005): the shipped blk128 decode body with a
// bias-only epilogue, one f32 add per output row after the block loop.
//
// The fixture builds the blk128 PACKED planes exactly as the host does — the
// byte layout is the one gemv_q4_0_blk128shuf_gaudi2.c's prologue documents:
//
//   weight plane, per (512-row item rb, 32-k block b) = [bi 0..3][cc 0..7][256 B],
//   offset = rb*B*8192 + b*8192 + bi*2048 + cc*256 + pos, B = k/32. Chunk cc holds
//   the FOUR consecutive elements 4cc..4cc+3 of the 32-element block, and within
//   its 256-B unit (128 rows r of the bi sub-block):
//     pos 2r   = row r byte 2cc   -> low nibble element 4cc,   high nibble 4cc+1
//     pos 2r+1 = row r byte 2cc+1 -> low nibble element 4cc+2, high nibble 4cc+3
//
//   packed activation plane, per 32-k block = 4 x 256 B: byte l of vector j holds
//   x_q[8j + (l & 7)] (32 replicas of each k), j = 0..3.
//
// The CPU reference therefore computes the plain Q4_0 integer dot per (row, 32-k
// block), scales it by the exact fp16 weight scale and the f32 activation scale,
// accumulates the blocks, then adds the f32 bias (acc first, bias second -- the
// ADD chain's operand order). Scales are exact fp16 (0.5/1.0/1.5), so the only
// tolerance needed is the f32 block accumulation.
//
// BITE HOOK: with SIM_PLANT_REF set the reference is deliberately wrong
// (want = want*2 + 1) and the comparator must FAIL, naming the kernel. Running
// unset restores the true reference. This makes the bite provable in ONE build.

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128BIAS;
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
        case 0: return 0x3800;  // 0.5
        case 1: return 0x3C00;  // 1.0
        default: return 0x3E00;  // 1.5
    }
}

bool plant_ref() {
    const char * p = getenv("SIM_PLANT_REF");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0;
}

void run_blk128bias_case(uint64_t k, uint64_t n, uint64_t nc = 1) {
    ASSERT_EQ(k % 32, 0u);
    ASSERT_GE(n, 1u);
    const uint64_t B     = k / 32;                            // 32-element blocks
    const uint64_t n_pad = (n + 511) / 512 * 512;             // 512-row padded
    const uint64_t plane = B * 1024;                          // x_q per column

    SimTensor xq({plane, nc}, tpc_lib_api::DATA_I8, sim_act_slack_bytes());
    SimTensor xd({B, nc}, tpc_lib_api::DATA_F32);
    SimTensor wq({(k / 2) * n_pad}, tpc_lib_api::DATA_I8);
    SimTensor wd({n_pad, B}, tpc_lib_api::DATA_F16);
    SimTensor bias({n}, tpc_lib_api::DATA_F32);
    SimTensor o({n, nc}, tpc_lib_api::DATA_F32);

    auto act = [](uint64_t c, uint64_t kk) -> int {
        return (int) (((kk * 7 + 11 + c * 5) % 61) - 30);  // 7-bit signed, per column
    };
    auto qsig = [](uint64_t row, uint64_t kk) -> int {
        return (int) (((row * 3 + kk * 5) % 16) - 8);      // q4_0 signed [-8, 7]
    };

    // packed activation plane: byte l of vector j = act[8j + (l & 7)]
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t b = 0; b < B; b++) {
            for (uint64_t j = 0; j < 4; j++) {
                for (uint64_t l = 0; l < 256; l++) {
                    xq.i8()[c * plane + b * 1024 + j * 256 + l] =
                        (int8_t) act(c, b * 32 + 8 * j + (l & 7));
                }
            }
        }
        for (uint64_t b = 0; b < B; b++) {
            xd.f32()[c * B + b] = f16_value(b + c + 1);
        }
    }

    for (uint64_t row = 0; row < n; row++) {
        bias.f32()[row] = (float) ((int) (row % 9) - 4) * 0.375f;
    }
    // w_d: natural row order, block-major
    for (uint64_t row = 0; row < n_pad; row++) {
        for (uint64_t b = 0; b < B; b++) {
            wd.f16()[b * n_pad + row] = f16_bits_for_value(row + b);
        }
    }
    // w_q: the blk128 packed plane, written through the documented inverse
    std::vector<uint8_t> qplane((size_t) (k / 2) * n_pad, 0);
    for (uint64_t row = 0; row < n_pad; row++) {
        const uint64_t rb = row / 512;
        const uint64_t r  = row % 128;
        const uint64_t bi = (row % 512) / 128;
        for (uint64_t kk = 0; kk < k; kk++) {
            const uint64_t b   = kk / 32;
            const uint64_t e   = kk % 32;
            const uint64_t cc  = e / 4;
            const uint64_t ee  = e % 4;
            const uint64_t pos = 2 * r + ee / 2;
            const uint64_t idx = rb * (B * 8192) + b * 8192 + bi * 2048 + cc * 256 + pos;
            const uint8_t  code = (uint8_t) (qsig(row, kk) + 8);
            if ((ee & 1) == 0) {
                qplane[(size_t) idx] |= (uint8_t) (code & 0x0F);
            } else {
                qplane[(size_t) idx] |= (uint8_t) ((code & 0x0F) << 4);
            }
        }
    }
    memcpy(wq.u8(), qplane.data(), qplane.size());

    // reference: integer dot per block, scales in double, then the f32 bias
    std::vector<double> ref((size_t) n * nc, 0.0);
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t row = 0; row < n; row++) {
            double acc = 0.0;
            for (uint64_t b = 0; b < B; b++) {
                int32_t isum = 0;
                for (uint64_t e = 0; e < 32; e++) {
                    isum += qsig(row, b * 32 + e) * act(c, b * 32 + e);
                }
                acc += (double) isum * (double) f16_value(row + b) * (double) xd.f32()[c * B + b];
            }
            ref[(size_t) c * n + row] = acc + (double) bias.f32()[row];
        }
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 5;
    h.load_tensor(&h.in_defs.inputTensors[0], xq);
    h.load_tensor(&h.in_defs.inputTensors[1], xd);
    h.load_tensor(&h.in_defs.inputTensors[2], wq);
    h.load_tensor(&h.in_defs.inputTensors[3], wd);
    h.load_tensor(&h.in_defs.inputTensors[4], bias);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128BIAS), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { xq.descriptor(), xd.descriptor(), wq.descriptor(),
                                                  wd.descriptor(), bias.descriptor(), o.descriptor() };
    h.run(descs);

    const bool plant = plant_ref();
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t row = 0; row < n; row++) {
            const double want = plant ? ref[(size_t) c * n + row] * 2.0 + 1.0
                                      : ref[(size_t) c * n + row];
            EXPECT_NEAR(o.f32()[c * n + row], want, 1e-5 * std::fabs(want) + 1e-2)
                << "gemv_q4_0_blk128bias column " << c << " row " << row;
        }
    }
}

}  // namespace

// one 512-row item, one 32-k block
TEST(GemvQ4_0Blk128BiasGaudi2, K32N512)      { run_blk128bias_case(32, 512); }
// two 512-row items and two 32-k blocks
TEST(GemvQ4_0Blk128BiasGaudi2, K64N1024)     { run_blk128bias_case(64, 1024); }
// tail: the 2nd 512-row item is only partly in the output (n_pad = 1024 > n)
TEST(GemvQ4_0Blk128BiasGaudi2, K64N768Tail)  { run_blk128bias_case(64, 768); }

// SIM GAP (measured, this build): the simulator does not map the access
// pattern's index-space dim1 onto the x_q TENSOR-LOAD column, so a nc>1 work
// point reads column 0's activation while x_d (an explicit {b,c} gen_addr) and
// the output advance per column. Concretely at col1/row0 the kernel returns
// 232.5 = the col0-activation/col1-scale value, while the col1-activation
// reference is 401.25. The batch (nc>1) axis is therefore NOT sim-modelable for
// this body; it stays covered by the card op bite (test-backend-ops). Disabled
// so a nc=1 green run is not masked by a sim-fidelity failure -- the same shape
// as CopyPackedF32Gaudi2.DISABLED_WholeIndexSpaceOverrun.
TEST(GemvQ4_0Blk128BiasGaudi2, DISABLED_BatchAxisSimGap) { run_blk128bias_case(32, 512, 3); }
