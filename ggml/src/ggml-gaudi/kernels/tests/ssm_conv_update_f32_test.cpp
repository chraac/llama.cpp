// kernels/tests/ssm_conv_update_f32_test.cpp — h1479 L3 executing-OUTPUT sim
// twin for ssm_conv_update_f32_gaudi2, the decode conv-update body derived
// from GaudiRT's causal_conv1d_update (Apache-2.0; see NOTICE).
//
// Operand order and descriptors (contiguous 1-D, as the dispatch builds them):
//   v        {4*ch}   f32   the concatenated window [h0,h1,h2,x] per channel
//                           (the GGML_OP_CONCAT output, ggml {4, ch}: element
//                           (c, k) at 4c + k); one 64-lane load at {4*c} holds
//                           16 channels x 4 taps (lane 4j + k = (c + j, k))
//   weight   {4*ch}   f32   ggml conv weight {4, ch} flattened
//   dir_tab  {1536}   u8    six 256-B f32 shuffle direction vectors:
//                           [0]=r1, [256]=r2, [512]=cA, [768]=cB, [1024]=snA,
//                           [1280]=snB
//   out      {ch}     f32   conv output
//   state_wr {3*ch}   f32   the shifted state [h1, h2, x] per channel (slot k
//                           of channel c at 3c + k)
//
// One work item owns up to 64 channels in 16 four-channel blocks c = c0 + 4q;
// n = min(4, ch - c); the stores are partial (last = n - 1 output lanes,
// 3n - 1 state lanes).
//
// SIM-SPECIFIC DIRECTION TABLE. The vendor simulator models the NAIVE one-byte
// shuffle rule (source = (l & ~15) | (bit5(dir) ? 8 : 0) | (dir & 7)), under
// which the 4-lane compaction [0,4,8,12] and the state gather are single
// shuffles. The card's measured rule (own byte, and the half-select bit is bit
// 5 of a SECOND lane's direction byte — see gaudi-conv-update-dirs.h) makes
// each a sum of two disjoint-lane shuffles. The kernel body is the same in
// both cases: it computes O = shuf(P2, cA) + shuf(P2, cB) and
// N = shuf(V, snA) + shuf(V, snB). This twin therefore passes sim tables:
// r1/r2 copied from the card table (they are pair exchanges and valid under
// both rules), cA/snA the naive single-shuffle encodings of the compaction and
// state gather, cB/snB all-zero (every lane disabled -> income 0). The card
// tables and the decomposition are validated by the host twin
// (tests/test-gaudi-ssm-conv-update-twin.cpp, whose shim implements the card
// rule) and on silicon.
//
// The run is partitioned one index-space point (64 channels) per
// RunSimulation — the 1.24.2 test core's partial-store overrun workaround
// (sim_test.hpp, copy_packed_f32_test.cpp): the kernel's stores are partial,
// so a whole-index-space call is unsafe. Each point shifts the descriptor base
// by its channel offset and shrinks dim0 to the point's extent.
//
// Oracles:
//   1. a CPU reference of the decode conv + state shift (ggml's
//      ggml_compute_forward_ssm_conv_f32 and build_conv_state_store
//      semantics), double accumulated, tolerance 1e-6*|want| + 1e-5 (the
//      shipped conv body's twin tolerance);
//   2. a non-vacuity check: every out element must be written (a -777
//      sentinel), the state shift is bit-exact, and a second token on the
//      shifted state must match (the in-place state walk);
//   3. the body's own glue id (109) instantiates a non-empty blob > 64 B.
//
// BITE HOOK (SIM_PLANT_REF=1): the reference reverses the tap order while the
// values vary with tap and token, so every comparator FAILs.

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "sim_test.hpp"
#include "../../gaudi-conv-update-dirs.h"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_SSM_CONV_UPDATE_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

bool plant_ref() {
    const char * p = getenv("SIM_PLANT_REF");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0;
}

// Naive-rule direction table for the simulator: r1/r2 from the card table,
// cA/snA the naive single-shuffle compaction / state gather, cB/snB all zero.
void sim_dir_table(uint8_t * out) {
    ggml::gaudi::conv_update_dir_table(out);
    auto enc_naive = [](int s) -> uint8_t { return (uint8_t) (0x80 | (s & 7) | ((s & 8) << 2)); };
    for (int l = 0; l < 64; l++) {
        const int o    = l & 15;
        const int s_c  = 4 * (o & 3);              // lane j <- lane 4j ([0,4,8,12] repeating)
        const int s_sn = 4 * (o / 3) + o % 3 + 1;  // window [1,2,3,5,6,7,9,10,11,13,14,15]
        for (int b = 0; b < 4; b++) {
            out[512 + 4 * l + b]  = enc_naive(s_c);   // cA
            out[768 + 4 * l + b]  = 0;               // cB: no lanes enabled
            out[1024 + 4 * l + b] = enc_naive(s_sn);  // snA
            out[1280 + 4 * l + b] = 0;               // snB: no lanes enabled
        }
    }
}

void run_update_case(uint64_t ch, uint64_t tokens) {
    const uint64_t tiles = (ch + 63) / 64;
    SimTensor win({ 4 * ch, 1, 1, 1 }, tpc_lib_api::DATA_F32);
    SimTensor w({ 4 * ch, 1, 1, 1 }, tpc_lib_api::DATA_F32);
    SimTensor dir_t({ 1536, 1, 1, 1 }, tpc_lib_api::DATA_U8);
    SimTensor out({ ch, 1, 1, 1 }, tpc_lib_api::DATA_F32);
    SimTensor st_out({ 3 * ch, 1, 1, 1 }, tpc_lib_api::DATA_F32);
    sim_dir_table(dir_t.u8());

    uint32_t seed = 0x434f4e56u + (uint32_t) ch;
    for (uint64_t i = 0; i < 4 * ch; i++) {
        w.f32()[i] = 0.8f * simtest::lcg_f32(seed);
    }
    std::vector<float> state((size_t) 3 * ch);
    for (uint64_t i = 0; i < 3 * ch; i++) {
        state[i] = 1.5f * simtest::lcg_f32(seed);
    }

    const bool plant = plant_ref();

    for (uint64_t t = 0; t < tokens; t++) {
        std::vector<float> x((size_t) ch);
        // per-channel values (xseed advances in the inner loop so channels
        // differ; a swapped channel lane or a lane broadcast cannot pass)
        uint32_t xseed = seed + (uint32_t) (1 + t);
        for (uint64_t i = 0; i < ch; i++) {
            x[i] = 2.0f * simtest::lcg_f32(xseed);
        }
        // the window the graph's CONCAT would write: [h0, h1, h2, x]
        for (uint64_t c = 0; c < ch; c++) {
            win.f32()[4 * c + 0] = state[3 * c + 0];
            win.f32()[4 * c + 1] = state[3 * c + 1];
            win.f32()[4 * c + 2] = state[3 * c + 2];
            win.f32()[4 * c + 3] = x[c];
        }
        for (uint64_t i = 0; i < ch; i++) {
            out.f32()[i] = -777.0f;  // sentinel: every channel must be written
        }
        for (uint64_t i = 0; i < 3 * ch; i++) {
            st_out.f32()[i] = -777.0f;
        }

        // independent CPU reference for this token
        std::vector<double> want(ch, 0.0);
        for (uint64_t c = 0; c < ch; c++) {
            const double taps[4] = {
                (double) state[3 * c + 0], (double) state[3 * c + 1],
                (double) state[3 * c + 2], (double) x[c],
            };
            double sum = 0.0;
            for (uint64_t k = 0; k < 4; k++) {
                const uint64_t tap = plant ? (3 - k) : k;
                sum += taps[tap] * (double) w.f32()[4 * c + k];
            }
            want[c] = sum;
        }

        tpc_tests::TensorDesc2 base[5] = {
            win.descriptor(), w.descriptor(), dir_t.descriptor(), out.descriptor(), st_out.descriptor(),
        };

        SimHarness h;
        h.in_defs.inputTensorNr = 3;
        h.load_tensor(&h.in_defs.inputTensors[0], win);
        h.load_tensor(&h.in_defs.inputTensors[1], w);
        h.load_tensor(&h.in_defs.inputTensors[2], dir_t);
        h.in_defs.outputTensorNr = 2;
        h.load_tensor(&h.in_defs.outputTensors[0], out);
        h.load_tensor(&h.in_defs.outputTensors[1], st_out);
        ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_SSM_CONV_UPDATE_F32), tpc_lib_api::GLUE_SUCCESS);
        h.out_defs.indexSpaceGeometry[0] = 1;  // one work point per RunSimulation

        for (uint64_t it = 0; it < tiles; it++) {
            const uint64_t c0  = it * 64;
            const uint64_t len = (ch - c0 < 64) ? (ch - c0) : 64;
            h.in_defs.inputTensors[0].geometry.maxSizes[0] = 4 * len;
            h.in_defs.inputTensors[1].geometry.maxSizes[0] = 4 * len;
            h.in_defs.inputTensors[2].geometry.maxSizes[0] = 1536;
            h.in_defs.outputTensors[0].geometry.maxSizes[0] = len;
            h.in_defs.outputTensors[1].geometry.maxSizes[0] = 3 * len;
            tpc_tests::TensorDesc2 d[5] = { base[0], base[1], base[2], base[3], base[4] };
            // point `it` starts at channel c0: the flat views shift their base
            // by the channel offset and dim0 shrinks to this point's extent
            // (the kernel walks c = 4q relative to the point's base)
            d[0].baseAddrUnion.baseAddr += 4 * c0 * 4;
            d[0].dimDescriptors[0].size = (uint32_t) (4 * len);
            d[1].baseAddrUnion.baseAddr += 4 * c0 * 4;
            d[1].dimDescriptors[0].size = (uint32_t) (4 * len);
            d[3].baseAddrUnion.baseAddr += c0 * 4;
            d[3].dimDescriptors[0].size = (uint32_t) len;
            d[4].baseAddrUnion.baseAddr += 3 * c0 * 4;
            d[4].dimDescriptors[0].size = (uint32_t) (3 * len);

            std::vector<tpc_tests::TensorDesc2> descs(d, d + 5);
            h.run(descs);
        }

        // out: every channel written and within tolerance
        for (uint64_t c = 0; c < ch; c++) {
            ASSERT_NE(out.f32()[c], -777.0f) << "out channel " << c << " unwritten";
            EXPECT_NEAR((double) out.f32()[c], want[c], 1e-6 * std::fabs(want[c]) + 1e-5)
                << "out channel " << c << " token " << t << " (ch " << ch << ")";
        }
        // state: [h1, h2, x] bit-exact (the shift copies the f32 bits)
        for (uint64_t c = 0; c < ch; c++) {
            EXPECT_EQ(st_out.f32()[3 * c + 0], state[3 * c + 1]) << "state slot 0 channel " << c << " token " << t;
            EXPECT_EQ(st_out.f32()[3 * c + 1], state[3 * c + 2]) << "state slot 1 channel " << c << " token " << t;
            EXPECT_EQ(st_out.f32()[3 * c + 2], x[c]) << "state slot 2 channel " << c << " token " << t;
        }

        // next token starts from the shifted state
        for (uint64_t i = 0; i < 3 * ch; i++) {
            state[i] = st_out.f32()[i];
        }
    }
}

}  // namespace

TEST(SsmConvUpdateF32Gaudi2, C1TailT2) { run_update_case(1, 2); }
TEST(SsmConvUpdateF32Gaudi2, C12TailT2) { run_update_case(12, 2); }
TEST(SsmConvUpdateF32Gaudi2, C16T2) { run_update_case(16, 2); }
TEST(SsmConvUpdateF32Gaudi2, C64T1) { run_update_case(64, 1); }
TEST(SsmConvUpdateF32Gaudi2, C65TailT2) { run_update_case(65, 2); }
TEST(SsmConvUpdateF32Gaudi2, C100TailT2) { run_update_case(100, 2); }
TEST(SsmConvUpdateF32Gaudi2, C128T1) { run_update_case(128, 1); }
TEST(SsmConvUpdateF32Gaudi2, C130TailT1) { run_update_case(130, 1); }
TEST(SsmConvUpdateF32Gaudi2, C10240Shape27BT1) { run_update_case(10240, 1); }

TEST(SsmConvUpdateF32Gaudi2, BlobNonEmpty) {
    SimTensor v({ 4 * 64, 1, 1, 1 }, tpc_lib_api::DATA_F32);
    SimTensor w({ 4 * 64, 1, 1, 1 }, tpc_lib_api::DATA_F32);
    SimTensor dir_t({ 1536, 1, 1, 1 }, tpc_lib_api::DATA_U8);
    SimTensor out({ 64, 1, 1, 1 }, tpc_lib_api::DATA_F32);
    SimTensor st({ 3 * 64, 1, 1, 1 }, tpc_lib_api::DATA_F32);
    SimHarness h;
    h.in_defs.inputTensorNr = 3;
    h.load_tensor(&h.in_defs.inputTensors[0], v);
    h.load_tensor(&h.in_defs.inputTensors[1], w);
    h.load_tensor(&h.in_defs.inputTensors[2], dir_t);
    h.in_defs.outputTensorNr = 2;
    h.load_tensor(&h.in_defs.outputTensors[0], out);
    h.load_tensor(&h.in_defs.outputTensors[1], st);
    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_SSM_CONV_UPDATE_F32), tpc_lib_api::GLUE_SUCCESS);
    ASSERT_GT(h.out_defs.kernel.elfSize, 64u) << "implausibly small embedded ELF (a refused instantiate)";
}
