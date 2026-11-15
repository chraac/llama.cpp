// kernels/tests/gemv_q4_k_test.cpp — sim golden-value test for
// gemv_q4_k_lanes (D1, h23).
//
// The fixture builds the REPACKED planes exactly as the host repack does:
// within each 256-row block row r sits at byte position
// 4*(r&63) + 2*((r>>7)&1) + ((r>>6)&1) (the x2 MAC's measured lane map), and a
// packed byte holds element 32s+j in its LOW nibble and 32s+j+16 in its HIGH
// one — both inside the same 32-element sub-block, which is what makes one
// int32 accumulator per sub-block legal. ggml's own Q4_K layout pairs (j,
// j+32) across two sub-blocks; the host repack is what re-pairs them.
//
// What this test adds over Q4_0's is the AFFINE half: every sub-block also has
// a fp16 min plane and the activation's own block sum, and the kernel computes
// (int dot * scale - min * sum) * activation_scale. A kernel that dropped the
// min term, or read the sum from the wrong block, fails on the first row.
//
// Scales and mins are exact fp16 values (0.5 / 1.0 / 1.5), so device and
// reference see identical weights; the only tolerance needed is f32
// accumulation.

#include <algorithm>
#include <cmath>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_K;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_K_TOK4;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;
using ggml::gaudi::simtest::sim_act_slack_bytes;

namespace {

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

// weight-window byte that the x2 MAC deinterleaves back to accumulator lane
// `loc`: lane L <- 4*(L&63) + 2*((L>>7)&1) + ((L>>6)&1)
uint64_t pos_of_row(uint64_t loc) {
    return 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
}

void run_q4_k_case(uint64_t k, uint64_t n, uint64_t nc = 1,
                   uint32_t kernel = GGML_GAUDI2_KERNEL_GEMV_Q4_K) {
    ASSERT_EQ(k % 256, 0u);
    const uint64_t nsb   = k / 32;
    const uint64_t n_pad = (n + 255) / 256 * 256;

    SimTensor xq_t({k, nc}, tpc_lib_api::DATA_I8, sim_act_slack_bytes());
    SimTensor xd_t({nsb, nc}, tpc_lib_api::DATA_F32);
    SimTensor xs_t({nsb, nc}, tpc_lib_api::DATA_F32);
    SimTensor wq_t({(k / 2) * n_pad}, tpc_lib_api::DATA_I8);
    SimTensor wd_t({n_pad, nsb}, tpc_lib_api::DATA_F16);
    SimTensor wm_t({n_pad, nsb}, tpc_lib_api::DATA_F16);
    SimTensor o_t({n, nc}, tpc_lib_api::DATA_F32);

    // activation: 7-bit signed, varying per element and per column; the block
    // sum is the exact sum of those int8 values (the quantizer's contract)
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t kk = 0; kk < k; kk++) {
            xq_t.i8()[c * k + kk] = (int8_t) (((kk * 7 + 11 + c * 5) % 61) - 30);
        }
        for (uint64_t b = 0; b < nsb; b++) {
            xd_t.f32()[c * nsb + b] = f16_value(b + c + 1);
            int sum = 0;
            for (uint64_t i = 0; i < 32; i++) {
                sum += xq_t.i8()[c * k + b * 32 + i];
            }
            xs_t.f32()[c * nsb + b] = (float) sum;
        }
    }

    // weights: raw 4-bit codes per (row, k), as the Q4_K repack stores them
    std::vector<int> qw((size_t) k * n);
    for (uint64_t row = 0; row < n; row++) {
        for (uint64_t kk = 0; kk < k; kk++) {
            qw[(size_t) row * k + kk] = (int) ((row * 3 + kk * 5) % 16);
        }
    }

    for (uint64_t row = 0; row < n; row++) {
        const uint64_t blk = row / 256;
        const uint64_t loc = row % 256;
        const uint64_t pos = pos_of_row(loc);
        for (uint64_t s = 0; s < nsb; s++) {
            wd_t.f16()[s * n_pad + row] = f16_bits_for_value(row + s);      // d * sc6
            wm_t.f16()[s * n_pad + row] = f16_bits_for_value(row + s + 1);  // dmin * m6
            for (uint64_t j = 0; j < 16; j++) {
                const uint8_t lo = (uint8_t) qw[(size_t) row * k + s * 32 + j];
                const uint8_t hi = (uint8_t) qw[(size_t) row * k + s * 32 + j + 16];
                wq_t.i8()[(size_t) (s * 16 + j) * n_pad + blk * 256 + pos] =
                    (int8_t) (lo | (hi << 4));
            }
        }
    }

    // reference: per sub-block, (int dot * scale - min * block sum) * act scale
    std::vector<double> ref(n * nc, 0.0);
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t row = 0; row < n; row++) {
            double acc = 0.0;
            for (uint64_t s = 0; s < nsb; s++) {
                int32_t isum = 0;
                for (uint64_t kk = 0; kk < 32; kk++) {
                    isum += qw[(size_t) row * k + s * 32 + kk] *
                            (int) xq_t.i8()[c * k + s * 32 + kk];
                }
                const double wd = f16_value(row + s);
                const double wm = f16_value(row + s + 1);
                acc += ((double) isum * wd - wm * (double) xs_t.f32()[c * nsb + s]) *
                       (double) xd_t.f32()[c * nsb + s];
            }
            ref[c * n + row] = acc;
        }
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 6;
    h.load_tensor(&h.in_defs.inputTensors[0], xq_t);
    h.load_tensor(&h.in_defs.inputTensors[1], xd_t);
    h.load_tensor(&h.in_defs.inputTensors[2], xs_t);
    h.load_tensor(&h.in_defs.inputTensors[3], wq_t);
    h.load_tensor(&h.in_defs.inputTensors[4], wd_t);
    h.load_tensor(&h.in_defs.inputTensors[5], wm_t);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o_t);

    ASSERT_EQ(h.instantiate(kernel), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { xq_t.descriptor(), xd_t.descriptor(), xs_t.descriptor(),
                                                  wq_t.descriptor(), wd_t.descriptor(), wm_t.descriptor(),
                                                  o_t.descriptor() };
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

// ---- h104: the affine gate/up pair (gemv_q4_k_lanes_gu) --------------------
//
// One launch computes two projections. Index space dim0 = 2*nrb: [0, nrb) is
// projection 0 (up -> out_a), [nrb, 2*nrb) projection 1 (gate -> out_b). Each
// half is checked against the CPU reference AND bitwise against two launches
// of the SHIPPED single Q4_K body on the same repacked planes. The two halves
// use different weight patterns, so a kernel that ran one half twice, swapped
// the halves, or dropped the affine min term fails here. The instantiate call
// passes the pair's OWN id (h79 rule): a fall-through would load the single
// ELF, whose 6/1 operand list rejects a 9/2 launch.
namespace {

void fill_q4_k_activation(uint64_t k, uint64_t nc, uint32_t seed, SimTensor & xq_t, SimTensor & xd_t,
                          SimTensor & xs_t) {
    const uint64_t nsb = k / 32;
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t kk = 0; kk < k; kk++) {
            xq_t.i8()[c * k + kk] = (int8_t) (((kk * 7 + 11 + c * 5 + seed * 13) % 61) - 30);
        }
        for (uint64_t b = 0; b < nsb; b++) {
            xd_t.f32()[c * nsb + b] = f16_value(b + c + 1);
            int sum = 0;
            for (uint64_t i = 0; i < 32; i++) {
                sum += xq_t.i8()[c * k + b * 32 + i];
            }
            xs_t.f32()[c * nsb + b] = (float) sum;
        }
    }
}

// repacked planes for one projection; `seed` shifts both the codes and the
// fp16 scale/min walk so the two halves are not interchangeable
void fill_q4_k_weights(uint64_t k, uint64_t n, uint64_t n_pad, uint32_t seed, SimTensor & wq_t,
                       SimTensor & wd_t, SimTensor & wm_t, std::vector<int> & qw) {
    const uint64_t nsb = k / 32;
    qw.assign((size_t) k * n, 0);
    for (uint64_t row = 0; row < n; row++) {
        for (uint64_t kk = 0; kk < k; kk++) {
            qw[(size_t) row * k + kk] = (int) ((row * 3 + kk * 5 + seed * 7) % 16);
        }
    }
    for (uint64_t row = 0; row < n; row++) {
        const uint64_t blk = row / 256;
        const uint64_t pos = pos_of_row(row % 256);
        for (uint64_t s = 0; s < nsb; s++) {
            wd_t.f16()[s * n_pad + row] = f16_bits_for_value(row + s + seed);
            wm_t.f16()[s * n_pad + row] = f16_bits_for_value(row + s + seed + 1);
            for (uint64_t j = 0; j < 16; j++) {
                const uint8_t lo = (uint8_t) qw[(size_t) row * k + s * 32 + j];
                const uint8_t hi = (uint8_t) qw[(size_t) row * k + s * 32 + j + 16];
                wq_t.i8()[(size_t) (s * 16 + j) * n_pad + blk * 256 + pos] =
                    (int8_t) (lo | (hi << 4));
            }
        }
    }
}

void q4_k_cpu_ref(uint64_t k, uint64_t n, uint64_t nc, const std::vector<int> & qw, uint32_t seed,
                  SimTensor & xq_t, SimTensor & xd_t, SimTensor & xs_t, std::vector<double> & ref) {
    const uint64_t nsb = k / 32;
    ref.assign((size_t) n * nc, 0.0);
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t row = 0; row < n; row++) {
            double acc = 0.0;
            for (uint64_t s = 0; s < nsb; s++) {
                int32_t isum = 0;
                for (uint64_t kk = 0; kk < 32; kk++) {
                    isum += qw[(size_t) row * k + s * 32 + kk] * (int) xq_t.i8()[c * k + s * 32 + kk];
                }
                const double wd = f16_value(row + s + seed);
                const double wm = f16_value(row + s + seed + 1);
                acc += ((double) isum * wd - wm * (double) xs_t.f32()[c * nsb + s]) *
                       (double) xd_t.f32()[c * nsb + s];
            }
            ref[c * n + row] = acc;
        }
    }
}

// one launch of the shipped single Q4_K body on prebuilt planes
void run_single_q4_k(uint64_t n, uint64_t nc, SimTensor & xq_t, SimTensor & xd_t, SimTensor & xs_t,
                     SimTensor & wq_t, SimTensor & wd_t, SimTensor & wm_t, SimTensor & o_t) {
    (void) n;
    (void) nc;
    SimHarness h;
    h.in_defs.inputTensorNr = 6;
    h.load_tensor(&h.in_defs.inputTensors[0], xq_t);
    h.load_tensor(&h.in_defs.inputTensors[1], xd_t);
    h.load_tensor(&h.in_defs.inputTensors[2], xs_t);
    h.load_tensor(&h.in_defs.inputTensors[3], wq_t);
    h.load_tensor(&h.in_defs.inputTensors[4], wd_t);
    h.load_tensor(&h.in_defs.inputTensors[5], wm_t);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o_t);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_GEMV_Q4_K), tpc_lib_api::GLUE_SUCCESS);
    std::vector<tpc_tests::TensorDesc2> descs = { xq_t.descriptor(), xd_t.descriptor(), xs_t.descriptor(),
                                                  wq_t.descriptor(), wd_t.descriptor(), wm_t.descriptor(),
                                                  o_t.descriptor() };
    h.run(descs);
}

void expect_bits_equal(SimTensor & a, SimTensor & b, uint64_t count, const char * what) {
    for (uint64_t i = 0; i < count; i++) {
        uint32_t ba = 0, bb = 0;
        memcpy(&ba, &a.f32()[i], 4);
        memcpy(&bb, &b.f32()[i], 4);
        ASSERT_EQ(ba, bb) << what << " element " << i;
    }
}

void run_q4_k_gu_case(uint64_t k, uint64_t n, uint64_t nc) {
    ASSERT_EQ(k % 256, 0u);
    const uint64_t nb    = k / 32;
    const uint64_t n_pad = (n + 255) / 256 * 256;

    // shared activation
    SimTensor xq_t({k, nc}, tpc_lib_api::DATA_I8, sim_act_slack_bytes());
    SimTensor xd_t({nb, nc}, tpc_lib_api::DATA_F32);
    SimTensor xs_t({nb, nc}, tpc_lib_api::DATA_F32);
    fill_q4_k_activation(k, nc, 0, xq_t, xd_t, xs_t);

    // projection 0 = up (seed 1), projection 1 = gate (seed 2)
    SimTensor uq_t({(k / 2) * n_pad}, tpc_lib_api::DATA_I8);
    SimTensor ud_t({n_pad, nb}, tpc_lib_api::DATA_F16);
    SimTensor um_t({n_pad, nb}, tpc_lib_api::DATA_F16);
    SimTensor gq_t({(k / 2) * n_pad}, tpc_lib_api::DATA_I8);
    SimTensor gd_t({n_pad, nb}, tpc_lib_api::DATA_F16);
    SimTensor gm_t({n_pad, nb}, tpc_lib_api::DATA_F16);
    std::vector<int> uqw, gqw;
    fill_q4_k_weights(k, n, n_pad, 1, uq_t, ud_t, um_t, uqw);
    fill_q4_k_weights(k, n, n_pad, 2, gq_t, gd_t, gm_t, gqw);

    SimTensor uo_t({n, nc}, tpc_lib_api::DATA_F32);
    SimTensor go_t({n, nc}, tpc_lib_api::DATA_F32);

    // the pair launch (kernel order: x_q, x_d, x_s, up w, gate w, out up, out gate)
    {
        SimHarness h;
        h.in_defs.inputTensorNr = 9;
        h.load_tensor(&h.in_defs.inputTensors[0], xq_t);
        h.load_tensor(&h.in_defs.inputTensors[1], xd_t);
        h.load_tensor(&h.in_defs.inputTensors[2], xs_t);
        h.load_tensor(&h.in_defs.inputTensors[3], uq_t);
        h.load_tensor(&h.in_defs.inputTensors[4], ud_t);
        h.load_tensor(&h.in_defs.inputTensors[5], um_t);
        h.load_tensor(&h.in_defs.inputTensors[6], gq_t);
        h.load_tensor(&h.in_defs.inputTensors[7], gd_t);
        h.load_tensor(&h.in_defs.inputTensors[8], gm_t);
        h.in_defs.outputTensorNr = 2;
        h.load_tensor(&h.in_defs.outputTensors[0], uo_t);
        h.load_tensor(&h.in_defs.outputTensors[1], go_t);

        ASSERT_EQ(h.instantiate(ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_K_GU),
                  tpc_lib_api::GLUE_SUCCESS);

        std::vector<tpc_tests::TensorDesc2> descs = {
            xq_t.descriptor(), xd_t.descriptor(), xs_t.descriptor(), uq_t.descriptor(),
            ud_t.descriptor(), um_t.descriptor(), gq_t.descriptor(), gd_t.descriptor(),
            gm_t.descriptor(), uo_t.descriptor(), go_t.descriptor(),
        };
        h.run(descs);
    }

    // controls: the shipped single body, once per projection, same planes
    SimTensor uo_single({n, nc}, tpc_lib_api::DATA_F32);
    SimTensor go_single({n, nc}, tpc_lib_api::DATA_F32);
    run_single_q4_k(n, nc, xq_t, xd_t, xs_t, uq_t, ud_t, um_t, uo_single);
    run_single_q4_k(n, nc, xq_t, xd_t, xs_t, gq_t, gd_t, gm_t, go_single);

    expect_bits_equal(uo_t, uo_single, n * nc, "pair up vs single up");
    expect_bits_equal(go_t, go_single, n * nc, "pair gate vs single gate");

    // and the arithmetic oracle, so a wrong pair cannot agree with a wrong single
    std::vector<double> ref_up, ref_gate;
    q4_k_cpu_ref(k, n, nc, uqw, 1, xq_t, xd_t, xs_t, ref_up);
    q4_k_cpu_ref(k, n, nc, gqw, 2, xq_t, xd_t, xs_t, ref_gate);
    for (uint64_t c = 0; c < nc; c++) {
        for (uint64_t row = 0; row < n; row++) {
            EXPECT_NEAR(uo_t.f32()[c * n + row], ref_up[c * n + row],
                        1e-5 * std::fabs(ref_up[c * n + row]) + 1e-2)
                << "up column " << c << " row " << row;
            EXPECT_NEAR(go_t.f32()[c * n + row], ref_gate[c * n + row],
                        1e-5 * std::fabs(ref_gate[c * n + row]) + 1e-2)
                << "gate column " << c << " row " << row;
        }
    }
}

}  // namespace

TEST(GemvQ4_KGaudi2, K256N256)     { run_q4_k_case(256, 256); }
TEST(GemvQ4_KGaudi2, K512N512)     { run_q4_k_case(512, 512); }
// tail: N is not a 256 multiple, so the last block's stores run past the real N
TEST(GemvQ4_KGaudi2, K256N300Tail) { run_q4_k_case(256, 300); }
// K16: batch axis — distinct activation columns, output {N, n}
TEST(GemvQ4_KGaudi2, K256N300T3)   { run_q4_k_case(256, 300, 3); }
TEST(GemvQ4_KGaudi2, K512N512T5)   { run_q4_k_case(512, 512, 5); }
// several super-blocks, so the sub-block index crosses 8 and 16
TEST(GemvQ4_KGaudi2, K1024N256T2)  { run_q4_k_case(1024, 256, 2); }
// K36: the token-tiled kernel (4 columns per tile). A 4-column case is the
// full tile; 5 and 7 exercise the short tail tile (dead lanes clamp onto the
// last real column and must not be stored).
TEST(GemvQ4_KGaudi2, Tok4K256N300T4)  { run_q4_k_case(256, 300, 4, GGML_GAUDI2_KERNEL_GEMV_Q4_K_TOK4); }
TEST(GemvQ4_KGaudi2, Tok4K512N512T5)  { run_q4_k_case(512, 512, 5, GGML_GAUDI2_KERNEL_GEMV_Q4_K_TOK4); }
TEST(GemvQ4_KGaudi2, Tok4K512N512T7)  { run_q4_k_case(512, 512, 7, GGML_GAUDI2_KERNEL_GEMV_Q4_K_TOK4); }
TEST(GemvQ4_KGaudi2, Tok4K1024N256T8) { run_q4_k_case(1024, 256, 8, GGML_GAUDI2_KERNEL_GEMV_Q4_K_TOK4); }

// h104: the affine gate/up pair. Both halves vs the CPU reference and bitwise
// vs two single Q4_K launches. Shapes cover one row block, several row blocks
// (the half boundary), a padded tail, and multi-column activations.
TEST(GemvQ4_KGaudi2, PairK256N256)     { run_q4_k_gu_case(256, 256, 1); }
TEST(GemvQ4_KGaudi2, PairK512N512)     { run_q4_k_gu_case(512, 512, 1); }
TEST(GemvQ4_KGaudi2, PairK256N300Tail) { run_q4_k_gu_case(256, 300, 1); }
TEST(GemvQ4_KGaudi2, PairK1024N512T3)  { run_q4_k_gu_case(1024, 512, 3); }
TEST(GemvQ4_KGaudi2, PairK512N768T2)   { run_q4_k_gu_case(512, 768, 2); }
