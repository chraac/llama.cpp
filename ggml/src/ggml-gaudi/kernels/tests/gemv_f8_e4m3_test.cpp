// kernels/tests/gemv_f8_e4m3_test.cpp — h1404 sim golden test for
// gemv_f8_e4m3_lanes_gaudi2 (direct-ELF pattern, like fp8_kernels_test /
// dequant_q4_0_f16_blk128_test):
//
//   dst[row, c] = (sum_k decode_fp8_143(w[row, k]) * decode_fp8_143(x[k, c]))
//                 * ((w_scale[row] * row_mult[row]) * x_scale)
//
//   x_q      {K, n} fp8_143 bytes (K contiguous per token)
//   w_q      {NP, K} fp8_143 bytes, N-fastest (byte (k, row) at k*NP + row)
//   w_scale  {N} or {1} f32, row_mult {N} f32, x_scale {1} f32
//   dst      {N, n} f32
//
// Reference: ggml_f8_e4m3_to_fp32 decode (restricted to the e < 15 codes where
// OCP E4M3 and Gaudi2 fp8_143 agree bit-for-bit; cross-checked against
// decode_fp8_143) and an f32 dot in the KERNEL's accumulation order: eight-k
// loop steps j=0..7 into four accumulators a[j % 4], the tail (< 8) into a0,
// then ((a0 + a1) + (a2 + a3)), per-row scale ((w_scale * row_mult) * x_scale)
// applied once. Every fp8_143 product is exact in f32 (4-bit significands), so
// the reference is bit-exact against the device and the comparison is on the
// f32 bits; NMSE and max abs error are printed beside the mismatch count.
//
// SIM_PLANT_REF=1 corrupts one expected value per case (the binary then exits
// non-zero; ctest registers the WILL_FAIL sim-gemv_f8_e4m3-plant arm).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#include "sim_test.hpp"
#include "../../gaudi-fp8.h"

using namespace ggml::gaudi::simtest;
using namespace ggml::gaudi::fp8;

namespace {

bool plant_ref() {
    const char * p = getenv("SIM_PLANT_REF");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0;
}

std::vector<uint8_t> read_elf(const char * path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        fprintf(stderr, "gemv_f8_e4m3_test: cannot open %s\n", path);
        return {};
    }
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}

uint32_t f32_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

float bits_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

uint32_t lcg(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

// a random fp8_143 code with e < 15 (finite in both fp8_143 and OCP E4M3);
// every 7th code is a subnormal/zero and every 5th a negative.
uint8_t lcg_fp8_safe(uint32_t & s) {
    uint8_t c = (uint8_t) (lcg(s) >> 24);
    if (((c >> 3) & 0x0Fu) >= 0x0Fu) {
        c &= (uint8_t) ~0x78u;  // clear the exponent to 0 (subnormal range)
    }
    return c;
}

void setup_ap(SimHarness & h, const SimTensor & s, size_t idx, bool output) {
    tpc_lib_api::TensorAccessPattern & m =
        output ? h.out_defs.outputTensorAccessPattern[idx] : h.out_defs.inputTensorAccessPattern[idx];
    const uint64_t nelem       = s.element_count();
    m.mapping[0].indexSpaceDim = 0;
    m.mapping[0].a             = 0;
    m.mapping[0].start_b       = 0;
    m.mapping[0].end_b         = (float) (nelem - 1);
    m.mapping[1].indexSpaceDim = 0;
    m.mapping[1].a             = 1;
    m.mapping[1].start_b       = 0;
    m.mapping[1].end_b         = 0;
}

void attach_elf(SimHarness & h, const std::vector<uint8_t> & elf, const char * path) {
    if (elf.empty() || elf.size() > h.out_defs.kernel.elfSize) {
        fprintf(stderr, "gemv_f8_e4m3_test: bad ELF %s\n", path);
        std::exit(2);
    }
    memcpy(h.out_defs.kernel.kernelElf, elf.data(), elf.size());
    h.out_defs.kernel.elfSize = (uint32_t) elf.size();
}

// kernel accumulation order: k in 8-blocks a[j%4], tail into a0
float kernel_dot(const std::vector<float> & w_row, const std::vector<float> & x_col, uint64_t K) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint64_t k = 0;
    for (; k + 7 < K; k += 8) {
        a0 = a0 + w_row[k + 0] * x_col[k + 0];
        a1 = a1 + w_row[k + 1] * x_col[k + 1];
        a2 = a2 + w_row[k + 2] * x_col[k + 2];
        a3 = a3 + w_row[k + 3] * x_col[k + 3];
        a0 = a0 + w_row[k + 4] * x_col[k + 4];
        a1 = a1 + w_row[k + 5] * x_col[k + 5];
        a2 = a2 + w_row[k + 6] * x_col[k + 6];
        a3 = a3 + w_row[k + 7] * x_col[k + 7];
    }
    for (; k < K; ++k) {
        a0 = a0 + w_row[k] * x_col[k];
    }
    return (a0 + a1) + (a2 + a3);
}

// returns {mismatches, compared}
std::pair<uint64_t, uint64_t> run_case(uint64_t K, uint64_t N, uint64_t n, bool scalar_ws,
                                       const std::vector<uint8_t> & elf) {
    const uint64_t NP = (N + 255) / 256 * 256;

    SimTensor xq({K, n}, tpc_lib_api::DATA_U8, sim_act_slack_bytes());
    SimTensor wq({NP, K}, tpc_lib_api::DATA_U8);
    SimTensor ws({scalar_ws ? 1ULL : N}, tpc_lib_api::DATA_F32);
    SimTensor rm({N}, tpc_lib_api::DATA_F32);
    SimTensor xs({1}, tpc_lib_api::DATA_F32);
    SimTensor dst({N, n}, tpc_lib_api::DATA_F32);

    uint32_t seed = 0xF8F8F8u ^ (uint32_t) (K * 131 + N * 17 + n * 7 + (scalar_ws ? 3 : 0));
    // activation: every (k, c) distinct; includes subnormals/zeros/negatives
    for (uint64_t c = 0; c < n; ++c) {
        for (uint64_t k = 0; k < K; ++k) {
            xq.u8()[c * K + k] = lcg_fp8_safe(seed);
        }
    }
    // weights: N-fastest plane in the fp8 MAC's 4-way row-interleaved order:
    // output row r sits at plane position P(r) = 4*(r%64) + r/64 within its
    // 256-row block (the mac.f8_143 result field j, lane i is input lane
    // 4*i+j, so field j is the contiguous 64-row chunk row0+64*j..+63).
    // pad rows hold 0.
    for (uint64_t k = 0; k < K; ++k) {
        for (uint64_t row = 0; row < N; ++row) {
            const uint64_t blk = row / 256;
            const uint64_t loc = row % 256;
            const uint64_t pos = 4 * (loc % 64) + loc / 64;
            wq.u8()[k * NP + blk * 256 + pos] = lcg_fp8_safe(seed);
        }
    }
    for (uint64_t i = 0; i < ws.element_count(); ++i) {
        const float mag = 0.25f + (float) (i % 13u) * 0.0625f;
        ws.f32()[i]     = (i & 1u) ? -mag : mag;
    }
    for (uint64_t row = 0; row < N; ++row) {
        rm.f32()[row] = (row % 3u == 0) ? 2.0f : 1.0f;
    }
    const float xsv = -0.375f;
    xs.f32()[0]     = xsv;
    for (size_t i = 0; i < dst.element_count(); ++i) {
        dst.f32()[i] = -777.0f;
    }

    SimHarness h;
    h.in_defs.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    h.in_defs.inputTensorNr = 5;
    h.load_tensor(&h.in_defs.inputTensors[0], xq);
    h.load_tensor(&h.in_defs.inputTensors[1], wq);
    h.load_tensor(&h.in_defs.inputTensors[2], ws);
    h.load_tensor(&h.in_defs.inputTensors[3], rm);
    h.load_tensor(&h.in_defs.inputTensors[4], xs);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], dst);
    setup_ap(h, xq, 0, false);
    setup_ap(h, wq, 1, false);
    setup_ap(h, ws, 2, false);
    setup_ap(h, rm, 3, false);
    setup_ap(h, xs, 4, false);
    setup_ap(h, dst, 0, true);
    h.out_defs.indexSpaceRank        = 5;
    h.out_defs.indexSpaceGeometry[0] = (uint32_t) (NP / 256);
    h.out_defs.indexSpaceGeometry[1] = (uint32_t) n;
    for (int d = 2; d < 5; ++d) {
        h.out_defs.indexSpaceGeometry[d] = 1;
    }
    attach_elf(h, elf, GEMV_F8_E4M3_ELF);
    std::vector<tpc_tests::TensorDesc2> descs = { xq.descriptor(), wq.descriptor(), ws.descriptor(),
                                                  rm.descriptor(), xs.descriptor(), dst.descriptor() };
    h.run(descs);

    const bool plant = plant_ref();
    // decode tables (fp8_143 vs OCP agree on the e < 15 codes the fixture uses)
    std::vector<float> w_dec((size_t) (K * N)), x_dec((size_t) (K * n));
    for (uint64_t k = 0; k < K; ++k) {
        for (uint64_t row = 0; row < N; ++row) {
            // output row r lives at plane position P(r) inside its 256-row block
            const uint64_t pos  = (row / 256) * 256 + 4 * ((row % 256) % 64) + (row % 256) / 64;
            const uint8_t  code = wq.u8()[k * NP + pos];
            const float    v    = ggml_f8_e4m3_to_fp32(code);
            if (v != decode_fp8_143(code)) {
                printf("  fixture code 0x%02x not identical between OCP and fp8_143\n", code);
                std::exit(2);
            }
            w_dec[(size_t) (row * K + k)] = v;
        }
    }
    for (uint64_t c = 0; c < n; ++c) {
        for (uint64_t k = 0; k < K; ++k) {
            x_dec[(size_t) (c * K + k)] = ggml_f8_e4m3_to_fp32(xq.u8()[c * K + k]);
        }
    }

    std::vector<float> w_row(K), x_col(K);
    uint64_t           bad = 0, compared = 0;
    double             num = 0.0, den = 0.0, max_abs = 0.0;
    for (uint64_t c = 0; c < n; ++c) {
        for (uint64_t k = 0; k < K; ++k) {
            x_col[k] = x_dec[(size_t) (c * K + k)];
        }
        for (uint64_t row = 0; row < N; ++row) {
            for (uint64_t k = 0; k < K; ++k) {
                w_row[k] = w_dec[(size_t) (row * K + k)];
            }
            const float dot = kernel_dot(w_row, x_col, K);
            const float w   = scalar_ws ? ws.f32()[0] : ws.f32()[row];
            const float s   = (w * rm.f32()[row]) * xsv;
            const float want = dot * s;
            const float got  = dst.f32()[c * N + row];
            float       cmp  = want;
            if (plant && row == 0 && c == 0) {
                cmp = bits_to_f32(f32_bits(want) ^ 1u);
            }
            if (f32_bits(got) != f32_bits(cmp)) {
                if (bad < 8) {
                    printf("  K=%llu N=%llu n=%llu %s c=%llu row=%llu: got %.9g (0x%08x) want %.9g "
                           "(0x%08x)\n",
                           (unsigned long long) K, (unsigned long long) N, (unsigned long long) n,
                           scalar_ws ? "scalar" : "per-row", (unsigned long long) c,
                           (unsigned long long) row, got, f32_bits(got), cmp, f32_bits(cmp));
                }
                bad++;
            }
            const double d = (double) got - (double) want;
            num += d * d;
            den += (double) want * (double) want;
            if (std::fabs(d) > max_abs) {
                max_abs = std::fabs(d);
            }
            compared++;
        }
    }
    const double nmse = den > 0.0 ? num / den : (num > 0.0 ? 1e30 : 0.0);
    printf("[gemv_f8 twin] K=%llu N=%llu n=%llu %s: compared %llu, mismatches %llu, NMSE %.3e, "
           "max_abs_err %.3e\n",
           (unsigned long long) K, (unsigned long long) N, (unsigned long long) n,
           scalar_ws ? "scalar-ws" : "per-row-ws", (unsigned long long) compared,
           (unsigned long long) bad, nmse, max_abs);
    return { bad, compared };
}

}  // namespace

TEST(GemvF8E4M3LanesGaudi2, MatchesCpuReference) {
    const std::vector<uint8_t> elf = read_elf(GEMV_F8_E4M3_ELF);
    ASSERT_FALSE(elf.empty());
    if (plant_ref()) {
        printf("SIM_PLANT_REF=1: reference is planted\n");
    }

    uint64_t bad = 0, compared = 0;
    auto     add = [&](uint64_t K, uint64_t N, uint64_t n, bool scalar_ws) {
        const std::pair<uint64_t, uint64_t> r = run_case(K, N, n, scalar_ws, elf);
        bad += r.first;
        compared += r.second;
    };

    // one full 256-row item, K multiple of 8
    add(32, 256, 1, false);
    // two row blocks, two tokens (dim1 activation/column offset)
    add(64, 512, 2, false);
    // row tail (N not a 256 multiple): last block's pad rows + clipped stores
    add(40, 300, 1, false);
    // K tail (K % 8 != 0) and scalar weight scale
    add(36, 256, 1, true);
    add(20, 300, 3, true);   // K tail + row tail + three tokens
    add(128, 512, 2, true);  // scalar scale, two blocks, two tokens

    printf("[gemv_f8 twin] TOTAL compared %llu elements, mismatches %llu\n",
           (unsigned long long) compared, (unsigned long long) bad);
    EXPECT_EQ(bad, 0u);
    EXPECT_GT(compared, 0u);
}
