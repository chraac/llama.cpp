// kernels/tests/fp8_kernels_test.cpp — h1403 sim twin for the four FP8
// production kernels (direct-ELF pattern, like dequant_q4_0_f16_blk128 and the
// h1402 epilogue probes):
//
//   fp8_amax_f32_gaudi2.o       x {K*n_tok} -> partial {64}
//   fp8_quant_f32_gaudi2.o      x + static input scale -> fp8_143 A
//   fp8_quant_dyn_f32_gaudi2.o  x + amax partials -> fp8_143 A + x_scale
//   fp8_epilogue_f32_gaudi2.o   bf16 C + w_scale([N]|scalar) + row_mult + x_scale -> f32 dst
//
// References are the host codec in gaudi-fp8.h (encode_fp8_143, the rule-A
// table) and the documented arithmetic (amax partial layout, scale =
// amax * (1/240), epilogue (w * rm) * xs then C * s). The quantizer's
// reciprocal multiply is checked on scales where it is exact, plus values
// chosen away from the fp8 rounding midpoints.
//
// SIM_PLANT_REF=1 corrupts one expected value in every kernel test so the
// comparator is proven to bite (the binary exits non-zero; ctest registers
// sim-fp8-kernels-plant with WILL_FAIL).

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
        fprintf(stderr, "fp8_kernels_test: cannot open %s\n", path);
        return {};
    }
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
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
        fprintf(stderr, "fp8_kernels_test: bad ELF %s\n", path);
        std::exit(2);
    }
    memcpy(h.out_defs.kernel.kernelElf, elf.data(), elf.size());
    h.out_defs.kernel.elfSize = (uint32_t) elf.size();
}

float bits_to_f32_local(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}

uint32_t lcg(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

float lcg_signed(uint32_t & s) {
    return ((float) ((lcg(s)) >> 8) / (float) (1 << 24) - 0.5f) * 2.0f;
}

// ---- amax ------------------------------------------------------------------
// Expected partial g mirroring the kernel's loop: item g scans
// i = lo, lo+256, ... while i < hi, loading [i, i+256) clipped at total
// (pad 0), so the item's max includes the overlap past hi.
float amax_expected_partial(const float * x, uint64_t total, uint64_t g) {
    const uint64_t chunk = ((total + 4095) / 4096) * 64;
    const uint64_t lo    = g * chunk;
    const uint64_t hi    = (lo + chunk < total) ? (lo + chunk) : total;
    float          m     = 0.0f;
    for (uint64_t i = lo; i < hi; i += 256) {
        for (uint64_t l = 0; l < 256; ++l) {
            const uint64_t idx = i + l;
            if (idx < total) {
                const float v = std::fabs(x[idx]);
                if (v > m) {
                    m = v;
                }
            }
        }
    }
    return m;
}

void test_amax(uint64_t total, const std::vector<uint8_t> & elf) {
    const uint64_t G = 64;
    SimTensor x({total}, tpc_lib_api::DATA_F32);
    SimTensor partial({G}, tpc_lib_api::DATA_F32, 256 * sizeof(float));  // slack: sim partial-store h299 note
    uint32_t   seed = 0xA3A3A3A3u ^ (uint32_t) total;
    for (uint64_t i = 0; i < total; ++i) {
        x.f32()[i] = lcg_signed(seed) * (float) (1 + (i % 17));
    }
    // a few dominant values so the max is unique and the overlap logic is visible
    if (total > 8) {
        x.f32()[total / 3]          = 1234.5f;
        x.f32()[total - 1]          = -4321.25f;
        x.f32()[5]                  = NAN;  // IEEE maxNum: NaN must not poison the max
    }
    for (uint64_t g = 0; g < G; ++g) {
        partial.f32()[g] = -777.0f;
    }

    SimHarness h;
    h.in_defs.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    h.in_defs.inputTensorNr = 1;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], partial);
    setup_ap(h, x, 0, false);
    setup_ap(h, partial, 0, true);
    h.out_defs.indexSpaceRank        = 5;
    h.out_defs.indexSpaceGeometry[0] = (uint32_t) G;
    for (int d = 1; d < 5; ++d) {
        h.out_defs.indexSpaceGeometry[d] = 1;
    }
    attach_elf(h, elf, FP8_AMAX_ELF);
    std::vector<tpc_tests::TensorDesc2> descs = { x.descriptor(), partial.descriptor() };
    h.run(descs);

    const bool plant = plant_ref();
    uint64_t   bad = 0;
    float      global = 0.0f;
    for (uint64_t i = 0; i < total; ++i) {
        const float a = std::fabs(x.f32()[i]);
        if (a > global) {
            global = a;  // comparisons with NaN are false: NaN is ignored
        }
    }
    float got_max = 0.0f;
    for (uint64_t g = 0; g < G; ++g) {
        const float want = amax_expected_partial(x.f32(), total, g);
        float       w    = want;
        if (plant && g == 0) {
            w += 1.0f;
        }
        const float got = partial.f32()[g];
        if (got != w) {
            if (bad < 8) {
                printf("  amax total %llu partial %llu: got %.9g want %.9g\n",
                       (unsigned long long) total, (unsigned long long) g, got, w);
            }
            bad++;
        }
        if (got > got_max) {
            got_max = got;
        }
    }
    if (got_max != global) {
        printf("  amax total %llu: max(partials)=%.9g != global=%.9g\n",
               (unsigned long long) total, got_max, global);
        bad++;
    }
    printf("[fp8 twin] amax total=%llu: mismatches %llu\n", (unsigned long long) total,
           (unsigned long long) bad);
    EXPECT_EQ(bad, 0u);
}

// ---- quant static ----------------------------------------------------------
void test_quant_static(uint64_t K, uint64_t nt, const std::vector<uint8_t> & elf) {
    const uint64_t nbk = (K + 255) / 256;
    SimTensor x({K, nt}, tpc_lib_api::DATA_F32);
    SimTensor xs({1}, tpc_lib_api::DATA_F32);
    SimTensor a({K, nt}, tpc_lib_api::DATA_U8);
    const float scale = 1.0f;  // reciprocal is 1 exactly
    xs.f32()[0] = scale;

    // values = finite fp8_143 code value * scale (encode must return the code),
    // then saturation, ±0, subnormal rounding boundaries and random normals.
    uint32_t seed = 0x51515151u ^ (uint32_t) (K * 31 + nt);
    for (uint64_t c = 0; c < nt; ++c) {
        for (uint64_t k = 0; k < K; ++k) {
            const uint64_t i = c * K + k;
            float          v;
            if (c == 0 && k < 256) {
                const uint8_t code = (uint8_t) k;
                const int     mag  = code & 0x7F;
                if (mag < 0x78) {
                    v = decode_fp8_143(code) * scale;
                } else if (mag == 0x78) {
                    v = (code & 0x80) ? -1000.0f * scale : 1000.0f * scale;  // saturate
                } else if (mag == 0x7F) {
                    v = (code & 0x80) ? -256.0f * scale : 256.0f * scale;    // just past max finite
                } else {
                    // e = 15 finite OCP codes are >= 256 -> saturate to 0x77
                    v = (code & 0x80) ? -512.0f * scale : 512.0f * scale;
                }
            } else if (c == 1 && k < 64) {
                // RNE midpoints between adjacent subnormals/normals
                static const float mids[] = {
                    0.5f / 512.0f, 1.5f / 512.0f, 2.5f / 512.0f, 3.5f / 512.0f,
                    4.5f / 512.0f, 5.5f / 512.0f, 6.5f / 512.0f, 7.5f / 512.0f,
                    0.5f * (8.0f + 9.0f) / 512.0f, 0.5f * (16.0f + 18.0f) / 512.0f,
                    0.5f * (1.0f + 1.125f), 0.5f * (1.125f + 1.25f)
                };
                const float m = mids[(k / 2) % 12];
                v             = ((k & 1) ? -m : m) * scale;
            } else {
                v = lcg_signed(seed) * 100.0f * scale;
            }
            x.f32()[i] = v;
        }
    }
    for (size_t i = 0; i < a.data.size(); ++i) {
        a.u8()[i] = 0xA5;
    }

    SimHarness h;
    h.in_defs.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], xs);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], a);
    setup_ap(h, x, 0, false);
    setup_ap(h, xs, 1, false);
    setup_ap(h, a, 0, true);
    h.out_defs.indexSpaceRank        = 5;
    h.out_defs.indexSpaceGeometry[0] = (uint32_t) (nbk * nt);
    for (int d = 1; d < 5; ++d) {
        h.out_defs.indexSpaceGeometry[d] = 1;
    }
    attach_elf(h, elf, FP8_QUANT_ELF);
    std::vector<tpc_tests::TensorDesc2> descs = { x.descriptor(), xs.descriptor(), a.descriptor() };
    h.run(descs);

    const bool plant = plant_ref();
    uint64_t   bad = 0, compared = 0;
    for (uint64_t i = 0; i < K * nt; ++i) {
        const float   v    = x.f32()[i];
        // the TPC scale multiply normalizes -0 to +0 (code 0x00)
        uint8_t       want = (v == 0.0f) ? 0x00u : encode_fp8_143(v / scale);
        if (plant && i == 0) {
            want ^= 1u;
        }
        const uint8_t got = a.u8()[i];
        if (got != want) {
            if (bad < 8) {
                printf("  quant static K %llu i %llu: x %.9g got 0x%02x want 0x%02x\n",
                       (unsigned long long) K, (unsigned long long) i, v, got, want);
            }
            bad++;
        }
        compared++;
    }
    printf("[fp8 twin] quant static K=%llu n_tok=%llu: compared %llu, mismatches %llu\n",
           (unsigned long long) K, (unsigned long long) nt, (unsigned long long) compared,
           (unsigned long long) bad);
    EXPECT_EQ(bad, 0u);
}

// special values (NaN / inf / overflow): prints the hardware convert's codes
// and pins the documented rule (h1403: saturation to +/-0x77, NaN -> 0x7F).
void test_quant_special(const std::vector<uint8_t> & elf) {
    const uint64_t K = 8, nt = 1;
    SimTensor x({K, nt}, tpc_lib_api::DATA_F32);
    SimTensor xs({1}, tpc_lib_api::DATA_F32);
    SimTensor a({K, nt}, tpc_lib_api::DATA_U8);
    xs.f32()[0] = 1.0f;
    const float vals[8] = { NAN, INFINITY, -INFINITY, 1e30f, -1e30f, 240.0f, -240.0f, -0.0f };
    for (int i = 0; i < 8; ++i) {
        x.f32()[i] = vals[i];
    }
    memset(a.u8(), 0xA5, a.data.size());
    SimHarness h;
    h.in_defs.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], xs);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], a);
    setup_ap(h, x, 0, false);
    setup_ap(h, xs, 1, false);
    setup_ap(h, a, 0, true);
    h.out_defs.indexSpaceRank        = 5;
    h.out_defs.indexSpaceGeometry[0] = 1;
    for (int d = 1; d < 5; ++d) {
        h.out_defs.indexSpaceGeometry[d] = 1;
    }
    attach_elf(h, elf, FP8_QUANT_ELF);
    std::vector<tpc_tests::TensorDesc2> descs = { x.descriptor(), xs.descriptor(), a.descriptor() };
    h.run(descs);
    printf("[fp8 twin] quant special:");
    for (int i = 0; i < 8; ++i) {
        printf(" v%d=0x%02x", i, a.u8()[i]);
    }
    printf("\n");
    EXPECT_EQ(a.u8()[0], 0x7F);  // NaN -> canonical NaN code
    EXPECT_EQ(a.u8()[1], 0x77);  // +inf saturates to +240
    EXPECT_EQ(a.u8()[2], 0xF7);  // -inf saturates to -240
    EXPECT_EQ(a.u8()[3], 0x77);  // finite overflow saturates
    EXPECT_EQ(a.u8()[4], 0xF7);
    EXPECT_EQ(a.u8()[5], 0x77);  // 240 is exact
    EXPECT_EQ(a.u8()[6], 0xF7);
    EXPECT_EQ(a.u8()[7], 0x00);  // -0 normalizes to +0
}

// ---- quant dynamic ---------------------------------------------------------
void test_quant_dyn(uint64_t K, uint64_t nt, float amax_target, const std::vector<uint8_t> & elf) {
    const uint64_t nbk = (K + 255) / 256;
    SimTensor x({K, nt}, tpc_lib_api::DATA_F32);
    SimTensor partial({64}, tpc_lib_api::DATA_F32);
    SimTensor a({K, nt}, tpc_lib_api::DATA_U8);
    SimTensor xs({1}, tpc_lib_api::DATA_F32, 256 * sizeof(float));  // slack for the sim partial store

    // Partial values: the first carries amax_target, the rest smaller.
    for (uint64_t g = 0; g < 64; ++g) {
        partial.f32()[g] = (g == 0) ? amax_target : amax_target * (float) (63 - g) / 64.0f;
    }
    for (uint64_t c = 0; c < nt; ++c) {
        for (uint64_t k = 0; k < K; ++k) {
            const uint64_t i = c * K + k;
            // values that are exact fp8 magnitudes after the dynamic scale
            // (or zero): ±{1..15} * scale_target, with scale_target ~ amax/240.
            const float scale_target = amax_target * (1.0f / 240.0f);
            static const int vals[] = { 0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 8, -8, 12, -12, 16, -16,
                                        24, -24, 32, -32, 48, -48, 64, -64, 96, -96, 120, -120, 240, -240 };
            x.f32()[i] = (float) vals[i % 32] * scale_target;
        }
    }
    for (size_t i = 0; i < a.data.size(); ++i) {
        a.u8()[i] = 0xA5;
    }
    xs.f32()[0] = -777.0f;

    SimHarness h;
    h.in_defs.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], partial);
    h.in_defs.outputTensorNr = 2;
    h.load_tensor(&h.in_defs.outputTensors[0], a);
    h.load_tensor(&h.in_defs.outputTensors[1], xs);
    setup_ap(h, x, 0, false);
    setup_ap(h, partial, 1, false);
    setup_ap(h, a, 0, true);
    setup_ap(h, xs, 1, true);
    h.out_defs.indexSpaceRank        = 5;
    h.out_defs.indexSpaceGeometry[0] = (uint32_t) (nbk * nt);
    for (int d = 1; d < 5; ++d) {
        h.out_defs.indexSpaceGeometry[d] = 1;
    }
    attach_elf(h, elf, FP8_QUANT_DYN_ELF);
    std::vector<tpc_tests::TensorDesc2> descs = { x.descriptor(), partial.descriptor(), a.descriptor(),
                                                  xs.descriptor() };
    h.run(descs);

    const bool  plant = plant_ref();
    const float scale = amax_target * (1.0f / 240.0f);
    uint64_t    bad = 0;
    if (xs.f32()[0] != scale) {
        printf("  quant dyn K %llu: x_scale got %.9g want %.9g\n", (unsigned long long) K,
               xs.f32()[0], scale);
        bad++;
    }
    for (uint64_t i = 0; i < K * nt; ++i) {
        const float   v = x.f32()[i];
        uint8_t       want;
        if (scale == 0.0f) {
            want = 0x00;  // zero magnitude; sign of zero is not pinned here
        } else {
            want = encode_fp8_143(v / scale);
        }
        if (plant && i == 0) {
            want ^= 1u;
        }
        const uint8_t got = a.u8()[i];
        const bool    ok  = (scale == 0.0f) ? ((got & 0x7F) == 0) : (got == want);
        if (!ok) {
            if (bad < 8) {
                printf("  quant dyn K %llu i %llu: x %.9g scale %.9g got 0x%02x want 0x%02x\n",
                       (unsigned long long) K, (unsigned long long) i, v, scale, got, want);
            }
            bad++;
        }
    }
    printf("[fp8 twin] quant dyn K=%llu n_tok=%llu amax=%.9g: mismatches %llu\n",
           (unsigned long long) K, (unsigned long long) nt, amax_target, (unsigned long long) bad);
    EXPECT_EQ(bad, 0u);
}

// ---- epilogue ----------------------------------------------------------------
void test_epilogue(uint64_t N, uint64_t M, bool per_channel, const std::vector<uint8_t> & elf) {
    SimTensor src({N, M}, tpc_lib_api::DATA_BF16);
    SimTensor ws({per_channel ? N : 1}, tpc_lib_api::DATA_F32);
    SimTensor rm({N}, tpc_lib_api::DATA_F32);
    SimTensor xs({1}, tpc_lib_api::DATA_F32);
    SimTensor dst({N, M}, tpc_lib_api::DATA_F32);

    for (uint64_t n = 0; n < ws.element_count(); ++n) {
        const float mag = 0.25f + (float) (n % 13u) * 0.0625f;
        ws.f32()[n]     = (n & 1u) ? -mag : mag;
    }
    for (uint64_t n = 0; n < N; ++n) {
        rm.f32()[n] = (n % 3u == 0) ? 2.0f : 1.0f;
    }
    const float xsv = -0.375f;
    xs.f32()[0]     = xsv;

    // bf16 values: nonzero finite normals/subnormals (avoid NaN payload
    // canonicalization); include negatives and small values.
    uint32_t seed = 0xE91E91u ^ (uint32_t) (N * 17 + M * 5 + (per_channel ? 3 : 7));
    for (uint64_t i = 0; i < N * M; ++i) {
        const uint32_t x    = lcg(seed);
        const uint16_t sign = (uint16_t) ((x >> 16) & 0x8000u);
        const uint16_t expo = (uint16_t) (((x >> 7) % 120u) + 80u);  // 80..199 normal range
        src.bf16()[i]       = (uint16_t) (sign | (expo << 7) | (x & 0x7Fu));
    }
    for (size_t i = 0; i < dst.data.size() / sizeof(float); ++i) {
        dst.f32()[i] = -777.0f;
    }

    SimHarness h;
    h.in_defs.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    h.in_defs.inputTensorNr = 4;
    h.load_tensor(&h.in_defs.inputTensors[0], src);
    h.load_tensor(&h.in_defs.inputTensors[1], ws);
    h.load_tensor(&h.in_defs.inputTensors[2], rm);
    h.load_tensor(&h.in_defs.inputTensors[3], xs);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], dst);
    setup_ap(h, src, 0, false);
    setup_ap(h, ws, 1, false);
    setup_ap(h, rm, 2, false);
    setup_ap(h, xs, 3, false);
    setup_ap(h, dst, 0, true);
    const uint64_t nb  = (N + 127) / 128;
    const uint64_t ntb = (M + 31) / 32;
    h.out_defs.indexSpaceRank        = 5;
    h.out_defs.indexSpaceGeometry[0] = (uint32_t) (nb * ntb);
    for (int d = 1; d < 5; ++d) {
        h.out_defs.indexSpaceGeometry[d] = 1;
    }
    attach_elf(h, elf, FP8_EPILOGUE_ELF);
    std::vector<tpc_tests::TensorDesc2> descs = { src.descriptor(), ws.descriptor(), rm.descriptor(),
                                                  xs.descriptor(), dst.descriptor() };
    h.run(descs);

    const bool plant = plant_ref();
    uint64_t   bad = 0, compared = 0;
    for (uint64_t m = 0; m < M; ++m) {
        for (uint64_t n = 0; n < N; ++n) {
            const uint64_t i = m * N + n;
            const float    c = bf16_bits_to_f32(src.bf16()[i]);
            const float    w = per_channel ? ws.f32()[n] : ws.f32()[0];
            const float    s = (w * rm.f32()[n]) * xsv;
            uint32_t       want = f32_bits(c * s);
            if (plant && n == 0 && m == 0) {
                want ^= 1u;
            }
            const uint32_t got = f32_bits(dst.f32()[i]);
            if (got != want) {
                if (bad < 8) {
                    printf("  epilogue N %llu M %llu per_ch %d (n %llu m %llu): got 0x%08x want 0x%08x\n",
                           (unsigned long long) N, (unsigned long long) M, (int) per_channel,
                           (unsigned long long) n, (unsigned long long) m, got, want);
                }
                bad++;
            }
            compared++;
        }
    }
    printf("[fp8 twin] epilogue N=%llu M=%llu %s: compared %llu, mismatches %llu\n",
           (unsigned long long) N, (unsigned long long) M, per_channel ? "per-channel" : "scalar",
           (unsigned long long) compared, (unsigned long long) bad);
    EXPECT_EQ(bad, 0u);
}

}  // namespace

TEST(Fp8KernelsGaudi2, AmaxPartials) {
    const std::vector<uint8_t> elf = read_elf(FP8_AMAX_ELF);
    test_amax(1000, elf);
    test_amax(4096 * 3 + 17, elf);
    test_amax(33, elf);
}

TEST(Fp8KernelsGaudi2, QuantStatic) {
    const std::vector<uint8_t> elf = read_elf(FP8_QUANT_ELF);
    test_quant_static(256, 2, elf);
    test_quant_static(512, 1, elf);
    test_quant_static(64, 3, elf);
    test_quant_static(33, 2, elf);  // tail: store clipped at dims[0]
    test_quant_special(elf);
}

TEST(Fp8KernelsGaudi2, QuantDynamic) {
    const std::vector<uint8_t> elf = read_elf(FP8_QUANT_DYN_ELF);
    test_quant_dyn(256, 2, 240.0f, elf);
    test_quant_dyn(300, 1, 48.0f, elf);
    test_quant_dyn(64, 3, 0.0f, elf);
}

TEST(Fp8KernelsGaudi2, Epilogue) {
    const std::vector<uint8_t> elf = read_elf(FP8_EPILOGUE_ELF);
    test_epilogue(128, 1, true, elf);
    test_epilogue(256, 33, true, elf);
    test_epilogue(256, 16, false, elf);
    test_epilogue(65, 3, true, elf);   // tail channel block + clipped store
    test_epilogue(100, 5, false, elf);  // scalar + tail
}
