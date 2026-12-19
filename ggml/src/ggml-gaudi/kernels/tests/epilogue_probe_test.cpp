// kernels/tests/epilogue_probe_test.cpp -- h1402 Item 2 sim golden test for the
// test-only mme_epilogue_* probe bodies:
//
//   mme_epilogue_widen_bf16 / _widen_f32       plain widen C -> f32 dst
//   mme_epilogue_scale_bf16 / _scale_f32       (C * w_scale[n]) * x_scale
//   mme_epilogue_sscale_bf16 / _sscale_f32     (C * w_scale) * x_scale
//   mme_epilogue_nop                           zero-traffic launch reference
//
// Layout under test is the MME C plane the strip route stores: src {N, M} with
// N = output channels contiguous (dim0), M = tokens (element (n, m) at m*N+n),
// dst f32 {N, M} the same layout. Every output element is compared bit-for-bit
// against the host reference:
//   plain   : f32 widen (bf16_bits << 16) / raw f32 copy
//   scaled  : (float)((c * w_scale[n]) * x_scale), the kernel's multiply order
//   sscale  : (float)((c * w_scale) * x_scale) with scalar w_scale
//
// SIM_PLANT_REF=1 corrupts one reference element per case so the gate is
// proven to bite (the test then exits non-zero; ctest registers the WILL_FAIL
// sim-epilogue-probe-plant arm).

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi::simtest;

namespace {

bool plant_ref() {
    const char * p = getenv("SIM_PLANT_REF");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0;
}

std::vector<uint8_t> read_elf(const char * path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        fprintf(stderr, "epilogue_probe_test: cannot open %s\n", path);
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

// finite bf16 patterns for the plain-widen case: +-0, subnormals, min/max
// normals, +-inf and pseudorandom normals (no NaN payloads to canonicalize)
uint16_t bf16_plain_bits(uint64_t i) {
    static const uint16_t edge[16] = {
        0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F, 0x0080, 0x8080,
        0x3F80, 0xBF80, 0x4000, 0xC000, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80
    };
    if ((i & 7u) == 0u) {
        return edge[(i >> 3) & 15u];
    }
    const uint32_t x    = (uint32_t) (i * 2654435761u) ^ 0x9E3779B9u;
    const uint16_t sign = (uint16_t) ((x >> 16) & 0x8000u);
    const uint16_t expo = (uint16_t) (((x >> 7) % 200u) + 16u);  // finite
    return (uint16_t) (sign | (expo << 7) | (x & 0x7Fu));
}

// finite f32 patterns for the plain-copy case
uint32_t f32_plain_bits(uint64_t i) {
    static const uint32_t edge[16] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
        0x007FFFFFu, 0x807FFFFFu, 0x00800000u, 0x80800000u,
        0x3F800000u, 0xBF800000u, 0x40400000u, 0xC0400000u,
        0x7F7FFFFFu, 0xFF7FFFFFu, 0x7F800000u, 0xFF800000u
    };
    if ((i & 7u) == 0u) {
        return edge[(i >> 3) & 15u];
    }
    const uint32_t x    = (uint32_t) (i * 2246822519u) ^ 0x85EBCA6Bu;
    const uint32_t sign = ((x >> 15) & 1u) << 31;
    const uint32_t expo = (((x >> 3) % 200u) + 16u) << 23;  // finite normal
    return sign | expo | (x & 0x7FFFFFu);
}

// scaled cases use nonzero finite normals in ~[2^-7, 2^7] and nonzero scales
// (no zeros / subnormals / inf, so the bit-exact check pins the multiply and
// its sign without tripping the TPC f32 zero-sign behaviour)
uint16_t bf16_scaled_bits(uint64_t i) {
    const uint32_t x    = (uint32_t) (i * 2654435761u) ^ 0xA5A5A5A5u;
    const uint16_t sign = (uint16_t) ((x >> 16) & 0x8000u);
    const uint16_t expo = (uint16_t) (((x >> 7) % 15u) + 120u);  // 120..134
    return (uint16_t) (sign | (expo << 7) | (x & 0x7Fu));
}

uint32_t f32_scaled_bits(uint64_t i) {
    const uint32_t x    = (uint32_t) (i * 2246822519u) ^ 0xC6BC2796u;
    const uint32_t sign = ((x >> 15) & 1u) << 31;
    const uint32_t expo = (((x >> 3) % 15u) + 120u) << 23;  // 120..134
    return sign | expo | (x & 0x7FFFFFu);
}

float wscale_val(uint64_t n) {
    const float mag = 0.25f + (float) (n % 13u) * 0.0625f;  // 0.25 .. 1.0
    return (n & 1u) ? -mag : mag;
}

constexpr float XSCALE = -0.375f;

void setup_ap(SimHarness & h, SimTensor & s, size_t idx, bool output) {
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

struct case_result {
    uint64_t bad      = 0;
    uint64_t compared = 0;
};

// mode: 0 widen_bf16, 1 widen_f32, 2 scale_bf16, 3 scale_f32,
//       4 sscale_bf16, 5 sscale_f32
case_result run_epilogue_case(const char * elf_path, int mode, uint64_t N, uint64_t M) {
    const bool     src_bf16 = (mode == 0 || mode == 2 || mode == 4);
    const bool     per_ch   = (mode == 2 || mode == 3);
    const bool     scaled   = (mode >= 2);
    const uint64_t nscale   = per_ch ? N : 1u;

    SimTensor src({N, M}, src_bf16 ? tpc_lib_api::DATA_BF16 : tpc_lib_api::DATA_F32);
    SimTensor dst({N, M}, tpc_lib_api::DATA_F32);
    SimTensor ws({nscale}, tpc_lib_api::DATA_F32);
    SimTensor xs({1}, tpc_lib_api::DATA_F32);
    for (uint64_t n = 0; n < nscale; n++) {
        ws.f32()[n] = wscale_val(n);
    }
    xs.f32()[0] = XSCALE;

    for (uint64_t m = 0; m < M; m++) {
        for (uint64_t n = 0; n < N; n++) {
            const uint64_t i = m * N + n;
            if (src_bf16) {
                src.bf16()[i] = scaled ? bf16_scaled_bits(i) : bf16_plain_bits(i);
            } else {
                src.f32()[i] = scaled ? bits_to_f32(f32_scaled_bits(i))
                                      : bits_to_f32(f32_plain_bits(i));
            }
        }
    }
    for (auto & b : dst.data) {
        b = 0xA5;
    }

    SimHarness h;
    h.in_defs.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    h.in_defs.inputTensorNr = scaled ? (uint32_t) 3 : (uint32_t) 1;
    h.load_tensor(&h.in_defs.inputTensors[0], src);
    if (scaled) {
        h.load_tensor(&h.in_defs.inputTensors[1], ws);
        h.load_tensor(&h.in_defs.inputTensors[2], xs);
    }
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], dst);

    setup_ap(h, src, 0, false);
    if (scaled) {
        setup_ap(h, ws, 1, false);
        setup_ap(h, xs, 2, false);
    }
    setup_ap(h, dst, 0, true);
    h.out_defs.indexSpaceRank        = 5;
    h.out_defs.indexSpaceGeometry[0] = (uint32_t) (N / 128u);
    h.out_defs.indexSpaceGeometry[1] = (uint32_t) M;
    for (int d = 2; d < 5; d++) {
        h.out_defs.indexSpaceGeometry[d] = 1;
    }

    const std::vector<uint8_t> elf = read_elf(elf_path);
    if (elf.empty() || elf.size() > h.out_defs.kernel.elfSize) {
        fprintf(stderr, "epilogue_probe_test: bad ELF %s\n", elf_path);
        return {1, 0};
    }
    memcpy(h.out_defs.kernel.kernelElf, elf.data(), elf.size());
    h.out_defs.kernel.elfSize = (uint32_t) elf.size();

    std::vector<tpc_tests::TensorDesc2> descs;
    descs.push_back(src.descriptor());
    if (scaled) {
        descs.push_back(ws.descriptor());
        descs.push_back(xs.descriptor());
    }
    descs.push_back(dst.descriptor());
    h.run(descs);

    const bool plant = plant_ref();
    if (plant) {
        printf("SIM_PLANT_REF=1: reference is planted\n");
    }

    case_result      r;
    const uint32_t * got = (const uint32_t *) dst.data.data();
    for (uint64_t m = 0; m < M; m++) {
        for (uint64_t n = 0; n < N; n++) {
            const uint64_t i    = m * N + n;
            const float    c    = src_bf16 ? bf16_bits_to_f32(src.bf16()[i]) : src.f32()[i];
            float          want_f;
            if (!scaled) {
                want_f = c;
            } else if (per_ch) {
                want_f = (c * ws.f32()[n]) * xs.f32()[0];
            } else {
                want_f = (c * ws.f32()[0]) * xs.f32()[0];
            }
            uint32_t want = f32_bits(want_f);
            if (plant && n == 0 && m == 0) {
                want ^= 1u;
            }
            const uint32_t have = got[i];
            if (have != want) {
                if (r.bad < 8) {
                    printf("  mode %d shape %llux%llu n=%llu m=%llu: got 0x%08x want 0x%08x\n",
                           mode, (unsigned long long) N, (unsigned long long) M,
                           (unsigned long long) n, (unsigned long long) m, have, want);
                }
                r.bad++;
            }
            r.compared++;
        }
    }
    printf("[epilogue probe twin] mode %d shape %llux%llu: compared %llu elements, mismatches %llu\n",
           mode, (unsigned long long) N, (unsigned long long) M,
           (unsigned long long) r.compared, (unsigned long long) r.bad);
    return r;
}

void run_two(const char * elf, int mode) {
    case_result r = run_epilogue_case(elf, mode, 128, 2);
    case_result s = run_epilogue_case(elf, mode, 256, 5);
    EXPECT_EQ(r.bad, 0u);
    EXPECT_EQ(s.bad, 0u);
}

}  // namespace

TEST(MMEpilogueProbeGaudi2, WidenBf16) {
    run_two(EPILOGUE_WIDEN_BF16_ELF, 0);
}
TEST(MMEpilogueProbeGaudi2, WidenF32) {
    run_two(EPILOGUE_WIDEN_F32_ELF, 1);
}
TEST(MMEpilogueProbeGaudi2, ScaleBf16) {
    run_two(EPILOGUE_SCALE_BF16_ELF, 2);
}
TEST(MMEpilogueProbeGaudi2, ScaleF32) {
    run_two(EPILOGUE_SCALE_F32_ELF, 3);
}
TEST(MMEpilogueProbeGaudi2, SscaleBf16) {
    run_two(EPILOGUE_SSCALE_BF16_ELF, 4);
}
TEST(MMEpilogueProbeGaudi2, SscaleF32) {
    run_two(EPILOGUE_SSCALE_F32_ELF, 5);
}
TEST(MMEpilogueProbeGaudi2, NopLeavesDst) {
    constexpr uint64_t N = 256, M = 5;
    SimTensor src({N, M}, tpc_lib_api::DATA_F32);
    SimTensor dst({N, M}, tpc_lib_api::DATA_F32);
    for (uint64_t i = 0; i < N * M; i++) {
        src.f32()[i] = (float) i;
        dst.f32()[i] = 1234.0f;
    }
    SimHarness h;
    h.in_defs.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    h.in_defs.inputTensorNr = 1;
    h.load_tensor(&h.in_defs.inputTensors[0], src);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], dst);
    setup_ap(h, src, 0, false);
    setup_ap(h, dst, 0, true);
    h.out_defs.indexSpaceRank        = 5;
    h.out_defs.indexSpaceGeometry[0] = (uint32_t) (N / 128u);
    h.out_defs.indexSpaceGeometry[1] = (uint32_t) M;
    for (int d = 2; d < 5; d++) {
        h.out_defs.indexSpaceGeometry[d] = 1;
    }
    const std::vector<uint8_t> elf = read_elf(EPILOGUE_NOP_ELF);
    ASSERT_FALSE(elf.empty());
    memcpy(h.out_defs.kernel.kernelElf, elf.data(), elf.size());
    h.out_defs.kernel.elfSize = (uint32_t) elf.size();
    std::vector<tpc_tests::TensorDesc2> descs = { src.descriptor(), dst.descriptor() };
    h.run(descs);
    for (uint64_t i = 0; i < N * M; i++) {
        ASSERT_EQ(dst.f32()[i], 1234.0f) << "nop wrote dst element " << i;
    }
}
