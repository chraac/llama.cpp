// kernels/tests/dequant_q8_0_f16_test.cpp — h1477 sim twin for the product
// Q8_0 natural-plane -> f16 MME strip body dequant_q8_0_f16_gaudi2.c (the
// mac-permutation r2 body).
//
// The fixture builds real row-contiguous Q8_0 rows, repacks them with the real
// host routine q8_0_repack_host (gaudi-repack.cpp, GAUDI_REPACK_HOST_ONLY),
// runs the product ELF in the TPC simulator over the whole 1-D index space,
// and compares EVERY output element in the MME `ab` layout (element (r, k) at
// k*rows + r) against ggml's dequantize_row_q8_0 followed by
// ggml_fp32_to_fp16, bit-for-bit.
//
// Per-element mismatch buckets:
//   (a) ref -0 (0x8000) -> kernel +0 (0x0000)   allowed, counted
//   (b) ref +0 (0x0000) -> kernel -0 (0x8000)   forbidden, must be 0
//   (c) every other bit difference               forbidden, must be 0
// NaN and +-Inf counts and f16 subnormal counts are reported for both the
// reference and the kernel; the counts must match and any (c) mismatch fails.
// The fixture includes zero weights with negative scales, zero weights with
// positive scales, and negative weights with negative scales.
//
// An extreme-values fixture is built through q8_0_repack_host as well: scales
// at the largest finite f16 (65504 = 0x7BFF), the smallest f16 subnormal
// (0x0001), their negatives (0xFBFF, 0x8001), and zero (0x0000, 0x8000);
// every block holds the weights +127, -128, +1, -1 and 0 (the largest
// positive int8 code is +127; Q8_0 stores signed int8 codes).  It exercises
// the rounding overflow to +-Inf (127 * 65504) and subnormal f16 results
// (1 * 0x0001 = 2^-24); the only allowed difference remains the
// one-directional zero sign.
//
// SIM_PLANT_REF=1 corrupts one non-zero reference element so the test fails
// (ctest registers the WILL_FAIL sim-dequant_q8_0_f16-plant arm).

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#include "sim_test.hpp"
#include "ggml.h"
#include "ggml-quants.h"
#include "gaudi-ops.h"

using namespace ggml::gaudi;
using namespace ggml::gaudi::simtest;

namespace {

bool plant_ref() {
    const char * p = getenv("SIM_PLANT_REF");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0;
}

std::vector<uint8_t> read_elf(const char * path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        fprintf(stderr, "dequant_q8_0_f16_test: cannot open %s\n", path);
        return {};
    }
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}

uint32_t lcg(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

inline bool bits_nan(uint16_t b) {
    return (b & 0x7C00u) == 0x7C00u && (b & 0x03FFu) != 0u;
}
inline bool bits_inf(uint16_t b) {
    return (b & 0x7FFFu) == 0x7C00u;
}
inline bool bits_subnormal(uint16_t b) {
    return (b & 0x7C00u) == 0u && (b & 0x03FFu) != 0u;
}

// Standard fixture: row-contiguous ggml Q8_0 tensor, rows of 34-byte blocks
// { fp16 d; int8 qs[32] }.  Scales cover +-0, subnormals, normals, max and
// both signs.  Rows % 7 == 0 are all-zero codes (every scale sign shows in the
// product); rows % 11 == 0 sweep -128..127; other blocks force a negative
// weight, a zero weight and a positive weight and fill the rest pseudo-random.
std::vector<uint8_t> make_q8_src(uint64_t rows, uint64_t K) {
    const uint64_t nb = K / 32;
    std::vector<uint8_t> src((size_t) rows * nb * 34);
    static const uint16_t scales[] = {
        0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x83FF, 0x0400, 0x8400,
        0x3555, 0xB555, 0x3C00, 0xBC00, 0x3800, 0xB800, 0x7BFF, 0xFBFF
    };
    uint32_t seed = 0x12345678u + (uint32_t) (rows * 131 + K);
    for (uint64_t r = 0; r < rows; r++) {
        for (uint64_t b = 0; b < nb; b++) {
            uint8_t * blk = src.data() + ((size_t) r * nb + b) * 34;
            const uint16_t d = scales[(r * 3 + b * 5) % 16];
            blk[0] = (uint8_t) (d & 0xFF);
            blk[1] = (uint8_t) (d >> 8);
            for (int kk = 0; kk < 32; kk++) {
                int q;
                if (r % 7 == 0) {
                    q = 0;  // all-zero codes: every scale sign shows in the product
                } else if (r % 11 == 0) {
                    // full -128..127 sweep including the extremes
                    q = (int) (((r * 3 + b * 5 + (uint64_t) kk * 7) % 256u)) - 128;
                } else {
                    if (kk == 0) {
                        q = -77;  // negative weight in every block
                    } else if (kk == 1) {
                        q = 0;  // zero weight with this block's scale sign
                    } else if (kk == 2) {
                        q = 77;
                    } else {
                        const uint32_t x = lcg(seed);
                        q = (int) ((x >> 8) & 0xFFu) - 128;
                    }
                }
                blk[2 + kk] = (uint8_t) (int8_t) q;
            }
        }
    }
    return src;
}

// Extreme-values fixture: scales cycle over the largest finite f16 (65504),
// smallest f16 subnormal (0x0001), their negatives and +-0; every block holds
// the weights +127, -128, +1, -1 and 0 (int8 codes).
std::vector<uint8_t> make_q8_extreme_src(uint64_t rows, uint64_t K) {
    const uint64_t nb = K / 32;
    std::vector<uint8_t> src((size_t) rows * nb * 34);
    static const uint16_t scales[] = {
        0x7BFF, 0xFBFF, 0x0001, 0x8001, 0x0000, 0x8000
    };
    static const int weights[] = {127, -128, 1, -1, 0};
    for (uint64_t r = 0; r < rows; r++) {
        for (uint64_t b = 0; b < nb; b++) {
            uint8_t * blk = src.data() + ((size_t) r * nb + b) * 34;
            const uint16_t d = scales[(r + b) % 6];
            blk[0] = (uint8_t) (d & 0xFF);
            blk[1] = (uint8_t) (d >> 8);
            for (int kk = 0; kk < 32; kk++) {
                blk[2 + kk] = (uint8_t) (int8_t) weights[kk % 5];
            }
        }
    }
    return src;
}

struct ArmResult {
    uint64_t compared = 0;
    uint64_t bucket_a = 0;  // ref 0x8000 -> kernel 0x0000 (allowed)
    uint64_t bucket_b = 0;  // ref 0x0000 -> kernel 0x8000 (forbidden)
    uint64_t bucket_c = 0;  // everything else (forbidden)
    uint64_t ref_neg_zero = 0;
    uint64_t ref_pos_zero = 0;
    uint64_t ref_nan = 0, got_nan = 0;
    uint64_t ref_pinf = 0, got_pinf = 0;
    uint64_t ref_ninf = 0, got_ninf = 0;
    uint64_t ref_subnormal = 0, got_subnormal = 0;
};

// Run the product ELF on the fixture for (rows, K) and compare every element
// against ggml dequantize_row_q8_0 + ggml_fp32_to_fp16.
ArmResult run_shape(const std::vector<uint8_t> & elf, uint64_t rows, uint64_t K,
                    const char * tag, bool extreme) {
    ArmResult res;
    if (elf.empty()) {
        fprintf(stderr, "[dequant_q8_0_f16 %s] empty ELF\n", tag);
        res.bucket_c = 1;
        return res;
    }
    const uint64_t nb    = K / 32;
    const uint64_t n_pad = (rows + 255) / 256 * 256;
    const std::vector<uint8_t> src = extreme ? make_q8_extreme_src(rows, K)
                                             : make_q8_src(rows, K);

    std::vector<int8_t>   qplane((size_t) n_pad * K, 0);   // rows [rows, n_pad) zero
    std::vector<uint16_t> dplane((size_t) n_pad * nb, 0);  // ditto
    ggml::gaudi::q8_0_repack_host(src.data(), (uint32_t) K, (uint32_t) rows, (uint32_t) n_pad,
                                  qplane.data(), dplane.data());

    SimTensor wq({(uint64_t) qplane.size()}, tpc_lib_api::DATA_I8);
    SimTensor wd({n_pad, nb}, tpc_lib_api::DATA_F16);
    SimTensor out({rows, K}, tpc_lib_api::DATA_F16);
    memcpy(wq.i8(), qplane.data(), qplane.size());
    memcpy(wd.f16(), dplane.data(), dplane.size() * 2);

    SimHarness h;
    h.in_defs.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], wq);
    h.load_tensor(&h.in_defs.inputTensors[1], wd);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], out);

    h.out_defs.indexSpaceRank = 5;
    h.out_defs.indexSpaceGeometry[0] = (uint32_t) ((rows / 128) * nb);
    for (int d = 1; d < 5; d++) {
        h.out_defs.indexSpaceGeometry[d] = 1;
    }
    for (int t = 0; t < 3; t++) {
        auto & m = (t < 2) ? h.out_defs.inputTensorAccessPattern[t] : h.out_defs.outputTensorAccessPattern[0];
        const uint64_t last = (t == 0) ? (uint64_t) qplane.size() - 1
                                       : (t == 1) ? n_pad - 1 : K - 1;
        m.mapping[0].indexSpaceDim = 0; m.mapping[0].a = 0;
        m.mapping[0].start_b = 0; m.mapping[0].end_b = (float) last;
        m.mapping[1].indexSpaceDim = 0; m.mapping[1].a = 1;
        m.mapping[1].start_b = 0; m.mapping[1].end_b = 0;
    }
    if (elf.size() > h.out_defs.kernel.elfSize) {
        fprintf(stderr, "[dequant_q8_0_f16 %s] ELF too large\n", tag);
        res.bucket_c = 1;
        return res;
    }
    memcpy(h.out_defs.kernel.kernelElf, elf.data(), elf.size());
    h.out_defs.kernel.elfSize = (uint32_t) elf.size();

    std::vector<tpc_tests::TensorDesc2> descs = { wq.descriptor(), wd.descriptor(), out.descriptor() };
    h.run(descs);

    const bool plant = plant_ref();
    std::vector<block_q8_0> row_blocks(nb);
    std::vector<float>      ref(K);
    for (uint64_t r = 0; r < rows; r++) {
        memcpy(row_blocks.data(), src.data() + (size_t) r * nb * 34, (size_t) nb * 34);
        dequantize_row_q8_0(row_blocks.data(), ref.data(), (int64_t) K);
        for (uint64_t k = 0; k < K; k++) {
            uint16_t want = (uint16_t) ggml_fp32_to_fp16(ref[k]);
            if (plant && r == 0 && k == 0) {
                want ^= 1u;
            }
            const uint64_t idx  = k * rows + r;
            const uint16_t have = out.f16()[idx];

            if (bits_nan(want)) {
                res.ref_nan++;
            } else if (bits_inf(want)) {
                if ((want & 0x8000u) != 0u) res.ref_ninf++; else res.ref_pinf++;
            }
            if (bits_nan(have)) {
                res.got_nan++;
            } else if (bits_inf(have)) {
                if ((have & 0x8000u) != 0u) res.got_ninf++; else res.got_pinf++;
            }
            if (bits_subnormal(want)) res.ref_subnormal++;
            if (bits_subnormal(have)) res.got_subnormal++;
            if (want == 0x8000u) res.ref_neg_zero++;
            if (want == 0x0000u) res.ref_pos_zero++;

            if (have != want) {
                if (want == 0x8000u && have == 0x0000u) {
                    res.bucket_a++;
                } else if (want == 0x0000u && have == 0x8000u) {
                    if (res.bucket_b < 8) {
                        printf("[dequant_q8_0_f16 OFFEND] tag=%s rows=%llu K=%llu "
                               "bucket=b idx=%llu r=%llu k=%llu ref=0x%04x kernel=0x%04x\n",
                               tag, (unsigned long long) rows, (unsigned long long) K,
                               (unsigned long long) idx, (unsigned long long) r,
                               (unsigned long long) k, want, have);
                    }
                    res.bucket_b++;
                } else {
                    if (res.bucket_c < 8) {
                        printf("[dequant_q8_0_f16 OFFEND] tag=%s rows=%llu K=%llu "
                               "bucket=c idx=%llu r=%llu k=%llu ref=0x%04x kernel=0x%04x\n",
                               tag, (unsigned long long) rows, (unsigned long long) K,
                               (unsigned long long) idx, (unsigned long long) r,
                               (unsigned long long) k, want, have);
                    }
                    res.bucket_c++;
                }
            }
            res.compared++;
        }
    }
    printf("[dequant_q8_0_f16 %s] shape %llu rows x %llu K: compared %llu elements, "
           "bucket_a_ref_neg0_got_pos0 %llu, bucket_b_ref_pos0_got_neg0 %llu, "
           "bucket_c_other %llu, ref_neg_zero %llu, ref_pos_zero %llu, "
           "ref_nan %llu kernel_nan %llu, ref_pinf %llu kernel_pinf %llu, "
           "ref_ninf %llu kernel_ninf %llu, ref_subnormal %llu kernel_subnormal %llu\n",
           tag, (unsigned long long) rows, (unsigned long long) K,
           (unsigned long long) res.compared,
           (unsigned long long) res.bucket_a, (unsigned long long) res.bucket_b,
           (unsigned long long) res.bucket_c,
           (unsigned long long) res.ref_neg_zero, (unsigned long long) res.ref_pos_zero,
           (unsigned long long) res.ref_nan, (unsigned long long) res.got_nan,
           (unsigned long long) res.ref_pinf, (unsigned long long) res.got_pinf,
           (unsigned long long) res.ref_ninf, (unsigned long long) res.got_ninf,
           (unsigned long long) res.ref_subnormal, (unsigned long long) res.got_subnormal);
    return res;
}

struct Shapes {
    uint64_t rows, K;
};
const Shapes kShapes[] = {
    { 256, 5600 }, // 1,433,600 elements: the h1476 ladder fixture, 1 s256 block
    { 512, 64 },   // two 256-row blocks, small
    { 384, 1024 }, // odd 128-row block count: exercises the unpaired tail item
};
const Shapes kExtremeShapes[] = {
    { 256, 192 },  // one 256-row block, six 32-blocks: all six scales per row
    { 384, 192 },  // odd 128-row block count
};

ArmResult combine(ArmResult total, const ArmResult & r) {
    total.compared += r.compared;
    total.bucket_a += r.bucket_a;
    total.bucket_b += r.bucket_b;
    total.bucket_c += r.bucket_c;
    total.ref_neg_zero += r.ref_neg_zero;
    total.ref_pos_zero += r.ref_pos_zero;
    total.ref_nan += r.ref_nan; total.got_nan += r.got_nan;
    total.ref_pinf += r.ref_pinf; total.got_pinf += r.got_pinf;
    total.ref_ninf += r.ref_ninf; total.got_ninf += r.got_ninf;
    total.ref_subnormal += r.ref_subnormal; total.got_subnormal += r.got_subnormal;
    return total;
}

ArmResult run_all(const char * path, const char * tag, bool extreme) {
    const std::vector<uint8_t> elf = read_elf(path);
    ArmResult total;
    if (extreme) {
        for (const Shapes & s : kExtremeShapes) {
            total = combine(total, run_shape(elf, s.rows, s.K, tag, true));
        }
    } else {
        for (const Shapes & s : kShapes) {
            total = combine(total, run_shape(elf, s.rows, s.K, tag, false));
        }
    }
    printf("[dequant_q8_0_f16 %s] TOTAL compared %llu elements: "
           "bucket_a_ref_neg0_got_pos0 %llu, bucket_b_ref_pos0_got_neg0 %llu, "
           "bucket_c_other %llu, ref_neg_zero %llu, ref_pos_zero %llu, "
           "ref_nan %llu kernel_nan %llu, ref_pinf %llu kernel_pinf %llu, "
           "ref_ninf %llu kernel_ninf %llu, ref_subnormal %llu kernel_subnormal %llu\n",
           tag, (unsigned long long) total.compared,
           (unsigned long long) total.bucket_a, (unsigned long long) total.bucket_b,
           (unsigned long long) total.bucket_c,
           (unsigned long long) total.ref_neg_zero, (unsigned long long) total.ref_pos_zero,
           (unsigned long long) total.ref_nan, (unsigned long long) total.got_nan,
           (unsigned long long) total.ref_pinf, (unsigned long long) total.got_pinf,
           (unsigned long long) total.ref_ninf, (unsigned long long) total.got_ninf,
           (unsigned long long) total.ref_subnormal, (unsigned long long) total.got_subnormal);
    return total;
}

void expect_contract(const ArmResult & r) {
    ASSERT_EQ(r.bucket_b, 0u) << "forbidden reverse zero sign (ref +0 -> kernel -0)";
    ASSERT_EQ(r.bucket_c, 0u) << "non-zero-sign bit difference (incl. any NaN/Inf mismatch)";
    ASSERT_EQ(r.got_nan, r.ref_nan) << "NaN count differs";
    ASSERT_EQ(r.got_pinf, r.ref_pinf) << "+Inf count differs";
    ASSERT_EQ(r.got_ninf, r.ref_ninf) << "-Inf count differs";
    ASSERT_EQ(r.got_subnormal, r.ref_subnormal) << "subnormal count differs";
    ASSERT_GT(r.bucket_a, 0u) << "fixture must exercise ref -0 -> kernel +0";
    ASSERT_GT(r.ref_neg_zero, 0u) << "fixture must contain reference -0";
    ASSERT_GT(r.ref_pos_zero, 0u) << "fixture must contain reference +0";
}

}  // namespace

// Standard fixture: every mismatch must be the allowed one-directional
// ref -0 -> kernel +0; the fixture must exercise zero weights with both scale
// signs, negative weights with negative scales, and NaN/Inf must match.
TEST(DequantQ8_0F16Gaudi2, ProductStandardBuckets) {
    const std::vector<uint8_t> elf = read_elf(DEQUANT_Q8_0_F16_ELF);
    ASSERT_FALSE(elf.empty());
    const ArmResult r = run_all(DEQUANT_Q8_0_F16_ELF, "standard", false);
    expect_contract(r);
}

// Extreme-values fixture built through q8_0_repack_host: 65504, smallest f16
// subnormal, their negatives and +-0 scales; weights +127, -128, +1, -1, 0.
// Overflow to +-Inf and subnormal f16 results must be bit-identical to the
// reference; the only allowed difference is the one-directional zero sign.
TEST(DequantQ8_0F16Gaudi2, ProductExtremeValues) {
    const std::vector<uint8_t> elf = read_elf(DEQUANT_Q8_0_F16_ELF);
    ASSERT_FALSE(elf.empty());
    const ArmResult r = run_all(DEQUANT_Q8_0_F16_ELF, "extreme", true);
    expect_contract(r);
    ASSERT_GT(r.ref_pinf, 0u) << "fixture must overflow to +Inf";
    ASSERT_GT(r.ref_ninf, 0u) << "fixture must overflow to -Inf";
    ASSERT_GT(r.ref_subnormal, 0u) << "fixture must produce subnormal f16 results";
    ASSERT_EQ(r.ref_nan, 0u) << "reference fixture is finite/Inf only";
    ASSERT_EQ(r.got_nan, 0u) << "kernel produced NaN";
}
