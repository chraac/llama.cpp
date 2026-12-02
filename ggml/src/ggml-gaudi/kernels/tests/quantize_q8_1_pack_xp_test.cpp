// kernels/tests/quantize_q8_1_pack_xp_test.cpp — h1245 sim proof for the xp
// pair's PRODUCER, quantize_q8_1_pack_xp_gaudi2 (tests/quantize_q8_1_
// packprobe_gaudi2.c, -DPACK=1 -DXD_IN_PLANE=1): the live blk128 activation-
// plane producer since dev c7fe10a43.
//
// Why this test exists (h1234's lesson): the xp READER twin
// (gemv_q4_0_blk128shuf_xp_test.cpp) builds the plane with HOST code, so the
// producer had never run on the sim. The first producer (457d85ca84) passed
// that reader test and every card-free gate and was wrong on hardware
// (607/610: three q4_0 n=1 m=16 rows inf). This twin runs the PRODUCER on the
// sim and feeds ITS x_q / x_d / plane to the readers.
//
// Assertions (nc == 1 only: the blk128 readers' nc > 1 axis is a sim gap, see
// gemv_q4_0_blk128bias_test.cpp's DISABLED_BatchAxisSimGap):
//   1. x_d == the CPU block scales BITWISE (d = amax * (1/63), the kernel's own
//      f32 expression); x_q within one count of the round-to-nearest-even
//      reference (the reciprocal is the sim's).
//   2. the PLANE: every CODE byte (0..7 of each 64-B group) == the kernel's
//      OWN x_q[8j + (l & 7)] -- compared against x_q, not the host, so the
//      layout check is independent of rounding -- and the 16 documented scale
//      positions (f32 element 2 of each 64-B group of each of the four
//      vectors: bytes 8..11, 72..75, 136..139, 200..203) carry the EXACT x_d
//      bits. Bytes 12..63 of a group are dead to every blk128 reader (the i8
//      gather sources only bytes 0..7) and are not asserted.
//   3. the CHAIN: ggml_gemv_q4_0_blk128shuf_xp on the sim plane == a CPU
//      integer-dot reference built from the producer's OWN codes and scales;
//      ggml_gemv_q4_0_blk128bias with a zero bias is BITWISE the xp reader.
//   4. the CONTROL (rank 5): the SHIPPED packer's plane (quantize_q8_1_pack,
//      unstuffed) has the same code bytes, and the xp reader on it MUST
//      mismatch the reference -- the h1239 predicate. A reader that did not
//      read the plane's scale bytes would pass this arm.
//   5. REGISTRATION: the xp and shipped packer blobs are non-empty and
//      byte-distinct (h79; h1237 item 4's vacuous-compare lesson: a refused
//      instantiate must fail loudly, never pass on two empty blobs).
//
// BITE HOOK: with SIM_PLANT_REF=1 a defect is planted in the pinned quantity
// and EVERY comparator in this file must FAIL (the binary exits non-zero):
//   - chain (3): one stuffed f32 in the plane copy fed to the readers is
//     overwritten (block 1, vector 2, group 0 -- the position the reader's
//     last-c0 broadcast actually reads; a plant in vector 0 is overwritten by
//     the body and measured GREEN in this twin's first run) -> the readers'
//     output must differ from the CPU reference;
//   - control (4): the inequality is inverted (equality demanded);
//   - layout / scales (1, 2) and blobs (5): the expected value is planted.
// Running unset restores the true comparators.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128BIAS;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128SHUF_XP;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1_PACK;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1_PACK_XP;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;
using ggml::gaudi::simtest::sim_act_slack_bytes;

namespace {

bool plant_ref() {
    const char * p = getenv("SIM_PLANT_REF");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0;
}

uint32_t f32_bits(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    return u;
}

// a stuffed plane's scale positions: f32 element 2 of each 64-B group of each
// of the block's four 256-B vectors (bytes 8..11, 72..75, 136..139, 200..203
// -- 16 per block; the reader broadcasts exactly these)
size_t plane_off(uint64_t b, uint64_t j, uint64_t l) {
    return (size_t) b * 1024 + (size_t) j * 256 + l;
}

// one producer run: x -> x_q, x_d, plane on the sim, plus the host scales
struct Packed {
    uint64_t           k, nb;
    SimTensor          x, xq, xd, plane;
    std::vector<float> host_d;  // amax * (1/63) in f32 -- the kernel's expression

    Packed(uint64_t k_, bool zero_block1)
        : k(k_), nb(k_ / 32), x({k_, 1}, tpc_lib_api::DATA_F32),
          xq({k_, 1}, tpc_lib_api::DATA_I8), xd({nb, 1}, tpc_lib_api::DATA_F32),
          plane({nb * 1024, 1}, tpc_lib_api::DATA_I8, sim_act_slack_bytes()) {
        // NON-PERIODIC activation: the LCG times a per-block and per-element
        // magnitude, so every block's scale is its own (a periodic pattern
        // hides a scale/block swap -- the h1237 lesson)
        uint32_t seed = 0x58505831u;  // "XPX1"
        for (uint64_t i = 0; i < k; i++) {
            const float mag = (float) (1 + (i % 7)) * (float) (1 + ((i / 32) % 5));
            x.f32()[i]      = simtest::lcg_f32(seed) * mag;
        }
        if (zero_block1 && nb >= 2) {
            for (uint64_t i = 32; i < 64; i++) {
                x.f32()[i] = 0.0f;  // amax == 0 -> d = 0, q = 0, plane scale 0
            }
        }
        // sentinels: an unwritten output byte is visible
        memset(xq.u8(), 0xA5, xq.data.size());
        memset(plane.u8(), 0x5A, plane.data.size());
        for (uint64_t b = 0; b < nb; b++) {
            xd.f32()[b] = -777.0f;
        }
        host_d.resize(nb);
        for (uint64_t b = 0; b < nb; b++) {
            float amax = 0.0f;
            for (uint64_t i = 0; i < 32; i++) {
                amax = std::max(amax, std::fabs(x.f32()[b * 32 + i]));
            }
            host_d[b] = amax * (1.0f / 63.0f);
        }
    }

    // the round-to-nearest-even code the kernel's convert should produce
    // (within one count: the reciprocal is the sim's approximation)
    int host_q(uint64_t i) {
        const uint64_t b  = i / 32;
        const float     id = host_d[b] != 0.0f ? 1.0f / host_d[b] : 0.0f;
        float           q  = x.f32()[i] * id;
        q                   = q > 63.0f ? 63.0f : (q < -63.0f ? -63.0f : q);
        return (int) std::nearbyint(q);  // FE_TONEAREST: ties to even
    }

    void run(uint32_t id) {
        SimHarness h;
        h.in_defs.inputTensorNr = 1;
        h.load_tensor(&h.in_defs.inputTensors[0], x);
        h.in_defs.outputTensorNr = 3;
        h.load_tensor(&h.in_defs.outputTensors[0], xq);
        h.load_tensor(&h.in_defs.outputTensors[1], xd);
        h.load_tensor(&h.in_defs.outputTensors[2], plane);
        ASSERT_EQ(h.instantiate(id), tpc_lib_api::GLUE_SUCCESS) << "producer id " << id;
        std::vector<tpc_tests::TensorDesc2> d = { x.descriptor(), xq.descriptor(), xd.descriptor(),
                                                  plane.descriptor() };
        h.run(d);
    }
};

// ---- 1 + 2: scales bitwise, codes within one count, the plane layout ----------

void check_producer(uint64_t k, bool stuffed, bool zero_block1 = false) {
    Packed p(k, zero_block1);
    p.run(stuffed ? GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1_PACK_XP : GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1_PACK);
    const bool plant = plant_ref();

    // non-vacuity: every output was written
    for (uint64_t b = 0; b < p.nb; b++) {
        ASSERT_NE(f32_bits(p.xd.f32()[b]), f32_bits(-777.0f)) << "x_d block " << b << " unwritten";
    }

    // 1) x_d == the CPU block scales bitwise (planted: the doubled scale)
    for (uint64_t b = 0; b < p.nb; b++) {
        float want = p.host_d[b];
        if (plant) {
            want = want * 2.0f;
        }
        ASSERT_EQ(f32_bits(p.xd.f32()[b]), f32_bits(want))
            << "x_d block " << b << ": got " << p.xd.f32()[b] << " want " << want;
    }
    // x_q within one count of the RHNE reference (planted: the expected code
    // is moved by seven, far past the one-count tolerance)
    for (uint64_t i = 0; i < p.k; i++) {
        int want = p.host_q(i);
        if (plant) {
            want = std::min(63, want + 7);
        }
        ASSERT_LE(std::abs((int) p.xq.i8()[i] - want), 1)
            << "x_q element " << i << ": got " << (int) p.xq.i8()[i] << " want " << want;
    }

    // 2) the plane: code bytes == the kernel's own x_q; the 16 scale positions
    //    == the kernel's own x_d bits (planted: the doubled scale bits). In a
    //    stuffed plane bytes 12..63 of a group are dead to every blk128 reader
    //    (the i8 gather sources only bytes 0..7) and are not asserted; in the
    //    shipped plane every byte is a code byte. Mismatches are collected and
    //    reported with the evidence (the position's 4 bytes, the wanted bits,
    //    and which block's x_d -- if any -- the position holds).
    size_t bad_codes = 0, bad_scales = 0;
    std::string report;
    for (uint64_t b = 0; b < p.nb; b++) {
        float scale_bits_src = p.xd.f32()[b];
        if (plant && stuffed) {
            scale_bits_src = scale_bits_src * 2.0f;
        }
        const uint32_t scale_bits = f32_bits(scale_bits_src);
        for (uint64_t j = 0; j < 4; j++) {
            for (uint64_t l = 0; l < 256; l++) {
                const size_t off = plane_off(b, j, l);
                if (stuffed && (l & 63) == 8) {
                    uint32_t got;
                    memcpy(&got, &p.plane.u8()[off], 4);
                    if (got != scale_bits) {
                        bad_scales++;
                        if (report.size() < 4000) {
                            char line[256];
                            snprintf(line, sizeof line,
                                     "scale pos block %llu vector %llu group %llu: got 0x%08x want 0x%08x "
                                     "(x_d %g, got as f32 %g)\n",
                                     (unsigned long long) b, (unsigned long long) j,
                                     (unsigned long long) (l >> 6), got, scale_bits, (double) scale_bits_src,
                                     (double) [&] { float f; memcpy(&f, &got, 4); return f; }());
                            report += line;
                        }
                    }
                } else if (!stuffed || (l & 63) < 8) {
                    if (p.plane.u8()[off] != (uint8_t) p.xq.i8()[b * 32 + 8 * j + (l & 7)]) {
                        bad_codes++;
                        if (report.size() < 4000) {
                            char line[256];
                            snprintf(line, sizeof line,
                                     "code block %llu vector %llu byte %llu: got 0x%02x want 0x%02x\n",
                                     (unsigned long long) b, (unsigned long long) j, (unsigned long long) l,
                                     (unsigned) p.plane.u8()[off],
                                     (unsigned) (uint8_t) p.xq.i8()[b * 32 + 8 * j + (l & 7)]);
                            report += line;
                        }
                    }
                }
            }
        }
    }
    if (bad_scales || bad_codes) {
        // which block's x_d (if any) does the first bad scale position hold?
        if (bad_scales && report.size() < 6000) {
            for (uint64_t b = 0; b < p.nb; b++) {
                for (uint64_t g = 0; g < 4; g++) {
                    uint32_t got;
                    memcpy(&got, &p.plane.u8()[plane_off(b, 0, 64 * g + 8)], 4);
                    int match = -1;
                    for (uint64_t bb = 0; bb < p.nb; bb++) {
                        if (got == f32_bits(p.xd.f32()[bb])) {
                            match = (int) bb;
                        }
                    }
                    char line[160];
                    snprintf(line, sizeof line, "block %llu vec0 group %llu -> 0x%08x = x_d[%d]\n",
                             (unsigned long long) b, (unsigned long long) g, got, match);
                    report += line;
                    if (b >= 4) {
                        break;
                    }
                }
                if (b >= 4) {
                    break;
                }
            }
        }
        FAIL() << "plane layout: " << bad_scales << " bad scale position(s), " << bad_codes
               << " bad code byte(s)\n"
               << report;
    }
}

// ---- 3 + 4: the readers on the producer's plane ------------------------------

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

int qsig_of(uint64_t row, uint64_t kk) {
    return (int) (((row * 3 + kk * 5) % 16) - 8);  // q4_0 signed [-8, 7]
}

// the blk128 packed weight plane exactly as gemv_q4_0_blk128bias_test.cpp
// builds it (512-row items, 4 x 2 KiB chunks per 32-k block)
struct Weights {
    uint64_t k, n, nb, n_pad;
    SimTensor wq, wd, bias;

    Weights(uint64_t k_, uint64_t n_)
        : k(k_), n(n_), nb(k_ / 32), n_pad((n_ + 511) / 512 * 512),
          wq({(k / 2) * n_pad}, tpc_lib_api::DATA_I8), wd({n_pad, nb}, tpc_lib_api::DATA_F16),
          bias({n}, tpc_lib_api::DATA_F32) {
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
                const uint64_t b   = kk / 32;
                const uint64_t e   = kk % 32;
                const uint64_t cc  = e / 4;
                const uint64_t ee  = e % 4;
                const uint64_t pos = 2 * r + ee / 2;
                const uint64_t idx = rb * (nb * 8192) + b * 8192 + bi * 2048 + cc * 256 + pos;
                const uint8_t  code = (uint8_t) (qsig_of(row, kk) + 8);
                if ((ee & 1) == 0) {
                    qplane[(size_t) idx] |= (uint8_t) (code & 0x0F);
                } else {
                    qplane[(size_t) idx] |= (uint8_t) ((code & 0x0F) << 4);
                }
            }
        }
        memcpy(wq.u8(), qplane.data(), qplane.size());
    }
};

// run a blk128 reader (the xp body: 4 inputs; the bias body: 5) on `plane`
std::vector<float> run_reader(uint32_t id, const Packed & p, const Weights & w, const SimTensor & plane) {
    SimTensor o({w.n, 1}, tpc_lib_api::DATA_F32);
    SimHarness h;
    h.in_defs.inputTensorNr = 4;
    h.load_tensor(&h.in_defs.inputTensors[0], plane);
    h.load_tensor(&h.in_defs.inputTensors[1], p.xd);
    h.load_tensor(&h.in_defs.inputTensors[2], w.wq);
    h.load_tensor(&h.in_defs.inputTensors[3], w.wd);
    if (id == GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128BIAS) {
        h.load_tensor(&h.in_defs.inputTensors[4], w.bias);
        h.in_defs.inputTensorNr = 5;
    }
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);
    // EXPECT (not ASSERT): this helper returns a value, and ASSERT's `return;`
    // does not compile here (the sibling twins do the same)
    EXPECT_EQ(h.instantiate(id), tpc_lib_api::GLUE_SUCCESS) << "reader id " << id;
    std::vector<tpc_tests::TensorDesc2> d = { plane.descriptor(), p.xd.descriptor(), w.wq.descriptor(),
                                              w.wd.descriptor() };
    if (id == GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128BIAS) {
        d.push_back(w.bias.descriptor());
    }
    d.push_back(o.descriptor());
    h.run(d);
    return std::vector<float>(o.f32(), o.f32() + w.n);
}

// the CPU reference from the producer's OWN codes and scales (SimTensor's
// element accessors are non-const, hence the non-const reference)
std::vector<double> chain_ref(Packed & p, const Weights & w) {
    std::vector<double> ref(w.n, 0.0);
    for (uint64_t row = 0; row < w.n; row++) {
        double acc = 0.0;
        for (uint64_t b = 0; b < p.nb; b++) {
            int32_t isum = 0;
            for (uint64_t e = 0; e < 32; e++) {
                isum += qsig_of(row, b * 32 + e) * (int) p.xq.i8()[b * 32 + e];
            }
            acc += (double) isum * (double) f16_value(row + b) * (double) p.xd.f32()[b];
        }
        ref[row] = acc;
    }
    return ref;
}

void expect_near_rows(const std::vector<float> & got, const std::vector<double> & ref, const char * who) {
    ASSERT_EQ(got.size(), ref.size());
    for (size_t row = 0; row < got.size(); row++) {
        EXPECT_NEAR(got[row], ref[row], 1e-5 * std::fabs(ref[row]) + 1e-2) << who << " row " << row;
    }
}

// the readers must reproduce the CPU reference on the producer's plane; the
// plant overwrites ONE stuffed f32 (block 1, vector 2, group 0 = the position
// the reader's last-c0 broadcast reads) in the plane copy they read, so the
// xp reader must differ from the reference while the x_d-reading bias body
// stays exact
void check_chain(uint64_t k, uint64_t n) {
    Packed  p(k, false);
    Weights w(k, n);
    p.run(GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1_PACK_XP);

    SimTensor plane = p.plane;  // a copy: the plant must not touch the producer's output
    if (plant_ref()) {
        // The reader re-broadcasts xs_b per c0 and keeps the LAST iteration's
        // (gemv_q4_0_blk128shuf_xp_gaudi2.c: "the last c0 iteration's broadcast
        // is the block's value"), so the scale it USES comes from the block's
        // VECTOR 2, f32 element 2 of each group. A plant in vector 0 is
        // overwritten -- measured green in this twin's first run. Block 1
        // exists (k >= 64 in every case below).
        const float bad = p.xd.f32()[1] * 2.0f;
        memcpy(&plane.u8()[plane_off(1, 2, 8)], &bad, 4);
        ASSERT_NE(memcmp(&plane.u8()[plane_off(1, 2, 8)], &p.xd.f32()[1], 4), 0) << "plant did not bite";
    }

    const std::vector<float>  xp   = run_reader(GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128SHUF_XP, p, w, plane);
    const std::vector<float>  bias = run_reader(GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128BIAS, p, w, plane);
    const std::vector<double> ref  = chain_ref(p, w);

    // 3a) the xp reader == the CPU reference (the planted plane must break it)
    expect_near_rows(xp, ref, "xp reader on producer plane");
    // 3b) the bias body with a zero bias == the xp reader, bitwise (the
    //     planted plane breaks the xp side only: the bias body reads x_d)
    ASSERT_EQ(memcmp(xp.data(), bias.data(), sizeof(float) * w.n), 0)
        << "xp reader and zero-bias body differ on the producer plane";
    // the bias body itself == the reference (it reads x_d, not the plane's scale)
    expect_near_rows(bias, ref, "zero-bias body on producer plane");
}

// 4) the SHIPPED packer's plane: the same code bytes, no scale -> the xp
//    reader must mismatch the reference (planted: equality demanded)
void check_shipped_plane_control(uint64_t k, uint64_t n) {
    Packed  p(k, false);
    Weights w(k, n);
    p.run(GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1_PACK);
    const std::vector<double> ref = chain_ref(p, w);

    // the shipped plane is ALL code bytes: byte l of vector j == x_q[8j + (l&7)]
    for (uint64_t b = 0; b < p.nb; b++) {
        for (uint64_t j = 0; j < 4; j++) {
            for (uint64_t l = 0; l < 256; l++) {
                ASSERT_EQ(p.plane.u8()[plane_off(b, j, l)], (uint8_t) p.xq.i8()[b * 32 + 8 * j + (l & 7)])
                    << "shipped plane block " << b << " vector " << j << " byte " << l;
            }
        }
    }
    // non-vacuity: the four broadcast positions do NOT hold the scale bits
    for (uint64_t g = 0; g < 4; g++) {
        uint32_t got;
        memcpy(&got, &p.plane.u8()[plane_off(1, 0, 64 * g + 8)], 4);
        ASSERT_NE(got, f32_bits(p.xd.f32()[1])) << "shipped plane group " << g << " already holds the scale";
    }

    const std::vector<float> xp = run_reader(GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128SHUF_XP, p, w, p.plane);
    size_t mismatches = 0;
    for (size_t row = 0; row < xp.size(); row++) {
        const double want = ref[row];
        if (std::fabs(xp[row] - want) > 1e-5 * std::fabs(want) + 1e-2) {
            mismatches++;
        }
    }
    if (plant_ref()) {
        EXPECT_EQ(mismatches, 0u) << "PLANT: the xp reader accepted the shipped (unstuffed) plane";
    } else {
        EXPECT_GT(mismatches, 0u) << "the xp reader accepted the shipped (unstuffed) plane "
                                     "(it is not reading the plane's scale bytes)";
    }
}

// 5) the two packer blobs: non-empty and byte-distinct
std::vector<unsigned char> glue_blob(uint32_t id, const Packed & p) {
    SimHarness h;
    h.in_defs.inputTensorNr = 1;
    h.load_tensor(&h.in_defs.inputTensors[0], p.x);
    h.in_defs.outputTensorNr = 3;
    h.load_tensor(&h.in_defs.outputTensors[0], p.xq);
    h.load_tensor(&h.in_defs.outputTensors[1], p.xd);
    h.load_tensor(&h.in_defs.outputTensors[2], p.plane);
    EXPECT_EQ(h.instantiate(id), tpc_lib_api::GLUE_SUCCESS) << "instantiate id " << id;
    const unsigned char * base = (const unsigned char *) h.out_defs.kernel.kernelElf;
    return std::vector<unsigned char>(base, base + h.out_defs.kernel.elfSize);
}

}  // namespace

// one item, two blocks (block 1 all zero: d = 0, q = 0, plane scale bits 0)
TEST(QuantizeQ8_1PackXpGaudi2, PlaneLayoutK64ZeroBlock) { check_producer(64, true, true); }
// one item, all eight blocks: every source group and every K of the splice
TEST(QuantizeQ8_1PackXpGaudi2, PlaneLayoutK256) { check_producer(256, true); }
// one short item (7 blocks): block 7's plane stores must be skipped, its
// x_d / x_q never written
TEST(QuantizeQ8_1PackXpGaudi2, PlaneLayoutK224Tail) { check_producer(224, true); }
// five items, the last holding ONE block: the item loop with a short tail
TEST(QuantizeQ8_1PackXpGaudi2, PlaneLayoutK1056FiveItems) { check_producer(1056, true); }
// the shipped packer: the same code layout with no scale splice
TEST(QuantizeQ8_1PackXpGaudi2, ShippedPlaneLayoutK256) { check_producer(256, false); }

// the chain: the readers on the sim producer's plane
TEST(QuantizeQ8_1PackXpGaudi2, ChainK64N512)  { check_chain(64, 512); }
TEST(QuantizeQ8_1PackXpGaudi2, ChainK256N512) { check_chain(256, 512); }

// rank 5's control arm: the unstuffed plane is rejected by the xp reader
TEST(QuantizeQ8_1PackXpGaudi2, ShippedPlaneRejectedByXpReader) { check_shipped_plane_control(64, 512); }

TEST(QuantizeQ8_1PackXpGaudi2, BlobsDistinct) {
    Packed p(64, false);
    const std::vector<unsigned char> xp      = glue_blob(GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1_PACK_XP, p);
    const std::vector<unsigned char> shipped = glue_blob(GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1_PACK, p);
    ASSERT_FALSE(xp.empty()) << "empty xp packer blob (a refused instantiate)";
    ASSERT_FALSE(shipped.empty()) << "empty shipped packer blob (a refused instantiate)";
    ASSERT_GT(xp.size(), 64u);
    ASSERT_GT(shipped.size(), 64u);
    if (plant_ref()) {
        EXPECT_TRUE(xp == shipped) << "PLANT: the two packer blobs should be identical";
    } else {
        EXPECT_FALSE(xp == shipped) << "the xp and shipped packer blobs are identical (h79)";
    }
}
