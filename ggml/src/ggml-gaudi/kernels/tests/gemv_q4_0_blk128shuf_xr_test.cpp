// kernels/tests/gemv_q4_0_blk128shuf_xr_test.cpp — h1237 item 4 sim proof for
// gemv_q4_0_blk128shuf_xr_gaudi2: the shipped blk128 decode body with the
// per-block x_d scalar load replaced by ONE 64-lane f32 tensor read of x_d per
// group of 64 blocks (in the group header, outside the counted c0 loop) plus
// v_broadcast_element_f32 with the runtime block index.
//
// The plane is the SHIPPED packer's (quantize_q8_1_pack, PACK=1,
// XD_IN_PLANE=0): the code layout documented in gemv_q4_0_blk128shuf_gaudi2.c's
// prologue, the 16 dead positions per block left as that packer leaves them.
// x_d carries the block scales; this body ignores the dead bytes.
//
// x_d slack: the group read covers 64 f32 at x_d + 64*g, so the last partial
// group reads up to 63 floats past nb. On the device those lanes are never
// broadcast (the block loop stops at min(64g + 64, B)) and the tensor unit
// returns the descriptor's padding value past dims[0] (K20, 56/56 on the card);
// the real dispatch's x_d sits at the start of a scratch sub-range that holds
// >= 63 floats past nb for every nb (the model-free probe allocated
// (nb + 64) * 4). The fixture models 64 floats of slack and POISONS it
// (-777): a body that ever broadcast a past-nb lane would show it whether the
// tensor unit clips or reads the bytes.
//
// Assertions:
//   1. BlobIdentity: the XR glue id resolves to its OWN .o (dlsym on the
//      objcopy symbols) and its bytes differ from the xp body and from the
//      shipped-arithmetic body (blk128bias) -- a twin that hard-codes another
//      blob proves nothing (the h79/h100 rule). (The rot body is not compared:
//      it has no SIM_TEST row, and the manifest checker forbids a test from
//      instantiating an id without one.)
//   2. PlainPlane: on the shipped packer's plane the xr body and
//      ggml_gemv_q4_0_blk128bias with a zero bias (the shipped arithmetic body,
//      scale from x_d) are BITWISE identical and match the CPU reference, at
//      shapes whose last group is exact (nb % 64 == 0), 1 block long, 32 blocks
//      long and 63 blocks short.
//   3. StuffedPlaneIgnored: with the plane's dead bytes carrying a WRONG scale
//      (the xp plane contract violated on purpose), xr is STILL bitwise the
//      shipped body (it reads x_d) while the xp body is NOT -- so the xr blob is
//      not the xp blob and it reads x_d, not the plane.
//
// nc == 1 only (the simulator does not model this body's nc > 1 activation
// column -- see the DISABLED_BatchAxisSimGap case in
// gemv_q4_0_blk128bias_test.cpp). Same fixture as
// gemv_q4_0_blk128shuf_xp_test.cpp, with the x_d slack added.

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128BIAS;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128SHUF_XP;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128SHUF_XR;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;
using ggml::gaudi::simtest::sim_act_slack_bytes;

namespace {

// the slack past x_d's nb floats, in floats: the device buffer's minimum (63)
// rounded to the read's own granularity
constexpr uint64_t XD_SLACK_FLOATS = 64;
// the poison in the slack lanes: never a block scale, never a product here
constexpr float XD_SLACK_POISON = -777.0f;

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

// NON-periodic in b (h1236: a 16-periodic pattern masks a group-relative
// extract) and not a function of b % 64 either
float xd_value(uint64_t b) {
    return 0.25f + 0.00390625f * (float) ((b * 37 + 11) % 251) + 0.5f * (float) (b / 64);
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

    // stuff: the value spliced into the plane's 16 dead positions per block
    // (the xp contract wants x_d[b]; this fixture stuffs a constant so the
    // stuffed plane is deliberately WRONG for an xp reader). stuff == 0 = off.
    Fixture(uint64_t k_, uint64_t n_, float stuff)
        : nb(k_ / 32), k(k_), n(n_), n_pad((n_ + 511) / 512 * 512),
          xq({nb * 1024, 1}, tpc_lib_api::DATA_I8, sim_act_slack_bytes()),
          xd({nb, 1}, tpc_lib_api::DATA_F32, XD_SLACK_FLOATS * 4),
          wq({(k / 2) * n_pad}, tpc_lib_api::DATA_I8),
          wd({n_pad, nb}, tpc_lib_api::DATA_F16),
          bias({n}, tpc_lib_api::DATA_F32) {
        // the slack past nb: poisoned, so a broadcast of a past-nb lane shows
        for (uint64_t i = 0; i < XD_SLACK_FLOATS; i++) {
            xd.f32()[nb + i] = XD_SLACK_POISON;
        }
        // packed plane: byte l of vector j = code 8j + (l & 7), then the
        // (wrong) scale in the dead bytes when stuffing
        for (uint64_t b = 0; b < nb; b++) {
            for (uint64_t j = 0; j < 4; j++) {
                for (uint64_t l = 0; l < 256; l++) {
                    xq.i8()[b * 1024 + j * 256 + l] = (int8_t) act_of(b * 32 + 8 * j + (l & 7));
                }
            }
            xd.f32()[b] = xd_value(b);
            if (stuff != 0.0f) {
                // f32 element 2 of every 64-byte group of every 256-B vector
                for (uint64_t j = 0; j < 4; j++) {
                    for (uint64_t t = 0; t < 4; t++) {
                        const size_t off = (size_t) b * 1024 + (size_t) j * 256 + 8 + 64 * t;
                        memcpy(&xq.u8()[off], &stuff, 4);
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

    // the four-operand form (x_q plane, x_d, w_q, w_d -> out) that the xr, xp
    // and rot bodies share
    std::vector<float> run4(uint32_t kernel_id) {
        SimTensor o({n, 1}, tpc_lib_api::DATA_F32);
        SimHarness h;
        h.in_defs.inputTensorNr = 4;
        h.load_tensor(&h.in_defs.inputTensors[0], xq);
        h.load_tensor(&h.in_defs.inputTensors[1], xd);
        h.load_tensor(&h.in_defs.inputTensors[2], wq);
        h.load_tensor(&h.in_defs.inputTensors[3], wd);
        h.in_defs.outputTensorNr = 1;
        h.load_tensor(&h.in_defs.outputTensors[0], o);
        EXPECT_EQ(h.instantiate(kernel_id), tpc_lib_api::GLUE_SUCCESS);
        std::vector<tpc_tests::TensorDesc2> d = { xq.descriptor(), xd.descriptor(),
                                                  wq.descriptor(), wd.descriptor(),
                                                  o.descriptor() };
        h.run(d);
        return std::vector<float>(o.f32(), o.f32() + n);
    }

    std::vector<float> run_xr() { return run4(GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128SHUF_XR); }
    std::vector<float> run_xp() { return run4(GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128SHUF_XP); }

    // the shipped arithmetic body: scale from x_d, zero bias added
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

    // the CPU reference: integer dot per block, fp16 weight scale, f32
    // activation scale, no bias
    std::vector<float> reference() {
        std::vector<float> want(n);
        for (uint64_t row = 0; row < n; row++) {
            double acc = 0.0;
            for (uint64_t b = 0; b < nb; b++) {
                int32_t isum = 0;
                for (uint64_t e = 0; e < 32; e++) {
                    isum += qsig_of(row, b * 32 + e) * act_of(b * 32 + e);
                }
                acc += (double) isum * (double) f16_value(row + b) * (double) xd.f32()[b];
            }
            want[row] = (float) acc;
        }
        return want;
    }
};

void check_against_reference(Fixture & f, const std::vector<float> & got) {
    const std::vector<float> want = f.reference();
    for (uint64_t row = 0; row < f.n; row++) {
        EXPECT_NEAR(got[row], want[row], 1e-5 * std::fabs(want[row]) + 1e-2) << "row " << row;
    }
}

// h100 (h79 rule): the blob a glue id actually carries. instantiate() runs the
// glue's own copy_elf(), so the returned bytes are exactly what RunSimulation
// would execute for that id. `with_bias` binds the FIFTH input the
// shipped-arithmetic body (instantiate_gemv_q4_0_blk128bias: inputTensorNr == 5)
// demands; the xr and xp bodies take four. (The first build of this test,
// dev 1c101fc461, passed a 4-input geometry to the bias id and its instantiate
// refused with GLUE_INCOMPATIBLE_INPUT_SIZE -- a helper bug, not a body one.)
std::vector<unsigned char> glue_blob(uint32_t kernel, uint64_t nb, uint64_t n, bool with_bias = false) {
    const uint64_t     n_pad = (n + 511) / 512 * 512;
    SimTensor xq_t({nb * 1024, 1}, tpc_lib_api::DATA_I8, sim_act_slack_bytes());
    SimTensor xd_t({nb, 1}, tpc_lib_api::DATA_F32);
    SimTensor wq_t({(nb * 32 / 2) * n_pad}, tpc_lib_api::DATA_I8);
    SimTensor wd_t({n_pad, nb}, tpc_lib_api::DATA_F16);
    SimTensor b_t({n}, tpc_lib_api::DATA_F32);  // the bias body's fifth input {n}
    SimTensor o_t({n, 1}, tpc_lib_api::DATA_F32);

    SimHarness h;
    h.in_defs.inputTensorNr = with_bias ? 5u : 4u;
    h.load_tensor(&h.in_defs.inputTensors[0], xq_t);
    h.load_tensor(&h.in_defs.inputTensors[1], xd_t);
    h.load_tensor(&h.in_defs.inputTensors[2], wq_t);
    h.load_tensor(&h.in_defs.inputTensors[3], wd_t);
    if (with_bias) {
        h.load_tensor(&h.in_defs.inputTensors[4], b_t);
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

void check_plain_case(uint64_t k, uint64_t n) {
    Fixture f(k, n, /*stuff=*/0.0f);
    const std::vector<float> xr  = f.run_xr();
    const std::vector<float> ref = f.run_shipped();

    // 1) the xr body is bitwise the shipped arithmetic body on the shipped plane
    ASSERT_EQ(memcmp(xr.data(), ref.data(), sizeof(float) * n), 0)
        << "xr and shipped-arithmetic outputs differ (nb " << f.nb << ", last group "
        << f.nb - 64 * (f.nb / 64) << " blocks)";

    // 2) the CPU reference
    check_against_reference(f, xr);
}

}  // namespace

// ---- 1. blob identity ------------------------------------------------------
// The new cases are only meaningful if the XR id resolves to the reader-only
// ELF and not to the xp or the shipped body. copy_elf() copies the registered
// blob verbatim, and `_binary___<k>_o_start/end` is the whole `.<k>.o` file (the
// objcopy -I binary wrap), so these comparisons pin the registration: xr ==
// its own .o, and xr != xp, != blk128bias. The objcopy symbols are
// reached through dlsym, NOT a direct extern (a direct reference from this
// executable turns them into size-0 copy relocations that interpose on the
// glue .so's own definitions -- the h100 note in gemv_q8_splitk_test.cpp).
TEST(GemvQ4_0Blk128ShufXrGaudi2, BlobIdentity) {
    const std::vector<unsigned char> xr      = glue_blob(GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128SHUF_XR, 2, 512);
    const std::vector<unsigned char> xp      = glue_blob(GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128SHUF_XP, 2, 512);
    const std::vector<unsigned char> shipped = glue_blob(GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128BIAS, 2, 512,
                                                         /*with_bias=*/true);
    // a refused instantiate leaves elfSize 0: an empty blob would make every
    // "differs from" below vacuous
    ASSERT_FALSE(xr.empty());
    ASSERT_FALSE(xp.empty());
    ASSERT_FALSE(shipped.empty()) << "a blob came back empty (instantiate refused)";

    auto sym = [](const char * n) { return (const unsigned char *) dlsym(RTLD_DEFAULT, n); };

    const unsigned char * xr_start = sym("_binary___gemv_q4_0_blk128shuf_xr_gaudi2_o_start");
    const unsigned char * xr_end   = sym("_binary___gemv_q4_0_blk128shuf_xr_gaudi2_o_end");
    ASSERT_NE(xr_start, nullptr) << "xr .o symbols not found in the glue .so";
    ASSERT_NE(xr_end, nullptr);
    const size_t xr_len = (size_t) (xr_end - xr_start);
    ASSERT_GT(xr_len, 0u);
    ASSERT_EQ(xr.size(), xr_len) << "XR id did not resolve to xr's .o";
    EXPECT_EQ(memcmp(xr.data(), xr_start, xr_len), 0);

    EXPECT_FALSE(same_blob(xr, xp)) << "xr and xp are the same blob -- the xr cases would run the xp body";
    EXPECT_FALSE(same_blob(xr, shipped)) << "xr and the shipped-arithmetic body are the same blob";
}

// ---- 2. plain plane (the shipped packer's) ---------------------------------
// one 512-row item, ONE block: the single group reads 63 poisoned lanes past nb
TEST(GemvQ4_0Blk128ShufXrGaudi2, K32N512OneBlockGroup)   { check_plain_case(32, 512); }
// two blocks, one item: the group reads 62 poisoned lanes past nb
TEST(GemvQ4_0Blk128ShufXrGaudi2, K64N1024TwoBlocks)      { check_plain_case(64, 1024); }
// nb = 64: the group boundary is exact, no lane past nb
TEST(GemvQ4_0Blk128ShufXrGaudi2, K2048N512ExactGroup)    { check_plain_case(2048, 512); }
// nb = 65: two groups, the second ONE block long (63 poisoned lanes); row tail
TEST(GemvQ4_0Blk128ShufXrGaudi2, K2080N768SecondGroupOneBlock) { check_plain_case(2080, 768); }
// nb = 96: the second group is 32 blocks long -- the 27B's k=5120 / k=17408
// group shape (160 = 2x64 + 32, 544 = 8x64 + 32)
TEST(GemvQ4_0Blk128ShufXrGaudi2, K3072N512LastGroup32)   { check_plain_case(3072, 512); }
// nb = 127: the second group is 63 blocks long (one poisoned lane past nb)
TEST(GemvQ4_0Blk128ShufXrGaudi2, K4064N512LastGroup63)   { check_plain_case(4064, 512); }

// ---- 3. a stuffed plane is ignored -----------------------------------------
// The dead bytes carry a WRONG scale (7.0, not x_d[b]): the xr body still reads
// x_d and matches the shipped arithmetic body bitwise, while the xp body --
// which broadcasts the dead bytes -- does not. This is the behavioural proof
// that the xr blob is not the xp blob.
TEST(GemvQ4_0Blk128ShufXrGaudi2, StuffedPlaneIgnored) {
    Fixture f(3072, 512, /*stuff=*/7.0f);
    const std::vector<float> xr      = f.run_xr();
    const std::vector<float> ref     = f.run_shipped();
    const std::vector<float> xp      = f.run_xp();

    ASSERT_EQ(memcmp(xr.data(), ref.data(), sizeof(float) * 512), 0)
        << "xr moved when the plane's dead bytes were stuffed: it does not read x_d";
    check_against_reference(f, xr);
    // every block's scale in the xp body is 7.0 instead of x_d[b] (all < 2.0),
    // so the xp rows are a different number from the reference rows: require
    // nearly all rows to differ (a coincidental f32 bit-equal row is not a
    // proof failure; an xp body that did NOT read the dead bytes would leave
    // zero differing rows and make this case vacuous)
    size_t differing = 0;
    for (size_t row = 0; row < xp.size(); row++) {
        differing += (memcmp(&xp[row], &ref[row], sizeof(float)) != 0) ? 1u : 0u;
    }
    EXPECT_GE(differing, xp.size() - xp.size() / 16)
        << "the xp body did not read the stuffed dead bytes -- the discriminating case is vacuous";
}
