// kernels/tests/gemv_q4_0_blk128bias_xr_test.cpp — h1239 item 3 sim proof for
// gemv_q4_0_blk128bias_xr_gaudi2: the shipped FUSED residual body
// (gemv_q4_0_blk128bias_gaudi2: the blk128 decode GEMV + bias-only epilogue)
// with the per-block x_d scalar load replaced by ONE 64-lane f32 tensor read of
// x_d per group of 64 blocks (in the group header, outside the counted c0 loop)
// plus v_broadcast_element_f32 with the runtime block index -- the form the
// registered reader kernels/gemv_q4_0_blk128shuf_xr_gaudi2.c writes.
//
// The body reads the PLAIN x_d tensor and ignores the packed plane's dead bytes,
// so its producer is whatever quant_pack chose (the xp packer's STUFFED plane
// is the default since h1234; the shipped packer's UNSTUFFED plane in the "0"/
// "xr" states). Both planes are therefore covered, at the two production k
// (6144: nb = 192 = 3x64, exact groups; 17408: nb = 544 = 8x64 + 32, the last
// group 32 blocks long), nc == 1 (the family is n_tok == 1 only), a NON-ZERO
// bias, n == 512 (one 512-row item) and the two-item / row-tail shapes.
// h1250 adds the 1B's residual shapes (n = 2048 x k = 2048 and x k = 8192,
// nb = 64 and 256, four 512-row items) for the widened gate.
//
// x_d slack: the group read covers 64 f32 at x_d + 64*g, so the last partial
// group reads up to 63 floats past nb. On the device those lanes are never
// broadcast (the block loop stops at min(64g + 64, B)) and the tensor unit
// returns the descriptor's padding value past dims[0] (K20, 56/56 on the card);
// the real dispatch's x_d sits at the start of a page-rounded sub-range (>= 63
// floats of slack for every nb). The fixture models 64 floats of slack and
// POISONS it (-777): a body that ever broadcast a past-nb lane would show it
// whether the tensor unit clips or reads the bytes.
//
// Assertions:
//   1. BlobIdentity: the id resolves to its OWN .o (dlsym on the objcopy
//      symbols) and its bytes differ from the shipped fused body (blk128bias)
//      and from the four-operand reader (blk128shuf_xr) -- a twin that
//      hard-codes another blob proves nothing (the h79/h100 rule). Every blob
//      is asserted non-empty (a refused instantiate leaves elfSize 0 and would
//      make every "differs from" vacuous -- the ebcf9fa8d1 fix).
//   2. PlainPlane (UNSTUFFED, the shipped packer's): bias_xr is BITWISE the
//      shipped fused body's on the same five operands, BITWISE fl32(xr4 + bias)
//      where xr4 is the four-operand reader's output on the same plane (the
//      epilogue is one f32 add of the register accumulator), and within
//      tolerance of the CPU reference (integer dot per block, fp16 weight
//      scale, f32 activation scale, then the f32 bias -- acc first).
//   3. StuffedPlaneIgnored (STUFFED, the xp packer's): with the plane's dead
//      bytes carrying a WRONG scale (7.0), bias_xr is STILL bitwise the shipped
//      fused body (both read x_d) and == the reference, while the xp body --
//      which broadcasts the dead bytes -- is NOT its own reference: the
//      discriminating case is not vacuous.
//   4. Plant: SIM_PLANT_REF=1 makes the CPU reference deliberately wrong
//      (want*2 + 1) and every behavioural case FAILS (the comparator names the
//      kernel); unset restores the true reference.
//
// nc == 1 only (the simulator does not model this body's nc > 1 activation
// column -- see the DISABLED_BatchAxisSimGap case in
// gemv_q4_0_blk128bias_test.cpp). Fixture: gemv_q4_0_blk128shuf_xr_test.cpp's
// (the x_d slack and the non-periodic scale) with gemv_q4_0_blk128bias_test.cpp's
// non-zero bias and bias-inclusive reference.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128BIAS;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128BIAS_XR;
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
// the output's slack, in floats: a 512-row item partly past n (the n = 768
// tail case) stores its last 256 rows past dims[0]; the tensor unit masks them
// on the device and the simulator clips the same way (the sibling tests rely on
// it) -- the slack makes the fixture safe whichever way the simulator goes
constexpr uint64_t OUT_SLACK_FLOATS = 512;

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
// extract), not a function of b % 64, and carrying the group index b / 64 so a
// wrong-lane broadcast cannot land on the right value
float xd_value(uint64_t b) {
    return 0.25f + 0.00390625f * (float) ((b * 37 + 11) % 251) + 0.5f * (float) (b / 64);
}

int act_of(uint64_t kk) {
    return (int) (((kk * 7 + 11) % 61) - 30);  // 7-bit signed
}

int qsig_of(uint64_t row, uint64_t kk) {
    return (int) (((row * 3 + kk * 5) % 16) - 8);  // q4_0 signed [-8, 7]
}

// NON-zero, mixed-sign bias (gemv_q4_0_blk128bias_test.cpp's): (row % 9 - 4) * 0.375
float bias_value(uint64_t row) {
    return (float) ((int) (row % 9) - 4) * 0.375f;
}

bool plant_ref() {
    const char * p = getenv("SIM_PLANT_REF");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0;
}

struct Fixture {
    uint64_t nb, k, n, n_pad;
    SimTensor xq, xd, wq, wd, bias;

    // stuff: the value spliced into the plane's 16 dead positions per block
    // (the xp contract wants x_d[b]; a non-zero constant makes the stuffed
    // plane deliberately WRONG for an xp reader). stuff == 0 = off (the shipped
    // packer's plane: replicated codes, no scale in the dead bytes).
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
            bias.f32()[row] = bias_value(row);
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

    // the five-operand fused form (x_q plane, x_d, w_q, w_d, bias -> out) that
    // the shipped fused body and its reader-only twin share; each is
    // instantiated BY ITS OWN glue id
    std::vector<float> run_bias(uint32_t kernel_id) {
        SimTensor out({n, 1}, tpc_lib_api::DATA_F32, OUT_SLACK_FLOATS * 4);
        std::fill(out.f32(), out.f32() + n, -12345.0f);
        SimHarness h;
        h.in_defs.inputTensorNr = 5;
        h.load_tensor(&h.in_defs.inputTensors[0], xq);
        h.load_tensor(&h.in_defs.inputTensors[1], xd);
        h.load_tensor(&h.in_defs.inputTensors[2], wq);
        h.load_tensor(&h.in_defs.inputTensors[3], wd);
        h.load_tensor(&h.in_defs.inputTensors[4], bias);
        h.in_defs.outputTensorNr = 1;
        h.load_tensor(&h.in_defs.outputTensors[0], out);
        EXPECT_EQ(h.instantiate(kernel_id), tpc_lib_api::GLUE_SUCCESS);
        std::vector<tpc_tests::TensorDesc2> d = { xq.descriptor(), xd.descriptor(),
                                                  wq.descriptor(), wd.descriptor(),
                                                  bias.descriptor(), out.descriptor() };
        h.run(d);
        return std::vector<float>(out.f32(), out.f32() + n);
    }

    std::vector<float> run_xr()     { return run_bias(GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128BIAS_XR); }
    std::vector<float> run_plain()  { return run_bias(GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128BIAS); }

    // the four-operand form (x_q plane, x_d, w_q, w_d -> out) of the registered
    // reader (xr) and of the plane reader (xp)
    std::vector<float> run4(uint32_t kernel_id) {
        SimTensor out({n, 1}, tpc_lib_api::DATA_F32, OUT_SLACK_FLOATS * 4);
        SimHarness h;
        h.in_defs.inputTensorNr = 4;
        h.load_tensor(&h.in_defs.inputTensors[0], xq);
        h.load_tensor(&h.in_defs.inputTensors[1], xd);
        h.load_tensor(&h.in_defs.inputTensors[2], wq);
        h.load_tensor(&h.in_defs.inputTensors[3], wd);
        h.in_defs.outputTensorNr = 1;
        h.load_tensor(&h.in_defs.outputTensors[0], out);
        EXPECT_EQ(h.instantiate(kernel_id), tpc_lib_api::GLUE_SUCCESS);
        std::vector<tpc_tests::TensorDesc2> d = { xq.descriptor(), xd.descriptor(),
                                                  wq.descriptor(), wd.descriptor(),
                                                  out.descriptor() };
        h.run(d);
        return std::vector<float>(out.f32(), out.f32() + n);
    }

    std::vector<float> run_reader4() { return run4(GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128SHUF_XR); }
    std::vector<float> run_xp4()     { return run4(GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128SHUF_XP); }

    // the CPU reference: integer dot per block, fp16 weight scale, f32
    // activation scale, accumulated in double; then the bias (acc first, bias
    // second -- the ADD chain's operand order). with_bias = false is the
    // four-operand readers' reference (no epilogue).
    //
    // tol[row] is the PROVABLE bound on the device's f32 block accumulation,
    // not a hand-picked epsilon: the body adds nb f32 terms (v_f32_mac, one
    // rounding each), so |fl32(sum) - sum| <= (nb - 1) u sum_b |term_b| with
    // u = 2^-24 (Higham, recursive summation; the fused mac only tightens it).
    // At nb = 544 the sibling tests' fixed 1e-5 |want| + 1e-2 would be tighter
    // than this bound on low-|want| rows. 20 % slack covers the bias add.
    std::vector<double> abs_term;   // per row: sum_b |term_b| (filled by reference())
    std::vector<float> reference(bool with_bias) {
        std::vector<float> want(n);
        abs_term.assign(n, 0.0);
        for (uint64_t row = 0; row < n; row++) {
            double acc = 0.0;
            for (uint64_t b = 0; b < nb; b++) {
                int32_t isum = 0;
                for (uint64_t e = 0; e < 32; e++) {
                    isum += qsig_of(row, b * 32 + e) * act_of(b * 32 + e);
                }
                const double term = (double) isum * (double) f16_value(row + b) * (double) xd.f32()[b];
                acc += term;
                abs_term[row] += std::fabs(term);
            }
            const double tot = with_bias ? acc + (double) bias.f32()[row] : acc;
            want[row] = plant_ref() ? (float) (tot * 2.0 + 1.0) : (float) tot;
        }
        return want;
    }

    // the f32-accumulation bound of the last reference() call, as a float tolerance
    std::vector<float> reference_tol() const {
        std::vector<float> tol(n);
        for (uint64_t row = 0; row < n; row++) {
            tol[row] = (float) (1e-2 + 1.2 * (double) (nb > 0 ? nb - 1 : 0) * (ldexp(1.0, -24)) * abs_term[row]);
        }
        return tol;
    }
};

void check_against_reference(Fixture & f, const std::vector<float> & got, const char * who) {
    const std::vector<float> want = f.reference(/*with_bias=*/true);
    const std::vector<float> tol  = f.reference_tol();
    for (uint64_t row = 0; row < f.n; row++) {
        EXPECT_NEAR(got[row], want[row], tol[row])
            << who << " row " << row << " (tolerance = the f32 accumulation bound, "
            << (plant_ref() ? "SIM_PLANT_REF=1: the reference is planted" : "true reference") << ")";
    }
}

// the non-empty-artefact gate: every vector a comparison reads must be the
// fixture's whole output and must not still hold the pre-fill canary
void check_artefact(const Fixture & f, const std::vector<float> & got, const char * who) {
    ASSERT_EQ(got.size(), f.n) << who << ": output vector is not n elements";
    size_t canary = 0;
    for (uint64_t row = 0; row < f.n; row++) {
        canary += (got[row] == -12345.0f) ? 1u : 0u;
    }
    ASSERT_EQ(canary, 0u) << who << ": " << canary << " rows still hold the pre-fill canary (no store)";
}

// one behavioural case: the reader-only fused body against the shipped fused
// body (bitwise), against fl32(xr4 + bias) (bitwise) and against the reference
void check_case(uint64_t k, uint64_t n, float stuff, const char * who) {
    Fixture f(k, n, stuff);
    const std::vector<float> xr    = f.run_xr();
    const std::vector<float> plain = f.run_plain();
    const std::vector<float> xr4   = f.run_reader4();

    check_artefact(f, xr, "bias_xr");
    check_artefact(f, plain, "blk128bias (plain)");
    check_artefact(f, xr4, "blk128shuf_xr (4-operand reader)");
    if (::testing::Test::HasFatalFailure()) {   // static: this is a free function, not a TEST body
        return;
    }

    // 1) bitwise the shipped fused body on the SAME five operands (plane, x_d,
    //    weights, bias): the only difference is how the block scale is fetched
    ASSERT_EQ(memcmp(xr.data(), plain.data(), sizeof(float) * n), 0)
        << who << ": bias_xr and the shipped fused body differ (nb " << f.nb << ", last group "
        << f.nb - 64 * (f.nb / 64) << " blocks)";

    // 2) bitwise fl32(xr4 + bias): the four-operand reader's stored accumulator
    //    plus the f32 bias IS the fused body's register epilogue
    std::vector<float> want(n);
    for (uint64_t row = 0; row < n; row++) {
        want[row] = xr4[row] + f.bias.f32()[row];
    }
    ASSERT_EQ(memcmp(xr.data(), want.data(), sizeof(float) * n), 0)
        << who << ": bias_xr is not fl32(blk128shuf_xr + bias)";

    // 3) the CPU reference (the planted reference under SIM_PLANT_REF=1)
    check_against_reference(f, xr, "bias_xr");
}

}  // namespace

// ---- 1. blob identity ------------------------------------------------------
// Only meaningful if the id resolves to the reader-only ELF and not to the
// shipped fused body or the four-operand reader. copy_elf() copies the
// registered blob verbatim, and `_binary___<k>_o_start/end` is the whole
// `.<k>.o` file (the objcopy -I binary wrap), so these comparisons pin the
// registration. The objcopy symbols are reached through dlsym, NOT a direct
// extern (a direct reference from this executable turns them into size-0 copy
// relocations that interpose on the glue .so's own definitions -- the h100 note
// in gemv_q8_splitk_test.cpp).
TEST(GemvQ4_0Blk128BiasXrGaudi2, BlobIdentity) {
    // the five-input geometry the two fused bodies demand; the reader takes four
    auto glue_blob = [](uint32_t kernel, bool with_bias) {
        const uint64_t     nb = 2, n = 512, n_pad = 512;
        SimTensor xq_t({nb * 1024, 1}, tpc_lib_api::DATA_I8, sim_act_slack_bytes());
        SimTensor xd_t({nb, 1}, tpc_lib_api::DATA_F32);
        SimTensor wq_t({(nb * 32 / 2) * n_pad}, tpc_lib_api::DATA_I8);
        SimTensor wd_t({n_pad, nb}, tpc_lib_api::DATA_F16);
        SimTensor b_t({n}, tpc_lib_api::DATA_F32);
        SimTensor o_t({n, 1}, tpc_lib_api::DATA_F32);
        SimHarness    h;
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
    };
    auto same_blob = [](const std::vector<unsigned char> & a, const std::vector<unsigned char> & b) {
        return a.size() == b.size() && memcmp(a.data(), b.data(), a.size()) == 0;
    };

    const std::vector<unsigned char> mine     = glue_blob(GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128BIAS_XR, true);
    const std::vector<unsigned char> plain    = glue_blob(GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128BIAS, true);
    const std::vector<unsigned char> reader4  = glue_blob(GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128SHUF_XR, false);
    // a refused instantiate leaves elfSize 0: an empty blob would make every
    // "differs from" below vacuous
    ASSERT_FALSE(mine.empty()) << "the bias_xr id returned an empty blob (instantiate refused)";
    ASSERT_FALSE(plain.empty()) << "the blk128bias id returned an empty blob (instantiate refused)";
    ASSERT_FALSE(reader4.empty()) << "the blk128shuf_xr id returned an empty blob (instantiate refused)";

    auto sym = [](const char * n) { return (const unsigned char *) dlsym(RTLD_DEFAULT, n); };
    const unsigned char * start = sym("_binary___gemv_q4_0_blk128bias_xr_gaudi2_o_start");
    const unsigned char * end   = sym("_binary___gemv_q4_0_blk128bias_xr_gaudi2_o_end");
    ASSERT_NE(start, nullptr) << "bias_xr .o symbols not found in the glue .so";
    ASSERT_NE(end, nullptr);
    const size_t len = (size_t) (end - start);
    ASSERT_GT(len, 0u);
    ASSERT_EQ(mine.size(), len) << "the bias_xr id did not resolve to bias_xr's .o";
    EXPECT_EQ(memcmp(mine.data(), start, len), 0);

    EXPECT_FALSE(same_blob(mine, plain)) << "bias_xr and the shipped fused body are the same blob";
    EXPECT_FALSE(same_blob(mine, reader4)) << "bias_xr and the 4-operand reader are the same blob";
}

// ---- 2. the UNSTUFFED plane (the shipped packer's) --------------------------
// k=6144: nb = 192 = 3x64, every group exact, no lane past nb
TEST(GemvQ4_0Blk128BiasXrGaudi2, K6144N512PlainPlane)          { check_case(6144, 512, 0.0f, "k6144/n512 plain"); }
// the production shape: nb = 544 = 8x64 + 32, the last group 32 blocks long
// (32 poisoned lanes past nb)
TEST(GemvQ4_0Blk128BiasXrGaudi2, K17408N512PlainPlane)         { check_case(17408, 512, 0.0f, "k17408/n512 plain"); }
// two 512-row items at k=6144
TEST(GemvQ4_0Blk128BiasXrGaudi2, K6144N1024PlainPlaneTwoItems) { check_case(6144, 1024, 0.0f, "k6144/n1024 plain"); }
// the production k with a row tail: n_pad = 1024 > n = 768
TEST(GemvQ4_0Blk128BiasXrGaudi2, K17408N768PlainPlaneTailItem) { check_case(17408, 768, 0.0f, "k17408/n768 plain"); }

// ---- 3. the STUFFED plane (the xp packer's, the default producer) -----------
// The dead bytes carry a WRONG scale (7.0, not x_d[b]): the reader-only fused
// body still reads x_d and matches the shipped fused body bitwise, while the xp
// body -- which broadcasts the dead bytes -- does not match ITS reference.
TEST(GemvQ4_0Blk128BiasXrGaudi2, K6144N512StuffedPlaneIgnored) {
    check_case(6144, 512, 7.0f, "k6144/n512 stuffed");
    if (HasFatalFailure()) {
        return;
    }
    Fixture f(6144, 512, 7.0f);
    const std::vector<float> xp   = f.run_xp4();
    const std::vector<float> want = f.reference(/*with_bias=*/false);
    // every block's scale in the xp body is 7.0 instead of x_d[b] (all < 2.0),
    // so the xp rows are a different number from the reference rows: require
    // nearly all rows to differ, else this case's plane was not really wrong
    size_t differing = 0;
    for (size_t row = 0; row < xp.size(); row++) {
        differing += (std::fabs(xp[row] - want[row]) > 1e-3f * std::fabs(want[row]) + 1e-2f) ? 1u : 0u;
    }
    EXPECT_GE(differing, xp.size() - xp.size() / 16)
        << "the xp body did not read the stuffed dead bytes -- the discriminating case is vacuous";
}

TEST(GemvQ4_0Blk128BiasXrGaudi2, K17408N512StuffedPlaneIgnored) {
    check_case(17408, 512, 7.0f, "k17408/n512 stuffed");
    if (HasFatalFailure()) {
        return;
    }
    Fixture f(17408, 512, 7.0f);
    const std::vector<float> xp   = f.run_xp4();
    const std::vector<float> want = f.reference(/*with_bias=*/false);
    size_t differing = 0;
    for (size_t row = 0; row < xp.size(); row++) {
        differing += (std::fabs(xp[row] - want[row]) > 1e-3f * std::fabs(want[row]) + 1e-2f) ? 1u : 0u;
    }
    EXPECT_GE(differing, xp.size() - xp.size() / 16)
        << "the xp body did not read the stuffed dead bytes -- the discriminating case is vacuous";
}

// ---- 4. the 1B's residual shapes (h1250) ------------------------------------
// The widened gate (GGML_GAUDI_GEMV_BIAS_BLK128=all) fuses every Q4_0 model's
// residual pairs at n >= 512: the 1B's attn_out is n = 2048 (n_pad = 2048, four
// 512-row items) x k = 2048 (nb = 64 -- one exact 64-block group) and its
// ffn_out is n = 2048 x k = 8192 (nb = 256 -- four exact groups). Each case
// must be BITWISE the shipped fused body on the same operands, equal
// fl32(blk128shuf_xr + bias), and match the CPU reference -- exactly what
// check_case asserts for the 27B's shapes.
//
// Planted reference (the falsifier): SIM_PLANT_REF=1 makes reference() return
// want*2 + 1 for every row, so these cases FAIL when planted and pass with the
// variable unset. That is the proof the comparison is not vacuous -- a case
// that never compared a value would still pass under the plant.
TEST(GemvQ4_0Blk128BiasXrGaudi2, K2048N2048PlainPlaneOneB) { check_case(2048, 2048, 0.0f, "k2048/n2048 plain"); }
TEST(GemvQ4_0Blk128BiasXrGaudi2, K8192N2048PlainPlaneOneB) { check_case(8192, 2048, 0.0f, "k8192/n2048 plain"); }
