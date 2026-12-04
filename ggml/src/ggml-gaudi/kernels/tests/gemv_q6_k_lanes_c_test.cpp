// kernels/tests/gemv_q6_k_lanes_c_test.cpp — h1254 item 1: the sim exactness
// gate for gemv_q6_k_lanes_c_gaudi2, the shipped Q6_K decode body with the
// per-block x_d scalar load replaced by ONE 64-lane f32 tensor read per group
// of 64 blocks (in the group header, outside the block loop) plus
// v_broadcast_element_f32 with the runtime block index (h1237 form C).
//
// The contract: for every block b the broadcast lane is b - 64*g, the block's
// own offset in its group, so xs carries exactly the f32 bits the shipped
// scalar load read. Assertions:
//
//   1. BlobIdentity -- the C glue id resolves to its OWN .o (dlsym on the
//      objcopy symbols) and its bytes differ from the shipped Q6_K blob. A
//      twin that silently carries the shipped blob would make every bitwise
//      case compare the shipped body with itself (the h79/h100 rule).
//   2. Bitwise -- on the shipped plane the C output is BITWISE the shipped
//      body's at k=5120 n=64 (one row block, clipped store), k=5120 n=512
//      (nb=160 = 2 full groups + 32 -> the last group reads 32 poisoned lanes
//      past nb), k=17408 n=64 and k=17408 n=512 (nb=544 = 8 full groups + 32),
//      AND at the production shape k=5120 n=248320 (970 row blocks).
//   3. Reference -- the C output matches a CPU reference, so a body that is
//      wrong in the SAME way as a broken control still fails. SIM_PLANT_REF=1
//      makes the reference want*2+1 for every row (the bite hook): the small
//      cases MUST then FAIL, proving the gate compares values rather than
//      passing because it never looked (a gate that has never failed is not a
//      gate).
//
// x_d slack: the group read covers 64 f32 at x_d + 64*g, so the last partial
// group reads up to 63 floats past nb; the block loop stops at B so those
// lanes are never broadcast. The fixture models 64 floats of slack and POISONS
// it (-777): a body that ever broadcast a past-nb lane would show it whether
// the tensor unit clips or reads the bytes (the h1237 xr fixture).
//
// The production shape (n=248320) uses a deterministic byte-pattern weight
// plane instead of a decoded matrix: the bitwise comparison needs both bodies
// to read the SAME planes, not the planes to be a real Q6_K matrix, and the
// full decoded fill would be ~1.3 G scattered writes and a 5 GB helper. The
// small shapes carry the realistic plane + CPU reference.

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q6_K;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q6_K_C;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;
using ggml::gaudi::simtest::sim_act_slack_bytes;

namespace {

// slack past x_d's nb floats: the device read's own group width
constexpr uint64_t XD_SLACK_FLOATS = 64;
// never a block scale, never a product here
constexpr float XD_SLACK_POISON = -777.0f;

bool plant_ref() {
    const char * p = getenv("SIM_PLANT_REF");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0;
}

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
        default: return 0x3E00; // 1.5
    }
}

// NON-periodic in b and not a function of b % 64 (h1236: a 16-periodic pattern
// masks a group-relative extract)
float xd_value(uint64_t b) {
    return 0.25f + 0.00390625f * (float) ((b * 37 + 11) % 251) + 0.5f * (float) (b / 64);
}

int act_of(uint64_t kk) {
    return (int) (((kk * 7 + 11) % 61) - 30);  // 7-bit signed
}

int code_of(uint64_t row, uint64_t kk) {
    return (int) ((row * 3 + kk * 5) % 64);    // raw 6-bit code 0..63
}

// weight-window byte that the x2 MAC deinterleaves back to accumulator lane
// `loc`: lane L <- 4*(L&63) + 2*((L>>7)&1) + ((L>>6)&1)
uint64_t pos_of_row(uint64_t loc) {
    return 4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1);
}

struct Fixture {
    uint64_t nb, nsb, k, n, n_pad;
    bool     fast;  // deterministic byte pattern, no decoded matrix/reference
    SimTensor xq, xd, wq, wd;

    Fixture(uint64_t k_, uint64_t n_, bool fast_)
        : nb(k_ / 32), nsb(k_ / 16), k(k_), n(n_), n_pad((n_ + 255) / 256 * 256),
          fast(fast_),
          xq({k_, 1}, tpc_lib_api::DATA_I8, sim_act_slack_bytes()),
          xd({nb, 1}, tpc_lib_api::DATA_F32, XD_SLACK_FLOATS * 4),
          wq({k_ * n_pad}, tpc_lib_api::DATA_I8),
          wd({n_pad, nsb}, tpc_lib_api::DATA_F16) {
        for (uint64_t kk = 0; kk < k; kk++) {
            xq.i8()[kk] = (int8_t) act_of(kk);
        }
        for (uint64_t b = 0; b < nb; b++) {
            xd.f32()[b] = xd_value(b);
        }
        for (uint64_t i = 0; i < XD_SLACK_FLOATS; i++) {
            xd.f32()[nb + i] = XD_SLACK_POISON;
        }
        if (fast) {
            // both bodies read these exact bytes; their addressing differs and
            // the output is therefore a real function of the body under test
            const size_t nw = (size_t) k * n_pad;
            for (size_t i = 0; i < nw; i++) {
                wq.i8()[i] = (int8_t) ((i * 37 + 11) & 63);
            }
            const size_t nd = (size_t) n_pad * nsb;
            for (size_t i = 0; i < nd; i++) {
                wd.f16()[i] = f16_bits_for_value((uint32_t) i);
            }
            return;
        }
        for (uint64_t row = 0; row < n_pad; row++) {
            for (uint64_t sb = 0; sb < nsb; sb++) {
                wd.f16()[sb * n_pad + row] = f16_bits_for_value((uint32_t) (row + sb));
            }
            if (row >= n) {
                continue;  // padded rows: the kernel reads them; zero is fine
            }
            const uint64_t blk = row / 256;
            const uint64_t pos = pos_of_row(row % 256);
            for (uint64_t sb = 0; sb < nsb; sb++) {
                for (uint64_t kk = 0; kk < 16; kk++) {
                    wq.i8()[(size_t) (sb * 16 + kk) * n_pad + blk * 256 + pos] =
                        (int8_t) code_of(row, sb * 16 + kk);
                }
            }
        }
    }

    // the 4-operand form both bodies share (x_q, x_d, w_q, w_d -> out)
    std::vector<float> run(uint32_t kernel_id) {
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

    // the CPU reference: the integer dot per 16-element sub-block, that
    // sub-block's fp16 scale and the 32-element activation scale it sits in
    std::vector<float> reference() {
        const bool plant = plant_ref();
        std::vector<float> want(n);
        for (uint64_t row = 0; row < n; row++) {
            double acc = 0.0;
            for (uint64_t sb = 0; sb < nsb; sb++) {
                int32_t isum = 0;
                for (uint64_t kk = 0; kk < 16; kk++) {
                    isum += (code_of(row, sb * 16 + kk) - 32) * act_of(sb * 16 + kk);
                }
                acc += (double) isum * (double) f16_value((uint32_t) (row + sb)) *
                       (double) xd.f32()[sb / 2];
            }
            want[row] = plant ? (float) (acc * 2.0 + 1.0) : (float) acc;
        }
        return want;
    }
};

void check_against_reference(Fixture & f, const std::vector<float> & got) {
    const std::vector<float> want = f.reference();
    // The device accumulates a row's k/16 sub-block terms in f32; the CPU
    // reference sums them in double. At k=17408 (1088 sub-block terms) the two
    // agree to a few 1e-5 relative, which can exceed the shipped test's 1e-2
    // floor on a ~870 value (measured: 0.0254 vs 0.0187 at rows 145/337). The
    // EXACT gate is the bitwise C-vs-shipped assertion above; this check is the
    // independent correctness oracle, and 1e-4 relative still rejects the
    // planted reference (want*2+1) and any lane/scale defect by orders of
    // magnitude.
    for (uint64_t row = 0; row < f.n; row++) {
        EXPECT_NEAR(got[row], want[row], 1e-4 * std::fabs(want[row]) + 1e-2)
            << "row " << row
            << (plant_ref() ? " (SIM_PLANT_REF=1: reference is planted)"
                            : " (true reference)");
    }
}

// Bitwise C == shipped on the same fixture; small shapes also check the CPU
// reference (the planted one under SIM_PLANT_REF=1).
void check_pair(uint64_t k, uint64_t n, bool fast) {
    Fixture f(k, n, fast);
    const std::vector<float> c   = f.run(GGML_GAUDI2_KERNEL_GEMV_Q6_K_C);
    const std::vector<float> ref = f.run(GGML_GAUDI2_KERNEL_GEMV_Q6_K);
    ASSERT_EQ(c.size(), ref.size());
    ASSERT_EQ(memcmp(c.data(), ref.data(), sizeof(float) * n), 0)
        << "C and the shipped body differ (k=" << k << " n=" << n
        << ", nb=" << f.nb << ", last group " << f.nb - 64 * (f.nb / 64) << " blocks)";
    if (!fast) {
        check_against_reference(f, c);
    }
}

// h100 rule: the glue id must carry the C .o, not the shipped blob.
std::vector<unsigned char> glue_blob(uint32_t kernel) {
    SimTensor xq_t({256, 1}, tpc_lib_api::DATA_I8);
    SimTensor xd_t({8, 1}, tpc_lib_api::DATA_F32);
    SimTensor wq_t({256 * 256}, tpc_lib_api::DATA_I8);
    SimTensor wd_t({256, 16}, tpc_lib_api::DATA_F16);
    SimTensor o_t({256, 1}, tpc_lib_api::DATA_F32);

    SimHarness h;
    h.in_defs.inputTensorNr = 4;
    h.load_tensor(&h.in_defs.inputTensors[0], xq_t);
    h.load_tensor(&h.in_defs.inputTensors[1], xd_t);
    h.load_tensor(&h.in_defs.inputTensors[2], wq_t);
    h.load_tensor(&h.in_defs.inputTensors[3], wd_t);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o_t);

    EXPECT_EQ(h.instantiate(kernel), tpc_lib_api::GLUE_SUCCESS);
    const unsigned char * p = (const unsigned char *) h.out_defs.kernel.kernelElf;
    return std::vector<unsigned char>(p, p + h.out_defs.kernel.elfSize);
}

bool same_blob(const std::vector<unsigned char> & a, const std::vector<unsigned char> & b) {
    return a.size() == b.size() && memcmp(a.data(), b.data(), a.size()) == 0;
}

}  // namespace

TEST(GemvQ6_K_LanesCGaudi2, BlobIdentity) {
    const std::vector<unsigned char> c       = glue_blob(GGML_GAUDI2_KERNEL_GEMV_Q6_K_C);
    const std::vector<unsigned char> shipped = glue_blob(GGML_GAUDI2_KERNEL_GEMV_Q6_K);
    ASSERT_FALSE(c.empty());
    ASSERT_FALSE(shipped.empty()) << "the shipped blob came back empty (instantiate refused)";

    auto sym = [](const char * n) { return (const unsigned char *) dlsym(RTLD_DEFAULT, n); };
    const unsigned char * cs = sym("_binary___gemv_q6_k_lanes_c_gaudi2_o_start");
    const unsigned char * ce = sym("_binary___gemv_q6_k_lanes_c_gaudi2_o_end");
    ASSERT_NE(cs, nullptr) << "C .o symbols not found in the glue .so";
    ASSERT_NE(ce, nullptr);
    const size_t clen = (size_t) (ce - cs);
    ASSERT_GT(clen, 0u);
    ASSERT_EQ(c.size(), clen) << "the C id did not resolve to the C .o";
    EXPECT_EQ(memcmp(c.data(), cs, clen), 0);
    EXPECT_FALSE(same_blob(c, shipped))
        << "the C and shipped ids carry the same blob -- the bitwise cases would be vacuous";
}

// one row block; the row store is clipped to the real n (64)
TEST(GemvQ6_K_LanesCGaudi2, K5120N64) { check_pair(5120, 64, /*fast=*/false); }
// nb = 160: 2 full groups + a 32-block group that reads 32 poisoned lanes
TEST(GemvQ6_K_LanesCGaudi2, K5120N512) { check_pair(5120, 512, /*fast=*/false); }
// k=17408 (the residual GEMV's K): nb = 544 = 8 full groups + 32
TEST(GemvQ6_K_LanesCGaudi2, K17408N64) { check_pair(17408, 64, /*fast=*/false); }
TEST(GemvQ6_K_LanesCGaudi2, K17408N512) { check_pair(17408, 512, /*fast=*/false); }
// the production LM-head shape: 970 row blocks, the group read pattern the
// card probe prices (bitwise only; the realistic plane/reference lives above).
// Skipped under SIM_PLANT_REF: it has no reference oracle, and the plant arm
// must stay fast while the reference-bearing cases bite.
TEST(GemvQ6_K_LanesCGaudi2, K5120N248320Prod) {
    if (!plant_ref()) {
        check_pair(5120, 248320, /*fast=*/true);
    }
}
