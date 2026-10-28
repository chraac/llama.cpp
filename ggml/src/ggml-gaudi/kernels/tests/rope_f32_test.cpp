// kernels/tests/rope_f32_test.cpp — sim golden-value test for rope_f32_gaudi2
// (P1b).
//
// NORMAL rope over adjacent pairs; the reference is ggml's CPU formula
// (ggml/src/ggml-cpu/ops.cpp: rope_yarn with ext_factor == 0, so
// theta = freq_scale * pos * freq_base^(-2p/n_rot) / factors[p] and cos/sin are
// scaled by attn_factor). The tables are built here exactly as the dispatcher
// builds them (pair-duplicated inv_freq plus the odd/even sign planes), so this
// test pins the kernel's shifted-load partner, lane signs and chunking — not
// the host table builder.
//
// Tolerances: the TPC's v_cos_f32/v_sin_f32 is a polynomial with its own range
// reduction, so it does not match libm bit-for-bit; the angle can reach ~500 rad
// in the large-position case, where float range reduction loses ~1e-5.

#include <cmath>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_ROPE_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

struct rope_case {
    uint64_t nd;      // n_rot, a 64 multiple
    uint64_t nh;      // heads
    uint64_t nt;      // tokens
    float    base;    // freq_base
    float    scale;   // freq_scale
    float    af;      // attn_factor
    bool     factors; // per-dim frequency factors (blk.N.rope_freqs.weight)
    int      pos_max;
    double   tol;
};

// f32 descriptor over an explicit base + dims (the kernel walks x from an
// offset base because the first element is preceded by a pad slot).
tpc_tests::TensorDesc2 desc_at(const SimTensor & s, size_t byte_off,
                               std::initializer_list<uint64_t> dims) {
    tpc_tests::TensorDesc2 d = {};
    d.baseAddrUnion.baseAddr = (uint64_t) s.data.data() + byte_off;
    d.paddingValue           = 0;
    uint64_t stride          = 1;
    uint32_t valid           = 0;
    uint32_t rank            = 0;
    uint32_t i               = 0;
    for (uint64_t n : dims) {
        d.dimDescriptors[i].size   = (uint32_t) n;
        d.dimDescriptors[i].stride = (uint32_t) stride;
        stride *= n;
        valid |= (1u << i);
        rank = ++i;
    }
    for (; i < gcapi::MAX_TENSOR_DIM; i++) {
        d.dimDescriptors[i].size   = 1;
        d.dimDescriptors[i].stride = (uint32_t) stride;
    }
    d.configuration = 2u | (valid << 8) | (((rank - 1) & 0x7u) << 16);  // 2 = 4-byte elements
    return d;
}

void run_rope_case(const rope_case & c) {
    // one leading pad element, so x can be described from buffer + 4 bytes: the
    // kernel's chunk-0 `prev` window starts one row back, and for the very first
    // row that would be before the allocation
    SimTensor xb({1 + c.nd * c.nh * c.nt}, tpc_lib_api::DATA_F32);
    float *   x      = xb.f32() + 1;
    const size_t xelems = c.nd * c.nh * c.nt;
    SimTensor o({c.nd, c.nh, c.nt}, tpc_lib_api::DATA_F32);
    SimTensor pos({c.nt}, tpc_lib_api::DATA_I32);
    SimTensor tab({2 * c.nd}, tpc_lib_api::DATA_F32);
    SimTensor af({1}, tpc_lib_api::DATA_F32);
    SimTensor dir({256}, tpc_lib_api::DATA_U8);

    uint32_t seed = 0x524f5045u;
    xb.f32()[0] = 1234.5f;  // pad: read by nobody
    for (size_t i = 0; i < xelems; i++) {
        x[i] = simtest::lcg_f32(seed);
    }
    for (uint64_t t = 0; t < c.nt; t++) {
        pos.i32()[t] = (int32_t) (t * 7 + 3) % c.pos_max;
    }

    std::vector<float> ff(c.nd / 2, 1.0f);
    for (uint64_t p = 0; p < c.nd / 2; p++) {
        ff[p] = c.factors ? 0.9f + 0.2f * (float) p / (float) (c.nd / 2 - 1) : 1.0f;
        const double inv =
            (double) c.scale * std::pow((double) c.base, -2.0 * (double) p / (double) c.nd) / (double) ff[p];
        tab.f32()[2 * p]                = (float) inv;
        tab.f32()[2 * p + 1]            = (float) inv;
        tab.f32()[c.nd + 2 * p]         = -1.0f;  // even lane: x*cos - partner*sin
        tab.f32()[c.nd + 2 * p + 1]     = 1.0f;   // odd lane:  x*cos + partner*sin
    }
    // pair exchange: byte 4*l selects source (l&~15) | (l&8 ? 8 : 0) | ((l&7)^1)
    for (int i = 0; i < 256; i++) {
        const int lane = i >> 2;
        dir.u8()[i] = (uint8_t) (((lane & 8) ? 0x20 : 0x00) | ((lane & 7) ^ 1) | 0x80);
    }
    af.f32()[0] = c.af;

    // reference: y[2p] = x0*c - x1*s, y[2p+1] = x0*s + x1*c
    std::vector<double> ref(xelems);
    for (uint64_t t = 0; t < c.nt; t++) {
        for (uint64_t h = 0; h < c.nh; h++) {
            const size_t row = (t * c.nh + h) * c.nd;
            for (uint64_t p = 0; p < c.nd / 2; p++) {
                const double th = (double) pos.i32()[t] * (double) c.scale *
                                  std::pow((double) c.base, -2.0 * (double) p / (double) c.nd) / (double) ff[p];
                const double cs = std::cos(th) * (double) c.af;
                const double sn = std::sin(th) * (double) c.af;
                const double x0 = x[row + 2 * p + 0];
                const double x1 = x[row + 2 * p + 1];
                ref[row + 2 * p + 0] = x0 * cs - x1 * sn;
                ref[row + 2 * p + 1] = x0 * sn + x1 * cs;
            }
        }
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 5;
    h.load_tensor(&h.in_defs.inputTensors[0], o);   // same geometry as x
    h.load_tensor(&h.in_defs.inputTensors[1], pos);
    h.load_tensor(&h.in_defs.inputTensors[2], tab);
    h.load_tensor(&h.in_defs.inputTensors[3], af);
    h.load_tensor(&h.in_defs.inputTensors[4], dir);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_ROPE_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = {
        desc_at(xb, sizeof(float), {c.nd, c.nh, c.nt}),
        pos.descriptor(),
        tab.descriptor(),
        af.descriptor(),
        dir.descriptor(),
        o.descriptor(),
    };
    h.run(descs);

    for (size_t i = 0; i < xelems; i++) {
        ASSERT_NEAR(o.f32()[i], ref[i], c.tol * std::fabs(ref[i]) + 1e-6) << "elem " << i;
    }
}

}  // namespace

// Llama-3.2-1B shape: n_rot 64 (one 64-lane chunk), 32 q heads
TEST(RopeF32Gaudi2, Head64) {
    run_rope_case({ 64, 8, 3, 500000.0f, 1.0f, 1.0f, false, 64, 2e-5 });
}

// with per-dim frequency factors (the blk.N.rope_freqs.weight path)
TEST(RopeF32Gaudi2, FreqFactors) {
    run_rope_case({ 64, 4, 2, 500000.0f, 1.0f, 1.0f, true, 64, 2e-5 });
}

// attn_factor != 1 scales both cos and sin
TEST(RopeF32Gaudi2, AttnFactor) {
    run_rope_case({ 64, 2, 2, 500000.0f, 1.0f, 1.25f, false, 64, 2e-5 });
}

// n_rot = 128: two 64-lane chunks per row
TEST(RopeF32Gaudi2, TwoChunks) {
    run_rope_case({ 128, 3, 2, 1000000.0f, 1.0f, 1.0f, false, 64, 2e-5 });
}

// large positions exercise the polynomial's range reduction (ctx-length angles)
TEST(RopeF32Gaudi2, LargePositions) {
    run_rope_case({ 64, 4, 4, 500000.0f, 1.0f, 1.0f, false, 512, 3e-4 });
}
