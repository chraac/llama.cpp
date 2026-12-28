// tests/test-gaudi-q8-xp-twin.cpp — h1462 host twin for the Q8_0 packed-
// plane pair (GGML_GAUDI_Q8_XP):
//
//   shipped chain : kernels/quantize_q8_1_gaudi2.c       + kernels/gemv_q8_0_lanes_c_gaudi2.c
//   xp chain      : kernels/tests/quantize_q8_1_packprobe_gaudi2.c
//                     (-DPACK=1 -DXD_IN_PLANE=1, the manifest row's xp producer)
//                   + kernels/gemv_q8_0_lanes_xp_gaudi2.c
//
// All four real kernel sources are compiled under the h1441 scalar shim with
// -ffp-contract=off at three shapes:
//   * K=2048 N=8192 n_tok=1  — the h1413 model-free cell shape (accepted),
//   * K=2080 N=320  n_tok=1  — a K tail (65 blocks, not a multiple of 8) and an
//                              N tail (not a multiple of 256) (accepted),
//   * K=512  N=256  n_tok=2  — a prefilled/batched shape the dispatch
//                              predicate REFUSES (decode-only).
//
// Assertions per case:
//   1. the predicate (gaudi-q8-xp-gate.h) accepts/refuses the shape as stated
//      and the name choice returns the xp pair or the shipped `_c` chain;
//   2. the pack producer's x_q and x_d are BITWISE the shipped quantizer's
//      (same bytes, same f32 scale bits);
//   3. the packed plane obeys its header contract: bytes 0..7 of every 64-B
//      group are the producer's x_q code bytes and bytes 8..11 (f32 element 2
//      of every 16-lane group) carry the block's exact x_d f32 bits;
//   4. the xp GEMV, handed POISONED x_q/x_d (proving it reads the plane only),
//      produces output BITWISE identical to the shipped `_c` GEMV on the
//      shipped quantizer's x_q/x_d.
//
// Host-only: no card, no backend, no ggml.

#include "h1441-host-twin-shim.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include "../gaudi-q8-xp-gate.h"

#define GAUDI_H1441_HOST_TWIN 1

#define main h1462_quantize_q8_1_main
#include "../kernels/quantize_q8_1_gaudi2.c"
#undef main

// The probe source compiles at three instantiations; this lane's producer is
// the manifest row ggml_quantize_q8_1_pack_xp: PACK=1, XD_IN_PLANE=1.
#define PACK 1
#define XD_IN_PLANE 1
#define main h1462_quantize_q8_1_pack_xp_main
#include "../kernels/tests/quantize_q8_1_packprobe_gaudi2.c"
#undef main
#undef PACK
#undef XD_IN_PLANE

#define main h1462_gemv_q8_0_lanes_c_main
#include "../kernels/gemv_q8_0_lanes_c_gaudi2.c"
#undef main

#define main h1462_gemv_q8_0_lanes_xp_main
#include "../kernels/gemv_q8_0_lanes_xp_gaudi2.c"
#undef main

#undef GAUDI_H1441_HOST_TWIN

namespace {

uint32_t lcg_next(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

h1441_host_tensor make_tensor(const void * data, std::vector<int> dims, std::vector<int> strides, int elem_size) {
    h1441_host_tensor t = {};
    t.data              = (float *) const_cast<void *>(data);
    t.elem_size         = elem_size;
    for (size_t i = 0; i < dims.size() && i < 5; i++) {
        t.dims[i] = dims[i];
    }
    for (size_t i = 0; i < strides.size() && i < 5; i++) {
        t.strides[i] = strides[i];
    }
    return t;
}

// fp16 scale patterns: exact small dyadic values, varied by (row, block)
uint16_t scale_half(uint32_t row, uint32_t b) {
    static const uint16_t k[] = { 0x3400 /*0.25*/, 0x3800 /*0.5*/, 0x3A00 /*0.75*/, 0x3C00 /*1.0*/,
                                  0x3E00 /*1.5*/, 0x3000 /*0.125*/ };
    return k[(row * 3 + b * 5) % 6];
}

struct shape_case {
    const char * name;
    int          K;
    int          N;
    int          n_tok;
    bool         xp_expected;
};

void run_case(const shape_case & sh, uint32_t seed) {
    const int      K     = sh.K;
    const int      N     = sh.N;
    const int      n_tok = sh.n_tok;
    const int      nb    = K / 32;
    const int      NP    = (N + 255) / 256 * 256;
    const size_t   wk    = (size_t) K * (size_t) n_tok;

    // 1) predicate + name choice for this shape
    const ggml::gaudi::q8_xp_plan plan = {
        /*knob*/ true,
        /*q8*/ true,
        /*n_tok*/ (uint32_t) n_tok,
        /*k*/ (uint32_t) K,
        /*nb*/ (uint32_t) nb,
        /*moe_slice*/ false,
        /*real_device*/ true,
        /*splitk*/ false,
        /*pair_half*/ false,
        /*seam*/ nullptr,
        /*shared_plane_stuffed*/ true,
    };
    const ggml::gaudi::q8_xp_choice choice = ggml::gaudi::q8_xp_dispatch(plan);
    ASSERT_EQ(sh.xp_expected, ggml::gaudi::q8_xp_eligible(plan)) << sh.name;
    ASSERT_EQ(sh.xp_expected, choice.xp) << sh.name;
    EXPECT_STREQ(sh.xp_expected ? "ggml_gemv_q8_0_lanes_xp" : "ggml_gemv_q8_0_lanes_c", choice.gemv_name);
    EXPECT_STREQ(sh.xp_expected ? "ggml_quantize_q8_1_pack_xp" : "ggml_quantize_q8_1", choice.producer_name);

    // 2) inputs: non-periodic f32 activation (distinct per block), natural-plane
    //    weights (the Q8_0 weight types are read identically by `_c` and `_xp`)
    std::vector<float> x(wk);
    for (size_t i = 0; i < wk; i++) {
        const uint32_t r = lcg_next(seed);
        const float    u = ((float) (r >> 8) / (float) (1u << 24) - 0.5f) * 2.0f;
        const float    mag = (float) (1 + (i % 7)) * (float) (1 + ((i / 32) % 5));
        x[i]               = u * mag;
    }
    // one all-zero block (amax 0 -> scale 0, codes 0) if the shape has room
    if (nb >= 3) {
        for (int c = 0; c < n_tok; c++) {
            for (int i = 32; i < 64; i++) {
                x[(size_t) c * K + i] = 0.0f;
            }
        }
    }
    std::vector<int8_t>   wq((size_t) NP * K);
    std::vector<uint16_t> wd((size_t) NP * nb);
    for (size_t i = 0; i < wq.size(); i++) {
        wq[i] = (int8_t) ((int) (lcg_next(seed) % 121u) - 60);
    }
    for (int row = 0; row < NP; row++) {
        for (int b = 0; b < nb; b++) {
            wd[(size_t) b * NP + row] = scale_half((uint32_t) row, (uint32_t) b);
        }
    }

    // 3) shipped chain: shipped quantizer -> x_q / x_d, then `_c`
    std::vector<int8_t> xq_ship(wk, (int8_t) 0xA5);
    std::vector<float>  xd_ship((size_t) nb * n_tok, -777.0f);
    {
        h1441_host_tensor tx  = make_tensor(x.data(), { K, n_tok }, { 1, K }, 4);
        h1441_host_tensor tq  = make_tensor(xq_ship.data(), { K, n_tok }, { 1, K }, 1);
        h1441_host_tensor td  = make_tensor(xd_ship.data(), { nb, n_tok }, { 1, nb }, 4);
        int off[5] = { 0, 0, 0, 0, 0 };
        int sz[5]  = { (nb + 7) / 8, n_tok, 0, 0, 0 };
        h1441_host::set_index_space(off, sz);
        h1462_quantize_q8_1_main(&tx, &tq, &td, nullptr, nullptr, nullptr);
    }

    // 4) xp producer: same x -> x_q / x_d / packed plane
    std::vector<int8_t> xq_pack(wk, (int8_t) 0xA5);
    std::vector<float>  xd_pack((size_t) nb * n_tok, -777.0f);
    const size_t        plane_bytes = (size_t) nb * 1024 * (size_t) n_tok;
    std::vector<int8_t> plane(plane_bytes, (int8_t) 0x5A);
    {
        h1441_host_tensor tx  = make_tensor(x.data(), { K, n_tok }, { 1, K }, 4);
        h1441_host_tensor tq  = make_tensor(xq_pack.data(), { K, n_tok }, { 1, K }, 1);
        h1441_host_tensor td  = make_tensor(xd_pack.data(), { nb, n_tok }, { 1, nb }, 4);
        h1441_host_tensor tp  = make_tensor(plane.data(), { nb * 1024, n_tok }, { 1, nb * 1024 }, 1);
        int off[5] = { 0, 0, 0, 0, 0 };
        int sz[5]  = { (nb + 7) / 8, n_tok, 0, 0, 0 };
        h1441_host::set_index_space(off, sz);
        h1462_quantize_q8_1_pack_xp_main(&tx, &tq, &td, &tp, nullptr, nullptr, nullptr);
    }

    // 2) x_q / x_d bitwise equal
    ASSERT_EQ(0, std::memcmp(xq_ship.data(), xq_pack.data(), wk)) << sh.name << ": x_q differs";
    ASSERT_EQ(0, std::memcmp(xd_ship.data(), xd_pack.data(), (size_t) nb * n_tok * sizeof(float)))
        << sh.name << ": x_d differs";

    // 3) plane contract: code bytes == x_q, scale positions == x_d bits
    size_t bad_codes = 0, bad_scales = 0;
    for (int c = 0; c < n_tok; c++) {
        for (int b = 0; b < nb; b++) {
            const uint32_t scale_bits = f32_bits(xd_pack[(size_t) c * nb + b]);
            for (int j = 0; j < 4; j++) {
                for (int l = 0; l < 256; l++) {
                    const size_t off = ((size_t) c * nb + b) * 1024 + (size_t) j * 256 + (size_t) l;
                    if ((l & 63) == 8) {
                        uint32_t got = 0;
                        std::memcpy(&got, &plane[off], 4);
                        if (got != scale_bits) {
                            bad_scales++;
                        }
                    } else if ((l & 63) < 8) {
                        const int8_t want = xq_pack[(size_t) c * K + b * 32 + 8 * j + (l & 7)];
                        if (plane[off] != want) {
                            bad_codes++;
                        }
                    }
                }
            }
        }
    }
    EXPECT_EQ(0u, bad_scales) << sh.name << ": plane scale bytes differ from x_d";
    EXPECT_EQ(0u, bad_codes) << sh.name << ": plane code bytes differ from x_q";

    // 5) shipped `_c` GEMV on the shipped quantizer's x_q / x_d
    std::vector<float> out_ship((size_t) N * n_tok, -777.0f);
    {
        h1441_host_tensor tq  = make_tensor(xq_ship.data(), { K, n_tok }, { 1, K }, 1);
        h1441_host_tensor td  = make_tensor(xd_ship.data(), { nb, n_tok }, { 1, nb }, 4);
        h1441_host_tensor twq = make_tensor(wq.data(), { NP * K }, { 1 }, 1);
        h1441_host_tensor twd = make_tensor(wd.data(), { NP, nb }, { 1, NP }, 2);
        h1441_host_tensor to  = make_tensor(out_ship.data(), { N, n_tok }, { 1, N }, 4);
        int off[5] = { 0, 0, 0, 0, 0 };
        int sz[5]  = { NP / 256, n_tok, 0, 0, 0 };
        h1441_host::set_index_space(off, sz);
        h1462_gemv_q8_0_lanes_c_main(&tq, &td, &twq, &twd, &to, nullptr, nullptr, nullptr);
    }

    // 6) xp GEMV: POISONED x_q / x_d force the reader to use the plane only
    std::vector<int8_t>    xq_poison(wk, (int8_t) 100);
    std::vector<float>     xd_poison((size_t) nb * n_tok, -777.0f);
    std::vector<float>     out_xp((size_t) N * n_tok, -777.0f);
    {
        h1441_host_tensor tq  = make_tensor(xq_poison.data(), { K, n_tok }, { 1, K }, 1);
        h1441_host_tensor td  = make_tensor(xd_poison.data(), { nb, n_tok }, { 1, nb }, 4);
        h1441_host_tensor tp  = make_tensor(plane.data(), { nb * 1024, n_tok }, { 1, nb * 1024 }, 1);
        h1441_host_tensor twq = make_tensor(wq.data(), { NP * K }, { 1 }, 1);
        h1441_host_tensor twd = make_tensor(wd.data(), { NP, nb }, { 1, NP }, 2);
        h1441_host_tensor to  = make_tensor(out_xp.data(), { N, n_tok }, { 1, N }, 4);
        int off[5] = { 0, 0, 0, 0, 0 };
        int sz[5]  = { NP / 256, n_tok, 0, 0, 0 };
        h1441_host::set_index_space(off, sz);
        h1462_gemv_q8_0_lanes_xp_main(&tq, &td, &tp, &twq, &twd, &to, nullptr, nullptr, nullptr);
    }

    // 4) bitwise output equality (all columns, all rows)
    const size_t out_n = (size_t) N * n_tok;
    size_t       mism  = 0;
    for (size_t i = 0; i < out_n; i++) {
        if (std::memcmp(&out_ship[i], &out_xp[i], sizeof(float)) != 0) {
            if (mism < 8) {
                ADD_FAILURE() << sh.name << ": output " << i << " _c=0x" << std::hex << f32_bits(out_ship[i])
                              << " xp=0x" << f32_bits(out_xp[i]);
            }
            mism++;
        }
    }
    EXPECT_EQ(0u, mism) << sh.name;
    // non-vacuity: the store actually wrote the output
    size_t nonzero = 0;
    for (size_t i = 0; i < out_n; i++) {
        if (out_ship[i] != 0.0f) {
            nonzero++;
        }
    }
    EXPECT_GT(nonzero, out_n / 2) << sh.name << ": output looks unwritten";
}

}  // namespace

TEST(GaudiQ8XpTwin, ChainBitExact_2048x8192_decode) {
    run_case({ "decode_2048x8192", 2048, 8192, 1, true }, 0x58505831u);
}

TEST(GaudiQ8XpTwin, ChainBitExact_2080x320_tails_decode) {
    run_case({ "decode_tails_2080x320", 2080, 320, 1, true }, 0x7A11C0DEu);
}

TEST(GaudiQ8XpTwin, ChainBitExact_512x256_refused_prefill) {
    run_case({ "refused_prefill_512x256_n2", 512, 256, 2, false }, 0xB0BAF00Du);
}

// Bite check: the comparator is not vacuous. On a small accepted decode shape,
// corrupting ONE code byte (bytes 0..7 of a 64-B group) or ONE scale byte
// (f32 element 2, byte offset 8) in the packed plane must change the xp GEMV
// output away from the shipped `_c` output. The shipped chain never reads the
// plane, so the reference stays fixed.
TEST(GaudiQ8XpTwin, PlantedPlaneFaultIsDetected) {
    const int      K = 256, N = 256, n_tok = 1;
    const int      nb = K / 32;
    const int      NP = N;
    const size_t   wk = (size_t) K;
    uint32_t       seed = 0x1234567u;

    std::vector<float> x(wk);
    for (size_t i = 0; i < wk; i++) {
        const uint32_t r = lcg_next(seed);
        x[i] = ((float) (r >> 8) / (float) (1u << 24) - 0.5f) * (float) (1 + (i / 32));
    }
    std::vector<int8_t>   wq((size_t) NP * K);
    std::vector<uint16_t> wd((size_t) NP * nb);
    for (size_t i = 0; i < wq.size(); i++) {
        wq[i] = (int8_t) ((int) (lcg_next(seed) % 121u) - 60);
    }
    for (int row = 0; row < NP; row++) {
        for (int b = 0; b < nb; b++) {
            wd[(size_t) b * NP + row] = scale_half((uint32_t) row, (uint32_t) b);
        }
    }

    std::vector<int8_t> xq_ship(wk, (int8_t) 0xA5), xq_pack(wk, (int8_t) 0xA5);
    std::vector<float>  xd_ship(nb, -777.0f), xd_pack(nb, -777.0f);
    std::vector<int8_t> plane((size_t) nb * 1024, (int8_t) 0x5A);
    {
        h1441_host_tensor tx = make_tensor(x.data(), { K, n_tok }, { 1, K }, 4);
        h1441_host_tensor tq = make_tensor(xq_ship.data(), { K, n_tok }, { 1, K }, 1);
        h1441_host_tensor td = make_tensor(xd_ship.data(), { nb, n_tok }, { 1, nb }, 4);
        int off[5] = { 0, 0, 0, 0, 0 };
        int sz[5]  = { (nb + 7) / 8, n_tok, 0, 0, 0 };
        h1441_host::set_index_space(off, sz);
        h1462_quantize_q8_1_main(&tx, &tq, &td, nullptr, nullptr, nullptr);
    }
    {
        h1441_host_tensor tx = make_tensor(x.data(), { K, n_tok }, { 1, K }, 4);
        h1441_host_tensor tq = make_tensor(xq_pack.data(), { K, n_tok }, { 1, K }, 1);
        h1441_host_tensor td = make_tensor(xd_pack.data(), { nb, n_tok }, { 1, nb }, 4);
        h1441_host_tensor tp = make_tensor(plane.data(), { nb * 1024, n_tok }, { 1, nb * 1024 }, 1);
        int off[5] = { 0, 0, 0, 0, 0 };
        int sz[5]  = { (nb + 7) / 8, n_tok, 0, 0, 0 };
        h1441_host::set_index_space(off, sz);
        h1462_quantize_q8_1_pack_xp_main(&tx, &tq, &td, &tp, nullptr, nullptr, nullptr);
    }

    std::vector<float> out_ship(N, -777.0f);
    {
        h1441_host_tensor tq  = make_tensor(xq_ship.data(), { K, n_tok }, { 1, K }, 1);
        h1441_host_tensor td  = make_tensor(xd_ship.data(), { nb, n_tok }, { 1, nb }, 4);
        h1441_host_tensor twq = make_tensor(wq.data(), { NP * K }, { 1 }, 1);
        h1441_host_tensor twd = make_tensor(wd.data(), { NP, nb }, { 1, NP }, 2);
        h1441_host_tensor to  = make_tensor(out_ship.data(), { N, n_tok }, { 1, N }, 4);
        int off[5] = { 0, 0, 0, 0, 0 };
        int sz[5]  = { NP / 256, n_tok, 0, 0, 0 };
        h1441_host::set_index_space(off, sz);
        h1462_gemv_q8_0_lanes_c_main(&tq, &td, &twq, &twd, &to, nullptr, nullptr, nullptr);
    }
    auto run_xp = [&](std::vector<int8_t> pl) {
        std::vector<float> out(N, -777.0f);
        std::vector<int8_t> pq(wk, (int8_t) 100);
        std::vector<float>  pd(nb, -777.0f);
        h1441_host_tensor tq  = make_tensor(pq.data(), { K, n_tok }, { 1, K }, 1);
        h1441_host_tensor td  = make_tensor(pd.data(), { nb, n_tok }, { 1, nb }, 4);
        h1441_host_tensor tp  = make_tensor(pl.data(), { nb * 1024, n_tok }, { 1, nb * 1024 }, 1);
        h1441_host_tensor twq = make_tensor(wq.data(), { NP * K }, { 1 }, 1);
        h1441_host_tensor twd = make_tensor(wd.data(), { NP, nb }, { 1, NP }, 2);
        h1441_host_tensor to  = make_tensor(out.data(), { N, n_tok }, { 1, N }, 4);
        int off[5] = { 0, 0, 0, 0, 0 };
        int sz[5]  = { NP / 256, n_tok, 0, 0, 0 };
        h1441_host::set_index_space(off, sz);
        h1462_gemv_q8_0_lanes_xp_main(&tq, &td, &tp, &twq, &twd, &to, nullptr, nullptr, nullptr);
        return out;
    };
    EXPECT_EQ(0, std::memcmp(out_ship.data(), run_xp(plane).data(), N * sizeof(float)))
        << "clean plane must be bit-identical";

    auto differs = [&](const std::vector<float> & v) {
        return std::memcmp(out_ship.data(), v.data(), N * sizeof(float)) != 0;
    };
    // one code byte (block 1, vector 0, byte 0) perturbed
    {
        std::vector<int8_t> pl = plane;
        pl[(size_t) 1 * 1024 + 0] = (int8_t) (pl[(size_t) 1 * 1024 + 0] ^ 0x01);
        EXPECT_TRUE(differs(run_xp(pl))) << "a changed plane code byte did not move the xp output";
    }
    // one scale byte (block 1, vector 3, group 0, byte 8 = f32 low byte): the
    // xp reader broadcasts the block scale from the LAST vector it loaded
    // (gemv_q8_0_lanes_xp_gaudi2.c header; `xlast`), i.e. vector j = 3.
    {
        std::vector<int8_t> pl = plane;
        const size_t        off = (size_t) 1 * 1024 + 3 * 256 + 8;
        pl[off] = (int8_t) (pl[off] ^ 0x01);
        EXPECT_TRUE(differs(run_xp(pl))) << "a changed plane scale byte did not move the xp output";
    }
}
