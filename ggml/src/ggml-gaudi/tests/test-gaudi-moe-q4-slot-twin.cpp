// test-gaudi-moe-q4-slot-twin.cpp — h1458 host twin for
// kernels/moe_q4_0_slot_gemv_kc_gaudi2.c against the shipped dense Q4_0 body
// (kernels/gemv_q4_0_zp_gaudi2.c).
//
// Both real kernel sources are compiled under the h1441 scalar shim with
// -ffp-contract=off. For each of the two MoE decode shapes —
//   gate/up: K=2048, N=512, b_rows=1
//   down   : K=512,  N=2048, b_rows=8
// and each id set {adjacent, spread over 256, duplicate, -1} (plus a defensive
// out-of-range case), the slot kernel runs once over all 8 slots on the
// per-tensor {plane, n_as} arena views, and the shipped dense body runs per
// valid slot on the SAME weight plane slice and activation column. Every
// output float must match bit for bit; a skipped/out-of-range slot must be
// +0.0 in every row.
//
// Host-only: no card, no backend, no ggml.

#include "h1441-host-twin-shim.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#define GAUDI_H1441_HOST_TWIN 1

#define main h1458_moe_q4_0_slot_main
#include "../kernels/moe_q4_0_slot_gemv_kc_gaudi2.c"
#undef main

#define main h1458_gemv_q4_0_zp_main
#include "../kernels/gemv_q4_0_zp_gaudi2.c"
#undef main

#undef GAUDI_H1441_HOST_TWIN

namespace {

constexpr int kNUsed = 8;
constexpr int kNAs   = 256;

uint32_t lcg_next(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

float bits_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

h1441_host_tensor make_tensor(const void * data, const std::vector<int> & dims, const std::vector<int> & strides,
                              int elem_size) {
    h1441_host_tensor t = {};
    t.data              = (float *) const_cast<void *>(data);
    for (size_t i = 0; i < dims.size() && i < 5; i++) {
        t.dims[i] = dims[i];
    }
    for (size_t i = 0; i < strides.size() && i < 5; i++) {
        t.strides[i] = strides[i];
    }
    t.elem_size = elem_size;
    return t;
}

// A finite fp16 bit pattern: varied exponents/fractions, occasional zero and
// negative, never exp == 31 (inf/NaN).
uint16_t make_half(uint32_t & s) {
    uint16_t h = (uint16_t) (lcg_next(s) >> 16);
    h &= 0x7FFFu;
    if (((h >> 10) & 0x1Fu) >= 0x1Eu) {
        h = (uint16_t) ((h & 0x03FFu) | (0x0Fu << 10));
    }
    if ((lcg_next(s) & 0x1Fu) == 0) {
        h = 0;
    } else if ((lcg_next(s) & 0x07u) == 0) {
        h |= 0x8000u;
    }
    return h;
}

float make_scale(uint32_t & s) {
    static const float kScales[] = { 0.001953125f, 0.00390625f, 0.0078125f, 0.015625f, 0.03125f,
                                     0.0625f,      0.007f,       0.013f,      0.01953125f, 0.5f };
    const size_t       n         = sizeof(kScales) / sizeof(kScales[0]);
    const float        v         = kScales[(size_t) (lcg_next(s) % n)];
    return (lcg_next(s) & 0x03u) == 0 ? -v : v;
}

struct shape_case {
    const char * name;
    int          K;
    int          N;
    int          b_rows;
};

struct ids_case {
    const char *             name;
    std::vector<int32_t>     ids;
};

bool is_skip_id(int32_t e) {
    return e < 0 || e >= kNAs;
}

void run_case(const shape_case & sh, const ids_case & ic, uint32_t seed) {
    const int K      = sh.K;
    const int N      = sh.N;
    const int b_rows = sh.b_rows;
    const int nb     = K / 32;
    const int NP     = (N + 255) / 256 * 256;
    ASSERT_EQ(NP, N) << "the fixture shapes are 256-row multiples";
    const size_t wq_plane = (size_t) NP * (size_t) (K / 2);
    const size_t wd_plane = (size_t) NP * (size_t) nb;  // fp16 elements

    std::vector<int8_t>   xq((size_t) K * b_rows);
    std::vector<float>    xd((size_t) nb * b_rows);
    std::vector<uint8_t>  arena_wq((size_t) kNAs * wq_plane, 0);
    std::vector<uint16_t> arena_wd((size_t) kNAs * wd_plane, 0);

    uint32_t s = seed;
    for (int c = 0; c < b_rows; c++) {
        for (int k = 0; k < K; k++) {
            xq[(size_t) c * K + k] = (int8_t) ((int) (lcg_next(s) % 127u) - 63);
        }
        for (int b = 0; b < nb; b++) {
            xd[(size_t) c * nb + b] = make_scale(s);
        }
    }
    // fill only the referenced expert slices; every unreferenced slice stays
    // zero, so an expert-offset error reads a mismatch (or zero) vs dense
    for (int32_t e : ic.ids) {
        if (is_skip_id(e)) {
            continue;
        }
        uint8_t *  wq = arena_wq.data() + (size_t) e * wq_plane;
        uint16_t * wd = arena_wd.data() + (size_t) e * wd_plane;
        for (size_t i = 0; i < wq_plane; i++) {
            wq[i] = (uint8_t) (lcg_next(s) >> 24);
        }
        for (size_t i = 0; i < wd_plane; i++) {
            wd[i] = make_half(s);
        }
    }

    // slot body: one launch over all 8 slots, {plane, n_as} views, ids on
    // their own {n_used} descriptor
    std::vector<float> slot_out((size_t) N * kNUsed, 12345.0f);
    h1441_host_tensor  sxq  = make_tensor(xq.data(), { K, b_rows }, { 1, K }, 1);
    h1441_host_tensor  sxd  = make_tensor(xd.data(), { nb, b_rows }, { 1, nb }, 4);
    h1441_host_tensor  swq  = make_tensor(arena_wq.data(), { (int) wq_plane, kNAs }, { 1, (int) wq_plane }, 1);
    h1441_host_tensor  swd  = make_tensor(arena_wd.data(), { (int) wd_plane, kNAs }, { 1, (int) wd_plane }, 2);
    h1441_host_tensor  sids = make_tensor(ic.ids.data(), { kNUsed }, { 1 }, 4);
    h1441_host_tensor  sdst = make_tensor(slot_out.data(), { N, kNUsed }, { 1, N }, 4);
    {
        int off[5] = { 0, 0, 0, 0, 0 };
        int sz[5]  = { kNUsed * (NP / 256), 1, 0, 0, 0 };
        h1441_host::set_index_space(off, sz);
        h1458_moe_q4_0_slot_main(&sxq, &sxd, &swq, &swd, &sids, &sdst, nullptr, nullptr, nullptr);
    }

    // dense body per slot on the same plane slice and activation column
    int mismatches = 0;
    for (int slot = 0; slot < kNUsed; slot++) {
        const int32_t e = ic.ids[(size_t) slot];
        if (is_skip_id(e)) {
            for (int r = 0; r < N; r++) {
                const float    got  = slot_out[(size_t) slot * N + r];
                const uint32_t bits = f32_bits(got);
                if (bits != 0x00000000u) {
                    if (mismatches < 8) {
                        ADD_FAILURE() << sh.name << " / " << ic.name << " skipped slot " << slot << " row " << r
                                      << ": expected +0.0, got 0x" << std::hex << bits;
                    }
                    mismatches++;
                }
            }
            continue;
        }
        const int col = slot % b_rows;
        std::vector<float> dense_out((size_t) N, -777.0f);
        h1441_host_tensor  dxq = make_tensor(xq.data() + (size_t) col * K, { K, 1 }, { 1, K }, 1);
        h1441_host_tensor  dxd = make_tensor(xd.data() + (size_t) col * nb, { nb, 1 }, { 1, nb }, 4);
        h1441_host_tensor  dwq = make_tensor(arena_wq.data() + (size_t) e * wq_plane, { (int) wq_plane }, { 1 }, 1);
        h1441_host_tensor  dwd =
            make_tensor(arena_wd.data() + (size_t) e * wd_plane, { NP, nb }, { 1, NP }, 2);
        h1441_host_tensor ddst = make_tensor(dense_out.data(), { N, 1 }, { 1, N }, 4);
        {
            int off[5] = { 0, 0, 0, 0, 0 };
            int sz[5]  = { NP / 256, 1, 0, 0, 0 };
            h1441_host::set_index_space(off, sz);
            h1458_gemv_q4_0_zp_main(&dxq, &dxd, &dwq, &dwd, &ddst, nullptr, nullptr, nullptr);
        }
        for (int r = 0; r < N; r++) {
            const uint32_t want = f32_bits(dense_out[(size_t) r]);
            const uint32_t got  = f32_bits(slot_out[(size_t) slot * N + r]);
            if (want != got) {
                if (mismatches < 8) {
                    ADD_FAILURE() << sh.name << " / " << ic.name << " slot " << slot << " (expert " << e
                                  << ", col " << col << ") row " << r << ": dense=0x" << std::hex << want
                                  << " slot=0x" << got;
                }
                mismatches++;
            }
        }
    }
    EXPECT_EQ(mismatches, 0) << sh.name << " / " << ic.name;
}

TEST(GaudiMoeQ4SlotTwin, BitExactAgainstDenseQ4_0Zp) {
    const shape_case shapes[] = {
        { "gate_up_2048x512_br1", 2048, 512, 1 },
        { "down_512x2048_br8", 512, 2048, 8 },
    };
    const ids_case id_cases[] = {
        { "adjacent", { 0, 1, 2, 3, 4, 5, 6, 7 } },
        { "spread_256", { 0, 17, 64, 127, 128, 191, 240, 255 } },
        { "duplicate", { 5, 5, 17, 17, 0, 255, 42, 42 } },
        { "with_-1", { -1, 7, -1, 0, 255, 255, 3, -1 } },
        { "out_of_range", { -2, 256, 0, 255, -1, 256, 17, 17 } },
    };
    uint32_t seed = 0xC0FFEE01u;
    for (const shape_case & sh : shapes) {
        for (const ids_case & ic : id_cases) {
            run_case(sh, ic, seed);
            seed = seed * 1664525u + 1013904223u;
        }
    }
}

}  // namespace
