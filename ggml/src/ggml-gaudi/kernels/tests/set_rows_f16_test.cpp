// kernels/tests/set_rows_f16_test.cpp — sim golden-value test for
// set_rows_f16_gaudi2 (P1b).
//
// dst[:, idx[t]] = f16(src[:, t]); every other cache row must stay untouched.
// The index plane is the dispatcher's shape: an i32 view of the i64 indices
// (element 2t is the low word), so the test writes i64 values and then tells
// the harness about the i32 view.

#include <cmath>
#include <cstring>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_SET_ROWS_F16;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

// f32 -> f16 with round-to-nearest-even: what SW_RHNE must produce, so the
// comparison is bit-exact (a different rounding mode shows up immediately).
uint16_t f32_to_f16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t        expo = (int32_t) ((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t       mant = u & 0x7FFFFFu;
    if (expo <= 0) {
        if (expo < -10) {
            return (uint16_t) sign;
        }
        mant |= 0x800000u;
        const int      shift = 14 - expo;
        uint32_t       m     = mant >> shift;
        const uint32_t rem   = mant & ((1u << shift) - 1u);
        const uint32_t half  = 1u << (shift - 1);
        if (rem > half || (rem == half && (m & 1u))) {
            m++;
        }
        return (uint16_t) (sign | m);
    }
    if (expo >= 31) {
        return (uint16_t) (sign | 0x7C00u);
    }
    uint32_t       m   = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        m++;
        if (m == 0x400u) {
            m    = 0;
            expo++;
            if (expo >= 31) {
                return (uint16_t) (sign | 0x7C00u);
            }
        }
    }
    return (uint16_t) (sign | ((uint32_t) expo << 10) | m);
}

void run_set_rows_case(uint64_t nc, uint64_t nr, uint64_t n_kv) {
    SimTensor src({nc, nr}, tpc_lib_api::DATA_F32);
    SimTensor idx({2 * nr}, tpc_lib_api::DATA_I32);  // i64 indices seen as i32 pairs
    SimTensor dst({nc, n_kv}, tpc_lib_api::DATA_F16);

    uint32_t seed = 0x53455452u;
    for (uint64_t i = 0; i < nc * nr; i++) {
        src.f32()[i] = 4.0f * simtest::lcg_f32(seed);
    }
    // i64 indices: distinct, in [0, n_kv), little-endian so [2t] is the row
    std::vector<int64_t> rows(nr);
    for (uint64_t t = 0; t < nr; t++) {
        rows[t] = (int64_t) ((t * 3 + 1) % n_kv);
        idx.i32()[2 * t]     = (int32_t) rows[t];
        idx.i32()[2 * t + 1] = 0;
    }
    // sentinel cache content: every row 0.25 * row index (also the "untouched"
    // check)
    const uint16_t sentinel = 0x1234;  // arbitrary bit pattern
    for (uint64_t i = 0; i < nc * n_kv; i++) {
        dst.f16()[i] = sentinel;
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], src);
    h.load_tensor(&h.in_defs.inputTensors[1], idx);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], dst);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_SET_ROWS_F16), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { src.descriptor(), idx.descriptor(), dst.descriptor() };
    h.run(descs);

    // written rows: exactly the round-to-nearest-even f16 of the f32 source
    for (uint64_t t = 0; t < nr; t++) {
        for (uint64_t c = 0; c < nc; c++) {
            const uint16_t got = dst.f16()[rows[t] * nc + c];
            const float    want = src.f32()[t * nc + c];
            ASSERT_EQ(got, f32_to_f16(want)) << "row " << rows[t] << " col " << c;
        }
    }

    // every other row still holds the sentinel
    for (uint64_t row = 0; row < n_kv; row++) {
        bool written = false;
        for (uint64_t t = 0; t < nr; t++) {
            written = written || (uint64_t) rows[t] == row;
        }
        if (written) {
            continue;
        }
        for (uint64_t c = 0; c < nc; c++) {
            ASSERT_EQ(dst.f16()[row * nc + c], sentinel) << "clobbered row " << row << " col " << c;
        }
    }
}

}  // namespace

// Llama-3.2-1B K cache: 512-wide rows, one token
TEST(SetRowsF16Gaudi2, Decode) {
    run_set_rows_case(512, 1, 64);
}

// prefill: 32 tokens written into distinct rows
TEST(SetRowsF16Gaudi2, Prefill32) {
    run_set_rows_case(512, 32, 64);
}

// a row width that is not a 64 multiple exercises the predicated tail store
TEST(SetRowsF16Gaudi2, TailWidth) {
    run_set_rows_case(192, 5, 16);
}

// one 64-lane block only
TEST(SetRowsF16Gaudi2, SingleBlock) {
    run_set_rows_case(64, 3, 8);
}
