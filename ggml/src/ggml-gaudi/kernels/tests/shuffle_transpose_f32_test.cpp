// kernels/tests/shuffle_transpose_f32_test.cpp — sim golden-value test for
// shuffle_transpose_f32_gaudi2 (h57 item 0, the pre-card gate).
//
// The whole point of this gate is to falsify the 16x16 shuffle design cheaply:
// the f32 SHUFFLE only gathers inside a destination lane's own 16-lane group
// (source = (l & ~15) | (bit5 ? 8 : 0) | (dir & 7), direction byte at BYTE
// offset 4*l — shuf_probe_test.cpp:52-57), so whether a tile transpose is
// expressible at all is decided here, in the free simulator, before a card slot.
//
// Every case compares the device output against a CPU transpose BIT-EXACTLY
// (u32 compare, not float ==) and names the failing source element. The
// destination buffer carries a sentinel around the declared extent so a partial
// tile that stores its padded lanes is caught too.
//
// Cases:
//   * a full 16x16 tile;
//   * a 48x32 matrix (several tiles, non-square);
//   * a 40x24 matrix (partial 8-lane edges on both axes);
//   * the same partial shape with a non-zero base offset in both buffers (the
//     descriptors, not the kernel, carry the base — a hard-coded address
//     assumption would show up here);
//   * 1x1, the degenerate tile.
//
// NOT yet buildable: the glue enum/array/CMake rows are the registration lane's
// append (`GGML_GAUDI2_KERNEL_SHUFFLE_TRANSPOSE_F32`, the last enum entry and the
// per-kernel access-pattern block in glue/entry_points.cpp). This test is
// authored now and wired with that grant.

#include <cstdint>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_SHUFFLE_TRANSPOSE_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

uint32_t f32_bits(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

// rows x cols source, dst[col][row] = src[row][col]. `off` is a source and
// destination base offset in ELEMENTS into a parent buffer (64-element aligned),
// so the descriptors — not the kernel — carry the base address.
void run_case(uint64_t rows, uint64_t cols, uint64_t off) {
    const uint64_t n     = rows * cols;
    const uint64_t total = off + n + 64;  // 64 elements of slack after the view

    const float sentinel = -777.0f;
    std::vector<float> sbuf(off + n + 64, sentinel);
    std::vector<float> dbuf(total, sentinel);

    float * s = sbuf.data() + off;
    float * d = dbuf.data() + off;

    // deterministic, non-trivial source: src[row][col] = i*cols + col
    uint32_t seed = 0x53545241u;  // "STRA"
    for (uint64_t i = 0; i < n; i++) {
        s[i] = 8.0f * simtest::lcg_f32(seed);
    }

    // geometry carriers only: the real storage is the parent buffers above
    SimTensor src_geom({cols, rows}, tpc_lib_api::DATA_F32);  // dim0 = source columns
    SimTensor dst_geom({rows, cols}, tpc_lib_api::DATA_F32);  // dim0 = dest rows

    tpc_tests::TensorDesc2 sd = src_geom.descriptor();
    tpc_tests::TensorDesc2 dd = dst_geom.descriptor();
    sd.baseAddrUnion.baseAddr = (uint64_t) s;
    dd.baseAddrUnion.baseAddr = (uint64_t) d;

    SimHarness h;
    h.in_defs.inputTensorNr = 1;
    h.load_tensor(&h.in_defs.inputTensors[0], src_geom);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], dst_geom);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_SHUFFLE_TRANSPOSE_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { sd, dd };
    h.run(descs);

    // bit-exact vs the CPU transpose, with the source element named
    for (uint64_t c = 0; c < cols; c++) {
        for (uint64_t r = 0; r < rows; r++) {
            ASSERT_EQ(f32_bits(d[c * rows + r]), f32_bits(s[r * cols + c]))
                << "src(row=" << r << ", col=" << c << ") -> dst(row=" << c << ", col=" << r << ")";
        }
    }

    // no store outside the declared destination extent (padded lanes included)
    for (uint64_t i = 0; i < off; i++) {
        ASSERT_EQ(f32_bits(dbuf[i]), f32_bits(sentinel)) << "prefix elem " << i;
    }
    for (uint64_t i = off + n; i < total; i++) {
        ASSERT_EQ(f32_bits(dbuf[i]), f32_bits(sentinel)) << "slack elem " << i;
    }
}

}  // namespace

TEST(ShuffleTransposeF32Gaudi2, Full16x16) { run_case(16, 16, 0); }
TEST(ShuffleTransposeF32Gaudi2, Rect48x32) { run_case(48, 32, 0); }
TEST(ShuffleTransposeF32Gaudi2, Partial40x24) { run_case(40, 24, 0); }
// non-zero base offset in both buffers, on the partial shape
TEST(ShuffleTransposeF32Gaudi2, Offset40x24) { run_case(40, 24, 64); }
TEST(ShuffleTransposeF32Gaudi2, Degenerate1x1) { run_case(1, 1, 0); }
