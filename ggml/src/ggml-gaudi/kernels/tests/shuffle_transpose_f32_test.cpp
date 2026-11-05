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
// h62 item 0 adds the delta tower's TWO-LAUNCH pipeline at the real shapes:
// the transpose materializes the dense {n_tok, conv_dim} buffer that the
// shipped dim-0 CONCAT then reads (the dispatch's exact sequence). conv_dim =
// 2*ssm_d_state*ssm_n_group + ssm_d_inner = 2*128*16 + 6144 = 10240, and
// n_embd = 5120 is the model's second dim-0 size; ssm_d_conv = 4 leaves 3
// state rows. The decode shape has source dim0 = 1 (the degenerate tile
// direction) and must not be dropped.
//
// Registration landed with h57 (`GGML_GAUDI2_KERNEL_SHUFFLE_TRANSPOSE_F32`,
// the glue row in glue/entry_points.cpp and the three CMake lists); the delta
// cases below only consume it. They also instantiate
// `GGML_GAUDI2_KERNEL_CONCAT_F32`, which has been registered since h54.

#include <cstdint>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_CONCAT_F32;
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

// h62 item 0: the delta tower's two-launch pipeline at the real shapes.
//   launch 1  shuffle transpose qkv {conv_dim, n_tok} -> dense {n_tok, conv_dim}
//   launch 2  the shipped dim0 CONCAT: conv_states {conv_dim, 3} ++ dense
//             -> {conv_dim, 3 + n_tok}
// which is exactly the dispatch's sequence. Two SimHarness instances share the
// host vectors (the padded destination carriers). Both destinations carry a
// sentinel past their declared extent so a padded-lane store is caught.
void run_delta_concat_case(uint64_t conv_dim, uint64_t n_tok) {
    const uint64_t nd       = 3 + n_tok;  // ssm_d_conv - 1 state rows + tokens
    const uint64_t n_tr     = conv_dim * n_tok;
    const uint64_t n_out    = nd * conv_dim;
    const float    sentinel = -777.0f;

    // dense sources, owning their storage
    SimTensor qkv({conv_dim, n_tok}, tpc_lib_api::DATA_F32);      // qkv_mixed as produced
    SimTensor states({3, conv_dim}, tpc_lib_api::DATA_F32);       // conv_states

    uint32_t seed = 0x44454C54u;  // "DELT"
    for (uint64_t i = 0; i < n_tr; i++) {
        qkv.f32()[i] = 8.0f * simtest::lcg_f32(seed);
    }
    for (uint64_t i = 0; i < 3 * conv_dim; i++) {
        states.f32()[i] = 8.0f * simtest::lcg_f32(seed);
    }

    // destinations: 64 elements of slack past the declared extent
    std::vector<float> dbuf(n_tr + 64, sentinel);
    std::vector<float> obuf(n_out + 64, sentinel);

    // geometry carriers only: the storage is the padded vectors above
    SimTensor dense_geom({n_tok, conv_dim}, tpc_lib_api::DATA_F32);
    SimTensor out_geom({nd, conv_dim}, tpc_lib_api::DATA_F32);

    // ---- launch 1: transpose into the dense {n_tok, conv_dim} buffer ----
    {
        SimHarness h;
        h.in_defs.inputTensorNr = 1;
        h.load_tensor(&h.in_defs.inputTensors[0], qkv);
        h.in_defs.outputTensorNr = 1;
        h.load_tensor(&h.in_defs.outputTensors[0], dense_geom);
        ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_SHUFFLE_TRANSPOSE_F32), tpc_lib_api::GLUE_SUCCESS);

        tpc_tests::TensorDesc2 sd = qkv.descriptor();
        tpc_tests::TensorDesc2 dd = dense_geom.descriptor();
        dd.baseAddrUnion.baseAddr = (uint64_t) dbuf.data();
        std::vector<tpc_tests::TensorDesc2> descs = { sd, dd };
        h.run(descs);
    }

    // the dense buffer is exactly dense[t][c] = qkv[c][t]
    for (uint64_t c = 0; c < conv_dim; c++) {
        for (uint64_t t = 0; t < n_tok; t++) {
            ASSERT_EQ(f32_bits(dbuf[c * n_tok + t]), f32_bits(qkv.f32()[t * conv_dim + c]))
                << "transpose: qkv(t=" << t << ", c=" << c << ")";
        }
    }
    for (uint64_t i = n_tr; i < n_tr + 64; i++) {
        ASSERT_EQ(f32_bits(dbuf[i]), f32_bits(sentinel)) << "transpose slack elem " << i;
    }

    // ---- launch 2: the shipped dim0 CONCAT reads the dense buffer ----
    {
        SimHarness h;
        h.in_defs.inputTensorNr = 2;
        h.load_tensor(&h.in_defs.inputTensors[0], states);
        h.load_tensor(&h.in_defs.inputTensors[1], dense_geom);
        h.in_defs.outputTensorNr = 1;
        h.load_tensor(&h.in_defs.outputTensors[0], out_geom);
        ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_CONCAT_F32), tpc_lib_api::GLUE_SUCCESS);

        tpc_tests::TensorDesc2 ad = states.descriptor();
        tpc_tests::TensorDesc2 bd = dense_geom.descriptor();
        bd.baseAddrUnion.baseAddr = (uint64_t) dbuf.data();
        tpc_tests::TensorDesc2 od = out_geom.descriptor();
        od.baseAddrUnion.baseAddr = (uint64_t) obuf.data();
        std::vector<tpc_tests::TensorDesc2> descs = { ad, bd, od };
        h.run(descs);
    }

    // CPU conv_input: the 3 state rows, then the transposed tokens, along dim0
    for (uint64_t c = 0; c < conv_dim; c++) {
        for (uint64_t r = 0; r < 3; r++) {
            ASSERT_EQ(f32_bits(obuf[r + c * nd]), f32_bits(states.f32()[r + c * 3]))
                << "concat: state row r=" << r << " c=" << c;
        }
        for (uint64_t t = 0; t < n_tok; t++) {
            ASSERT_EQ(f32_bits(obuf[(3 + t) + c * nd]), f32_bits(qkv.f32()[c + t * conv_dim]))
                << "concat: token t=" << t << " c=" << c;
        }
    }
    for (uint64_t i = n_out; i < n_out + 64; i++) {
        ASSERT_EQ(f32_bits(obuf[i]), f32_bits(sentinel)) << "concat slack elem " << i;
    }
}

}  // namespace

TEST(ShuffleTransposeF32Gaudi2, Full16x16) { run_case(16, 16, 0); }
TEST(ShuffleTransposeF32Gaudi2, Rect48x32) { run_case(48, 32, 0); }
TEST(ShuffleTransposeF32Gaudi2, Partial40x24) { run_case(40, 24, 0); }
// non-zero base offset in both buffers, on the partial shape
TEST(ShuffleTransposeF32Gaudi2, Offset40x24) { run_case(40, 24, 64); }
TEST(ShuffleTransposeF32Gaudi2, Degenerate1x1) { run_case(1, 1, 0); }

// h62 item 0: transpose -> dense -> the shipped CONCAT, at the delta tower's
// shapes. 10240 = 2*128*16 + 6144 (640 x 16), 5120 = n_embd (320 x 16).
TEST(ShuffleTransposeF32Gaudi2, DeltaTowerConcatNTok1) { run_delta_concat_case(10240, 1); }
TEST(ShuffleTransposeF32Gaudi2, DeltaTowerConcatNTok32) { run_delta_concat_case(10240, 32); }
TEST(ShuffleTransposeF32Gaudi2, DeltaTowerConcatHidden1) { run_delta_concat_case(5120, 1); }
TEST(ShuffleTransposeF32Gaudi2, DeltaTowerConcatHidden32) { run_delta_concat_case(5120, 32); }
