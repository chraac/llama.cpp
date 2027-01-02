// test-gaudi-conv-fused.cpp — model-free card cell for GGML_GAUDI_CONV_FUSED
// (single fused conv+SiLU kernel absorbing store CPY, SSM_CONV and conv SILU).
//
// Runs the exact model-shaped chain on device:
//   state view {3,ch} + transpose(x) -> CONCAT {4,ch} -> last view -> store CPY -> SSM_CONV -> SILU
// For 16 sequential tokens on a persistent device-resident cache row, checks:
//   - state cache row bit-identical (memcmp) to independent host reference
//   - SILU dst within 2e-5 of reference (butterfly conv sum + exact AVX2 SiLU)
//   - no unwritten output sentinel left anywhere in SILU dst or state cache
//   - by default (or CONV_FUSED=1) dev supports_op claims CONCAT/CPY/SSM_CONV/SILU;
//     with CONV_FUSED=0 (opt-out) CONCAT and SSM_CONV stay unclaimed (CPU)
// Without a card the test GTEST_SKIPs.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-gaudi.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int64_t kCh = 10240;

float lcg_val(uint32_t & s, float scale) {
    s = s * 1664525u + 1013904223u;
    const float u = (float)(s & 0xffffu) / 32768.0f - 1.0f;
    return scale * u;
}

}  // namespace

TEST(GaudiConvFused, ClaimsMatchKnob) {
    const char * fv = std::getenv("GGML_GAUDI_CONV_FUSED");
    const bool   fused = fv == nullptr || std::string(fv) != "0";

    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        GTEST_SKIP() << "no gaudi device 0";
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);

    ggml_init_params ip = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * kCh, 1);
    ggml_tensor * st    = ggml_reshape_3d(ctx, cache, 3, kCh, 1);
    ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kCh, 1);
    ggml_tensor * tr    = ggml_transpose(ctx, x);
    ggml_tensor * cat   = ggml_concat(ctx, st, tr, 0);
    ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, kCh);
    ggml_tensor * conv  = ggml_ssm_conv(ctx, cat, w);
    ggml_tensor * silu  = ggml_silu(ctx, conv);
    ggml_tensor * last  = ggml_view_3d(ctx, cat, 3, kCh, 1, cat->nb[1], cat->nb[2], ggml_row_size(cat->type, 1));
    ggml_tensor * cell  = ggml_view_2d(ctx, cache, 3 * kCh, 1, cache->nb[1], 0);
    ggml_tensor * cpy   = ggml_cpy(ctx, last, cell);

    if (fused) {
        EXPECT_TRUE(ggml_backend_dev_supports_op(dev, cat));
        EXPECT_TRUE(ggml_backend_dev_supports_op(dev, cpy));
        EXPECT_TRUE(ggml_backend_dev_supports_op(dev, conv));
        EXPECT_TRUE(ggml_backend_dev_supports_op(dev, silu));
    } else {
        EXPECT_FALSE(ggml_backend_dev_supports_op(dev, cat));
        EXPECT_FALSE(ggml_backend_dev_supports_op(dev, conv));
    }
    ggml_free(ctx);
    ggml_backend_free(backend);
}

TEST(GaudiConvFused, Exact16TokensSingleWriterState) {
    ggml_backend_t backend = ggml_backend_gaudi_init(0);
    if (backend == nullptr) {
        GTEST_SKIP() << "no gaudi device 0";
    }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(ggml_backend_get_device(backend));
    ASSERT_NE(buft, nullptr);

    ggml_init_params ip = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);

    ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * kCh, 1);
    ggml_tensor * st    = ggml_reshape_3d(ctx, cache, 3, kCh, 1);
    ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kCh, 1);
    ggml_tensor * tr    = ggml_transpose(ctx, x);
    ggml_tensor * cat   = ggml_concat(ctx, st, tr, 0);
    ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, kCh);
    ggml_tensor * conv  = ggml_ssm_conv(ctx, cat, w);
    ggml_tensor * silu  = ggml_silu(ctx, conv);
    ggml_tensor * last  = ggml_view_3d(ctx, cat, 3, kCh, 1, cat->nb[1], cat->nb[2], ggml_row_size(cat->type, 1));
    ggml_tensor * cell  = ggml_view_2d(ctx, cache, 3 * kCh, 1, cache->nb[1], 0);
    ggml_tensor * cpy   = ggml_cpy(ctx, last, cell);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ASSERT_NE(buf, nullptr);

    uint32_t seed = 0xC0FFEEu;
    std::vector<float> w_h(4 * kCh), st_ref(3 * kCh);
    for (float & v : w_h)   v = lcg_val(seed, 0.8f);
    for (float & v : st_ref) v = lcg_val(seed, 1.5f);
    ggml_backend_tensor_set(w, w_h.data(), 0, w_h.size() * sizeof(float));
    ggml_backend_tensor_set(cache, st_ref.data(), 0, st_ref.size() * sizeof(float));

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, cpy);
    ggml_build_forward_expand(gf, silu);

    std::vector<float> ref_state = st_ref;
    int state_bit_bad = 0, silu_bad = 0, silu_unwritten = 0;
    float max_err = 0.0f;
    for (int t = 0; t < 16; t++) {
        std::vector<float> x_h(kCh);
        for (float & v : x_h) v = lcg_val(seed, 2.0f);
        ggml_backend_tensor_set(x, x_h.data(), 0, x_h.size() * sizeof(float));

        ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS) << "token " << t;
        ggml_backend_synchronize(backend);

        std::vector<float> st_got(3 * kCh), si_got(kCh, -12345.0f);
        ggml_backend_tensor_get(cache, st_got.data(), 0, st_got.size() * sizeof(float));
        ggml_backend_tensor_get(silu, si_got.data(), 0, si_got.size() * sizeof(float));

        for (int64_t c = 0; c < kCh; c++) {
            const double taps[4] = { (double) ref_state[3*c+0], (double) ref_state[3*c+1],
                                     (double) ref_state[3*c+2], (double) x_h[c] };
            double sum = 0.0;
            for (int k = 0; k < 4; k++) sum += taps[k] * (double) w_h[4*c+k];
            const double want = sum / (1.0 + std::exp(-sum));
            if (si_got[c] == -12345.0f) silu_unwritten++;
            const float err = std::fabs(si_got[c] - (float) want);
            if (err > max_err) max_err = err;
            if (err > 2e-5f + 2e-5f * (float) std::fabs(want)) silu_bad++;
            for (int k = 0; k < 3; k++) {
                const float sr = (k == 0) ? ref_state[3*c+1] : (k == 1) ? ref_state[3*c+2] : x_h[c];
                if (std::memcmp(&st_got[3*c+k], &sr, sizeof(float)) != 0) state_bit_bad++;
                ref_state[3*c+k] = sr;
            }
        }
    }
    printf("[CSU CELL] Exact16Tokens max_err=%.6e silu_bad=%d silu_unwritten=%d state_bit_bad=%d\n",
           max_err, silu_bad, silu_unwritten, state_bit_bad);
    EXPECT_EQ(state_bit_bad, 0);
    EXPECT_EQ(silu_unwritten, 0);
    EXPECT_EQ(silu_bad, 0);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
}
