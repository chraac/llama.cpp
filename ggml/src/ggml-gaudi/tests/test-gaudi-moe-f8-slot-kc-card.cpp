// test-gaudi-moe-f8-slot-kc-card.cpp — h1450 route C (K-contiguous) card cell.
//
// Model-free timing + correctness driver for
// kernels/moe_f8_slot_gemv_kc_gaudi2.c at the MoE decode slice shapes:
//
//   gate/up : K = 2048, N = 512,  b_rows = 1
//   down    : K = 512,  N = 2048, b_rows = 8
//
// 8 experts, 8 distinct routing slots, one token, one launch per run (index
// space dim0 = n_used * N = 4096 / 16384 items, parts_hint 24,
// items_are_streams). The allocation is one launch of the expert plane
// [n_as][N][K] (K contiguous per row), the activation, the scale/row_mult
// tables, the ids and the destination; one warmup pass then timed launches.
//
// Env:
//   KC_SHAPE   gateup | down   (default gateup)
//   KC_RUNS          timed launches  (default 30)
//   KC_WARMUP        warmup launches (default 10)
//   KC_TOL_PERMILLE  relative error tolerance vs the double reference, in
//                    1e-3 units (default 5 = 5e-3)
//
// Prints one summary line:
//   [H1450 KC CELL] shape=.. K=.. N=.. b_rows=.. items=.. parts=.. runs=..
//     median_us=.. min_us=.. max_us=.. compared=.. mismatches_f32ref=..
//     max_rel_f32ref=.. max_rel_double=.. nmse=.. gate=PASS|FAIL
//
// The reference compares the device output against both a double-precision
// exact dot and the host twin's f32 operation order (4x64 accumulator fields,
// (v1+v2)+(v3+v4), XOR-16/32/8/4/2/1 butterfly reduce_add, scale
// ((w_scale * row_mult) * x_scale)). The gate is the tolerance check vs the
// double reference; the bitwise mismatch count vs the f32 order is reported
// (the hardware reduce may round differently from the host model).

#include "gaudi-launch.h"
#include "gaudi-hlthunk-session.h"
#include "gaudi-hlthunk-shim.h"
#include "gaudi-mme-fp8.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <unistd.h>

using namespace ggml::gaudi;
namespace mme_fp8 = ggml::gaudi::mme::fp8;

namespace {

uint32_t lcg_next(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

uint8_t safe_fp8(uint32_t & s) {
    uint8_t c = (uint8_t) (lcg_next(s) >> 24);
    if (((c >> 3) & 0x0Fu) >= 0x0Fu) {
        c &= (uint8_t) ~0x78u;  // subnormal range: identical in OCP E4M3 and fp8_143
    }
    return c;
}

uint32_t env_u32(const char * name, uint32_t dflt) {
    const char * v = getenv(name);
    if (v == nullptr || v[0] == '\0') {
        return dflt;
    }
    return (uint32_t) strtoul(v, nullptr, 0);
}

float reduce_add_order(const float in[64]) {
    float          cur[64];
    float          nxt[64];
    static const int kPair[6] = { 16, 32, 8, 4, 2, 1 };
    for (int l = 0; l < 64; l++) {
        cur[l] = in[l];
    }
    for (int step = 0; step < 6; step++) {
        const int bit = kPair[step];
        for (int l = 0; l < 64; l++) {
            nxt[l] = cur[l] + cur[l ^ bit];
        }
        for (int l = 0; l < 64; l++) {
            cur[l] = nxt[l];
        }
    }
    return cur[0];
}

uint64_t align256(uint64_t v) {
    return (v + 255ull) & ~255ull;
}

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);

    const char * shape = getenv("KC_SHAPE");
    if (shape == nullptr || shape[0] == '\0') {
        shape = "gateup";
    }
    uint32_t N = 0, K = 0, b_rows = 0;
    if (std::strcmp(shape, "gateup") == 0) {
        N = 512;
        K = 2048;
        b_rows = 1;
    } else if (std::strcmp(shape, "down") == 0) {
        N = 2048;
        K = 512;
        b_rows = 8;
    } else {
        std::printf("[H1450 KC CELL] FAIL unknown KC_SHAPE=%s\n", shape);
        return 2;
    }
    const uint32_t runs   = env_u32("KC_RUNS", 30);
    const uint32_t warm   = env_u32("KC_WARMUP", 10);
    const double   tol    = 1e-3 * (double) env_u32("KC_TOL_PERMILLE", 5);

    const uint32_t n_as    = 8;
    const uint32_t n_used  = 8;
    const int      tpc_cnt = 24;

    if (!gaudi_hlthunk_load()) {
        std::printf("[H1450 KC CELL] FAIL no hlthunk library\n");
        return 1;
    }
    if (gaudi_hlthunk_is_stub()) {
        std::printf("[H1450 KC CELL] FAIL card-only cell on the stub\n");
        return 1;
    }
    setenv("GAUDI_SUBMIT", "legacy", 1);
    setenv("GGML_GAUDI_BATCH", "0", 1);

    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    if (l == nullptr) {
        std::printf("[H1450 KC CELL] FAIL no launcher\n");
        return 1;
    }
    const int          fd = l->device_fd();
    hlthunk_session &  sess = gaudi_session_for_fd(fd);
    if (!sess.ok()) {
        std::printf("[H1450 KC CELL] FAIL session\n");
        return 1;
    }

    // ---- host fixture ----------------------------------------------------
    const size_t xq_bytes = (size_t) K * b_rows;
    const size_t wq_bytes = (size_t) n_as * N * K;
    const size_t ws_bytes = (size_t) n_as * N * sizeof(float);
    const size_t rm_bytes = (size_t) n_as * N * sizeof(float);
    const size_t xs_bytes = (size_t) b_rows * sizeof(float);
    const size_t id_bytes = (size_t) n_used * sizeof(int32_t);
    const size_t op_bytes = (size_t) N * n_used * sizeof(float);

    std::vector<uint8_t> xq(xq_bytes);
    std::vector<uint8_t> wq(wq_bytes);
    std::vector<float>   ws(n_as * N), rm(n_as * N), xs(b_rows);
    std::vector<int32_t> ids(n_used);
    std::vector<float>   out((size_t) N * n_used, -777.0f);

    uint32_t seed = 0x4B430145u ^ (uint32_t) (K * 131u + N * 17u);
    for (size_t i = 0; i < xq_bytes; i++) {
        xq[i] = safe_fp8(seed);
    }
    for (size_t i = 0; i < wq_bytes; i++) {
        wq[i] = safe_fp8(seed);
    }
    for (uint32_t e = 0; e < n_as; e++) {
        for (uint32_t r = 0; r < N; r++) {
            const size_t idx = (size_t) e * N + r;
            const float  mag = 0.25f + (float) (idx % 13u) * 0.0625f;
            ws[idx]          = (idx & 1u) ? -mag : mag;
            rm[idx]          = ((r + e) % 3u == 0) ? 2.0f : 1.0f;
        }
    }
    for (uint32_t c = 0; c < b_rows; c++) {
        xs[c] = -0.375f + 0.25f * (float) c;
        if (xs[c] == 0.0f) {
            xs[c] = -0.375f;
        }
    }
    for (uint32_t s = 0; s < n_used; s++) {
        ids[s] = (int32_t) s;  // 8 distinct experts
    }

    const uint64_t base = l->scratch((size_t) 12u << 20);
    if (base == 0) {
        std::printf("[H1450 KC CELL] FAIL scratch\n");
        return 1;
    }
    uint64_t off = base;
    const uint64_t xq_va = off;
    off                  = align256(off + xq_bytes);
    const uint64_t wq_va = off;
    off                  = align256(off + wq_bytes);
    const uint64_t ws_va = off;
    off                  = align256(off + ws_bytes);
    const uint64_t rm_va = off;
    off                  = align256(off + rm_bytes);
    const uint64_t xs_va = off;
    off                  = align256(off + xs_bytes);
    const uint64_t id_va = off;
    off                  = align256(off + id_bytes);
    const uint64_t dst_va = off;

    const bool staged = sess.copy_h2d(xq_va, xq.data(), xq_bytes) &&
                        sess.copy_h2d(wq_va, wq.data(), wq_bytes) &&
                        sess.copy_h2d(ws_va, ws.data(), ws_bytes) &&
                        sess.copy_h2d(rm_va, rm.data(), rm_bytes) &&
                        sess.copy_h2d(xs_va, xs.data(), xs_bytes) &&
                        sess.copy_h2d(id_va, ids.data(), id_bytes) &&
                        sess.copy_h2d(dst_va, out.data(), op_bytes) && l->synchronize() == 0;
    if (!staged) {
        std::printf("[H1450 KC CELL] FAIL staging\n");
        return 1;
    }

    // ---- launch descriptor ----------------------------------------------
    gaudi_launch_desc d = {};
    d.kernel_name       = "ggml_moe_f8_slot_gemv_kc";
    d.index_space[0]    = n_used * N;
    d.index_space[1]    = 1u;
    d.parts_hint        = (uint32_t) tpc_cnt;
    d.n_tok             = 1u;
    d.items_are_streams = true;
    d.n_inputs          = 6;
    d.n_outputs         = 1;
    // x_q {K, b_rows} fp8
    d.tensors[0] = { xq_va, { K, b_rows, 0, 0, 0 }, 1, { 1, K, 0, 0, 0 } };
    // w_q {K, N, n_as} fp8, strides {1, K, N*K}
    d.tensors[1] = { wq_va, { K, N, n_as, 0, 0 }, 1, { 1, K, N * K, 0, 0 } };
    // w_scale {N, n_as} f32, strides {1, N}
    d.tensors[2] = { ws_va, { N, n_as, 0, 0, 0 }, 4, { 1, N, 0, 0, 0 } };
    // row_mult {N, n_as} f32
    d.tensors[3] = { rm_va, { N, n_as, 0, 0, 0 }, 4, { 1, N, 0, 0, 0 } };
    // x_scale {b_rows} f32
    d.tensors[4] = { xs_va, { b_rows, 0, 0, 0, 0 }, 4, { 1, 0, 0, 0, 0 } };
    // ids {n_used} i32
    d.tensors[5] = { id_va, { n_used, 0, 0, 0, 0 }, 4, { 1, 0, 0, 0, 0 } };
    // dst {N, n_used} f32
    d.tensors[6] = { dst_va, { N, n_used, 0, 0, 0 }, 4, { 1, N, 0, 0, 0 } };

    for (uint32_t i = 0; i < warm; i++) {
        if (l->launch(d) != 0) {
            std::printf("[H1450 KC CELL] FAIL warmup launch %u\n", i);
            return 1;
        }
    }

    std::vector<double> us(runs);
    for (uint32_t i = 0; i < runs; i++) {
        const auto t0 = std::chrono::steady_clock::now();
        const int  rc = l->launch(d);
        const auto t1 = std::chrono::steady_clock::now();
        if (rc != 0) {
            std::printf("[H1450 KC CELL] FAIL timed launch %u\n", i);
            return 1;
        }
        us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    std::sort(us.begin(), us.end());
    const double med = us.size() % 2 == 0 ? 0.5 * (us[us.size() / 2 - 1] + us[us.size() / 2])
                                          : us[us.size() / 2];

    if (!sess.copy_d2h(out.data(), dst_va, op_bytes)) {
        std::printf("[H1450 KC CELL] FAIL readback\n");
        return 1;
    }

    // ---- reference -------------------------------------------------------
    std::vector<float> dec(256);
    for (int c = 0; c < 256; c++) {
        dec[(size_t) c] = mme_fp8::decode_fp8_143((uint8_t) c);
    }

    size_t compared = 0, mismatches_f32 = 0, over_tol = 0;
    double max_rel_f32 = 0.0, max_rel_dbl = 0.0, nmse_num = 0.0, nmse_den = 0.0;
    for (uint32_t s = 0; s < n_used; s++) {
        const int      e     = ids[s];
        const uint32_t col   = s % b_rows;
        const uint8_t * xcol = xq.data() + (size_t) col * K;
        for (uint32_t r = 0; r < N; r++) {
            const uint8_t * wrow = wq.data() + ((size_t) e * N + r) * K;
            double          ddot = 0.0;
            float           acc[4][64];
            for (int j = 0; j < 4; j++) {
                for (int i = 0; i < 64; i++) {
                    acc[j][i] = 0.0f;
                }
            }
            for (int k0 = 0; k0 < (int) K; k0 += 256) {
                for (int lane = 0; lane < 256 && k0 + lane < (int) K; lane++) {
                    const float wv = dec[wrow[k0 + lane]];
                    const float xv = dec[xcol[k0 + lane]];
                    ddot += (double) wv * (double) xv;
                    const int j = lane & 3;
                    const int i = lane >> 2;
                    acc[j][i] += wv * xv;
                }
            }
            float q[64];
            for (int i = 0; i < 64; i++) {
                q[i] = (acc[0][i] + acc[1][i]) + (acc[2][i] + acc[3][i]);
            }
            const float red   = reduce_add_order(q);
            const float wsv   = ws[(size_t) e * N + r];
            const float rmv   = rm[(size_t) e * N + r];
            const float xsv   = xs[col];
            const float scl   = (wsv * rmv) * xsv;
            const float wantF = red * scl;
            const double wantD = ddot * ((double) wsv * (double) rmv) * (double) xsv;
            const float  got  = out[(size_t) s * N + r];
            compared++;
            uint32_t gb = 0, wb = 0;
            std::memcpy(&gb, &got, 4);
            std::memcpy(&wb, &wantF, 4);
            if (gb != wb) {
                mismatches_f32++;
            }
            const double relF = std::fabs((double) got - (double) wantF) / std::max(1.0, std::fabs((double) wantF));
            const double relD = std::fabs((double) got - wantD) / std::max(1.0, std::fabs(wantD));
            max_rel_f32        = std::max(max_rel_f32, relF);
            max_rel_dbl        = std::max(max_rel_dbl, relD);
            if (relD > tol) {
                over_tol++;
            }
            const double diff = (double) got - wantD;
            nmse_num += diff * diff;
            nmse_den += wantD * wantD;
        }
    }
    const double nmse = nmse_den > 0.0 ? nmse_num / nmse_den : (nmse_num > 0.0 ? 1e30 : 0.0);
    const bool   ok   = over_tol == 0;

    const uint32_t parts = std::min<uint32_t>((uint32_t) tpc_cnt, d.index_space[0]);
    std::printf("[H1450 KC CELL] shape=%s K=%u N=%u b_rows=%u items=%u parts=%u runs=%u warmup=%u "
                "median_us=%.2f min_us=%.2f max_us=%.2f compared=%zu mismatches_f32ref=%zu "
                "max_rel_f32ref=%.3e max_rel_double=%.3e nmse=%.3e gate=%s\n",
                shape, K, N, b_rows, d.index_space[0], parts, runs, warm, med, us.front(), us.back(),
                compared, mismatches_f32, max_rel_f32, max_rel_dbl, nmse, ok ? "PASS" : "FAIL");

    l.reset();
    return ok ? 0 : 1;
}
