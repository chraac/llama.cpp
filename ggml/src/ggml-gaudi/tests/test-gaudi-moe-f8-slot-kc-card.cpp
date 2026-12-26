// test-gaudi-moe-f8-slot-kc-card.cpp — h1450 route C (K-contiguous) card cell;
// h1455 extended to the wide work-item variant and a spread-id / n_as=256
// matrix.
//
// Model-free timing + correctness driver for
// kernels/moe_f8_slot_gemv_kc_gaudi2.c (baseline: one row per item) and
// kernels/moe_f8_slot_gemv_kc_wide_gaudi2.c (h1455: 4 rows per item, 2 K
// chunks in flight per iteration) at the MoE decode slice shapes:
//
//   gate/up : K = 2048, N = 512,  b_rows = 1
//   down    : K = 512,  N = 2048, b_rows = 8
//
// Matrix: {gateup, down} x {adjacent n_as=8 ids 0..7, spread n_as=256 ids
// 3,37,82,119,156,191,220,251} x {baseline, wide}. One token, one launch per
// run; index space dim0 = n_used * ceil(N / rows_per_item), parts_hint 24,
// items_are_streams. The allocation is one launch of the expert plane
// [n_as][N][K] (K contiguous per row), the activation, the scale/row_mult
// tables, the ids and the destination; one warmup pass then timed launches.
//
// TIMING INTERVAL. GGML_GAUDI_BATCH=0 and GAUDI_SUBMIT=legacy: every launch()
// is a synchronous per-op carrier (submit all 24 partition chunks, wait every
// chunk's CS before returning; pipeline off). Each timed iteration is
// therefore ONE launch with no other launch in flight and no next launch's
// build/staging inside the interval:
//   wall_us    steady_clock around launch()  = build + stage + compute
//   build_us   launcher timing::build bucket  (host CB/program build)
//   stage_us   launcher timing::stage bucket  (program image upload)
//   compute_us launcher timing::compute bucket (submit..wait for THIS launch)
//   submit_us  session submit bucket (24 hlthunk_command_submission calls)
//   wait_us    session wait bucket   (24 hlthunk_wait_for_cs calls; the
//              blocking wait for this launch's completion is in here)
// The timing:: buckets are enabled inside the driver (setenv before the first
// launcher call) and read as per-case deltas around the timed loop, so the
// setup copies and warmup do not enter.
//
// Env (optional; the default matrix runs when none is set):
//   KC_RUNS          timed launches  (default 30)
//   KC_WARMUP        warmup launches (default 10)
//   KC_TOL_PERMILLE  relative error tolerance vs the double reference, in
//                    1e-3 units (default 5 = 5e-3)

#include "gaudi-launch.h"
#include "gaudi-hlthunk-session.h"
#include "gaudi-hlthunk-shim.h"
#include "gaudi-mme-fp8.h"
#include "gaudi-timing.h"
#include "knob_env.h"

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

struct shape_desc {
    const char * name;
    uint32_t     K;
    uint32_t     N;
    uint32_t     b_rows;
};

struct kernel_desc {
    const char * name;
    const char * tag;
    uint32_t     rows_per_item;
};

struct id_layout {
    const char *         name;
    uint32_t             n_as;
    std::vector<int32_t> ids;
};

struct timing_snap {
    double build_us, stage_us, compute_us, submit_us, wait_us;
};

timing_snap snap_timing() {
    const timing & t = timing::get();
    return timing_snap{ t.build.us, t.stage.us, t.compute.us, t.submit.us, t.wait.us };
}

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);

    const uint32_t runs = env_u32("KC_RUNS", 30);
    const uint32_t warm = env_u32("KC_WARMUP", 10);
    const double   tol  = 1e-3 * (double) env_u32("KC_TOL_PERMILLE", 5);

    // The driver turns on the launcher timing buckets and pins the per-op
    // carrier itself so the submit..wait split is available without a
    // compose-forwarded knob. Use env_writer (the only in-process writer the
    // backend's env view sees; a bare setenv is invisible after the snapshot
    // is built, which silently leaves GGML_GAUDI_BATCH default ON).
    env_writer::setenv("GGML_GAUDI_LAUNCH_TIMING", "1", 1);
    env_writer::setenv("GAUDI_SUBMIT", "legacy", 1);
    env_writer::setenv("GGML_GAUDI_BATCH", "0", 1);

    if (!gaudi_hlthunk_load()) {
        std::printf("[H1455 KC CELL] FAIL no hlthunk library\n");
        return 1;
    }
    if (gaudi_hlthunk_is_stub()) {
        std::printf("[H1455 KC CELL] FAIL card-only cell on the stub\n");
        return 1;
    }

    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    if (l == nullptr) {
        std::printf("[H1455 KC CELL] FAIL no launcher\n");
        return 1;
    }
    const int         fd   = l->device_fd();
    hlthunk_session & sess = gaudi_session_for_fd(fd);
    if (!sess.ok()) {
        std::printf("[H1455 KC CELL] FAIL session\n");
        return 1;
    }

    const shape_desc shapes[] = {
        { "gateup", 2048, 512, 1 },
        { "down", 512, 2048, 8 },
    };
    const kernel_desc kernels[] = {
        { "ggml_moe_f8_slot_gemv_kc", "base", 1 },
        { "ggml_moe_f8_slot_gemv_kc_wide", "wide", 4 },
    };
    const id_layout layouts[] = {
        { "adjacent8", 8, { 0, 1, 2, 3, 4, 5, 6, 7 } },
        { "spread256", 256, { 3, 37, 82, 119, 156, 191, 220, 251 } },
    };
    const uint32_t n_used  = 8;
    const int      tpc_cnt = 24;

    std::vector<float> dec(256);
    for (int c = 0; c < 256; c++) {
        dec[(size_t) c] = mme_fp8::decode_fp8_143((uint8_t) c);
    }

    bool any_fail = false;
    for (const shape_desc & sh : shapes) {
        for (const id_layout & lay : layouts) {
            const uint32_t n_as = lay.n_as;
            for (const kernel_desc & kd : kernels) {
                const uint32_t N      = sh.N;
                const uint32_t K      = sh.K;
                const uint32_t b_rows = sh.b_rows;
                const uint32_t ngroups = (N + kd.rows_per_item - 1) / kd.rows_per_item;
                const uint32_t items   = n_used * ngroups;

                // ---- host fixture --------------------------------------
                const size_t xq_bytes = (size_t) K * b_rows;
                const size_t wq_bytes = (size_t) n_as * N * K;
                const size_t ws_bytes = (size_t) n_as * N * sizeof(float);
                const size_t rm_bytes = (size_t) n_as * N * sizeof(float);
                const size_t xs_bytes = (size_t) b_rows * sizeof(float);
                const size_t id_bytes = (size_t) n_used * sizeof(int32_t);
                const size_t op_bytes = (size_t) N * n_used * sizeof(float);

                std::vector<uint8_t> xq(xq_bytes);
                std::vector<uint8_t> wq(wq_bytes);
                std::vector<float>   ws((size_t) n_as * N), rm((size_t) n_as * N), xs(b_rows);
                std::vector<int32_t> ids = lay.ids;
                std::vector<float>   out((size_t) N * n_used, -777.0f);

                uint32_t seed = 0x4B430145u ^ (uint32_t) (K * 131u + N * 17u + n_as * 31u);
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

                // One scratch size for every case so the arena is allocated once.
                const uint64_t need = 288ull << 20;
                const uint64_t base = l->scratch((size_t) need);
                if (base == 0) {
                    std::printf("[H1455 KC CELL] FAIL scratch\n");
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
                    std::printf("[H1455 KC CELL] FAIL staging\n");
                    return 1;
                }

                // ---- launch descriptor ----------------------------------
                gaudi_launch_desc d = {};
                d.kernel_name       = kd.name;
                d.index_space[0]    = items;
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

                bool ok_warm = true;
                for (uint32_t i = 0; i < warm; i++) {
                    if (l->launch(d) != 0) {
                        ok_warm = false;
                        break;
                    }
                }
                if (!ok_warm) {
                    std::printf("[H1455 KC CELL] kernel=%s shape=%s layout=%s rows_per_item=%u items=%u "
                                "status=SKIP (launch refused; ELF missing?)\n",
                                kd.tag, sh.name, lay.name, kd.rows_per_item, items);
                    continue;
                }
                l->synchronize();

                const timing_snap   t0 = snap_timing();
                std::vector<double> us(runs);
                for (uint32_t i = 0; i < runs; i++) {
                    const auto t_begin = std::chrono::steady_clock::now();
                    const int  rc      = l->launch(d);
                    const auto t_end   = std::chrono::steady_clock::now();
                    if (rc != 0) {
                        std::printf("[H1455 KC CELL] FAIL timed launch %u\n", i);
                        return 1;
                    }
                    us[i] = std::chrono::duration<double, std::micro>(t_end - t_begin).count();
                }
                const timing_snap t1 = snap_timing();
                std::sort(us.begin(), us.end());
                const double med = us.size() % 2 == 0 ? 0.5 * (us[us.size() / 2 - 1] + us[us.size() / 2])
                                                      : us[us.size() / 2];
                const double inv        = runs != 0 ? 1.0 / (double) runs : 0.0;
                const double build_us   = (t1.build_us - t0.build_us) * inv;
                const double stage_us   = (t1.stage_us - t0.stage_us) * inv;
                const double compute_us = (t1.compute_us - t0.compute_us) * inv;
                const double submit_us  = (t1.submit_us - t0.submit_us) * inv;
                const double wait_us    = (t1.wait_us - t0.wait_us) * inv;

                if (!sess.copy_d2h(out.data(), dst_va, op_bytes)) {
                    std::printf("[H1455 KC CELL] FAIL readback\n");
                    return 1;
                }

                // ---- reference ------------------------------------------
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
                        const float  red   = reduce_add_order(q);
                        const float  wsv   = ws[(size_t) e * N + r];
                        const float  rmv   = rm[(size_t) e * N + r];
                        const float  xsv   = xs[col];
                        const float  scl   = (wsv * rmv) * xsv;
                        const float  wantF = red * scl;
                        const double wantD = ddot * ((double) wsv * (double) rmv) * (double) xsv;
                        const float  got   = out[(size_t) s * N + r];
                        compared++;
                        uint32_t gb = 0, wb = 0;
                        std::memcpy(&gb, &got, 4);
                        std::memcpy(&wb, &wantF, 4);
                        if (gb != wb) {
                            mismatches_f32++;
                        }
                        const double relF =
                            std::fabs((double) got - (double) wantF) / std::max(1.0, std::fabs((double) wantF));
                        const double relD =
                            std::fabs((double) got - (double) wantD) / std::max(1.0, std::fabs((double) wantD));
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
                if (!ok) {
                    any_fail = true;
                }

                const uint32_t parts = std::min<uint32_t>((uint32_t) tpc_cnt, items);
                // bytes read per launch = 8 used expert slices of N*K fp8 bytes
                const double gb       = (double) n_used * (double) N * (double) K / 1e9;
                const double gb_mib   = (double) n_used * (double) N * (double) K / 1048576.0;
                const double gbs_wall = med > 0.0 ? gb / (med * 1e-6) : 0.0;
                const double gbs_comp = compute_us > 0.0 ? gb / (compute_us * 1e-6) : 0.0;
                std::printf(
                    "[H1455 KC CELL] kernel=%s shape=%s layout=%s n_as=%u K=%u N=%u b_rows=%u "
                    "rows_per_item=%u items=%u parts=%u runs=%u warmup=%u wall_med_us=%.2f wall_min_us=%.2f "
                    "wall_max_us=%.2f build_us=%.2f stage_us=%.2f compute_us=%.2f submit_us=%.2f "
                    "wait_us=%.2f wbytes=%.2fMiB wgbps_wall=%.1f wgbps_compute=%.1f compared=%zu "
                    "mismatches_f32ref=%zu max_rel_f32ref=%.3e max_rel_double=%.3e nmse=%.3e gate=%s\n",
                    kd.tag, sh.name, lay.name, n_as, K, N, b_rows, kd.rows_per_item, items, parts, runs, warm, med,
                    us.front(), us.back(), build_us, stage_us, compute_us, submit_us, wait_us, gb_mib, gbs_wall,
                    gbs_comp, compared, mismatches_f32, max_rel_f32, max_rel_dbl, nmse, ok ? "PASS" : "FAIL");
            }
        }
    }

    l.reset();
    return any_fail ? 1 : 0;
}
