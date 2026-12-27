// test-gaudi-moe-q8-slot-card.cpp — h1458 model-free card cell for the Q8_0
// device-routed MoE slot body (kernels/moe_q8_0_slot_gemv_kc_gaudi2.c) against
// the shipped dense Q8_0 body (kernels/gemv_q8_0_lanes_c_gaudi2.c) on the
// SAME packed natural-plane arena and activations.
//
// Shapes (one token):
//   gate/up : K = 2048, N = 512,  b_rows = 1
//   down    : K = 512,  N = 2048, b_rows = 8
// Id layouts (all n_as = 256, n_used = 8):
//   adjacent     { 0, 1, 2, 3, 4, 5, 6, 7 }
//   spread       { 0, 17, 64, 127, 128, 191, 240, 255 }
//   duplicate    { 5, 5, 17, 17, 0, 255, 42, 42 }
//   with_-1      { -1, 7, -1, 0, 255, 255, 3, -1 }
//   out_of_range { 256, -2, 0, 255, -1, 300, 17, 17 }
//
// The weights are staged in the contiguous per-tensor natural-plane arena
// ({wq_plane_bytes, n_as} / {wd_plane_elems, n_as} via gaudi-moe-slot-quant.h),
// with the same 256-row-block x2-MAC row interleave the host repack produces
// (q8_0_repack_host: one int8 per weight, w_d fp16 per 32-block). One slot
// launch computes all 8 slots; the shipped dense body is launched per valid
// slot on the same plane slice (expert e) and activation column
// (slot % b_rows). Every output f32 must be bit-identical; skipped (-1) and
// defensive out-of-range slots must be +0.0 in every row.
//
// Prints one header line naming the kernels the session's kernel loader
// actually resolved (name, loaded, bytes), then one row per (shape, layout)
// with slot and dense items/partitions, the slot and dense wall-time bracket
// (median/min/max over the timed launches), the compared/mismatch counts and
// bit-exact verdict.
//
// Knobs are set through env_writer (the only in-process writer the backend's
// env snapshot sees): GGML_GAUDI_LAUNCH_TIMING, GAUDI_SUBMIT, GGML_GAUDI_BATCH
// and GGML_GAUDI_MOE_SLOT_QUANT_Q8 (never the Q4_0 knob). Without a card the
// cell prints SKIP and exits 0 so a host run starts and skips cleanly.
//
// Env (optional): Q8SLOT_RUNS (default 30), Q8SLOT_WARMUP (default 10).

#include "gaudi-kernel-loader.h"
#include "gaudi-launch.h"
#include "gaudi-hlthunk-session.h"
#include "gaudi-hlthunk-shim.h"
#include "gaudi-moe-slot-quant.h"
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

namespace {

constexpr uint32_t kNU   = 8;
constexpr uint32_t kNAs  = 256;
constexpr uint32_t kTpc  = 24;

constexpr const char * kSlotKernel  = "ggml_moe_q8_0_slot_gemv_kc";
constexpr const char * kDenseKernel = "ggml_gemv_q8_0_lanes_c";

uint32_t lcg_next(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

uint32_t env_u32(const char * name, uint32_t dflt) {
    const char * v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') {
        return dflt;
    }
    return (uint32_t) std::strtoul(v, nullptr, 0);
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

struct id_layout {
    const char *         name;
    std::vector<int32_t> ids;
};

struct timing_snap {
    double build_us, stage_us, compute_us, submit_us, wait_us;
};

timing_snap snap_timing() {
    const timing & t = timing::get();
    return timing_snap{ t.build.us, t.stage.us, t.compute.us, t.submit.us, t.wait.us };
}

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
    static const float kScales[] = { 0.001953125f, 0.00390625f, 0.0078125f, 0.015625f,
                                     0.03125f,     0.0625f,     0.007f,      0.013f };
    const float        v         = kScales[(size_t) (lcg_next(s) % (sizeof(kScales) / sizeof(kScales[0])))];
    return (lcg_next(s) & 0x03u) == 0 ? -v : v;
}

uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

struct dist_stats {
    double med = 0.0, mn = 0.0, mx = 0.0;
};

dist_stats stats_of(std::vector<double> v) {
    dist_stats st;
    if (v.empty()) {
        return st;
    }
    std::sort(v.begin(), v.end());
    st.mn  = v.front();
    st.mx  = v.back();
    st.med = v.size() % 2 == 0 ? 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]) : v[v.size() / 2];
    return st;
}

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);

    const uint32_t runs = env_u32("Q8SLOT_RUNS", 30);
    const uint32_t warm = env_u32("Q8SLOT_WARMUP", 10);

    // env_writer is the only in-process writer the backend's env snapshot
    // sees (the h1450 cell trap: bare setenv is invisible after the snapshot).
    env_writer::setenv("GGML_GAUDI_LAUNCH_TIMING", "1", 1);
    env_writer::setenv("GAUDI_SUBMIT", "legacy", 1);
    env_writer::setenv("GGML_GAUDI_BATCH", "0", 1);
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8", "1", 1);

    // Skip before touching hlthunk when the device node is absent (host runs).
    if (access("/dev/accel/accel0", F_OK) != 0) {
        std::printf("[H1458 Q8 SLOT CELL] SKIP no /dev/accel/accel0 (no device)\n");
        return 0;
    }
    if (!gaudi_hlthunk_load()) {
        std::printf("[H1458 Q8 SLOT CELL] SKIP no hlthunk library (no device)\n");
        return 0;
    }
    if (gaudi_hlthunk_is_stub()) {
        std::printf("[H1458 Q8 SLOT CELL] SKIP card-only cell on the stub (no device)\n");
        return 0;
    }
    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    if (l == nullptr) {
        std::printf("[H1458 Q8 SLOT CELL] SKIP no hlthunk launcher (no device)\n");
        return 0;
    }
    const int fd = l->device_fd();
    if (fd < 0) {
        std::printf("[H1458 Q8 SLOT CELL] SKIP no device fd\n");
        return 0;
    }
    hlthunk_session & sess = gaudi_session_for_fd(fd);
    if (!sess.ok()) {
        std::printf("[H1458 Q8 SLOT CELL] SKIP no device session\n");
        return 0;
    }

    // Attribution: resolve (upload) both kernels through the session's kernel
    // loader cache and name them with their loaded byte sizes, so a run log
    // states exactly which slot ELF and which dense reference executed.
    kernel_loader &           loader = gaudi_kernel_loader_for(sess);
    const loaded_kernel * slot_k = loader.get(kSlotKernel);
    const loaded_kernel * dense_k = loader.get(kDenseKernel);
    std::printf("[H1458 Q8 SLOT CELL] kernels slot=%s loaded=%d size=%u dense=%s loaded=%d size=%u\n",
                kSlotKernel, slot_k != nullptr ? 1 : 0, slot_k != nullptr ? slot_k->size : 0u,
                kDenseKernel, dense_k != nullptr ? 1 : 0, dense_k != nullptr ? dense_k->size : 0u);
    if (slot_k == nullptr || dense_k == nullptr) {
        std::printf("[H1458 Q8 SLOT CELL] FAIL kernel ELF not loaded (slot=%d dense=%d)\n",
                    slot_k != nullptr ? 1 : 0, dense_k != nullptr ? 1 : 0);
        return 1;
    }

    const shape_desc shapes[] = {
        { "gateup", 2048, 512, 1 },
        { "down", 512, 2048, 8 },
    };
    const id_layout layouts[] = {
        { "adjacent", { 0, 1, 2, 3, 4, 5, 6, 7 } },
        { "spread", { 0, 17, 64, 127, 128, 191, 240, 255 } },
        { "duplicate", { 5, 5, 17, 17, 0, 255, 42, 42 } },
        { "with_-1", { -1, 7, -1, 0, 255, 255, 3, -1 } },
        { "out_of_range", { 256, -2, 0, 255, -1, 300, 17, 17 } },
    };

    // One scratch allocation for every shape/layout (Q8_0 arena 272 MiB:
    // w_q 256 MiB + w_d 16 MiB, plus the small activation/output planes).
    const uint64_t need = 288ull << 20;
    const uint64_t base = l->scratch((size_t) need);
    if (base == 0) {
        std::printf("[H1458 Q8 SLOT CELL] FAIL scratch\n");
        return 1;
    }

    bool any_fail = false;
    for (const shape_desc & sh : shapes) {
        const uint32_t K      = sh.K;
        const uint32_t N      = sh.N;
        const uint32_t b_rows = sh.b_rows;
        const uint32_t nb     = K / 32u;

        moe_slot_quant_arena_spec spec;
        if (!moe_slot_quant_arena_spec_of(GGML_TYPE_Q8_0, K, N, kNAs, &spec)) {
            std::printf("[H1458 Q8 SLOT CELL] FAIL arena spec shape=%s K=%u N=%u\n", sh.name, K, N);
            return 1;
        }
        const size_t xq_bytes = (size_t) K * b_rows;
        const size_t xd_bytes = (size_t) nb * b_rows * sizeof(float);
        const size_t id_bytes = (size_t) kNU * sizeof(int32_t);
        const size_t op_bytes = (size_t) N * kNU * sizeof(float);
        const size_t dn_bytes = (size_t) N * sizeof(float);

        uint64_t off = base;
        const uint64_t wq_va = off;
        off = align256(off + spec.wq_total_bytes);
        const uint64_t wd_va = off;
        off = align256(off + spec.wd_total_bytes);
        const uint64_t xq_va = off;
        off = align256(off + xq_bytes);
        const uint64_t xd_va = off;
        off = align256(off + xd_bytes);
        const uint64_t id_va = off;
        off = align256(off + id_bytes);
        const uint64_t dst_va = off;
        off = align256(off + op_bytes);
        const uint64_t dense_va = off;
        off = align256(off + dn_bytes);
        if (off - base > need) {
            std::printf("[H1458 Q8 SLOT CELL] FAIL scratch overrun shape=%s need=%llu used=%llu\n", sh.name,
                        (unsigned long long) need, (unsigned long long) (off - base));
            return 1;
        }

        // ---- host fixture: all n_as arena slices in the packed layout ----
        std::vector<uint8_t>  wq((size_t) spec.wq_total_bytes);
        std::vector<uint16_t> wd((size_t) spec.wd_total_bytes / 2u);
        std::vector<int8_t>   xq(xq_bytes);
        std::vector<float>    xd((size_t) nb * b_rows);

        uint32_t seed = 0x514F4C51u ^ (K * 131u + N * 17u + b_rows * 31u);
        for (uint32_t c = 0; c < b_rows; c++) {
            for (uint32_t k = 0; k < K; k++) {
                xq[(size_t) c * K + k] = (int8_t) ((int) (lcg_next(seed) % 127u) - 63);
            }
            for (uint32_t b = 0; b < nb; b++) {
                xd[(size_t) c * nb + b] = make_scale(seed);
            }
        }
        for (uint32_t e = 0; e < kNAs; e++) {
            uint8_t *  sq = wq.data() + (size_t) e * spec.wq_plane_bytes;
            uint16_t * sd = wd.data() + (size_t) e * spec.wd_plane_elems;
            for (uint32_t row = 0; row < N; row++) {
                const uint32_t blk = row / 256u;
                const uint32_t loc = row % 256u;
                const uint32_t pos = 4u * (loc & 63u) + 2u * ((loc >> 7) & 1u) + ((loc >> 6) & 1u);
                for (uint32_t b = 0; b < nb; b++) {
                    const uint16_t h = make_half(seed);
                    std::memcpy(&sd[(size_t) b * spec.n_pad + row], &h, 2);
                    for (uint32_t kk = 0; kk < 32u; kk++) {
                        sq[(size_t) (b * 32u + kk) * spec.n_pad + blk * 256u + pos] =
                            (uint8_t) (lcg_next(seed) >> 24);
                    }
                }
            }
        }

        const bool staged = sess.copy_h2d(wq_va, wq.data(), wq.size()) &&
                            sess.copy_h2d(wd_va, wd.data(), wd.size()) &&
                            sess.copy_h2d(xq_va, xq.data(), xq_bytes) &&
                            sess.copy_h2d(xd_va, xd.data(), xd_bytes) && l->synchronize() == 0;
        if (!staged) {
            std::printf("[H1458 Q8 SLOT CELL] FAIL staging shape=%s\n", sh.name);
            return 1;
        }

        for (const id_layout & lay : layouts) {
            std::vector<float>   sentinel((size_t) N * kNU, -777.0f);
            std::vector<float>   slot_out((size_t) N * kNU, -888.0f);
            const std::vector<int32_t> & ids = lay.ids;
            if (!sess.copy_h2d(id_va, ids.data(), id_bytes) ||
                !sess.copy_h2d(dst_va, sentinel.data(), op_bytes) || l->synchronize() != 0) {
                std::printf("[H1458 Q8 SLOT CELL] FAIL staging ids/dst shape=%s layout=%s\n", sh.name,
                            lay.name);
                return 1;
            }

            // ---- slot launch: all 8 slots, arena views -------------------
            gaudi_launch_desc d = {};
            d.kernel_name       = kSlotKernel;
            const uint32_t slot_items = kNU * (spec.n_pad / 256u);
            d.index_space[0]    = slot_items;
            d.index_space[1]    = 1u;
            d.parts_hint        = kTpc;
            d.n_tok             = 1u;
            d.items_are_streams = true;
            d.n_inputs          = 5;
            d.n_outputs         = 1;
            d.tensors[0]        = { xq_va, { K, b_rows, 0, 0, 0 }, 1, { 1, K, 0, 0, 0 } };
            d.tensors[1]        = { xd_va, { nb, b_rows, 0, 0, 0 }, 4, { 1, nb, 0, 0, 0 } };
            d.tensors[2]        = moe_slot_quant_wq_view(wq_va, spec);
            d.tensors[3]        = moe_slot_quant_wd_view(wd_va, spec);
            d.tensors[4]        = { id_va, { kNU, 0, 0, 0, 0 }, 4, { 1, 0, 0, 0, 0 } };
            d.tensors[5]        = { dst_va, { N, kNU, 0, 0, 0 }, 4, { 1, N, 0, 0, 0 } };
            const uint32_t slot_parts = std::min<uint32_t>(kTpc, slot_items);

            for (uint32_t i = 0; i < warm; i++) {
                if (l->launch(d) != 0) {
                    std::printf("[H1458 Q8 SLOT CELL] FAIL slot warmup shape=%s layout=%s i=%u\n", sh.name,
                                lay.name, i);
                    return 1;
                }
            }
            if (l->synchronize() != 0) {
                std::printf("[H1458 Q8 SLOT CELL] FAIL slot warmup sync shape=%s layout=%s\n", sh.name,
                            lay.name);
                return 1;
            }
            const timing_snap slot_t0 = snap_timing();
            std::vector<double> slot_us(runs);
            for (uint32_t i = 0; i < runs; i++) {
                const auto tb  = std::chrono::steady_clock::now();
                const int  rc  = l->launch(d);
                const auto te  = std::chrono::steady_clock::now();
                if (rc != 0) {
                    std::printf("[H1458 Q8 SLOT CELL] FAIL slot timed launch shape=%s layout=%s i=%u rc=%d\n",
                                sh.name, lay.name, i, rc);
                    return 1;
                }
                slot_us[i] = std::chrono::duration<double, std::micro>(te - tb).count();
            }
            const timing_snap slot_t1 = snap_timing();
            if (l->synchronize() != 0 ||
                !sess.copy_d2h(slot_out.data(), dst_va, op_bytes)) {
                std::printf("[H1458 Q8 SLOT CELL] FAIL slot readback shape=%s layout=%s\n", sh.name, lay.name);
                return 1;
            }

            // ---- dense reference per valid slot --------------------------
            const uint32_t dense_items = spec.n_pad / 256u;
            const uint32_t dense_parts = std::min<uint32_t>(kTpc, dense_items);
            std::vector<double>   dense_all_us;
            double                dense_sum_med = 0.0;
            double                dense_build_acc = 0.0, dense_stage_acc = 0.0, dense_compute_acc = 0.0;
            size_t                dense_launches = 0;
            size_t                compared = 0;
            size_t                mismatches = 0;

            for (uint32_t s = 0; s < kNU; s++) {
                const int32_t e = ids[s];
                if (e < 0 || e >= (int32_t) kNAs) {
                    for (uint32_t r = 0; r < N; r++) {
                        compared++;
                        if (f32_bits(slot_out[(size_t) s * N + r]) != 0x00000000u) {
                            mismatches++;
                        }
                    }
                    continue;
                }
                const uint32_t col = s % b_rows;
                if (!sess.copy_h2d(dense_va, sentinel.data(), dn_bytes) || l->synchronize() != 0) {
                    std::printf("[H1458 Q8 SLOT CELL] FAIL dense sentinel shape=%s layout=%s slot=%u\n",
                                sh.name, lay.name, s);
                    return 1;
                }
                gaudi_launch_desc dd = {};
                dd.kernel_name       = kDenseKernel;
                dd.index_space[0]    = dense_items;
                dd.index_space[1]    = 1u;
                dd.parts_hint        = kTpc;
                dd.n_tok             = 1u;
                dd.items_are_streams = true;
                dd.n_inputs          = 4;
                dd.n_outputs         = 1;
                dd.tensors[0] = { xq_va + (uint64_t) col * K, { K, 1, 0, 0, 0 }, 1, { 1, K, 0, 0, 0 } };
                dd.tensors[1] = { xd_va + (uint64_t) col * nb * sizeof(float), { nb, 1, 0, 0, 0 }, 4,
                                  { 1, nb, 0, 0, 0 } };
                dd.tensors[2] = { wq_va + (uint64_t) e * spec.wq_plane_bytes,
                                  { spec.wq_plane_bytes, 0, 0, 0, 0 }, 1, { 1, 0, 0, 0, 0 } };
                dd.tensors[3] = { wd_va + (uint64_t) e * spec.wd_plane_elems * 2u, { spec.n_pad, nb, 0, 0, 0 },
                                  2, { 1, spec.n_pad, 0, 0, 0 } };
                dd.tensors[4] = { dense_va, { N, 1, 0, 0, 0 }, 4, { 1, N, 0, 0, 0 } };
                for (uint32_t i = 0; i < warm; i++) {
                    if (l->launch(dd) != 0) {
                        std::printf("[H1458 Q8 SLOT CELL] FAIL dense warmup shape=%s layout=%s slot=%u\n",
                                    sh.name, lay.name, s);
                        return 1;
                    }
                }
                if (l->synchronize() != 0) {
                    std::printf("[H1458 Q8 SLOT CELL] FAIL dense warmup sync shape=%s layout=%s slot=%u\n",
                                sh.name, lay.name, s);
                    return 1;
                }
                const timing_snap t0s = snap_timing();
                std::vector<double> one_slot(runs);
                for (uint32_t i = 0; i < runs; i++) {
                    const auto tb = std::chrono::steady_clock::now();
                    const int  rc = l->launch(dd);
                    const auto te = std::chrono::steady_clock::now();
                    if (rc != 0) {
                        std::printf("[H1458 Q8 SLOT CELL] FAIL dense timed launch shape=%s layout=%s slot=%u "
                                    "i=%u rc=%d\n", sh.name, lay.name, s, i, rc);
                        return 1;
                    }
                    one_slot[i] = std::chrono::duration<double, std::micro>(te - tb).count();
                }
                const timing_snap t1s = snap_timing();
                dense_build_acc += t1s.build_us - t0s.build_us;
                dense_stage_acc += t1s.stage_us - t0s.stage_us;
                dense_compute_acc += t1s.compute_us - t0s.compute_us;
                dense_launches += runs;
                dense_all_us.insert(dense_all_us.end(), one_slot.begin(), one_slot.end());
                const dist_stats dst = stats_of(one_slot);
                dense_sum_med += dst.med;
                if (l->synchronize() != 0) {
                    std::printf("[H1458 Q8 SLOT CELL] FAIL dense sync shape=%s layout=%s slot=%u\n", sh.name,
                                lay.name, s);
                    return 1;
                }
                std::vector<float> dense_out((size_t) N, -999.0f);
                if (!sess.copy_d2h(dense_out.data(), dense_va, dn_bytes)) {
                    std::printf("[H1458 Q8 SLOT CELL] FAIL dense readback shape=%s layout=%s slot=%u\n",
                                sh.name, lay.name, s);
                    return 1;
                }
                for (uint32_t r = 0; r < N; r++) {
                    compared++;
                    if (f32_bits(slot_out[(size_t) s * N + r]) != f32_bits(dense_out[r])) {
                        mismatches++;
                    }
                }
            }
            const dist_stats ss = stats_of(slot_us);
            const dist_stats ds = stats_of(dense_all_us);
            const double inv_slot  = runs != 0 ? 1.0 / (double) runs : 0.0;
            const double inv_dense = dense_launches != 0 ? 1.0 / (double) dense_launches : 0.0;
            const bool row_ok = mismatches == 0;
            if (!row_ok) {
                any_fail = true;
            }
            std::printf(
                "[H1458 Q8 SLOT CELL] shape=%s layout=%s n_as=%u K=%u N=%u b_rows=%u "
                "slot_items=%u slot_parts=%u dense_items=%u dense_parts=%u runs=%u warmup=%u "
                "slot_wall_med_us=%.2f slot_wall_min_us=%.2f slot_wall_max_us=%.2f "
                "dense_wall_med_us=%.2f dense_wall_min_us=%.2f dense_wall_max_us=%.2f dense_sum_med_us=%.2f "
                "slot_build_us=%.2f slot_stage_us=%.2f slot_compute_us=%.2f "
                "dense_build_us=%.2f dense_stage_us=%.2f dense_compute_us=%.2f "
                "compared=%zu mismatches=%zu gate=%s slot_kernel=%s dense_kernel=%s\n",
                sh.name, lay.name, kNAs, K, N, b_rows, slot_items, slot_parts, dense_items, dense_parts, runs,
                warm, ss.med, ss.mn, ss.mx, ds.med, ds.mn, ds.mx, dense_sum_med,
                (slot_t1.build_us - slot_t0.build_us) * inv_slot,
                (slot_t1.stage_us - slot_t0.stage_us) * inv_slot,
                (slot_t1.compute_us - slot_t0.compute_us) * inv_slot,
                dense_build_acc * inv_dense, dense_stage_acc * inv_dense, dense_compute_acc * inv_dense,
                compared, mismatches,
                row_ok ? "PASS" : "FAIL", kSlotKernel, kDenseKernel);
        }
    }

    l.reset();
    return any_fail ? 1 : 0;
}
