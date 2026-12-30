// test-gaudi-gdn-vplane-card.cpp — h1484 Lane C model-free card cell for the
// default GDN recurrence body (kernels/gated_delta_net_f32_gaudi2.c):
//
//   NEW : ggml_gated_delta_net_f32  -> kernels/gated_delta_net_f32_gaudi2.o
//         (one 64-lane tensor load of the block's v row window per item/token
//          + v_broadcast_element_f32 per row)
//   OLD : ggml_gdn_oldbody          -> kernels/gdn_oldbody_gaudi2.o
//         (a STAGED copy of the pre-h1484 baseline ELF, built at base
//          16eccad7d: the per-row s_f32_ld_g on v). The driver script copies
//          the baseline gated_delta_net_f32_gaudi2.o to that name; no new ELF
//          is built by the tree.
//
// Direct launcher launches on the production 27B geometry, no ggml graph:
//   S_v 128, H_q = H_k 16, H_v 48, T 1; the q/k/v views share one conv-output
//   row per token at the graph's offsets (q 0, k 2048, v 4096), head stride
//   128, token stride 10240 (qkv_dim); g/beta {1, 48}; state {128, 128, 48}
//   dense; attn flat {128*48}; index space dim0 = H_v * 2 (GDN_ROW_BLOCKS 2);
//   graph_begin(15) mirrors the 27B decode split (401 graphs of <= 15 ops) so
//   the launcher's decode partition policy applies (parts = min(24, 16) capped
//   by the 8-items/part floor = 12 parts for 96 items).
//
// Per shape: run each body once from sentinel-filled outputs, compare every
// attn and s_out f32 bit for bit (plus the FNV-1a digest for the log). Then,
// for the timed shape, time each `launcher.launch` + `synchronize` (one batch
// pass with this single GDN op, the launcher default the product also runs
// with GGML_GAUDI_BATCH=1; submit-to-wait) over GDN_CELL_WARMUP warmup
// (default 20) and GDN_CELL_RUNS timed (default 100) INTERLEAVED iterations
// (AB / BA alternating per iteration), and print median + min per body, the
// saving (old - new) and gate=PASS|FAIL. CELL FALSIFIER: gate PASS requires a
// zero mismatch AND new_median < old_median; a miss closes the lane.
//
// Shapes: 27b_decode (timed; 128/16/48/1 dense rows), 27b_2tok_padded
// (exactness only: T 2, head stride 128 + 24, the token-stride load at t > 0).
//
// Env (optional overrides only): GDN_CELL_RUNS, GDN_CELL_WARMUP,
// GDN_GRAPH_NODES. Without a card the cell prints SKIP and exits 0 so a host
// run starts cleanly.

#include "gaudi-kernel-loader.h"
#include "gaudi-launch.h"
#include "gaudi-hlthunk-session.h"
#include "gaudi-scal-operands.h"
#include "gaudi-hlthunk-shim.h"

#include <algorithm>
#include <chrono>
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

constexpr const char * kNewKernel = "ggml_gated_delta_net_f32";
constexpr const char * kOldKernel = "ggml_gdn_oldbody";

struct case_desc {
    const char * name;
    uint32_t     sv;
    uint32_t     hq;   // H_q == H_k
    uint32_t     hv;
    uint32_t     nt;
    uint32_t     pad;  // extra elements between adjacent head rows
    bool         timed;
};

constexpr case_desc kCases[] = {
    { "27b_decode", 128, 16, 48, 1, 0, true },
    { "27b_2tok_padded", 128, 16, 48, 2, 24, false },
};

uint32_t lcg_next(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

float lcg_f32(uint32_t & s) {
    return ((float) ((int) ((lcg_next(s) >> 8) % 2001) - 1000) * 0.001f);  // [-1, 1]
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

struct layout {
    uint32_t head_stride;
    uint32_t token_stride;
    uint32_t q_off, k_off, v_off;  // elements inside one token row
    uint64_t qkv, g, beta, s_in;
    uint64_t attn_new, s_out_new, attn_old, s_out_old;
    uint64_t total;
};

layout carve(uint64_t base, const case_desc & c) {
    layout l;
    l.head_stride  = c.sv + c.pad;
    l.token_stride = (2u * c.hq + c.hv) * l.head_stride;
    l.q_off        = 0;
    l.k_off        = c.hq * l.head_stride;
    l.v_off        = 2u * c.hq * l.head_stride;
    const uint64_t qkv_b  = (uint64_t) c.nt * l.token_stride * 4u;
    const uint64_t gb_b   = (uint64_t) c.hv * c.nt * 4u;
    const uint64_t st_b   = (uint64_t) c.sv * c.sv * c.hv * 4u;
    const uint64_t out_b  = (uint64_t) c.sv * c.hv * c.nt * 4u;
    uint64_t off = base;
    auto take = [&off](uint64_t bytes) {
        const uint64_t va = off;
        off               = align256(off + bytes);
        return va;
    };
    l.qkv = take(qkv_b);
    l.g   = take(gb_b);
    l.beta = take(gb_b);
    l.s_in = take(st_b);
    l.attn_new  = take(out_b);
    l.s_out_new = take(st_b);
    l.attn_old  = take(out_b);
    l.s_out_old = take(st_b);
    l.total     = off - base;
    return l;
}

uint64_t case_total(const case_desc & c) {
    const uint32_t hs = c.sv + c.pad;
    const uint32_t ts = (2u * c.hq + c.hv) * hs;
    const uint64_t b[] = {
        (uint64_t) c.nt * ts * 4u, (uint64_t) c.hv * c.nt * 4u, (uint64_t) c.hv * c.nt * 4u,
        (uint64_t) c.sv * c.sv * c.hv * 4u, (uint64_t) c.sv * c.hv * c.nt * 4u,
        (uint64_t) c.sv * c.sv * c.hv * 4u, (uint64_t) c.sv * c.hv * c.nt * 4u,
        (uint64_t) c.sv * c.sv * c.hv * 4u,
    };
    uint64_t total = 0;
    for (uint64_t x : b) {
        total += align256(x);
    }
    return total;
}

// Mirror of the launcher's decode partition policy for a direct launch
// (ggml_split): 27B decode graphs are <= 15 ops -> decode_parts 16; a
// non-GEMV decode launch then obeys the S13 floor of 8 work items/partition.
struct part_info {
    uint32_t items;
    uint32_t parts;
};

part_info parts_for(uint32_t items, uint32_t graph_nodes) {
    const uint32_t decode_parts = (graph_nodes > 0 && graph_nodes <= 64) ? 16u : 8u;
    uint32_t       parts        = std::min<uint32_t>(24u, decode_parts);
    if (parts > items) {
        parts = items;
    }
    if (parts == 0) {
        parts = 1;
    }
    if (items >= 8u) {
        const uint32_t fit = items / 8u;
        if (fit < parts) {
            parts = fit;
        }
    } else {
        parts = 1;
    }
    return { items, parts };
}

double median_of(std::vector<double> v) {
    if (v.empty()) {
        return 0.0;
    }
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 == 0 ? 0.5 * (v[n / 2 - 1] + v[n / 2]) : v[n / 2];
}

double min_of(const std::vector<double> & v) {
    return v.empty() ? 0.0 : *std::min_element(v.begin(), v.end());
}

uint64_t fnv1a(const std::vector<float> & a, const std::vector<float> & b) {
    uint64_t h = 1469598103934665603ull;
    auto     mix = [&h](const std::vector<float> & v) {
        const uint8_t * p = (const uint8_t *) v.data();
        for (size_t i = 0; i < v.size() * sizeof(float); i++) {
            h ^= (uint64_t) p[i];
            h *= 1099511628211ull;
        }
    };
    mix(a);
    mix(b);
    return h;
}

}  // namespace

static int gdn_cell_main_body() {
    setvbuf(stdout, nullptr, _IOLBF, 0);

    const uint32_t runs        = env_u32("GDN_CELL_RUNS", 100);
    const uint32_t warm        = env_u32("GDN_CELL_WARMUP", 20);
    const uint32_t graph_nodes = env_u32("GDN_GRAPH_NODES", 15);

    if (access("/dev/accel/accel0", F_OK) != 0) {
        std::printf("[H1484 GDN CELL] SKIP no /dev/accel/accel0 (no device)\n");
        return 0;
    }
    if (!gaudi_hlthunk_load()) {
        std::printf("[H1484 GDN CELL] SKIP no hlthunk library (no device)\n");
        return 0;
    }
    if (gaudi_hlthunk_is_stub()) {
        std::printf("[H1484 GDN CELL] SKIP card-only cell on the stub (no device)\n");
        return 0;
    }
    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    if (l == nullptr) {
        std::printf("[H1484 GDN CELL] SKIP no hlthunk launcher (no device)\n");
        return 0;
    }
    const int fd = l->device_fd();
    if (fd < 0) {
        std::printf("[H1484 GDN CELL] SKIP no device fd\n");
        return 0;
    }
    hlthunk_session & sess = gaudi_session_for_fd(fd);
    if (!sess.ok()) {
        std::printf("[H1484 GDN CELL] SKIP no device session\n");
        return 0;
    }

    // Batch passes require session_->scal() (scal_init up) — mirror the ggml-gaudi
    // device impl ctor, which calls scal_operands_open(fd) and binds it to session.
    std::unique_ptr<scal_operands> scal_ops_own = scal_operands_open(fd);
    if (!scal_ops_own) {
        std::printf("[H1484 GDN CELL] FAIL scal_operands_open (scal_init) returned null\n");
        return 1;
    }
    sess.set_scal_operands(scal_ops_own.get());
    struct ScalTeardown {
        hlthunk_session & s;
        std::unique_ptr<scal_operands> & o;
        std::unique_ptr<launcher> & l;
        ~ScalTeardown() { l.reset(); s.set_scal_operands(nullptr); }
    } scal_guard{ sess, scal_ops_own, l };

    kernel_loader &       loader = gaudi_kernel_loader_for(sess);
    const loaded_kernel * kn     = loader.get(kNewKernel);
    const loaded_kernel * ko     = loader.get(kOldKernel);
    std::printf("[H1484 GDN CELL] kernels new=%s loaded=%d size=%u pool=%s addr=0x%llx | "
                "old=%s loaded=%d size=%u pool=%s addr=0x%llx\n",
                kNewKernel, kn != nullptr ? 1 : 0, kn != nullptr ? kn->size : 0u,
                kn != nullptr ? kn->pool_name : "-",
                (unsigned long long) (kn != nullptr ? kn->device_addr : 0ull), kOldKernel,
                ko != nullptr ? 1 : 0, ko != nullptr ? ko->size : 0u,
                ko != nullptr ? ko->pool_name : "-",
                (unsigned long long) (ko != nullptr ? ko->device_addr : 0ull));
    if (kn == nullptr || ko == nullptr) {
        std::printf("[H1484 GDN CELL] FAIL kernel ELF not loaded (new=%d old=%d); the driver "
                    "script stages the pre-h1484 baseline ELF as kernels/gdn_oldbody_gaudi2.o\n",
                    kn != nullptr ? 1 : 0, ko != nullptr ? 1 : 0);
        return 1;
    }

    l->graph_begin((int32_t) graph_nodes);

    uint64_t max_need = 0;
    for (const case_desc & c : kCases) {
        max_need = std::max(max_need, case_total(c));
    }
    const uint64_t base = l->scratch((size_t) max_need);
    if (base == 0) {
        std::printf("[H1484 GDN CELL] FAIL scratch max_need=%llu\n", (unsigned long long) max_need);
        return 1;
    }
    const part_info pinfo = parts_for(48u * 2u, graph_nodes);
    std::printf("[H1484 GDN CELL] scratch base=0x%llx need=%llu graph_nodes=%u items=%u parts=%u "
                "runs=%u warmup=%u\n",
                (unsigned long long) base, (unsigned long long) max_need, graph_nodes,
                pinfo.items, pinfo.parts, runs, warm);

    bool any_fail = false;

    for (const case_desc & c : kCases) {
        const layout lo = carve(base, c);
        const uint64_t qkv_b  = (uint64_t) c.nt * lo.token_stride * 4u;
        const uint64_t gb_b   = (uint64_t) c.hv * c.nt * 4u;
        const uint64_t st_b   = (uint64_t) c.sv * c.sv * c.hv * 4u;
        const uint64_t out_b  = (uint64_t) c.sv * c.hv * c.nt * 4u;

        // ---- host fixture (deterministic, non-periodic) ----
        std::vector<float> qkv((size_t) (qkv_b / 4u), 0.0f);
        std::vector<float> g((size_t) c.hv * c.nt), beta((size_t) c.hv * c.nt);
        std::vector<float> s_in((size_t) (st_b / 4u), 0.0f);
        uint32_t seed = 0x47444E31u ^ (c.sv * 131u + c.hv * 17u + c.nt * 7u + c.pad * 3u);
        for (uint32_t t = 0; t < c.nt; t++) {
            float * row = qkv.data() + (size_t) t * lo.token_stride;
            for (uint32_t h = 0; h < c.hq; h++) {
                for (uint32_t j = 0; j < c.sv; j++) {
                    row[lo.q_off + h * lo.head_stride + j] = 0.5f * lcg_f32(seed);
                    row[lo.k_off + h * lo.head_stride + j] = 0.5f * lcg_f32(seed);
                }
            }
            for (uint32_t h = 0; h < c.hv; h++) {
                for (uint32_t j = 0; j < c.sv; j++) {
                    row[lo.v_off + h * lo.head_stride + j] = 2.0f * lcg_f32(seed);
                }
            }
        }
        for (uint32_t i = 0; i < c.hv * c.nt; i++) {
            g[i]    = -0.5f * (float) (i % 4);
            beta[i] = 0.25f + 0.75f * (float) (i % 3) / 2.0f;
        }
        for (float & x : s_in) {
            x = 1.5f * lcg_f32(seed);
        }

        gaudi_launch_desc dnew = {};
        gaudi_launch_desc dold = {};
        const gaudi_tensor_view tq = { lo.qkv + (uint64_t) lo.q_off * 4u,
                                       { c.sv, c.hq, c.nt > 1 ? c.nt : 0u, 0, 0 }, 4,
                                       { 1, lo.head_stride, lo.token_stride, 0, 0 } };
        const gaudi_tensor_view tk = { lo.qkv + (uint64_t) lo.k_off * 4u,
                                       { c.sv, c.hq, c.nt > 1 ? c.nt : 0u, 0, 0 }, 4,
                                       { 1, lo.head_stride, lo.token_stride, 0, 0 } };
        const gaudi_tensor_view tv = { lo.qkv + (uint64_t) lo.v_off * 4u,
                                       { c.sv, c.hv, c.nt > 1 ? c.nt : 0u, 0, 0 }, 4,
                                       { 1, lo.head_stride, lo.token_stride, 0, 0 } };
        const gaudi_tensor_view tg = { lo.g, { 1, c.hv, c.nt > 1 ? c.nt : 0u, 0, 0 }, 4,
                                       { 1, 1, c.hv, 0, 0 } };
        const gaudi_tensor_view tb = { lo.beta, { 1, c.hv, c.nt > 1 ? c.nt : 0u, 0, 0 }, 4,
                                       { 1, 1, c.hv, 0, 0 } };
        const gaudi_tensor_view ts = { lo.s_in, { c.sv, c.sv, c.hv, 0, 0 }, 4, {} };
        const gaudi_tensor_view tan = { lo.attn_new, { c.sv * c.hv * c.nt, 0, 0, 0, 0 }, 4, {} };
        const gaudi_tensor_view tsn = { lo.s_out_new, { c.sv, c.sv, c.hv, 0, 0 }, 4, {} };
        const gaudi_tensor_view tao = { lo.attn_old, { c.sv * c.hv * c.nt, 0, 0, 0, 0 }, 4, {} };
        const gaudi_tensor_view tso = { lo.s_out_old, { c.sv, c.sv, c.hv, 0, 0 }, 4, {} };

        for (gaudi_launch_desc * dp : { &dnew, &dold }) {
            gaudi_launch_desc & d = *dp;
            d.kernel_name         = dp == &dnew ? kNewKernel : kOldKernel;
            d.index_space[0]      = c.hv * 2u;
            d.tensors[0]          = tq;
            d.tensors[1]          = tk;
            d.tensors[2]          = tv;
            d.tensors[3]          = tg;
            d.tensors[4]          = tb;
            d.tensors[5]          = ts;
            d.tensors[6]          = dp == &dnew ? tan : tao;
            d.tensors[7]          = dp == &dnew ? tsn : tso;
            d.n_inputs            = 6;
            d.n_outputs           = 2;
            d.n_tok               = c.nt;
        }

        // ---- staging: inputs + sentinel outputs ----
        std::vector<float> sent_out((size_t) (st_b / 4u), -777.0f);
        std::vector<float> sent_attn((size_t) (out_b / 4u), -777.0f);
        const bool staged =
            sess.copy_h2d(lo.qkv, qkv.data(), (size_t) qkv_b) &&
            sess.copy_h2d(lo.g, g.data(), (size_t) gb_b) &&
            sess.copy_h2d(lo.beta, beta.data(), (size_t) gb_b) &&
            sess.copy_h2d(lo.s_in, s_in.data(), (size_t) st_b) &&
            sess.copy_h2d(lo.attn_new, sent_attn.data(), (size_t) out_b) &&
            sess.copy_h2d(lo.s_out_new, sent_out.data(), (size_t) st_b) &&
            sess.copy_h2d(lo.attn_old, sent_attn.data(), (size_t) out_b) &&
            sess.copy_h2d(lo.s_out_old, sent_out.data(), (size_t) st_b) && l->synchronize() == 0;
        if (!staged) {
            std::printf("[H1484 GDN CELL] shape=%s FAIL stage=staging\n", c.name);
            return 1;
        }

        // ---- exactness: one run per body, bitwise outputs ----
        bool launched = l->launch(dnew) == 0 && l->synchronize() == 0 &&
                        l->launch(dold) == 0 && l->synchronize() == 0;
        if (!launched) {
            std::printf("[H1484 GDN CELL] shape=%s FAIL stage=correctness_launch\n", c.name);
            return 1;
        }
        std::vector<float> an((size_t) (out_b / 4u)), ao((size_t) (out_b / 4u));
        std::vector<float> sn((size_t) (st_b / 4u)), so((size_t) (st_b / 4u));
        if (!sess.copy_d2h(an.data(), lo.attn_new, (size_t) out_b) ||
            !sess.copy_d2h(ao.data(), lo.attn_old, (size_t) out_b) ||
            !sess.copy_d2h(sn.data(), lo.s_out_new, (size_t) st_b) ||
            !sess.copy_d2h(so.data(), lo.s_out_old, (size_t) st_b)) {
            std::printf("[H1484 GDN CELL] shape=%s FAIL stage=correctness_readback\n", c.name);
            return 1;
        }
        size_t attn_mism = 0, state_mism = 0, sentinel = 0;
        for (size_t i = 0; i < an.size(); i++) {
            if (an[i] == -777.0f || ao[i] == -777.0f) {
                sentinel++;
            }
            if (std::memcmp(&an[i], &ao[i], 4) != 0) {
                attn_mism++;
            }
        }
        for (size_t i = 0; i < sn.size(); i++) {
            if (sn[i] == -777.0f || so[i] == -777.0f) {
                sentinel++;
            }
            if (std::memcmp(&sn[i], &so[i], 4) != 0) {
                state_mism++;
            }
        }
        const bool         exact   = attn_mism == 0 && state_mism == 0 && sentinel == 0;
        const uint64_t     digest_n = fnv1a(an, sn);
        const uint64_t     digest_o = fnv1a(ao, so);
        std::printf("[H1484 GDN CELL] shape=%s sv=%u hq=%u hv=%u nt=%u pad=%u values=%zu "
                    "attn_mismatches=%zu state_mismatches=%zu unwritten=%zu digest_new=0x%016llx "
                    "digest_old=0x%016llx exact=%s\n",
                    c.name, c.sv, c.hq, c.hv, c.nt, c.pad, an.size() + sn.size(), attn_mism,
                    state_mism, sentinel, (unsigned long long) digest_n,
                    (unsigned long long) digest_o, exact ? "PASS" : "FAIL");
        if (!exact) {
            any_fail = true;
            if (c.timed) {
                std::printf("[H1484 GDN CELL] shape=%s gate=FAIL (exactness)\n", c.name);
            }
            continue;
        }

        if (!c.timed) {
            continue;
        }

        // ---- timing: interleaved submit-to-wait per-launch wall ----
        auto timed_one = [&l](const gaudi_launch_desc & d, bool & ok) {
            const auto t0 = std::chrono::steady_clock::now();
            ok            = l->launch(d) == 0 && l->synchronize() == 0;
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count();
        };
        bool launch_ok = true;
        for (uint32_t i = 0; i < warm && launch_ok; i++) {
            if (i & 1u) {
                timed_one(dnew, launch_ok);
                if (launch_ok) {
                    timed_one(dold, launch_ok);
                }
            } else {
                timed_one(dold, launch_ok);
                if (launch_ok) {
                    timed_one(dnew, launch_ok);
                }
            }
        }
        if (!launch_ok) {
            std::printf("[H1484 GDN CELL] shape=%s FAIL stage=warmup\n", c.name);
            return 1;
        }
        std::vector<double> new_us(runs), old_us(runs);
        for (uint32_t i = 0; i < runs && launch_ok; i++) {
            if (i & 1u) {
                old_us[i] = timed_one(dold, launch_ok);
                if (launch_ok) {
                    new_us[i] = timed_one(dnew, launch_ok);
                }
            } else {
                new_us[i] = timed_one(dnew, launch_ok);
                if (launch_ok) {
                    old_us[i] = timed_one(dold, launch_ok);
                }
            }
        }
        if (!launch_ok || runs == 0) {
            std::printf("[H1484 GDN CELL] shape=%s FAIL stage=timed_launch runs=%u\n", c.name, runs);
            return 1;
        }
        const double new_med = median_of(new_us);
        const double old_med = median_of(old_us);
        const double saving  = old_med - new_med;
        const double pct     = old_med > 0.0 ? 100.0 * saving / old_med : 0.0;
        const bool   faster  = new_med < old_med;
        if (!faster) {
            any_fail = true;
        }
        std::printf("[H1484 GDN CELL] shape=%s sv=%u hq=%u hv=%u items=%u parts=%u runs=%u warmup=%u "
                    "new_med_us=%.2f new_min_us=%.2f old_med_us=%.2f old_min_us=%.2f saving_us=%.2f "
                    "saving_pct=%.2f exact=1 faster=%d gate=%s kernels_new=%s kernels_old=%s\n",
                    c.name, c.sv, c.hq, c.hv, pinfo.items, pinfo.parts, runs, warm, new_med,
                    min_of(new_us), old_med, min_of(old_us), saving, pct, faster ? 1 : 0,
                    faster ? "PASS" : "FAIL", kNewKernel, kOldKernel);
    }

    l.reset();
    return any_fail ? 1 : 0;
}

// Process-wide cached hlthunk_session objects are static and would destruct AFTER
// main's stack scal_operands (and after hl_logger), segfaulting post-run. All stack
// guards in gdn_cell_main_body have already unwound cleanly here; exit without
// running global destructors.
int main() {
    const int rc = gdn_cell_main_body();
    std::fflush(nullptr);
    std::_Exit(rc);
}
