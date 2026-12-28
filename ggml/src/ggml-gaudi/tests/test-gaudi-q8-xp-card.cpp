// test-gaudi-q8-xp-card.cpp — h1462 Item 2 model-free card cell for the Q8_0
// packed-activation-plane pair (GGML_GAUDI_Q8_XP):
//
//   shipped : ggml_quantize_q8_1        (x -> x_q, x_d)
//             ggml_gemv_q8_0_lanes_c      (x_q, x_d, w_q, w_d -> out)
//   xp      : ggml_quantize_q8_1_pack_xp (x -> x_q, x_d, x_pack)
//             ggml_gemv_q8_0_lanes_xp     (x_q, x_d, x_pack, w_q, w_d -> out)
//
// One token (n_tok = 1), natural Q8_0 weight plane on the host in the layout
// gaudi_q8_0_repack produces (q8_0_repack_host: 256-row-block x2-MAC row
// interleave for w_q, fp16 scales in natural row order for w_d; rows >= N are
// zero-padded as in the repack), production descriptors (1-in/2-out and
// 1-in/3-out quantizers; 4-in/1-out `_c` and 5-in/1-out `_xp` readers, index
// spaces (nb+7)/8 and n_pad/256, no parts_hint), direct launcher launches.
// The graph announce matches the model's product graph size (1B: 310 ops ->
// decode_parts 8; 27B: 15 ops -> decode_parts 16), so the launcher's real
// partition policy applies: GEMV items are exempt from the S13 floor; the
// quantizer/producer takes min(parts, items/8) (min 1).
//
// Per shape: run each chain once from sentinel-filled outputs/planes, compare
// every output f32 bit for bit and the two chains' x_q and x_d bytes; then
// time each chain as a whole (producer launch + reader launch, submit to wait)
// over Q8XP_WARMUP warmup (default 10) and Q8XP_RUNS timed (default 30)
// interleaved iterations. One row per shape prints both chains' items and
// partitions, the median chain wall in us, the saving (shipped - xp) in us,
// values compared, mismatches, gate=PASS|FAIL and the kernel names.
//
// Shapes: the 1B covered shapes (2048x2048, 8192x2048, 2048x128256), the 27B
// covered shapes (5120x6144, 6144x5120, 5120x10240, 17408x5120, 5120x48,
// 5120x248320) and the 2048x8192 cross-check (the 1B `_gu` pair shape; not
// covered by the single-slot xp reader). A row whose device/host footprint
// exceeds the cell's memory budget or whose allocation fails prints a SKIP row
// with the reason. At the end the cell prints the falsifier inputs per model
// (covered-launch counts per measured shape, their share of the model's
// covered launches, and the required per-launch saving) without deciding.
//
// The cell sets GGML_GAUDI_Q8_XP=1 itself through env_writer and sets no other
// knob. Without a card it prints SKIP and exits 0 so a host run starts cleanly.
//
// Env (optional overrides only): Q8XP_RUNS (default 30), Q8XP_WARMUP (default 10).

#include "gaudi-kernel-loader.h"
#include "gaudi-launch.h"
#include "gaudi-hlthunk-session.h"
#include "gaudi-hlthunk-shim.h"
#include "knob_env.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include <unistd.h>

using namespace ggml::gaudi;

namespace {

constexpr const char * kShipQuant = "ggml_quantize_q8_1";
constexpr const char * kShipGemv  = "ggml_gemv_q8_0_lanes_c";
constexpr const char * kXpQuant   = "ggml_quantize_q8_1_pack_xp";
constexpr const char * kXpGemv    = "ggml_gemv_q8_0_lanes_xp";

// Cell memory budget (host weights and device scratch per row).
constexpr uint64_t kDevBudgetBytes  = 2ull << 30;  // 2 GiB
constexpr uint64_t kHostBudgetBytes = 3ull << 30;  // 3 GiB

struct shape_desc {
    const char * name;
    const char * model;        // "1b", "27b", or "cross"
    uint32_t     K;
    uint32_t     N;
    uint32_t     launches;     // covered launches this shape represents (0 cross)
    int          graph_nodes;  // product graph op count -> launcher decode_parts
    double       required_us;  // 2 % token bar per covered launch (0 cross)
};

// The covered-launch counts are the Item 0 price note's product counts:
// 1B 2048x2048 x32, 8192x2048 x16, 2048x128256 x1 (49 covered);
// 27B 5120x6144 x48, 6144x5120 x64 (48 ssm_out + 16 attn_output),
// 5120x10240 x48, 17408x5120 x64, 5120x48 x96 (alpha+beta), 5120x248320 x1
// (321 measured of 337 covered; 5120x12288 x16 is omitted from the cell).
constexpr shape_desc kShapes[] = {
    { "1b_2048x2048",   "1b",    2048,  2048,   32, 310, 2.75 },
    { "1b_8192x2048",   "1b",    8192,  2048,   16, 310, 2.75 },
    { "1b_2048x128256", "1b",    2048,  128256,  1, 310, 2.75 },
    { "27b_5120x6144",  "27b",   5120,  6144,   48,  15, 4.12 },
    { "27b_6144x5120",  "27b",   6144,  5120,   64,  15, 4.12 },
    { "27b_5120x10240", "27b",   5120,  10240,  48,  15, 4.12 },
    { "27b_17408x5120", "27b",   17408, 5120,   64,  15, 4.12 },
    { "27b_5120x48",    "27b",   5120,  48,     96,  15, 4.12 },
    { "27b_5120x248320", "27b",  5120,  248320,  1,  15, 4.12 },
    { "cross_2048x8192", "cross", 2048, 8192,    0, 310, 0.0  },
};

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

uint32_t round_up256(uint32_t v) {
    return (v + 255u) & ~255u;
}

// finite fp16 scale patterns (dyadic, varied by row and block)
uint16_t scale_half(uint32_t & s) {
    static const uint16_t k[] = { 0x3400u /*0.25*/, 0x3800u /*0.5*/, 0x3A00u /*0.75*/,
                                  0x3C00u /*1.0*/,  0x3E00u /*1.5*/, 0x3000u /*0.125*/,
                                  0x3600u /*0.375*/, 0x3B00u /*0.875*/ };
    return k[(size_t) (lcg_next(s) % (sizeof(k) / sizeof(k[0])))];
}

struct shape_sizes {
    uint64_t wq_bytes, wd_bytes;     // natural plane (int8 w_q, fp16 w_d)
    uint64_t x_bytes;                // f32 activation
    uint64_t xq_bytes, xd_bytes;     // x_q (i8) and x_d (f32) per chain
    uint64_t xpack_bytes;            // packed plane (i8)
    uint64_t out_bytes;              // f32 output per chain
    uint64_t total;                  // aligned sum
};

struct layout {
    shape_sizes sz;
    uint64_t wq, wd, x;
    uint64_t xq_ship, xd_ship, out_ship;
    uint64_t xq_xp, xd_xp, xpack, out_xp;
};

shape_sizes sizes_of(uint32_t K, uint32_t N) {
    const uint32_t nb    = K / 32u;
    const uint32_t n_pad = round_up256(N);
    shape_sizes    s;
    s.wq_bytes    = (uint64_t) n_pad * K;
    s.wd_bytes    = (uint64_t) n_pad * nb * 2u;
    s.x_bytes     = (uint64_t) K * 4u;
    s.xq_bytes    = (uint64_t) K;
    s.xd_bytes    = (uint64_t) nb * 4u;
    s.xpack_bytes = (uint64_t) nb * 1024u;
    s.out_bytes   = (uint64_t) N * 4u;
    s.total       = 0;
    for (uint64_t b : { s.wq_bytes, s.wd_bytes, s.x_bytes, s.xq_bytes, s.xd_bytes, s.xq_bytes, s.xd_bytes,
                        s.xpack_bytes, s.out_bytes, s.out_bytes }) {
        s.total += align256(b);
    }
    return s;
}

layout carve(uint64_t base, uint32_t K, uint32_t N) {
    layout l;
    l.sz = sizes_of(K, N);
    uint64_t off = base;
    auto take = [&off](uint64_t bytes) {
        const uint64_t va = off;
        off = align256(off + bytes);
        return va;
    };
    l.wq       = take(l.sz.wq_bytes);
    l.wd       = take(l.sz.wd_bytes);
    l.x        = take(l.sz.x_bytes);
    l.xq_ship  = take(l.sz.xq_bytes);
    l.xd_ship  = take(l.sz.xd_bytes);
    l.out_ship = take(l.sz.out_bytes);
    l.xq_xp    = take(l.sz.xq_bytes);
    l.xd_xp    = take(l.sz.xd_bytes);
    l.xpack    = take(l.sz.xpack_bytes);
    l.out_xp   = take(l.sz.out_bytes);
    return l;
}

struct part_info {
    uint32_t items;
    uint32_t parts;
};

// Mirror of the launcher's decode partition policy for a direct probe launch
// with no parts_hint/items_are_streams (gaudi-launch-hlthunk.cpp):
//   decode_parts = graph_nodes in 1..64 ? 16 : 8 (0 = no graph -> 8)
//   parts = min(sram_parts_ = 24, decode_parts), clamped to items;
//   S13 floor for non-ggml_gemv decode launches: at least 8 items/part.
part_info parts_for(const char * kernel, uint32_t items, int graph_nodes) {
    const uint32_t decode_parts = (graph_nodes > 0 && graph_nodes <= 64) ? 16u : 8u;
    uint32_t       parts        = std::min<uint32_t>(24u, decode_parts);
    if (parts > items) {
        parts = items;
    }
    if (parts == 0) {
        parts = 1;
    }
    if (std::strncmp(kernel, "ggml_gemv", 9) != 0) {
        const uint32_t fit = items / 8u;
        if (fit < parts) {
            parts = fit > 0 ? fit : 1u;
        }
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

double min_of(std::vector<double> v) {
    return v.empty() ? 0.0 : *std::min_element(v.begin(), v.end());
}

bool chain_run(launcher & l, const gaudi_launch_desc & q, const gaudi_launch_desc & r) {
    return l.launch(q) == 0 && l.launch(r) == 0 && l.synchronize() == 0;
}

double timed_chain(launcher & l, const gaudi_launch_desc & q, const gaudi_launch_desc & r, bool & ok) {
    const auto t0 = std::chrono::steady_clock::now();
    ok            = chain_run(l, q, r);
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

// Stage a host buffer in bounded chunks so the largest plane (the 1B LM head's
// 1.27 GiB w_q) never asks one LIN_DMA packet / host mapping for the whole
// buffer.
bool stage_h2d(hlthunk_session & sess, uint64_t va, const void * src, size_t bytes) {
    const uint8_t * p     = (const uint8_t *) src;
    const size_t    chunk = 64ull << 20;
    for (size_t off = 0; off < bytes; off += chunk) {
        const size_t n = std::min(chunk, bytes - off);
        if (!sess.copy_h2d(va + off, p + off, n)) {
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);

    const uint32_t runs = env_u32("Q8XP_RUNS", 30);
    const uint32_t warm = env_u32("Q8XP_WARMUP", 10);

    // The cell sets its own knob and nothing else (env_writer is the only
    // in-process writer the backend's env snapshot sees).
    env_writer::setenv("GGML_GAUDI_Q8_XP", "1", 1);

    // Skip before touching hlthunk when the device node is absent (host runs).
    if (access("/dev/accel/accel0", F_OK) != 0) {
        std::printf("[H1462 Q8 XP CELL] SKIP no /dev/accel/accel0 (no device)\n");
        return 0;
    }
    if (!gaudi_hlthunk_load()) {
        std::printf("[H1462 Q8 XP CELL] SKIP no hlthunk library (no device)\n");
        return 0;
    }
    if (gaudi_hlthunk_is_stub()) {
        std::printf("[H1462 Q8 XP CELL] SKIP card-only cell on the stub (no device)\n");
        return 0;
    }
    std::unique_ptr<launcher> l{ create_launcher(launch_mode::HLTHUNK) };
    if (l == nullptr) {
        std::printf("[H1462 Q8 XP CELL] SKIP no hlthunk launcher (no device)\n");
        return 0;
    }
    const int fd = l->device_fd();
    if (fd < 0) {
        std::printf("[H1462 Q8 XP CELL] SKIP no device fd\n");
        return 0;
    }
    hlthunk_session & sess = gaudi_session_for_fd(fd);
    if (!sess.ok()) {
        std::printf("[H1462 Q8 XP CELL] SKIP no device session\n");
        return 0;
    }

    // Attribution: upload the four kernels through the session's loader cache
    // and name every loaded object (name, loaded flag, byte size, device VA).
    kernel_loader &       loader = gaudi_kernel_loader_for(sess);
    const loaded_kernel * ksq    = loader.get(kShipQuant);
    const loaded_kernel * ksg    = loader.get(kShipGemv);
    const loaded_kernel * kxq    = loader.get(kXpQuant);
    const loaded_kernel * kxg    = loader.get(kXpGemv);
    std::printf("[H1462 Q8 XP CELL] kernels ship_quant=%s loaded=%d size=%u addr=0x%llx "
                "ship_gemv=%s loaded=%d size=%u addr=0x%llx "
                "xp_quant=%s loaded=%d size=%u addr=0x%llx "
                "xp_gemv=%s loaded=%d size=%u addr=0x%llx\n",
                kShipQuant, ksq != nullptr ? 1 : 0, ksq != nullptr ? ksq->size : 0u,
                (unsigned long long) (ksq != nullptr ? ksq->device_addr : 0ull),
                kShipGemv, ksg != nullptr ? 1 : 0, ksg != nullptr ? ksg->size : 0u,
                (unsigned long long) (ksg != nullptr ? ksg->device_addr : 0ull),
                kXpQuant, kxq != nullptr ? 1 : 0, kxq != nullptr ? kxq->size : 0u,
                (unsigned long long) (kxq != nullptr ? kxq->device_addr : 0ull),
                kXpGemv, kxg != nullptr ? 1 : 0, kxg != nullptr ? kxg->size : 0u,
                (unsigned long long) (kxg != nullptr ? kxg->device_addr : 0ull));
    if (ksq == nullptr || ksg == nullptr || kxq == nullptr || kxg == nullptr) {
        std::printf("[H1462 Q8 XP CELL] FAIL kernel ELF not loaded (ship_quant=%d ship_gemv=%d xp_quant=%d xp_gemv=%d)\n",
                    ksq != nullptr ? 1 : 0, ksg != nullptr ? 1 : 0, kxq != nullptr ? 1 : 0,
                    kxg != nullptr ? 1 : 0);
        return 1;
    }

    // One device scratch arena sized for the largest budget-eligible shape;
    // every row carves its buffers out of it.
    uint64_t max_need = 0;
    for (const shape_desc & sh : kShapes) {
        const shape_sizes s = sizes_of(sh.K, sh.N);
        if (s.total <= kDevBudgetBytes && (s.wq_bytes + s.wd_bytes) <= kHostBudgetBytes) {
            max_need = std::max(max_need, s.total);
        }
    }
    if (max_need == 0) {
        std::printf("[H1462 Q8 XP CELL] SKIP no shape fits the cell budget (dev=%llu host=%llu)\n",
                    (unsigned long long) kDevBudgetBytes, (unsigned long long) kHostBudgetBytes);
        return 0;
    }
    const uint64_t base = l->scratch((size_t) max_need);
    if (base == 0) {
        std::printf("[H1462 Q8 XP CELL] FAIL scratch max_need=%llu\n", (unsigned long long) max_need);
        return 1;
    }
    std::printf("[H1462 Q8 XP CELL] scratch base=0x%llx need=%llu budget_dev=%llu budget_host=%llu "
                "partition_policy=decode_parts(graph_nodes<=64?16:8);sram_parts=24assumed;quant_S13_floor=8items/part;gemv_exempt\n",
                (unsigned long long) base, (unsigned long long) max_need,
                (unsigned long long) kDevBudgetBytes, (unsigned long long) kHostBudgetBytes);

    bool any_fail = false;
    for (const shape_desc & sh : kShapes) {
        const uint32_t K     = sh.K;
        const uint32_t N     = sh.N;
        const uint32_t nb    = K / 32u;
        const uint32_t n_pad = round_up256(N);
        const shape_sizes sz = sizes_of(K, N);
        const uint64_t host_need = sz.wq_bytes + sz.wd_bytes;

        if (sz.total > kDevBudgetBytes || host_need > kHostBudgetBytes) {
            std::printf("[H1462 Q8 XP CELL] shape=%s model=%s K=%u N=%u n_pad=%u nb=%u graph_nodes=%d "
                        "SKIP reason=cell_memory_budget dev_need=%llu dev_budget=%llu host_need=%llu host_budget=%llu\n",
                        sh.name, sh.model, K, N, n_pad, nb, sh.graph_nodes,
                        (unsigned long long) sz.total, (unsigned long long) kDevBudgetBytes,
                        (unsigned long long) host_need, (unsigned long long) kHostBudgetBytes);
            continue;
        }
        const layout lo = carve(base, K, N);

        // ---- host fixture: packed natural Q8_0 weight plane + f32 activation ----
        std::vector<uint8_t>  wq((size_t) sz.wq_bytes, 0);
        std::vector<uint16_t> wd((size_t) sz.wd_bytes / 2u, 0);
        std::vector<float>    x((size_t) K);
        try {
            uint32_t seed = 0x58505831u ^ (K * 131u + N * 17u);
            // Weight plane exactly as q8_0_repack_host writes it for a
            // logical Q8_0 tensor whose rows >= N are zero: row r of 256-row
            // block blk sits at pos = 4*(loc&63)+2*((loc>>7)&1)+((loc>>6)&1)
            // of each 256-row byte window, ordered (k, n_pad); scales are fp16
            // in natural row order (b, n_pad).
            for (uint32_t row = 0; row < N; row++) {
                const uint32_t blk = row / 256u;
                const uint32_t loc = row % 256u;
                const uint32_t pos = 4u * (loc & 63u) + 2u * ((loc >> 7) & 1u) + ((loc >> 6) & 1u);
                for (uint32_t b = 0; b < nb; b++) {
                    wd[(size_t) b * n_pad + row] = scale_half(seed);
                    for (uint32_t kk = 0; kk < 32u; kk++) {
                        wq[(size_t) (b * 32u + kk) * n_pad + blk * 256u + pos] =
                            (uint8_t) (int8_t) ((int) (lcg_next(seed) % 121u) - 60);
                    }
                }
            }
            // Non-periodic f32 activation; one all-zero block (amax 0 ->
            // scale 0, codes 0) when the shape has a block to spare.
            for (uint32_t i = 0; i < K; i++) {
                const uint32_t r   = lcg_next(seed);
                const float    u   = ((float) (r >> 8) / (float) (1u << 24) - 0.5f) * 2.0f;
                const float    mag = (float) (1 + (i % 7u)) * (float) (1 + ((i / 32u) % 5u));
                x[i]               = u * mag;
            }
            if (nb >= 3) {
                for (uint32_t i = 32; i < 64; i++) {
                    x[i] = 0.0f;
                }
            }
        } catch (const std::bad_alloc &) {
            std::printf("[H1462 Q8 XP CELL] shape=%s model=%s K=%u N=%u n_pad=%u nb=%u graph_nodes=%d "
                        "SKIP reason=host_allocation_failed host_need=%llu host_budget=%llu\n",
                        sh.name, sh.model, K, N, n_pad, nb, sh.graph_nodes,
                        (unsigned long long) host_need, (unsigned long long) kHostBudgetBytes);
            continue;
        }

        // Launcher graph size for the partition policy (product graph shape).
        l->graph_begin(sh.graph_nodes);

        // ---- descriptors (the production dense route's geometry) ----
        gaudi_launch_desc ship_q = {};
        ship_q.kernel_name       = kShipQuant;
        ship_q.index_space[0]    = (nb + 7u) / 8u;
        ship_q.index_space[1]    = 1u;
        ship_q.n_tok             = 1u;
        ship_q.tensors[0]        = { lo.x, { K, 1, 0, 0, 0 }, 4, { 1, K, 0, 0, 0 } };
        ship_q.tensors[1]        = { lo.xq_ship, { K, 1, 0, 0, 0 }, 1, { 1, K, 0, 0, 0 } };
        ship_q.tensors[2]        = { lo.xd_ship, { nb, 1, 0, 0, 0 }, 4, { 1, nb, 0, 0, 0 } };
        ship_q.n_inputs          = 1;
        ship_q.n_outputs         = 2;

        gaudi_launch_desc ship_r = {};
        ship_r.kernel_name       = kShipGemv;
        ship_r.index_space[0]    = n_pad / 256u;
        ship_r.index_space[1]    = 1u;
        ship_r.n_tok             = 1u;
        ship_r.tensors[0]        = { lo.xq_ship, { K, 1, 0, 0, 0 }, 1, { 1, K, 0, 0, 0 } };
        ship_r.tensors[1]        = { lo.xd_ship, { nb, 1, 0, 0, 0 }, 4, { 1, nb, 0, 0, 0 } };
        ship_r.tensors[2]        = { lo.wq, { n_pad * K, 0, 0, 0, 0 }, 1, { 1, 0, 0, 0, 0 } };
        ship_r.tensors[3]        = { lo.wd, { n_pad, nb, 0, 0, 0 }, 2, { 1, n_pad, 0, 0, 0 } };
        ship_r.tensors[4]        = { lo.out_ship, { N, 1, 0, 0, 0 }, 4, { 1, N, 0, 0, 0 } };
        ship_r.n_inputs          = 4;
        ship_r.n_outputs         = 1;

        gaudi_launch_desc xp_q = {};
        xp_q.kernel_name       = kXpQuant;
        xp_q.index_space[0]    = (nb + 7u) / 8u;
        xp_q.index_space[1]    = 1u;
        xp_q.n_tok             = 1u;
        xp_q.tensors[0]        = { lo.x, { K, 1, 0, 0, 0 }, 4, { 1, K, 0, 0, 0 } };
        xp_q.tensors[1]        = { lo.xq_xp, { K, 1, 0, 0, 0 }, 1, { 1, K, 0, 0, 0 } };
        xp_q.tensors[2]        = { lo.xd_xp, { nb, 1, 0, 0, 0 }, 4, { 1, nb, 0, 0, 0 } };
        xp_q.tensors[3]        = { lo.xpack, { nb * 1024u, 1, 0, 0, 0 }, 1, { 1, nb * 1024u, 0, 0, 0 } };
        xp_q.n_inputs          = 1;
        xp_q.n_outputs         = 3;

        gaudi_launch_desc xp_r = {};
        xp_r.kernel_name       = kXpGemv;
        xp_r.index_space[0]    = n_pad / 256u;
        xp_r.index_space[1]    = 1u;
        xp_r.n_tok             = 1u;
        xp_r.tensors[0]        = { lo.xq_xp, { K, 1, 0, 0, 0 }, 1, { 1, K, 0, 0, 0 } };
        xp_r.tensors[1]        = { lo.xd_xp, { nb, 1, 0, 0, 0 }, 4, { 1, nb, 0, 0, 0 } };
        xp_r.tensors[2]        = { lo.xpack, { nb * 1024u, 1, 0, 0, 0 }, 1, { 1, nb * 1024u, 0, 0, 0 } };
        xp_r.tensors[3]        = { lo.wq, { n_pad * K, 0, 0, 0, 0 }, 1, { 1, 0, 0, 0, 0 } };
        xp_r.tensors[4]        = { lo.wd, { n_pad, nb, 0, 0, 0 }, 2, { 1, n_pad, 0, 0, 0 } };
        xp_r.tensors[5]        = { lo.out_xp, { N, 1, 0, 0, 0 }, 4, { 1, N, 0, 0, 0 } };
        xp_r.n_inputs          = 5;
        xp_r.n_outputs         = 1;

        // ---- staging: weights, activation, sentinel outputs/activation planes ----
        std::vector<int8_t> xq_init((size_t) K, (int8_t) 0xA5);
        std::vector<float>  xd_init((size_t) nb, -777.0f);
        std::vector<int8_t> xp_init((size_t) nb * 1024u, (int8_t) 0x5A);
        std::vector<float>  out_init((size_t) N, -777.0f);
        const bool staged =
            stage_h2d(sess, lo.wq, wq.data(), (size_t) sz.wq_bytes) &&
            stage_h2d(sess, lo.wd, wd.data(), (size_t) sz.wd_bytes) &&
            stage_h2d(sess, lo.x, x.data(), (size_t) sz.x_bytes) &&
            stage_h2d(sess, lo.xq_ship, xq_init.data(), (size_t) sz.xq_bytes) &&
            stage_h2d(sess, lo.xd_ship, xd_init.data(), (size_t) sz.xd_bytes) &&
            stage_h2d(sess, lo.out_ship, out_init.data(), (size_t) sz.out_bytes) &&
            stage_h2d(sess, lo.xq_xp, xq_init.data(), (size_t) sz.xq_bytes) &&
            stage_h2d(sess, lo.xd_xp, xd_init.data(), (size_t) sz.xd_bytes) &&
            stage_h2d(sess, lo.xpack, xp_init.data(), (size_t) sz.xpack_bytes) &&
            stage_h2d(sess, lo.out_xp, out_init.data(), (size_t) sz.out_bytes) &&
            l->synchronize() == 0;
        if (!staged) {
            std::printf("[H1462 Q8 XP CELL] shape=%s model=%s K=%u N=%u FAIL stage=staging\n",
                        sh.name, sh.model, K, N);
            return 1;
        }

        // ---- correctness: one run per chain, bitwise outputs + x_q/x_d bytes ----
        if (!chain_run(*l, ship_q, ship_r) || !chain_run(*l, xp_q, xp_r)) {
            std::printf("[H1462 Q8 XP CELL] shape=%s model=%s K=%u N=%u FAIL stage=correctness_launch\n",
                        sh.name, sh.model, K, N);
            return 1;
        }
        std::vector<int8_t> xq_ship_h((size_t) K), xq_xp_h((size_t) K);
        std::vector<float>  xd_ship_h((size_t) nb), xd_xp_h((size_t) nb);
        std::vector<float>  out_ship_h((size_t) N), out_xp_h((size_t) N);
        if (!sess.copy_d2h(xq_ship_h.data(), lo.xq_ship, (size_t) sz.xq_bytes) ||
            !sess.copy_d2h(xd_ship_h.data(), lo.xd_ship, (size_t) sz.xd_bytes) ||
            !sess.copy_d2h(out_ship_h.data(), lo.out_ship, (size_t) sz.out_bytes) ||
            !sess.copy_d2h(xq_xp_h.data(), lo.xq_xp, (size_t) sz.xq_bytes) ||
            !sess.copy_d2h(xd_xp_h.data(), lo.xd_xp, (size_t) sz.xd_bytes) ||
            !sess.copy_d2h(out_xp_h.data(), lo.out_xp, (size_t) sz.out_bytes)) {
            std::printf("[H1462 Q8 XP CELL] shape=%s model=%s K=%u N=%u FAIL stage=correctness_readback\n",
                        sh.name, sh.model, K, N);
            return 1;
        }
        size_t xq_mism = 0, xd_mism = 0, out_mism = 0;
        for (size_t i = 0; i < (size_t) K; i++) {
            if (xq_ship_h[i] != xq_xp_h[i]) {
                xq_mism++;
            }
        }
        for (size_t i = 0; i < (size_t) nb * 4u; i++) {
            if (((const uint8_t *) xd_ship_h.data())[i] != ((const uint8_t *) xd_xp_h.data())[i]) {
                xd_mism++;
            }
        }
        for (size_t i = 0; i < (size_t) N; i++) {
            if (std::memcmp(&out_ship_h[i], &out_xp_h[i], sizeof(float)) != 0) {
                out_mism++;
            }
        }
        const size_t mismatches = xq_mism + xd_mism + out_mism;
        const bool   gate_ok    = mismatches == 0;

        // ---- timing: each chain as a whole, producer + reader, submit to wait ----
        bool launch_ok = true;
        for (uint32_t i = 0; i < warm && launch_ok; i++) {
            launch_ok = chain_run(*l, ship_q, ship_r) && chain_run(*l, xp_q, xp_r);
        }
        if (!launch_ok) {
            std::printf("[H1462 Q8 XP CELL] shape=%s model=%s K=%u N=%u FAIL stage=warmup\n",
                        sh.name, sh.model, K, N);
            return 1;
        }
        std::vector<double> ship_us((size_t) runs), xp_us((size_t) runs);
        for (uint32_t i = 0; i < runs; i++) {
            ship_us[i] = timed_chain(*l, ship_q, ship_r, launch_ok);
            if (!launch_ok) {
                break;
            }
            xp_us[i] = timed_chain(*l, xp_q, xp_r, launch_ok);
            if (!launch_ok) {
                break;
            }
        }
        if (!launch_ok || runs == 0) {
            std::printf("[H1462 Q8 XP CELL] shape=%s model=%s K=%u N=%u FAIL stage=timed_launch runs=%u\n",
                        sh.name, sh.model, K, N, runs);
            return 1;
        }
        const double ship_med = median_of(ship_us);
        const double xp_med   = median_of(xp_us);
        const double saving   = ship_med - xp_med;

        const uint32_t q_items = (nb + 7u) / 8u;
        const uint32_t r_items = n_pad / 256u;
        const part_info sqp = parts_for(kShipQuant, q_items, sh.graph_nodes);
        const part_info srp = parts_for(kShipGemv, r_items, sh.graph_nodes);
        const part_info xqp = parts_for(kXpQuant, q_items, sh.graph_nodes);
        const part_info xrp = parts_for(kXpGemv, r_items, sh.graph_nodes);

        if (!gate_ok) {
            any_fail = true;
        }
        std::printf(
            "[H1462 Q8 XP CELL] shape=%s model=%s K=%u N=%u n_pad=%u nb=%u graph_nodes=%d runs=%u warmup=%u "
            "shipq_items=%u shipq_parts=%u shipr_items=%u shipr_parts=%u "
            "xpq_items=%u xpq_parts=%u xpr_items=%u xpr_parts=%u "
            "ship_chain_med_us=%.2f ship_chain_min_us=%.2f xp_chain_med_us=%.2f xp_chain_min_us=%.2f "
            "saving_us=%.2f values=%u mismatches=%zu out_mismatches=%zu xq_bytes=%u xq_mismatches=%zu "
            "xd_bytes=%u xd_mismatches=%zu gate=%s ship_kernels=%s+%s xp_kernels=%s+%s\n",
            sh.name, sh.model, K, N, n_pad, nb, sh.graph_nodes, runs, warm,
            sqp.items, sqp.parts, srp.items, srp.parts, xqp.items, xqp.parts, xrp.items, xrp.parts,
            ship_med, min_of(ship_us), xp_med, min_of(xp_us), saving, N, mismatches, out_mism,
            K, xq_mism, (uint32_t) (nb * 4u), xd_mism, gate_ok ? "PASS" : "FAIL",
            kShipQuant, kShipGemv, kXpQuant, kXpGemv);
    }

    // ---- falsifier inputs (no decision): per-model coverage and required saving ----
    // 1B covered total 49 launches; 27B covered total 337 launches if K/V pair
    // (369 if they do not; the cell cannot see pair names). Required saving is
    // the Item 0 2 % token bar: 2.75 us (1B) / 4.12 us (27B paired) per covered
    // launch.
    auto summarize = [](const char * model, uint32_t total_covered, uint32_t unpaired_total, double required_us,
                        const char * omitted) {
        uint32_t measured = 0;
        for (const shape_desc & sh : kShapes) {
            if (std::strcmp(sh.model, model) == 0) {
                measured += sh.launches;
            }
        }
        std::printf("[H1462 Q8 XP CELL] summary model=%s required_saving_us=%.2f covered_shapes=", model,
                    required_us);
        bool first = true;
        for (const shape_desc & sh : kShapes) {
            if (std::strcmp(sh.model, model) == 0) {
                if (!first) {
                    std::printf(",");
                }
                std::printf("%ux%u:%u", sh.K, sh.N, sh.launches);
                first = false;
            }
        }
        std::printf(" measured_covered_launches=%u total_covered_launches=%u share=%.4f",
                    measured, total_covered,
                    total_covered != 0 ? (double) measured / (double) total_covered : 0.0);
        if (unpaired_total != total_covered) {
            std::printf(" unpaired_total=%u unpaired_share=%.4f", unpaired_total,
                        unpaired_total != 0 ? (double) measured / (double) unpaired_total : 0.0);
        }
        if (omitted != nullptr) {
            std::printf(" omitted_shapes=%s", omitted);
        }
        std::printf("\n");
    };
    summarize("1b", 49, 49, 2.75, nullptr);
    summarize("27b", 337, 369, 4.12, "5120x12288:16");

    l.reset();
    return any_fail ? 1 : 0;
}
