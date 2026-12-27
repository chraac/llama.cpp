/*
 * Copyright (c) 2023-2026 The ggml authors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

// gaudi-timing.h — where the per-launch time actually goes (catalogue S4/S5).
//
// The H4 launch floor is ~400-500 us/launch (h4-oracle-notes §3): a 700 us
// six-TPC launch at N=K=4096 against ~230 us of TPC work. The candidates are
// the host build (~2 KB CB per partition), the staging LIN_DMA round trip
// (host map + submit + wait + unmap), and the compute CS round trip. This
// header accumulates them so the fix targets the measured term instead of the
// assumed one. Off by default: with GGML_GAUDI_LAUNCH_TIMING unset every
// scoped_timing is a no-op.
//
// GGML_GAUDI_LAUNCH_TIMING=1 reports at launcher teardown / debug_dump.

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace ggml::gaudi {

// gaudi-ops.cpp: the typed env reader (records the knob for the one
// `[gaudi-knobs]` census line). Declared here so this header reads its knob
// through the registry without dragging gaudi-ops.h in.
const char * knob_getenv(const char * name);

struct timing {
    struct bucket {
        double us = 0.0;
        size_t n  = 0;
    };

    static bool enabled() {
        static const bool e = [] {
            const char * v = knob_getenv("GGML_GAUDI_LAUNCH_TIMING");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        return e;
    }

    static timing & get() {
        static timing t;
        return t;
    }

    // cost centres, one per statement the launcher can change independently
    bucket build;     // host: tpc::build_program for every partition
    bucket stage;     // whole staging DMA round trip (map + LIN_DMA CS + wait + unmap)
    bucket compute;   // compute CS submit + wait
    // session-level attribution (a launch touches both CSs)
    bucket host_map;  // hlthunk_host_memory_map
    bucket unmap;     // hlthunk_memory_unmap
    bucket submit;    // hlthunk_command_submission
    bucket wait;      // hlthunk_wait_for_cs
    // who actually unmaps (h4-notes §25.6): the three sites that can
    bucket unmap_cb;    // free_cb: a command-buffer lifetime ended
    bucket unmap_stage; // staging_free: a staging buffer lifetime ended
    bucket unmap_copy;  // copy_h2d_direct: per 64 KB chunk
    bucket unmap_d2h;   // copy_d2h_direct: the host side of a readback

    // host<->device byte volume (h955). Incremented UNCONDITIONALLY at every
    // copy site -- two adds on a path that already pays a CS round trip -- even
    // though only GGML_GAUDI_LAUNCH_TIMING prints it, and kept per site because
    // a counter that covers one variant and misses another prices a partial
    // number as if it were the whole. `stage` is the batch program image (a
    // LIN_DMA of CB/mailbox pointers), NOT tensor data, so it is reported apart
    // from the tensor totals and never folded into them.
    struct bytes_bucket {
        size_t copies = 0;
        size_t bytes  = 0;
        void   add(size_t b) {
            copies++;
            bytes += b;
        }
    };
    bytes_bucket h2d_copy;    // hlthunk_session::copy_h2d      (bounce / host-map / scal route)
    bytes_bucket h2d_direct;  // hlthunk_session::copy_h2d_direct (+ _chunked, _cg)
    bytes_bucket h2d_stage;   // staging_upload*: the program image, not tensor data
    bytes_bucket d2h_copy;    // hlthunk_session::copy_d2h      (bounce / host-map / scal route)
    bytes_bucket d2h_direct;  // hlthunk_session::copy_d2h_direct
    size_t       seen_d2h_ = 0;  // dump_copy_delta snapshot of the totals above
    size_t       seen_h2d_ = 0;
    bool         delta_seeded_ = false;

    size_t launches = 0;
    // h1407: the MoE candidate-A cost centres (MUL_MAT_ID / ADD_ID dispatch).
    // The entry synchronize() drains whatever is in flight before the host
    // grouping reads ids (or reuses host-written scratch), the read bucket is
    // the ids D2H itself, and the exit synchronize() drains this op's launches
    // so the shared scratch slots are free for the next op. Always counted;
    // timed only under GGML_GAUDI_LAUNCH_TIMING.
    bucket moe_ids_sync;  // entry synchronize
    bucket moe_ids_read;  // ids host read-back / staging copies
    bucket moe_sync;      // exit synchronize
    // h1410: host-path breakdown of one MUL_MAT_ID op (always counted;
    // timed under GGML_GAUDI_LAUNCH_TIMING). moe_op is the whole op, the
    // others are its named parts, and the size counters give the per-op
    // launch / chunk / pass census the parts are divided by.
    bucket moe_op;       // whole op body
    bucket moe_upload;   // index / scale staging + h2d uploads
    bucket moe_gather;   // gather launch call
    bucket moe_route;    // per-expert dense route call (incl. its pass flushes)
    bucket moe_scatter;  // scatter launch call
    bucket moe_zero;     // skipped-slot zeroing
    size_t moe_ops        = 0;
    size_t moe_chunks     = 0;
    size_t moe_gather_n   = 0;
    size_t moe_scatter_n  = 0;
    size_t moe_passes     = 0;
    size_t moe_ops_passes = 0;
    size_t moe_ops_gather = 0;
    size_t moe_ops_scatter = 0;
    // D6 census: activation quantizers issued, and GEMVs that reused a cached
    // quantized activation instead. 112 -> 64 launches/token is the item's
    // headline; a hit that is not followed by a launch is the whole saving.
    size_t quant_launches = 0;
    size_t quant_hits     = 0;
    // h1353: q4 decode GEMVs that took the fused quantizer + GEMV route
    // (GGML_GAUDI_Q4_FUSE_KMAX): one launch, no quantizer launch counted above.
    size_t fused_launches = 0;

    // h1044: why each D6 miss happened. The census above says a token launches
    // 65.3 quantizers, 48.3 of them served from the cache and 17.1 not; h1034
    // a 2-entry cache recovered none of the 17.1, so the re-miss is not
    // capacity and its cause has to be named. Every miss is classified at the
    // quantize call site (gaudi-ops.cpp) into exactly one of:
    //   (a) different key: the cache held a live plane for THIS tensor but the
    //       key (k / n_tok / affine) differs;
    //   (b) tensor identity: no live plane for this tensor -- the per-graph
    //       reset fired (cache empty) or the entry is a different tensor
    //       object (a re-allocated node);
    //   (c) cache off: quant_cache_on() is false (GGML_GAUDI_D6=0), so the
    //       gate, not the key, is why nothing was reused (the only "bypassed"
    //       case -- every counted quantizer is this one call site);
    //   (d) other: a miss the three above do not explain (should stay 0).
    // Each class keeps its count and one example: the requested (k, n_tok,
    // affine), plus, when a live record existed at miss time, that record's
    // key (the different key / different tensor it collided with).
    struct quant_miss_class {
        size_t   n            = 0;
        size_t   empty_n      = 0;      // of `n`, how many saw an empty cache (cold/reset)
        bool     have_example = false;
        bool     empty        = true;   // no live record at miss time (cold / reset)
        uint32_t k            = 0;      // requested key
        uint32_t n_tok        = 0;
        bool     affine       = false;
        uint32_t held_k       = 0;      // the different held record, if any
        uint32_t held_n_tok   = 0;
        bool     held_affine  = false;
    };
    quant_miss_class qmiss_diff_key;   // (a) same tensor, different key
    quant_miss_class qmiss_identity;   // (b) empty/reset or a different tensor
    quant_miss_class qmiss_cache_off;  // (c) GGML_GAUDI_D6=0 (gate, not key)
    quant_miss_class qmiss_other;      // (d) unexplained (should be 0)

    // cls: 0 (a), 1 (b), 2 (c), 3 (d). `empty`/`held_*` describe the cache
    // state the miss saw. Incremented unconditionally (like quant_hits) so the
    // counts stay coherent whether or not the timing print is on.
    void note_quant_miss(int cls, uint32_t k, uint32_t n_tok, bool affine, bool empty, uint32_t held_k,
                         uint32_t held_n_tok, bool held_affine) {
        quant_miss_class & c = cls == 0   ? qmiss_diff_key
                               : cls == 1 ? qmiss_identity
                               : cls == 2 ? qmiss_cache_off
                                          : qmiss_other;
        c.n++;
        if (empty) {
            c.empty_n++;
        }
        if (!c.have_example) {
            c.have_example = true;
            c.empty        = empty;
            c.k            = k;
            c.n_tok        = n_tok;
            c.affine       = affine;
            c.held_k       = held_k;
            c.held_n_tok   = held_n_tok;
            c.held_affine  = held_affine;
        }
    }

    // a bring-up rung sizes its tensors through the same session (hundreds of
    // MB of setup copies), so drop the setup counts before timing launches
    void reset() { *this = timing{}; }

    // h955: the copy bytes paid since the previous call, printed only when they
    // moved. The launcher calls this at every graph entry, so the interval is
    // the gap the previous graph opened -- where the decode copies live -- and
    // one token's volume is the sum of its graph lines. This is the per-token
    // reading of the same counters: the totals in dump() are process-wide and
    // are dominated by the model load (h902: 30.0 GB h2d + 15.2 GB d2h over a
    // whole run against 6.2 MiB d2h per decode token).
    void dump_copy_delta(const char * tag) {
        if (!enabled()) {
            return;
        }
        const size_t d2h = d2h_copy.bytes + d2h_direct.bytes;
        const size_t h2d = h2d_copy.bytes + h2d_direct.bytes + h2d_stage.bytes;
        if (!delta_seeded_) {
            // the first graph entry: everything up to here is the model load,
            // not a gap. Seed silently so no token's sum carries it.
            seen_d2h_     = d2h;
            seen_h2d_     = h2d;
            delta_seeded_ = true;
            return;
        }
        if (d2h == seen_d2h_ && h2d == seen_h2d_) {
            return;  // a gap that copied nothing stays silent
        }
        fprintf(stderr, "[gaudi-copy] %s: d2h +%zu B, h2d +%zu B\n", tag, d2h - seen_d2h_,
                h2d - seen_h2d_);
        seen_d2h_ = d2h;
        seen_h2d_ = h2d;
    }

    static void line(const char * name, const bucket & b, size_t launches) {
        const double per = launches != 0 ? b.us / (double) launches : 0.0;
        const double each = b.n != 0 ? b.us / (double) b.n : 0.0;
        fprintf(stderr, "[gaudi-timing] %-8s %9.1f us/launch (%8.1f us/call, %zu calls)\n", name, per,
                each, b.n);
    }

    // h1044: one line per miss class -- count plus its one (k, n_tok, affine)
    // example, and, when a live record existed, the key it collided with.
    static void quant_miss_line(const char * name, const quant_miss_class & c) {
        if (c.n == 0 || !c.have_example) {
            fprintf(stderr, "[gaudi-timing] ---   %s: %zu\n", name, c.n);
        } else if (c.empty) {
            fprintf(stderr,
                    "[gaudi-timing] ---   %s: %zu  e.g. k %u n_tok %u affine %d (cache was empty)\n",
                    name, c.n, c.k, c.n_tok, (int) c.affine);
        } else {
            fprintf(stderr,
                    "[gaudi-timing] ---   %s: %zu  e.g. k %u n_tok %u affine %d "
                    "(held k %u n_tok %u affine %d)\n",
                    name, c.n, c.k, c.n_tok, (int) c.affine, c.held_k, c.held_n_tok,
                    (int) c.held_affine);
        }
    }

    void dump(const char * tag) const {
        if (!enabled() || launches == 0) {
            return;
        }
        fprintf(stderr, "[gaudi-timing] --- %s: %zu launches ---\n", tag, launches);
        line("build", build, launches);
        line("stage", stage, launches);
        line("compute", compute, launches);
        line("host_map", host_map, launches);
        line("unmap", unmap, launches);
        line("submit", submit, launches);
        line("wait", wait, launches);
        line("unmap_cb", unmap_cb, launches);
        line("unmap_stg", unmap_stage, launches);
        line("unmap_cpy", unmap_copy, launches);
        line("unmap_d2h", unmap_d2h, launches);
        // h955: the copy volume, and the per-site split that makes it complete
        // (the totals are the sum of the sites, never a separate counter). The
        // d2h/h2d totals exclude `stage`: that DMA moves the program image.
        fprintf(stderr,
                "[gaudi-timing] --- copy bytes: d2h %zu in %zu copies, h2d %zu in %zu copies ---\n",
                d2h_copy.bytes + d2h_direct.bytes, d2h_copy.copies + d2h_direct.copies,
                h2d_copy.bytes + h2d_direct.bytes, h2d_copy.copies + h2d_direct.copies);
        fprintf(stderr,
                "[gaudi-timing] --- copy sites: d2h copy %zu B/%zu, direct %zu B/%zu;"
                " h2d copy %zu B/%zu, direct %zu B/%zu; stage %zu B/%zu ---\n",
                d2h_copy.bytes, d2h_copy.copies, d2h_direct.bytes, d2h_direct.copies,
                h2d_copy.bytes, h2d_copy.copies, h2d_direct.bytes, h2d_direct.copies,
                h2d_stage.bytes, h2d_stage.copies);
        // D6 census: quantizer launches, and the GEMVs that skipped one
        fprintf(stderr, "[gaudi-timing] --- quantize: %zu launches, %zu hits ---\n", quant_launches,
                quant_hits);
        if (fused_launches != 0) {
            fprintf(stderr, "[gaudi-timing] --- fused q4 gemv: %zu launches ---\n", fused_launches);
        }
        if (moe_ops != 0) {
            const double ops = (double) moe_ops;
            auto         per = [&](const bucket & b) { return b.us / ops; };
            fprintf(stderr,
                    "[gaudi-timing] --- moe op: %zu ops, %.2f us/op (chunks/op %.2f, passes/op %.2f, "
                    "gathers/op %.2f, scatters/op %.2f) | entry_sync %.2f, read %.2f, upload %.2f, "
                    "gather %.2f, route %.2f, scatter %.2f, zero %.2f, exit_sync %.2f us/op ---\n",
                    moe_ops, per(moe_op), (double) moe_chunks / ops, (double) moe_passes / ops,
                    (double) moe_gather_n / ops, (double) moe_scatter_n / ops, per(moe_ids_sync),
                    per(moe_ids_read), per(moe_upload), per(moe_gather), per(moe_route), per(moe_scatter),
                    per(moe_zero), per(moe_sync));
        }
        if (moe_ids_sync.n + moe_ids_read.n + moe_sync.n != 0) {
            const double e_us = moe_ids_sync.n != 0 ? moe_ids_sync.us / (double) moe_ids_sync.n : 0.0;
            const double r_us = moe_ids_read.n != 0 ? moe_ids_read.us / (double) moe_ids_read.n : 0.0;
            const double x_us = moe_sync.n != 0 ? moe_sync.us / (double) moe_sync.n : 0.0;
            fprintf(stderr,
                    "[gaudi-timing] --- moe ids: entry_sync %zu calls %.2f us/call, %s %.2f us/call, "
                    "exit_sync %zu calls %.2f us/call ---\n",
                    moe_ids_sync.n, e_us, "read", r_us, moe_sync.n, x_us);
        }
        // h1044: the misses behind the launch count, classified -- why each
        // quantize did not reuse a cached plane. Sum of the four == launches
        // in a clean run (every counted quantizer is one miss here).
        fprintf(stderr,
                "[gaudi-timing] --- quantize misses: %zu total (a %zu diff-key, b %zu identity "
                "(%zu cold/reset, %zu other-tensor), c %zu cache-off, d %zu other) ---\n",
                qmiss_diff_key.n + qmiss_identity.n + qmiss_cache_off.n + qmiss_other.n,
                qmiss_diff_key.n, qmiss_identity.n, qmiss_identity.empty_n,
                qmiss_identity.n - qmiss_identity.empty_n, qmiss_cache_off.n, qmiss_other.n);
        quant_miss_line("(a) different key", qmiss_diff_key);
        quant_miss_line("(b) tensor identity", qmiss_identity);
        quant_miss_line("(c) cache off", qmiss_cache_off);
        quant_miss_line("(d) other", qmiss_other);
        fflush(stderr);
    }
};

// RAII accumulator. The call COUNTER is always incremented (a load + an
// increment — negligible, and it lets tests assert an ioctl stays out of the
// steady-state launch path); time only accumulates under the knob.
class scoped_timing {
  public:
    explicit scoped_timing(timing::bucket & b) : scoped_timing(b, timing::enabled()) {}
    // h1464 A8: caller passes a resolved enable flag (no per-scope static
    // access when the caller holds timing::enabled()).
    scoped_timing(timing::bucket & b, bool active) : bucket_(b), active_(active) {
        if (active_) {
            t0_ = std::chrono::steady_clock::now();
        }
    }
    scoped_timing(const scoped_timing &)             = delete;
    scoped_timing & operator=(const scoped_timing &) = delete;
    ~scoped_timing() {
        bucket_.n++;
        if (active_) {
            bucket_.us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() -
                                                                    t0_)
                              .count();
        }
    }

  private:
    timing::bucket &                      bucket_;
    bool                                  active_;
    std::chrono::steady_clock::time_point t0_{};
};

}  // namespace ggml::gaudi
