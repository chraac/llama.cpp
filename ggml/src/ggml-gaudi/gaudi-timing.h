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

struct timing {
    struct bucket {
        double us = 0.0;
        size_t n  = 0;
    };

    static bool enabled() {
        static const bool e = [] {
            const char * v = getenv("GGML_GAUDI_LAUNCH_TIMING");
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
    // D6 census: activation quantizers issued, and GEMVs that reused a cached
    // quantized activation instead. 112 -> 64 launches/token is the item's
    // headline; a hit that is not followed by a launch is the whole saving.
    size_t quant_launches = 0;
    size_t quant_hits     = 0;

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
        fflush(stderr);
    }
};

// RAII accumulator. The call COUNTER is always incremented (a load + an
// increment — negligible, and it lets tests assert an ioctl stays out of the
// steady-state launch path); time only accumulates under the knob.
class scoped_timing {
  public:
    explicit scoped_timing(timing::bucket & b) : bucket_(b), active_(timing::enabled()) {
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
