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
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

// gaudi-host-cpu-timer.h — h1136: attribute the pp16384 fill residual to CPU.
//
// h1123 reconciled the pp16384 fill to `wait + launcher + residual` and
// labelled the 22.5 s residual "CPU-side", but as a BOUND: no CPU-side timer
// existed. This header is that timer, gated by GGML_GAUDI_HOST_CPU_TIMER and
// inert (one cached branch) when the knob is unset. It emits ONE
// `[gaudi-host-cpu]` line at process exit (std::atexit) with three CPU
// quantities, all drawn from the SAME clock (getrusage user+sys):
//
//   (a) in_graph_cpu_us  -- CPU consumed inside the Gaudi backend's
//                           graph_compute (build + submit + host quantize;
//                           the device WAIT is blocking, so it adds no CPU).
//                           The matching wall span is also kept so the
//                           launcher term (wait + build + submit) can be
//                           cross-checked.
//   (b) island_cpu_us    -- CPU consumed BETWEEN two graph_compute calls, i.e.
//                           the interval h499 emits as a `gap` row: where the
//                           CPU-island attention split (ggml-gaudi.cpp:2086
//                           rejects it, so the scheduler runs it on the CPU
//                           backend) and the scheduler's own glue live. This
//                           is the SAME previous-exit->entry interval h499
//                           measures; with GGML_GAUDI_PROFILE set the summed
//                           `gap` rows must match island_wall_us.
//   (c) fill_cpu_us      -- getrusage user+sys delta from the first Gaudi
//                           graph (post model load = fill start) to process
//                           exit. Process-wide, so it sees every thread incl.
//                           the framework.
//
// The three answer the item-2 question:
//   (a)+(b)        = CPU-island + in-graph CPU (both bracketed),
//   (c)-(a)-(b)    = framework glue outside either bracket,
//   (c) vs the residual (22.5 s) = whether the residual is CPU at all.
//
// Numbers are also printed PER GRAPH (per launch): llama-bench runs a full
// warmup fill before its reps and the gaudi-timing tally is process-cumulative
// (never reset on the model path), so a fill process may carry 1 or 2 fills.
// The per-graph mean is invariant to that multiplicity; compare it to the
// per-launch residual (h1123: 956 us/launch).
//
// Traps:
//  * RUSAGE_SELF is process-cumulative -> we take DELTAS, never absolutes.
//  * CLOCK_MONOTONIC only (the wall bracket); never gettimeofday.
//  * the residual is a BOUND until h1138 measures it; do not quote 22.5 s as
//    CPU arithmetic off this header alone.

#pragma once

#include <sys/resource.h>
#include <time.h>

#include <cstdio>
#include <cstdlib>

namespace ggml::gaudi {
// gaudi-ops.cpp: the typed env reader (records the knob for the one
// `[gaudi-knobs]` census line). Declared here so this header reads its knob
// through the registry without dragging gaudi-ops.h in.
const char * knob_getenv(const char * name);
}  // namespace ggml::gaudi

namespace ggml::gaudi::hostcpu {

// Monotonic wall clock, microseconds. HOSTCPU_PLANT_MUTANT swaps in a
// deliberately-wrong clock so the card-free plant (scratch dir, never the
// backend) can prove the accuracy / monotonicity gate bites. A shipped build
// never defines it.
static inline double mono_us() {
#ifdef HOSTCPU_PLANT_MUTANT
#  if HOSTCPU_PLANT_MUTANT == 1
    // unit bug: seconds, not microseconds -- 200 ms reads as 0.0002 ms
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return double(ts.tv_sec) + double(ts.tv_nsec) / 1e9;
#  elif HOSTCPU_PLANT_MUTANT == 2
    // non-monotonic: every read lands 500 us before the previous (a step)
    static double step = 0.0;
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    const double t = double(ts.tv_sec) * 1e6 + double(ts.tv_nsec) / 1e3;
    step += 500.0;
    return t - step;
#  else
    // lossy: 5 % short -- 200 ms reads as 190 ms, outside the +/- 2 % band
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double(ts.tv_sec) * 1e6 + double(ts.tv_nsec) / 1e3) * 0.95;
#  endif
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return double(ts.tv_sec) * 1e6 + double(ts.tv_nsec) / 1e3;
#endif
}

// Process CPU (user + sys) in microseconds, cumulative. RUSAGE_SELF sums every
// thread, which is what lets (c) see the framework's glue too.
static inline double proc_cpu_us() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return (double(ru.ru_utime.tv_sec) + double(ru.ru_stime.tv_sec)) * 1e6 +
           double(ru.ru_utime.tv_usec) + double(ru.ru_stime.tv_usec);
}

struct span_acc {
    double wall_us = 0.0;   // monotonic wall (includes any blocking device wait)
    double cpu_us  = 0.0;   // getrusage delta (excludes blocking wait)
    long   n       = 0;
};

// Per-process accumulators. Function-local static => one instance per program
// (the fill is one device; a multi-device process would share the tally).
struct timer_state {
    span_acc in_graph;            // (a)
    span_acc island;              // (b)
    double   fill0_wall   = 0.0;  // fill start = first Gaudi graph
    double   fill0_cpu    = 0.0;
    double   last_wall    = 0.0;  // previous graph exit
    double   last_cpu     = 0.0;
    bool     have_fill0   = false;
    bool     have_last    = false;
    bool     registered   = false;
};

static inline timer_state & state() {
    static timer_state s;
    return s;
}

// Cached once: non-empty GGML_GAUDI_HOST_CPU_TIMER = on (compose forwards unset
// knobs as empty strings, so presence is not "enabled").
static inline bool enabled() {
    static const bool e = [] {
        const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_HOST_CPU_TIMER");
        return v != nullptr && v[0] != '\0';
    }();
    return e;
}

static inline void emit_summary() {
    timer_state & s      = state();
    const double  end_w  = mono_us();
    const double  end_c  = proc_cpu_us();
    const double  fill_w = end_w - s.fill0_wall;
    const double  fill_c = end_c - s.fill0_cpu;
    const double  glue   = fill_c - s.in_graph.cpu_us - s.island.cpu_us;
    const double  ng     = s.in_graph.n > 0 ? (double) s.in_graph.n : 1.0;
    const double  ni     = s.island.n   > 0 ? (double) s.island.n   : 1.0;
    std::fprintf(stderr,
                 "[gaudi-host-cpu] graphs=%ld gaps=%ld "
                 "fill_wall_us=%.0f fill_cpu_us=%.0f "
                 "in_graph_cpu_us=%.0f in_graph_wall_us=%.0f "
                 "island_cpu_us=%.0f island_wall_us=%.0f glue_cpu_us=%.0f "
                 "in_graph_cpu_us_per_graph=%.2f island_cpu_us_per_gap=%.2f "
                 "fill_cpu_us_per_graph=%.2f glue_cpu_us_per_graph=%.2f\n",
                 s.in_graph.n, s.island.n,
                 fill_w, fill_c,
                 s.in_graph.cpu_us, s.in_graph.wall_us,
                 s.island.cpu_us, s.island.wall_us, glue,
                 s.in_graph.cpu_us / ng, s.island.cpu_us / ni,
                 fill_c / ng, glue / ng);
    std::fflush(stderr);
}

// RAII bracket around ONE Gaudi graph_compute. Construction closes the previous
// inter-graph island interval (h499's gap) and opens the in-graph bracket; the
// destructor closes the in-graph bracket at every return path. Inert if the
// knob is off (no clock read, no syscall).
struct graph_guard {
    explicit graph_guard() : on_(enabled()) {
        if (!on_) {
            return;
        }
        timer_state & s = state();
        if (!s.registered) {
            std::atexit(emit_summary);
            s.registered = true;
        }
        const double w = mono_us();
        const double c = proc_cpu_us();
        if (!s.have_fill0) {
            s.fill0_wall = w;
            s.fill0_cpu  = c;
            s.have_fill0 = true;
        }
        if (s.have_last) {
            s.island.wall_us += w - s.last_wall;
            s.island.cpu_us  += c - s.last_cpu;
            s.island.n++;
        }
        a_wall_ = w;
        a_cpu_  = c;
    }
    ~graph_guard() {
        if (!on_) {
            return;
        }
        timer_state & s = state();
        const double w = mono_us();
        const double c = proc_cpu_us();
        s.in_graph.wall_us += w - a_wall_;
        s.in_graph.cpu_us  += c - a_cpu_;
        s.in_graph.n++;
        s.last_wall = w;
        s.last_cpu  = c;
        s.have_last = true;
    }
    graph_guard(const graph_guard &)             = delete;
    graph_guard & operator=(const graph_guard &) = delete;

  private:
    bool   on_;
    double a_wall_ = 0.0;
    double a_cpu_  = 0.0;
};

}  // namespace ggml::gaudi::hostcpu
