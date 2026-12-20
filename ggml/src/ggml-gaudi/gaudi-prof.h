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

// gaudi-prof.h — whole-model execution profile (opt-in, one row per event).
//
// The launch-timing buckets answer "where does a launch spend its time"; this
// answers "where does a TOKEN spend its time", including the parts that never
// enter the backend (scheduler, CPU-side ops, sampler). Every row is
// `kind,name,t0_us,dur_us,a,b,c` with t0 in micros since the profiler started,
// so a timeline and its gaps are reconstructible. Kinds:
//
//   graph  one GAUDI graph_compute (a scheduler split that ran on the device):
//          a = ops launched
//   op     one ggml op dispatched to the backend; dur = host enqueue time
//          (descriptor + CB build), a = 1
//   pass   one batched pass: constructor fires at submit, destructor after the
//          wait, so dur = device time; a = ops, b = chunks, c = staged bytes
//   stage  a pass/launch staging DMA; a = bytes
//   copy   host<->device copy; a = bytes, b = 0 (h2d) / 1 (d2h)
//
// Time inside `graph` spans is the backend; everything between them is the
// host side of llama.cpp (scheduler, CPU ops, copies between splits, sampler).
// Summing `pass` gives device busy time, so the device's idle share inside its
// own graphs is `graph - pass - stage - host enqueue`.
//
// GGML_GAUDI_PROFILE=1 -> stderr, or any other value -> that file.
// Summarise with docker-gaudi/tools/ggml_prof.py.
//
// Everything here is compiled only in a `-DGGML_GAUDI_PROFILING=on` build:
// the spans sit on every op and every libhlthunk call, so a production binary
// must not carry them, and a profiling binary is a deliberate artifact.

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(GGML_GAUDI_PROFILING)

namespace ggml::gaudi {

// gaudi-ops.cpp: the typed env reader (records the knob for the one
// `[gaudi-knobs]` census line). Declared here so this header reads its knobs
// through the registry without dragging gaudi-ops.h in.
const char * knob_getenv(const char * name);

class profiler {
  public:
    static profiler & get() {
        static profiler p;
        return p;
    }

    bool on() const { return out_ != nullptr; }

    double now_us() const {
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0_).count();
    }

    // device time accumulated by `pass` spans; an op span samples it at both
    // ends, which is how a per-op device time is attributed without timestamps
    double pass_us() const { return pass_us_acc_; }
    void   add_pass_us(double us) { pass_us_acc_ += (long long) (us); }

    void emit(const char * kind, const char * name, double t0_us, double dur_us, long a, long b, long c) {
        if (out_ == nullptr) {
            return;
        }
        fprintf(out_, "%s,%s,%.1f,%.1f,%ld,%ld,%ld\n", kind, name, t0_us, dur_us, a, b, c);
    }

  private:
    profiler() {
        const char * v = knob_getenv("GGML_GAUDI_PROFILE");
        if (v == nullptr || v[0] == '\0' || v[0] == '0') {
            return;
        }
        out_ = strcmp(v, "1") == 0 ? stderr : fopen(v, "w");
        if (out_ == nullptr) {
            out_ = stderr;
        } else {
            setvbuf(out_, nullptr, _IOLBF, 0);
        }
        t0_ = std::chrono::steady_clock::now();
        fprintf(out_, "kind,name,t0_us,dur_us,a,b,c\n");
    }

    FILE *                                out_ = nullptr;
    std::chrono::steady_clock::time_point t0_{};
    double                                pass_us_acc_ = 0.0;
};

// Per-op breakdown, in the shape ggml's Vulkan backend prints under
// GGML_VK_PERF_LOGGER (so the two backends' logs read the same way):
//
//   ----------------
//   Gaudi Timings:
//   <op sig>: <N> x <us/op> us = <total> us (<GFLOPS/s>)
//   Total time: <total> us.
//
// Rows aggregate by op signature for ONE graph_compute; the table is cleared
// after it prints. Device µs come from the `pass` spans that ran inside the
// op's span, which is exact on the per-op carrier (BATCH=0, one CS per op) and
// zero on the batch carrier (the device work happens at the pass flush) --
// run with GGML_GAUDI_BATCH=0 for per-op attribution.
// GGML_GAUDI_PERF_LOGGER=1 enables it, GGML_GAUDI_PERF_LOGGER_FREQUENCY=N
// prints every Nth graph (default 1).
class perf_logger {
  public:
    struct stat {
        double host_us = 0.0;
        double dev_us  = 0.0;
        double flops   = 0.0;
        size_t n       = 0;
    };

    static perf_logger & get() {
        static perf_logger l;
        return l;
    }

    bool on() const { return on_; }

    void add(const std::string & sig, double host_us, double dev_us, double flops) {
        stat & s = stats_[sig];
        s.host_us += host_us;
        s.dev_us  += dev_us;
        s.flops   += flops;
        s.n++;
    }

    void print() {
        if (stats_.empty()) {
            return;
        }
        if (++printed_ % freq_ != 0) {
            return;
        }
        printed_ = 0;
        double total_dev  = 0.0;
        double total_host = 0.0;
        fprintf(stderr, "----------------\nGaudi Timings:\n");
        // stats_ is unordered; print the rows sorted by signature so the table
        // reads the same on every run.
        std::vector<const std::pair<const std::string, stat> *> rows;
        rows.reserve(stats_.size());
        for (const auto & kv : stats_) {
            rows.push_back(&kv);
        }
        std::sort(rows.begin(), rows.end(),
                  [](const std::pair<const std::string, stat> * a, const std::pair<const std::string, stat> * b) {
                      return a->first < b->first;
                  });
        for (const auto * row : rows) {
            const auto & kv    = *row;
            const stat & s     = kv.second;
            const double each  = s.dev_us > 0.0 ? s.dev_us / (double) s.n : s.host_us / (double) s.n;
            const double total = s.dev_us > 0.0 ? s.dev_us : s.host_us;
            fprintf(stderr, "%s: %zu x %.1f us = %.1f us", kv.first.c_str(), s.n, each, total);
            if (s.flops > 0.0 && s.dev_us > 0.0) {
                fprintf(stderr, " (%.1f GFLOPS)", s.flops / (s.dev_us / 1e6) / 1e9);
            }
            if (s.dev_us > 0.0 && s.host_us > 0.0) {
                fprintf(stderr, " [dev %.1f / host %.1f]", s.dev_us, s.host_us);
            }
            fprintf(stderr, "\n");
            total_dev  += s.dev_us;
            total_host += s.host_us;
        }
        fprintf(stderr, "Total time: %.1f us. (device %.1f, host %.1f)\n", total_dev + total_host,
                total_dev, total_host);
        fflush(stderr);
        stats_.clear();
    }

  private:
    perf_logger() {
        const char * v = knob_getenv("GGML_GAUDI_PERF_LOGGER");
        on_ = v != nullptr && v[0] != '\0' && v[0] != '0';
        if (const char * f = knob_getenv("GGML_GAUDI_PERF_LOGGER_FREQUENCY"); f != nullptr && f[0] != '\0') {
            const unsigned long n = strtoul(f, nullptr, 0);
            if (n > 0) {
                freq_ = n;
            }
        }
    }

    bool                        on_ = false;
    size_t                      freq_ = 1;
    size_t                      printed_ = 0;
    std::unordered_map<std::string, stat> stats_;
};

// RAII span. When no profiler knob is on, every call is a load and a branch.
class scoped_profile {
  public:
    scoped_profile(const char * kind, const char * name, long a = -1, long b = -1, long c = -1)
        : kind_(kind), name_(name), a_(a), b_(b), c_(c) {
        on_ = profiler::get().on() || perf_logger::get().on();
        if (on_) {
            t0_ = profiler::get().now_us();
        }
    }
    scoped_profile(const scoped_profile &)             = delete;
    scoped_profile & operator=(const scoped_profile &) = delete;

    // aux values often become known only while the span runs
    void set(long a, long b = -1, long c = -1) {
        a_ = a;
        b_ = b;
        c_ = c;
    }

    ~scoped_profile() {
        if (!on_) {
            return;
        }
        profiler & p = profiler::get();
        const double dur = p.now_us() - t0_;
        p.emit(kind_, name_, t0_, dur, a_, b_, c_);
        if (kind_[0] == 'p' && kind_[1] == 'a') {  // "pass": device busy time
            p.add_pass_us(dur);
        }
    }

  private:
    const char * kind_;
    const char * name_;
    long         a_, b_, c_;
    bool         on_ = false;
    double       t0_ = 0.0;
};

// One row in the per-op table: host time is the span, device time is the
// delta of the pass accumulator (exact on the per-op carrier, zero on batch).
class scoped_op_stat {
  public:
    scoped_op_stat(const char * sig, double flops) : sig_(sig), flops_(flops) {
        on_ = perf_logger::get().on();
        if (on_) {
            t0_    = profiler::get().now_us();
            pass0_ = profiler::get().pass_us();
        }
    }
    scoped_op_stat(const scoped_op_stat &)             = delete;
    scoped_op_stat & operator=(const scoped_op_stat &) = delete;

    ~scoped_op_stat() {
        if (!on_) {
            return;
        }
        const double host = profiler::get().now_us() - t0_;
        const double dev  = profiler::get().pass_us() - pass0_;
        perf_logger::get().add(sig_, host, dev, flops_);
    }

  private:
    const char * sig_;
    double       flops_;
    bool         on_    = false;
    double       t0_    = 0.0;
    double       pass0_ = 0.0;
};

}  // namespace ggml::gaudi

// Call sites use these, never the classes: a build without GGML_GAUDI_PROFILING
// expands them to nothing, so no null implementation has to be maintained.
// The off forms still *use* their expressions, which keeps the values the
// spans would have logged from tripping -Wunused-variable.
#define GGML_GAUDI_PROF_SPAN(var, kind, name, a, b, c) \
    ::ggml::gaudi::scoped_profile var(kind, name, a, b, c)
#define GGML_GAUDI_PROF_SET(var, a, b, c) var.set(a, b, c)
#define GGML_GAUDI_PROF_OP_STAT(var, sig, flops) ::ggml::gaudi::scoped_op_stat var(sig, flops)
#define GGML_GAUDI_PROF_PRINT() ::ggml::gaudi::perf_logger::get().print()

#else  // !GGML_GAUDI_PROFILING: every hook is a statement that does nothing

#define GGML_GAUDI_PROF_SPAN(var, kind, name, a, b, c) \
    do {                                              \
        (void) (a);                                   \
        (void) (b);                                   \
        (void) (c);                                   \
    } while (0)
#define GGML_GAUDI_PROF_SET(var, a, b, c) \
    do {                                 \
        (void) (a);                      \
        (void) (b);                      \
        (void) (c);                      \
    } while (0)
#define GGML_GAUDI_PROF_OP_STAT(var, sig, flops) \
    do {                                         \
        (void) (sig);                            \
        (void) (flops);                          \
    } while (0)
#define GGML_GAUDI_PROF_PRINT() ((void) 0)

#endif  // GGML_GAUDI_PROFILING

