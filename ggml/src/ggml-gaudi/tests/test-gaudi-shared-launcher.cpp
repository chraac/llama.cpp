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

// test-gaudi-shared-launcher.cpp — Design S: one shared launcher per device.
//
// The multi-context crash (DFlash2: target + draft llama_context on one device)
// came from each ggml_backend_gaudi_context constructing its own launcher while
// both launchers shared the fd, the SRAM CB arena addresses, the SOB slots and
// the SM monitor ids. Design S gives the device ONE launcher (device-owned
// launch_slot) that every context borrows, serialized by its recursive slot
// mutex.
//
// Tests:
//   1. SharedSlotFactoryOnceAndMutexSerializes (pure host, no backend):
//      shared_launcher_slot + get_or_create_launcher_locked construct the
//      launcher exactly once under concurrent callers, launch() calls holding
//      the slot mutex never overlap, and a second shared_ptr owner neither
//      clones nor prematurely destroys the launcher.
//   2. TwoBackendsShareOneLauncher (CI stub + mock launcher): two contexts on
//      device 0 return the same launcher pointer, exactly one launcher is
//      registered, a graph computes on the second context, freeing the first
//      context keeps the shared launcher registered and working, freeing the
//      last context releases it, and a later sequential context builds a fresh
//      shared launcher cleanly.
//
// Non-vacuity / RED on the unpatched tree (base 9bbce1bf03): the test
// resolves ggml_backend_gaudi_test_launcher_ptr and
// ggml_backend_gaudi_test_registered_launcher_count with dlsym(RTLD_DEFAULT)
// instead of linking them, so the SAME binary runs against an unpatched
// libggml-gaudi.so (swapped via LD_LIBRARY_PATH) and FAILs cleanly with "missing
// shared-launcher test accessors" rather than a loader symbol error. Against a
// library that exports the accessors but keeps per-context launchers, the two
// pointers differ and the count is 2 (or 0 for mock launchers), so the tests
// still fail.
//
// The CI stub env is armed in main() BEFORE the first ggml_backend_gaudi_init:
// the device registry and knob tables are process-lifetime singletons.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-gaudi.h"

#include "gaudi-shared-launcher.h"
#include "knob_env.h"

#include <gtest/gtest.h>

#include <dlfcn.h>
#include <unistd.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// 1. Pure host: shared_launcher_slot + get_or_create_launcher_locked.
// ---------------------------------------------------------------------------

// Minimal concrete launcher: tracks concurrent launch() calls so the test can
// prove the slot mutex serializes them.
class counting_fake_launcher : public ggml::gaudi::launcher {
  public:
    counting_fake_launcher(std::atomic<int> & active, std::atomic<int> & max_active) :
        active_(active),
        max_active_(max_active) {}

    int launch(const ggml::gaudi::gaudi_launch_desc &) override {
        const int now      = active_.fetch_add(1, std::memory_order_acq_rel) + 1;
        int       observed = max_active_.load(std::memory_order_relaxed);
        while (observed < now &&
               !max_active_.compare_exchange_weak(observed, now, std::memory_order_acq_rel,
                                                  std::memory_order_relaxed)) {
        }
        // Hold the critical section long enough that two unsynchronized
        // callers would overlap.
        for (int i = 0; i < 256; ++i) {
            std::this_thread::yield();
        }
        active_.fetch_sub(1, std::memory_order_acq_rel);
        return 0;
    }

    int synchronize() override { return 0; }

  private:
    std::atomic<int> & active_;
    std::atomic<int> & max_active_;
};

TEST(GaudiSharedLauncher, SharedSlotFactoryOnceAndMutexSerializes) {
    ggml::gaudi::shared_launcher_slot slot;
    std::atomic<int>                  factory_calls{0};
    std::atomic<int>                  active{0};
    std::atomic<int>                  max_active{0};

    auto factory = [&]() {
        factory_calls.fetch_add(1, std::memory_order_acq_rel);
        return std::shared_ptr<ggml::gaudi::launcher>(new counting_fake_launcher(active, max_active));
    };

    // Both threads race the first creation: the factory must run once and
    // every caller in every iteration must observe the same instance.
    std::atomic<const ggml::gaudi::launcher *> expected{nullptr};
    std::atomic<bool>                          same_pointer{true};
    auto                                       worker = [&]() {
        ggml::gaudi::gaudi_launch_desc desc = {};
        for (int i = 0; i < 200; ++i) {
            std::shared_ptr<ggml::gaudi::launcher> p = ggml::gaudi::get_or_create_launcher_locked(slot, factory);
            if (p == nullptr) {
                same_pointer.store(false, std::memory_order_relaxed);
                continue;
            }
            const ggml::gaudi::launcher * first_raw = expected.load(std::memory_order_acquire);
            if (first_raw == nullptr) {
                const ggml::gaudi::launcher * desired = p.get();
                if (expected.compare_exchange_strong(first_raw, desired, std::memory_order_acq_rel,
                                                     std::memory_order_acquire)) {
                    first_raw = desired;
                }
                // on failure first_raw holds the value another thread won with
            }
            if (p.get() != first_raw) {
                same_pointer.store(false, std::memory_order_relaxed);
            }
            // The documented usage: take the slot mutex around every launcher
            // access.
            std::lock_guard<std::recursive_mutex> lock(slot.mu);
            p->launch(desc);
        }
    };

    std::thread t1(worker);
    std::thread t2(worker);
    t1.join();
    t2.join();

    ASSERT_NE(expected.load(), nullptr) << "no launcher was created";
    EXPECT_TRUE(same_pointer.load()) << "get_or_create_launcher_locked returned a different instance";
    EXPECT_EQ(factory_calls.load(), 1) << "the factory must run exactly once";
    EXPECT_EQ(max_active.load(), 1) << "launch() calls under the slot mutex must not overlap";
    EXPECT_EQ(active.load(), 0) << "every launch() must have returned";

    // Lifetime: dropping a second owner (or the slot's own owner) must not
    // destroy the launcher while another owner still holds it.
    {
        ggml::gaudi::shared_launcher_slot slot2;
        std::atomic<int>                  calls{0};
        auto                              f2 = [&]() {
            calls.fetch_add(1, std::memory_order_acq_rel);
            return std::shared_ptr<ggml::gaudi::launcher>(new counting_fake_launcher(active, max_active));
        };
        std::shared_ptr<ggml::gaudi::launcher> a = ggml::gaudi::get_or_create_launcher_locked(slot2, f2);
        ASSERT_NE(a, nullptr);
        std::weak_ptr<ggml::gaudi::launcher> weak = a;
        {
            std::shared_ptr<ggml::gaudi::launcher> b = ggml::gaudi::get_or_create_launcher_locked(slot2, f2);
            EXPECT_EQ(b.get(), a.get());
        }
        EXPECT_FALSE(weak.expired()) << "dropping a second owner must not destroy the shared launcher";
        slot2.l.reset();
        EXPECT_FALSE(weak.expired()) << "slot reset must not destroy a launcher another owner still holds";
        a.reset();
        EXPECT_TRUE(weak.expired()) << "the launcher must die with its last owner";
        EXPECT_EQ(calls.load(), 1);
    }
}

// ---------------------------------------------------------------------------
// 2. Backend integration: two contexts on device 0 share one launcher.
// ---------------------------------------------------------------------------

using test_launcher_ptr_fn     = void * (*)(ggml_backend_t);
using test_registered_count_fn = size_t (*)(void);

std::string stub_module_path() {
    if (const char * p = std::getenv("GGML_GAUDI_STUB_SO")) {
        return p;
    }
    char    buf[4096];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) {
        return "libggml-gaudi-stub.so";
    }
    buf[n] = '\0';
    std::string path(buf);
    return path.substr(0, path.find_last_of('/') + 1) + "libggml-gaudi-stub.so";
}

struct backend_guard {
    ggml_backend_t backend = nullptr;
    ~backend_guard() {
        if (backend != nullptr) {
            ggml_backend_free(backend);
        }
    }
    void release() {
        if (backend != nullptr) {
            ggml_backend_free(backend);
            backend = nullptr;
        }
    }
};

// A tiny f32 ADD over device buffers: b2's graph_compute path (lock, launch,
// end_graph) exercised after the first context has been freed. The stub mock
// launcher CPU-computes ggml_add_f32. Returns GGML_STATUS_FAILED on any setup
// or value mismatch.
enum ggml_status run_add_graph(ggml_backend_t backend, uint32_t seed) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (dev == nullptr) {
        return GGML_STATUS_FAILED;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    if (buft == nullptr) {
        return GGML_STATUS_FAILED;
    }
    ggml_init_params ip = {
        ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true,
    };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        return GGML_STATUS_FAILED;
    }
    constexpr int64_t n = 256;
    ggml_tensor *     a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor *     b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor *     c = ggml_add(ctx, a, b);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (buf == nullptr) {
        ggml_free(ctx);
        return GGML_STATUS_FAILED;
    }
    std::vector<float> av(n);
    std::vector<float> bv(n);
    std::vector<float> out(n, 0.0f);
    uint32_t           s = seed;
    for (int64_t i = 0; i < n; ++i) {
        s      = s * 1664525u + 1013904223u;
        av[i]  = (float) (int32_t) (s >> 8) * (1.0f / 65536.0f);
        s      = s * 1664525u + 1013904223u;
        bv[i]  = (float) (int32_t) (s >> 8) * (1.0f / 65536.0f);
    }
    ggml_backend_tensor_set(a, av.data(), 0, (size_t) n * sizeof(float));
    ggml_backend_tensor_set(b, bv.data(), 0, (size_t) n * sizeof(float));

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);
    enum ggml_status st = ggml_backend_graph_compute(backend, gf);
    bool             ok = st == GGML_STATUS_SUCCESS;
    if (ok) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(c, out.data(), 0, (size_t) n * sizeof(float));
        for (int64_t i = 0; i < n; ++i) {
            if (out[i] != av[i] + bv[i]) {
                ok = false;
                break;
            }
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

TEST(GaudiSharedLauncher, TwoBackendsShareOneLauncher) {
    // Resolve the test accessors dynamically: the unpatched libggml-gaudi.so
    // does not export them, and the same binary must still run (and FAIL
    // cleanly) against it for the RED demonstration.
    auto launcher_ptr = reinterpret_cast<test_launcher_ptr_fn>(
        dlsym(RTLD_DEFAULT, "ggml_backend_gaudi_test_launcher_ptr"));
    auto registered_count = reinterpret_cast<test_registered_count_fn>(
        dlsym(RTLD_DEFAULT, "ggml_backend_gaudi_test_registered_launcher_count"));
    if (launcher_ptr == nullptr || registered_count == nullptr) {
        FAIL() << "libggml-gaudi.so is missing the shared-launcher test accessors "
                  "(ggml_backend_gaudi_test_launcher_ptr / "
                  "ggml_backend_gaudi_test_registered_launcher_count): unpatched library?";
    }

    backend_guard g1;
    backend_guard g2;
    g1.backend = ggml_backend_gaudi_init(0);
    if (g1.backend == nullptr) {
        GTEST_SKIP() << "no gaudi device 0 (no card and no stub module)";
    }
    g2.backend = ggml_backend_gaudi_init(0);
    ASSERT_NE(g2.backend, nullptr);

    void * p1 = launcher_ptr(g1.backend);
    void * p2 = launcher_ptr(g2.backend);
    ASSERT_NE(p1, nullptr) << "context launcher must exist";
    EXPECT_EQ(p1, p2) << "two contexts on one device must share the same launcher";
    EXPECT_EQ(registered_count(), 1u) << "exactly one launcher registered for device 0";

    EXPECT_EQ(run_add_graph(g2.backend, 0x5117u), GGML_STATUS_SUCCESS)
        << "graph compute on the second context must succeed";

    // Freeing context A must not unregister or destroy the shared launcher.
    g1.release();
    EXPECT_EQ(launcher_ptr(g2.backend), p2) << "freeing context A must not disturb context B's launcher";
    EXPECT_EQ(registered_count(), 1u) << "freeing context A must not drop the shared launcher registration";
    EXPECT_EQ(run_add_graph(g2.backend, 0xa1b2u), GGML_STATUS_SUCCESS)
        << "graph compute on the second context must still succeed after context A is freed";

    // Freeing a non-last context keeps the shared launcher; freeing the LAST
    // live context releases it so a later non-overlapping context gets a fresh
    // launcher/arena/L10 table (and sequential re-creation still works).
    g2.release();
    EXPECT_EQ(registered_count(), 0u) << "freeing the last context releases the shared launcher";

    backend_guard g3;
    g3.backend = ggml_backend_gaudi_init(0);
    ASSERT_NE(g3.backend, nullptr);
    EXPECT_NE(launcher_ptr(g3.backend), nullptr);
    EXPECT_EQ(registered_count(), 1u) << "a later sequential context creates a new shared launcher";
    EXPECT_EQ(run_add_graph(g3.backend, 0x1234u), GGML_STATUS_SUCCESS);
    g3.release();
    EXPECT_EQ(registered_count(), 0u);
}

}  // namespace

int main(int argc, char ** argv) {
    // Arm the CI stub + mock launcher BEFORE the first backend init: the
    // device registry and the knob tables are process-lifetime singletons.
    // The shared-launcher default ON is exercised: the opt-out knob is unset.
    const std::string stub = stub_module_path();
    env_writer::setenv("GGML_GAUDI_FAKE", stub.c_str(), 1);
    env_writer::setenv("GGML_GAUDI_STUB_COMPUTE", "1", 1);
    env_writer::setenv("GGML_GAUDI_REQUIRE_DEVICE", "0", 1);
    env_writer::setenv("GGML_GAUDI_LAUNCH", "mock", 1);
    // GGML_GAUDI_SHARED_LAUNCHER is left untouched so the default (unset)
    // exercises shared mode, while an outer GGML_GAUDI_SHARED_LAUNCHER=0 run
    // exercises the opt-out (non-vacuity RED: pointers differ there).

    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
