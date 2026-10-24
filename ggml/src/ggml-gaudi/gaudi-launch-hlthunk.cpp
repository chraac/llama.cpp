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

// gaudi-launch-hlthunk.cpp — the real launcher (H3 A6), the G1-recipe port:
// kernel ELF cache (upload once) → per-op launch CB from the §6.4 template
// with tensor/kernel address patch points → submit on the TPC queue →
// per-op wait (SOB graph choreography is the rung-5+ follow-up; H3 keeps
// every op synchronous so hangs stay local).
//
// GNU/Clang only (cb/session layer); the factory falls back to the mock on
// other toolchains. The launcher owns its device fd (a second hlthunk_open —
// clean isolation from the buffer path; hlthunk handles multi-fd clients).

#include "gaudi-kernel-loader.h"
#include "gaudi-launch.h"

#include "gaudi-cb.h"
#include "ggml-impl.h"

#include <cstdlib>
#include <cstring>
#include <memory>

namespace ggml::gaudi {

// TCL descriptor-window base — the rung-3 unknown (docs/h3-oracle-notes.md
// §6): the G2 EML KERNEL_TENSOR location is known, the windowed offset is not
static constexpr uint32_t GAUDI_TCL_BASE_REG = 0xF00;

class hlthunk_launcher final : public launcher {
  public:
    hlthunk_launcher() {
        fd_ = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, /*busid*/ nullptr);
        if (fd_ < 0 || !session_.attach(fd_)) {
            GGML_LOG_ERROR("ggml-gaudi: hlthunk launcher: no usable device (fd=%d)\n", fd_);
            if (fd_ >= 0) {
                hlthunk_close(fd_);
                fd_ = -1;
            }
            return;
        }
        kernels_ = std::make_unique<kernel_loader>(session_);
        GGML_LOG_INFO("ggml-gaudi: hlthunk launcher ready (copy qid %u, launch qid %u)\n", session_.copy_qid(),
                      session_.launch_qid());
    }

    ~hlthunk_launcher() override {
        if (fd_ >= 0) {
            hlthunk_close(fd_);
        }
    }

    bool ready() const { return kernels_ != nullptr; }

    int launch(const gaudi_launch_desc & d) override {
        if (!ready()) {
            return -1;
        }

        const loaded_kernel * kernel = kernels_->get(d.kernel_name);
        if (kernel == nullptr) {
            return -1;
        }

        // per-op launch CB: template + patch points (tensor VAs, kernel VA)
        const cb::launch_cb tmpl = cb::build_launch_cb(d, GAUDI_TCL_BASE_REG, kernel->size);

        hlthunk_session::cb_buffer user_cb;
        if (!session_.alloc_cb(user_cb, tmpl.bytes.size())) {
            return -1;
        }
        memcpy(user_cb.host, tmpl.bytes.data(), tmpl.bytes.size());

        // apply patches in place on the host copy — the launch-time operation
        for (uint32_t i = 0; i < tmpl.n_tensors; i++) {
            const uint64_t addr = d.tensors[i].device_addr;
            for (const auto & p : tmpl.patches) {
                if (p.id == tmpl.tensor_addr[i] && p.offset + p.width <= tmpl.bytes.size()) {
                    for (uint8_t b = 0; b < p.width; b++) {
                        ((uint8_t *) user_cb.host)[p.offset + b] = (uint8_t) (addr >> (8 * b));
                    }
                }
            }
        }
        for (const auto & p : tmpl.patches) {
            if (p.id == tmpl.kernel_addr && p.offset + p.width <= tmpl.bytes.size()) {
                for (uint8_t b = 0; b < p.width; b++) {
                    ((uint8_t *) user_cb.host)[p.offset + b] = (uint8_t) (kernel->device_addr >> (8 * b));
                }
            }
        }

        const uint64_t seq = session_.submit(user_cb, (uint32_t) tmpl.bytes.size(), session_.launch_qid());
        const bool     ok  = seq != 0 && session_.wait(seq, hlthunk_session::default_timeout_us);
        session_.free_cb(user_cb);

        if (!ok) {
            GGML_LOG_ERROR("ggml-gaudi: launch of %s failed (seq %llu)\n", d.kernel_name, (unsigned long long) seq);
            return -1;
        }
        launches_++;
        return 0;
    }

    int synchronize() override {
        // per-op waits make every submission complete before launch() returns
        return 0;
    }

    void debug_dump() override {
        GGML_LOG_INFO("ggml-gaudi: hlthunk launcher: %zu launches, %zu kernels cached (%zu uploads)\n", launches_,
                      kernels_ ? kernels_->cache_size() : 0, kernels_ ? kernels_->upload_count() : 0);
    }

  private:
    int                              fd_ = -1;
    hlthunk_session                  session_;
    std::unique_ptr<kernel_loader>   kernels_;
    size_t                           launches_ = 0;
};

launcher * create_hlthunk_launcher() {
    auto * l = new hlthunk_launcher();
    if (!l->ready()) {
        delete l;
        return nullptr;
    }
    return l;
}

} // namespace ggml::gaudi
