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
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

// gaudi-launch-hlthunk.cpp — the real launcher.
//
// H4 form (h3-oracle-notes §24): a TPC *descriptor* launch. The kernel's .text
// is uploaded once into device DRAM (kernel_loader); each op builds a
// `Gaudi2TpcDesc` pointing at the operand buffers, wraps it in the launch
// program (gaudi-tpc-desc.h), stages that command buffer in SRAM and submits it
// on the TPC queue. The execute packet carries an engine barrier, so the CS
// completing means the TPC finished — `launch()` stays synchronous and the next
// op's copies are ordered.
//
// GNU/Clang only (cb/session layer); the factory falls back to the mock on
// other toolchains. The launcher owns its device fd (a second hlthunk_open —
// clean isolation from the buffer path; hlthunk handles multi-fd clients).

#include "gaudi-kernel-loader.h"
#include "gaudi-launch.h"

#include "gaudi-cb.h"
#include "gaudi-tpc-desc.h"
#include "ggml-impl.h"

#include <cstdlib>
#include <cstring>
#include <memory>

#include <unistd.h>

namespace ggml::gaudi {

class hlthunk_launcher final : public launcher {
  public:
    explicit hlthunk_launcher(int fd = -1) {
        if (fd >= 0) {
            // share the backend's device: this driver allows one hlthunk_open
            // per device per process (a second attempt returns -1)
            session_ = &gaudi_session_for_fd(fd);
        } else {
            // standalone (tests, bring-up rungs): open our own, retrying through
            // a recovery window (EBUSY right after a faulting run)
            for (int attempt = 0; attempt < 120 && fd_ < 0; attempt++) {
                fd_ = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, /*busid*/ nullptr);
                if (fd_ < 0) {
                    usleep(250 * 1000);
                }
            }
            if (fd_ >= 0) {
                session_ = &gaudi_session_for_fd(fd_);
                owns_fd_ = true;
            }
        }
        if (session_ == nullptr || !session_->ok()) {
            GGML_LOG_ERROR("ggml-gaudi: hlthunk launcher: no usable device (fd=%d)\n", fd);
            if (owns_fd_ && fd_ >= 0) {
                hlthunk_close(fd_);
            }
            fd_      = -1;
            session_ = nullptr;
            return;
        }
        kernels_ = std::make_unique<kernel_loader>(*session_);
        GGML_LOG_INFO("ggml-gaudi: hlthunk launcher ready (copy qid %u, launch qid %u)\n", session_->copy_qid(),
                      session_->launch_qid());
    }

    ~hlthunk_launcher() override {
        if (owns_fd_ && fd_ >= 0) {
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

        // ---- descriptor: operand buffers, kernel entry, index space ----
        tpc::desc      desc      = {};
        const uint32_t n_tensors = d.n_inputs + d.n_outputs;
        if (n_tensors == 0 || n_tensors > 16) {
            GGML_LOG_ERROR("ggml-gaudi: %s: %u tensors (max 16)\n", d.kernel_name, n_tensors);
            return -1;
        }
        for (uint32_t i = 0; i < n_tensors; i++) {
            desc.tensors[i] = tpc::make_tensor(d.tensors[i].device_addr, d.tensors[i].dims,
                                               d.tensors[i].element_size);
        }
        // Completion: the TPC adds 1 to dcore0's SOB when the descriptor retires.
        // The address is the 32-bit SM offset the captured reference uses; zero
        // faults the device (§24), so it is not optional.
        desc.so.message       = 0x80000001u;
        desc.so.addr          = 0xFC1006D8u;
        desc.k.kernel_base_lo = (uint32_t) (kernel->device_addr & 0xFFFFFFFFu);
        desc.k.kernel_base_hi = (uint32_t) (kernel->device_addr >> 32);
        for (uint32_t i = 0; i < 5; i++) {
            desc.k.tid[i][0] = 0;
            desc.k.tid[i][1] = d.index_space[i];  // work items per dim
        }
        desc.k.kernel_config = tpc::default_kernel_config(0);
        desc.k.kernel_id     = 0;

        // descriptor evidence (§26 Phase A): dump the built descriptor next to
        // the reference conventions so field-level diffs are possible in logs.
        // Empty-string check: compose forwards unset knobs as "" (§16 gotcha).
        if (const char * dump = getenv("GGML_GAUDI_DUMP_DESC"); dump != nullptr && dump[0] != '\0') {
            GGML_LOG_INFO("%s", tpc::desc_dump(desc, n_tensors, d.kernel_name).c_str());
        }

        cb::builder prog;
        // §27: kernels lowered with lookup_1c/2c (any cross-lane reduction,
        // e.g. v_f32_reduce_add) read the four function tables through the
        // lut_func* base registers. The HCK test core stages real LUT content
        // and programs the bases; without that the lookup reads garbage and
        // faults the device (tpc_hbw_rresp_err + PMMU page fault). ADD never
        // reaches a lookup, so it passed without this.
        const uint64_t * luts = kernels_->func_luts();
        if (luts == nullptr && getenv("GGML_GAUDI_REQUIRE_LUTS") != nullptr) {
            GGML_LOG_ERROR("ggml-gaudi: %s needs a TPC LUT payload (not found)\n", d.kernel_name);
            return -1;
        }
        tpc::build_program(prog, desc, kernel->device_addr, luts, /*pulses*/ 0,
                           /*exec_eng_barrier*/ true);
        prog.align_to(64);
        const uint32_t cb_size = (uint32_t) prog.bytes().size();

        if (!ensure_sram_cb()) {
            return -1;
        }
        if (!session_->copy_h2d_direct(sram_cb_va_, prog.bytes().data(), cb_size)) {
            GGML_LOG_ERROR("ggml-gaudi: %s: CB staging failed\n", d.kernel_name);
            return -1;
        }

        const uint64_t seq = session_->submit_at(sram_cb_va_, cb_size, session_->launch_qid());
        const bool     ok  = seq != 0 && session_->wait(seq, hlthunk_session::default_timeout_us);
        if (!ok) {
            GGML_LOG_ERROR("ggml-gaudi: launch of %s failed (seq %llu)\n", d.kernel_name,
                           (unsigned long long) seq);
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
    // one SRAM slot for the launch CB (the program is ~2 KB). Launches are
    // synchronous, so reusing the slot across ops is safe.
    bool ensure_sram_cb() {
        if (sram_cb_va_ != 0) {
            return true;
        }
        const auto & hw = session_->hw_ip();
        if (hw.sram_base_address == 0 || hw.sram_size < 0x10000) {
            GGML_LOG_ERROR("ggml-gaudi: no user SRAM for the launch CB\n");
            return false;
        }
        sram_cb_va_ = hw.sram_base_address;
        GGML_LOG_INFO("ggml-gaudi: TPC launch CB slot at SRAM 0x%llx\n",
                      (unsigned long long) sram_cb_va_);
        return true;
    }

    int                            fd_      = -1;
    bool                           owns_fd_ = false;
    hlthunk_session *              session_ = nullptr;  // shared with the backend when fd >= 0
    std::unique_ptr<kernel_loader> kernels_;
    uint64_t                       sram_cb_va_ = 0;
    size_t                         launches_   = 0;
};

launcher * create_hlthunk_launcher(int fd) {
    auto * l = new hlthunk_launcher(fd);
    if (!l->ready()) {
        delete l;
        return nullptr;
    }
    return l;
}

} // namespace ggml::gaudi
