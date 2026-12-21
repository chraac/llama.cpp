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

// gaudi-launch-mock.cpp — the CI launcher (design-notes §1/§6): records every
// launch descriptor (debug_dump prints them; future tests assert on geometry)
// and, with GGML_GAUDI_STUB_COMPUTE=1, CPU-computes the supported kernels over
// the stub's mmap pool — device VAs are host pointers there — so
// test-backend-ops compares green end-to-end with zero hardware.

#include "gaudi-launch.h"

#include "gaudi-arc-cmds.h"
#include "gaudi-ecb-list.h"
#include "gaudi-hlthunk-shim.h"
#include "gaudi-ops.h"  // h1266: knob_getenv (the mock's knob switches)
#include "ggml-impl.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace ggml::gaudi {

namespace {

bool gaudi_mock_env_compute() {
    const char * v = knob_getenv("GGML_GAUDI_STUB_COMPUTE");
    return v != nullptr && v[0] == '1';
}

// h1250: the widened fused-residual knob, parsed exactly as gaudi-ops.cpp's
// gemv_bias_blk128_all(): the DEFAULT is wide (unset/empty), and the literal
// "all" is the explicit spelling; the literal "1" keeps the old 27B-only list
// as the control and "0" is the off arm.
bool blk128bias_all() {
    const char * v = knob_getenv("GGML_GAUDI_GEMV_BIAS_BLK128");
    return v == nullptr || v[0] == '\0' || strcmp(v, "all") == 0;
}

// ---------------------------------------------------------------------------
// h292: the raw-dispatch mock gate. Prints the carrier fields the card arm
// uses — engine group, qid -> ARC cpu, completion target, the static
// descriptor's size/offset (decoded from the same encoder the stream uses),
// and the CB md5 read from cb_dev_va (host-addressable under the mock/stub).
// The MD5 itself is ecb::md5_hex (gaudi-ecb-list.h), shared with the card rung.
// ---------------------------------------------------------------------------
static void gaudi_mock_dump_raw(const gaudi_launch_desc & d) {
    const gaudi_raw_dispatch & r = d.raw;
    const uint32_t cpu = gaudi2_queue_to_arc_cpu(r.qid);
    // the static descriptor's cpu_index is the group-relative engine index
    // (0..N-1 / 0xFE all), not the ARC id the qid maps to
    const uint32_t stat_w0 = ecb_static_desc_word0(r.cpu_index, r.cb_bytes & 0x1FFF, r.recipe_base_index, false);
    const uint32_t stat_size = (stat_w0 >> 16) & 0x1FFFu;
    const uint32_t stat_cpu  = (stat_w0 >> 8) & 0xFFu;
    char md5[33] = "(no-cb)";
    if (r.cb_dev_va != 0 && r.cb_bytes != 0) {
        ecb::md5_hex(reinterpret_cast<const uint8_t *>((uintptr_t) r.cb_dev_va), r.cb_bytes, md5);
    }
    GGML_LOG_INFO("[gaudi-raw] engine_group=%u qid=%u arc_cpu=%u target_value=%u cmpt_group=%u\n",
                  r.engine_group, r.qid, cpu, r.target_value, r.cmpt_group_index);
    GGML_LOG_INFO("[gaudi-raw] cb va=0x%016llx bytes=%u recipe_base=0x%016llx index=%u addr_offset=0x%x\n",
                  (unsigned long long) r.cb_dev_va, r.cb_bytes, (unsigned long long) (r.cb_dev_va - r.recipe_base_offset),
                  r.recipe_base_index, r.recipe_base_offset);
    GGML_LOG_INFO("[gaudi-raw] static_desc size=%u addr_offset=0x%x cpu_index=%u word0=0x%08x\n", stat_size,
                  r.recipe_base_offset, stat_cpu, stat_w0);
    GGML_LOG_INFO("[gaudi-raw] cb md5=%s\n", md5);
    // h586 — the two-chunk MME carrier. One line per published static chunk:
    // chunk 0 tagged cpu_index 0 at recipe_base_offset (CB +0x820), chunk 1
    // tagged 1 at +0x400 (CB +0xC20), with the dispatch's explicit
    // single_static_chunk and static_ecb_list_eng_offset (256-B units).
    if (r.static_chunks >= 2) {
        const uint32_t w0_0 = ecb_static_desc_word0(0, r.cb_bytes & 0x1FFF, r.recipe_base_index, false);
        const uint32_t w0_1 = ecb_static_desc_word0(1, r.cb_bytes & 0x1FFF, r.recipe_base_index, false);
        char md5_1[33] = "(no-cb)";
        if (r.cb_dev_va != 0 && r.cb_bytes != 0) {
            ecb::md5_hex(reinterpret_cast<const uint8_t *>((uintptr_t) (r.cb_dev_va + 0x400)), r.cb_bytes, md5_1);
        }
        GGML_LOG_INFO("[gaudi-raw] two-chunk: chunks=%u eng_offset_chunks=%u single_static_chunk=%d "
                      "dyn_bytes=%u static_bytes=%u\n",
                      r.static_chunks, r.static_ecb_list_eng_offset_chunks,
                      r.single_static_chunk == ecb::SSC_DERIVE ? -1 : (int) r.single_static_chunk,
                      ecb::DYNAMIC_LIST_SIZE_2CHUNK, 2 * STATIC_COMPUTE_ECB_LIST_BUFF_SIZE);
        GGML_LOG_INFO("[gaudi-raw] chunk0 cpu_index=0 addr_offset=0x%x word0=0x%08x | "
                      "chunk1 cpu_index=1 addr_offset=0x%x word0=0x%08x\n",
                      r.recipe_base_offset, w0_0, r.recipe_base_offset + 0x400, w0_1);
        GGML_LOG_INFO("[gaudi-raw] chunk1 cb md5=%s\n", md5_1);
    }
    // h616 arm D — the production launch-program shape lives in the scal-stream
    // dispatch (gaudi-scal-stream.cpp), not in this raw struct, so the mock
    // cannot dump its bytes; it names the env-selected shape here so a
    // card-free run records which program the process would have submitted.
    {
        const char * shape = knob_getenv("GGML_GAUDI_MME_SHAPE");
        if (shape != nullptr && shape[0] != '\0') {
            const bool prod  = strcmp(shape, "production") == 0 || strcmp(shape, "production-fence") == 0;
            const bool fence = strcmp(shape, "production-fence") == 0;
            const bool e1    = strcmp(shape, "e1") == 0;
            // The pre-h627 line is kept verbatim for every existing shape; the
            // E1 form prints its own layout line below.
            if (!e1) {
                GGML_LOG_INFO("[gaudi-raw] mme_shape=%s production=%d fence=%d "
                              "(4 bases / 2 groups / alloc target 36 over 4 groups / 2 dispatches%s)\n",
                              shape, prod ? 1 : 0, fence ? 1 : 0,
                              fence ? " + FENCE_INC + release-only barrier" : "");
            }
            if (e1 && r.static_chunks >= 2) {
                // h627: the E1 form's bytes are address-dependent, but the
                // packet layout is not. Build the program with the raw form's
                // own recipe base and a placeholder (aligned) core address, so
                // the mock records the shape and size the dispatch would emit:
                // 80 B of launch (update 24 + nop 8 + alloc 12 + dispatch 12 +
                // dispatch barrier 8 + fence 4 + release 12), which is the
                // probe's 304-B frame after its 216 B of PDMA and 8-B pad.
                ecb::compute_launch l = {};
                l.recipe_base            = r.cb_dev_va - r.recipe_base_offset;
                l.recipe_base_index      = r.recipe_base_index;
                l.engine_group           = r.engine_group;
                l.dynamic_list_core_addr = CORE_REGION_PCI + 0x10000;
                l.static_list_core_addr  = l.dynamic_list_core_addr + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
                l.static_list_bytes      = 2 * STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
                l.dynamic_list_bytes     = ecb::DYNAMIC_LIST_SIZE_2CHUNK;
                l.static_ecb_list_eng_offset_chunks = 1;
                l.single_static_chunk               = 1;
                l.barriers.present                    = 1;
                l.barriers.alloc.comp_group_index     = r.cmpt_group_index;
                l.barriers.alloc.target_value         = r.target_value;
                l.barriers.alloc.rel_so_set           = 0;
                l.barriers.alloc.allocate_so_set      = 1;
                l.barriers.alloc.num_engine_group_type = 1;
                l.barriers.alloc.engine_group_type[0] = (uint8_t) r.engine_group;
                l.barriers.dispatch.num_engine_group_type = 1;
                l.barriers.dispatch.engine_group_type[0]  = (uint8_t) r.engine_group;
                l.e1.present              = 1;
                l.e1.recipe_base2         = l.recipe_base;
                l.e1.recipe_base_index2   = RECIPE_IDX_DYNAMIC;
                l.e1.release_cg_index     = r.cmpt_group_index;
                l.e1.release_target_value = r.target_value;
                uint8_t        program[ecb::LAUNCH_PROGRAM_E1_SIZE] = {};
                const uint32_t n = ecb::build_compute_launch(program, sizeof(program), l);
                char           md5[33];
                ecb::md5_hex(program, n, md5);
                GGML_LOG_INFO("[gaudi-raw] mme_shape=e1 launch_bytes=%u md5=%s "
                              "packets=update24@0 nop8@24 alloc12@32 dispatch12@44 dbarrier8@56 "
                              "fence4@64 release12@68 | ring_frame=304 (216 PDMA + 8 pad + 80 launch)\n",
                              n, md5);
            }
        }
    }
}

// h224 2b: the logical descriptor dump (dump-only). test-backend-ops never
// calls debug_dump(), so launch() emits this when GGML_GAUDI_DUMP_DESC is set.
static void gaudi_mock_dump_desc(const gaudi_launch_desc & d) {
    GGML_LOG_INFO("[gaudi-desc] mock hdr kernel=%s is=(%u,%u,%u,%u,%u) "
                  "n_in=%u n_out=%u parts=%u\n",
                  d.kernel_name,
                  d.index_space[0], d.index_space[1], d.index_space[2],
                  d.index_space[3], d.index_space[4],
                  d.n_inputs, d.n_outputs, d.parts_hint);
    const uint32_t nt = d.n_inputs + d.n_outputs;
    for (uint32_t i = 0; i < GAUDI_MAX_TENSORS; i++) {
        const gaudi_tensor_view & v = d.tensors[i];
        GGML_LOG_INFO("[gaudi-desc] mock t%02u state=%s addr=0x%016llx es=%u "
                      "dims=(%u,%u,%u,%u,%u) strides=(%u,%u,%u,%u,%u) pad=%u\n",
                      i, i < nt ? "used" : "unused",
                      (unsigned long long) v.device_addr, v.element_size,
                      v.dims[0], v.dims[1], v.dims[2], v.dims[3], v.dims[4],
                      v.strides[0], v.strides[1], v.strides[2], v.strides[3], v.strides[4],
                      v.padding_value);
    }
}

class mock_launcher : public launcher {
    std::vector<gaudi_launch_desc> records_;
    bool                           compute_ = false;
    int                            fd_      = -1;  // backend fd (scratch/repack); -1 standalone
    struct scratch_alloc {
        uint64_t handle;
        uint64_t va;
    };
    std::unordered_map<size_t, scratch_alloc> scratch_;

    // ADD: 2 inputs, 1 output, all element_size == 4, flattened 1-D, and
    // index_space[0] = ceil(elements / 64) work items. Semantics:
    // out[i] = a[i] + b[i].
    int compute_add_f32(const gaudi_launch_desc & d) {
        if (d.n_inputs != 2 || d.n_outputs != 1 || d.index_space[0] == 0) {
            GGML_LOG_ERROR("gaudi-mock: ggml_add_f32: bad descriptor geometry\n");
            return -1;
        }

        const gaudi_tensor_view & a = d.tensors[0];
        const gaudi_tensor_view & b = d.tensors[1];
        const gaudi_tensor_view & o = d.tensors[2];

        if (a.element_size != 4 || b.element_size != 4 || o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: ggml_add_f32: non-f32 operand\n");
            return -1;
        }

        // index_space is now in 64-lane work items; the flattened output
        // descriptor carries the element count
        const uint32_t n  = o.dims[0];
        const float *  pa = (const float *) a.device_addr;
        const float *  pb = (const float *) b.device_addr;
        float *        po = (float *) o.device_addr;

        for (uint32_t i = 0; i < n; i++) {
            po[i] = pa[i] + pb[i];
        }

        return 0;
    }

    // h36: the rank-1 broadcast alpha gate (delta tower). Descriptor: a {K,rows},
    // b {K} (dims[1]==0 marks the broadcast), out {K,rows}; the logical op is
    // the elementwise add with b reused across rows.
    int compute_add_bcast_f32(const gaudi_launch_desc & d) {
        if (d.n_inputs != 2 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: ggml_add_bcast_f32: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & a = d.tensors[0];
        const gaudi_tensor_view & b = d.tensors[1];
        const gaudi_tensor_view & o = d.tensors[2];
        if (a.element_size != 4 || b.element_size != 4 || o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: ggml_add_bcast_f32: non-f32 operand%c", 10);
            return -1;
        }
        const uint32_t k    = o.dims[0];
        const uint32_t rows = o.dims[1] == 0 ? 1u : o.dims[1];
        const bool     bc   = b.dims[1] == 0;  // dims[1]==0 is the rank-1 broadcast

        const float * pa = (const float *) a.device_addr;
        const float * pb = (const float *) b.device_addr;
        float *       po = (float *) o.device_addr;
        for (uint32_t row = 0; row < rows; row++) {
            for (uint32_t i = 0; i < k; i++) {
                po[(size_t) row * k + i] = pa[(size_t) row * k + i] + pb[bc ? i : (size_t) row * k + i];
            }
        }
        return 0;
    }

    // qwen3.5 hybrid ladder: SCALE, dst = src * s over a flattened {N}; the
    // factor is a {1} f32 device word (the same one the dispatch caches).
    int compute_scale_f32(const gaudi_launch_desc & d) {
        if (d.n_inputs != 2 || d.n_outputs != 1 || d.index_space[0] == 0) {
            GGML_LOG_ERROR("gaudi-mock: ggml_scale_f32: bad descriptor geometry\n");
            return -1;
        }
        const gaudi_tensor_view & x = d.tensors[0];
        const gaudi_tensor_view & s = d.tensors[1];
        const gaudi_tensor_view & o = d.tensors[2];
        if (x.element_size != 4 || s.element_size != 4 || o.element_size != 4 || s.dims[0] != 1) {
            GGML_LOG_ERROR("gaudi-mock: ggml_scale_f32: wrong operand widths\n");
            return -1;
        }

        const uint32_t n  = o.dims[0];
        const float    f  = ((const float *) s.device_addr)[0];
        const float *  px = (const float *) x.device_addr;
        float *        po = (float *) o.device_addr;

        for (uint32_t i = 0; i < n; i++) {
            po[i] = px[i] * f;
        }
        return 0;
    }

    // qwen3.5 hybrid ladder: the f32 unary ops, selected by kernel name (one
    // ELF per op on the device). mode: 0 silu, 1 sigmoid, 2 softplus — the
    // softplus form matches the kernel's (max(x,0) + log(1 + exp(-|x|))), which
    // agrees with ggml's log1p(exp(x)) to float precision.
    int compute_unary_f32(const gaudi_launch_desc & d, int mode) {
        if (d.n_inputs != 1 || d.n_outputs != 1 || d.index_space[0] == 0) {
            GGML_LOG_ERROR("gaudi-mock: unary: bad descriptor geometry\n");
            return -1;
        }
        const gaudi_tensor_view & x = d.tensors[0];
        const gaudi_tensor_view & o = d.tensors[1];
        if (x.element_size != 4 || o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: unary: non-f32 operand\n");
            return -1;
        }

        const uint32_t n  = o.dims[0];
        const float *  px = (const float *) x.device_addr;
        float *        po = (float *) o.device_addr;

        for (uint32_t i = 0; i < n; i++) {
            const float v = px[i];
            switch (mode) {
                case 0: po[i] = v / (1.0f + std::exp(-v)); break;
                case 1: po[i] = 1.0f / (1.0f + std::exp(-v)); break;
                default:
                    po[i] = v > 20.0f ? v : std::log1p(std::exp(v));
                    break;
            }
        }
        return 0;
    }

  public:
    explicit mock_launcher(int fd = -1) : compute_(gaudi_mock_env_compute()), fd_(fd) {
        GGML_LOG_INFO("gaudi-mock: launcher up (compute %s, fd %d)\n", compute_ ? "on" : "off", fd_);
        // Device attestation: a correctness gate greps for the hlthunk line and
        // fails on this one. The mock's CPU compute produces the *same text* as
        // the device, so text equality alone cannot tell the two apart.
        fprintf(stderr, "[gaudi-device] MOCK launcher: no Gaudi device — every op is CPU-computed "
                        "(compute %s)\n", compute_ ? "on" : "off");
    }

    ~mock_launcher() override {
        for (auto & [bytes, s] : scratch_) {
            (void) bytes;
            hlthunk_memory_unmap(fd_, s.va);
            hlthunk_device_memory_free(fd_, s.handle);
        }
    }

    int device_fd() const override { return fd_; }

    // same contract as the hlthunk launcher's scratch: launcher-owned,
    // cached by size. Under the CI stub a device VA is a host pointer, so the
    // CPU-compute path below reads/writes the same buffer the kernels would.
    uint64_t scratch(size_t bytes) override {
        if (fd_ < 0 || bytes == 0) {
            return 0;
        }
        return scratch_keyed((uint64_t) bytes, bytes);
    }

    uint64_t scratch_keyed(uint64_t key, size_t bytes) {
        const auto it = scratch_.find(key);
        if (it != scratch_.end()) {
            note_scratch_handout(it->second.va, bytes);
            return it->second.va;
        }
        const uint64_t handle = hlthunk_device_memory_alloc(fd_, bytes, 0, true, false);
        const uint64_t va     = handle != 0 ? hlthunk_device_memory_map(fd_, handle, 0) : 0;
        if (va == 0) {
            GGML_LOG_ERROR("gaudi-mock: scratch: %zu B alloc/map failed%c", bytes, 10);
            return 0;
        }
        scratch_[key] = scratch_alloc{ handle, va };
        note_scratch_handout(va, bytes);
        return va;
    }

    // MUL_MAT GEMV: w {K,N} FCD-first, x {K}, out {N}; one work item per row
    int compute_gemv_f32(const gaudi_launch_desc & d) {
        if (d.n_inputs != 2 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: ggml_gemv_f32: bad descriptor geometry%c", 10);
            return -1;
        }

        const gaudi_tensor_view & x = d.tensors[0];
        const gaudi_tensor_view & w = d.tensors[1];
        const gaudi_tensor_view & o = d.tensors[2];

        if (x.element_size != 4 || w.element_size != 4 || o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: ggml_gemv_f32: non-f32 operand%c", 10);
            return -1;
        }

        const uint32_t k  = w.dims[0];
        // rank trim (gaudi-ops): an N=1 weight goes out 1-D, so dims[1]==0
        // means a single column
        const uint32_t n  = w.dims[1] == 0 ? 1u : w.dims[1];
        const uint32_t nt = o.dims[1] == 0 ? 1u : o.dims[1];  // K16: batch columns

        const float * px = (const float *) x.device_addr;
        const float * pw = (const float *) w.device_addr;
        float *       po = (float *) o.device_addr;

        for (uint32_t c = 0; c < nt; c++) {
            for (uint32_t row = 0; row < n; row++) {
                float acc = 0.0f;
                for (uint32_t i = 0; i < k; i++) {
                    acc += px[c * k + i] * pw[row * k + i];
                }
                po[c * n + row] = acc;
            }
        }

        return 0;
    }

    // MUL_MAT GEMV with 2-byte float weights (bf16 / f16): identical math to
    // the f32 kernel after the upconvert, which is exact for both (a bf16 is
    // the top half of its f32; f16 -> f32 widens the mantissa losslessly), so
    // the mock reference matches what the TPC kernel computes up to
    // accumulation order.
    int compute_gemv_w2(const gaudi_launch_desc & d, bool bf16) {
        if (d.n_inputs != 2 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: %s: bad descriptor geometry%c", bf16 ? "ggml_gemv_bf16" : "ggml_gemv_f16",
                           10);
            return -1;
        }

        const gaudi_tensor_view & x = d.tensors[0];
        const gaudi_tensor_view & w = d.tensors[1];
        const gaudi_tensor_view & o = d.tensors[2];

        if (x.element_size != 4 || w.element_size != 2 || o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: %s: wrong operand widths (x %u, w %u, o %u)%c",
                           bf16 ? "ggml_gemv_bf16" : "ggml_gemv_f16", x.element_size, w.element_size,
                           o.element_size, 10);
            return -1;
        }

        const uint32_t k = w.dims[0];
        const uint32_t n = w.dims[1] == 0 ? 1u : w.dims[1];

        const float *    px = (const float *) x.device_addr;
        const uint16_t * pw = (const uint16_t *) w.device_addr;
        float *          po = (float *) o.device_addr;

        for (uint32_t row = 0; row < n; row++) {
            float acc = 0.0f;
            for (uint32_t i = 0; i < k; i++) {
                const uint16_t h = pw[row * k + i];
                acc += px[i] * (bf16 ? GGML_BF16_TO_FP32(ggml_bf16_t{ h }) : GGML_FP16_TO_FP32(h));
            }
            po[row] = acc;
        }

        return 0;
    }

    // h133/K15: the wide-activation cast (ggml_cast_f32_to_f16/_bf16). The
    // descriptor is {K, n_tok} f32 in, {K, n_tok} 2-byte out; the kernel is an
    // elementwise convert (no arithmetic).
    int compute_cast_f32_x(const gaudi_launch_desc & d, bool bf16) {
        if (d.n_inputs != 1 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: %s: bad descriptor geometry%c",
                           bf16 ? "ggml_cast_f32_to_bf16" : "ggml_cast_f32_to_f16", 10);
            return -1;
        }
        const gaudi_tensor_view & x = d.tensors[0];
        const gaudi_tensor_view & o = d.tensors[1];
        if (x.element_size != 4 || o.element_size != 2) {
            GGML_LOG_ERROR("gaudi-mock: %s: wrong operand widths%c",
                           bf16 ? "ggml_cast_f32_to_bf16" : "ggml_cast_f32_to_f16", 10);
            return -1;
        }
        const uint32_t k  = x.dims[0];
        const uint32_t nc = x.dims[1] == 0 ? 1u : x.dims[1];
        const float *  px = (const float *) x.device_addr;
        if (bf16) {
            ggml_bf16_t * po = (ggml_bf16_t *) o.device_addr;
            for (uint32_t i = 0; i < k * nc; i++) {
                po[i] = GGML_FP32_TO_BF16(px[i]);
            }
        } else {
            uint16_t * po = (uint16_t *) o.device_addr;
            for (uint32_t i = 0; i < k * nc; i++) {
                po[i] = GGML_FP32_TO_FP16(px[i]);
            }
        }
        return 0;
    }

    // h1422 Job 2: f16 -> f32 widen (ggml_cast_f16_to_f32[_u4]); elementwise.
    int compute_cast_f16_to_f32(const gaudi_launch_desc & d) {
        if (d.n_inputs != 1 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: ggml_cast_f16_to_f32: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & x = d.tensors[0];
        const gaudi_tensor_view & o = d.tensors[1];
        if (x.element_size != 2 || o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: ggml_cast_f16_to_f32: wrong operand widths%c", 10);
            return -1;
        }
        const uint32_t d0 = x.dims[0];
        const uint32_t d1 = x.dims[1] == 0 ? 1u : x.dims[1];
        const uint32_t d2 = x.dims[2] == 0 ? 1u : x.dims[2];
        const uint16_t *      ps = (const uint16_t *) x.device_addr;
        float *               po = (float *) o.device_addr;
        for (uint32_t i = 0; i < d0 * d1 * d2; i++) {
            po[i] = GGML_FP16_TO_FP32(ps[i]);
        }
        return 0;
    }

    // K3/K15: the 16-bit-ACTIVATION GEMV (ggml_gemv_f16a/_bf16a). Descriptor:
    // activation {K,1} 2-byte, weight {K,N} FCD-first 2-byte, out {N} f32. The
    // dot is the upconvert body's with the activation already narrowed.
    int compute_gemv_wide_act(const gaudi_launch_desc & d, bool bf16) {
        const char * name = bf16 ? "ggml_gemv_bf16a" : "ggml_gemv_f16a";
        if (d.n_inputs != 2 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: %s: bad descriptor geometry%c", name, 10);
            return -1;
        }
        const gaudi_tensor_view & x = d.tensors[0];
        const gaudi_tensor_view & w = d.tensors[1];
        const gaudi_tensor_view & o = d.tensors[2];
        if (x.element_size != 2 || w.element_size != 2 || o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: %s: wrong operand widths%c", name, 10);
            return -1;
        }
        const uint32_t k = w.dims[0];
        const uint32_t n = w.dims[1] == 0 ? 1u : w.dims[1];
        const uint16_t * pa = (const uint16_t *) x.device_addr;
        const uint16_t * pw = (const uint16_t *) w.device_addr;
        float *          po = (float *) o.device_addr;
        for (uint32_t row = 0; row < n; row++) {
            float acc = 0.0f;
            for (uint32_t i = 0; i < k; i++) {
                const float a = bf16 ? GGML_BF16_TO_FP32(ggml_bf16_t{ pa[i] }) : GGML_FP16_TO_FP32(pa[i]);
                const float wv = bf16 ? GGML_BF16_TO_FP32(ggml_bf16_t{ pw[(size_t) row * k + i] })
                                      : GGML_FP16_TO_FP32(pw[(size_t) row * k + i]);
                acc += a * wv;
            }
            po[row] = acc;
        }
        return 0;
    }

    // h270/h354: the PACK=1 quantizer (ggml_quantize_q8_1_pack). Same q/d
    // arithmetic as ggml_quantize_q8_1 plus the blk128 GEMV's activation plane:
    // byte l of vector j = code 8j + (l&7), four 256-B vectors per 32-k block.
    int compute_quantize_q8_1_pack(const gaudi_launch_desc & d, bool xd_in_plane = false) {
        if (d.n_inputs != 1 || d.n_outputs != 3) {
            GGML_LOG_ERROR("gaudi-mock: ggml_quantize_q8_1_pack: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & x  = d.tensors[0];
        const gaudi_tensor_view & xq = d.tensors[1];
        const gaudi_tensor_view & xd = d.tensors[2];
        const gaudi_tensor_view & xp = d.tensors[3];
        if (x.element_size != 4 || xq.element_size != 1 || xd.element_size != 4 || xp.element_size != 1) {
            GGML_LOG_ERROR("gaudi-mock: ggml_quantize_q8_1_pack: wrong operand widths%c", 10);
            return -1;
        }
        const uint32_t k  = x.dims[0];
        const uint32_t nb = k / 32;
        const uint32_t nc = x.dims[1] == 0 ? 1u : x.dims[1];
        const float *  px = (const float *) x.device_addr;
        int8_t *       pq = (int8_t *) xq.device_addr;
        float *        pd = (float *) xd.device_addr;
        uint8_t *      pp = (uint8_t *) xp.device_addr;

        for (uint32_t c = 0; c < nc; c++) {
            for (uint32_t b = 0; b < nb; b++) {
                const uint32_t k0 = b * 32;
                float          amax = 0.0f;
                for (uint32_t i = 0; i < 32; i++) {
                    const float v = fabsf(px[c * k + k0 + i]);
                    amax          = v > amax ? v : amax;
                }
                const float scale = amax / 63.0f;
                const float id    = amax != 0.0f ? 1.0f / scale : 0.0f;
                for (uint32_t i = 0; i < 32; i++) {
                    float q = px[c * k + k0 + i] * id;
                    q       = q > 63.0f ? 63.0f : (q < -63.0f ? -63.0f : q);
                    pq[c * k + k0 + i] = (int8_t) roundf(q);
                }
                pd[c * nb + b] = scale;
                // the plane: four 256-B vectors per block, byte l = code 8j+(l&7)
                for (uint32_t j = 0; j < 4; j++) {
                    for (uint32_t l = 0; l < 256; l++) {
                        pp[(size_t) c * nb * 1024 + (size_t) b * 1024 + (size_t) j * 256 + l] =
                            (uint8_t) pq[c * k + k0 + 8 * j + (l & 7)];
                    }
                }
                // h1234: XD_IN_PLANE -- the exact f32 bits stored to x_d at
                // f32 element 2 of every 64-byte group of all four vectors
                // (the 16 positions the xp GEMV broadcasts from).
                if (xd_in_plane) {
                    for (uint32_t j = 0; j < 4; j++) {
                        for (uint32_t t = 0; t < 4; t++) {
                            memcpy(&pp[(size_t) c * nb * 1024 + (size_t) b * 1024 +
                                       (size_t) j * 256 + 8 + 64 * t], &scale, 4);
                        }
                    }
                }
            }
        }
        return 0;
    }


    // Q2: activation quantizer reference — x {K} f32 -> x_q {K} i8, x_d
    // {K/32} f32. Same arithmetic as the TPC kernel (amax/63, clamp to
    // +/-63 — the 7-bit range the GEMV's 8-deep int16 chain needs); the
    // kernel rounds half-to-even, this rounds half away from zero, which can
    // differ by one count on an exact tie.
    int compute_quantize_q8_1(const gaudi_launch_desc & d) {
        if (d.n_inputs != 1 || d.n_outputs != 2) {
            GGML_LOG_ERROR("gaudi-mock: ggml_quantize_q8_1: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & x  = d.tensors[0];
        const gaudi_tensor_view & xq = d.tensors[1];
        const gaudi_tensor_view & xd = d.tensors[2];
        if (x.element_size != 4 || xq.element_size != 1 || xd.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: ggml_quantize_q8_1: wrong operand widths%c", 10);
            return -1;
        }

        const uint32_t k  = x.dims[0];
        const uint32_t nb = k / 32;
        const uint32_t nc = x.dims[1] == 0 ? 1u : x.dims[1];  // K16: batch columns
        const float *  px = (const float *) x.device_addr;
        int8_t *       pq = (int8_t *) xq.device_addr;
        float *        pd = (float *) xd.device_addr;

        for (uint32_t c = 0; c < nc; c++) {
            for (uint32_t b = 0; b < nb; b++) {
                const uint32_t k0 = b * 32;
                float          amax = 0.0f;
                for (uint32_t i = 0; i < 32; i++) {
                    const float v = fabsf(px[c * k + k0 + i]);
                    amax          = v > amax ? v : amax;
                }
                const float scale = amax / 63.0f;
                const float id    = amax != 0.0f ? 1.0f / scale : 0.0f;
                for (uint32_t i = 0; i < 32; i++) {
                    float q = px[c * k + k0 + i] * id;
                    q       = q > 63.0f ? 63.0f : (q < -63.0f ? -63.0f : q);
                    pq[c * k + k0 + i] = (int8_t) roundf(q);
                }
                pd[c * nb + b] = scale;
            }
        }
        return 0;
    }

    // D1: the quantizer variant that also emits the per-block sum of the
    // quantized values (Q4_K's affine min term). Same q/d arithmetic as above;
    // the sum is over the int8 counts, so it is exact.
    int compute_quantize_q8_1s(const gaudi_launch_desc & d) {
        if (d.n_inputs != 1 || d.n_outputs != 3) {
            GGML_LOG_ERROR("gaudi-mock: ggml_quantize_q8_1s: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & x  = d.tensors[0];
        const gaudi_tensor_view & xq = d.tensors[1];
        const gaudi_tensor_view & xd = d.tensors[2];
        const gaudi_tensor_view & xs = d.tensors[3];
        if (x.element_size != 4 || xq.element_size != 1 || xd.element_size != 4 ||
            xs.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: ggml_quantize_q8_1s: wrong operand widths%c", 10);
            return -1;
        }

        const uint32_t k  = x.dims[0];
        const uint32_t nb = k / 32;
        const uint32_t nc = x.dims[1] == 0 ? 1u : x.dims[1];  // K16: batch columns
        const float *  px = (const float *) x.device_addr;
        int8_t *       pq = (int8_t *) xq.device_addr;
        float *        pd = (float *) xd.device_addr;
        float *        ps = (float *) xs.device_addr;

        for (uint32_t c = 0; c < nc; c++) {
            for (uint32_t b = 0; b < nb; b++) {
                const uint32_t k0 = b * 32;
                float          amax = 0.0f;
                for (uint32_t i = 0; i < 32; i++) {
                    const float v = fabsf(px[c * k + k0 + i]);
                    amax          = v > amax ? v : amax;
                }
                const float scale = amax / 63.0f;
                const float id    = amax != 0.0f ? 1.0f / scale : 0.0f;
                int         sum   = 0;
                for (uint32_t i = 0; i < 32; i++) {
                    float q = px[c * k + k0 + i] * id;
                    q       = q > 63.0f ? 63.0f : (q < -63.0f ? -63.0f : q);
                    const int8_t qi    = (int8_t) roundf(q);
                    pq[c * k + k0 + i] = qi;
                    sum += qi;
                }
                pd[c * nb + b] = scale;
                ps[c * nb + b] = (float) sum;
            }
        }
        return 0;
    }


    // statement of the kernel's data contract (q8_0-plan.md §3): within each
    // 256-row block, byte position p carries row (p>>1) + 128*(p&1), and the
    // weight scales stay in natural row order.
    //
    // h354: `x` may be the `_bc` seam's 4-byte i32 view {K/4, n} (one packed
    // load feeds four broadcasts); the byte arithmetic is identical, so the
    // true K is recovered from the element size. One core serves the single
    // body, the `_bc` literal and both halves of the D4/V+K fused pair.
    void gemv_q8_0_half(const gaudi_tensor_view & x, const gaudi_tensor_view & xd,
                        const gaudi_tensor_view & wq, const gaudi_tensor_view & wd,
                        const gaudi_tensor_view & o) {
        const uint32_t k     = x.element_size == 4 ? x.dims[0] * 4u : x.dims[0];
        const uint32_t nb    = k / 32;
        const uint32_t n_pad = wd.dims[0];  // padded rows (repack multiple of 256)
        const uint32_t n     = o.dims[0];   // real rows: the tail store is predicated on this
        const uint32_t nc    = o.dims[1] == 0 ? 1u : o.dims[1];  // K16: batch columns

        const int8_t *   qx = (const int8_t *) x.device_addr;
        const float *    dx = (const float *) xd.device_addr;
        const int8_t *   qw = (const int8_t *) wq.device_addr;
        const uint16_t * dw = (const uint16_t *) wd.device_addr;
        float *          po = (float *) o.device_addr;

        for (uint32_t c = 0; c < nc; c++) {
            for (uint32_t row = 0; row < n; row++) {
                const uint32_t blk = row / 256;
                const uint32_t loc = row % 256;
                const uint32_t pos = blk * 256 + (4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1));
                float          acc = 0.0f;
                for (uint32_t b = 0; b < nb; b++) {
                    int32_t isum = 0;
                    for (uint32_t kk = 0; kk < 32; kk++) {
                        isum += (int32_t) qw[(size_t) (b * 32 + kk) * n_pad + pos] *
                                (int32_t) qx[c * k + b * 32 + kk];
                    }
                    acc += (float) isum * GGML_FP16_TO_FP32(dw[(size_t) b * n_pad + row]) * dx[c * nb + b];
                }
                po[c * n + row] = acc;
            }
        }
    }

    int compute_gemv_q8_0(const gaudi_launch_desc & d) {
        if (d.n_inputs != 4 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: ggml_gemv_q8_0_lanes: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & x  = d.tensors[0];  // x_q {K} (or {K/4} es=4 for _bc)
        const gaudi_tensor_view & xd = d.tensors[1];  // x_d {K/32}
        const gaudi_tensor_view & wq = d.tensors[2];  // w_q flat {N*K}
        const gaudi_tensor_view & wd = d.tensors[3];  // w_d {N, K/32}
        const gaudi_tensor_view & o  = d.tensors[4];

        if ((x.element_size != 1 && x.element_size != 4) || xd.element_size != 4 || wq.element_size != 1 ||
            wd.element_size != 2 || o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: ggml_gemv_q8_0_lanes: wrong operand widths%c", 10);
            return -1;
        }

        gemv_q8_0_half(x, xd, wq, wd, o);
        return 0;
    }

    // h354: the D4 / V+K fused Q8_0 gate/up pair (ggml_gemv_q8_0_lanes_gu).
    // One launch, two independent GEMVs (up, gate) over the same activation
    // and the same repacked-plane arithmetic as the single body above.
    int compute_gemv_pair_q8_0(const gaudi_launch_desc & d) {
        if (d.n_inputs != 6 || d.n_outputs != 2) {
            GGML_LOG_ERROR("gaudi-mock: ggml_gemv_q8_0_lanes_gu: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & x   = d.tensors[0];
        const gaudi_tensor_view & xd  = d.tensors[1];
        const gaudi_tensor_view & wqu = d.tensors[2];
        const gaudi_tensor_view & wdu = d.tensors[3];
        const gaudi_tensor_view & wqg = d.tensors[4];
        const gaudi_tensor_view & wdg = d.tensors[5];
        const gaudi_tensor_view & ou  = d.tensors[6];
        const gaudi_tensor_view & og  = d.tensors[7];
        if (x.element_size != 1 || xd.element_size != 4 || wqu.element_size != 1 || wdu.element_size != 2 ||
            wqg.element_size != 1 || wdg.element_size != 2 || ou.element_size != 4 || og.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: ggml_gemv_q8_0_lanes_gu: wrong operand widths%c", 10);
            return -1;
        }
        gemv_q8_0_half(x, xd, wqu, wdu, ou);
        gemv_q8_0_half(x, xd, wqg, wdg, og);
        return 0;
    }

    // K22 split-K reference: same dot as compute_gemv_q8_0, but each item owns
    // one K slice and writes a partial into {N, S, n} (dim0 = row, dim1 = slice,
    // dim2 = column). Honest per-slice accumulation on purpose -- the mock is
    // what proves the slicing/boundary math, so it must not take a shortcut
    // that a wrong slice boundary would still pass.
    int compute_gemv_q8_0_splitk(const gaudi_launch_desc & d) {
        if (d.n_inputs != 4 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: ggml_gemv_q8_0_lanes_splitk: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & x  = d.tensors[0];
        const gaudi_tensor_view & xd = d.tensors[1];
        const gaudi_tensor_view & wq = d.tensors[2];
        const gaudi_tensor_view & wd = d.tensors[3];
        const gaudi_tensor_view & pt = d.tensors[4];

        const uint32_t k  = x.dims[0];
        const uint32_t nb = k / 32;
        const uint32_t n  = wd.dims[0];  // padded rows
        const uint32_t S  = pt.dims[1];  // slices
        const uint32_t nc = pt.dims[2] == 0 ? 1u : pt.dims[2];
        const uint32_t rows = pt.dims[0];

        const int8_t *   qx = (const int8_t *) x.device_addr;
        const float *    dx = (const float *) xd.device_addr;
        const int8_t *   qw = (const int8_t *) wq.device_addr;
        const uint16_t * dw = (const uint16_t *) wd.device_addr;
        float *          po = (float *) pt.device_addr;

        for (uint32_t c = 0; c < nc; c++) {
            for (uint32_t row = 0; row < rows; row++) {
                const uint32_t blk = row / 256;
                const uint32_t loc = row % 256;
                const uint32_t pos = blk * 256 + (4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1));
                for (uint32_t s = 0; s < S; s++) {
                    const uint32_t b0 = (s * nb) / S;
                    const uint32_t b1 = ((s + 1) * nb) / S;
                    float          acc = 0.0f;
                    for (uint32_t b = b0; b < b1; b++) {
                        int32_t isum = 0;
                        for (uint32_t kk = 0; kk < 32; kk++) {
                            isum += (int32_t) qw[(size_t) (b * 32 + kk) * n + pos] *
                                    (int32_t) qx[c * k + b * 32 + kk];
                        }
                        acc += (float) isum * GGML_FP16_TO_FP32(dw[(size_t) b * n + row]) * dx[c * nb + b];
                    }
                    po[((size_t) c * S + s) * rows + row] = acc;
                }
            }
        }
        return 0;
    }

    // K22 reduce reference: out[row, c] = sum_s partial[row, s, c].
    int compute_reduce_splitk(const gaudi_launch_desc & d) {
        if (d.n_inputs != 1 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: ggml_reduce_splitk: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & pt = d.tensors[0];
        const gaudi_tensor_view & o  = d.tensors[1];

        const uint32_t rows = o.dims[0];
        const uint32_t S    = pt.dims[1];
        const uint32_t nc   = o.dims[1] == 0 ? 1u : o.dims[1];

        const float * pp = (const float *) pt.device_addr;
        float *       po = (float *) o.device_addr;

        for (uint32_t c = 0; c < nc; c++) {
            for (uint32_t row = 0; row < rows; row++) {
                double acc = 0.0;
                for (uint32_t s = 0; s < S; s++) {
                    acc += (double) pp[((size_t) c * S + s) * rows + row];
                }
                po[c * rows + row] = (float) acc;
            }
        }
        return 0;
    }

    // Q4_0 GEMV reference over the same repacked layout. One packed byte per
    // (row, 2 weights); ggml's block order puts element j in the low nibble
    // and element j+16 in the high nibble, so the two weights a byte carries
    // are NOT adjacent. The `-8` bias is the Q4_0 offset.
    void gemv_q4_0_half(const gaudi_tensor_view & x, const gaudi_tensor_view & xd,
                        const gaudi_tensor_view & wq, const gaudi_tensor_view & wd,
                        const gaudi_tensor_view & o) {
        const uint32_t k     = x.dims[0];
        const uint32_t nb    = k / 32;
        const uint32_t n_pad = wd.dims[0];
        const uint32_t n     = o.dims[0];
        const uint32_t nc    = o.dims[1] == 0 ? 1u : o.dims[1];  // K16: batch columns

        const int8_t *   qx = (const int8_t *) x.device_addr;
        const float *    dx = (const float *) xd.device_addr;
        const uint8_t *  qw = (const uint8_t *) wq.device_addr;
        const uint16_t * dw = (const uint16_t *) wd.device_addr;
        float *          po = (float *) o.device_addr;

        for (uint32_t c = 0; c < nc; c++) {
            for (uint32_t row = 0; row < n; row++) {
                const uint32_t blk = row / 256;
                const uint32_t loc = row % 256;
                const uint32_t pos = blk * 256 + (4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1));
                float          acc = 0.0f;
                for (uint32_t b = 0; b < nb; b++) {
                    int32_t isum = 0;
                    for (uint32_t j = 0; j < 16; j++) {
                        const uint8_t byte = qw[(size_t) (b * 16 + j) * n_pad + pos];
                        isum += ((int32_t) (byte & 0x0F) - 8) * (int32_t) qx[c * k + b * 32 + j];
                        isum += ((int32_t) (byte >> 4) - 8) * (int32_t) qx[c * k + b * 32 + j + 16];
                    }
                    acc += (float) isum * GGML_FP16_TO_FP32(dw[(size_t) b * n_pad + row]) * dx[c * nb + b];
                }
                po[c * n + row] = acc;
            }
        }
    }

    int compute_gemv_q4_0(const gaudi_launch_desc & d) {
        if (d.n_inputs != 4 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: ggml_gemv_q4_0_lanes: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & x  = d.tensors[0];  // x_q {K}
        const gaudi_tensor_view & xd = d.tensors[1];  // x_d {K/32}
        const gaudi_tensor_view & wq = d.tensors[2];  // w_q flat {(K/2)*N_pad}
        const gaudi_tensor_view & wd = d.tensors[3];  // w_d {N_pad, K/32}
        const gaudi_tensor_view & o  = d.tensors[4];

        if (x.element_size != 1 || xd.element_size != 4 || wq.element_size != 1 || wd.element_size != 2 ||
            o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: ggml_gemv_q4_0_lanes: wrong operand widths%c", 10);
            return -1;
        }

        gemv_q4_0_half(x, xd, wq, wd, o);
        return 0;
    }

    // h481: the Q4_0 GEMV with the bias epilogue. The matmul is
    // gemv_q4_0_half unchanged; the bias is then added to the stored f32 --
    // exactly the two-launch chain's ADD (an f32 store/load round-trip is
    // exact, so fl(acc) + b here is the same two operands in the same order).
    int compute_gemv_q4_0_bias(const gaudi_launch_desc & d) {
        if (d.n_inputs != 5 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: ggml_gemv_q4_0_bias: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & x    = d.tensors[0];  // x_q {K}
        const gaudi_tensor_view & xd   = d.tensors[1];  // x_d {K/32}
        const gaudi_tensor_view & wq   = d.tensors[2];  // w_q flat {(K/2)*N_pad}
        const gaudi_tensor_view & wd   = d.tensors[3];  // w_d {N_pad, K/32}
        const gaudi_tensor_view & bias = d.tensors[4];  // bias {N}
        const gaudi_tensor_view & o    = d.tensors[5];

        if (x.element_size != 1 || xd.element_size != 4 || wq.element_size != 1 || wd.element_size != 2 ||
            bias.element_size != 4 || o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: ggml_gemv_q4_0_bias: wrong operand widths%c", 10);
            return -1;
        }

        gemv_q4_0_half(x, xd, wq, wd, o);

        const uint32_t n  = o.dims[0];
        const uint32_t nc = o.dims[1] == 0 ? 1u : o.dims[1];
        const float *  pb = (const float *) bias.device_addr;
        float *        po = (float *) o.device_addr;
        for (uint32_t c = 0; c < nc; c++) {
            for (uint32_t row = 0; row < n; row++) {
                po[c * n + row] += pb[row];
            }
        }
        return 0;
    }

    // h354: the D4 Q4_0 gate/up pair (ggml_gemv_q4_0_lanes_gu). Same two-GEMV
    // shape as the Q8_0 pair, over the natural Q4_0 pack.
    int compute_gemv_pair_q4_0(const gaudi_launch_desc & d) {
        if (d.n_inputs != 6 || d.n_outputs != 2) {
            GGML_LOG_ERROR("gaudi-mock: ggml_gemv_q4_0_lanes_gu: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & x   = d.tensors[0];
        const gaudi_tensor_view & xd  = d.tensors[1];
        const gaudi_tensor_view & wqu = d.tensors[2];
        const gaudi_tensor_view & wdu = d.tensors[3];
        const gaudi_tensor_view & wqg = d.tensors[4];
        const gaudi_tensor_view & wdg = d.tensors[5];
        const gaudi_tensor_view & ou  = d.tensors[6];
        const gaudi_tensor_view & og  = d.tensors[7];
        if (x.element_size != 1 || xd.element_size != 4 || wqu.element_size != 1 || wdu.element_size != 2 ||
            wqg.element_size != 1 || wdg.element_size != 2 || ou.element_size != 4 || og.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: ggml_gemv_q4_0_lanes_gu: wrong operand widths%c", 10);
            return -1;
        }
        gemv_q4_0_half(x, xd, wqu, wdu, ou);
        gemv_q4_0_half(x, xd, wqg, wdg, og);
        return 0;
    }

    // h354: the shipped Q4_0 decode body on 512-row items
    // (ggml_gemv_q4_0_blk128shuf). The weight plane is 4 CONSECUTIVE k per
    // chunk at item*(nb*8192) + b*8192 + bi*2048 + cc*256 + 2r; the activation
    // is the pack kernel's 4 x 256-B plane (byte l of vector j = code
    // 8j + (l&7)); the arithmetic is `_lanes` with the -8 zero point.
    // h388: `probe` selects the prefill A/B body
    // (ggml_gemv_q4_0_lanes_tok_blk128probe). Its weight plane, MAC, fold and
    // scale are this body's; only the activation fetch differs (a flat k-major
    // int8 view instead of the packed 4 x 256-B plane).
    // h1237: the reader-only body (ggml_gemv_q4_0_blk128shuf_xr) is the
    // non-xp, non-probe form. Its plane is the SHIPPED packer's (dead bytes
    // unstuffed) and the block scale is x_d's, read as one 64-lane tensor row
    // per 64 blocks -- the same values dx[c*nb + b] the retired plain body's
    // scalar load read -- so the arithmetic below is that body's exactly; only
    // the name differs.
    int compute_gemv_q4_0_blk128(const gaudi_launch_desc & d, bool probe = false,
                                 bool xd_in_plane = false) {
        const char * const name =
            probe ? "ggml_gemv_q4_0_lanes_tok_blk128probe"
                  : xd_in_plane ? "ggml_gemv_q4_0_blk128shuf_xp"
                               : "ggml_gemv_q4_0_blk128shuf_xr";
        if (d.n_inputs != 4 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: %s: bad descriptor geometry%c", name, 10);
            return -1;
        }
        const gaudi_tensor_view & xp = d.tensors[0];  // packed activation plane {nb*1024, n}
        const gaudi_tensor_view & xd = d.tensors[1];  // x_d {nb, n}
        const gaudi_tensor_view & wq = d.tensors[2];  // w_q flat {(K/2)*N_pad}, 512-row items
        const gaudi_tensor_view & wd = d.tensors[3];  // w_d {N_pad, nb}
        const gaudi_tensor_view & o  = d.tensors[4];
        // the probe's x_q descriptor is {k/4, n} element size 4 (the `_bc`
        // 4-byte activation view); the shipped body's is the 1-byte plane.
        if (xp.element_size != (probe ? 4u : 1u) || xd.element_size != 4 || wq.element_size != 1 ||
            wd.element_size != 2 || o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: %s: wrong operand widths%c", name, 10);
            return -1;
        }

        const uint32_t nb    = xd.dims[0];
        const uint32_t n_pad = wd.dims[0];
        const uint32_t n     = o.dims[0];
        const uint32_t nc    = o.dims[1] == 0 ? 1u : o.dims[1];
        const uint32_t k     = nb * 32;

        const uint8_t *  pl = (const uint8_t *) xp.device_addr;
        const float *    dx = (const float *) xd.device_addr;
        const uint8_t *  qw = (const uint8_t *) wq.device_addr;
        const uint16_t * dw = (const uint16_t *) wd.device_addr;
        float *          po = (float *) o.device_addr;

        for (uint32_t c = 0; c < nc; c++) {
            for (uint32_t row = 0; row < n; row++) {
                const uint32_t item = row / 512;
                const uint32_t loc  = row % 512;
                const uint32_t bi   = loc / 128;
                const uint32_t r    = loc % 128;
                float          acc  = 0.0f;
                for (uint32_t b = 0; b < nb; b++) {
                    int32_t isum = 0;
                    for (uint32_t cc = 0; cc < 8; cc++) {
                        const size_t base = (size_t) item * (nb * 8192) + (size_t) b * 8192 +
                                            (size_t) bi * 2048 + (size_t) cc * 256 + 2 * r;
                        const uint8_t b0 = qw[base];
                        const uint8_t b1 = qw[base + 1];
                        const int     c0 = (b0 & 0x0F) - 8;  // element 4cc
                        const int     c1 = (b0 >> 4) - 8;    // element 4cc+1
                        const int     c2 = (b1 & 0x0F) - 8;  // element 4cc+2
                        const int     c3 = (b1 >> 4) - 8;    // element 4cc+3
                        const uint32_t e0 = 4 * cc;
                        int x0, x1, x2, x3;
                        if (probe) {
                            // h388: the probe's x_q is {k/4, n} element size 4 --
                            // contiguous k-major int8, so element e's byte is
                            // c*k + b*32 + e (the same four consecutive k the
                            // blk128 weight plane stores per chunk).
                            const size_t pbase = (size_t) c * k + (size_t) b * 32;
                            x0 = (int) (int8_t) pl[pbase + e0 + 0];
                            x1 = (int) (int8_t) pl[pbase + e0 + 1];
                            x2 = (int) (int8_t) pl[pbase + e0 + 2];
                            x3 = (int) (int8_t) pl[pbase + e0 + 3];
                        } else {
                            // plane byte for element e = vector (e/8), offset (e%8).
                            // The byte is a signed int8 activation code (x_q), not
                            // an unsigned count.
                            const size_t pbase = (size_t) c * nb * 1024 + (size_t) b * 1024;
                            x0 = (int) (int8_t) pl[pbase + (e0 >> 3) * 256 + (e0 & 7)];
                            x1 = (int) (int8_t) pl[pbase + ((e0 + 1) >> 3) * 256 + ((e0 + 1) & 7)];
                            x2 = (int) (int8_t) pl[pbase + ((e0 + 2) >> 3) * 256 + ((e0 + 2) & 7)];
                            x3 = (int) (int8_t) pl[pbase + ((e0 + 3) >> 3) * 256 + ((e0 + 3) & 7)];
                        }
                        isum += c0 * x0 + c1 * x1 + c2 * x2 + c3 * x3;
                    }
                    // h1234: the xp body reads the block scale from the plane's
                    // dead bytes (f32 element 2 of the block's first vector);
                    // the shipped body reads x_d.
                    float scale = dx[c * nb + b];
                    if (xd_in_plane) {
                        memcpy(&scale, &pl[(size_t) c * nb * 1024 + (size_t) b * 1024 + 8], 4);
                    }
                    acc += (float) isum * GGML_FP16_TO_FP32(dw[(size_t) b * n_pad + row]) * scale;
                }
                po[c * n + row] = acc;
            }
        }
        return 0;
    }

    // h1005: the bias-ONLY epilogue on the shipped blk128 body. Same descriptor
    // as compute_gemv_q4_0_blk128 (packed activation plane, 512-row items)
    // except the bias is a fifth input and the output moves to slot 5. The
    // matmul is unchanged; the bias is added to the stored f32 in place -- the
    // chain's ADD on the same two operands in the same order (fl(acc) + b).
    // h1239 item 3: `xd_reader` names the reader-only fused body
    // (ggml_gemv_q4_0_blk128bias_xr). It reads the block scale from the PLAIN
    // x_d tensor -- as one 64-lane row per 64 blocks, broadcasting lane
    // b - 64*g, which is dx[c*nb + b] for every real block -- and ignores the
    // plane's dead bytes, so the arithmetic below is the shipped fused body's
    // exactly; only the name differs (the same contract as the xr reader).
    int compute_gemv_q4_0_blk128bias(const gaudi_launch_desc & d, bool xd_reader = false) {
        const char * const name = xd_reader ? "ggml_gemv_q4_0_blk128bias_xr" : "ggml_gemv_q4_0_blk128bias";
        if (d.n_inputs != 5 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: %s: bad descriptor geometry%c", name, 10);
            return -1;
        }
        const gaudi_tensor_view & b = d.tensors[4];  // bias {N}
        const gaudi_tensor_view & o = d.tensors[5];
        if (b.element_size != 4 || o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: %s: wrong operand widths%c", name, 10);
            return -1;
        }

        // h1250: the fused body is generic over (n, k) -- 512-row items and the
        // k/32 block loop cover the 27B's 5120x{6144,17408} AND every Q4_0
        // model's residual pairs the widened gate adds (the 1B's 2048x2048
        // attn_out and 2048x8192 ffn_out). Under GGML_GAUDI_GEMV_BIAS_BLK128=
        // all accept that arm explicitly with the ops gate's own predicate; the
        // default arm keeps the caller-driven geometry byte-for-byte (this body
        // is only named once the gate admitted the shape). The arithmetic below
        // reuses the generic blk128 body, so no per-shape code is needed.
        if (blk128bias_all()) {
            const uint32_t gn = o.dims[0];                     // out N
            const uint32_t gk = d.tensors[1].dims[0] * 32;     // x_d dim0 == k/32
            if (gn < 512 || (gn % 512) != 0 || (gk % 32) != 0) {
                GGML_LOG_ERROR("gaudi-mock: %s: shape outside the widened gate (n %u, k %u)%c",
                               name, gn, gk, 10);
                return -1;
            }
        }

        // reuse the blk128 matmul with the output moved into slot 4 (x_d is the
        // scale source in both bodies -- never the plane)
        gaudi_launch_desc base = d;
        base.tensors[4] = d.tensors[5];
        base.n_inputs   = 4;
        base.n_outputs  = 1;
        if (compute_gemv_q4_0_blk128(base, /*probe*/ false) != 0) {
            return -1;
        }

        const uint32_t n  = o.dims[0];
        const uint32_t nc = o.dims[1] == 0 ? 1u : o.dims[1];
        const float *  pb = (const float *) b.device_addr;
        float *        po = (float *) o.device_addr;
        for (uint32_t c = 0; c < nc; c++) {
            for (uint32_t row = 0; row < n; row++) {
                po[c * n + row] += pb[row];
            }
        }
        return 0;
    }

    // Q6_K (D1) reference over the repacked layout. The weight byte is the raw
    // 6-bit code (the MAC adds -32); the scale plane is one fp16 per (row,
    // 16-element sub-block), already
    // holding d * scales[s], so the dot is 16 products per scale. The activation
    // scale stays on the quantizer's 32-element grid, which is two sub-blocks.
    int compute_gemv_q6_k(const gaudi_launch_desc & d) {
        if (d.n_inputs != 4 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: ggml_gemv_q6_k_lanes: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & x  = d.tensors[0];  // x_q {K, n}
        const gaudi_tensor_view & xd = d.tensors[1];  // x_d {K/32, n}
        const gaudi_tensor_view & wq = d.tensors[2];  // w_q flat {K*N_pad}
        const gaudi_tensor_view & wd = d.tensors[3];  // w_d {N_pad, K/16}
        const gaudi_tensor_view & o  = d.tensors[4];

        if (x.element_size != 1 || xd.element_size != 4 || wq.element_size != 1 || wd.element_size != 2 ||
            o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: ggml_gemv_q6_k_lanes: wrong operand widths%c", 10);
            return -1;
        }

        const uint32_t k     = x.dims[0];
        const uint32_t nb    = k / 32;
        const uint32_t nsb   = k / 16;
        const uint32_t n_pad = wd.dims[0];
        const uint32_t n     = o.dims[0];
        const uint32_t nc    = o.dims[1] == 0 ? 1u : o.dims[1];  // K16: batch columns

        const int8_t *   qx = (const int8_t *) x.device_addr;
        const float *    dx = (const float *) xd.device_addr;
        const int8_t *   qw = (const int8_t *) wq.device_addr;
        const uint16_t * dw = (const uint16_t *) wd.device_addr;
        float *          po = (float *) o.device_addr;

        for (uint32_t c = 0; c < nc; c++) {
            for (uint32_t row = 0; row < n; row++) {
                const uint32_t blk = row / 256;
                const uint32_t loc = row % 256;
                const uint32_t pos = blk * 256 + (4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1));
                float          acc = 0.0f;
                for (uint32_t sb = 0; sb < nsb; sb++) {
                    int32_t isum = 0;
                    for (uint32_t kk = 0; kk < 16; kk++) {
                        // the plane holds the raw 6-bit code; -32 is the Q6_K
                        // zero point, which the device MAC adds
                        isum += ((int32_t) qw[(size_t) (sb * 16 + kk) * n_pad + pos] - 32) *
                                (int32_t) qx[c * k + sb * 16 + kk];
                    }
                    acc += (float) isum * GGML_FP16_TO_FP32(dw[(size_t) sb * n_pad + row]) *
                           dx[c * nb + sb / 2];
                }
                po[c * n + row] = acc;
            }
        }
        return 0;
    }

    // Q4_K (D1) reference over the repacked planes. Q4_K is affine —
    // `d*sc*q - dmin*m` — so per 32-element sub-block the dot is
    // `(int dot * w_d - w_m * block_sum) * activation_scale`. The packed byte
    // carries element 32s+j in its LOW nibble and 32s+j+16 in its HIGH one
    // (the repack re-pairs ggml's (j, j+32) so both belong to one sub-block).
    void gemv_q4_k_half(const gaudi_tensor_view & x, const gaudi_tensor_view & xd,
                        const gaudi_tensor_view & xs, const gaudi_tensor_view & wq,
                        const gaudi_tensor_view & wd, const gaudi_tensor_view & wm,
                        const gaudi_tensor_view & o) {
        const uint32_t k      = x.dims[0];
        const uint32_t nb     = k / 32;
        const uint32_t n_pad  = wd.dims[0];
        const uint32_t n      = o.dims[0];
        const uint32_t nc     = o.dims[1] == 0 ? 1u : o.dims[1];  // K16: batch columns

        const int8_t *   qx = (const int8_t *) x.device_addr;
        const float *    dx = (const float *) xd.device_addr;
        const float *    sx = (const float *) xs.device_addr;
        const uint8_t *  qw = (const uint8_t *) wq.device_addr;
        const uint16_t * dw = (const uint16_t *) wd.device_addr;
        const uint16_t * mw = (const uint16_t *) wm.device_addr;
        float *          po = (float *) o.device_addr;

        for (uint32_t c = 0; c < nc; c++) {
            for (uint32_t row = 0; row < n; row++) {
                const uint32_t blk = row / 256;
                const uint32_t loc = row % 256;
                const uint32_t pos =
                    blk * 256 + (4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1));
                float acc = 0.0f;
                for (uint32_t s = 0; s < nb; s++) {
                    int32_t isum = 0;
                    for (uint32_t j = 0; j < 16; j++) {
                        const uint8_t byte = qw[(size_t) (s * 16 + j) * n_pad + pos];
                        isum += (int32_t) (byte & 0x0F) * (int32_t) qx[c * k + s * 32 + j];
                        isum += (int32_t) (byte >> 4) * (int32_t) qx[c * k + s * 32 + j + 16];
                    }
                    const float scale = GGML_FP16_TO_FP32(dw[(size_t) s * n_pad + row]);
                    const float mn    = GGML_FP16_TO_FP32(mw[(size_t) s * n_pad + row]);
                    acc += ((float) isum * scale - mn * sx[c * nb + s]) * dx[c * nb + s];
                }
                po[c * n + row] = acc;
            }
        }
    }

    int compute_gemv_q4_k(const gaudi_launch_desc & d) {
        if (d.n_inputs != 6 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: ggml_gemv_q4_k_lanes: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & x  = d.tensors[0];  // x_q {K, n}
        const gaudi_tensor_view & xd = d.tensors[1];  // x_d {K/32, n}
        const gaudi_tensor_view & xs = d.tensors[2];  // x_s {K/32, n}
        const gaudi_tensor_view & wq = d.tensors[3];  // w_q flat {(K/2)*N_pad}
        const gaudi_tensor_view & wd = d.tensors[4];  // w_d {N_pad, K/32}
        const gaudi_tensor_view & wm = d.tensors[5];  // w_m {N_pad, K/32}
        const gaudi_tensor_view & o  = d.tensors[6];

        if (x.element_size != 1 || xd.element_size != 4 || xs.element_size != 4 ||
            wq.element_size != 1 || wd.element_size != 2 || wm.element_size != 2 ||
            o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: ggml_gemv_q4_k_lanes: wrong operand widths%c", 10);
            return -1;
        }

        gemv_q4_k_half(x, xd, xs, wq, wd, wm, o);
        return 0;
    }

    // Q5_K (K37) reference over the repacked planes. Q4_K's affine arithmetic
    // with a one-byte-per-element code plane: dst = (dot * w_d - w_m * sum) *
    // activation_scale per 32-element sub-block.
    void gemv_q5_k_half(const gaudi_tensor_view & x, const gaudi_tensor_view & xd,
                        const gaudi_tensor_view & xs, const gaudi_tensor_view & wq,
                        const gaudi_tensor_view & wd, const gaudi_tensor_view & wm,
                        const gaudi_tensor_view & o) {
        const uint32_t k     = x.dims[0];
        const uint32_t nb    = k / 32;
        const uint32_t n_pad = wd.dims[0];
        const uint32_t n     = o.dims[0];
        const uint32_t nc    = o.dims[1] == 0 ? 1u : o.dims[1];  // K16: batch columns

        const int8_t *   qx = (const int8_t *) x.device_addr;
        const float *    dx = (const float *) xd.device_addr;
        const float *    sx = (const float *) xs.device_addr;
        const uint8_t *  qw = (const uint8_t *) wq.device_addr;
        const uint16_t * dw = (const uint16_t *) wd.device_addr;
        const uint16_t * mw = (const uint16_t *) wm.device_addr;
        float *          po = (float *) o.device_addr;

        for (uint32_t c = 0; c < nc; c++) {
            for (uint32_t row = 0; row < n; row++) {
                const uint32_t blk = row / 256;
                const uint32_t loc = row % 256;
                const uint32_t pos =
                    blk * 256 + (4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1));
                float acc = 0.0f;
                for (uint32_t s = 0; s < nb; s++) {
                    int32_t isum = 0;
                    for (uint32_t m = 0; m < 32; m++) {
                        const uint8_t code = qw[(size_t) (s * 32 + m) * n_pad + pos];
                        isum += (int32_t) code * (int32_t) qx[c * k + s * 32 + m];
                    }
                    const float scale = GGML_FP16_TO_FP32(dw[(size_t) s * n_pad + row]);
                    const float mn    = GGML_FP16_TO_FP32(mw[(size_t) s * n_pad + row]);
                    acc += ((float) isum * scale - mn * sx[c * nb + s]) * dx[c * nb + s];
                }
                po[c * n + row] = acc;
            }
        }
    }

    int compute_gemv_q5_k(const gaudi_launch_desc & d) {
        if (d.n_inputs != 6 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: ggml_gemv_q5_k_lanes: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & x  = d.tensors[0];  // x_q {K, n}
        const gaudi_tensor_view & xd = d.tensors[1];  // x_d {K/32, n}
        const gaudi_tensor_view & xs = d.tensors[2];  // x_s {K/32, n}
        const gaudi_tensor_view & wq = d.tensors[3];  // w_q flat {K*N_pad}
        const gaudi_tensor_view & wd = d.tensors[4];  // w_d {N_pad, K/32}
        const gaudi_tensor_view & wm = d.tensors[5];  // w_m {N_pad, K/32}
        const gaudi_tensor_view & o  = d.tensors[6];

        if (x.element_size != 1 || xd.element_size != 4 || xs.element_size != 4 ||
            wq.element_size != 1 || wd.element_size != 2 || wm.element_size != 2 ||
            o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: ggml_gemv_q5_k_lanes: wrong operand widths%c", 10);
            return -1;
        }

        gemv_q5_k_half(x, xd, xs, wq, wd, wm, o);
        return 0;
    }

    // h354: the D4 affine gate/up pair (ggml_gemv_q4_k_lanes_gu /
    // ggml_gemv_q5_k_lanes_gu), 11 records: activation (q, d, s), up
    // (q, d, m), gate (q, d, m), out up, out gate. The per-half arithmetic is
    // the single body above.
    int compute_gemv_pair_affine(const gaudi_launch_desc & d, bool q5k) {
        const char * name = q5k ? "ggml_gemv_q5_k_lanes_gu" : "ggml_gemv_q4_k_lanes_gu";
        if (d.n_inputs != 9 || d.n_outputs != 2) {
            GGML_LOG_ERROR("gaudi-mock: %s: bad descriptor geometry%c", name, 10);
            return -1;
        }
        const gaudi_tensor_view & x   = d.tensors[0];
        const gaudi_tensor_view & xd  = d.tensors[1];
        const gaudi_tensor_view & xs  = d.tensors[2];
        const gaudi_tensor_view & wqu = d.tensors[3];
        const gaudi_tensor_view & wdu = d.tensors[4];
        const gaudi_tensor_view & wmu = d.tensors[5];
        const gaudi_tensor_view & wqg = d.tensors[6];
        const gaudi_tensor_view & wdg = d.tensors[7];
        const gaudi_tensor_view & wmg = d.tensors[8];
        const gaudi_tensor_view & ou  = d.tensors[9];
        const gaudi_tensor_view & og  = d.tensors[10];
        if (x.element_size != 1 || xd.element_size != 4 || xs.element_size != 4 ||
            wqu.element_size != 1 || wdu.element_size != 2 || wmu.element_size != 2 ||
            wqg.element_size != 1 || wdg.element_size != 2 || wmg.element_size != 2 ||
            ou.element_size != 4 || og.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: %s: wrong operand widths%c", name, 10);
            return -1;
        }
        if (q5k) {
            gemv_q5_k_half(x, xd, xs, wqu, wdu, wmu, ou);
            gemv_q5_k_half(x, xd, xs, wqg, wdg, wmg, og);
        } else {
            gemv_q4_k_half(x, xd, xs, wqu, wdu, wmu, ou);
            gemv_q4_k_half(x, xd, xs, wqg, wdg, wmg, og);
        }
        return 0;
    }

    // MXFP4 (K19) reference over the repacked planes: the packed byte is Q4_0's,
    // the nibble decodes through ggml's E2M1-doubled table (kvalues_fp4), and
    // the block scale is f32 = 2^(e-128).
    int compute_gemv_mxfp4(const gaudi_launch_desc & d) {
        if (d.n_inputs != 5 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: ggml_gemv_mxfp4_lanes: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & x  = d.tensors[0];  // x_q {K, n}
        const gaudi_tensor_view & xd = d.tensors[1];  // x_d {K/32, n}
        const gaudi_tensor_view & wq = d.tensors[2];  // w_q flat {(K/2)*N_pad}
        const gaudi_tensor_view & wd = d.tensors[3];  // w_d {N_pad, K/32} f32
        const gaudi_tensor_view & lt = d.tensors[4];  // lut {256}
        const gaudi_tensor_view & o  = d.tensors[5];

        if (x.element_size != 1 || xd.element_size != 4 || wq.element_size != 1 ||
            wd.element_size != 4 || lt.element_size != 1 || o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: ggml_gemv_mxfp4_lanes: wrong operand widths%c", 10);
            return -1;
        }

        const uint32_t k     = x.dims[0];
        const uint32_t nb    = k / 32;
        const uint32_t n_pad = wd.dims[0];
        const uint32_t n     = o.dims[0];
        const uint32_t nc    = o.dims[1] == 0 ? 1u : o.dims[1];  // K16: batch columns

        const int8_t *  qx = (const int8_t *) x.device_addr;
        const float *   dx = (const float *) xd.device_addr;
        const uint8_t * qw = (const uint8_t *) wq.device_addr;
        const float *   dw = (const float *) wd.device_addr;
        const int8_t *  lt8 = (const int8_t *) lt.device_addr;
        float *         po = (float *) o.device_addr;

        for (uint32_t c = 0; c < nc; c++) {
            for (uint32_t row = 0; row < n; row++) {
                const uint32_t blk = row / 256;
                const uint32_t loc = row % 256;
                const uint32_t pos = blk * 256 + (4 * (loc & 63) + 2 * ((loc >> 7) & 1) + ((loc >> 6) & 1));
                float          acc = 0.0f;
                for (uint32_t b = 0; b < nb; b++) {
                    int32_t isum = 0;
                    for (uint32_t j = 0; j < 16; j++) {
                        const uint8_t byte = qw[(size_t) (b * 16 + j) * n_pad + pos];
                        isum += (int32_t) lt8[(byte & 0x0F) & 15] * (int32_t) qx[c * k + b * 32 + j];
                        isum += (int32_t) lt8[(byte >> 4) & 15] * (int32_t) qx[c * k + b * 32 + j + 16];
                    }
                    acc += (float) isum * dw[(size_t) b * n_pad + row] * dx[c * nb + b];
                }
                po[c * n + row] = acc;
            }
        }
        return 0;
    }

    // D7: elementwise multiply over {K, rows} planes; b is {K} (broadcast) or
    // {K, rows}. Descriptors are {K, rows} so the layout is plain row-major.
    int compute_mul_f32(const gaudi_launch_desc & d) {
        if (d.n_inputs != 2 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: ggml_mul_f32: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & a = d.tensors[0];
        const gaudi_tensor_view & b = d.tensors[1];
        const gaudi_tensor_view & o = d.tensors[2];
        if (a.element_size != 4 || b.element_size != 4 || o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: ggml_mul_f32: non-f32 operand%c", 10);
            return -1;
        }
        const uint32_t k    = o.dims[0];
        const uint32_t rows = o.dims[1] == 0 ? 1u : o.dims[1];
        const bool     bc   = b.dims[1] == 0;

        const float * pa = (const float *) a.device_addr;
        const float * pb = (const float *) b.device_addr;
        float *       po = (float *) o.device_addr;
        for (uint32_t row = 0; row < rows; row++) {
            for (uint32_t i = 0; i < k; i++) {
                po[(size_t) row * k + i] = pa[(size_t) row * k + i] * pb[bc ? i : (size_t) row * k + i];
            }
        }
        return 0;
    }

    // D7: RMS norm reference — the CPU contract: mean of squares over the row,
    // then x * 1/sqrt(mean + eps).
    int compute_rms_norm_f32(const gaudi_launch_desc & d) {
        if (d.n_inputs != 2 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: ggml_rms_norm_f32: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & x   = d.tensors[0];
        const gaudi_tensor_view & eps = d.tensors[1];
        const gaudi_tensor_view & o   = d.tensors[2];
        if (x.element_size != 4 || eps.element_size != 4 || o.element_size != 4 || eps.dims[0] != 1) {
            GGML_LOG_ERROR("gaudi-mock: ggml_rms_norm_f32: wrong operand widths%c", 10);
            return -1;
        }
        const uint32_t k    = o.dims[0];
        const uint32_t rows = o.dims[1] == 0 ? 1u : o.dims[1];
        const float    e    = ((const float *) eps.device_addr)[0];

        const float * px = (const float *) x.device_addr;
        float *       po = (float *) o.device_addr;
        for (uint32_t row = 0; row < rows; row++) {
            double sum = 0.0;
            for (uint32_t i = 0; i < k; i++) {
                const double v = px[(size_t) row * k + i];
                sum += v * v;
            }
            const float scale = (float) (1.0 / std::sqrt(sum / (double) k + (double) e));
            for (uint32_t i = 0; i < k; i++) {
                po[(size_t) row * k + i] = px[(size_t) row * k + i] * scale;
            }
        }
        return 0;
    }

    // h192: RMS norm over an explicitly strided input view. The op gate only
    // admits dim0-unit f32 with dims 1-2 strided, and the dispatch passes
    // ELEMENT strides; the output is dense {k, ne1, ne2}. Same CPU contract.
    int compute_rms_norm_f32_strided(const gaudi_launch_desc & d) {
        if (d.n_inputs != 2 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: ggml_rms_norm_f32_strided: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & x   = d.tensors[0];
        const gaudi_tensor_view & eps = d.tensors[1];
        const gaudi_tensor_view & o   = d.tensors[2];
        if (x.element_size != 4 || eps.element_size != 4 || o.element_size != 4 || eps.dims[0] != 1) {
            GGML_LOG_ERROR("gaudi-mock: ggml_rms_norm_f32_strided: wrong operand widths%c", 10);
            return -1;
        }
        const uint32_t k   = o.dims[0];
        const uint32_t ne1 = o.dims[1] == 0 ? 1u : o.dims[1];
        const uint32_t ne2 = o.dims[2] == 0 ? 1u : o.dims[2];
        const uint32_t s0  = x.strides[0] != 0 ? x.strides[0] : 1u;
        const uint32_t s1  = x.strides[1] != 0 ? x.strides[1] : k;
        const uint32_t s2  = x.strides[2] != 0 ? x.strides[2] : k * ne1;
        if (s0 != 1) {
            GGML_LOG_ERROR("gaudi-mock: ggml_rms_norm_f32_strided: non-unit dim0 stride%c", 10);
            return -1;
        }
        const float e = ((const float *) eps.device_addr)[0];

        const float * px = (const float *) x.device_addr;
        float *       po = (float *) o.device_addr;
        for (uint32_t h = 0; h < ne1; h++) {
            for (uint32_t t = 0; t < ne2; t++) {
                const float * row = px + (size_t) h * s1 + (size_t) t * s2;
                double        sum = 0.0;
                for (uint32_t i = 0; i < k; i++) {
                    const double v = row[i];
                    sum += v * v;
                }
                const float  scale = (float) (1.0 / std::sqrt(sum / (double) k + (double) e));
                float *      out   = po + ((size_t) t * ne1 + h) * k;
                for (uint32_t i = 0; i < k; i++) {
                    out[i] = row[i] * scale;
                }
            }
        }
        return 0;
    }

    // D7: fused SwiGLU reference: out = silu(a) * b
    int compute_swiglu_f32(const gaudi_launch_desc & d) {
        if (d.n_inputs != 2 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: ggml_swiglu_f32: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & a = d.tensors[0];
        const gaudi_tensor_view & b = d.tensors[1];
        const gaudi_tensor_view & o = d.tensors[2];
        if (a.element_size != 4 || b.element_size != 4 || o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: ggml_swiglu_f32: non-f32 operand%c", 10);
            return -1;
        }
        const uint32_t k    = o.dims[0];
        const uint32_t rows = o.dims[1] == 0 ? 1u : o.dims[1];
        const float *  pa   = (const float *) a.device_addr;
        const float *  pb   = (const float *) b.device_addr;
        float *        po   = (float *) o.device_addr;
        for (size_t i = 0; i < (size_t) k * rows; i++) {
            const float g = pa[i];
            po[i] = (g / (1.0f + expf(-g))) * pb[i];
        }
        return 0;
    }

    // P1b: RoPE reference over the descriptor's tables. The kernel computes
    // cos/sin on the device with a polynomial, the mock uses libm, so a
    // card-vs-mock diff of these outputs is at the 1e-6 level, not zero.
    int compute_rope_f32(const gaudi_launch_desc & d) {
        if (d.n_inputs != 5 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: ggml_rope_f32: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & x   = d.tensors[0];
        const gaudi_tensor_view & tab = d.tensors[2];
        const gaudi_tensor_view & o   = d.tensors[5];
        if (x.element_size != 4 || tab.element_size != 4 || o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: ggml_rope_f32: non-f32 operand%c", 10);
            return -1;
        }
        const uint32_t nd = x.dims[0];
        const uint32_t nh = x.dims[1] == 0 ? 1u : x.dims[1];
        const uint32_t nt = x.dims[2] == 0 ? 1u : x.dims[2];

        const int32_t * pos = (const int32_t *) d.tensors[1].device_addr;
        const float *   inv = (const float *) tab.device_addr;
        const float *   sgn = inv + nd;
        const float     af  = *(const float *) d.tensors[3].device_addr;

        const float * px = (const float *) x.device_addr;
        float *       po = (float *) o.device_addr;

        for (uint32_t t = 0; t < nt; t++) {
            for (uint32_t h = 0; h < nh; h++) {
                const size_t row = ((size_t) t * nh + h) * nd;
                for (uint32_t l = 0; l < nd; l++) {
                    const double th = (double) pos[t] * (double) inv[l];
                    const double c  = std::cos(th) * (double) af;
                    const double s  = std::sin(th) * (double) af;
                    po[row + l] = (float) ((double) px[row + l] * c +
                                           (double) px[row + (l ^ 1)] * s * (double) sgn[l]);
                }
            }
        }
        return 0;
    }

    // h20: GET_ROWS gather — the mirror of set_rows, with the index naming the
    // *read* row. The index is i32 (ggml_get_rows' contract).
    int compute_get_rows(const gaudi_launch_desc & d) {
        if (d.n_inputs != 2 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: get_rows: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & table = d.tensors[0];
        const gaudi_tensor_view & o     = d.tensors[2];
        const uint32_t            nc    = o.dims[0];
        const uint32_t            nr    = o.dims[1] == 0 ? 1u : o.dims[1];

        const int32_t * idx = (const int32_t *) d.tensors[1].device_addr;
        const float *   pt  = (const float *) table.device_addr;
        for (uint32_t t = 0; t < nr; t++) {
            const int32_t row = idx[t];
            for (uint32_t c = 0; c < nc; c++) {
                ((float *) o.device_addr)[(size_t) t * nc + c] = pt[(size_t) row * nc + c];
            }
        }
        return 0;
    }

    // h21/h42: f32 copy. Both operands are declared with the same {N0, N1, N2}
    // extents; dense tensors leave strides zero (FCD-derived), the conv-state
    // update passes explicit element strides on both sides.
    int compute_copy_f32(const gaudi_launch_desc & d) {
        if (d.n_inputs != 1 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: copy: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & a = d.tensors[0];
        const gaudi_tensor_view & o = d.tensors[1];
        if (a.element_size != 4 || o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: copy: wrong operand widths%c", 10);
            return -1;
        }
        const uint32_t n0 = o.dims[0];
        const uint32_t n1 = o.dims[1] == 0 ? 1u : o.dims[1];
        const uint32_t n2 = o.dims[2] == 0 ? 1u : o.dims[2];
        if (a.dims[0] != n0 || (a.dims[1] == 0 ? 1u : a.dims[1]) != n1 ||
            (a.dims[2] == 0 ? 1u : a.dims[2]) != n2) {
            GGML_LOG_ERROR("gaudi-mock: copy: operand extents differ%c", 10);
            return -1;
        }
        auto stride = [](const gaudi_tensor_view & t, int i) -> uint32_t {
            if (t.strides[i] != 0) {
                return t.strides[i];
            }
            uint32_t s = 1;
            for (int j = 0; j < i; j++) {
                s *= t.dims[j] == 0 ? 1u : t.dims[j];
            }
            return s;
        };
        const float * ps = (const float *) a.device_addr;
        float *       po = (float *) o.device_addr;
        for (uint32_t i2 = 0; i2 < n2; i2++) {
            for (uint32_t i1 = 0; i1 < n1; i1++) {
                for (uint32_t i0 = 0; i0 < n0; i0++) {
                    const size_t si = (size_t) i0 * stride(a, 0) + (size_t) i1 * stride(a, 1) +
                                      (size_t) i2 * stride(a, 2);
                    const size_t di = (size_t) i0 * stride(o, 0) + (size_t) i1 * stride(o, 1) +
                                      (size_t) i2 * stride(o, 2);
                    po[di] = ps[si];
                }
            }
        }
        return 0;
    }

    // h299: the packed conv-state copy (decode view form). The input's
    // device_addr is the VIEW base (one element into the dense {4, C} concat
    // plane), so src element [i2*4C + 4c + k] is conv_input[i2*4C + 4c + 1 + k].
    int compute_copy_packed_f32(const gaudi_launch_desc & d) {
        if (d.n_inputs != 1 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: copy_packed: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & a = d.tensors[0];
        const gaudi_tensor_view & o = d.tensors[1];
        if (a.element_size != 4 || o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: copy_packed: wrong operand widths%c", 10);
            return -1;
        }
        const uint32_t nsrc = a.dims[0];   // 4C-1
        const uint32_t ndst = o.dims[0];   // 3C
        const uint32_t s    = o.dims[2] == 0 ? 1u : o.dims[2];
        if (ndst == 0 || ndst % 3 != 0 || nsrc != (ndst / 3) * 4 - 1) {
            GGML_LOG_ERROR("gaudi-mock: copy_packed: extents %u/%u%c", nsrc, ndst, 10);
            return -1;
        }
        const uint32_t c    = ndst / 3;
        const uint32_t ssrc = a.strides[2] != 0 ? a.strides[2] : nsrc + 1;  // 4C
        const uint32_t sdst = o.strides[2] != 0 ? o.strides[2] : ndst;      // 3C
        const float * ps = (const float *) a.device_addr;
        float *       po = (float *) o.device_addr;
        for (uint32_t i2 = 0; i2 < s; i2++) {
            for (uint32_t ch = 0; ch < c; ch++) {
                for (uint32_t k = 0; k < 3; k++) {
                    po[(size_t) i2 * sdst + 3 * ch + k] = ps[(size_t) i2 * ssrc + 4 * ch + k];
                }
            }
        }
        return 0;
    }

    // h54: GGML_OP_CONCAT along dim 0. a and b carry explicit element strides
    // (the delta tower's b is the transposed qkv view), the output is dense.
    int compute_concat_f32(const gaudi_launch_desc & d) {
        if (d.n_inputs != 2 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: concat: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & a = d.tensors[0];
        const gaudi_tensor_view & b = d.tensors[1];
        const gaudi_tensor_view & o = d.tensors[2];
        if (a.element_size != 4 || b.element_size != 4 || o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: concat: non-f32 operand%c", 10);
            return -1;
        }
        const uint32_t n0 = a.dims[0];
        const uint32_t n1 = b.dims[0];
        const uint32_t d1 = o.dims[1] == 0 ? 1u : o.dims[1];
        const uint32_t d2 = o.dims[2] == 0 ? 1u : o.dims[2];
        const uint32_t d3 = o.dims[3] == 0 ? 1u : o.dims[3];
        if (n0 == 0 || n1 == 0 || o.dims[0] != n0 + n1) {
            GGML_LOG_ERROR("gaudi-mock: concat: extent mismatch%c", 10);
            return -1;
        }
        // element strides: explicit when the dispatch set them, FCD otherwise
        auto stride = [](const gaudi_tensor_view & t, int i) -> uint32_t {
            if (t.strides[i] != 0) {
                return t.strides[i];
            }
            uint32_t s = 1;
            for (int j = 0; j < i; j++) {
                s *= t.dims[j] == 0 ? 1u : t.dims[j];
            }
            return s;
        };
        for (uint32_t i3 = 0; i3 < d3; i3++) {
            for (uint32_t i2 = 0; i2 < d2; i2++) {
                for (uint32_t i1 = 0; i1 < d1; i1++) {
                    for (uint32_t i0 = 0; i0 < n0; i0++) {
                        const size_t si = (size_t) i0 * stride(a, 0) + (size_t) i1 * stride(a, 1) +
                                          (size_t) i2 * stride(a, 2) + (size_t) i3 * stride(a, 3);
                        const size_t di = (size_t) i0 * stride(o, 0) + (size_t) i1 * stride(o, 1) +
                                          (size_t) i2 * stride(o, 2) + (size_t) i3 * stride(o, 3);
                        ((float *) o.device_addr)[di] = ((const float *) a.device_addr)[si];
                    }
                    for (uint32_t i0 = 0; i0 < n1; i0++) {
                        const size_t si = (size_t) i0 * stride(b, 0) + (size_t) i1 * stride(b, 1) +
                                          (size_t) i2 * stride(b, 2) + (size_t) i3 * stride(b, 3);
                        const size_t di = (size_t) (n0 + i0) * stride(o, 0) + (size_t) i1 * stride(o, 1) +
                                          (size_t) i2 * stride(o, 2) + (size_t) i3 * stride(o, 3);
                        ((float *) o.device_addr)[di] = ((const float *) b.device_addr)[si];
                    }
                }
            }
        }
        return 0;
    }

    // h21: the delta-net recurrence (GDA gate form, K = 1), taken from ggml's
    // own CPU reference so the stub computes what the card computes.
    int compute_gated_delta_net_f32(const gaudi_launch_desc & d) {
        if (d.n_inputs != 6 || d.n_outputs != 2) {
            GGML_LOG_ERROR("gaudi-mock: gated_delta_net: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & q  = d.tensors[0];
        const gaudi_tensor_view & k  = d.tensors[1];
        const gaudi_tensor_view & v  = d.tensors[2];
        const gaudi_tensor_view & g  = d.tensors[3];
        const gaudi_tensor_view & b  = d.tensors[4];
        const gaudi_tensor_view & s  = d.tensors[5];
        const gaudi_tensor_view & ao = d.tensors[6];
        const gaudi_tensor_view & so = d.tensors[7];

        const uint32_t sv = s.dims[0];
        const uint32_t hv = v.dims[1] == 0 ? 1u : v.dims[1];
        const uint32_t nt = v.dims[2] == 0 ? 1u : v.dims[2];
        const uint32_t hq = q.dims[1] == 0 ? 1u : q.dims[1];
        const uint32_t hk = k.dims[1] == 0 ? 1u : k.dims[1];

        // element strides: explicit when the dispatch set them, FCD otherwise
        auto stride = [](const gaudi_tensor_view & t, int i) -> uint32_t {
            if (t.strides[i] != 0) {
                return t.strides[i];
            }
            uint32_t s = 1;
            for (int j = 0; j < i; j++) {
                s *= t.dims[j] == 0 ? 1u : t.dims[j];
            }
            return s;
        };
        auto at = [](const gaudi_tensor_view & t, uint32_t o) -> float * {
            return (float *) t.device_addr + o;
        };
        std::vector<double> st((size_t) sv * sv * hv);
        for (uint32_t h = 0; h < hv; h++) {
            for (uint32_t j = 0; j < sv; j++) {
                for (uint32_t i = 0; i < sv; i++) {
                    st[((size_t) h * sv + j) * sv + i] =
                        at(s, i * stride(s, 0) + j * stride(s, 1) + h * stride(s, 2))[0];
                }
            }
        }
        const double inv_sqrt = 1.0 / std::sqrt((double) sv);
        for (uint32_t h = 0; h < hv; h++) {
            const uint32_t qh = h % hq;
            const uint32_t kh = h % hk;
            for (uint32_t t = 0; t < nt; t++) {
                const double eg = std::exp((double) at(g, h * stride(g, 1) + t * stride(g, 2))[0]);
                const double bt = at(b, h * stride(b, 1) + t * stride(b, 2))[0];
                for (size_t i = 0; i < (size_t) sv * sv; i++) {
                    st[(size_t) h * sv * sv + i] *= eg;
                }
                for (uint32_t j = 0; j < sv; j++) {
                    double dot = 0.0;
                    for (uint32_t i = 0; i < sv; i++) {
                        dot += st[((size_t) h * sv + j) * sv + i] *
                               at(k, i * stride(k, 0) + kh * stride(k, 1) + t * stride(k, 2))[0];
                    }
                    const double vj = at(v, j * stride(v, 0) + h * stride(v, 1) + t * stride(v, 2))[0];
                    const double dj = (vj - dot) * bt;
                    for (uint32_t i = 0; i < sv; i++) {
                        st[((size_t) h * sv + j) * sv + i] +=
                            at(k, i * stride(k, 0) + kh * stride(k, 1) + t * stride(k, 2))[0] * dj;
                    }
                }
                for (uint32_t j = 0; j < sv; j++) {
                    double dot = 0.0;
                    for (uint32_t i = 0; i < sv; i++) {
                        dot += st[((size_t) h * sv + j) * sv + i] *
                               at(q, i * stride(q, 0) + qh * stride(q, 1) + t * stride(q, 2))[0];
                    }
                    at(ao, j * stride(ao, 0) + h * stride(ao, 1) + t * stride(ao, 2))[0] =
                        (float) (dot * inv_sqrt);
                }
            }
        }
        for (uint32_t h = 0; h < hv; h++) {
            for (uint32_t j = 0; j < sv; j++) {
                for (uint32_t i = 0; i < sv; i++) {
                    at(so, i * stride(so, 0) + j * stride(so, 1) + h * stride(so, 2))[0] =
                        (float) st[((size_t) h * sv + j) * sv + i];
                }
            }
        }
        return 0;
    }

    // P1b: the KV-cache scatter. idx is the i64 plane seen as i32 pairs, so
    // the destination row of source row t is element 2t.
    int compute_set_rows(const gaudi_launch_desc & d, bool f16) {
        if (d.n_inputs != 2 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: set_rows: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & s = d.tensors[0];
        const gaudi_tensor_view & o = d.tensors[2];
        const uint32_t            nc = s.dims[0];
        const uint32_t            nr = s.dims[1] == 0 ? 1u : s.dims[1];

        const int32_t * idx = (const int32_t *) d.tensors[1].device_addr;
        const float *   ps  = (const float *) s.device_addr;
        for (uint32_t t = 0; t < nr; t++) {
            const int32_t row = idx[2 * t];
            for (uint32_t c = 0; c < nc; c++) {
                const float v = ps[(size_t) t * nc + c];
                if (f16) {
                    ((ggml_fp16_t *) o.device_addr)[(size_t) row * nc + c] = GGML_FP32_TO_FP16(v);
                } else {
                    ((float *) o.device_addr)[(size_t) row * nc + c] = v;
                }
            }
        }
        return 0;
    }

    // P1c / D8: fused attention reference (same online softmax, same mask
    // clamping). Operands are read through the descriptor strides, so the mock
    // services llama's permuted cache views and the row-major test layouts
    // alike. q and out are normalized by the dispatcher to {D, n_tok, n_head},
    // so one work item per (head, token) is exactly the kernel's loop.
    int compute_flash_attn_ext(const gaudi_launch_desc & d) {
        if (d.n_inputs != 5 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: ggml_flash_attn_ext_f32: bad descriptor geometry%c", 10);
            return -1;
        }
        const gaudi_tensor_view & q = d.tensors[0];
        const gaudi_tensor_view & k = d.tensors[1];
        const gaudi_tensor_view & v = d.tensors[2];
        const gaudi_tensor_view & m = d.tensors[3];
        const gaudi_tensor_view & o = d.tensors[5];

        const int   dk   = (int) q.dims[0];
        const int   ntok = q.dims[1] == 0 ? 1 : (int) q.dims[1];
        const int   nq   = q.dims[2] == 0 ? 1 : (int) q.dims[2];
        const int   nhk  = k.dims[1] == 0 ? 1 : (int) k.dims[1];
        const int   nkv  = k.dims[2] == 0 ? 1 : (int) k.dims[2];
        const float scale = *(const float *) d.tensors[4].device_addr;
        const int   gqa  = nq / nhk;

        auto step = [](const gaudi_tensor_view & t, int dim) -> size_t {
            if (t.strides[dim] != 0) {
                return t.strides[dim];
            }
            size_t s = 1;
            for (int i = 0; i < dim; i++) {
                s *= t.dims[i] == 0 ? 1 : t.dims[i];
            }
            return s;
        };
        auto ld = [&](const gaudi_tensor_view & t, int a, int b, int c) -> double {
            const size_t idx = (size_t) a + (size_t) b * step(t, 1) + (size_t) c * step(t, 2);
            if (t.element_size == 2) {
                return (double) GGML_FP16_TO_FP32(((const ggml_fp16_t *) t.device_addr)[idx]);
            }
            return (double) ((const float *) t.device_addr)[idx];
        };

        std::vector<double> acc((size_t) dk);
        for (int h = 0; h < nq; h++) {
            const int hk = h / gqa;
            for (int t = 0; t < ntok; t++) {
                double M = -1e30, S = 0.0;
                std::fill(acc.begin(), acc.end(), 0.0);
                for (int r = 0; r < nkv; r++) {
                    double dot = 0.0;
                    for (int e = 0; e < dk; e++) {
                        dot += ld(q, e, t, h) * ld(k, e, hk, r);
                    }
                    const double mv   = ld(m, r, t, 0);
                    const double s    = dot * (double) scale + mv;
                    const double Mn   = std::max(M, std::max(s, -1e30));
                    const double a    = std::exp(M - Mn);
                    const double p    = std::exp(s - Mn);
                    for (int e = 0; e < dk; e++) {
                        acc[e] = acc[e] * a + p * ld(v, e, hk, r);
                    }
                    S = S * a + p;
                    M = Mn;
                }
                const double s_inv = S > 0.0 ? 1.0 / S : 0.0;
                for (int e = 0; e < dk; e++) {
                    const size_t idx = (size_t) e + (size_t) t * step(o, 1) + (size_t) h * step(o, 2);
                    ((float *) o.device_addr)[idx] = (float) (acc[e] * s_inv);
                }
            }
        }
        return 0;
    }

    int launch(const gaudi_launch_desc & d) override {
        records_.push_back(d);

        // h292: the raw form is the work (a prebuilt CB), so the mock dumps its
        // carrier fields and does not try to CPU-compute a kernel. With the
        // seam off the branch is unreachable and the TPC path below is exactly
        // today's, byte for byte.
        if (d.raw.present != 0) {
            if (!gaudi_raw_dispatch_enabled()) {
                GGML_LOG_ERROR("gaudi-mock: raw dispatch present but GGML_GAUDI_RAW_DISPATCH is off (refused)\n");
                return -1;
            }
            gaudi_mock_dump_raw(d);
            return 0;
        }

        if (const char * dump = knob_getenv("GGML_GAUDI_DUMP_DESC"); dump != nullptr && dump[0] != '\0') {
            gaudi_mock_dump_desc(d);
        }

        if (!compute_) {
            return 0;
        }

        // h115/D16: the tail body is the same elementwise ADD with a predicated
        // last group -- the mock computes the full vector, which is what the
        // graph needs (the tail's extra lanes are padding in the mock's host
        // allocation and are never read by a consumer).
        if (strcmp(d.kernel_name, "ggml_add_f32") == 0 ||
            strcmp(d.kernel_name, "ggml_add_f32_tail") == 0) {
            return compute_add_f32(d);
        }

        // h354: the strict rank-1 broadcast ADD (ADD_BCAST, default ON).
        if (strcmp(d.kernel_name, "ggml_add_bcast_f32") == 0) {
            return compute_add_bcast_f32(d);
        }

        if (strcmp(d.kernel_name, "ggml_scale_f32") == 0) {
            return compute_scale_f32(d);
        }

        if (strcmp(d.kernel_name, "ggml_unary_silu") == 0) {
            return compute_unary_f32(d, 0);
        }

        if (strcmp(d.kernel_name, "ggml_unary_sigmoid") == 0) {
            return compute_unary_f32(d, 1);
        }

        if (strcmp(d.kernel_name, "ggml_unary_softplus") == 0) {
            return compute_unary_f32(d, 2);
        }

        if (strcmp(d.kernel_name, "ggml_gemv_bf16") == 0) {
            return compute_gemv_w2(d, /*bf16*/ true);
        }

        if (strcmp(d.kernel_name, "ggml_gemv_f16") == 0) {
            return compute_gemv_w2(d, /*bf16*/ false);
        }

        // h354: the wide-activation path (WIDE_ACT, default ON for a real
        // device): the cast and the 16-bit-activation GEMV.
        if (strcmp(d.kernel_name, "ggml_cast_f32_to_f16") == 0) {
            return compute_cast_f32_x(d, /*bf16*/ false);
        }

        if (strcmp(d.kernel_name, "ggml_cast_f32_to_bf16") == 0 ||
            strcmp(d.kernel_name, "ggml_cast_f32_to_bf16_u2") == 0) {
            return compute_cast_f32_x(d, /*bf16*/ true);
        }

        // h1422 Job 2: the unrolled f16->f32 widen (same elementwise convert).
        if (strcmp(d.kernel_name, "ggml_cast_f16_to_f32_u4") == 0 ||
            strcmp(d.kernel_name, "ggml_cast_f16_to_f32") == 0) {
            return compute_cast_f16_to_f32(d);
        }

        if (strcmp(d.kernel_name, "ggml_gemv_f16a") == 0) {
            return compute_gemv_wide_act(d, /*bf16*/ false);
        }

        if (strcmp(d.kernel_name, "ggml_gemv_bf16a") == 0) {
            return compute_gemv_wide_act(d, /*bf16*/ true);
        }

        // h1422: the BF16 decode GEMV body family (rows-per-item / K-unroll).
        // Same operands and arithmetic as gemv_bf16a; the mock computes the
        // full N-row dot regardless of the index space the descriptor carries.
        if (strcmp(d.kernel_name, "ggml_gemv_bf16a_r2") == 0 ||
            strcmp(d.kernel_name, "ggml_gemv_bf16a_r4") == 0 ||
            strcmp(d.kernel_name, "ggml_gemv_bf16a_r6") == 0 ||
            strcmp(d.kernel_name, "ggml_gemv_bf16a_r2g") == 0 ||
            strcmp(d.kernel_name, "ggml_gemv_bf16a_r4g") == 0 ||
            strcmp(d.kernel_name, "ggml_gemv_bf16a_k2") == 0) {
            return compute_gemv_wide_act(d, /*bf16*/ true);
        }

        if (strcmp(d.kernel_name, "ggml_quantize_q8_1") == 0) {
            return compute_quantize_q8_1(d);
        }

        if (strcmp(d.kernel_name, "ggml_quantize_q8_1s") == 0) {
            return compute_quantize_q8_1s(d);
        }

        // h354: the PACK=1 quantizer (blk128 seam) writes x_q, x_d and the
        // packed activation plane in one launch.
        if (strcmp(d.kernel_name, "ggml_quantize_q8_1_pack") == 0) {
            return compute_quantize_q8_1_pack(d);
        }

        // h1234: the PACK=1 quantizer with x_d's bits in the plane's dead bytes
        if (strcmp(d.kernel_name, "ggml_quantize_q8_1_pack_xp") == 0) {
            return compute_quantize_q8_1_pack(d, /*xd_in_plane=*/true);
        }

        if (strcmp(d.kernel_name, "ggml_gemv_q8_0_lanes") == 0 ||
            strcmp(d.kernel_name, "ggml_gemv_q8_0_lanes_tok4") == 0 ||
            // h354: the `_bc` seam reads x_q through a 4-byte i32 view; the
            // byte arithmetic is identical (compute_gemv_q8_0 recovers K).
            strcmp(d.kernel_name, "ggml_gemv_q8_0_lanes_bc") == 0 ||
            // h1273: the `_c` decode default reads x_d as a 64-lane tensor row
            // per 64 blocks; the arithmetic is bitwise the shipped body's, so
            // the same CPU reference models it.
            strcmp(d.kernel_name, "ggml_gemv_q8_0_lanes_c") == 0) {
            return compute_gemv_q8_0(d);
        }

        // h354: the D4 / V+K fused Q8_0 gate/up pair.
        if (strcmp(d.kernel_name, "ggml_gemv_q8_0_lanes_gu") == 0) {
            return compute_gemv_pair_q8_0(d);
        }

        // K44: the split-K column tile shares the operand set, partial plane
        // and arithmetic; the tiling is internal to the kernel's loop nest
        // (same precedent as the q4_k/q5_k token tiles below).
        if (strcmp(d.kernel_name, "ggml_gemv_q8_0_lanes_splitk4") == 0 ||
            strncmp(d.kernel_name, "ggml_gemv_q8_0_lanes_splitk4_tok", 32) == 0) {
            return compute_gemv_q8_0_splitk(d);
        }

        if (strcmp(d.kernel_name, "ggml_reduce_splitk") == 0) {
            return compute_reduce_splitk(d);
        }

        // the shipped Q4_0 kernels (K24 token tile, K26 zero-point form) are
        // the same arithmetic as `_lanes`: tiling and the MAC bias are
        // device-side choices, not semantic ones
        if (strcmp(d.kernel_name, "ggml_gemv_q4_0_lanes") == 0 ||
            strcmp(d.kernel_name, "ggml_gemv_q4_0_zp") == 0 ||
            strcmp(d.kernel_name, "ggml_gemv_q4_0_xhoist") == 0 ||
            strcmp(d.kernel_name, "ggml_gemv_q4_0_lanes_tok4") == 0 ||
            // h354: the column-split prefill tile is the same arithmetic.
            strcmp(d.kernel_name, "ggml_gemv_q4_0_lanes_tok_zw4_csplit") == 0 ||
            strcmp(d.kernel_name, "ggml_gemv_q4_0_lanes_tok_zw4") == 0) {
            return compute_gemv_q4_0(d);
        }

        // h481: the Q4_0 GEMV with the bias epilogue (a fifth bias operand).
        if (strcmp(d.kernel_name, "ggml_gemv_q4_0_bias") == 0) {
            return compute_gemv_q4_0_bias(d);
        }

        // h354: the shipped 512-row-item blk128 decode body.
        // h388: the prefill probe shares that body's weight plane/MAC/fold/
        // scale; only the activation fetch differs (see the handler).
        // h1253: the plain and rot bodies were retired; the stage probe's shuf
        // body launches the reader-only drop-in below.
        if (strcmp(d.kernel_name, "ggml_gemv_q4_0_lanes_tok_blk128probe") == 0) {
            return compute_gemv_q4_0_blk128(d, /*probe=*/true);
        }

        // h1234: the same body with the per-block scale read from the plane
        if (strcmp(d.kernel_name, "ggml_gemv_q4_0_blk128shuf_xp") == 0) {
            return compute_gemv_q4_0_blk128(d, /*probe=*/false, /*xd_in_plane=*/true);
        }

        // h1237: the reader-only body -- the plane is the SHIPPED packer's and
        // the scale is x_d's, so the arithmetic is the shipped body's exactly
        // (the device body reads x_d as a 64-lane tensor row per 64 blocks and
        // broadcasts lane b - 64*g; that is dx[c*nb + b] for every real block).
        // h1253: this is also the stage probe's shuf body now.
        if (strcmp(d.kernel_name, "ggml_gemv_q4_0_blk128shuf_xr") == 0) {
            return compute_gemv_q4_0_blk128(d, /*probe=*/false, /*xd_in_plane=*/false);
        }

        // h1239 item 3: the reader-only fused body (the shuf/bias stage drop-in;
        // the old fused body was retired at h1253). It reads the block scale
        // from x_d and ignores the plane's dead bytes, so the arithmetic is the
        // shipped fused body's exactly; only the name differs.
        if (strcmp(d.kernel_name, "ggml_gemv_q4_0_blk128bias_xr") == 0) {
            return compute_gemv_q4_0_blk128bias(d, /*xd_reader=*/true);
        }

        // h354: the D4 Q4_0 gate/up pair.
        if (strcmp(d.kernel_name, "ggml_gemv_q4_0_lanes_gu") == 0) {
            return compute_gemv_pair_q4_0(d);
        }

        // Prefix match so the A/B body (ggml_gemv_q6_k_lanes_pre_k21), the
        // token tile (ggml_gemv_q6_k_lanes_tok4) AND h1254's reader-only C form
        // (ggml_gemv_q6_k_lanes_c: same 4-operand geometry and arithmetic, only
        // the x_d read differs) still compute in --stub.
        if (strncmp(d.kernel_name, "ggml_gemv_q6_k_lanes", 20) == 0 ||
            // h354: the >=4-column prefill tile is a different literal; the
            // `q6_k_lanes` prefix does not match it.
            strcmp(d.kernel_name, "ggml_gemv_q6_k_tok4_uj2") == 0) {
            return compute_gemv_q6_k(d);
        }

        if (strcmp(d.kernel_name, "ggml_gemv_q4_k_lanes") == 0 ||
            strcmp(d.kernel_name, "ggml_gemv_q4_k_lanes_tok4") == 0 ||
            strncmp(d.kernel_name, "ggml_gemv_q4_k_tok", 18) == 0) {
            // K36: the token tile shares the operand set and arithmetic; the
            // tiling is internal to the kernel's loop nest
            return compute_gemv_q4_k(d);
        }

        // h354: the D4 affine Q4_K gate/up pair (11 records).
        if (strcmp(d.kernel_name, "ggml_gemv_q4_k_lanes_gu") == 0) {
            return compute_gemv_pair_affine(d, /*q5k*/ false);
        }

        if (strcmp(d.kernel_name, "ggml_gemv_mxfp4_lanes") == 0 ||
            strcmp(d.kernel_name, "ggml_gemv_mxfp4_lanes_tok4") == 0) {
            return compute_gemv_mxfp4(d);
        }

        // K37: Q5_K — same operand set as Q4_K, one code per byte
        if (strcmp(d.kernel_name, "ggml_gemv_q5_k_lanes") == 0 ||
            strcmp(d.kernel_name, "ggml_gemv_q5_k_lanes_tok4") == 0 ||
            strncmp(d.kernel_name, "ggml_gemv_q5_k_tok", 18) == 0) {
            return compute_gemv_q5_k(d);
        }

        // h354: the D4 affine Q5_K gate/up pair (11 records).
        if (strcmp(d.kernel_name, "ggml_gemv_q5_k_lanes_gu") == 0) {
            return compute_gemv_pair_affine(d, /*q5k*/ true);
        }

        // K38: IQ4_XS is MXFP4's arithmetic with the kvalues_iq4nl LUT
        if (strcmp(d.kernel_name, "ggml_gemv_iq4_xs_lanes") == 0 ||
            strcmp(d.kernel_name, "ggml_gemv_iq4_xs_lanes_tok4") == 0 ||
            strncmp(d.kernel_name, "ggml_gemv_iq4_xs_tok", 20) == 0) {
            return compute_gemv_mxfp4(d);
        }

        if (strcmp(d.kernel_name, "ggml_mul_f32") == 0) {
            return compute_mul_f32(d);
        }

        if (strcmp(d.kernel_name, "ggml_rms_norm_f32") == 0) {
            return compute_rms_norm_f32(d);
        }

        if (strcmp(d.kernel_name, "ggml_rms_norm_f32_strided") == 0) {
            return compute_rms_norm_f32_strided(d);
        }

        if (strcmp(d.kernel_name, "ggml_swiglu_f32") == 0) {
            return compute_swiglu_f32(d);
        }

        if (strcmp(d.kernel_name, "ggml_rope_f32") == 0) {
            return compute_rope_f32(d);
        }

        if (strcmp(d.kernel_name, "ggml_flash_attn_ext_f32") == 0 ||
            strcmp(d.kernel_name, "ggml_flash_attn_ext_f32_cephes") == 0 ||
            strcmp(d.kernel_name, "ggml_flash_attn_ext_f32_chains2") == 0) {
            return compute_flash_attn_ext(d);
        }

        if (strcmp(d.kernel_name, "ggml_set_rows_f16") == 0) {
            return compute_set_rows(d, /*f16*/ true);
        }

        if (strcmp(d.kernel_name, "ggml_get_rows_f32") == 0) {
            return compute_get_rows(d);
        }

        if (strcmp(d.kernel_name, "ggml_copy_f32") == 0) {
            return compute_copy_f32(d);
        }

        // h350: the SQZ packed conv copy is the shipped default (h347); both
        // names share one descriptor geometry and one logical copy, so one
        // handler serves both. The old name stays reachable as an A/B control.
        if (strcmp(d.kernel_name, "ggml_copy_packed_f32") == 0 ||
            strcmp(d.kernel_name, "ggml_copy_packed_f32_sqz0probe") == 0) {
            return compute_copy_packed_f32(d);
        }

        if (strcmp(d.kernel_name, "ggml_concat_f32") == 0) {
            return compute_concat_f32(d);
        }

        if (strcmp(d.kernel_name, "ggml_gated_delta_net_f32") == 0) {
            return compute_gated_delta_net_f32(d);
        }

        if (strcmp(d.kernel_name, "ggml_set_rows_f32") == 0) {
            return compute_set_rows(d, /*f16*/ false);
        }

        // block-GEMV variants (H4 Phase 2): same CPU math — the blocking is
        // a device-side work-distribution choice, not a semantic one
        if (strcmp(d.kernel_name, "ggml_gemv_f32") == 0 ||
            strncmp(d.kernel_name, "ggml_gemv_f32_r", 15) == 0) {
            return compute_gemv_f32(d);
        }

        GGML_LOG_WARN("gaudi-mock: no CPU compute for kernel %s (recorded only)\n", d.kernel_name);
        return 0;
    }

    int synchronize() override {
        // the mock executes inline; nothing to drain
        return 0;
    }

    void debug_dump() override {
        GGML_LOG_INFO("gaudi-mock: %zu launch(es) recorded\n", records_.size());
        for (const auto & r : records_) {
            GGML_LOG_INFO("gaudi-mock:   %s index_space={%u,%u,%u,%u,%u} in=%u out=%u\n", r.kernel_name,
                          r.index_space[0], r.index_space[1], r.index_space[2], r.index_space[3], r.index_space[4],
                          r.n_inputs, r.n_outputs);
            gaudi_mock_dump_desc(r);
        }
    }
};

}  // namespace

namespace {

// GGML_GAUDI_REQUIRE_DEVICE=1: refuse to run on the CPU mock. Skipped when the
// CI stub is named explicitly (GGML_GAUDI_FAKE), which is how a correctness
// gate's reference arms compute on purpose.
void require_device_or_die(const char * why) {
    const char * v = knob_getenv("GGML_GAUDI_REQUIRE_DEVICE");
    if (v == nullptr || v[0] == '\0' || strcmp(v, "0") == 0) {
        return;
    }
    const char * fake = knob_getenv("GGML_GAUDI_FAKE");
    if (fake != nullptr && fake[0] != '\0') {
        return;
    }
    fprintf(stderr, "[gaudi-device] REQUIRE_DEVICE: %s — refusing the CPU mock "
                    "(GGML_GAUDI_REQUIRE_DEVICE=1)\n", why);
    exit(2);
}

}  // namespace

launcher * create_launcher(launch_mode mode, int fd) {
    // $GGML_GAUDI_LAUNCH dispatch (design-notes §8)
    launch_mode m = mode;
    if (m == launch_mode::AUTO) {
        const char * v = knob_getenv("GGML_GAUDI_LAUNCH");
        if (v != nullptr && strcmp(v, "hlthunk") == 0) {
            m = launch_mode::HLTHUNK;
        }
    }

#if defined(__GNUC__) || defined(__clang__)
    if (m == launch_mode::HLTHUNK) {
        if (launcher * l = create_hlthunk_launcher(fd)) {
            return l;
        }
        GGML_LOG_WARN("gaudi-launch: hlthunk launcher unavailable — falling back to mock\n");
    }
#else
    if (m == launch_mode::HLTHUNK) {
        GGML_LOG_WARN("gaudi-launch: hlthunk launcher not built on this toolchain — using mock\n");
    }
#endif

    // A verifier run must never silently measure the CPU: the mock computes the
    // same numbers as the device, so a fallback is invisible in every output
    // (text, hashes, timings). The check covers EVERY route to the mock — an
    // explicit `GGML_GAUDI_LAUNCH=auto` with no device is the easy way here by
    // accident. The CI stub is the one deliberate exception (GGML_GAUDI_FAKE).
    require_device_or_die("no usable Gaudi device");
    return new mock_launcher(fd);
}

}  // namespace ggml::gaudi
