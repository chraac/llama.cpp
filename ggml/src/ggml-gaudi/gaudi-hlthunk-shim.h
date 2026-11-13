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

// gaudi-hlthunk-shim.h — dlopen'd access to libhlthunk (hl-thunk-open), after
// the ggml-hexagon htp-drv pattern.
//
// The C ABI below is pinned to hl-thunk-open @ 2a06732 (verified against
// /opt/hl-thunk/include/uapi/hlthunk.h in the builder image, 2026-10-20).
// Structs are copied COMPLETE on purpose: the real library writes whole
// objects through these pointers, so a partial declaration would overflow
// our buffers. The CI stub (test_stubs/hlthunk_stub.cpp) compiles against
// this same header, keeping consumer and fake in ABI lockstep.

#pragma once

#include <cstddef>
#include <cstdint>

// ---------------------------------------------------------------------------
// C ABI surface (subset the backend uses)
// ---------------------------------------------------------------------------

// values must match enum hlthunk_device_name in hlthunk.h
enum hlthunk_device_name {
    HLTHUNK_DEVICE_GOYA          = 0,
    HLTHUNK_DEVICE_GRECO         = 1,
    HLTHUNK_DEVICE_GAUDI         = 2,
    HLTHUNK_DEVICE_INVALID       = 3,
    HLTHUNK_DEVICE_DONT_CARE     = 4,
    HLTHUNK_DEVICE_GAUDI2        = 5,
    HLTHUNK_DEVICE_GAUDI_HL2000M = 6,
    HLTHUNK_DEVICE_GAUDI3        = 7,
    // gaudi2 silicon revisions (1.24.1+ thunk): a rev-B card (e.g. HL-225,
    // PCI 1da3:1020 rev 01) reports GAUDI2B, not GAUDI2 — so enumeration and
    // open() use DONT_CARE and gaudi2-ness is verified via hw_ip afterwards
    HLTHUNK_DEVICE_GAUDI2B       = 8,
    HLTHUNK_DEVICE_GAUDI2C       = 9,
    HLTHUNK_DEVICE_GAUDI2D       = 10,
    HLTHUNK_DEVICE_GAUDI2E       = 11,
};

#define GAUDI_HL_INFO_VERSION_MAX_LEN   128
#define GAUDI_HL_INFO_CARD_NAME_MAX_LEN 16

// values must match enum hl_engine_command in drm/habanalabs_accel.h
enum hl_engine_command {
    HL_ENGINE_CORE_HALT  = 1,
    HL_ENGINE_CORE_RUN   = 2,
    HL_ENGINE_STALL      = 3,
    HL_ENGINE_RESUME     = 4,
    HL_ENGINE_COMMAND_MAX,
};

// field-for-field copy of struct hlthunk_hw_ip_info (hlthunk.h @ 2a06732)
struct hlthunk_hw_ip_info {
    uint64_t sram_base_address;
    uint64_t dram_base_address;
    uint64_t dram_size;
    uint32_t sram_size;
    uint32_t num_of_events;
    uint32_t device_id;
    uint32_t cpld_version;
    uint32_t psoc_pci_pll_nr;
    uint32_t psoc_pci_pll_nf;
    uint32_t psoc_pci_pll_od;
    uint32_t psoc_pci_pll_div_factor;
    uint16_t tpc_enabled_mask;
    uint8_t  dram_enabled;
    uint8_t  cpucp_version[GAUDI_HL_INFO_VERSION_MAX_LEN];
    uint32_t module_id;
    uint8_t  card_name[GAUDI_HL_INFO_CARD_NAME_MAX_LEN];
    uint32_t decoder_enabled_mask;
    uint8_t  mme_master_slave_mode;
    uint64_t tpc_enabled_mask_ext;
    uint64_t dram_page_size;
    uint16_t first_available_interrupt_id;
    uint32_t edma_enabled_mask;
    uint16_t server_type;
    uint64_t pdma_user_owned_ch_mask;
    uint16_t number_of_user_interrupts;
    uint64_t device_mem_alloc_default_page_size;
    uint64_t nic_ports_mask;
    uint8_t  interposer_version;
    uint8_t  substrate_version;
    uint64_t nic_ports_external_mask;
    uint32_t mme_enabled_mask;
    uint8_t  odp_supported;
    uint8_t  security_enabled;
    uint8_t  revision_id;
    uint16_t tpc_interrupt_id;
    uint64_t engine_core_interrupt_reg_addr;
    uint32_t rotator_enabled_mask;
    uint32_t sched_arc_enabled_mask;
    uint64_t reserved_dram_size;
};

// command-submission structs. hlthunk_cs_in/out are hlthunk.h:232-244
// @ 2a06732; the chunk arrays point at the DRIVER-UAPI struct hl_cs_chunk
// (habanalabs_accel.h:2038 @ 1.24.2-481, byte-identical to the 1.24.1-482
// kernel on the card — verified 2026-10-27) — at this pin it is named
// hl_cs_chunk (the hlcs_chunk rename is upstream-master only). Full-copy
// structs for the same reason as hlthunk_hw_ip_info: the real library (and
// the kernel, which parses the array in place) read whole objects through
// these pointers. The tail padding is NOT optional: the kernel walks the
// array at sizeof(hl_cs_chunk) stride, so a short struct desyncs every
// chunk after the first (card evidence: "Queue index <garbage> is invalid"
// — garbage = bytes of chunk[0].cb_handle read as chunk[1].queue_index).
struct hl_cs_chunk {
    union {
        uint64_t cb_handle;       // host CB handle, or SRAM/DRAM/mapped-host device VA
        uint64_t signal_seq_arr;  // HL_CS_FLAGS_WAIT: array of signal seqs
        uint64_t encaps_signal_seq;
    };
    uint32_t queue_index;         // hw queue id the CB lands on
    union {
        uint32_t cb_size;         // valid bytes in the CB (payload only)
        uint32_t num_signal_seq_arr;
        uint32_t encaps_signal_offset;
    };
    uint32_t cs_chunk_flags;      // HL_CS_CHUNK_FLAGS_*
    uint32_t collective_engine_id;
    uint32_t pad[10];             // struct is 64 B at this pin — keep the stride
};

struct hlthunk_cs_in {
    void *   chunks_restore;
    void *   chunks_execute;
    uint32_t num_chunks_restore;
    uint32_t num_chunks_execute;
    uint32_t flags;
};

struct hlthunk_cs_out {
    uint64_t seq;
    uint32_t status;
    uint16_t sob_count_before_submission;
};

// pinned UAPI values (habanalabs_accel.h @ 1.24.2-481)
#define GAUDI_HL_WAIT_CS_STATUS_COMPLETED   0
#define GAUDI_HL_WAIT_CS_STATUS_BUSY        1
#define GAUDI_HL_CS_CHUNK_FLAGS_USER_ALLOC_CB 0x1

// sched-ARC submission transport (habanalabs_accel.h @ 1.24.2-481; the
// debug-ioctl route is what the 1.24.1 driver on the card implements —
// gaudi2_scheduler_submit_buf pushes the buffer dword-by-dword into sched
// ARC0's DCCM command FIFO. SCHED_SUBMIT_BUF requires the device to be in
// debug mode first (SET_MODE enable=1), else EPERM).
#define GAUDI_HL_DEBUG_OP_SET_MODE          7
#define GAUDI_HL_DEBUG_OP_SCHED_SUBMIT_BUF  1031
// cfg-space dword read (habanalabs_accel.h @ 1.24.1-482: HL_DEBUG_OP_READBLOCK
// = 1032). The driver routes it to hl_read_memory_block. The GLBL_PRIV skip
// that returns 0x12345 for a privileged register (common/device.c:2821-2823)
// cannot fire on silicon: hl_read_memory_block calls check_access_privileges
// (common/device.c:2731) only while `support_glbl_priv_fetch` is set, and only
// the simulators set that flag (gaudi2/gaudi2_simulator.c:1050,
// gaudi3/gaudi3_simulator.c:940). On the card the read takes the else arm:
// hl_access_cfg_region (common/device.c:2833) does a bare
// RREG32(addr - cfg_region->region_base) (common/device.c:400), so a
// privileged register reads its real value — never 0x12345. h233's M6 DCCM
// sweep is the evidence: 68/68 cfg reads rc=0 with every dword 0x00000000 and
// no 0x12345 (run_logs/gaudi/device/._gaudi-bringup_m6_dccm.138a676e2.log).
// Requires debug mode (SET_MODE enable=1) first.
#define GAUDI_HL_DEBUG_OP_READBLOCK        1032

// struct hl_debug_params_read_block (habanalabs_accel.h @ 1.24.1-482)
struct hl_debug_params_read_block {
    uint64_t cfg_address;
    uint64_t user_address;
    uint32_t size;   // 4-byte aligned, <= HL_DEBUG_MAX_READ_BLOCK_SIZE (16 KB)
    uint32_t flags;
};

// performance interface (h86 / T20). Op codes are coresight component ids in
// habanalabs_accel.h @ 1.24.1-482 (and in the image's /usr/include/drm copy);
// `reg_idx` selects the component instance from the driver's own table
// (gaudi2_coresight.c: debug_bmon_regs[] / debug_spmu_regs[]) and `enable`
// selects the phase. Both ops are rejected with EPERM until the device is in
// debug mode (SET_MODE enable=1).
//
// BMON (HL_DEBUG_OP_BMON -> gaudi2_config_bmon): enable=1 *configures* the
// bus monitor from the input struct and starts it; enable=0 *clears/stops* it.
// The driver never copies anything back to output for this op — the counters
// live in the BMON block and reach userspace only through the coresight trace
// sink (ETF/ETR + HL_DEBUG_OP_FETCH_TRACE), which this shim does not wire.
// So a successful BMON ioctl proves the block accepted the window, not a byte
// count (see the h86 bmon_probe rung).
//
// SPMU (HL_DEBUG_OP_SPMU -> gaudi2_config_spmu): enable=1 configures
// event_types[0..event_types_num-1] (<= 6); enable=0 stops the counters and
// copies output_size/8 u64 words back:
//   output[0 .. N-3]  one 32-bit PMEVCNTR per event (zero-extended to u64)
//   output[N-2]       PMOVSSET overflow status
//   output[N-1]       (PMCCNTR_H << 32) | PMCCNTR_L   cycle count
// with N = output_size/8 and events_num = N-2 <= 6.
#define GAUDI_HL_DEBUG_OP_BMON                 4
#define GAUDI_HL_DEBUG_OP_SPMU                 5
#define GAUDI_HL_DEBUG_MAX_AUX_VALUES          10

// full copy of struct hl_debug_params_bmon (habanalabs_accel.h @ 1.24.1-482)
// 80 B. Regions 0/1 are start+mask, regions 2/3 are start+end (the driver
// writes them to S/E register pairs unchanged, so the masking is the block's).
struct hl_debug_params_bmon {
    uint64_t start_addr0;
    uint64_t addr_mask0;
    uint64_t start_addr1;
    uint64_t addr_mask1;
    uint32_t bw_win;
    uint32_t win_capture;
    uint32_t id;        // trace source id (written into STM_TRC)
    uint32_t control;   // BMON CR register
    uint64_t start_addr2;
    uint64_t end_addr2;
    uint64_t start_addr3;
    uint64_t end_addr3;
};

// full copy of struct hl_debug_params_spmu (habanalabs_accel.h @ 1.24.1-482)
// 96 B (80 B of event types + 12 B, padded to the u64 alignment).
struct hl_debug_params_spmu {
    uint64_t event_types[GAUDI_HL_DEBUG_MAX_AUX_VALUES];
    uint32_t event_types_num;    // <= 6 (SPMU_MAX_COUNTERS)
    uint32_t pmtrc_val;
    uint32_t trc_ctrl_host_val;
    uint32_t trc_en_host_val;
};

// full copy of struct hl_debug_params_scheduler (habanalabs_accel.h @ pin)
struct hl_debug_params_scheduler {
    uint64_t cpu_id;    // scheduler ARC cpu (always 0 here)
    uint64_t queue_id;  // scheduler queue (must be 0 — SCHED_QUEUES_IN_USE)
    uint64_t buffer;    // user pointer to the command bytes
    uint32_t size;      // <= MAX_SCHEDULER_BUF_SIZE (128), multiple of 4
    uint32_t reserved;
};

// full copy of struct hl_debug_args (habanalabs_accel.h @ pin)
struct hl_debug_args {
    uint64_t input_ptr;
    uint64_t output_ptr;
    uint32_t input_size;
    uint32_t output_size;
    uint32_t op;       // GAUDI_HL_DEBUG_OP_*
    uint32_t reg_idx;
    uint32_t enable;   // SET_MODE: 1 enter, 0 leave
    uint32_t ctx_id;   // unused
};

// full copy of struct hlthunk_sync_manager_info (hlthunk.h @ 2a06732)
struct hlthunk_sync_manager_info {
    uint32_t first_available_sync_object;
    uint32_t first_available_monitor;
    uint32_t first_available_cq;
    uint32_t reserved;
};

static_assert(sizeof(hl_cs_chunk) == 64, "hl_cs_chunk drifted from the pinned UAPI");
static_assert(sizeof(hlthunk_cs_in) == 32, "hlthunk_cs_in drifted from the pin (64-bit)");
static_assert(sizeof(hlthunk_cs_out) == 16, "hlthunk_cs_out drifted from the pin (64-bit)");
static_assert(sizeof(hl_debug_params_scheduler) == 32, "hl_debug_params_scheduler drifted from the pinned UAPI");
static_assert(sizeof(hl_debug_params_read_block) == 24, "hl_debug_params_read_block drifted from the pinned UAPI");
static_assert(sizeof(hl_debug_params_bmon) == 80, "hl_debug_params_bmon drifted from the pinned UAPI");
static_assert(sizeof(hl_debug_params_spmu) == 96, "hl_debug_params_spmu drifted from the pinned UAPI");
static_assert(sizeof(hl_debug_args) == 40, "hl_debug_args drifted from the pinned UAPI");
static_assert(sizeof(hlthunk_sync_manager_info) == 16, "hlthunk_sync_manager_info drifted from the pin");

// The hlthunk_* wrappers below are INTERNAL to the consuming module (backend
// library / tests): hidden visibility on the consumer side so they can never
// interpose the real library's own exported symbols through the PLT — the
// first real-lib run segfaulted with infinite interposition recursion
// (our wrapper -> lib call -> interposed back to our wrapper) before this.
// The CI stub is the ONE module that must export them (the shim dlsym's it),
// so it builds with GAUDI_HLTHUNK_STUB_BUILD for default visibility.
#if defined(GAUDI_HLTHUNK_STUB_BUILD)
#    define GAUDI_HLTHUNK_API __attribute__((visibility("default")))
#elif defined(__GNUC__)
#    define GAUDI_HLTHUNK_API __attribute__((visibility("hidden")))
#else
#    define GAUDI_HLTHUNK_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

// device lifecycle
GAUDI_HLTHUNK_API int      hlthunk_open(enum hlthunk_device_name device_name, const char * busid);
GAUDI_HLTHUNK_API int      hlthunk_close(int fd);
GAUDI_HLTHUNK_API int      hlthunk_get_device_count(enum hlthunk_device_name device_name);
GAUDI_HLTHUNK_API uint32_t hlthunk_get_device_id_from_fd(int fd);
GAUDI_HLTHUNK_API int      hlthunk_get_hw_ip_info(int fd, struct hlthunk_hw_ip_info * hw_ip);

// memory: alloc returns an opaque handle, map turns it into a device VA
GAUDI_HLTHUNK_API uint64_t hlthunk_device_memory_alloc(int fd, uint64_t size, uint64_t page_size, bool contiguous, bool shared);
GAUDI_HLTHUNK_API int      hlthunk_device_memory_free(int fd, uint64_t handle);
GAUDI_HLTHUNK_API uint64_t hlthunk_device_memory_map(int fd, uint64_t handle, uint64_t hint_addr);
GAUDI_HLTHUNK_API uint64_t hlthunk_host_memory_map(int fd, void * host_virt_addr, uint64_t hint_addr, uint64_t host_size);
GAUDI_HLTHUNK_API int      hlthunk_memory_unmap(int fd, uint64_t device_virt_addr);

// command buffers + submission (hlthunk.h @ 2a06732 — see h3-oracle-notes.md §1)
GAUDI_HLTHUNK_API int      hlthunk_request_command_buffer(int fd, uint32_t cb_size, uint64_t * cb_handle);
GAUDI_HLTHUNK_API int      hlthunk_request_mapped_command_buffer(int fd, uint32_t cb_size, uint64_t * cb_handle);
GAUDI_HLTHUNK_API int      hlthunk_destroy_command_buffer(int fd, uint64_t cb_handle);
GAUDI_HLTHUNK_API int      hlthunk_get_mapped_cb_device_va_by_handle(int fd, uint64_t cb_handle, uint64_t * device_va);
GAUDI_HLTHUNK_API int      hlthunk_command_submission(int fd, struct hlthunk_cs_in * in, struct hlthunk_cs_out * out);
GAUDI_HLTHUNK_API int      hlthunk_command_submission_timeout(int fd, struct hlthunk_cs_in * in, struct hlthunk_cs_out * out,
                                            uint32_t timeout_sec);
GAUDI_HLTHUNK_API int      hlthunk_wait_for_cs(int fd, uint64_t seq, uint64_t timeout_us, uint32_t * status);
GAUDI_HLTHUNK_API uint64_t hlthunk_host_memory_map_flags(int fd, void * host_virt_addr, uint64_t hint_addr, uint64_t host_size,
                                       uint32_t flags);
GAUDI_HLTHUNK_API char *   hlthunk_get_version(void);

// sched-ARC transport + completion (H3 rung-1 v2): debug-ioctl carrier for
// the ECB dispatch envelope, sync-object geometry, and the mapped-CQ wait
GAUDI_HLTHUNK_API int      hlthunk_debug(int fd, struct hl_debug_args * debug);
GAUDI_HLTHUNK_API int      hlthunk_get_sync_manager_info(int fd, int dcore_id,
                                       struct hlthunk_sync_manager_info * info);
GAUDI_HLTHUNK_API int      hlthunk_wait_for_interrupt(int fd, void * addr, uint64_t target_value,
                                       uint32_t interrupt_id, uint64_t timeout_us, uint32_t * status);
GAUDI_HLTHUNK_API int      hlthunk_wait_for_interrupt_by_handle(int fd, uint64_t cq_counters_handle,
                                       uint64_t cq_counters_offset, uint64_t target_value,
                                       uint32_t interrupt_id, uint64_t timeout_us, uint32_t * status);
// diagnostics/fallback only (DCCM peek for the P1 failure ladder): block
// handle + plain mmap(fd, handle) maps it into the process
GAUDI_HLTHUNK_API int      hlthunk_get_hw_block(int fd, uint64_t block_address, uint32_t * block_size,
                                       uint64_t * handle);
// FW bring-up (§H4): halt/run ARC cores through the driver
GAUDI_HLTHUNK_API int      hlthunk_engines_command(int fd, const uint32_t * engine_ids, uint32_t num_engines,
                                       enum hl_engine_command command);

#ifdef __cplusplus
}
#endif

// ---------------------------------------------------------------------------
// shim API — defined in gaudi-hlthunk-shim.cpp (the hlthunk_* functions above
// resolve through dlsym'd pfns there); the stub provides its own definitions.
// ---------------------------------------------------------------------------

// Load the library. Search order: $GGML_GAUDI_FAKE (test stub path),
// $GGML_GAUDI_LIBRARY, then the SONAMEs "libhlthunk.so" / "libhl-thunk.so".
// Thread-safe (magic static); returns false when no library could be loaded
// or a required symbol is missing — callers treat that as "no devices".
bool gaudi_hlthunk_load();

bool gaudi_hlthunk_available();

// true when the loaded library came from $GGML_GAUDI_FAKE (the CI stub);
// device descriptions say so, and copy helpers may dereference device VAs.
bool gaudi_hlthunk_is_stub();

const char * gaudi_hlthunk_loaded_path();

// library version string from hlthunk_get_version ("" when unavailable).
// gaudi_hlthunk_version_check() logs an error when it does not contain the
// pinned suite train; callers make it fatal under GGML_GAUDI_STRICT_VERSION=1
// (risk register: FW-vintage sensitivity). NOTE: the pinned hl-thunk-open
// build @2a06732 reports itself as "1.24.1-2a06732" (verified on the card
// host) — the 1.24.2 suite pin applies to the tools/UAPI debs, not this lib.
#define GAUDI_HLTHUNK_EXPECTED_TRAIN "1.24.1"
const char * gaudi_hlthunk_version();
bool         gaudi_hlthunk_version_check();

// Host <-> device copies (design-notes §6.3). H1: only valid under the stub,
// where a device VA is a host pointer, so these are memcpy. The real LIN_DMA
// submission over a PDMA channel lands with the H3 CB ladder.
bool gaudi_hlthunk_copy_h2d(uint64_t dst_va, const void * src, size_t size);
bool gaudi_hlthunk_copy_d2h(void * dst, uint64_t src_va, size_t size);
bool gaudi_hlthunk_memset_dev(uint64_t dst_va, uint8_t value, size_t size);
