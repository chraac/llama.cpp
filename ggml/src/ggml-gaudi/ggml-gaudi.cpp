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

// ggml-gaudi — Intel Gaudi (Habana HPU) backend, H0 scaffold.
//
// This file wires up the full backend surface (reg / device / backend /
// buffer-type vtables) but is inert by design:
//   - device presence is probed by counting /dev/accel/accelN nodes (no
//     usability probe yet — that arrives with the hlthunk shim), so on hosts
//     without the KMD the backend registers with zero devices and the
//     scheduler simply never places work on GAUDI;
//   - no op is claimed (supports_op returns false for everything);
//   - buffers are malloc-backed host-staging placeholders, to be swapped for
//     hlthunk_device_memory_alloc in the next milestone.
// The launch path (mock launcher, hlthunk shim, TPC kernels) lands in
// ggml-gaudi/gaudi-ops.cpp and friends later; nothing here links vendor code.

#include "ggml-gaudi.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#define GGML_GAUDI_NAME "GAUDI"

// Buffer alignment (design-notes §3): device allocations guarantee 128 bytes,
// 256 leaves headroom for later hlthunk/DMA tile alignment without an
// ABI-visible change.
#define GGML_GAUDI_BUFFER_ALIGNMENT 256

/**
 * @brief Static information about the Gaudi devices on this host.
 *
 * The probe runs in the constructor; the function-local static in
 * ggml_gaudi_info() gives thread-safe single construction (C++ magic
 * statics). It counts the accel subsystem nodes the habanalabs KMD creates
 * (/dev/accel/accelN, one per card; control nodes like accelControlDcp0 are
 * skipped) — a presence check only. The usability probe (hlthunk init,
 * firmware) arrives with the H1 shim; until then a present card registers as
 * a device that claims no ops.
 */
struct ggml_gaudi_device_info {
    int32_t device_count = 0;

    ggml_gaudi_device_info() {
        std::error_code ec;
        for (const auto & entry : std::filesystem::directory_iterator("/dev/accel", ec)) {
            std::string name = entry.path().filename().string();

            // keep accelN only (skip accelControlDcp* etc.)
            if (name.size() <= 5 || name.compare(0, 5, "accel") != 0 ||
                !std::all_of(name.begin() + 5, name.end(), [](char c) { return std::isdigit((unsigned char) c); })) {
                continue;
            }

            if (device_count < GGML_GAUDI_MAX_DEVICES) {
                device_count++;
            }
        }

        GGML_LOG_INFO("ggml_gaudi_device_info: %d Gaudi device(s) found under /dev/accel\n", device_count);
    }
};

static const ggml_gaudi_device_info & ggml_gaudi_info() {
    static ggml_gaudi_device_info info;
    return info;
}

// gaudi buffer type

/**
 * @brief Context of a gaudi buffer type, identifying the owning device.
 */
struct ggml_backend_gaudi_buffer_type_context {
    int32_t     device;
    std::string name;
};

/**
 * @brief Context of an allocated gaudi buffer.
 *
 * H0 placeholder: the allocation is a plain host malloc ("host staging"
 * placeholder, design-notes §3). The destructor is the single free point the
 * later hlthunk allocator has to replace.
 */
struct ggml_backend_gaudi_buffer_context {
    int32_t device;
    void *  host_ptr = nullptr;

    ggml_backend_gaudi_buffer_context(int32_t device, void * host_ptr) : device(device), host_ptr(host_ptr) {}

    ~ggml_backend_gaudi_buffer_context() { free(host_ptr); }
};

static const char * ggml_backend_gaudi_buffer_type_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_gaudi_buffer_type_context * buft_ctx = (ggml_backend_gaudi_buffer_type_context *) buft->context;

    return buft_ctx->name.c_str();
}

static bool ggml_backend_buft_is_gaudi(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_gaudi_buffer_type_name;
}

static void ggml_backend_gaudi_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_gaudi_buffer_context * ctx = (ggml_backend_gaudi_buffer_context *) buffer->context;

    delete ctx;
}

static void * ggml_backend_gaudi_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_gaudi_buffer_context * ctx = (ggml_backend_gaudi_buffer_context *) buffer->context;

    return ctx->host_ptr;
}

static enum ggml_status ggml_backend_gaudi_buffer_init_tensor(ggml_backend_buffer_t buffer,
                                                              struct ggml_tensor *  tensor) {
    GGML_UNUSED(buffer);
    GGML_UNUSED(tensor);

    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_gaudi_buffer_memset_tensor(ggml_backend_buffer_t buffer,
                                                    struct ggml_tensor *  tensor,
                                                    uint8_t               value,
                                                    size_t                offset,
                                                    size_t                size) {
    GGML_UNUSED(buffer);

    memset((char *) tensor->data + offset, value, size);
}

static void ggml_backend_gaudi_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                                 struct ggml_tensor *  tensor,
                                                 const void *          data,
                                                 size_t                offset,
                                                 size_t                size) {
    GGML_UNUSED(buffer);

    memcpy((char *) tensor->data + offset, data, size);
}

static void ggml_backend_gaudi_buffer_get_tensor(ggml_backend_buffer_t      buffer,
                                                 const struct ggml_tensor * tensor,
                                                 void *                     data,
                                                 size_t                     offset,
                                                 size_t                     size) {
    GGML_UNUSED(buffer);

    memcpy(data, (const char *) tensor->data + offset, size);
}

static void ggml_backend_gaudi_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_gaudi_buffer_context * ctx = (ggml_backend_gaudi_buffer_context *) buffer->context;

    memset(ctx->host_ptr, value, buffer->size);
}

static const ggml_backend_buffer_i ggml_backend_gaudi_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_gaudi_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_gaudi_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_gaudi_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_gaudi_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_gaudi_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_gaudi_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,  // fall back to the generic set/get path
    /* .clear           = */ ggml_backend_gaudi_buffer_clear,
    /* .reset           = */ NULL,
};

static ggml_backend_buffer_t ggml_backend_gaudi_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_gaudi_buffer_type_context * buft_ctx = (ggml_backend_gaudi_buffer_type_context *) buft->context;

    size = GGML_PAD(size, GGML_GAUDI_BUFFER_ALIGNMENT);
    if (size == 0) {
        size = GGML_GAUDI_BUFFER_ALIGNMENT;
    }

    // H0 host-staging placeholder: plain malloc. Replaced by device memory
    // via the hlthunk allocator in the next milestone.
    void * host_ptr = malloc(size);
    if (host_ptr == nullptr) {
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: malloc failed\n", __func__, size / 1024.0 / 1024.0,
                       buft_ctx->device);
        return nullptr;
    }

    ggml_backend_gaudi_buffer_context * ctx = new ggml_backend_gaudi_buffer_context(buft_ctx->device, host_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_gaudi_buffer_interface, ctx, size);
}

static size_t ggml_backend_gaudi_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);

    return GGML_GAUDI_BUFFER_ALIGNMENT;
}

static const ggml_backend_buffer_type_i ggml_backend_gaudi_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_gaudi_buffer_type_name,
    /* .alloc_buffer        = */ ggml_backend_gaudi_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_gaudi_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL,  // defaults to SIZE_MAX
    /* .get_alloc_size      = */ NULL,  // defaults to ggml_nbytes
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,  // defaults to false
};

/**
 * @brief Retrieves the gaudi buffer type for a specified device.
 */
static ggml_backend_buffer_type_t ggml_backend_gaudi_buffer_type(int32_t device) {
    static std::mutex           mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_gaudi_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_gaudi_buffer_types[GGML_GAUDI_MAX_DEVICES];

    static bool ggml_backend_gaudi_buffer_type_initialized = false;

    if (!ggml_backend_gaudi_buffer_type_initialized) {
        for (int32_t i = 0; i < ggml_gaudi_info().device_count; i++) {
            ggml_backend_gaudi_buffer_types[i] = {
                /* .iface    = */ ggml_backend_gaudi_buffer_type_interface,
                /* .device    = */ ggml_backend_reg_dev_get(ggml_backend_gaudi_reg(), i),
                /* .context  = */ new ggml_backend_gaudi_buffer_type_context{ i, GGML_GAUDI_NAME + std::to_string(i) },
            };
        }
        ggml_backend_gaudi_buffer_type_initialized = true;
    }

    return &ggml_backend_gaudi_buffer_types[device];
}

static const char * ggml_backend_gaudi_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);

    return GGML_GAUDI_NAME " Host";
}

static ggml_backend_buffer_t ggml_backend_gaudi_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft,
                                                                              size_t                     size) {
    GGML_UNUSED(buft);

    // H0 host-staging placeholder: plain malloc; pinned memory (synHostMalloc
    // / hlthunk equivalent) in a later milestone.
    void * host_ptr = malloc(size);
    if (host_ptr == nullptr) {
        GGML_LOG_ERROR("%s: allocating %.2f MiB: malloc failed\n", __func__, size / 1024.0 / 1024.0);
        return nullptr;
    }

    ggml_backend_gaudi_buffer_context * ctx = new ggml_backend_gaudi_buffer_context(-1, host_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_gaudi_buffer_interface, ctx, size);
}

static size_t ggml_backend_gaudi_host_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);

    return GGML_GAUDI_BUFFER_ALIGNMENT;
}

static bool ggml_backend_gaudi_host_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);

    return true;
}

static const ggml_backend_buffer_type_i ggml_backend_gaudi_host_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_gaudi_host_buffer_type_name,
    /* .alloc_buffer        = */ ggml_backend_gaudi_host_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_gaudi_host_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL,  // defaults to SIZE_MAX
    /* .get_alloc_size      = */ NULL,  // defaults to ggml_nbytes
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ ggml_backend_gaudi_host_buffer_type_is_host,
};

static ggml_backend_buffer_type_t ggml_backend_gaudi_host_buffer_type() {
    static ggml_backend_buffer_type buft = {
        /* .iface   = */ ggml_backend_gaudi_host_buffer_type_interface,
        /* .device   = */ nullptr,
        /* .context = */ nullptr,
    };

    return &buft;
}

// backend
//
// Self-contained like the device and registry below: the ggml_backend is a
// member wired to this object in the constructor, and the backend accessors
// are static members — in-class bodies are complete-class context, so no
// declaration-order gymnastics. The compute/copy streams and the launcher
// handle arrive with the hlthunk milestone; the context so far only tracks
// the owning device.

static ggml_guid_t ggml_backend_gaudi_guid() {
    static ggml_guid guid = { 0x6f, 0x43, 0xa7, 0x11, 0xe2, 0x58, 0x4c, 0x8b,
                              0xa5, 0xd0, 0x37, 0x9e, 0x6b, 0x21, 0xc4, 0xf8 };
    return &guid;
}

struct ggml_backend_gaudi_context {
    ggml_backend backend;
    int32_t      device;

    explicit ggml_backend_gaudi_context(int32_t device) : device(device) {
        backend = ggml_backend{ /* .guid      = */ ggml_backend_gaudi_guid(),
                                /* .interface = */ iface,
                                /* .device    = */ ggml_backend_reg_dev_get(ggml_backend_gaudi_reg(), device),
                                /* .context   = */ this };
    }

    static ggml_backend_gaudi_context * from_backend(ggml_backend_t backend) {
        return (ggml_backend_gaudi_context *) backend->context;
    }

    static const char * get_name(ggml_backend_t backend) {
        GGML_UNUSED(backend);

        return GGML_GAUDI_NAME;
    }

    static void free(ggml_backend_t backend) {
        delete from_backend(backend);
    }

    static void set_tensor_async(ggml_backend_t       backend,
                                 struct ggml_tensor * tensor,
                                 const void *         data,
                                 size_t               offset,
                                 size_t               size) {
        GGML_UNUSED(backend);

        // H0: staging buffers are host memory, copies are plain memcpy; the
        // dedicated copy stream arrives with the hlthunk milestone.
        memcpy((char *) tensor->data + offset, data, size);
    }

    static void get_tensor_async(ggml_backend_t             backend,
                                 const struct ggml_tensor * tensor,
                                 void *                     data,
                                 size_t                     offset,
                                 size_t                     size) {
        GGML_UNUSED(backend);

        memcpy(data, (const char *) tensor->data + offset, size);
    }

    static void synchronize(ggml_backend_t backend) {
        // Nothing is enqueued in H0; a no-op drain of compute + copy streams comes
        // with the real launcher.
        GGML_UNUSED(backend);
    }

    static enum ggml_status graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
        GGML_UNUSED(backend);
        GGML_UNUSED(cgraph);

        GGML_LOG_ERROR("%s: error: no ops implemented yet (H0 scaffold)\n", __func__);

        return GGML_STATUS_FAILED;
    }

    static const ggml_backend_i iface;
};

const ggml_backend_i ggml_backend_gaudi_context::iface = {
    /* .get_name                = */ ggml_backend_gaudi_context::get_name,
    /* .free                    = */ ggml_backend_gaudi_context::free,
    /* .set_tensor_async        = */ ggml_backend_gaudi_context::set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_gaudi_context::get_tensor_async,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,  // fall back to the generic set/get path
    /* .synchronize             = */ ggml_backend_gaudi_context::synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_gaudi_context::graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};

// backend device
//
// Self-contained like the registry below: the ggml_backend_device is a member
// wired to this object in the constructor (context = this, reg back-pointer is
// set by the registry), and the device accessors are static members — in-class
// bodies are complete-class context, so no declaration-order gymnastics.
struct ggml_backend_gaudi_device_impl {
    ggml_backend_device dev;
    int                 device;
    std::string         name;
    std::string         description;

    ggml_backend_gaudi_device_impl(int32_t device) :
        device(device),
        name(GGML_GAUDI_NAME + std::to_string(device)),
        description("Intel Gaudi HPU") {
        dev = ggml_backend_device{ /* .iface   = */ iface,
                                   /* .reg     = */ nullptr,  // wired by the registry
                                   /* .context = */ this };
    }

    static ggml_backend_gaudi_device_impl * from_dev(ggml_backend_dev_t dev) {
        return (ggml_backend_gaudi_device_impl *) dev->context;
    }

    static const char * get_name(ggml_backend_dev_t dev) { return from_dev(dev)->name.c_str(); }

    static const char * get_description(ggml_backend_dev_t dev) { return from_dev(dev)->description.c_str(); }

    static void get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
        // 0 bytes indicates no memory to report (ggml-backend.h); the real probe
        // via the hlthunk shim arrives with the next milestone.
        GGML_UNUSED(dev);

        *free  = 0;
        *total = 0;
    }

    static enum ggml_backend_dev_type get_type(ggml_backend_dev_t dev) {
        GGML_UNUSED(dev);

        return GGML_BACKEND_DEVICE_TYPE_GPU;
    }

    static void get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
        props->name        = get_name(dev);
        props->description = get_description(dev);
        props->type        = get_type(dev);
        get_memory(dev, &props->memory_free, &props->memory_total);

        props->caps = {
            /* .async                 = */ false,  // H0: all accessors are synchronous by contract
            /* .host_buffer           = */ false,  // enable when pinned staging memory lands
            /* .buffer_from_host_ptr  = */ false,
            /* .events                = */ false,
            /* .mmap_support          = */ false,
        };
    }

    static ggml_backend_t init_backend(ggml_backend_dev_t dev, const char * params) {
        GGML_UNUSED(params);

        return ggml_backend_gaudi_init(from_dev(dev)->device);
    }

    static bool supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
        if (ggml_backend_buft_is_gaudi(buft)) {
            ggml_backend_gaudi_buffer_type_context * buft_ctx =
                (ggml_backend_gaudi_buffer_type_context *) buft->context;

            return buft_ctx->device == from_dev(dev)->device;
        }

        return false;
    }

    static ggml_backend_buffer_type_t get_buffer_type(ggml_backend_dev_t dev) {
        return ggml_backend_gaudi_buffer_type(from_dev(dev)->device);
    }

    static ggml_backend_buffer_type_t get_host_buffer_type(ggml_backend_dev_t dev) {
        GGML_UNUSED(dev);

        return ggml_backend_gaudi_host_buffer_type();
    }

    static bool supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
        GGML_UNUSED(dev);
        GGML_UNUSED(op);

        // H0 scaffold: no op is claimed. The ADD first and MUL_MAT GEMV ladder
        // claims land with the launcher milestone.
        return false;
    }

    static const ggml_backend_device_i iface;
};

const ggml_backend_device_i ggml_backend_gaudi_device_impl::iface = {
    /* .get_name                = */ ggml_backend_gaudi_device_impl::get_name,
    /* .get_description         = */ ggml_backend_gaudi_device_impl::get_description,
    /* .get_memory              = */ ggml_backend_gaudi_device_impl::get_memory,
    /* .get_type                = */ ggml_backend_gaudi_device_impl::get_type,
    /* .get_props               = */ ggml_backend_gaudi_device_impl::get_props,
    /* .init_backend            = */ ggml_backend_gaudi_device_impl::init_backend,
    /* .get_buffer_type         = */ ggml_backend_gaudi_device_impl::get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_gaudi_device_impl::get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,  // not supported
    /* .supports_op             = */ ggml_backend_gaudi_device_impl::supports_op,
    /* .supports_buft           = */ ggml_backend_gaudi_device_impl::supports_buft,
    /* .offload_op              = */ NULL,  // nothing to offload yet
    /* .event_new               = */ NULL,  // events not supported (caps.events = false)
    /* .event_free              = */ NULL,
    /* .event_synchronize       = */ NULL,
};

// backend reg
//
// One-time registry initialization runs in the constructor; the function-local
// static in ggml_backend_gaudi_reg() gives thread-safe single construction
// (C++ magic statics), so no mutex/flag dance is needed. The interface vtable
// and its accessors are members of the registry class — accessor bodies
// defined in-class are compiled in complete-class context, so no
// declaration-order gymnastics are required. Devices are held by unique_ptr:
// each ggml_backend_device embeds a self-pointer (context = &impl), so their
// addresses must stay stable.
struct ggml_backend_gaudi_reg_context {
    ggml_backend_reg                                             reg;
    std::vector<std::unique_ptr<ggml_backend_gaudi_device_impl>> devices;

    ggml_backend_gaudi_reg_context() {
        for (int32_t i = 0; i < ggml_gaudi_info().device_count; i++) {
            devices.push_back(std::make_unique<ggml_backend_gaudi_device_impl>(i));
            devices.back()->dev.reg = &reg;
        }

        reg = ggml_backend_reg{ /* .api_version = */ GGML_BACKEND_API_VERSION,
                                /* .iface       = */ iface,
                                /* .context     = */ this };
    }

    static ggml_backend_gaudi_reg_context * from_reg(ggml_backend_reg_t reg) {
        return (ggml_backend_gaudi_reg_context *) reg->context;
    }

    static const char * get_name(ggml_backend_reg_t reg) {
        GGML_UNUSED(reg);

        return GGML_GAUDI_NAME;
    }

    static size_t get_device_count(ggml_backend_reg_t reg) { return from_reg(reg)->devices.size(); }

    static ggml_backend_dev_t get_device(ggml_backend_reg_t reg, size_t index) {
        ggml_backend_gaudi_reg_context * ctx = from_reg(reg);

        GGML_ASSERT(index < ctx->devices.size());

        return &ctx->devices[index]->dev;
    }

    static void * get_proc_address(ggml_backend_reg_t reg, const char * name) {
        GGML_UNUSED(reg);
        GGML_UNUSED(name);

        // reserved for future use
        return nullptr;
    }

    static const ggml_backend_reg_i iface;
};

const ggml_backend_reg_i ggml_backend_gaudi_reg_context::iface = {
    /* .get_name          = */ ggml_backend_gaudi_reg_context::get_name,
    /* .get_device_count  = */ ggml_backend_gaudi_reg_context::get_device_count,
    /* .get_device        = */ ggml_backend_gaudi_reg_context::get_device,
    /* .get_proc_address  = */ ggml_backend_gaudi_reg_context::get_proc_address,
};

// backend registry, called only once for the gaudi backend
ggml_backend_reg_t ggml_backend_gaudi_reg() {
    static ggml_backend_gaudi_reg_context registry;

    return &registry.reg;
}

ggml_backend_t ggml_backend_gaudi_init(int32_t device) {
    if (device < 0 || device >= ggml_backend_gaudi_get_device_count()) {
        GGML_LOG_ERROR("%s: error: invalid device %d\n", __func__, device);

        return nullptr;
    }

    ggml_backend_gaudi_context * ctx = new ggml_backend_gaudi_context(device);

    return &ctx->backend;
}

bool ggml_backend_is_gaudi(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_gaudi_guid());
}

int32_t ggml_backend_gaudi_get_device_count() {
    return ggml_gaudi_info().device_count;
}

GGML_BACKEND_DL_IMPL(ggml_backend_gaudi_reg)
