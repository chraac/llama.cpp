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

#pragma once

#include "ggml-backend.h"
#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Maximum number of Gaudi devices supported.
 */
#define GGML_GAUDI_MAX_DEVICES 16

/**
 * @brief Gaudi (Habana HPU) backend registry entry.
 *
 * Registers the GAUDI backend with the ggml backend registry. In the current
 * scaffold stage this backend reports zero devices; the device probe (via the
 * hlthunk shim) arrives with the next milestone.
 */
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_gaudi_reg(void);

/**
 * @brief Initializes the Gaudi backend for a specified device.
 *
 * @param device The index of the device to initialize.
 * @return A pointer to the initialized backend instance, or nullptr on failure.
 */
GGML_BACKEND_API ggml_backend_t ggml_backend_gaudi_init(int32_t device);

/**
 * @brief Checks if a given backend is a Gaudi backend.
 *
 * @param backend The backend instance to check.
 * @return True if the backend is a Gaudi backend, false otherwise.
 */
GGML_BACKEND_API bool ggml_backend_is_gaudi(ggml_backend_t backend);

/**
 * @brief Retrieves the number of Gaudi devices available.
 *
 * @return The number of Gaudi devices available.
 */
GGML_BACKEND_API int32_t ggml_backend_gaudi_get_device_count(void);

/**
 * @brief Test-only: the launcher pointer a Gaudi backend context uses.
 *
 * Design S gives every context on one device the same device-owned launcher.
 * Returns nullptr for a null or non-Gaudi backend.
 *
 * @param backend A Gaudi backend instance.
 * @return The context's borrowed launcher pointer, or nullptr.
 */
GGML_BACKEND_API void * ggml_backend_gaudi_test_launcher_ptr(ggml_backend_t backend);

/**
 * @brief Test-only: number of currently registered Gaudi launchers.
 *
 * @return ggml::gaudi::launcher_registry().size().
 */
GGML_BACKEND_API size_t ggml_backend_gaudi_test_registered_launcher_count(void);

#ifdef __cplusplus
}
#endif
