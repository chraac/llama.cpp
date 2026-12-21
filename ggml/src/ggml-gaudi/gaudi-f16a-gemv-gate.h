#pragma once

// gaudi-f16a-gemv-gate.h — Step 3: the pure shape gate for the dense F16
// wide-activation decode GEMV body (GGML_GAUDI_F16A_GEMV_BODY=auto, default).
//
// Step 2 cells (default partitions, median us/op, old f16a -> r2 / r6):
//   2048x8192   224.53 -> 126.38 (-43.7 %) / 70.79 (-68.5 %)   r6
//   256x8192     53.37 ->  46.56 (-12.8 %) / 60.89 (+14.1 %)   r2
//   2048x512     41.19 ->  36.08 (-12.4 %) / 33.33 (-19.1 %)   r6
//   4096x2048    85.94 ->  64.73 (-24.7 %) / 48.42 (-43.7 %)   r6
//   8192x256     43.38 ->  41.15 ( -5.1 %) / 39.43 ( -9.1 %)   r6
//   8192x4       27.25 ->  26.51 ( -2.7 %) / 28.16 ( +3.3 %)   r2
//
// Rule: k <= 256 or n < 32 takes r2 (the 256x8192 and 8192x4 wins); otherwise
// r6. No measured shape sent to either row body is more than 2 % slower than
// the old f16a body. Named force values (f16a / f16a_r2 / f16a_r6) bypass it.

#include <cstdint>

namespace ggml::gaudi {

struct f16a_gemv_choice {
    const char * kernel;
    uint32_t     rows;
};

static inline f16a_gemv_choice f16a_gemv_gate(uint32_t k, uint32_t n) {
    if (k <= 256u || n < 32u) {
        return { "ggml_gemv_f16a_r2", 2u };
    }
    return { "ggml_gemv_f16a_r6", 6u };
}

}  // namespace ggml::gaudi
