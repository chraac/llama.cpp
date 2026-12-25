// h1441: host-twin shim for the TPC intrinsics used by the three kernels the
// host twin compiles (dsv4_hc_post_f32_gaudi2.c, mul_f32_scalar_bcast_gaudi2.c,
// copy_f32_gaudi2.c). The kernel sources include this header instead of
// sync_gaudi2.h when GAUDI_H1441_HOST_TWIN is defined; nothing in the TPC
// build sees it.
//
// It models the TPC tensor unit's 64-lane f32 operations as scalar loops:
//   - a `tensor` is a dense/strided f32 descriptor (dims FCD-first, element
//     strides), exactly the fields the launcher's make_tensor(_strided) emits;
//   - a load past dim0 returns the padding value 0 (the descriptor's
//     padding_value), a store clips at dim0;
//   - v_f32_mac_b / v_f32_mul_b / v_f32_add_b are the lane-wise f32 ops. The
//     twin test compiles with -ffp-contract=off, so each op rounds once (RNE).
//
// The twin test includes the kernel source with `main` renamed, sets the
// index-space globals below, then calls the renamed kernel entry point.

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if !defined(__cplusplus)
#error "h1441-host-twin-shim.h is a C++ host shim (the twin test compiles the kernel sources as C++)"
#endif

// TPC vector coordinate type. The TPC C `int5` supports [] indexing; the host
// struct provides it for the kernel sources (valid aggregate initialisation).
struct int5 {
    int v[5];
    int operator[](int i) const { return v[i]; }
    int5 operator+(const int5 & o) const {
        int5 r = {{ 0, 0, 0, 0, 0 }};
        for (int i = 0; i < 5; i++) {
            r.v[i] = v[i] + o.v[i];
        }
        return r;
    }
};

// 64-lane f32 vector.  The float constructor models the TPC scalar-to-vector
// broadcast in intrinsic arguments.
struct float64 {
    float v[64];
    float64() {
        for (int i = 0; i < 64; i++) {
            v[i] = 0.0f;
        }
    }
    float64(float s) {
        for (int i = 0; i < 64; i++) {
            v[i] = s;
        }
    }
};

// 64-lane 32-bit integer vectors (TPC `uint64` / `int64` are 64 lanes of
// u32 / i32).  The non-explicit scalar constructors model the TPC scalar-to-
// vector broadcast in intrinsic arguments.
struct fx_u32x64 {
    uint32_t v[64];
    fx_u32x64() {
        for (int i = 0; i < 64; i++) {
            v[i] = 0;
        }
    }
    fx_u32x64(uint32_t s) {
        for (int i = 0; i < 64; i++) {
            v[i] = s;
        }
    }
};
struct fx_i32x64 {
    int32_t v[64];
    fx_i32x64() {
        for (int i = 0; i < 64; i++) {
            v[i] = 0;
        }
    }
    fx_i32x64(int32_t s) {
        for (int i = 0; i < 64; i++) {
            v[i] = s;
        }
    }
};
typedef fx_u32x64 uint64;
typedef fx_i32x64 int64;

static inline uint64 as_uint64(float64 a) {
    uint64 r;
    for (int l = 0; l < 64; l++) {
        std::memcpy(&r.v[l], &a.v[l], 4);
    }
    return r;
}
static inline uint64 as_uint64(int64 a) {
    uint64 r;
    for (int l = 0; l < 64; l++) {
        r.v[l] = (uint32_t) a.v[l];
    }
    return r;
}
static inline int64 as_int64(uint64 a) {
    int64 r;
    for (int l = 0; l < 64; l++) {
        r.v[l] = (int32_t) a.v[l];
    }
    return r;
}
static inline float64 as_float64(uint64 a) {
    float64 r;
    for (int l = 0; l < 64; l++) {
        std::memcpy(&r.v[l], &a.v[l], 4);
    }
    return r;
}

// f32 tensor descriptor: dims FCD-first with trailing zeros (the ggml/launcher
// convention), strides in elements (all explicit; zero is only valid for a
// never-stepped axis).
struct h1441_host_tensor {
    float * data;
    int     dims[5];
    int     strides[5];
    // h1450 route C: the element size the launcher descriptor carries
    // (`element_size` in gaudi_tensor_view). 4 = f32/i32 (the original shim
    // form; `strides` are in f32/i32 elements); 1 = fp8 byte tensors (strides
    // in bytes). gen_addr() scales the element offset by this.
    int     elem_size = 4;
};

typedef const h1441_host_tensor * tensor;

namespace h1441_host {

inline thread_local int g_offset[5] = { 0, 0, 0, 0, 0 };
inline thread_local int g_size[5]   = { 1, 1, 1, 1, 1 };

inline void set_index_space(const int offset[5], const int size[5]) {
    for (int i = 0; i < 5; i++) {
        g_offset[i] = offset[i];
        g_size[i]   = size[i];
    }
}

}  // namespace h1441_host

static inline int5 get_index_space_offset() {
    int5 r = { { 0, 0, 0, 0, 0 } };
    for (int i = 0; i < 5; i++) {
        r.v[i] = h1441_host::g_offset[i];
    }
    return r;
}

static inline int5 get_index_space_size() {
    int5 r = { { 0, 0, 0, 0, 0 } };
    for (int i = 0; i < 5; i++) {
        r.v[i] = h1441_host::g_size[i];
    }
    return r;
}

static inline int get_dim_size(tensor t, int d) {
    return t->dims[d];
}

static inline long h1441_host_base(int5 c, tensor t) {
    long off = 0;
    for (int d = 0; d < 5; d++) {
        off += (long) c.v[d] * (long) t->strides[d];
    }
    return off;
}

static inline float * gen_addr(int5 c, tensor t) {
    return (float *) ((uint8_t *) t->data + h1441_host_base(c, t) * (long) t->elem_size);
}

static inline bool h1441_host_lane_inside(int5 c, tensor t, int lane) {
    const long e = (long) c.v[0] + (long) lane;
    if (e < 0 || e >= (long) t->dims[0]) {
        return false;
    }
    for (int d = 1; d < 5; d++) {
        if (t->dims[d] > 0 && (c.v[d] < 0 || c.v[d] >= t->dims[d])) {
            return false;
        }
    }
    return true;
}

static inline float64 v_f32_ld_g(const float * p) {
    float64 r;
    const float v = *p;
    for (int l = 0; l < 64; l++) {
        r.v[l] = v;
    }
    return r;
}

static inline float64 v_f32_ld_tnsr_b(int5 c, tensor t) {
    float64    r;
    const long base = h1441_host_base(c, t);
    for (int l = 0; l < 64; l++) {
        const bool ok = h1441_host_lane_inside(c, t, l);
        r.v[l] = ok ? t->data[base + (long) l * (long) t->strides[0]] : 0.0f;  // padding 0 past dim0
    }
    return r;
}

static inline void v_f32_st_tnsr(int5 c, tensor t, float64 v) {
    const long base = h1441_host_base(c, t);
    for (int l = 0; l < 64; l++) {
        if (h1441_host_lane_inside(c, t, l)) {
            t->data[base + (long) l * (long) t->strides[0]] = v.v[l];
        }
    }
}

// 4th argument = highest lane written; 5th = first lane (every call passes 0).
static inline void v_f32_st_tnsr_partial(int5 c, tensor t, float64 v, int last, int first) {
    const long base = h1441_host_base(c, t);
    for (int l = first; l <= last; l++) {
        if (h1441_host_lane_inside(c, t, l)) {
            t->data[base + (long) l * (long) t->strides[0]] = v.v[l];
        }
    }
}

static inline float64 v_f32_mul_b(float64 a, float64 b) {
    float64 r;
    for (int l = 0; l < 64; l++) {
        r.v[l] = a.v[l] * b.v[l];
    }
    return r;
}

static inline float64 v_f32_add_b(float64 a, float64 b) {
    float64 r;
    for (int l = 0; l < 64; l++) {
        r.v[l] = a.v[l] + b.v[l];
    }
    return r;
}

static inline float64 v_f32_sub_b(float64 a, float64 b) {
    float64 r;
    for (int l = 0; l < 64; l++) {
        r.v[l] = a.v[l] - b.v[l];
    }
    return r;
}

#ifndef SW_NEG
#    define SW_NEG (0x1 << 1)
#endif
// TPC NEARBYINT rounding switches (tpc-defs.h: SW_* = code << 16)
#ifndef SW_RHNE
#    define SW_RHNE (0x0 << 16)
#endif
#ifndef SW_RZ
#    define SW_RZ (0x1 << 16)
#endif
#ifndef SW_RU
#    define SW_RU (0x2 << 16)
#endif
#ifndef SW_RD
#    define SW_RD (0x3 << 16)
#endif

static inline float64 v_f32_mac_b(float64 a, float64 b, float64 c, int switches = 0) {
    float64 r;
    for (int l = 0; l < 64; l++) {
        r.v[l] = (switches & SW_NEG) ? std::fmaf(-a.v[l], b.v[l], c.v[l]) : std::fmaf(a.v[l], b.v[l], c.v[l]);
    }
    return r;
}

static inline float64 v_f32_nearbyint_b(float64 a, int switches = 0) {
    // NEARBYINT switches are mode << 16 (tpc-defs.h): 0 RHNE, 1 RZ, 2 RU, 3 RD.
    // Simulator-pinned: SW_RD on 2.5/-2.5/-0.03125/3.7/-3.7 gives 2/-3/-1/3/-4.
    float64 r;
    const int mode = (switches >> 16) & 0x7;
    for (int l = 0; l < 64; l++) {
        const float v = a.v[l];
        r.v[l] = mode == 3 ? std::floor(v)
               : mode == 2 ? std::ceil(v)
               : mode == 1 ? std::truncf(v)
                           : std::nearbyintf(v);
    }
    return r;
}

static inline float64 v_f32_abs_b(float64 a) {
    float64 r;
    for (int l = 0; l < 64; l++) {
        r.v[l] = std::fabs(a.v[l]);
    }
    return r;
}

// h1450 route C: the per-column amax / dynamic-quant intrinsics. IEEE maxNum
// (a NaN operand is ignored, both NaN -> NaN; the kernel's accumulator starts
// at 0, so an all-NaN range yields 0 as the fp8_amax_f32 sim twin pins).
static inline float64 v_f32_max_b(float64 a, float64 b) {
    float64 r;
    for (int l = 0; l < 64; l++) {
        r.v[l] = std::fmax(a.v[l], b.v[l]);
    }
    return r;
}

// Cross-lane maximum broadcast to all 64 lanes (the TPC reduce_max result is
// broadcast; the kernels store/use lane 0 only).
static inline float64 v_f32_reduce_max(float64 a) {
    float m = a.v[0];
    for (int l = 1; l < 64; l++) {
        m = std::fmax(m, a.v[l]);
    }
    float64 r(m);
    return r;
}

// Cross-lane sum broadcast to all 64 lanes (the h1450 K-contiguous MoE body's
// v_f32_reduce_add). The TPC reduce_add expands to a butterfly over the 64
// lanes (tpclib gaudi2.ll v_f32_reduce_add / the compiled disassembly: swap
// the 16-lane groups, add, swap the 32-lane halves, add, then the 8/4/2/1
// exchange steps, each followed by an add), so the model uses the same pairing
// order: XOR 16, 32, 8, 4, 2, 1. Every lane ends with the same tree sum.
static inline float64 v_f32_reduce_add(float64 a) {
    float cur[64];
    float nxt[64];
    for (int l = 0; l < 64; l++) {
        cur[l] = a.v[l];
    }
    static const int kPair[6] = { 16, 32, 8, 4, 2, 1 };
    for (int step = 0; step < 6; step++) {
        const int bit = kPair[step];
        for (int l = 0; l < 64; l++) {
            nxt[l] = cur[l] + cur[l ^ bit];
        }
        for (int l = 0; l < 64; l++) {
            cur[l] = nxt[l];
        }
    }
    return float64(cur[0]);
}

// Lane-wise select a == b ? c : d (the shipped quantizer's scale == 0 guard).
static inline float64 v_f32_sel_eq_f32_b(float64 a, float64 b, float64 c, float64 d) {
    float64 r;
    for (int l = 0; l < 64; l++) {
        r.v[l] = (a.v[l] == b.v[l]) ? c.v[l] : d.v[l];
    }
    return r;
}

// Lane-wise reciprocal. The TPC intrinsic is approximate; the host twin feeds
// only scales whose reciprocal is exact (powers of two) or values away from
// the fp8 rounding midpoints, as the fp8_kernels sim twin does for this op.
static inline float64 v_reciprocal_f32(float64 a) {
    float64 r;
    for (int l = 0; l < 64; l++) {
        const float x = a.v[l];
        r.v[l]        = x == 0.0f ? 0.0f : 1.0f / x;
    }
    return r;
}

static inline uint64 v_u32_and_b(uint64 a, uint64 b) {
    uint64 r;
    for (int l = 0; l < 64; l++) {
        r.v[l] = a.v[l] & b.v[l];
    }
    return r;
}
static inline uint64 v_u32_or_b(uint64 a, uint64 b) {
    uint64 r;
    for (int l = 0; l < 64; l++) {
        r.v[l] = a.v[l] | b.v[l];
    }
    return r;
}
static inline uint64 v_u32_xor_b(uint64 a, uint64 b) {
    uint64 r;
    for (int l = 0; l < 64; l++) {
        r.v[l] = a.v[l] ^ b.v[l];
    }
    return r;
}
static inline uint64 v_u32_add_b(uint64 a, uint64 b) {
    uint64 r;
    for (int l = 0; l < 64; l++) {
        r.v[l] = a.v[l] + b.v[l];
    }
    return r;
}
static inline uint64 v_u32_sub_b(uint64 a, uint64 b) {
    uint64 r;
    for (int l = 0; l < 64; l++) {
        r.v[l] = a.v[l] - b.v[l];
    }
    return r;
}
static inline int64 v_i32_add_b(int64 a, int64 b) {
    int64 r;
    for (int l = 0; l < 64; l++) {
        r.v[l] = a.v[l] + b.v[l];
    }
    return r;
}
static inline uint64 v_u32_shl_b(uint64 a, int64 b) {
    uint64 r;
    for (int l = 0; l < 64; l++) {
        const uint32_t s = (uint32_t) b.v[l] & 31u;
        r.v[l]          = a.v[l] << s;
    }
    return r;
}
static inline uint64 v_u32_shr_b(uint64 a, int64 b) {
    uint64 r;
    for (int l = 0; l < 64; l++) {
        const uint32_t s = (uint32_t) b.v[l] & 31u;
        r.v[l]          = a.v[l] >> s;
    }
    return r;
}

#define FX_SEL_U32(name, op)                                                                   \
    static inline uint64 v_u32_sel_##name##_u32_b(uint64 a, uint64 b, uint64 c, uint64 d) {    \
        uint64 r;                                                                              \
        for (int l = 0; l < 64; l++) {                                                         \
            r.v[l] = (a.v[l] op b.v[l]) ? c.v[l] : d.v[l];                                     \
        }                                                                                      \
        return r;                                                                              \
    }
FX_SEL_U32(eq, ==)
FX_SEL_U32(neq, !=)
FX_SEL_U32(grt, >)
FX_SEL_U32(geq, >=)
FX_SEL_U32(less, <)
FX_SEL_U32(leq, <=)
#undef FX_SEL_U32

#define FX_SEL_I32(name, op)                                                                   \
    static inline uint64 v_u32_sel_##name##_i32_b(int64 a, int64 b, uint64 c, uint64 d) {      \
        uint64 r;                                                                              \
        for (int l = 0; l < 64; l++) {                                                         \
            r.v[l] = (a.v[l] op b.v[l]) ? c.v[l] : d.v[l];                                     \
        }                                                                                      \
        return r;                                                                              \
    }
FX_SEL_I32(eq, ==)
FX_SEL_I32(neq, !=)
FX_SEL_I32(grt, >)
FX_SEL_I32(geq, >=)
FX_SEL_I32(less, <)
FX_SEL_I32(leq, <=)
#undef FX_SEL_I32

#define FX_SEL_I32_INT(name, op)                                                               \
    static inline int64 v_i32_sel_##name##_i32_b(int64 a, int64 b, int64 c, int64 d) {         \
        int64 r;                                                                               \
        for (int l = 0; l < 64; l++) {                                                         \
            r.v[l] = (a.v[l] op b.v[l]) ? c.v[l] : d.v[l];                                     \
        }                                                                                      \
        return r;                                                                              \
    }
FX_SEL_I32_INT(eq, ==)
FX_SEL_I32_INT(neq, !=)
FX_SEL_I32_INT(grt, >)
FX_SEL_I32_INT(geq, >=)
FX_SEL_I32_INT(less, <)
FX_SEL_I32_INT(leq, <=)
#undef FX_SEL_I32_INT

#define FX_SEL_F32(name, op)                                                                   \
    static inline uint64 v_u32_sel_##name##_f32_b(float64 a, float64 b, uint64 c, uint64 d) {  \
        uint64 r;                                                                              \
        for (int l = 0; l < 64; l++) {                                                         \
            r.v[l] = (a.v[l] op b.v[l]) ? c.v[l] : d.v[l];                                     \
        }                                                                                      \
        return r;                                                                              \
    }
FX_SEL_F32(eq, ==)
FX_SEL_F32(neq, !=)
FX_SEL_F32(grt, >)
FX_SEL_F32(geq, >=)
FX_SEL_F32(less, <)
FX_SEL_F32(leq, <=)
#undef FX_SEL_F32

static inline float64 v_convert_u32_to_f32_b(uint64 a, int switches = 0) {
    (void) switches;
    float64 r;
    for (int l = 0; l < 64; l++) {
        r.v[l] = (float) a.v[l];
    }
    return r;
}
static inline float64 v_convert_i32_to_f32_b(int64 a, int switches = 0) {
    (void) switches;
    float64 r;
    for (int l = 0; l < 64; l++) {
        r.v[l] = (float) a.v[l];
    }
    return r;
}
static inline uint64 v_convert_f32_to_u32_b(float64 a, int switches = 0) {
    (void) switches;
    uint64 r;
    for (int l = 0; l < 64; l++) {
        float v = std::nearbyintf(a.v[l]);
        if (v < 0.0f) {
            v = 0.0f;
        }
        r.v[l] = (uint32_t) v;
    }
    return r;
}

// raw u32 tensor/global load and store over the same 4-byte lanes as the f32
// tensor unit: bits are preserved exactly (no subnormal/NaN treatment).
static inline uint64 v_u32_ld_tnsr_b(int5 c, tensor t, int switches = 0, uint64 income = uint64(), bool predicate = 1) {
    (void) switches;
    (void) income;
    (void) predicate;
    uint64 r;
    const long base = h1441_host_base(c, t);
    for (int l = 0; l < 64; l++) {
        if (h1441_host_lane_inside(c, t, l)) {
            const float f = t->data[base + (long) l * (long) t->strides[0]];
            std::memcpy(&r.v[l], &f, 4);
        } else {
            r.v[l] = 0;
        }
    }
    return r;
}
static inline uint64 v_u32_ld_g(const float * p) {
    uint32_t bits;
    std::memcpy(&bits, p, 4);
    return uint64(bits);
}
// scalar i32 global load (the TPC s_i32_ld_g intrinsic, get_rows_f32_gaudi2.c):
// reads one 4-byte word from the global address gen_addr returns.
static inline int s_i32_ld_g(const float * p) {
    int32_t r;
    std::memcpy(&r, p, 4);
    return r;
}
// the same load through a `void *` global pointer (sync_gaudi2.h's retired
// sync_wait, compiled on the host by the dense GEMV twin include)
static inline int s_i32_ld_g(const void * p) {
    int32_t r;
    std::memcpy(&r, p, 4);
    return r;
}

// ---------------------------------------------------------------------------
// h1450 route C: the FP8 GEMV intrinsics (gemv_f8_e4m3_lanes_gaudi2.c and the
// slot-indexed MoE body). A `minifloat256` is 256 fp8_143 code bytes; a
// `float256` is four 64-lane f32 vectors (v1..v4 = result fields j = 0..3).
// ---------------------------------------------------------------------------
struct minifloat256 {
    uint8_t v[256];
};
struct float256 {
    float64 v1;
    float64 v2;
    float64 v3;
    float64 v4;
};

// Gaudi2 fp8_143 decode table (identical to gaudi-fp8.h decode_fp8_143).
static inline const std::array<float, 256> & h1441_host_fp8_table() {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t = {};
        for (int code = 0; code < 256; code++) {
            const int sign = code >> 7;
            const int e    = (code >> 3) & 0xF;
            const int m    = code & 0x7;
            float     x;
            if (e == 15) {
                x = m != 0 ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
            } else if (e == 0) {
                x = std::ldexp(static_cast<float>(m) / 8.0f, 1 - 7);
            } else {
                x = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
            }
            t[(size_t) code] = sign ? -x : x;
        }
        return t;
    }();
    return table;
}
static inline float h1441_host_decode_fp8_143(uint8_t code) {
    return h1441_host_fp8_table()[(size_t) code];
}

// 256-lane fp8 tensor load along dim0 (the `_b` form). Element size is the
// descriptor's elem_size (1 for fp8); lanes past any declared dim read 0.
static inline minifloat256 v_f8_ld_tnsr_b(int5 c, tensor t) {
    minifloat256   r;
    const long     base = h1441_host_base(c, t) * (long) t->elem_size;
    const long     step = (long) t->strides[0] * (long) t->elem_size;
    const uint8_t * d   = (const uint8_t *) t->data;
    bool           axes_ok = true;
    for (int ax = 1; ax < 5; ax++) {
        if (t->dims[ax] > 0 && (c.v[ax] < 0 || c.v[ax] >= t->dims[ax])) {
            axes_ok = false;
        }
    }
    const int n0 = t->dims[0];
    for (int l = 0; l < 256; l++) {
        const int r0 = c.v[0] + l;
        r.v[l]       = (axes_ok && r0 >= 0 && r0 < n0) ? d[base + (long) l * step] : (uint8_t) 0;
    }
    return r;
}

// one-byte global load broadcast to all 256 lanes (ld_probe-measured form).
static inline minifloat256 v_f8_ld_g(const float * p) {
    const uint8_t b = *(const uint8_t *) p;
    minifloat256  r;
    for (int i = 0; i < 256; i++) {
        r.v[i] = b;
    }
    return r;
}

// mac.f8_143 acc_fp32: input lane p = 4*i + j lands in result field j, lane i
// (the h1404 probe-pinned 4-way operand map). The fp8 product is exact in f32
// (4-bit significands), so the accumulate is one rounding per step.
static inline float256 v_f8_mac_acc32_b(minifloat256 w, minifloat256 x, float256 acc, int p0, int p1, int p2) {
    (void) p0;
    (void) p1;
    (void) p2;
    float256            r    = acc;
    float *             lane = r.v1.v;  // the four float64 fields are contiguous
    const std::array<float, 256> & lut = h1441_host_fp8_table();
    for (int p = 0; p < 256; p++) {
        const int i = p >> 2;
        const int j = p & 3;
        lane[j * 64 + i] += lut[w.v[p]] * lut[x.v[p]];
    }
    return r;
}
static inline void v_u32_st_tnsr(int5 c, tensor t, uint64 v) {
    const long base = h1441_host_base(c, t);
    for (int l = 0; l < 64; l++) {
        if (h1441_host_lane_inside(c, t, l)) {
            float f;
            std::memcpy(&f, &v.v[l], 4);
            t->data[base + (long) l * (long) t->strides[0]] = f;
        }
    }
}
static inline void v_u32_st_tnsr_partial(int5 c, tensor t, uint64 v, int last, int first) {
    const long base = h1441_host_base(c, t);
    for (int l = first; l <= last; l++) {
        if (h1441_host_lane_inside(c, t, l)) {
            float f;
            std::memcpy(&f, &v.v[l], 4);
            t->data[base + (long) l * (long) t->strides[0]] = f;
        }
    }
}

// the pass completion publish is a device-ordering side effect; a no-op on host
static inline void sync_publish_behalf(tensor value_t, tensor word) {
    (void) value_t;
    (void) word;
}

// ---------------------------------------------------------------------------
// h1450 route C: the FP8 quantizer intrinsics (fp8_quant_dyn_cols_f32). The
// convert is the TPC f32 -> fp8_143 step: round-to-nearest-even, saturate
// finite overflow and +/-inf to +/-0x77 (240), NaN -> 0x7F, and the scale
// multiply's -0 normalised to code 0x00 (the fp8_kernels sim twin's rules).
// ---------------------------------------------------------------------------
#ifndef SW_LINEAR
#    define SW_LINEAR (0x0 << 1)
#endif
#ifndef SW_CLIP_FP
#    define SW_CLIP_FP (0x1 << 4)
#endif
#ifndef SW_FP8_BIAS7
#    define SW_FP8_BIAS7 (0x1 << 8)
#endif

static inline uint8_t h1441_host_encode_fp8_143(float x) {
    uint32_t       bits;
    std::memcpy(&bits, &x, 4);
    const uint8_t  sign     = (uint8_t) ((bits >> 24) & 0x80u);
    const uint32_t mag_bits = bits & 0x7FFFFFFFu;
    if (mag_bits > 0x7F800000u) {
        return 0x7Fu;
    }
    if (mag_bits == 0x7F800000u) {
        return (uint8_t) (sign | 0x77u);
    }
    const int e_unbiased = (int) ((mag_bits >> 23) & 0xFFu) - 127;
    if (e_unbiased < -6) {
        float        a;
        const uint32_t ab = bits & 0x7FFFFFFFu;
        std::memcpy(&a, &ab, 4);
        const float scaled = std::ldexp(a, 9);
        int         q      = (int) scaled;
        const float frac   = scaled - (float) q;
        if (frac > 0.5f || (frac == 0.5f && (q & 1))) {
            ++q;
        }
        if (q > 8) {
            q = 8;
        }
        return (uint8_t) (sign | (uint8_t) q);
    }
    if (e_unbiased > 7) {
        return (uint8_t) (sign | 0x77u);
    }
    int          e      = e_unbiased + 7;
    float        a;
    const uint32_t ab   = bits & 0x7FFFFFFFu;
    std::memcpy(&a, &ab, 4);
    const float  scaled = std::ldexp(a, 3 - e_unbiased);
    int          q      = (int) scaled;
    const float  frac   = scaled - (float) q;
    if (frac > 0.5f || (frac == 0.5f && (q & 1))) {
        ++q;
    }
    int m = q - 8;
    if (m == 8) {
        ++e;
        m = 0;
    }
    if (e > 14) {
        return (uint8_t) (sign | 0x77u);
    }
    return (uint8_t) (sign | (uint8_t) ((e << 3) | m));
}

static inline minifloat256 convert_float256_to_minifloat256(float256 v, int switches) {
    (void) switches;
    minifloat256 r;
    const float * lane = v.v1.v;  // the four float64 fields are contiguous
    for (int i = 0; i < 256; i++) {
        const float x = lane[i];
        r.v[i]        = (x == 0.0f) ? (uint8_t) 0x00 : h1441_host_encode_fp8_143(x);
    }
    return r;
}

static inline void v_f8_st_tnsr(int5 c, tensor t, minifloat256 f) {
    const long     base = h1441_host_base(c, t) * (long) t->elem_size;
    const long     step = (long) t->strides[0] * (long) t->elem_size;
    uint8_t *      d    = (uint8_t *) t->data;
    bool           axes_ok = true;
    for (int ax = 1; ax < 5; ax++) {
        if (t->dims[ax] > 0 && (c.v[ax] < 0 || c.v[ax] >= t->dims[ax])) {
            axes_ok = false;
        }
    }
    if (!axes_ok) {
        return;
    }
    const int n0 = t->dims[0];
    for (int l = 0; l < 256; l++) {
        const int r0 = c.v[0] + l;
        if (r0 >= 0 && r0 < n0) {
            d[base + (long) l * step] = f.v[l];
        }
    }
}
