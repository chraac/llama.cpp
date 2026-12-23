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

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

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
};

typedef const h1441_host_tensor * tensor;

namespace h1441_host {

inline int g_offset[5] = { 0, 0, 0, 0, 0 };
inline int g_size[5]   = { 1, 1, 1, 1, 1 };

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
    return t->data + h1441_host_base(c, t);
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
