/*
 * h1403: host-side gate for the native FP8 E4M3 path (card-free).
 *
 * Covers Item 0 (knob parse once, contract predicate scalar/[N]/wrong-N/
 * missing-scale/wrong-type/non-contiguous/shape-mirrors-fits_one_activation,
 * NATIVE_FP8 feature reporting, clean refusal of the production claim seam),
 * Item 1 (OCP -> fp8_143 rule-A mapping exact on normals, scale adjust, row
 * policy, plane spec size/stride, planted wrong mapping detected) and the
 * h1401 codec it is pinned to. Links the backend (ggml) like test-gaudi-knobs.
 */

#include "gaudi-fp8.h"
#include "gaudi-ops.h"
#include "../tests/gaudi-mme-fp8.h"
#include "knob_env.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-gaudi.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

using ggml::gaudi::env_snapshot;
using ggml::gaudi::fp8_plane_cached;
using ggml::gaudi::fp8_plane_forget;
using ggml::gaudi::fp8_plane_materialise;
using ggml::gaudi::gaudi_tensor_extra;
using ggml::gaudi::backend_knobs;
using ggml::gaudi::ops_knobs;
using ggml::gaudi::fp8::decode_fp8_143;
using ggml::gaudi::fp8::decode_ocp_e4m3;
using ggml::gaudi::fp8::encode_fp8_143;
using ggml::gaudi::fp8::map_rule_a;
using ggml::gaudi::fp8::map_weight_rows;
using ggml::gaudi::fp8::moe_weight_geometry_ok;
using ggml::gaudi::fp8::mul_mat_refusal;
using ggml::gaudi::fp8::plane_spec;
using ggml::gaudi::fp8::plane_spec_of;

struct raw_env : env_snapshot {
    static void set(const char * name, const char * value) { env_snapshot::set(name, value, 1); }
};

// GGML_LOG_WARN lands on stderr; capture it to pin the warn-once behavior.
std::string capture_stderr(const std::function<void()> & fn) {
    std::fflush(stderr);
    FILE * tmp = std::tmpfile();
    if (tmp == nullptr) {
        return "<tmpfile failed>";
    }
    const int saved = dup(fileno(stderr));
    dup2(fileno(tmp), fileno(stderr));
    fn();
    std::fflush(stderr);
    dup2(saved, fileno(stderr));
    close(saved);

    std::rewind(tmp);
    std::string out;
    char        buf[512];
    size_t      n;
    while ((n = std::fread(buf, 1, sizeof(buf), tmp)) > 0) {
        out.append(buf, n);
    }
    std::fclose(tmp);
    return out;
}

size_t count_substr(const std::string & hay, const std::string & needle) {
    size_t n = 0, pos = 0;
    while ((pos = hay.find(needle, pos)) != std::string::npos) {
        ++n;
        pos += needle.size();
    }
    return n;
}

struct recording_launcher : ggml::gaudi::launcher {
    int  launch_calls  = 0;
    int  sync_calls    = 0;
    int  drain_calls   = 0;
    int  flush_calls   = 0;
    int  scratch_calls = 0;
    int  ensure_calls  = 0;
    int  lazy_calls    = 0;
    int  ensure_rc     = 0;
    int  lazy_rc       = 0;
    int  exempt_calls  = 0;
    int  fd            = 7;
    bool real          = true;
    // h1452: route-C dispatch bookkeeping. `events` records the pass/arena
    // calls in order ("flush", "ensure", "lazy", "launch") and `kernels` the
    // launched kernel names.
    uint64_t                 arena_op_bytes = 0;
    std::vector<std::string> events;
    std::vector<std::string> kernels;
    // h1456: descriptor geometry of each launch (same order as `kernels`).
    std::vector<uint32_t> index_space0;
    std::vector<uint32_t> index_space1;
    std::vector<uint32_t> parts_hint;
    void exempt_graph_from_op_cut() override { exempt_calls++; }

    int launch(const ggml::gaudi::gaudi_launch_desc & d) override {
        launch_calls++;
        events.emplace_back("launch");
        kernels.emplace_back(d.kernel_name != nullptr ? d.kernel_name : "");
        index_space0.push_back(d.index_space[0]);
        index_space1.push_back(d.index_space[1]);
        parts_hint.push_back(d.parts_hint);
        return 0;
    }
    int synchronize() override {
        sync_calls++;
        return 0;
    }
    int drain_claim_cast() override {
        drain_calls++;
        return 0;
    }
    int flush_pass() override {
        flush_calls++;
        events.emplace_back("flush");
        return 0;
    }
    int device_fd() const override { return fd; }
    bool real_device() const override { return real; }
    uint64_t scratch(size_t) override {
        scratch_calls++;
        return 0;
    }
    uint64_t scratch_slot(uint32_t, size_t) override {
        scratch_calls++;
        // route C requires nonzero scratch slots; distinct VAs per handout.
        return 0x900000ull + (uint64_t) scratch_calls * 0x1000ull;
    }
    uint64_t batch_arena_op_bytes(uint32_t) const override { return arena_op_bytes; }
    int ensure_batch_arena(uint64_t) override {
        ensure_calls++;
        events.emplace_back("ensure");
        return ensure_rc;
    }
    int ensure_batch_arena_lazy(uint64_t) override {
        lazy_calls++;
        events.emplace_back("lazy");
        return lazy_rc;
    }
    bool quiet() const {
        return launch_calls == 0 && sync_calls == 0 && drain_calls == 0 && flush_calls == 0 &&
               scratch_calls == 0 && ensure_calls == 0 && lazy_calls == 0;
    }
};

ggml_backend_buffer_type * dev_buft() {
    static ggml_backend_buffer_type t = {};
    return &t;
}
bool host_is_host(ggml_backend_buffer_type_t) { return true; }
ggml_backend_buffer_type * host_buft() {
    static ggml_backend_buffer_type t = [] {
        ggml_backend_buffer_type b = {};
        b.iface                   = {};
        b.iface.is_host            = host_is_host;
        return b;
    }();
    return &t;
}
ggml_backend_buffer * dev_buffer() {
    static ggml_backend_buffer b = [] {
        ggml_backend_buffer x = {};
        x.buft = dev_buft();
        x.size = 1;
        return x;
    }();
    return &b;
}
ggml_backend_buffer * host_buffer() {
    static ggml_backend_buffer b = [] {
        ggml_backend_buffer x = {};
        x.buft = host_buft();
        x.size = 1;
        return x;
    }();
    return &b;
}

// A metadata-only F8 MUL_MAT node (the shape the kxn host test uses).
struct f8_node {
    ggml_context * ctx = nullptr;
    ggml_tensor *  w   = nullptr;
    ggml_tensor *  x   = nullptr;
    ggml_tensor *  dst = nullptr;
    ggml_tensor *  sa  = nullptr;
    ggml_tensor *  sb  = nullptr;

    f8_node(uint32_t n, uint32_t k, uint32_t n_tok, int scale_a_form, int scale_b_form) {
        ggml_init_params ip = {
            /*.mem_size =*/ ggml_tensor_overhead() * 24 + ggml_graph_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc =*/ true,
        };
        ctx = ggml_init(ip);
        w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F8_E4M3, (int64_t) k, (int64_t) n);
        x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) k, (int64_t) n_tok);
        dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) n, (int64_t) n_tok);
        dst->op     = GGML_OP_MUL_MAT;
        dst->src[0] = w;
        dst->src[1] = x;
        if (scale_a_form == 1) {
            sa = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);  // scalar
        } else if (scale_a_form == 2) {
            sa = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) n);  // [N]
        } else if (scale_a_form == 3) {
            sa = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) n + 1);  // wrong N
        } else if (scale_a_form == 4) {
            // non-contiguous permuted view (test-backend-ops scale_view form)
            ggml_tensor * base = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, (int64_t) n, 1);
            ggml_tensor * v    = ggml_view_3d(ctx, base, 1, (int64_t) n, 1, base->nb[1], base->nb[2],
                                              sizeof(float));
            sa = ggml_permute(ctx, v, 2, 0, 1, 3);
        }
        dst->src[2] = sa;
        if (scale_b_form == 1) {
            sb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        } else if (scale_b_form == 2) {
            sb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);  // not a scalar
        }
        dst->src[3] = sb;
    }
    ~f8_node() {
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
    f8_node(const f8_node &)            = delete;
    f8_node & operator=(const f8_node &) = delete;
};

// h1452: a qualifying route-C MUL_MAT_ID node (the gate/up shape by default:
// K = 2048, N = 512, b_rows = 1, n_used = 8, n_as = 256) whose F8_E4M3 weight
// carries the MME expert plane and its row_mult vector — the same metadata the
// slot predicate (gaudi-moe-slot-gate.h) reads. The data pointers are synthetic
// device addresses; the recording launcher never dereferences them.
struct slot_node {
    ggml_context *                  ctx = nullptr;
    ggml_tensor *                   w   = nullptr;
    ggml_tensor *                   b   = nullptr;
    ggml_tensor *                   ids = nullptr;
    ggml_tensor *                   sa  = nullptr;
    ggml_tensor *                   dst = nullptr;
    ggml::gaudi::gaudi_tensor_extra ex{};

    slot_node(int64_t k = 2048, int64_t n = 512, int64_t b_rows = 1, int64_t n_as = 256, int64_t n_used = 8) {
        ggml_init_params ip = {
            /*.mem_size =*/ ggml_tensor_overhead() * 24 + ggml_graph_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc =*/ true,
        };
        ctx = ggml_init(ip);
        w   = ggml_new_tensor_3d(ctx, GGML_TYPE_F8_E4M3, k, n, n_as);
        b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, b_rows);
        ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
        sa  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n_as);
        dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n_used);
        w->data   = (void *) (uintptr_t) 0x100000;
        b->data   = (void *) (uintptr_t) 0x200000;
        ids->data = (void *) (uintptr_t) 0x300000;
        sa->data  = (void *) (uintptr_t) 0x400000;
        dst->data = (void *) (uintptr_t) 0x500000;
        ex.has_fp8plane    = true;
        ex.fp8plane.src    = (uint64_t) (uintptr_t) w->data;
        ex.fp8plane.allocs = { ggml::gaudi::repack_alloc{ 0, 0x1000, 0, false, nullptr },
                               ggml::gaudi::repack_alloc{ 0, 0x2000, 0, false, nullptr } };
        ex.fp8_plane_n     = (uint32_t) n;
        ex.fp8_plane_k     = (uint32_t) k;
        ex.fp8_plane_n_as  = (uint32_t) n_as;
        w->extra           = &ex;
        dst->op            = GGML_OP_MUL_MAT_ID;
        for (int i = 0; i < GGML_MAX_SRC; ++i) {
            dst->src[i] = nullptr;
        }
        dst->src[0] = w;
        dst->src[1] = b;
        dst->src[2] = ids;
        dst->src[3] = sa;
    }
    ~slot_node() {
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
    slot_node(const slot_node &)            = delete;
    slot_node & operator=(const slot_node &) = delete;
};

}  // namespace

// ---------------------------------------------------------------------------
// Knob: GGML_GAUDI_FP8 parsed once, default ON since h1411, tri-state:
// unset/empty/"1" = ON; exactly "0" = OFF; anything else = ON + one warning.
// ---------------------------------------------------------------------------
TEST(GaudiFp8, KnobDefaultOnTriStateWarnOnceAndReadOnce) {
    auto clear = [] { env_writer::unsetenv("GGML_GAUDI_FP8"); };
    clear();
    EXPECT_TRUE(backend_knobs::instance().fp8());
    EXPECT_TRUE(ops_knobs::instance().fp8());

    env_writer::setenv("GGML_GAUDI_FP8", "", 1);
    EXPECT_TRUE(backend_knobs::instance().fp8());
    EXPECT_TRUE(ops_knobs::instance().fp8());

    // Exactly "0" is the same-binary opt-out in both tables.
    env_writer::setenv("GGML_GAUDI_FP8", "0", 1);
    EXPECT_FALSE(backend_knobs::instance().fp8());
    EXPECT_FALSE(ops_knobs::instance().fp8());

    env_writer::setenv("GGML_GAUDI_FP8", "1", 1);
    EXPECT_TRUE(backend_knobs::instance().fp8());
    EXPECT_TRUE(ops_knobs::instance().fp8());

    // anything but the exact "0" / "1" tokens is invalid -> stays ON in both
    // tables and the parse flags !ok (the table warns once per process).
    for (const char * v : { "2", "00", "on", "true", " 1", "1 ", "01" }) {
        env_writer::setenv("GGML_GAUDI_FP8", v, 1);
        EXPECT_TRUE(backend_knobs::instance().fp8()) << v;
        EXPECT_TRUE(ops_knobs::instance().fp8()) << v;
        EXPECT_FALSE(ggml::gaudi::fp8::knob_parse(v).ok) << v;
        EXPECT_TRUE(ggml::gaudi::fp8::knob_parse(v).enabled) << v;
    }
    EXPECT_TRUE(ggml::gaudi::fp8::knob_parse(nullptr).enabled);
    EXPECT_TRUE(ggml::gaudi::fp8::knob_parse(nullptr).ok);
    EXPECT_TRUE(ggml::gaudi::fp8::knob_parse("1").enabled);
    EXPECT_TRUE(ggml::gaudi::fp8::knob_parse("1").ok);
    EXPECT_FALSE(ggml::gaudi::fp8::knob_parse("0").enabled);
    EXPECT_TRUE(ggml::gaudi::fp8::knob_parse("0").ok);
    EXPECT_TRUE(ggml::gaudi::fp8::knob_parse("").enabled);
    EXPECT_TRUE(ggml::gaudi::fp8::knob_parse("").ok);
    EXPECT_FALSE(ggml::gaudi::fp8::knob_parse("bogus").ok);
    EXPECT_TRUE(ggml::gaudi::fp8::knob_parse("bogus").enabled);

    // The pure parse function emits nothing; the table load emits exactly one
    // warning per process for an invalid value even though both tables parse
    // the knob (the second and later reloads are silent).
    ggml::gaudi::fp8::knob_warn_reset_for_test();
    const std::string quiet = capture_stderr([] { (void) ggml::gaudi::fp8::knob_parse("2"); });
    EXPECT_EQ(count_substr(quiet, "ignoring GGML_GAUDI_FP8"), 0u) << quiet;
    const std::string first = capture_stderr([] { env_writer::setenv("GGML_GAUDI_FP8", "bogus", 1); });
    EXPECT_EQ(count_substr(first, "ignoring GGML_GAUDI_FP8=\"bogus\""), 1u) << first;
    EXPECT_NE(first.find("native FP8 stays on"), std::string::npos) << first;
    const std::string second = capture_stderr([] { env_writer::setenv("GGML_GAUDI_FP8", "2", 1); });
    EXPECT_EQ(count_substr(second, "ignoring GGML_GAUDI_FP8"), 0u) << second;

    // parse-once: a raw environment change behind the tables is invisible
    // until a reset (params::reset in tests; production has no reset).
    env_writer::setenv("GGML_GAUDI_FP8", "0", 1);
    ASSERT_FALSE(backend_knobs::instance().fp8());
    ASSERT_FALSE(ops_knobs::instance().fp8());
    raw_env::set("GGML_GAUDI_FP8", "1");
    EXPECT_FALSE(backend_knobs::instance().fp8());
    EXPECT_FALSE(ops_knobs::instance().fp8());
    env_writer::setenv("GGML_GAUDI_FP8", "1", 1);
    ASSERT_TRUE(backend_knobs::instance().fp8());
    ASSERT_TRUE(ops_knobs::instance().fp8());
    raw_env::set("GGML_GAUDI_FP8", "0");
    EXPECT_TRUE(backend_knobs::instance().fp8());
    EXPECT_TRUE(ops_knobs::instance().fp8());
    clear();
    EXPECT_TRUE(backend_knobs::instance().fp8());
    EXPECT_TRUE(ops_knobs::instance().fp8());
}

// h1409: GGML_GAUDI_FP8_TPC_PLANE (the optional second weight image) is a
// strict opt-in, default OFF, parsed once in backend_knobs. Its parse is the
// default-off variant (knob_parse_opt_in), unaffected by the h1411 flip.
TEST(GaudiFp8, TpcPlaneKnobDefaultOffStrictParseAndReadOnce) {
    auto clear = [] { env_writer::unsetenv("GGML_GAUDI_FP8_TPC_PLANE"); };
    clear();
    EXPECT_FALSE(backend_knobs::instance().fp8_tpc_plane());
    for (const char * v : { "", "0" }) {
        env_writer::setenv("GGML_GAUDI_FP8_TPC_PLANE", v, 1);
        EXPECT_FALSE(backend_knobs::instance().fp8_tpc_plane()) << v;
        EXPECT_TRUE(ggml::gaudi::fp8::knob_parse_opt_in(v).ok) << v;
        EXPECT_FALSE(ggml::gaudi::fp8::knob_parse_opt_in(v).enabled) << v;
    }
    env_writer::setenv("GGML_GAUDI_FP8_TPC_PLANE", "1", 1);
    EXPECT_TRUE(backend_knobs::instance().fp8_tpc_plane());
    for (const char * v : { "2", "00", "on", "true", " 1", "1 ", "01" }) {
        env_writer::setenv("GGML_GAUDI_FP8_TPC_PLANE", v, 1);
        EXPECT_FALSE(backend_knobs::instance().fp8_tpc_plane()) << v;
        EXPECT_FALSE(ggml::gaudi::fp8::knob_parse_opt_in(v).ok) << v;
        EXPECT_FALSE(ggml::gaudi::fp8::knob_parse_opt_in(v).enabled) << v;
    }
    env_writer::setenv("GGML_GAUDI_FP8_TPC_PLANE", "1", 1);
    ASSERT_TRUE(backend_knobs::instance().fp8_tpc_plane());
    raw_env::set("GGML_GAUDI_FP8_TPC_PLANE", "0");
    EXPECT_TRUE(backend_knobs::instance().fp8_tpc_plane());
    clear();
    EXPECT_FALSE(backend_knobs::instance().fp8_tpc_plane());
}

// ---------------------------------------------------------------------------
// Mapping rule A (Item 1): exact on normals, scale adjust, row policy.
// ---------------------------------------------------------------------------
TEST(GaudiFp8, RuleATableMatchesH1401Reference) {
    // Cross-check the shipped table against the h1401 test-only codec.
    for (int i = 0; i < 256; ++i) {
        const uint8_t code = static_cast<uint8_t>(i);
        const uint8_t mine = map_rule_a(code);
        const uint8_t ref  = ggml::gaudi::mme::fp8::encode_fp8_143(
            ggml::gaudi::mme::fp8::decode_ocp_e4m3(code) * 0.5f);
        EXPECT_EQ(mine, ref) << "code " << i;
        EXPECT_EQ(mine, encode_fp8_143(decode_ocp_e4m3(code) * 0.5f)) << "code " << i;
    }
    // Normals (e >= 2, including the e = 15 finite codes) are an exact
    // exponent decrement: 0x78..0x7E -> 0x70..0x76, 0xF8..0xFE -> 0xF0..0xF6.
    size_t normals = 0, finite_exact = 0, finite_rounded = 0, nan_codes = 0;
    for (int i = 0; i < 256; ++i) {
        const uint8_t code = static_cast<uint8_t>(i);
        const int     mag  = code & 0x7F;
        const uint8_t m    = map_rule_a(code);
        if (mag == 0x7F) {
            EXPECT_TRUE(std::isnan(decode_fp8_143(m)));
            ++nan_codes;
            continue;
        }
        if (((mag >> 3) & 0xF) >= 2) {
            EXPECT_EQ(m, static_cast<uint8_t>((code & 0x80u) | (mag - 8u))) << "code " << i;
            ++normals;
        }
        const double orig = (double) decode_ocp_e4m3(code);
        const double got  = 2.0 * (double) decode_fp8_143(m);
        if (got == orig) {
            ++finite_exact;
        } else {
            ++finite_rounded;
        }
    }
    EXPECT_EQ(normals, 222u);
    EXPECT_EQ(finite_exact, 238u);
    EXPECT_EQ(finite_rounded, 16u);
    EXPECT_EQ(nan_codes, 2u);
    for (int m = 0; m <= 6; ++m) {
        EXPECT_EQ(map_rule_a(static_cast<uint8_t>(0x78 + m)), static_cast<uint8_t>(0x70 + m));
        EXPECT_EQ(map_rule_a(static_cast<uint8_t>(0xF8 + m)), static_cast<uint8_t>(0xF0 + m));
    }
    // The exact 16 rounding boundary outputs (e = 0/1 ties, RNE):
    // e=0 odd mantissas round down to even; e=1 odd mantissas tie to even.
    const uint8_t rounded_in[]  = { 0x01, 0x03, 0x05, 0x07, 0x09, 0x0B, 0x0D, 0x0F };
    const uint8_t rounded_out[] = { 0x00, 0x02, 0x02, 0x04, 0x04, 0x06, 0x06, 0x08 };
    for (size_t i = 0; i < 8; ++i) {
        EXPECT_EQ(map_rule_a(rounded_in[i]), rounded_out[i]) << "in " << (int) rounded_in[i];
        EXPECT_EQ(map_rule_a(static_cast<uint8_t>(rounded_in[i] | 0x80u)),
                  static_cast<uint8_t>(rounded_out[i] | 0x80u));
    }
}

TEST(GaudiFp8, RowMappingPolicyAndScaleAdjust) {
    // 3 rows: row 0 normals only (identity, x1); row 1 contains 0x7E and 0xF8
    // (remapped, x2); row 2 normals including 0x77 (identity, x1).
    constexpr uint32_t n = 3, k = 8;
    std::vector<uint8_t> src = {
        0x00, 0x38, 0x77, 0xB8, 0xC0, 0xF7, 0x40, 0x70,  // row 0: e < 15 only
        0x7E, 0xF8, 0x78, 0x00, 0x7F, 0x3C, 0xFE, 0x01,  // row 1: e = 15 codes
        0x77, 0xF7, 0x41, 0x44, 0x50, 0x60, 0x70, 0x80,  // row 2: normals
    };
    std::vector<uint8_t> dst(n * k, 0xA5);
    std::vector<float>   rm(n, -1.0f);
    const uint32_t remapped = map_weight_rows(src.data(), n, k, dst.data(), rm.data());
    EXPECT_EQ(remapped, 1u);
    EXPECT_EQ(rm[0], 1.0f);
    EXPECT_EQ(rm[1], 2.0f);
    EXPECT_EQ(rm[2], 1.0f);
    // identity rows are byte-identical to the source
    for (uint32_t j = 0; j < k; ++j) {
        EXPECT_EQ(dst[0 * k + j], src[0 * k + j]);
        EXPECT_EQ(dst[2 * k + j], src[2 * k + j]);
    }
    // remapped row: every byte through rule A
    for (uint32_t j = 0; j < k; ++j) {
        EXPECT_EQ(dst[1 * k + j], map_rule_a(src[1 * k + j]));
    }
    // value equivalence on every normal in the remapped row: 2 * decode(mapped)
    // == decode_ocp(orig)
    for (uint32_t j = 0; j < k; ++j) {
        const uint8_t c = src[1 * k + j];
        const int     e = ((c & 0x7F) >> 3) & 0xF;
        if (e >= 2 && (c & 0x7F) != 0x7F) {
            EXPECT_DOUBLE_EQ(2.0 * (double) decode_fp8_143(dst[1 * k + j]),
                             (double) decode_ocp_e4m3(c))
                << "element " << j;
        }
    }
    // in-place mapping is allowed and equal
    std::vector<uint8_t> in_place = src;
    std::vector<float>   rm2(n, -1.0f);
    EXPECT_EQ(map_weight_rows(in_place.data(), n, k, in_place.data(), rm2.data()), 1u);
    EXPECT_EQ(in_place, dst);
    EXPECT_EQ(rm2, rm);

    // Planted wrong mapping (naive identity on e = 15, i.e. no remap) MUST be
    // detected by the same equivalence check: 0x7E decodes to NaN on Gaudi2.
    EXPECT_TRUE(std::isnan(decode_fp8_143(src[1 * k + 0])));
    EXPECT_FALSE(std::isnan(decode_fp8_143(dst[1 * k + 0])));
}

TEST(GaudiFp8, PlaneSpecSizeAndRefusals) {
    ggml_init_params ip = {
        /*.mem_size =*/ ggml_tensor_overhead() * 16,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    ASSERT_NE(ctx, nullptr);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F8_E4M3, 5120, 1024);
    plane_spec    spec;
    ASSERT_TRUE(plane_spec_of(w, &spec));
    EXPECT_EQ(spec.n, 1024u);
    EXPECT_EQ(spec.k, 5120u);
    EXPECT_EQ(spec.bytes, (size_t) 5120 * 1024);  // 1 B/element, no expansion
    EXPECT_EQ(spec.row_mult_bytes, (size_t) 1024 * 4);
    EXPECT_EQ(spec.bytes, ggml_nbytes(w));
    // h1409: the default plane is ONE image (no TPC GEMV plane); the h1404
    // TPC geometry is opt-in (GGML_GAUDI_FP8_TPC_PLANE=1).
    EXPECT_EQ(spec.tpc_bytes, (size_t) 0);
    ASSERT_TRUE(plane_spec_of(w, &spec, true));
    EXPECT_EQ(spec.tpc_bytes, (size_t) 1 * 1024 * 5120);

    // type / rank / view refusals
    ggml_tensor * q4 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 5120, 1024);
    EXPECT_FALSE(plane_spec_of(q4, &spec));
    // h1407: a contiguous 3-D [K, N, n_as] expert weight is admitted (default:
    // MME n_as*n*k + row_mult n_as*n floats; opt-in TPC n_as*pad(n)*k).
    ggml_tensor * w3 = ggml_new_tensor_3d(ctx, GGML_TYPE_F8_E4M3, 5120, 1024, 2);
    ASSERT_TRUE(plane_spec_of(w3, &spec));
    EXPECT_EQ(spec.n, 1024u);
    EXPECT_EQ(spec.k, 5120u);
    EXPECT_EQ(spec.n_as, 2u);
    EXPECT_EQ(spec.bytes, (size_t) 2 * 5120 * 1024);
    EXPECT_EQ(spec.row_mult_bytes, (size_t) 2 * 1024 * 4);
    EXPECT_EQ(spec.src_expert_stride, (size_t) 5120 * 1024);
    EXPECT_EQ(spec.tpc_bytes, (size_t) 0);
    ASSERT_TRUE(plane_spec_of(w3, &spec, true));
    EXPECT_EQ(spec.tpc_bytes, (size_t) 2 * 1024 * 5120);  // padded(1024) = 1024
    ggml_tensor * base = ggml_new_tensor_2d(ctx, GGML_TYPE_F8_E4M3, 5120, 1024);
    ggml_tensor * view = ggml_view_2d(ctx, base, 5120, 1024, base->nb[1], 0);
    EXPECT_FALSE(plane_spec_of(view, &spec));
    EXPECT_TRUE(plane_spec_of(base, &spec));
    EXPECT_EQ(spec.n_as, 1u);
    // h1407: an m_v view (3-D, padded nb[2]) is refused for the eager plane
    // but passes the geometry predicate the lazy dispatch path asks for.
    ggml_tensor * base_mv = ggml_new_tensor_3d(ctx, GGML_TYPE_F8_E4M3, 64, 12, 4);
    ggml_tensor * as_mv   = ggml_view_3d(ctx, base_mv, 64, 8, 4, base_mv->nb[1], base_mv->nb[2], 0);
    EXPECT_FALSE(plane_spec_of(as_mv, &spec));
    EXPECT_TRUE(plane_spec_of(base_mv, &spec));
    EXPECT_EQ(spec.n, 12u);
    EXPECT_TRUE(moe_weight_geometry_ok(as_mv));
    EXPECT_TRUE(moe_weight_geometry_ok(base_mv));
    ggml_tensor * bad_stride = ggml_new_tensor_3d(ctx, GGML_TYPE_F8_E4M3, 64, 8, 4);
    bad_stride->nb[2]        = (size_t) 64 * 8 - 64;  // overlapping experts
    EXPECT_FALSE(moe_weight_geometry_ok(bad_stride));
    ggml_tensor * not_f8 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 8, 4);
    EXPECT_FALSE(moe_weight_geometry_ok(not_f8));
    ggml_free(ctx);
}

// h1407: the per-expert host plane builder maps each expert independently
// (rule A, row_mult, TPC N-fastest) with the expert stride honoured.
TEST(GaudiFp8, ExpertPlaneMapping) {
    using namespace ggml::gaudi::fp8;
    const uint32_t n_as = 3, n = 5, k = 7;
    const size_t   stride = (size_t) n * k;  // dense 3-D
    std::vector<uint8_t> src((size_t) n_as * stride);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = (uint8_t) ((i * 37u + 11u) % 0x70u);  // e < 15 only: no remap rows
    }
    // expert 1 row 2 gets an OCP e=15 code 0x7E (finite 448; Gaudi2 decodes NaN)
    src[(size_t) 1 * stride + (size_t) 2 * k + 3] = 0x7E;
    // expert 2 row 4 gets 0x78 (e=15 inf on Gaudi2; OCP 2^15? still e=15 -> remap)
    src[(size_t) 2 * stride + (size_t) 4 * k + 0] = 0x78;
    std::vector<uint8_t> plane((size_t) n_as * n * k);
    std::vector<float>   rm((size_t) n_as * n, 0.0f);
    const uint32_t       np = tpc_padded_rows(n);
    std::vector<uint8_t> tpc((size_t) n_as * np * k, 0xA5);
    const uint32_t remapped = map_expert_planes(src.data(), n, k, n_as, stride, plane.data(), rm.data(), tpc.data());
    EXPECT_EQ(remapped, 2u);
    for (uint32_t e = 0; e < n_as; ++e) {
        std::vector<uint8_t> want_plane((size_t) n * k);
        std::vector<float>   want_rm((size_t) n, 1.0f);
        map_weight_rows(src.data() + (size_t) e * stride, n, k, want_plane.data(), want_rm.data());
        for (uint32_t i = 0; i < n * k; ++i) {
            EXPECT_EQ(plane[(size_t) e * n * k + i], want_plane[i]) << "e=" << e << " i=" << i;
        }
        for (uint32_t r = 0; r < n; ++r) {
            EXPECT_FLOAT_EQ(rm[(size_t) e * n + r], want_rm[r]) << "e=" << e << " r=" << r;
        }
        std::vector<uint8_t> want_tpc((size_t) np * k, 0);
        map_tpc_plane(want_plane.data(), n, k, want_tpc.data());
        for (size_t i = 0; i < want_tpc.size(); ++i) {
            EXPECT_EQ(tpc[(size_t) e * np * k + i], want_tpc[i]) << "e=" << e << " i=" << i;
        }
    }
    // expert 0 is the identity; expert 1 has row_mult 2 at row 2 only.
    EXPECT_FLOAT_EQ(rm[2], 1.0f);
    EXPECT_FLOAT_EQ(rm[(size_t) 1 * n + 2], 2.0f);
    EXPECT_FLOAT_EQ(rm[(size_t) 1 * n + 0], 1.0f);
    EXPECT_FLOAT_EQ(rm[(size_t) 2 * n + 4], 2.0f);
    // Planted wrong expert stride (shared rows across experts) differs.
    std::vector<uint8_t> plane_bad((size_t) n_as * n * k);
    std::vector<float>   rm_bad((size_t) n_as * n, 0.0f);
    map_expert_planes(src.data(), n, k, n_as, 0, plane_bad.data(), rm_bad.data(), nullptr);
    EXPECT_NE(plane_bad, plane);
    // h1409: tpc == nullptr (the default 1× plane build) writes only the MME
    // image and row_mult; the MME image is identical to the TPC-built one.
    std::vector<uint8_t> plane_no_tpc((size_t) n_as * n * k, 0xA5);
    std::vector<float>   rm_no_tpc((size_t) n_as * n, 0.0f);
    const uint32_t       remapped_no_tpc =
        map_expert_planes(src.data(), n, k, n_as, stride, plane_no_tpc.data(), rm_no_tpc.data(), nullptr);
    EXPECT_EQ(remapped_no_tpc, remapped);
    EXPECT_EQ(plane_no_tpc, plane);
    EXPECT_EQ(rm_no_tpc, rm);
}

// ---------------------------------------------------------------------------
// Contract predicate (Item 0)
// ---------------------------------------------------------------------------
TEST(GaudiFp8, ContractScaleForms) {
    const uint32_t n = 17408, k = 5120, nt = 4;  // 27B FFN shape, fits

    {
        f8_node g(n, k, nt, 1, 0);  // scalar weight scale, no input scale
        EXPECT_EQ(mul_mat_refusal(g.dst), nullptr);
    }
    {
        f8_node g(n, k, nt, 2, 0);  // [N] weight scale
        EXPECT_EQ(mul_mat_refusal(g.dst), nullptr);
    }
    {
        f8_node g(n, k, nt, 2, 1);  // [N] weight scale + scalar input scale
        EXPECT_EQ(mul_mat_refusal(g.dst), nullptr);
    }
    {
        f8_node g(n, k, nt, 3, 0);  // wrong-N scale
        EXPECT_NE(mul_mat_refusal(g.dst), nullptr);
        EXPECT_STREQ(mul_mat_refusal(g.dst), "weight scale is not scalar or [N]");
    }
    {
        f8_node g(n, k, nt, 0, 0);  // missing scale
        EXPECT_NE(mul_mat_refusal(g.dst), nullptr);
        EXPECT_STREQ(mul_mat_refusal(g.dst), "missing weight scale");
    }
    {
        f8_node g(n, k, nt, 4, 0);  // permuted/offset scale view (non-contiguous)
        EXPECT_NE(mul_mat_refusal(g.dst), nullptr);
        EXPECT_STREQ(mul_mat_refusal(g.dst), "weight scale is not dense F32");
    }
    {
        f8_node g(n, k, nt, 1, 2);  // input scale vector, not scalar
        EXPECT_NE(mul_mat_refusal(g.dst), nullptr);
        EXPECT_STREQ(mul_mat_refusal(g.dst), "input scale is not a dense F32 scalar");
    }
}

TEST(GaudiFp8, ContractWeightAndActivationForms) {
    const uint32_t n = 1024, k = 5120, nt = 8;
    {
        f8_node g(n, k, nt, 1, 0);
        EXPECT_EQ(mul_mat_refusal(g.dst), nullptr);
    }
    // bf16 / f16 weights are NOT the F8 path (flagless regression guard)
    {
        ggml_init_params ip = {
            ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true,
        };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor *  w   = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, k, n);
        ggml_tensor *  x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, nt);
        ggml_tensor *  dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, nt);
        ggml_tensor *  sa  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        dst->op = GGML_OP_MUL_MAT; dst->src[0] = w; dst->src[1] = x; dst->src[2] = sa;
        EXPECT_STREQ(mul_mat_refusal(dst), "weight is not F8_E4M3");
        w->type = GGML_TYPE_F16;
        EXPECT_STREQ(mul_mat_refusal(dst), "weight is not F8_E4M3");
        // BF16 activations are refused for the F8 weight
        w->type = GGML_TYPE_F8_E4M3;
        x->type = GGML_TYPE_BF16;
        EXPECT_NE(mul_mat_refusal(dst), nullptr);
        ggml_free(ctx);
    }
    // view (sliced) weight, 3-D weight, non-f32 dst, non-contiguous x refused
    {
        ggml_init_params ip = {
            ggml_tensor_overhead() * 24 + ggml_graph_overhead(), nullptr, true,
        };
        ggml_context * ctx  = ggml_init(ip);
        ggml_tensor *  base = ggml_new_tensor_2d(ctx, GGML_TYPE_F8_E4M3, k, n + 4);
        ggml_tensor *  w    = ggml_view_2d(ctx, base, k, n, base->nb[1], 0);
        ggml_tensor *  x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, nt);
        ggml_tensor *  dst  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, nt);
        ggml_tensor *  sa   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        dst->op = GGML_OP_MUL_MAT; dst->src[0] = w; dst->src[1] = x; dst->src[2] = sa;
        EXPECT_STREQ(mul_mat_refusal(dst), "weight is not a dense 2-D tensor");
        // dense control on the same context: [K, n+4] base, matching dst/scale
        ggml_tensor * dst2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n + 4, nt);
        ggml_tensor * sa2  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n + 4);
        dst2->op = GGML_OP_MUL_MAT; dst2->src[0] = base; dst2->src[1] = x; dst2->src[2] = sa2;
        EXPECT_EQ(mul_mat_refusal(dst2), nullptr) << "dense 2-D weight is the control";
        dst2->type = GGML_TYPE_F16;
        EXPECT_STREQ(mul_mat_refusal(dst2), "dst is not dense F32");
        ggml_free(ctx);
    }
}

TEST(GaudiFp8, ContractShapeMirrorsFitsOneActivation) {
    // Search a small grid for both answers from the generator itself and
    // require the contract predicate to agree on every point (the predicate
    // must not hard-code a shape guess).
    const uint32_t ks[] = { 256, 1024 };
    const uint32_t ns[] = { 64, 17408, 65536, 131072, 262144 };
    const uint32_t ms[] = { 1, 512, 65536, 131072 };
    size_t true_count = 0, false_count = 0;
    for (uint32_t k : ks) {
        for (uint32_t n : ns) {
            for (uint32_t m : ms) {
                const bool fits = ggml::gaudi::mme::fits_one_activation(
                    ggml::gaudi::mme::desc_shape{ m, n, k },
                    ggml::gaudi::mme::desc_dtype::fp8_143_c_bf16, /*w_transposed=*/true);
                // keep the metadata node small: use the same (m, n, k)
                f8_node g(n, k, m, 1, 0);
                const bool ok = mul_mat_refusal(g.dst) == nullptr;
                EXPECT_EQ(ok, fits) << "m=" << m << " n=" << n << " k=" << k;
                if (fits) {
                    ++true_count;
                } else {
                    ++false_count;
                }
                if (false_count >= 2 && true_count >= 2) {
                    return;  // both arms exercised; keep the gate quick
                }
            }
        }
    }
    EXPECT_GT(true_count, 0u);
    EXPECT_GT(false_count, 0u) << "no generator refusal found in the probed grid";
}

// ---------------------------------------------------------------------------
// NATIVE_FP8 feature reporting: advertised by default since h1411; only the
// literal GGML_GAUDI_FP8=0 hides it.
// ---------------------------------------------------------------------------
TEST(GaudiFp8, 27BShapesFitOneActivation) {
    // The 7 production 27B shapes (the h1402 rate-table set) at n_tok = 1 and
    // 512: the generator must answer one activation for the fp8_143_c_bf16
    // `abt` plan and the contract predicate must admit all of them.
    struct shape { uint32_t n, k; };
    const shape shapes[7] = {
        { 1024, 5120 }, { 5120, 6144 }, { 5120, 17408 }, { 6144, 5120 },
        { 10240, 5120 }, { 12288, 5120 }, { 17408, 5120 },
    };
    for (const shape & sh : shapes) {
        for (uint32_t m : { 1u, 512u }) {
            EXPECT_TRUE(ggml::gaudi::mme::fits_one_activation(
                        ggml::gaudi::mme::desc_shape{ m, sh.n, sh.k },
                        ggml::gaudi::mme::desc_dtype::fp8_143_c_bf16, /*w_transposed=*/true))
                << "n=" << sh.n << " k=" << sh.k << " m=" << m;
            f8_node g(sh.n, sh.k, m, 1, 0);
            EXPECT_EQ(mul_mat_refusal(g.dst), nullptr)
                << "n=" << sh.n << " k=" << sh.k << " m=" << m;
        }
    }
}

TEST(GaudiFp8, NativeFp8FeatureFollowsKnob) {
    ggml_backend_reg_t reg = ggml_backend_gaudi_reg();
    ASSERT_NE(reg, nullptr);
    auto get_features = (ggml_backend_get_features_t) ggml_backend_reg_get_proc_address(
        reg, "ggml_backend_get_features");
    ASSERT_NE(get_features, nullptr) << "the backend must expose ggml_backend_get_features";

    auto has_native_fp8 = [&]() {
        const ggml_backend_feature * f = get_features(reg);
        if (f == nullptr) {
            return false;
        }
        for (; f->name != nullptr; ++f) {
            if (strcmp(f->name, "NATIVE_FP8") == 0 && strcmp(f->value, "1") == 0) {
                return true;
            }
        }
        return false;
    };

    env_writer::unsetenv("GGML_GAUDI_FP8");
    EXPECT_TRUE(has_native_fp8()) << "the default-ON knob advertises NATIVE_FP8";
    env_writer::setenv("GGML_GAUDI_FP8", "", 1);
    EXPECT_TRUE(has_native_fp8());
    env_writer::setenv("GGML_GAUDI_FP8", "0", 1);
    EXPECT_FALSE(has_native_fp8()) << "the literal 0 opt-out hides the feature";
    env_writer::setenv("GGML_GAUDI_FP8", "1", 1);
    EXPECT_TRUE(has_native_fp8());
    env_writer::setenv("GGML_GAUDI_FP8", "bogus", 1);
    EXPECT_TRUE(has_native_fp8()) << "an invalid knob value stays ON (with one warning)";
    env_writer::unsetenv("GGML_GAUDI_FP8");
}

// ---------------------------------------------------------------------------
// Claim seam refusals: every guard returns false with zero side effects
// ---------------------------------------------------------------------------
TEST(GaudiFp8, ClaimRefusesCleanlyBeforeSideEffects) {
    auto run = [](f8_node & g, bool knob_on, ggml_backend_buffer * wbuf, ggml_backend_buffer * wdata_buf,
                  int sa_form = 1) {
        env_writer::setenv("GGML_GAUDI_FP8", knob_on ? "1" : "0", 1);
        (void) sa_form;
        g.w->buffer = wbuf;
        if (wbuf != nullptr) {
            g.w->data = (void *) (uintptr_t) 0x1000;
        } else {
            g.w->data = nullptr;
        }
        recording_launcher l;
        const bool r = mme_mul_mat_fp8_claim(
            l, g.w, g.dst, (uint32_t) g.w->ne[1], (uint32_t) g.w->ne[0], (uint32_t) g.x->ne[1]);
        EXPECT_FALSE(r);
        EXPECT_TRUE(l.quiet()) << "a refused claim must leave every launcher counter at zero";
        (void) wdata_buf;
    };

    const uint32_t n = 1024, k = 5120, nt = 8;

    // knob off
    {
        f8_node g(n, k, nt, 1, 0);
        run(g, false, dev_buffer(), nullptr);
    }
    // valid contract, but the weight has no device buffer / plane
    {
        f8_node g(n, k, nt, 1, 0);
        run(g, true, nullptr, nullptr);
        run(g, true, host_buffer(), nullptr);
        run(g, true, dev_buffer(), nullptr);  // device placed, no plane built
    }
    // bad contract forms under the knob
    {
        f8_node g(n, k, nt, 0, 0);
        run(g, true, dev_buffer(), nullptr);
    }
    {
        f8_node g(n, k, nt, 3, 0);
        run(g, true, dev_buffer(), nullptr);
    }
    {
        f8_node g(n, k, nt, 4, 0);
        run(g, true, dev_buffer(), nullptr);
    }
    {
        f8_node g(n, k, nt, 1, 2);
        run(g, true, dev_buffer(), nullptr);
    }
    // bf16 weight under the knob: the claim ignores it (other paths own it)
    {
        env_writer::setenv("GGML_GAUDI_FP8", "1", 1);
        ggml_init_params ip = {
            ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true,
        };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor *  w   = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, k, n);
        ggml_tensor *  x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, nt);
        ggml_tensor *  dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, nt);
        dst->op = GGML_OP_MUL_MAT; dst->src[0] = w; dst->src[1] = x;
        w->buffer = dev_buffer(); w->data = (void *) (uintptr_t) 0x1000;
        recording_launcher l;
        EXPECT_FALSE(mme_mul_mat_fp8_claim(l, w, dst, n, k, nt));
        EXPECT_TRUE(l.quiet());
        ggml_free(ctx);
    }
    env_writer::unsetenv("GGML_GAUDI_FP8");
}

// A placed weight with a cached plane passes the plane accessor's stale check
// (metadata layout pinned without any device).
TEST(GaudiFp8, PlaneCacheStaleCheck) {
    ggml_init_params ip = {
        ggml_tensor_overhead() * 8, nullptr, true,
    };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor *  w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F8_E4M3, 512, 64);
    gaudi_tensor_extra ex{};
    ex.has_fp8plane          = true;
    ex.fp8plane.src          = (uint64_t) 0xDEADBEEF;
    ex.fp8plane.allocs       = { { 11, (uint64_t) 0x2000, 0, true, nullptr },
                                 { 11, (uint64_t) 0x4000, 0, true, nullptr },
                                 { 11, (uint64_t) 0x6000, 0, true, nullptr } };
    ex.fp8_remapped_rows     = 7;
    w->data                  = (void *) (uintptr_t) 0xDEADBEEF;
    w->extra                 = &ex;
    ggml::gaudi::fp8::plane_view pv;
    ASSERT_TRUE(fp8_plane_cached(w, &pv));
    EXPECT_EQ(pv.n, 64u);
    EXPECT_EQ(pv.k, 512u);
    EXPECT_EQ(pv.plane_va, (uint64_t) 0x2000);
    EXPECT_EQ(pv.row_mult_va, (uint64_t) 0x4000);
    EXPECT_EQ(pv.tpc_plane_va, (uint64_t) 0x6000);
    EXPECT_EQ(pv.tpc_bytes, (size_t) 256 * 512);
    EXPECT_EQ(pv.remapped_rows, 7u);
    EXPECT_EQ(pv.bytes, (size_t) 512 * 64);
    // h1409: the default plane entry has two allocations (MME image,
    // row_mult); tpc_plane_va stays 0 and the claim keeps the MME path at
    // n_tok == 1.
    ex.fp8plane.allocs      = { { 11, (uint64_t) 0x2000, 0, true, nullptr },
                                { 11, (uint64_t) 0x4000, 0, true, nullptr } };
    ASSERT_TRUE(fp8_plane_cached(w, &pv));
    EXPECT_EQ(pv.plane_va, (uint64_t) 0x2000);
    EXPECT_EQ(pv.row_mult_va, (uint64_t) 0x4000);
    EXPECT_EQ(pv.tpc_plane_va, (uint64_t) 0);
    EXPECT_EQ(pv.tpc_bytes, (size_t) 0);
    // a rewritten tensor (new data VA) invalidates the entry
    w->data = (void *) (uintptr_t) 0xCAFEF00D;
    EXPECT_FALSE(fp8_plane_cached(w, &pv));
    w->extra = nullptr;
    ggml_free(ctx);
}

// h1404: the TPC decode GEMV weight plane maps the rule-A image [n][k] into
// the N-fastest 4-way row-interleaved {NP, K} image the mac.f8_143 lane map
// needs: output row r -> byte kn*np + (r/256)*256 + 4*((r%256)%64) + (r%256)/64,
// with rows n..NP-1 zero pad.
TEST(GaudiFp8, TpcPlaneMapping) {
    using namespace ggml::gaudi::fp8;
    struct geom { uint32_t n, k; };
    const geom gs[] = { { 256, 37 }, { 300, 5 }, { 512, 16 }, { 1, 9 }, { 130, 65 } };
    for (const geom & g : gs) {
        const uint32_t np = tpc_padded_rows(g.n);
        EXPECT_EQ(np % 256, 0u);
        EXPECT_EQ(tpc_plane_bytes(g.n, g.k), (size_t) np * g.k);
        std::vector<uint8_t> src((size_t) g.n * g.k);
        for (uint32_t r = 0; r < g.n; ++r) {
            for (uint32_t kk = 0; kk < g.k; ++kk) {
                src[(size_t) r * g.k + kk] = (uint8_t) ((r * 131u + kk * 7u + 3u) & 0xFFu);
            }
        }
        std::vector<uint8_t> dst((size_t) np * g.k, 0xA5);
        map_tpc_plane(src.data(), g.n, g.k, dst.data());
        uint64_t bad = 0;
        for (uint32_t kk = 0; kk < g.k; ++kk) {
            for (uint32_t r = 0; r < np; ++r) {
                uint8_t want = 0;
                if (r < g.n) {
                    const uint32_t loc = r % 256u;
                    const uint32_t pos = (r / 256u) * 256u + tpc_row_position(loc);
                    // read the source row r at column kk
                    want = src[(size_t) r * g.k + kk];
                    const uint8_t got = dst[(size_t) kk * np + pos];
                    if (got != want) {
                        ++bad;
                    }
                } else {
                    // pad rows: every position of the block is zero
                    const uint32_t loc = r % 256u;
                    const uint32_t pos = (r / 256u) * 256u + tpc_row_position(loc);
                    if (dst[(size_t) kk * np + pos] != 0) {
                        ++bad;
                    }
                }
            }
        }
        EXPECT_EQ(bad, 0u) << "n=" << g.n << " k=" << g.k;
        // and the inverse: each (kk, plane position) holds its one source byte
        for (uint32_t kk = 0; kk < g.k; ++kk) {
            for (uint32_t r = 0; r < g.n; ++r) {
                const uint32_t loc = r % 256u;
                const uint32_t pos = (r / 256u) * 256u + tpc_row_position(loc);
                EXPECT_EQ(dst[(size_t) kk * np + pos], src[(size_t) r * g.k + kk]);
            }
        }
    }
}

// h1452: route C's pass boundary under GGML_GAUDI_MOE_SLOT_MERGE. OFF (`=0`,
// the same-binary old arm) is today's path: flush_pass before, the up-front
// ensure_batch_arena() reservation, three launches, flush_pass after. ON (the
// default since the h1452 merge-tail lane) skips both flushes, reserves the
// arena lazily, and exempts the graph from the decode op-count cut. Driven
// through the production dispatch entry (ggml_gaudi_compute_forward) on the
// recording launcher, the same harness the FP8 claim tests use.
TEST(GaudiFp8, H1452SlotMergeFlushAndReserve) {
    const char * names[] = { "GGML_GAUDI_MOE_SLOT_TPC", "GGML_GAUDI_MOE_SLOT_MERGE",
                             "GGML_GAUDI_MOE_SLOT_WIDE", "GGML_GAUDI_BATCH_CUT_TAIL_MERGE",
                             "GGML_GAUDI_MUL_MAT_ID", "GGML_GAUDI_FP8" };
    std::string  saved[6];
    bool         had[6] = {};
    for (int i = 0; i < 6; ++i) {
        if (const char * v = std::getenv(names[i])) {
            had[i]   = true;
            saved[i] = v;
        }
    }
    auto restore_env = [&] {
        for (int i = 0; i < 6; ++i) {
            if (had[i]) {
                env_writer::setenv(names[i], saved[i].c_str(), 1);
            } else {
                env_writer::unsetenv(names[i]);
            }
        }
    };
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_TPC", "1", 1);
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_WIDE", "0", 1);  // pin the base kernel for this test
    env_writer::setenv("GGML_GAUDI_MUL_MAT_ID", "1", 1);
    env_writer::setenv("GGML_GAUDI_FP8", "1", 1);

    const uint64_t op_bytes = 24ull * 0x2000ull + 8ull * 0x2000ull + (64ull << 10);
    auto           run      = [&](recording_launcher & l, slot_node & node, bool merge) {
        env_writer::setenv("GGML_GAUDI_MOE_SLOT_MERGE", merge ? "1" : "0", 1);
        env_writer::setenv("GGML_GAUDI_BATCH_CUT_TAIL_MERGE", merge ? "1" : "0", 1);
        ggml::gaudi::gaudi_arena         arena;
        ggml::gaudi::gaudi_dispatch_state state;
        state.arena = &arena;
        l.events.clear();
        l.kernels.clear();
        l.exempt_calls = 0;
        return ggml_gaudi_compute_forward(l, node.dst, state);
    };

    // OFF: today's path, byte-for-byte: flush, ensure, three launches, flush;
    // the merged-MoE graph exemption is never set.
    {
        slot_node          node;
        recording_launcher l;
        l.arena_op_bytes = op_bytes;
        EXPECT_TRUE(run(l, node, /*merge=*/false));
        EXPECT_EQ(l.launch_calls, 3);
        EXPECT_EQ(l.flush_calls, 2);
        EXPECT_EQ(l.ensure_calls, 1);
        EXPECT_EQ(l.lazy_calls, 0);
        EXPECT_EQ(l.exempt_calls, 0) << "no exemption with the merge off";
        const std::vector<std::string> want = { "flush", "ensure", "launch", "launch", "launch", "flush" };
        EXPECT_EQ(l.events, want);
        const std::vector<std::string> kernels = { "ggml_fp8_amax_f32", "ggml_fp8_quant_dyn_f32",
                                                   "ggml_moe_f8_slot_gemv_kc" };
        EXPECT_EQ(l.kernels, kernels);
    }
    // ON: no flush before or after; the lazy reservation replaces the up-front
    // one and the merged-MoE graph is exempted from the op-count cut.
    {
        slot_node          node;
        recording_launcher l;
        l.arena_op_bytes = op_bytes;
        EXPECT_TRUE(run(l, node, /*merge=*/true));
        EXPECT_EQ(l.launch_calls, 3);
        EXPECT_EQ(l.flush_calls, 0);
        EXPECT_EQ(l.ensure_calls, 0);
        EXPECT_EQ(l.lazy_calls, 1);
        EXPECT_EQ(l.exempt_calls, 1) << "the merged dispatch exempts its graph";
        const std::vector<std::string> want = { "lazy", "launch", "launch", "launch" };
        EXPECT_EQ(l.events, want);
    }
    // A refused lazy reservation fails the op before any launch.
    {
        slot_node          node;
        recording_launcher l;
        l.arena_op_bytes = op_bytes;
        l.lazy_rc        = -1;
        EXPECT_FALSE(run(l, node, /*merge=*/true));
        EXPECT_EQ(l.launch_calls, 0);
        EXPECT_EQ(l.lazy_calls, 1);
        EXPECT_EQ(l.flush_calls, 0);
    }

    restore_env();
}

// h1456 flagless flip: GGML_GAUDI_MOE_SLOT_WIDE is default ON (not_zero form);
// driven through the production dispatch on the recording launcher (stub, no
// card). Flagless (knob unset) and explicit "1" launch the wide body for a
// qualifying shape (K >= 1024 and N >= 4) with index space n_used * ceil(N/4);
// exactly "0" launches the base body for every shape; the down shape (K = 512)
// stays on the base body even with the knob on.
TEST(GaudiFp8, H1456SlotWideSelectionByShape) {
    const char * names[] = { "GGML_GAUDI_MOE_SLOT_TPC", "GGML_GAUDI_MOE_SLOT_MERGE",
                             "GGML_GAUDI_BATCH_CUT_TAIL_MERGE", "GGML_GAUDI_MUL_MAT_ID", "GGML_GAUDI_FP8",
                             "GGML_GAUDI_MOE_SLOT_WIDE" };
    std::string  saved[6];
    bool         had[6] = {};
    for (int i = 0; i < 6; ++i) {
        if (const char * v = std::getenv(names[i])) {
            had[i]   = true;
            saved[i] = v;
        }
    }
    auto restore_env = [&] {
        for (int i = 0; i < 6; ++i) {
            if (had[i]) {
                env_writer::setenv(names[i], saved[i].c_str(), 1);
            } else {
                env_writer::unsetenv(names[i]);
            }
        }
    };
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_TPC", "1", 1);
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_MERGE", "0", 1);
    env_writer::setenv("GGML_GAUDI_BATCH_CUT_TAIL_MERGE", "0", 1);
    env_writer::setenv("GGML_GAUDI_MUL_MAT_ID", "1", 1);
    env_writer::setenv("GGML_GAUDI_FP8", "1", 1);

    const uint64_t op_bytes = 24ull * 0x2000ull + 8ull * 0x2000ull + (64ull << 10);
    auto           run      = [&](recording_launcher & l, slot_node & node, bool wide_knob) {
        if (wide_knob) {
            env_writer::unsetenv("GGML_GAUDI_MOE_SLOT_WIDE");  // flagless default is ON
        } else {
            env_writer::setenv("GGML_GAUDI_MOE_SLOT_WIDE", "0", 1);  // exactly "0" is OFF
        }
        ggml::gaudi::gaudi_arena         arena;
        ggml::gaudi::gaudi_dispatch_state state;
        state.arena = &arena;
        l.events.clear();
        l.kernels.clear();
        l.index_space0.clear();
        l.index_space1.clear();
        l.parts_hint.clear();
        l.launch_calls  = 0;
        l.flush_calls   = 0;
        l.ensure_calls  = 0;
        l.lazy_calls    = 0;
        l.exempt_calls  = 0;
        return ggml_gaudi_compute_forward(l, node.dst, state);
    };

    struct shape_case {
        int64_t k;
        int64_t n;
        int64_t b_rows;
        const char * tag;
    };
    const shape_case cases[] = {
        { 2048, 512, 1, "gate/up" },     // wide when opted in
        { 512, 2048, 8, "down" },        // base even when opted in
        { 1024, 512, 1, "K=1024 edge" }, // wide when opted in (K >= 1024)
        { 768, 512, 1, "K=768 edge" },   // base (K < 1024)
    };
    const int64_t n_used = 8;
    for (const shape_case & c : cases) {
        for (bool knob : { false, true }) {
            const bool expect_wide = knob && c.k >= 1024 && c.n >= 4;
            slot_node  node(c.k, c.n, c.b_rows);
            recording_launcher l;
            l.arena_op_bytes = op_bytes;
            EXPECT_TRUE(run(l, node, knob)) << c.tag << " knob=" << knob;
            ASSERT_EQ(l.kernels.size(), 3u) << c.tag << " knob=" << knob;
            const bool per_col = c.b_rows > 1;
            EXPECT_EQ(l.kernels[0], per_col ? "ggml_fp8_amax_cols_f32" : "ggml_fp8_amax_f32")
                << c.tag << " knob=" << knob;
            EXPECT_EQ(l.kernels[1], per_col ? "ggml_fp8_quant_dyn_cols_f32" : "ggml_fp8_quant_dyn_f32")
                << c.tag << " knob=" << knob;
            EXPECT_EQ(l.kernels[2], expect_wide ? "ggml_moe_f8_slot_gemv_kc_wide" : "ggml_moe_f8_slot_gemv_kc")
                << c.tag << " knob=" << knob;
            const uint32_t expect_items =
                (uint32_t) n_used * (uint32_t) (expect_wide ? (c.n + 3) / 4 : c.n);
            EXPECT_EQ(l.index_space0[2], expect_items) << c.tag << " knob=" << knob;
            EXPECT_EQ(l.index_space1[2], 1u) << c.tag << " knob=" << knob;
            EXPECT_EQ(l.parts_hint[2], 24u) << c.tag << " knob=" << knob;
        }
    }
    restore_env();
}

// h1452: the op-count cut's tail-merge lookahead classifier, driven with the
// F8-shaped sequence: two plain single-launch nodes then a >= 48 MiB seam-claim
// MUL_MAT (which flushes the pass before its own launches). The two nodes yield
// a certain count of 2 from the first plain node (skip the cut), and a longer
// burst yields more than 2 (keep the cut). Disables the in-pass claim readiness
// or arming a hold makes the count uncertain.
namespace {
struct plain_node {
    ggml_context * ctx = nullptr;
    ggml_tensor *  t   = nullptr;
    plain_node(ggml_op op, int64_t n = 8) {
        ggml_init_params ip = { ggml_tensor_overhead() * 24 + ggml_graph_overhead(), nullptr, true };
        ctx                 = ggml_init(ip);
        t                   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        t->op               = op;
        t->flags |= GGML_TENSOR_FLAG_COMPUTE;
        t->data = (void *) (uintptr_t) 0x600000;
    }
    ~plain_node() {
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
    plain_node(const plain_node &)            = delete;
    plain_node & operator=(const plain_node &) = delete;
};

struct seam_node {
    ggml_context * ctx = nullptr;
    ggml_tensor *  w   = nullptr;
    ggml_tensor *  x   = nullptr;
    ggml_tensor *  dst = nullptr;
    seam_node(uint32_t n = 12288, uint32_t k = 2048) {
        ggml_init_params ip = { ggml_tensor_overhead() * 24 + ggml_graph_overhead(), nullptr, true };
        ctx                 = ggml_init(ip);
        w                   = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, (int64_t) k, (int64_t) n);
        x                   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) k, 1);
        dst                 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) n, 1);
        w->data             = (void *) (uintptr_t) 0x100000;
        x->data             = (void *) (uintptr_t) 0x200000;
        dst->data           = (void *) (uintptr_t) 0x300000;
        w->buffer           = dev_buffer();
        dst->op             = GGML_OP_MUL_MAT;
        dst->flags |= GGML_TENSOR_FLAG_COMPUTE;
        dst->src[0] = w;
        dst->src[1] = x;
    }
    ~seam_node() {
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
    seam_node(const seam_node &)            = delete;
    seam_node & operator=(const seam_node &) = delete;
};
}  // namespace

TEST(GaudiFp8, H1452CutTailLookaheadF8Shape) {
    const char * names[] = { "GGML_GAUDI_MME_MUL_MAT", "GGML_GAUDI_MME_IN_PASS", "GGML_GAUDI_MME_DT",
                             "GGML_GAUDI_Q4_KXN", "GGML_GAUDI_FP8" };
    std::string  saved[5];
    bool         had[5] = {};
    for (int i = 0; i < 5; ++i) {
        if (const char * v = std::getenv(names[i])) {
            had[i]   = true;
            saved[i] = v;
        }
    }
    auto restore_env = [&] {
        for (int i = 0; i < 5; ++i) {
            if (had[i]) {
                env_writer::setenv(names[i], saved[i].c_str(), 1);
            } else {
                env_writer::unsetenv(names[i]);
            }
        }
    };
    env_writer::setenv("GGML_GAUDI_MME_MUL_MAT", "1", 1);
    env_writer::setenv("GGML_GAUDI_MME_IN_PASS", "1", 1);
    env_writer::unsetenv("GGML_GAUDI_MME_DT");
    env_writer::unsetenv("GGML_GAUDI_Q4_KXN");
    env_writer::unsetenv("GGML_GAUDI_FP8");

    plain_node a0(GGML_OP_ADD), a1(GGML_OP_ADD), a2(GGML_OP_ADD), a3(GGML_OP_GET_ROWS);
    seam_node  seam(12288, 2048);

    ggml::gaudi::burst_lookahead_env env;
    env.holds_armed       = false;
    env.real_device       = true;
    env.fd_ok             = true;
    env.mme_in_pass_ready = true;
    env.moe_batch_active  = false;

    EXPECT_EQ(ggml::gaudi::gaudi_burst_node_kind(a0.t, env), ggml::gaudi::burst_node_kind::plain_one);
    EXPECT_EQ(ggml::gaudi::gaudi_burst_node_kind(seam.dst, env), ggml::gaudi::burst_node_kind::boundary);

    const ggml_tensor * f8[] = { a0.t, a1.t, seam.dst };
    auto                r    = ggml::gaudi::gaudi_cut_tail_lookahead(f8, 3, 0, env);
    EXPECT_EQ(r.launches_left, 2u) << "two plain launches then a seam-claim node yields 2";
    EXPECT_TRUE(r.certain);
    EXPECT_TRUE(ggml::gaudi::cut_tail_merge_skip(true, false, r.launches_left, r.certain)) << "<= 2 -> skip the cut";
    r = ggml::gaudi::gaudi_cut_tail_lookahead(f8, 3, 1, env);
    EXPECT_EQ(r.launches_left, 1u);
    EXPECT_TRUE(r.certain);

    const ggml_tensor * longer[] = { a0.t, a1.t, a2.t, a3.t, seam.dst };
    r = ggml::gaudi::gaudi_cut_tail_lookahead(longer, 5, 0, env);
    EXPECT_EQ(r.launches_left, 4u) << "a longer burst yields more";
    EXPECT_TRUE(r.certain);
    EXPECT_FALSE(ggml::gaudi::cut_tail_merge_skip(true, false, r.launches_left, r.certain)) << "> 2 -> keep the cut";

    env.mme_in_pass_ready = false;
    r = ggml::gaudi::gaudi_cut_tail_lookahead(f8, 3, 0, env);
    EXPECT_FALSE(r.certain) << "without the in-pass claim the seam node is not a boundary";
    env.mme_in_pass_ready = true;
    env.holds_armed       = true;
    r = ggml::gaudi::gaudi_cut_tail_lookahead(f8, 3, 0, env);
    EXPECT_FALSE(r.certain) << "an armed hold makes the lookahead uncertain";

    restore_env();
}
