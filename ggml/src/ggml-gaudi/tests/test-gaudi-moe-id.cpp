/*
 * h1406: host-side gate for MoE MUL_MAT_ID / ADD_ID (card-free).
 *
 *   - contract pins for ggml_mul_mat_id_ext / ggml_add_id (shapes, source
 *     slots, scale accessors, ids offset/strides, m_v strided expert weights,
 *     the non-contiguous scale_view form);
 *   - the grouping helper (gaudi-moe-id.h) against a direct implementation of
 *     the ggml contract: id -1 zeroes, broadcast b (b_row = slot % b_rows),
 *     repeated ids, view offset + strides, m_v padding, per-expert /
 *     per-channel-expert / scalar scales, scale_b (CPU ignores src[4]);
 *   - planted faults detected (ignore -1, wrong b_row, wrong expert, wrong
 *     scale index, ignored view offset, scale_b applied, out-of-range id);
 *   - the supports_op predicates for MUL_MAT_ID (F32/F16/BF16 and the required
 *     F8_E4M3 scale-carrying forms, including the GGML_GAUDI_FP8 interaction)
 *     and ADD_ID;
 *   - the default-ON GGML_GAUDI_MUL_MAT_ID knob (tri-state, parsed once;
 *     unset/empty/"1" ON, exactly "0" OFF, otherwise ON + one warning)
 *   - the 3-D FP8 expert-weight plane contract (per-expert rule A + row_mult
 *     + TPC geometry, with a sentinel-padded m_v view).
 *
 * Links the backend (ggml) like test-gaudi-fp8; every tensor is metadata-only
 * (no device, no allocation).
 */

#include "gaudi-moe-id.h"
#include "gaudi-fp8.h"
#include "gaudi-moe-slot-quant.h"
#include "gaudi-ops.h"
#include "knob_env.h"

#include "ggml.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

namespace {

using namespace ggml::gaudi::moe;
using ggml::gaudi::backend_knobs;
using ggml::gaudi::fp8::map_rule_a;
using ggml::gaudi::fp8::map_weight_rows;

admit_env fp8_on() {
    admit_env e;
    e.fp8_enabled = true;
    return e;
}

struct raw_env : ggml::gaudi::env_snapshot {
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

struct ctx_guard {
    ggml_context * ctx = nullptr;
    explicit ctx_guard(size_t ntensors = 256) {
        ggml_init_params ip = {
            ggml_tensor_overhead() * ntensors + ggml_graph_overhead(), nullptr, true,
        };
        ctx = ggml_init(ip);
    }
    ~ctx_guard() {
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
    ctx_guard(const ctx_guard &)            = delete;
    ctx_guard & operator=(const ctx_guard &) = delete;
};

// ---------------------------------------------------------------------------
// Contract pins
// ---------------------------------------------------------------------------
TEST(GaudiMoeId, ContractMulMatIdExtMetadataAndAccessors) {
    ctx_guard      g(64);
    ggml_context * ctx = g.ctx;
    const int64_t  K = 32, N = 4, n_as = 3, n_used = 2, n_tok = 3;

    ggml_tensor * as  = ggml_new_tensor_3d(ctx, GGML_TYPE_F8_E4M3, K, N, n_as);
    ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);  // broadcast
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * sa  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_as);
    ggml_tensor * sb  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

    ggml_tensor * out = ggml_mul_mat_id_ext(ctx, as, b, ids, sa, sb);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->op, GGML_OP_MUL_MAT_ID);
    EXPECT_EQ(out->type, GGML_TYPE_F32);
    EXPECT_EQ(out->ne[0], N);
    EXPECT_EQ(out->ne[1], n_used);
    EXPECT_EQ(out->ne[2], n_tok);
    EXPECT_EQ(out->ne[3], 1);
    EXPECT_EQ(out->src[0], as);
    EXPECT_EQ(out->src[1], b);
    EXPECT_EQ(out->src[2], ids);
    EXPECT_EQ(out->src[3], sa);
    EXPECT_EQ(out->src[4], sb);
    EXPECT_EQ(ggml_get_src_scale(out, 0), sa);
    EXPECT_EQ(ggml_get_src_scale(out, 1), sb);
    EXPECT_TRUE(ggml_needs_scale(as->type));
    EXPECT_EQ(ggml_type_size(as->type), (size_t) 1);
    EXPECT_TRUE(ggml_is_contiguous(out));

    // ggml_mul_mat_id (no scales) is ggml_mul_mat_id_ext with null src[3]/[4].
    ggml_tensor * as32 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, N, n_as);
    ggml_tensor * out32 = ggml_mul_mat_id(ctx, as32, b, ids);
    ASSERT_NE(out32, nullptr);
    EXPECT_EQ(out32->op, GGML_OP_MUL_MAT_ID);
    EXPECT_EQ(out32->ne[0], N);
    EXPECT_EQ(out32->ne[1], n_used);
    EXPECT_EQ(out32->ne[2], n_tok);
    EXPECT_EQ(out32->src[3], nullptr);
    EXPECT_EQ(out32->src[4], nullptr);
    EXPECT_EQ(ggml_get_src_scale(out32, 0), nullptr);
    EXPECT_EQ(ggml_get_src_scale(out32, 1), nullptr);

    // Every scale form ggml_mul_mat_id_ext documents for scale_as / scale_b.
    ggml_tensor * sa_scalar     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_tensor * sa_per_expert = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_as);
    ggml_tensor * sa_per_ch     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, n_as);
    ggml_tensor * sb_scalar     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_tensor * sb_per_expert = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_as);
    for (ggml_tensor * sa_form : { sa_scalar, sa_per_expert, sa_per_ch }) {
        for (ggml_tensor * sb_form : { (ggml_tensor *) nullptr, sb_scalar, sb_per_expert }) {
            ggml_tensor * o = ggml_mul_mat_id_ext(ctx, as, b, ids, sa_form, sb_form);
            ASSERT_NE(o, nullptr);
            EXPECT_EQ(ggml_get_src_scale(o, 0), sa_form);
            EXPECT_EQ(ggml_get_src_scale(o, 1), sb_form);
        }
    }
}

TEST(GaudiMoeId, ContractAddIdMetadata) {
    ctx_guard      g(32);
    ggml_context * ctx = g.ctx;
    const int64_t  n_embd = 128, n_experts = 16, n_used = 8, n_tok = 10;
    ggml_tensor *  a    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_used, n_tok);
    ggml_tensor *  b    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_experts);
    ggml_tensor *  idsb = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_experts, n_tok);
    ggml_tensor *  ids  = ggml_view_2d(ctx, idsb, n_used, n_tok, idsb->nb[1], 0);
    ggml_tensor *  out  = ggml_add_id(ctx, a, b, ids);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->op, GGML_OP_ADD_ID);
    EXPECT_EQ(out->ne[0], a->ne[0]);
    EXPECT_EQ(out->ne[1], a->ne[1]);
    EXPECT_EQ(out->ne[2], a->ne[2]);
    EXPECT_EQ(out->ne[3], a->ne[3]);
    EXPECT_EQ(out->src[0], a);
    EXPECT_EQ(out->src[1], b);
    EXPECT_EQ(out->src[2], ids);
    EXPECT_EQ(ids->ne[0], n_used);
    EXPECT_EQ(ids->ne[1], n_tok);
    EXPECT_EQ(ids->nb[0], (size_t) 4);
    EXPECT_EQ(ids->nb[1], (size_t) 4 * n_experts);
    EXPECT_EQ(add_id_refusal(out), nullptr);
    // The full-width (no view) form is the test battery's n_experts_used == n_experts case.
    ggml_tensor * a2   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_experts, n_tok);
    ggml_tensor * ids2 = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_experts, n_tok);
    ggml_tensor * out2 = ggml_add_id(ctx, a2, b, ids2);
    ASSERT_NE(out2, nullptr);
    EXPECT_EQ(add_id_refusal(out2), nullptr);
}

TEST(GaudiMoeId, ContractNonContiguousScaleViewIndexing) {
    ctx_guard      g(48);
    ggml_context * ctx = g.ctx;
    const int64_t  N = 4, n_as = 3;

    // The exact test-backend-ops test_mul_mat_id::build_graph scale_view form:
    // a [2, N, n_as] backing, view of column 1 (offset 4), permute(2, 0, 1, 3).
    ggml_tensor * base = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, N, n_as);
    ggml_tensor * v    = ggml_view_3d(ctx, base, 1, base->ne[1], base->ne[2], base->nb[1], base->nb[2],
                                      sizeof(float));
    ggml_tensor * sv   = ggml_permute(ctx, v, 2, 0, 1, 3);
    EXPECT_EQ(sv->ne[0], N);
    EXPECT_EQ(sv->ne[1], n_as);
    EXPECT_EQ(sv->ne[2], 1);
    EXPECT_EQ(sv->ne[3], 1);
    EXPECT_FALSE(ggml_is_contiguous(sv));
    EXPECT_EQ(sv->nb[0], (size_t) 8);
    EXPECT_EQ(sv->nb[1], (size_t) 8 * N);
    EXPECT_EQ(sv->view_offs, sizeof(float));

    scale_desc d;
    EXPECT_EQ(scale_as_desc(sv, /*required=*/true, N, n_as, &d), nullptr);
    EXPECT_EQ(d.form, scale_form::per_channel_expert);
    EXPECT_EQ(d.nb0, sv->nb[0]);
    EXPECT_EQ(d.nb1, sv->nb[1]);

    // Values at the layout the backing stores: base element (1, c, e) at
    // ((e*N + c)*2 + 1)*4 bytes; sd = data + view_offs.
    std::vector<float> storage((size_t) 2 * N * n_as, -7.0f);
    for (int64_t e = 0; e < n_as; ++e) {
        for (int64_t c = 0; c < N; ++c) {
            storage[(size_t) ((e * N + c) * 2) + 1] = (float) (100 * e + c);
        }
    }
    const uint8_t * sd = reinterpret_cast<const uint8_t *>(storage.data()) + sv->view_offs;
    for (int64_t e = 0; e < n_as; ++e) {
        for (int64_t c = 0; c < N; ++c) {
            float got = 0.0f;
            std::memcpy(&got, sd + scale_as_offset(d, e, c), sizeof(got));
            EXPECT_EQ(got, (float) (100 * e + c)) << "e=" << e << " c=" << c;
        }
    }
    // Planted wrong index rule (channel/expert strides swapped) MUST read
    // different elements: the comparator detects a wrong scale-index rule.
    scale_desc bad = d;
    bad.nb0        = d.nb1;
    bad.nb1        = d.nb0;
    size_t mismatches = 0;
    for (int64_t e = 0; e < n_as; ++e) {
        for (int64_t c = 0; c < N; ++c) {
            // keep the read inside the storage: the mutated rule addresses
            // (e*8 + c*8N) bytes from sd; only compare where in range.
            const size_t off = scale_as_offset(bad, e, c);
            if (off + sizeof(float) > storage.size() * sizeof(float) - sv->view_offs) {
                continue;
            }
            float got = 0.0f;
            std::memcpy(&got, sd + off, sizeof(got));
            if (got != (float) (100 * e + c)) {
                ++mismatches;
            }
        }
    }
    EXPECT_GT(mismatches, 0u);
}

TEST(GaudiMoeId, ScaleDescriptorsMatchGgmlFormsAndOffsets) {
    ctx_guard      g(64);
    ggml_context * ctx = g.ctx;
    const int64_t  N = 4, n_as = 3;

    scale_desc d;

    // scale_as scalar
    ggml_tensor * s_scalar = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    EXPECT_EQ(scale_as_desc(s_scalar, true, N, n_as, &d), nullptr);
    EXPECT_EQ(d.form, scale_form::scalar);
    EXPECT_EQ(scale_as_offset(d, 2, 3), (size_t) 0);

    // scale_as [n_as] dense
    ggml_tensor * s_pe = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_as);
    EXPECT_EQ(scale_as_desc(s_pe, true, N, n_as, &d), nullptr);
    EXPECT_EQ(d.form, scale_form::per_expert);
    EXPECT_EQ(d.nb0, (size_t) 4);
    EXPECT_EQ(scale_as_offset(d, 2, 3), (size_t) 8);

    // scale_as [n_as] view over an [1, n_as+1] storage (the battery's skip offset form)
    ggml_tensor * st1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_as + 1);
    ggml_tensor * s1v = ggml_view_1d(ctx, st1, n_as, sizeof(float));
    EXPECT_EQ(scale_as_desc(s1v, true, N, n_as, &d), nullptr);
    EXPECT_EQ(d.form, scale_form::per_expert);
    EXPECT_EQ(d.nb0, (size_t) 4);
    {
        std::vector<float> st((size_t) n_as + 1, -3.0f);
        for (int64_t e = 0; e < n_as; ++e) {
            st[(size_t) e + 1] = (float) (10 + e);
        }
        const uint8_t * sd = reinterpret_cast<const uint8_t *>(st.data()) + s1v->view_offs;
        for (int64_t e = 0; e < n_as; ++e) {
            float got = 0.0f;
            std::memcpy(&got, sd + scale_as_offset(d, e, 0), sizeof(got));
            EXPECT_EQ(got, (float) (10 + e));
        }
    }

    // scale_as [N, n_as] dense
    ggml_tensor * s_ch = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, n_as);
    EXPECT_EQ(scale_as_desc(s_ch, true, N, n_as, &d), nullptr);
    EXPECT_EQ(d.form, scale_form::per_channel_expert);
    EXPECT_EQ(d.nb0, (size_t) 4);
    EXPECT_EQ(d.nb1, (size_t) 4 * N);
    EXPECT_EQ(scale_as_offset(d, 1, 2), (size_t) (4 * N + 8));

    // scale_as [N, n_as] view over an [N, n_as+1] storage (battery's skip offset form)
    ggml_tensor * st2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, n_as + 1);
    ggml_tensor * s2v = ggml_view_2d(ctx, st2, N, n_as, st2->nb[1], st2->nb[1]);
    EXPECT_EQ(scale_as_desc(s2v, true, N, n_as, &d), nullptr);
    EXPECT_EQ(d.form, scale_form::per_channel_expert);
    EXPECT_EQ(d.nb0, (size_t) 4);
    EXPECT_EQ(d.nb1, (size_t) 4 * N);
    {
        std::vector<float> st((size_t) N * (n_as + 1), -3.0f);
        for (int64_t e = 0; e < n_as; ++e) {
            for (int64_t c = 0; c < N; ++c) {
                st[(size_t) (e + 1) * N + c] = (float) (100 * e + c);
            }
        }
        const uint8_t * sd = reinterpret_cast<const uint8_t *>(st.data()) + s2v->view_offs;
        for (int64_t e = 0; e < n_as; ++e) {
            for (int64_t c = 0; c < N; ++c) {
                float got = 0.0f;
                std::memcpy(&got, sd + scale_as_offset(d, e, c), sizeof(got));
                EXPECT_EQ(got, (float) (100 * e + c));
            }
        }
    }

    // scale_as shape / type / stride refusals
    EXPECT_STREQ(scale_as_desc(nullptr, true, N, n_as, &d), "missing weight scale");
    EXPECT_EQ(scale_as_desc(nullptr, false, N, n_as, &d), nullptr);
    ggml_tensor * s_wrong_len = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_as + 1);
    EXPECT_NE(scale_as_desc(s_wrong_len, true, N, n_as, &d), nullptr);
    ggml_tensor * s_bf16 = ggml_new_tensor_1d(ctx, GGML_TYPE_BF16, n_as);
    EXPECT_STREQ(scale_as_desc(s_bf16, true, N, n_as, &d), "weight scale is not F32");
    ggml_tensor * s_bad_stride = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, n_as);
    s_bad_stride->nb[0]        = 2;  // not a whole float step
    EXPECT_NE(scale_as_desc(s_bad_stride, true, N, n_as, &d), nullptr);

    // scale_b forms
    ggml_tensor * sb_scalar = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    EXPECT_EQ(scale_b_desc(sb_scalar, n_as, &d), nullptr);
    EXPECT_EQ(d.form, scale_form::scalar);
    ggml_tensor * sb_pe = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_as);
    EXPECT_EQ(scale_b_desc(sb_pe, n_as, &d), nullptr);
    EXPECT_EQ(d.form, scale_form::per_expert);
    EXPECT_EQ(scale_b_offset(d, 2), (size_t) 8);
    ggml_tensor * sb_wrong = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_as + 1);
    EXPECT_NE(scale_b_desc(sb_wrong, n_as, &d), nullptr);
    ggml_tensor * sb_bf16 = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, n_as);
    EXPECT_NE(scale_b_desc(sb_bf16, n_as, &d), nullptr);
    EXPECT_EQ(scale_b_desc(nullptr, n_as, &d), nullptr);
    EXPECT_EQ(d.form, scale_form::none);
    EXPECT_EQ(scale_b_offset(d, 2), (size_t) 0);
}

// ---------------------------------------------------------------------------
// Grouping helper vs the direct ggml contract, with planted faults
// ---------------------------------------------------------------------------
struct case_cfg {
    int64_t K            = 4;
    int64_t N            = 3;
    int64_t n_as         = 3;
    int64_t n_used       = 2;
    int64_t n_tok        = 4;
    int64_t b_rows       = 1;   // b broadcast divisor
    int64_t m_v_pad      = 0;   // extra rows per expert in as storage
    size_t  ids_nb0      = 4;
    size_t  ids_nb1      = 0;   // 0 = n_used*4 (dense)
    size_t  ids_off      = 0;   // bytes skipped before the view's first element
    int     scale_kind   = 0;   // 0 none, 1 scalar, 2 [n_as], 3 [N, n_as]
    bool    scale_view   = false;
    bool    with_scale_b = false;
    int     id_mode      = 0;   // 0 mixed (-1, repeats), 1 all -1, 2 out of range
};

struct case_model {
    case_cfg           cfg;
    size_t             as_stride  = 0;  // floats per expert slice (includes m_v pad)
    size_t             b_alloc_rows = 0;  // >= b_rows: the wrong-b_row plant reads slot < n_used
    std::vector<float> as;
    std::vector<float> b;
    std::vector<uint8_t> ids_buf;
    std::vector<float> sa_buf;
    size_t             sa_off = 0;
    scale_desc         sa;
    std::vector<float> sb_buf;
    size_t             sb_off = 0;
    scale_desc         sb;

    int32_t id_at(int s, int t) const {
        int32_t v = 0;
        std::memcpy(&v, ids_buf.data() + cfg.ids_off + (size_t) t * cfg.ids_nb1 + (size_t) s * cfg.ids_nb0, 4);
        return v;
    }
    float scale_as(int e, int n) const {
        if (cfg.scale_kind == 0) {
            return 1.0f;
        }
        float v = 0.0f;
        std::memcpy(&v, reinterpret_cast<const uint8_t *>(sa_buf.data()) + sa_off +
                           scale_as_offset(sa, e, n), 4);
        return v;
    }
    float scale_b(int e) const {
        if (!cfg.with_scale_b) {
            return 1.0f;
        }
        float v = 0.0f;
        std::memcpy(&v, reinterpret_cast<const uint8_t *>(sb_buf.data()) + sb_off + scale_b_offset(sb, e), 4);
        return v;
    }
    size_t as_idx(int64_t e, int64_t n, int64_t k) const {
        return (size_t) e * as_stride + (size_t) (n * cfg.K + k);
    }
    size_t b_idx(int64_t t, int64_t row, int64_t k) const {
        return ((size_t) t * (size_t) b_alloc_rows + (size_t) row) * (size_t) cfg.K + (size_t) k;
    }
    size_t out_idx(int64_t s, int64_t t, int64_t n) const {
        return ((size_t) t * (size_t) cfg.n_used + (size_t) s) * (size_t) cfg.N + (size_t) n;
    }
};


case_cfg mk_cfg(int64_t K, int64_t N, int64_t n_as, int64_t n_used, int64_t n_tok, int64_t b_rows) {
    case_cfg c;
    c.K      = K;
    c.N      = N;
    c.n_as   = n_as;
    c.n_used = n_used;
    c.n_tok  = n_tok;
    c.b_rows = b_rows;
    return c;
}

int32_t cfg_id(const case_cfg & c, int64_t s, int64_t t) {
    if (c.id_mode == 1) {
        return -1;
    }
    if (c.id_mode == 2) {
        return (s == 0 && t == 0) ? (int32_t) c.n_as : -1;  // out of range
    }
    if ((t + 2 * s) % 5 == 0) {
        return -1;  // skipped slot
    }
    if (s == 1 && (t % 3) == 0) {
        return 0;  // repeated id (also repeats a row's other slot sometimes)
    }
    return (int32_t) ((t * 2 + s + 1) % c.n_as);
}

case_model build_case(const case_cfg & c) {
    case_model m;
    m.cfg          = c;
    m.as_stride    = (size_t) (c.N + c.m_v_pad) * (size_t) c.K;
    m.b_alloc_rows = (size_t) std::max(c.b_rows, c.n_used);
    m.as.resize((size_t) c.n_as * m.as_stride);
    for (int64_t e = 0; e < c.n_as; ++e) {
        for (int64_t n = 0; n < c.N + c.m_v_pad; ++n) {
            for (int64_t k = 0; k < c.K; ++k) {
                if (n < c.N) {
                    m.as[m.as_idx(e, n, k)] = (float) (((e * 37 + n * 11 + k * 5) % 13) - 6);
                } else {
                    m.as[m.as_idx(e, n, k)] = 1000.0f;  // m_v padding sentinel
                }
            }
        }
    }
    m.b.resize((size_t) c.n_tok * m.b_alloc_rows * (size_t) c.K);
    for (int64_t t = 0; t < c.n_tok; ++t) {
        for (size_t row = 0; row < m.b_alloc_rows; ++row) {
            for (int64_t k = 0; k < c.K; ++k) {
                m.b[m.b_idx(t, (int64_t) row, k)] = (float) (((t * 7 + (int64_t) row * 3 + k * 2) % 9) - 4);
            }
        }
    }
    case_cfg ic   = c;
    if (ic.ids_nb1 == 0) {
        ic.ids_nb1 = ic.ids_nb0 * (size_t) c.n_used;
    }
    m.cfg.ids_nb1 = ic.ids_nb1;
    const size_t last =
        c.ids_off + (size_t) (c.n_tok - 1) * ic.ids_nb1 + (size_t) (c.n_used - 1) * c.ids_nb0 + 4;
    m.ids_buf.assign(last + 16, 0);
    for (size_t i = 0; i + 4 <= m.ids_buf.size(); i += 4) {
        const int32_t sentinel = 0x5A5A5A5A;
        std::memcpy(m.ids_buf.data() + i, &sentinel, 4);
    }
    for (int64_t t = 0; t < c.n_tok; ++t) {
        for (int64_t s = 0; s < c.n_used; ++s) {
            const int32_t id = cfg_id(c, s, t);
            std::memcpy(m.ids_buf.data() + c.ids_off + (size_t) t * ic.ids_nb1 + (size_t) s * c.ids_nb0, &id, 4);
        }
    }
    // Scales.
    if (c.scale_kind == 1) {
        m.sa_buf = { 3.0f };
        m.sa     = { scale_form::scalar, 0, 0 };
        m.sa_off = 0;
    } else if (c.scale_kind == 2) {
        if (c.scale_view) {
            m.sa_buf.assign((size_t) 2 * c.n_as, -7.0f);
            for (int64_t e = 0; e < c.n_as; ++e) {
                m.sa_buf[(size_t) (2 * e + 1)] = (float) (e + 1);
            }
            m.sa_off = 4;
            m.sa     = { scale_form::per_expert, 8, 0 };
        } else {
            m.sa_buf.resize((size_t) c.n_as);
            for (int64_t e = 0; e < c.n_as; ++e) {
                m.sa_buf[(size_t) e] = (float) (e + 1);
            }
            m.sa_off = 0;
            m.sa     = { scale_form::per_expert, 4, 0 };
        }
    } else if (c.scale_kind == 3) {
        if (c.scale_view) {
            m.sa_buf.assign((size_t) 2 * c.N * c.n_as, -7.0f);
            for (int64_t e = 0; e < c.n_as; ++e) {
                for (int64_t n = 0; n < c.N; ++n) {
                    m.sa_buf[(size_t) ((e * c.N + n) * 2 + 1)] = (float) (((e * 5 + n * 3) % 11) + 1);
                }
            }
            m.sa_off = 4;
            m.sa     = { scale_form::per_channel_expert, 8, (size_t) 8 * (size_t) c.N };
        } else {
            m.sa_buf.resize((size_t) c.N * c.n_as);
            for (int64_t e = 0; e < c.n_as; ++e) {
                for (int64_t n = 0; n < c.N; ++n) {
                    m.sa_buf[(size_t) (e * c.N + n)] = (float) (((e * 5 + n * 3) % 11) + 1);
                }
            }
            m.sa_off = 0;
            m.sa     = { scale_form::per_channel_expert, 4, (size_t) 4 * (size_t) c.N };
        }
    }
    if (c.with_scale_b) {
        m.sb_buf.resize((size_t) c.n_as);
        for (int64_t e = 0; e < c.n_as; ++e) {
            m.sb_buf[(size_t) e] = (float) (2 * (e + 1));  // never 1: CPU ignores it
        }
        m.sb_off = 0;
        m.sb     = { scale_form::per_expert, 4, 0 };
    }
    return m;
}

std::vector<float> compute_direct(const case_model & m) {
    const case_cfg &   c = m.cfg;
    std::vector<float> out((size_t) c.n_tok * c.n_used * c.N, -999.0f);
    for (int64_t t = 0; t < c.n_tok; ++t) {
        for (int64_t s = 0; s < c.n_used; ++s) {
            const int32_t id = m.id_at(s, t);
            for (int64_t n = 0; n < c.N; ++n) {
                float v = 0.0f;
                if (id != -1) {
                    float acc = 0.0f;
                    for (int64_t k = 0; k < c.K; ++k) {
                        acc += m.as[m.as_idx(id, n, k)] * m.b[m.b_idx(t, s % c.b_rows, k)];
                    }
                    v = acc * m.scale_as(id, (int) n);  // src[3] only: the CPU ignores src[4]
                }
                out[m.out_idx(s, t, n)] = v;
            }
        }
    }
    return out;
}

enum class plant {
    none,
    ignore_skip,         // route id -1 to expert 0 instead of zeroing
    wrong_b_row,         // read b row `slot` instead of slot % b_rows
    wrong_expert,        // always use expert 0's weights
    wrong_scale_expert,  // always use expert 0's scale
    wrong_scale_channel, // always use channel 0's scale
    ignore_view_offset,  // read ids at base offset 0 (drop the view offset)
    apply_scale_b,       // multiply src[4] in (the CPU does not)
};

std::vector<float> compute_grouped(const case_model & m, plant p, bool * clamp_bad = nullptr) {
    const case_cfg &   c = m.cfg;
    group              grp;
    const group_status st =
        group_rows(m.ids_buf.data() + c.ids_off, c.n_used, c.n_tok, c.ids_nb0, c.ids_nb1, c.b_rows,
                   c.n_as, &grp);
    if (st != group_status::ok) {
        // The helper refuses an out-of-range id instead of reading past the
        // expert table. A mutant that clamps it to expert 0 would return ok.
        if (p == plant::wrong_expert && st == group_status::bad_id && clamp_bad != nullptr) {
            *clamp_bad = true;
        }
        return {};
    }
    std::vector<float> out((size_t) c.n_tok * c.n_used * c.N, -888.0f);
    for (const auto & sk : grp.skipped) {
        for (int64_t n = 0; n < c.N; ++n) {
            if (p == plant::ignore_skip) {
                const int32_t id = 0;
                float         acc = 0.0f;
                for (int64_t k = 0; k < c.K; ++k) {
                    acc += m.as[m.as_idx(id, n, k)] * m.b[m.b_idx(sk.second, sk.first % c.b_rows, k)];
                }
                out[m.out_idx(sk.first, sk.second, n)] = acc * m.scale_as(id, (int) n);
            } else {
                out[m.out_idx(sk.first, sk.second, n)] = 0.0f;
            }
        }
    }
    for (int64_t e = 0; e < c.n_as; ++e) {
        for (const row_ref & r : grp.by_expert[(size_t) e]) {
            const int64_t e_use       = (p == plant::wrong_expert) ? 0 : e;
            const int64_t b_row       = (p == plant::wrong_b_row) ? r.slot : r.b_row;
            const int64_t e_scale     = (p == plant::wrong_scale_expert) ? 0 : e;
            for (int64_t n = 0; n < c.N; ++n) {
                const int64_t n_scale = (p == plant::wrong_scale_channel) ? 0 : n;
                float         acc     = 0.0f;
                for (int64_t k = 0; k < c.K; ++k) {
                    acc += m.as[m.as_idx(e_use, n, k)] * m.b[m.b_idx(r.token, b_row, k)];
                }
                float v = acc * m.scale_as(e_scale, (int) n_scale);
                if (p == plant::apply_scale_b) {
                    v *= m.scale_b(e_scale);
                }
                out[m.out_idx(r.slot, r.token, n)] = v;
            }
        }
    }
    return out;
}

size_t count_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        return a.size() + b.size();
    }
    size_t diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i]) || std::isnan(b[i]) || a[i] != b[i]) {
            ++diff;
        }
    }
    return diff;
}

TEST(GaudiMoeId, GroupingMatchesContractAcrossCases) {
    std::vector<case_cfg> cases;
    cases.push_back(mk_cfg(4, 3, 3, 2, 4, 1));  // broadcast b, mixed ids
    cases.push_back(mk_cfg(5, 2, 4, 4, 3, 4));  // per-slot b
    cases.push_back(mk_cfg(3, 4, 3, 4, 5, 2));  // b_rows = 2 divides n_used = 4
    {
        case_cfg c = mk_cfg(3, 2, 2, 2, 3, 1);
        c.id_mode  = 1;  // all skipped
        cases.push_back(c);
    }
    {
        case_cfg c = mk_cfg(4, 2, 3, 2, 3, 1);
        c.m_v_pad  = 3;  // m_v padding rows per expert
        cases.push_back(c);
    }
    {
        case_cfg c  = mk_cfg(4, 3, 3, 2, 4, 1);
        c.ids_off   = 4;  // ids view offset column
        c.ids_nb1   = 3 * 4;
        cases.push_back(c);
    }
    {
        case_cfg c = mk_cfg(4, 3, 3, 2, 4, 1);
        c.ids_nb0  = 8;  // padded slot stride
        c.ids_nb1  = 2 * 8;
        cases.push_back(c);
    }
    {
        case_cfg c = mk_cfg(3, 2, 3, 2, 3, 1);
        c.ids_nb0  = 4 * 3;  // slot-major (transposed-style) ids view
        c.ids_nb1  = 4;
        cases.push_back(c);
    }
    {
        case_cfg c = mk_cfg(4, 3, 3, 2, 4, 1);
        c.scale_kind = 1;  // scalar weight scale
        cases.push_back(c);
        c.scale_kind = 2;  // [n_as]
        cases.push_back(c);
        c.scale_view = true;  // [n_as] non-contiguous (scale_view)
        cases.push_back(c);
        c.scale_kind = 3;
        c.scale_view = false;  // [N, n_as]
        cases.push_back(c);
        c.scale_view = true;  // [N, n_as] non-contiguous (scale_view)
        cases.push_back(c);
        c.scale_view    = false;
        c.with_scale_b  = true;  // scale_b present: CPU ignores src[4]
        cases.push_back(c);
    }
    {
        // everything combined: m_v + offset ids + [N, n_as] scale view + scale_b
        case_cfg c      = mk_cfg(4, 2, 3, 2, 4, 1);
        c.m_v_pad       = 2;
        c.ids_off       = 4;
        c.ids_nb1       = 3 * 4;
        c.scale_kind    = 3;
        c.scale_view    = true;
        c.with_scale_b  = true;
        cases.push_back(c);
    }

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const case_model   m      = build_case(cases[ci]);
        const std::vector<float> direct  = compute_direct(m);
        const std::vector<float> grouped = compute_grouped(m, plant::none);
        ASSERT_EQ(grouped.size(), direct.size()) << "case " << ci;
        EXPECT_EQ(count_diff(grouped, direct), 0u) << "case " << ci;

        // The bucket order is the CPU's enumeration: token asc, slot asc, and
        // skipped slots are also token-major / slot-major.
        group grp;
        ASSERT_EQ(group_rows(m.ids_buf.data() + m.cfg.ids_off, m.cfg.n_used, m.cfg.n_tok, m.cfg.ids_nb0,
                             m.cfg.ids_nb1, m.cfg.b_rows, m.cfg.n_as, &grp),
                  group_status::ok);
        std::vector<std::pair<int32_t, int32_t>> expected_skip;
        for (int64_t t = 0; t < m.cfg.n_tok; ++t) {
            for (int64_t s = 0; s < m.cfg.n_used; ++s) {
                const int32_t id = m.id_at(s, t);
                if (id == -1) {
                    expected_skip.emplace_back((int32_t) s, (int32_t) t);
                } else {
                    bool found = false;
                    for (const row_ref & r : grp.by_expert[(size_t) id]) {
                        if (r.slot == s && r.token == t) {
                            EXPECT_EQ(r.b_row, (int32_t) (s % m.cfg.b_rows));
                            found = true;
                        }
                    }
                    EXPECT_TRUE(found) << "case " << ci << " slot " << s << " token " << t;
                }
            }
        }
        EXPECT_EQ(grp.skipped, expected_skip) << "case " << ci;
        for (size_t e = 0; e < grp.by_expert.size(); ++e) {
            const auto & bucket = grp.by_expert[e];
            for (size_t i = 1; i < bucket.size(); ++i) {
                const bool ordered = bucket[i - 1].token < bucket[i].token ||
                                     (bucket[i - 1].token == bucket[i].token &&
                                      bucket[i - 1].slot < bucket[i].slot);
                EXPECT_TRUE(ordered) << "case " << ci << " expert " << e;
            }
        }
    }
}

TEST(GaudiMoeId, PlantedGroupingFaultsAreDetected) {
    const case_cfg base    = mk_cfg(4, 3, 4, 4, 5, 1);
    case_cfg       scale_e = mk_cfg(4, 2, 3, 2, 4, 1);
    scale_e.scale_kind     = 2;
    case_cfg scale_c = mk_cfg(4, 3, 3, 2, 4, 1);
    scale_c.scale_kind = 3;
    case_cfg scale_b = mk_cfg(4, 3, 3, 2, 4, 1);
    scale_b.scale_kind   = 2;
    scale_b.with_scale_b = true;
    case_cfg ids_off = mk_cfg(4, 2, 3, 2, 4, 1);
    ids_off.ids_off  = 4;
    ids_off.ids_nb1  = 3 * 4;

    // Backend b has extra rows: the wrong-b_row plant stays in bounds and
    // really reads a different row than the broadcast row 0.
    auto expect_plant = [&](const case_cfg & c, plant p, const char * what) {
        const case_model         m      = build_case(c);
        const std::vector<float> direct = compute_direct(m);
        const std::vector<float> mut    = compute_grouped(m, p);
        const size_t             diff   = count_diff(mut, direct);
        EXPECT_GT(diff, 0u) << what;
    };

    expect_plant(base, plant::ignore_skip, "ignore -1 skip");
    expect_plant(base, plant::wrong_b_row, "wrong b_row");
    expect_plant(base, plant::wrong_expert, "wrong expert");
    expect_plant(scale_e, plant::wrong_scale_expert, "wrong per-expert scale");
    expect_plant(scale_c, plant::wrong_scale_channel, "wrong per-channel scale");
    expect_plant(scale_b, plant::apply_scale_b, "scale_b applied despite CPU ignoring src[4]");

    // View-offset plant: the real view starts after one int; column 0 of the
    // base is overwritten with expert 0 so the offset-ignoring mutation is a
    // valid but wrong grouping.
    {
        const case_model         m      = build_case(ids_off);
        case_model               bad    = m;
        const std::vector<float> direct = compute_direct(m);
        for (int64_t t = 0; t < ids_off.n_tok; ++t) {
            const int32_t zero = 0;
            std::memcpy(bad.ids_buf.data() + (size_t) t * ids_off.ids_nb1, &zero, 4);
        }
        bad.cfg.ids_off = 0;  // ignore the view offset
        const std::vector<float> mut  = compute_grouped(bad, plant::none);
        EXPECT_GT(count_diff(mut, direct), 0u) << "ids view offset ignored";
    }

    // Out-of-range id: the helper returns bad_id; a clamping mutant would
    // return ok and produce a result instead of refusing.
    {
        case_cfg c    = base;
        c.id_mode     = 2;
        const case_model m = build_case(c);
        group            grp;
        EXPECT_EQ(group_rows(m.ids_buf.data() + m.cfg.ids_off, m.cfg.n_used, m.cfg.n_tok, m.cfg.ids_nb0,
                             m.cfg.ids_nb1, m.cfg.b_rows, m.cfg.n_as, &grp),
                  group_status::bad_id);
        // A tolerant (clamping) grouping would report ok and compute a row.
        bool clamped = false;
        (void) compute_grouped(m, plant::wrong_expert, &clamped);
        EXPECT_TRUE(clamped) << "the helper must refuse an out-of-range id";
    }

    // Shape / stride refusals of the helper itself.
    {
        const case_model m = build_case(base);
        group            grp;
        EXPECT_EQ(group_rows(m.ids_buf.data(), 3, 2, 4, 12, 2, 3, &grp), group_status::bad_shape);
        EXPECT_EQ(group_rows(m.ids_buf.data(), 2, 2, 2, 8, 1, 3, &grp), group_status::bad_stride);
        EXPECT_EQ(group_rows(m.ids_buf.data(), 2, 2, 0, 8, 1, 3, &grp), group_status::bad_stride);
        EXPECT_EQ(group_rows(m.ids_buf.data(), 0, 2, 4, 8, 1, 3, &grp), group_status::bad_shape);
        EXPECT_EQ(group_rows(m.ids_buf.data(), 2, 2, 4, 8, 0, 3, &grp), group_status::bad_shape);
        EXPECT_EQ(group_rows(m.ids_buf.data(), 2, 2, 4, 8, 1, 0, &grp), group_status::bad_shape);
    }
}

// ---------------------------------------------------------------------------
// Acceptance predicate: MUL_MAT_ID
// ---------------------------------------------------------------------------
struct mmid_node {
    ctx_guard     g;
    ggml_tensor * as  = nullptr;
    ggml_tensor * b   = nullptr;
    ggml_tensor * ids = nullptr;
    ggml_tensor * sa  = nullptr;
    ggml_tensor * sb  = nullptr;
    ggml_tensor * dst = nullptr;

    // Builds a form-valid node through ggml_mul_mat_id_ext where the ggml
    // asserts permit it. scale_a_kind: -1 auto (F8 -> [n_as], else none),
    // 0 none, 1 scalar, 2 [n_as], 3 [N, n_as]. scale_b_kind: 0 none,
    // 1 scalar, 2 [n_as].
    mmid_node(ggml_type wt = GGML_TYPE_F32, int64_t K = 32, int64_t N = 4, int64_t n_as = 4,
              int64_t n_used = 2, int64_t n_tok = 3, int64_t b_rows = 1, int64_t m_v = 0,
              bool ids_view_offset = false, bool scale_view = false, ggml_type b_type = GGML_TYPE_F32,
              int scale_a_kind = -1, int scale_b_kind = 0) {
        ggml_context * ctx = g.ctx;
        ggml_tensor *  as_base =
            ggml_new_tensor_3d(ctx, wt, K, m_v > 0 ? m_v : N, n_as);
        if (m_v > 0) {
            as = ggml_view_3d(ctx, as_base, K, N, n_as, as_base->nb[1], as_base->nb[2], 0);
        } else {
            as = as_base;
        }
        b = ggml_new_tensor_3d(ctx, b_type, K, b_rows, n_tok);
        ggml_tensor * ids_base = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used + (ids_view_offset ? 1 : 0), n_tok);
        ids = ids_view_offset ? ggml_view_2d(ctx, ids_base, n_used, n_tok, ids_base->nb[1], sizeof(int32_t))
                              : ids_base;

        const bool f8 = wt == GGML_TYPE_F8_E4M3;
        int        sa_kind = scale_a_kind;
        if (sa_kind < 0) {
            sa_kind = f8 ? 2 : 0;
        }
        if (sa_kind == 1) {
            sa = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        } else if (sa_kind == 2) {
            sa = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_as);
        } else if (sa_kind == 3) {
            if (scale_view) {
                ggml_tensor * base = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, N, n_as);
                ggml_tensor * v = ggml_view_3d(ctx, base, 1, base->ne[1], base->ne[2], base->nb[1], base->nb[2],
                                               sizeof(float));
                sa = ggml_permute(ctx, v, 2, 0, 1, 3);
            } else {
                sa = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, n_as);
            }
        }
        if (scale_b_kind == 1) {
            sb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        } else if (scale_b_kind == 2) {
            sb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_as);
        }
        dst = ggml_mul_mat_id_ext(ctx, as, b, ids, sa, sb);
    }

    admit_env f32_env() const { return admit_env{}; }
    admit_env fp8_env() const {
        admit_env e;
        e.fp8_enabled = true;
        return e;
    }
};

TEST(GaudiMoeId, PredicateAdmitsBaseForms) {
    // F32 / F16 / BF16: broadcast and per-slot b, m_v view, ids offset view.
    for (ggml_type wt : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        {
            mmid_node n(wt, 32, 4, 4, 2, 3, /*b_rows=*/1);
            EXPECT_EQ(mul_mat_id_refusal(n.dst, n.f32_env()), nullptr) << ggml_type_name(wt);
        }
        {
            mmid_node n(wt, 32, 4, 4, 4, 3, /*b_rows=*/4);
            EXPECT_EQ(mul_mat_id_refusal(n.dst, n.f32_env()), nullptr) << ggml_type_name(wt);
        }
        {
            mmid_node n(wt, 32, 4, 4, 4, 3, /*b_rows=*/2);  // 2 divides 4
            EXPECT_EQ(mul_mat_id_refusal(n.dst, n.f32_env()), nullptr) << ggml_type_name(wt);
        }
        {
            mmid_node n(wt, 32, 4, 4, 2, 3, /*b_rows=*/1, /*m_v=*/9);
            EXPECT_EQ(mul_mat_id_refusal(n.dst, n.f32_env()), nullptr)
                << ggml_type_name(wt) << " m_v";
            EXPECT_FALSE(ggml_is_contiguous(n.as));
            EXPECT_EQ(n.as->nb[1], (size_t) 32 * ggml_type_size(wt));
            EXPECT_GT(n.as->nb[2], (size_t) n.as->ne[1] * n.as->nb[1]);
        }
        {
            mmid_node n(wt, 32, 4, 4, 2, 3, /*b_rows=*/1, /*m_v=*/0, /*ids_view_offset=*/true);
            EXPECT_EQ(mul_mat_id_refusal(n.dst, n.f32_env()), nullptr)
                << ggml_type_name(wt) << " ids_offset";
            EXPECT_EQ(n.ids->nb[1], (size_t) 4 * 3);  // base width n_used + 1
            EXPECT_EQ(n.ids->view_offs, sizeof(int32_t));
        }
    }
    // n_used == 1 with b_rows == 1.
    {
        mmid_node n(GGML_TYPE_F32, 16, 2, 1, 1, 4, 1);
        EXPECT_EQ(mul_mat_id_refusal(n.dst, n.f32_env()), nullptr);
    }
    // ids dim0 stride != 4 (a transposed ids view: nb0 = 4*n_tok, nb1 = 4).
    {
        ctx_guard      g(32);
        ggml_context * ctx = g.ctx;
        ggml_tensor *  base = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, 2);  // [n_tok, n_used]
        ggml_tensor *  ids  = ggml_permute(ctx, base, 1, 0, 2, 3);         // [n_used, n_tok]
        ggml_tensor *  as   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 2, 3);
        ggml_tensor *  b    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 1, 3);
        ggml_tensor *  dst  = ggml_mul_mat_id_ext(ctx, as, b, ids, nullptr, nullptr);
        EXPECT_EQ(ids->ne[0], 2);
        EXPECT_EQ(ids->ne[1], 3);
        EXPECT_EQ(ids->nb[0], (size_t) 4 * 3);
        EXPECT_EQ(ids->nb[1], (size_t) 4);
        EXPECT_EQ(mul_mat_id_refusal(dst, admit_env{}), nullptr);
    }
    // src1 precision hints: allowed on F32/BF16 weights, refused on F16.
    {
        mmid_node n32(GGML_TYPE_F32, 32, 4, 4, 2, 3);
        ASSERT_TRUE(ggml_prec_set_src(n32.dst, GGML_PREC_F32, 1));
        EXPECT_EQ(mul_mat_id_refusal(n32.dst, admit_env{}), nullptr);
        mmid_node nbf(GGML_TYPE_BF16, 32, 4, 4, 2, 3);
        ASSERT_TRUE(ggml_prec_set_src(nbf.dst, GGML_PREC_BF16, 1));
        EXPECT_EQ(mul_mat_id_refusal(nbf.dst, admit_env{}), nullptr);
        mmid_node n16(GGML_TYPE_F16, 32, 4, 4, 2, 3);
        ASSERT_TRUE(ggml_prec_set_src(n16.dst, GGML_PREC_F32, 1));
        EXPECT_NE(mul_mat_id_refusal(n16.dst, admit_env{}), nullptr);
    }
}

TEST(GaudiMoeId, PredicateF8ScaleForms) {
    const int64_t K = 64, N = 8, n_as = 4, n_used = 2, n_tok = 4;

    // scale_as scalar / [n_as] / [N, n_as] (dense and non-contiguous scale_view).
    for (int kind : { 1, 2, 3 }) {
        for (bool sv : { false, true }) {
            if (kind != 3 && sv) {
                continue;  // scale_view is exercised by the [N, n_as] and [n_as] forms below
            }
            mmid_node n(GGML_TYPE_F8_E4M3, K, N, n_as, n_used, n_tok, /*b_rows=*/1, /*m_v=*/0,
                        /*ids_view_offset=*/false, /*scale_view=*/sv, GGML_TYPE_F32, kind, 0);
            EXPECT_EQ(mul_mat_id_refusal(n.dst, n.fp8_env()), nullptr)
                << "scale_as kind " << kind << " view " << sv;
            // The FP8 gate: with GGML_GAUDI_FP8 off (admit_env default) the
            // F8_E4M3 op is refused; the knob itself defaults ON since h1411.
            EXPECT_NE(mul_mat_id_refusal(n.dst, admit_env{}), nullptr);
        }
    }
    // [n_as] non-contiguous scale_view.
    {
        ctx_guard      g(48);
        ggml_context * ctx = g.ctx;
        ggml_tensor *  as  = ggml_new_tensor_3d(ctx, GGML_TYPE_F8_E4M3, 64, 8, 4);
        ggml_tensor *  b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 1, 4);
        ggml_tensor *  ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 4);
        ggml_tensor *  base = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, 4, 1);
        ggml_tensor *  v   = ggml_view_3d(ctx, base, 1, base->ne[1], base->ne[2], base->nb[1], base->nb[2],
                                          sizeof(float));
        ggml_tensor *  sv  = ggml_permute(ctx, v, 2, 0, 1, 3);
        ASSERT_EQ(sv->ne[0], 4);
        ASSERT_EQ(sv->ne[1], 1);
        ggml_tensor *  dst = ggml_mul_mat_id_ext(ctx, as, b, ids, sv, nullptr);
        EXPECT_EQ(mul_mat_id_refusal(dst, fp8_on()), nullptr);
    }
    // scale_b: null, scalar, [n_as].
    for (int sbk : { 0, 1, 2 }) {
        mmid_node n(GGML_TYPE_F8_E4M3, K, N, n_as, n_used, n_tok, 1, 0, false, false, GGML_TYPE_F32, 2, sbk);
        EXPECT_EQ(mul_mat_id_refusal(n.dst, n.fp8_env()), nullptr) << "scale_b kind " << sbk;
    }
    // m_v F8 with per-channel scale (the battery's strided-expert case).
    {
        mmid_node n(GGML_TYPE_F8_E4M3, 64, 8, 4, 2, 4, 1, /*m_v=*/12, false, /*scale_view=*/true, GGML_TYPE_F32,
                    3, 0);
        EXPECT_EQ(mul_mat_id_refusal(n.dst, n.fp8_env()), nullptr);
    }
    // The env gates the header cannot read: stub, host weight, missing plane.
    {
        mmid_node n(GGML_TYPE_F8_E4M3, K, N, n_as, n_used, n_tok);
        admit_env e;
        e.fp8_enabled = true;
        EXPECT_EQ(mul_mat_id_refusal(n.dst, e), nullptr);
        e.fp8_stub = true;
        EXPECT_NE(mul_mat_id_refusal(n.dst, e), nullptr);
        e                 = admit_env{};
        e.fp8_enabled     = true;
        e.fp8_weight_host = true;
        EXPECT_NE(mul_mat_id_refusal(n.dst, e), nullptr);
        e                   = admit_env{};
        e.fp8_enabled       = true;
        e.fp8_plane_ready   = false;
        EXPECT_NE(mul_mat_id_refusal(n.dst, e), nullptr);
    }
    // F8 requires its weight scale; build the malformed node manually since
    // ggml_mul_mat_id_ext asserts it.
    {
        ctx_guard      g(48);
        ggml_context * ctx = g.ctx;
        ggml_tensor *  as  = ggml_new_tensor_3d(ctx, GGML_TYPE_F8_E4M3, 64, 8, 4);
        ggml_tensor *  b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 1, 4);
        ggml_tensor *  ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 4);
        ggml_tensor *  dst = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, 2, 4);
        dst->op = GGML_OP_MUL_MAT_ID; dst->src[0] = as; dst->src[1] = b; dst->src[2] = ids;
        EXPECT_STREQ(mul_mat_id_refusal(dst, fp8_on()), "missing weight scale");
        // wrong-type scale
        ggml_tensor * sa_bf16 = ggml_new_tensor_1d(ctx, GGML_TYPE_BF16, 4);
        dst->src[3] = sa_bf16;
        EXPECT_NE(mul_mat_id_refusal(dst, fp8_on()), nullptr);
        // wrong-length scale
        ggml_tensor * sa_wrong = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 5);
        dst->src[3] = sa_wrong;
        EXPECT_NE(mul_mat_id_refusal(dst, fp8_on()), nullptr);
        // bad stride
        ggml_tensor * sa_bad = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
        sa_bad->nb[0]        = 2;
        dst->src[3] = sa_bad;
        EXPECT_NE(mul_mat_id_refusal(dst, fp8_on()), nullptr);
        // valid scale, wrong-scale-b vector length
        ggml_tensor * sa_ok = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
        ggml_tensor * sb_bad = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 5);
        dst->src[3] = sa_ok;
        dst->src[4] = sb_bad;
        EXPECT_NE(mul_mat_id_refusal(dst, fp8_on()), nullptr);
        dst->src[4] = nullptr;
        EXPECT_EQ(mul_mat_id_refusal(dst, fp8_on()), nullptr);
    }
}

TEST(GaudiMoeId, PredicateRefusalsAreClean) {
    const admit_env e32{};
    const admit_env ef8 = fp8_on();

    // Wrong op / missing operand.
    {
        mmid_node n(GGML_TYPE_F32, 32, 4, 4, 2, 3);
        EXPECT_STREQ(mul_mat_id_refusal(nullptr, e32), "not MUL_MAT_ID");
        ggml_tensor tmp = *n.dst;
        tmp.op          = GGML_OP_MUL_MAT;
        EXPECT_STREQ(mul_mat_id_refusal(&tmp, e32), "not MUL_MAT_ID");
        tmp = *n.dst;
        tmp.src[0] = nullptr;
        EXPECT_STREQ(mul_mat_id_refusal(&tmp, e32), "missing operand");
        tmp = *n.dst;
        tmp.src[1] = nullptr;
        EXPECT_STREQ(mul_mat_id_refusal(&tmp, e32), "missing operand");
        tmp = *n.dst;
        tmp.src[2] = nullptr;
        EXPECT_STREQ(mul_mat_id_refusal(&tmp, e32), "missing operand");
    }
    // dst type / contiguity.
    {
        mmid_node n(GGML_TYPE_F32, 32, 4, 4, 2, 3);
        ggml_tensor tmp = *n.dst;
        tmp.type        = GGML_TYPE_BF16;
        EXPECT_STREQ(mul_mat_id_refusal(&tmp, e32), "dst is not dense F32");
        tmp     = *n.dst;
        tmp.nb[1] += 4;  // non-contiguous
        EXPECT_NE(mul_mat_id_refusal(&tmp, e32), nullptr);
    }
    // Weight type not admitted (h1408: quantized types are admitted, so use a
    // non-matmul type here) and shapes/strides.
    {
        ctx_guard      g(48);
        ggml_context * ctx = g.ctx;
        ggml_tensor *  as  = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, 32, 4, 4);
        ggml_tensor *  b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 2, 3);
        ggml_tensor *  ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 3);
        ggml_tensor *  dst = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 2, 3);
        dst->op = GGML_OP_MUL_MAT_ID; dst->src[0] = as; dst->src[1] = b; dst->src[2] = ids;
        EXPECT_STREQ(mul_mat_id_refusal(dst, e32), "weight type is not F32/F16/BF16/F8_E4M3/quantized");
        as->type = GGML_TYPE_F32;
        as->nb[0] = 4; as->nb[1] = 32 * 4; as->nb[2] = 4 * 32 * 4;
        EXPECT_EQ(mul_mat_id_refusal(dst, e32), nullptr) << "F32 control";
        as->ne[3] = 2;
        EXPECT_STREQ(mul_mat_id_refusal(dst, e32), "weight is not [K, N, n_expert]");
        as->ne[3] = 1;
        as->nb[0] = 8;
        EXPECT_STREQ(mul_mat_id_refusal(dst, e32), "weight dim0 is not element-contiguous");
        as->nb[0] = 4;
        as->nb[1] = 32 * 4 + 4;
        EXPECT_STREQ(mul_mat_id_refusal(dst, e32), "weight rows are not contiguous");
        as->nb[1] = 32 * 4;
        as->nb[2] = 4 * 32 * 4 - 4;  // overlapping expert slices
        EXPECT_STREQ(mul_mat_id_refusal(dst, e32), "weight expert slices overlap");
        as->nb[2] = 4 * 32 * 4;
        b->ne[3] = 2;
        EXPECT_STREQ(mul_mat_id_refusal(dst, e32), "activation is not [K, b_rows, n_tok]");
        b->ne[3] = 1;
        ids->ne[2] = 2;
        EXPECT_STREQ(mul_mat_id_refusal(dst, e32), "ids is not [n_used, n_tok]");
        ids->ne[2] = 1;
        b->ne[0] = 16;
        b->nb[1] = 16 * 4; b->nb[2] = 16 * 4 * 2;
        EXPECT_STREQ(mul_mat_id_refusal(dst, e32), "K mismatch");
        b->ne[0] = 32;
        b->nb[1] = 32 * 4; b->nb[2] = 32 * 4 * 2;
        ids->ne[1] = 2;
        EXPECT_STREQ(mul_mat_id_refusal(dst, e32), "token count mismatch");
        ids->ne[1] = 3;
        b->ne[1]   = 3;  // 2 used-expert rows do not divide 3 b rows
        EXPECT_STREQ(mul_mat_id_refusal(dst, e32), "used-expert rows are not a multiple of b rows");
        b->ne[1]   = 2;
        ggml_tensor * dst_bad = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 1, 3);
        dst_bad->op = GGML_OP_MUL_MAT_ID; dst_bad->src[0] = as; dst_bad->src[1] = b; dst_bad->src[2] = ids;
        EXPECT_STREQ(mul_mat_id_refusal(dst_bad, e32), "dst shape mismatch");
        b->type    = GGML_TYPE_BF16;
        EXPECT_STREQ(mul_mat_id_refusal(dst, e32), "activation is not F32");
        b->type = GGML_TYPE_F32;
        b->nb[1] = 32 * 4 + 4;
        EXPECT_STREQ(mul_mat_id_refusal(dst, e32), "activation is not contiguous");
        b->nb[1] = 32 * 4;
        ids->type = GGML_TYPE_I64;
        EXPECT_STREQ(mul_mat_id_refusal(dst, e32), "ids is not I32");
        ids->type = GGML_TYPE_I32;
        ids->nb[0] = 2;
        EXPECT_STREQ(mul_mat_id_refusal(dst, e32), "ids strides are not whole int32 steps");
        ids->nb[0] = 4;
        ids->nb[1] = 0;
        EXPECT_STREQ(mul_mat_id_refusal(dst, e32), "ids strides are not whole int32 steps");
        ids->nb[1] = 8;
        EXPECT_EQ(mul_mat_id_refusal(dst, e32), nullptr);
    }
    // Scale-carrying non-F8 weights are refused (never silently dropped).
    {
        mmid_node n_sa(GGML_TYPE_F32, 32, 4, 4, 2, 3, 1, 0, false, false, GGML_TYPE_F32, 2, 0);
        EXPECT_STREQ(mul_mat_id_refusal(n_sa.dst, e32), "scale-carrying weights are admitted only for F8_E4M3");
        mmid_node n_sb(GGML_TYPE_BF16, 32, 4, 4, 2, 3, 1, 0, false, false, GGML_TYPE_F32, 0, 1);
        EXPECT_STREQ(mul_mat_id_refusal(n_sb.dst, e32), "scale-carrying weights are admitted only for F8_E4M3");
    }
    // F16 / F8 src1 prec hints.
    {
        mmid_node n16(GGML_TYPE_F16, 32, 4, 4, 2, 3);
        ASSERT_TRUE(ggml_prec_set_src(n16.dst, GGML_PREC_BF16, 1));
        EXPECT_NE(mul_mat_id_refusal(n16.dst, e32), nullptr);
        mmid_node n8(GGML_TYPE_F8_E4M3, 32, 4, 4, 2, 3);
        ASSERT_TRUE(ggml_prec_set_src(n8.dst, GGML_PREC_F32, 1));
        EXPECT_NE(mul_mat_id_refusal(n8.dst, ef8), nullptr);
    }
}

TEST(GaudiMoeId, PredicateF8ShapeMirrorsFitsOneActivation) {
    const uint32_t ks[] = { 256, 2560 };
    const uint32_t ns[] = { 64, 4096, 17408, 131072 };
    const uint32_t ms[] = { 1, 512, 65536, 262144 };
    size_t         true_count = 0, false_count = 0;
    for (uint32_t k : ks) {
        for (uint32_t n : ns) {
            for (uint32_t m : ms) {
                const bool fits = ggml::gaudi::mme::fits_one_activation(
                    ggml::gaudi::mme::desc_shape{ m, n, k },
                    ggml::gaudi::mme::desc_dtype::fp8_143_c_bf16, /*w_transposed=*/true);
                // metadata-only node with the same (n_tok, N, K): scale_as [n_as]
                mmid_node node(GGML_TYPE_F8_E4M3, k, n, 1, 1, m, 1, 0, false, false, GGML_TYPE_F32, 2, 0);
                const bool ok = mul_mat_id_refusal(node.dst, fp8_on()) == nullptr;
                EXPECT_EQ(ok, fits) << "m=" << m << " n=" << n << " k=" << k;
                if (fits) {
                    ++true_count;
                } else {
                    ++false_count;
                }
            }
        }
    }
    EXPECT_GT(true_count, 0u);
    EXPECT_GT(false_count, 0u) << "no generator refusal found in the probed grid";
}

// ---------------------------------------------------------------------------
// Acceptance predicate: ADD_ID
// ---------------------------------------------------------------------------
TEST(GaudiMoeId, PredicateAddIdAdmitsAndRefuses) {
    ctx_guard      g(48);
    ggml_context * ctx = g.ctx;
    const int64_t  n_embd = 128, n_experts = 16, n_used = 8, n_tok = 10;
    ggml_tensor *  a    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_used, n_tok);
    ggml_tensor *  b    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_experts);
    ggml_tensor *  idsb = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_experts, n_tok);
    ggml_tensor *  ids  = ggml_view_2d(ctx, idsb, n_used, n_tok, idsb->nb[1], 0);
    ggml_tensor *  out  = ggml_add_id(ctx, a, b, ids);
    ASSERT_NE(out, nullptr);
    EXPECT_STREQ(add_id_refusal(nullptr), "not ADD_ID");
    EXPECT_EQ(add_id_refusal(out), nullptr);

    auto refusal_with = [&](void (*mutate)(ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *)) {
        ggml_tensor aa = *a, bb = *b, ii = *ids, oo = *out;
        oo.src[0] = &aa;
        oo.src[1] = &bb;
        oo.src[2] = &ii;
        mutate(&aa, &bb, &ii, &oo);
        return add_id_refusal(&oo);
    };
    EXPECT_STREQ(refusal_with([](ggml_tensor *, ggml_tensor * bb, ggml_tensor *, ggml_tensor *) {
                     bb->type = GGML_TYPE_F16;
                 }),
                 "ADD_ID is F32 only");
    EXPECT_STREQ(refusal_with([](ggml_tensor *, ggml_tensor *, ggml_tensor * ii, ggml_tensor *) {
                     ii->type = GGML_TYPE_I64;
                 }),
                 "ids is not I32");
    EXPECT_STREQ(refusal_with([](ggml_tensor * aa, ggml_tensor *, ggml_tensor *, ggml_tensor *) {
                     aa->ne[3] = 2;
                 }),
                 "4-D operands are not admitted");
    EXPECT_STREQ(refusal_with([](ggml_tensor *, ggml_tensor * bb, ggml_tensor *, ggml_tensor *) {
                     bb->ne[2] = 2;
                 }),
                 "expert table is not 2-D");
    EXPECT_STREQ(refusal_with([](ggml_tensor *, ggml_tensor * bb, ggml_tensor *, ggml_tensor *) {
                     bb->ne[0] = n_embd + 1;
                 }),
                 "hidden-size mismatch");
    EXPECT_STREQ(refusal_with([](ggml_tensor * aa, ggml_tensor *, ggml_tensor *, ggml_tensor *) {
                     aa->ne[1] = n_used + 1;
                 }),
                 "used-expert mismatch");
    EXPECT_STREQ(refusal_with([](ggml_tensor * aa, ggml_tensor *, ggml_tensor *, ggml_tensor *) {
                     aa->ne[2] = n_tok + 1;
                 }),
                 "token count mismatch");
    EXPECT_STREQ(refusal_with([](ggml_tensor * aa, ggml_tensor *, ggml_tensor *, ggml_tensor *) {
                     aa->nb[1] += 4;
                 }),
                 "operands are not dense");
    EXPECT_STREQ(refusal_with([](ggml_tensor *, ggml_tensor *, ggml_tensor * ii, ggml_tensor *) {
                     ii->nb[0] = 2;
                 }),
                 "ids strides are not whole int32 steps");
    {
        ggml_tensor tmp = *out;
        tmp.op          = GGML_OP_ADD;
        EXPECT_STREQ(add_id_refusal(&tmp), "not ADD_ID");
        tmp = *out;
        tmp.src[0] = nullptr;
        EXPECT_STREQ(add_id_refusal(&tmp), "missing operand");
        tmp = *out;
        tmp.src[1] = nullptr;
        EXPECT_STREQ(add_id_refusal(&tmp), "missing operand");
        tmp = *out;
        tmp.src[2] = nullptr;
        EXPECT_STREQ(add_id_refusal(&tmp), "missing operand");
    }
}

// ---------------------------------------------------------------------------
// Knob: GGML_GAUDI_MUL_MAT_ID parsed once, default ON since h1411, tri-state:
// unset/empty/"1" = ON; exactly "0" = OFF; anything else = ON + one warning.
// ---------------------------------------------------------------------------
TEST(GaudiMoeId, KnobDefaultOnTriStateWarnOnceAndReadOnce) {
    auto clear = [] { env_writer::unsetenv("GGML_GAUDI_MUL_MAT_ID"); };
    clear();
    EXPECT_TRUE(backend_knobs::instance().mul_mat_id());
    EXPECT_TRUE(ggml::gaudi::ops_knobs::instance().mul_mat_id());

    env_writer::setenv("GGML_GAUDI_MUL_MAT_ID", "", 1);
    EXPECT_TRUE(backend_knobs::instance().mul_mat_id());
    EXPECT_TRUE(ggml::gaudi::ops_knobs::instance().mul_mat_id());

    // Exactly "0" is the same-binary opt-out in both tables.
    env_writer::setenv("GGML_GAUDI_MUL_MAT_ID", "0", 1);
    EXPECT_FALSE(backend_knobs::instance().mul_mat_id());
    EXPECT_FALSE(ggml::gaudi::ops_knobs::instance().mul_mat_id());

    env_writer::setenv("GGML_GAUDI_MUL_MAT_ID", "1", 1);
    EXPECT_TRUE(backend_knobs::instance().mul_mat_id());
    EXPECT_TRUE(ggml::gaudi::ops_knobs::instance().mul_mat_id());

    // anything but the exact "0" / "1" tokens is invalid -> stays ON in both
    // tables and the parse flags !ok (the table warns once per process).
    for (const char * v : { "2", "00", "on", "true", " 1", "1 ", "01" }) {
        env_writer::setenv("GGML_GAUDI_MUL_MAT_ID", v, 1);
        EXPECT_TRUE(backend_knobs::instance().mul_mat_id()) << v;
        EXPECT_TRUE(ggml::gaudi::ops_knobs::instance().mul_mat_id()) << v;
        EXPECT_FALSE(knob_parse(v).ok) << v;
        EXPECT_TRUE(knob_parse(v).enabled) << v;
    }
    EXPECT_TRUE(knob_parse(nullptr).enabled);
    EXPECT_TRUE(knob_parse(nullptr).ok);
    EXPECT_TRUE(knob_parse("1").enabled);
    EXPECT_TRUE(knob_parse("1").ok);
    EXPECT_FALSE(knob_parse("0").enabled);
    EXPECT_TRUE(knob_parse("0").ok);
    EXPECT_TRUE(knob_parse("").enabled);
    EXPECT_TRUE(knob_parse("").ok);
    EXPECT_FALSE(knob_parse("bogus").ok);
    EXPECT_TRUE(knob_parse("bogus").enabled);

    // The pure parse function emits nothing; the table load emits exactly one
    // warning per process for an invalid value even though both tables parse
    // the knob (the second and later reloads are silent).
    knob_warn_reset_for_test();
    const std::string quiet = capture_stderr([] { (void) knob_parse("2"); });
    EXPECT_EQ(count_substr(quiet, "ignoring GGML_GAUDI_MUL_MAT_ID"), 0u) << quiet;
    const std::string first = capture_stderr([] { env_writer::setenv("GGML_GAUDI_MUL_MAT_ID", "bogus", 1); });
    EXPECT_EQ(count_substr(first, "ignoring GGML_GAUDI_MUL_MAT_ID=\"bogus\""), 1u) << first;
    EXPECT_NE(first.find("MoE MUL_MAT_ID/ADD_ID stays on"), std::string::npos) << first;
    const std::string second = capture_stderr([] { env_writer::setenv("GGML_GAUDI_MUL_MAT_ID", "2", 1); });
    EXPECT_EQ(count_substr(second, "ignoring GGML_GAUDI_MUL_MAT_ID"), 0u) << second;

    // parse-once: a raw environment change behind the tables is invisible
    // until a reset (params::reset in tests; production has no reset).
    env_writer::setenv("GGML_GAUDI_MUL_MAT_ID", "0", 1);
    ASSERT_FALSE(backend_knobs::instance().mul_mat_id());
    ASSERT_FALSE(ggml::gaudi::ops_knobs::instance().mul_mat_id());
    raw_env::set("GGML_GAUDI_MUL_MAT_ID", "1");
    EXPECT_FALSE(backend_knobs::instance().mul_mat_id());
    EXPECT_FALSE(ggml::gaudi::ops_knobs::instance().mul_mat_id());
    env_writer::setenv("GGML_GAUDI_MUL_MAT_ID", "1", 1);
    ASSERT_TRUE(backend_knobs::instance().mul_mat_id());
    ASSERT_TRUE(ggml::gaudi::ops_knobs::instance().mul_mat_id());
    raw_env::set("GGML_GAUDI_MUL_MAT_ID", "0");
    EXPECT_TRUE(backend_knobs::instance().mul_mat_id());
    EXPECT_TRUE(ggml::gaudi::ops_knobs::instance().mul_mat_id());
    clear();
    EXPECT_TRUE(backend_knobs::instance().mul_mat_id());
    EXPECT_TRUE(ggml::gaudi::ops_knobs::instance().mul_mat_id());
}

// ---------------------------------------------------------------------------
// 3-D FP8 expert-weight plane contract (h1407 Item 2 builds it)
// ---------------------------------------------------------------------------
TEST(GaudiMoeId, ExpertPlaneContractAndPerExpertRuleA) {
    using namespace ggml::gaudi::fp8;
    const int64_t n_as = 3, N = 5, K = 7, m_v = 9;  // m_v base rows > view N

    const expert_plane_contract pc = expert_plane_contract_of(n_as, N, K);
    EXPECT_EQ(pc.n_as, 3u);
    EXPECT_EQ(pc.mme_expert_bytes, (size_t) N * K);
    EXPECT_EQ(pc.row_mult_expert, (size_t) N);
    EXPECT_EQ(pc.tpc_expert_bytes, tpc_plane_bytes((uint32_t) N, (uint32_t) K));
    EXPECT_EQ(pc.mme_bytes(), (size_t) n_as * N * K);
    EXPECT_EQ(pc.row_mult_floats(), (size_t) n_as * N);
    EXPECT_EQ(pc.tpc_bytes(), (size_t) n_as * tpc_plane_bytes((uint32_t) N, (uint32_t) K));
    EXPECT_EQ(expert_plane_contract_of(0, N, K).mme_bytes(), (size_t) 0);

    ctx_guard      g(32);
    ggml_context * ctx = g.ctx;
    ggml_tensor *  base = ggml_new_tensor_3d(ctx, GGML_TYPE_F8_E4M3, K, m_v, n_as);
    ggml_tensor *  as   = ggml_view_3d(ctx, base, K, N, n_as, base->nb[1], base->nb[2], 0);
    EXPECT_EQ(expert_slice_offset(as, 0), (size_t) 0);
    EXPECT_EQ(expert_slice_offset(as, 1), (size_t) K * m_v);
    EXPECT_EQ(expert_slice_offset(as, 2), (size_t) 2 * K * m_v);
    EXPECT_GT(expert_slice_offset(as, 1), (size_t) N * K);

    // OCP byte image of the view: expert e row n at e*nb[2] + n*K; padding
    // rows (N..m_v-1) carry 0x7F (an OCP NaN code) and must never be read or
    // mapped. Rows requiring the rule-A remap: expert 0 row 2 only.
    std::vector<uint8_t> ocp((size_t) n_as * (size_t) K * (size_t) m_v, 0x7F);
    for (int64_t e = 0; e < n_as; ++e) {
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t k = 0; k < K; ++k) {
                uint8_t code = (uint8_t) ((e * 31 + n * 13 + k * 7) & 0x7F);
                if (((code >> 3) & 0x0F) == 0x0F) {
                    code = (uint8_t) (0x40 | (code & 7));  // e = 8: never a remap
                }
                if (e == 0 && n == 2 && k == 0) {
                    code = 0x7E;  // e = 15 finite OCP code -> rule A remap
                }
                ocp[(size_t) e * K * m_v + (size_t) n * K + k] = code;
            }
        }
    }

    // Build per-expert mapped images and row_mult exactly as the contract
    // says, reading each slice through the m_v stride.
    std::vector<uint8_t> plane(pc.mme_bytes(), 0xA5);
    std::vector<float>   row_mult(pc.row_mult_floats(), -1.0f);
    for (int64_t e = 0; e < n_as; ++e) {
        const uint8_t * src = ocp.data() + expert_slice_offset(as, e);
        uint8_t *       dst = plane.data() + (size_t) e * pc.mme_expert_bytes;
        float *         rm  = row_mult.data() + (size_t) e * pc.row_mult_expert;
        const uint32_t  remapped = map_weight_rows(src, (uint32_t) N, (uint32_t) K, dst, rm);
        EXPECT_EQ(remapped, e == 0 ? 1u : 0u) << "expert " << e;
    }
    // Values: every mapped byte is identity or the rule-A map of the slice;
    // remapped expert 1 row 2 has row_mult 2, all others 1; no padding byte
    // (0x7F) leaked into the plane.
    for (int64_t e = 0; e < n_as; ++e) {
        for (int64_t n = 0; n < N; ++n) {
            const bool need = (e == 0 && n == 2);
            EXPECT_EQ(row_mult[(size_t) e * N + n], need ? 2.0f : 1.0f) << "e=" << e << " n=" << n;
            for (int64_t k = 0; k < K; ++k) {
                const uint8_t orig = ocp[(size_t) e * K * m_v + (size_t) n * K + k];
                const uint8_t got  = plane[(size_t) e * N * K + (size_t) n * K + k];
                EXPECT_EQ(got, need ? map_rule_a(orig) : orig) << "e=" << e << " n=" << n << " k=" << k;
            }
        }
    }
    // The TPC image of the mapped plane follows the h1404 geometry per expert.
    std::vector<uint8_t> tpc(pc.tpc_bytes(), 0xA5);
    for (int64_t e = 0; e < n_as; ++e) {
        map_tpc_plane(plane.data() + (size_t) e * N * K, (uint32_t) N, (uint32_t) K,
                      tpc.data() + (size_t) e * pc.tpc_expert_bytes);
    }
    // k = 0, row 1 of expert 0: TPC byte (k0, row1) holds mapped row 1 byte 0;
    // the padded rows N..255 are zero.
    EXPECT_EQ(tpc[tpc_row_position(1)], plane[(size_t) 1 * K + 0]);
    EXPECT_EQ(tpc[tpc_row_position((uint32_t) N)], (uint8_t) 0);

    // Planted wrong expert stride (ignoring m_v: e*N*K instead of e*nb[2]):
    // reads padding 0x7F bytes / the wrong expert and must be detected.
    size_t plant_bad = 0;
    for (int64_t e = 1; e < n_as; ++e) {
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t k = 0; k < K; ++k) {
                const uint8_t want = plane[(size_t) e * N * K + (size_t) n * K + k];
                const uint8_t got  = ocp[(size_t) e * N * K + (size_t) n * K + k];
                if (got != want) {
                    ++plant_bad;
                }
            }
        }
    }
    EXPECT_GT(plant_bad, 0u) << "a compact expert stride (ignoring m_v) must be detected";

    // Planted swapped expert order (reverse read) must also be detected.
    size_t swap_bad = 0;
    for (int64_t e = 0; e < n_as; ++e) {
        const int64_t mirror = n_as - 1 - e;
        if (mirror == e) {
            continue;
        }
        for (int64_t n = 0; n < N; ++n) {
            if (row_mult[(size_t) e * N + n] != row_mult[(size_t) mirror * N + n]) {
                ++swap_bad;
            }
        }
    }
    EXPECT_GT(swap_bad, 0u);
}

// ---------------------------------------------------------------------------
// h1407: column helpers and the per-expert chunk planner.
// ---------------------------------------------------------------------------
TEST(GaudiMoeId, ColumnHelpersAndChunkPlanner) {
    // gather reads b column (b_row + b_rows*token); scatter writes dst column
    // slot + n_used*token.
    const row_ref r{ /*slot=*/2, /*token=*/5, /*b_row=*/2 };
    EXPECT_EQ(gather_column(r, 3), 2 + 3 * 5);
    EXPECT_EQ(scatter_row(r, 4), 2 + 4 * 5);
    EXPECT_EQ(add_id_gather_index(-1, 8), 8);
    EXPECT_EQ(add_id_gather_index(0, 8), 0);
    EXPECT_EQ(add_id_gather_index(7, 8), 7);

    // plan_chunks greedy: one chunk when the whole bucket fits; capped chunks
    // otherwise; single-column fallback when nothing multi-column fits.
    {
        const auto one = plan_chunks(17u, [](uint32_t) { return true; });
        ASSERT_EQ(one.size(), 1u);
        EXPECT_EQ(one[0], 17u);
        const auto cap8 = plan_chunks(20u, [](uint32_t c) { return c <= 8u; });
        ASSERT_EQ(cap8.size(), 3u);
        EXPECT_EQ(cap8[0], 8u);
        EXPECT_EQ(cap8[1], 8u);
        EXPECT_EQ(cap8[2], 4u);
        const auto none = plan_chunks(5u, [](uint32_t) { return false; });
        ASSERT_EQ(none.size(), 5u);
        for (uint32_t c : none) {
            EXPECT_EQ(c, 1u);
        }
        // non-monotone fits predicate: only c == 3 fits.
        const auto three = plan_chunks(7u, [](uint32_t c) { return c == 3u; });
        ASSERT_EQ(three.size(), 3u);
        EXPECT_EQ(three[0], 3u);
        EXPECT_EQ(three[1], 3u);
        EXPECT_EQ(three[2], 1u);
    }
    // F8 planner: the 27B 17408x5120 shape at 512 columns is one activation
    // (the h1363/h1403 pin for both fp16/bf16; fp8 shares the generator).
    {
        const auto one = plan_chunks_f8(512u, 17408u, 5120u);
        ASSERT_EQ(one.size(), 1u);
        EXPECT_EQ(one[0], 512u);
    }
    // h1407: the BF16 MME arm (C bf16) accepts the same one-activation shape
    // and emits a descriptor (full-range bf16 outputs).
    {
        const ggml::gaudi::mme::desc_shape sh = { 512, 17408, 5120 };
        EXPECT_TRUE(ggml::gaudi::mme::fits_one_activation(sh, ggml::gaudi::mme::desc_dtype::bf16_c_bf16, true));
        EXPECT_TRUE(ggml::gaudi::mme::fits_one_activation(sh, ggml::gaudi::mme::desc_dtype::bf16, true));
    }
}

// ---------------------------------------------------------------------------
// h1408: quantized expert weights (Item 0)
// ---------------------------------------------------------------------------
TEST(GaudiMoeId, PredicateAdmitsQuantizedExpertWeights) {
    const ggml_type qtypes[] = { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q6_K, GGML_TYPE_Q4_K,
                                 GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS, GGML_TYPE_MXFP4 };
    for (ggml_type wt : qtypes) {
        // K = 256 satisfies both the 32-block and QK_K types; N = 4 has no
        // special alignment, n_as = 4, b broadcast over n_tok.
        {
            mmid_node n(wt, 256, 4, 4, 2, 3, /*b_rows=*/1);
            EXPECT_EQ(mul_mat_id_refusal(n.dst, admit_env{}), nullptr) << ggml_type_name(wt);
        }
        // m_v (padded expert stride) is admitted for quantized types too.
        {
            mmid_node n(wt, 256, 4, 4, 2, 3, /*b_rows=*/1, /*m_v=*/9);
            EXPECT_FALSE(ggml_is_contiguous(n.as));
            EXPECT_EQ(n.as->nb[1], ggml_row_size(wt, 256));
            EXPECT_GT(n.as->nb[2], (size_t) n.as->ne[1] * n.as->nb[1]);
            EXPECT_EQ(mul_mat_id_refusal(n.dst, admit_env{}), nullptr) << ggml_type_name(wt) << " m_v";
        }
        // A placed host-resident quantized weight is refused (the repack reads
        // the device bytes); the device-resident default is admitted.
        {
            mmid_node n(wt, 256, 4, 4, 2, 3, 1);
            admit_env e;
            e.quant_weight_host = true;
            EXPECT_STREQ(mul_mat_id_refusal(n.dst, e), "quantized weight is host-resident");
        }
        // Src1 precision hints: same rule as dense quantized (admitted).
        {
            mmid_node n(wt, 256, 4, 4, 2, 3, 1);
            ASSERT_TRUE(ggml_prec_set_src(n.dst, GGML_PREC_F32, 1));
            EXPECT_EQ(mul_mat_id_refusal(n.dst, admit_env{}), nullptr) << ggml_type_name(wt);
        }
        // Scale-carrying non-F8 weights stay refused.
        {
            mmid_node n(wt, 256, 4, 4, 2, 3, 1, 0, false, false, GGML_TYPE_F32, 2, 0);
            EXPECT_STREQ(mul_mat_id_refusal(n.dst, admit_env{}),
                         "scale-carrying weights are admitted only for F8_E4M3");
        }
    }
    // K alignment: a 32-block type with a non-multiple K is refused; a QK_K
    // type with a 32-aligned but not 256-aligned K is refused.
    {
        mmid_node n(GGML_TYPE_Q4_0, 32, 4, 4, 2, 3, 1);
        ggml_tensor as_bad = *n.as;
        as_bad.ne[0]       = 48;  // not a multiple of 32
        ggml_tensor tmp    = *n.dst;
        tmp.src[0]         = &as_bad;
        EXPECT_STREQ(mul_mat_id_refusal(&tmp, admit_env{}), "quantized weight K is not block aligned");
    }
    {
        mmid_node n(GGML_TYPE_Q4_K, 256, 4, 4, 2, 3, 1);
        ggml_tensor as_bad = *n.as;
        as_bad.ne[0]       = 32;  // 32 divides 32, not 256
        as_bad.nb[1]       = 32 / 32 * 144;
        as_bad.nb[2]       = as_bad.nb[1] * 4;
        ggml_tensor tmp    = *n.dst;
        tmp.src[0]         = &as_bad;
        EXPECT_STREQ(mul_mat_id_refusal(&tmp, admit_env{}), "quantized weight K is not block aligned");
    }
    // Plain F32 expert weights are unaffected by the h1408 additions.
    {
        mmid_node n(GGML_TYPE_F32, 32, 4, 4, 2, 3, 1);
        EXPECT_EQ(mul_mat_id_refusal(n.dst, admit_env{}), nullptr);
    }
}

TEST(GaudiMoeId, QuantizedExpertRepackSpecsAndPlaneBytes) {
    // The packed plane byte formulas per type (the h1408 memory accounting):
    // wq + wd + wm is 0.5625 B/weight for Q4_0 (the model's expert type, N a
    // 256 multiple), 1.0625 for Q8_0, 1.125 for Q6_K, 0.625 for Q4_K, 1.125
    // for Q5_K, 0.625 for IQ4_XS (0.5 B/weight + 4 B per 32), 0.625 for MXFP4.
    struct spec_case {
        ggml_type t;
        uint32_t  k, n, n_pad;
        double    bytes_per_weight;
    };
    const spec_case cases[] = {
        { GGML_TYPE_Q4_0, 2048, 512, 512, 0.5625 },
        { GGML_TYPE_Q8_0, 2048, 512, 512, 1.0625 },
        { GGML_TYPE_Q6_K, 2048, 512, 512, 1.125 },
        { GGML_TYPE_Q4_K, 2048, 512, 512, 0.625 },
        { GGML_TYPE_Q5_K, 2048, 512, 512, 1.125 },
        { GGML_TYPE_IQ4_XS, 2048, 512, 512, 0.625 },
        { GGML_TYPE_MXFP4, 2048, 512, 512, 0.625 },
        // N not a 256 multiple: the plane pads to 512 rows (the expansion).
        { GGML_TYPE_Q4_0, 512, 260, 512, 512.0 / 260.0 * 0.5625 },
    };
    for (const spec_case & c : cases) {
        expert_repack_spec s;
        ASSERT_TRUE(expert_repack_spec_of(c.t, c.k, c.n, &s)) << ggml_type_name(c.t);
        EXPECT_EQ(s.n_pad, c.n_pad) << ggml_type_name(c.t);
        const double bpw = (double) (s.wq_bytes + s.wd_bytes + s.wm_bytes) / ((double) c.n * c.k);
        EXPECT_NEAR(bpw, c.bytes_per_weight, 1e-12) << ggml_type_name(c.t);
    }
    // The real Qwen4 expert shapes: gate/up [K=2048, N=512] and down
    // [K=512, N=2048], 256 experts, 123 expert tensors. N is a 256 multiple so
    // the plane is byte-identical to the GGUF source slice (no expansion);
    // report the totals the record carries.
    {
        expert_repack_spec g, d;
        ASSERT_TRUE(expert_repack_spec_of(GGML_TYPE_Q4_0, 2048, 512, &g));
        ASSERT_TRUE(expert_repack_spec_of(GGML_TYPE_Q4_0, 512, 2048, &d));
        EXPECT_EQ(g.wq_bytes + g.wd_bytes, g.src_bytes);
        EXPECT_EQ(d.wq_bytes + d.wd_bytes, d.src_bytes);
        EXPECT_EQ(g.src_bytes, (size_t) 512 * 64 * 18);
        EXPECT_EQ(d.src_bytes, (size_t) 2048 * 16 * 18);
        // 41 blocks x 3 tensors x 256 experts.
        const size_t total_src = (size_t) 41 * 256 * (2 * g.src_bytes + d.src_bytes);
        // 2 * 41*256 * gate/up + 41*256 * down == 123 tensors of 589,824 B.
        EXPECT_EQ(total_src, (size_t) 123 * 256 * 589824);
    }
    // Refusals: unknown type, zero dims, misaligned K.
    {
        expert_repack_spec s;
        EXPECT_FALSE(expert_repack_spec_of(GGML_TYPE_F32, 2048, 512, &s));
        EXPECT_FALSE(expert_repack_spec_of(GGML_TYPE_Q4_0, 0, 512, &s));
        EXPECT_FALSE(expert_repack_spec_of(GGML_TYPE_Q4_0, 2048, 0, &s));
        EXPECT_FALSE(expert_repack_spec_of(GGML_TYPE_Q4_0, 48, 512, &s));
        EXPECT_FALSE(expert_repack_spec_of(GGML_TYPE_Q4_K, 32, 512, &s));
        EXPECT_TRUE(expert_repack_spec_of(GGML_TYPE_Q4_K, 256, 512, &s));
    }
}



TEST(GaudiMoeSlotQuant, ArenaSpecOffsetsAndViews) {
    using namespace ggml::gaudi;

    // Both fixture projections have the same per-expert plane byte volume
    // (one 256-row-multiple K*N = 1,048,576-element slice): Q4_0 w_q 524,288 B
    // + w_d 65,536 B = 589,824 B per expert.
    moe_slot_quant_arena_spec g;
    ASSERT_TRUE(moe_slot_quant_arena_spec_of(GGML_TYPE_Q4_0, 2048, 512, 256, &g));
    EXPECT_EQ(g.k, 2048u);
    EXPECT_EQ(g.n, 512u);
    EXPECT_EQ(g.n_pad, 512u);
    EXPECT_EQ(g.n_as, 256u);
    EXPECT_EQ(g.nb, 64u);
    EXPECT_EQ(g.src_bytes, 589824u);
    EXPECT_EQ(g.wq_plane_bytes, 524288u);
    EXPECT_EQ(g.wd_plane_elems, 32768u);
    EXPECT_EQ(g.wq_total_bytes, 256ull * 524288ull);
    EXPECT_EQ(g.wd_total_bytes, 256ull * 65536ull);
    EXPECT_EQ(g.wq_total_bytes + g.wd_total_bytes, 256ull * 589824ull);

    moe_slot_quant_arena_spec d;
    ASSERT_TRUE(moe_slot_quant_arena_spec_of(GGML_TYPE_Q4_0, 512, 2048, 256, &d));
    EXPECT_EQ(d.n_pad, 2048u);
    EXPECT_EQ(d.nb, 16u);
    EXPECT_EQ(d.src_bytes, 589824u);
    EXPECT_EQ(d.wq_plane_bytes, g.wq_plane_bytes);
    EXPECT_EQ(d.wd_plane_elems, g.wd_plane_elems);
    EXPECT_EQ(d.wq_total_bytes, g.wq_total_bytes);
    EXPECT_EQ(d.wd_total_bytes, g.wd_total_bytes);

    // slice offsets: expert e at e * plane, last slice ends exactly at the
    // arena total.
    EXPECT_EQ(moe_slot_quant_wq_slice_offset(g, 0), 0ull);
    EXPECT_EQ(moe_slot_quant_wq_slice_offset(g, 1), 524288ull);
    EXPECT_EQ(moe_slot_quant_wq_slice_offset(g, 255), 255ull * 524288ull);
    EXPECT_EQ(moe_slot_quant_wq_slice_offset(g, 255) + g.wq_plane_bytes, g.wq_total_bytes);
    EXPECT_EQ(moe_slot_quant_wd_slice_offset(g, 0), 0ull);
    EXPECT_EQ(moe_slot_quant_wd_slice_offset(g, 1), 32768ull);
    EXPECT_EQ(moe_slot_quant_wd_slice_offset(g, 255), 255ull * 32768ull);
    EXPECT_EQ((moe_slot_quant_wd_slice_offset(g, 255) + g.wd_plane_elems) * 2ull, g.wd_total_bytes);

    // the {plane, n_as} descriptors the slot kernel reads
    const uint64_t            base = 0x100000ull;
    const gaudi_tensor_view   wq   = moe_slot_quant_wq_view(base, g);
    EXPECT_EQ(wq.device_addr, base);
    EXPECT_EQ(wq.element_size, 1u);
    EXPECT_EQ(wq.dims[0], g.wq_plane_bytes);
    EXPECT_EQ(wq.dims[1], g.n_as);
    EXPECT_EQ(wq.dims[2], 0u);
    EXPECT_EQ(wq.strides[0], 1u);
    EXPECT_EQ(wq.strides[1], g.wq_plane_bytes);
    EXPECT_EQ(gaudi_view_span_bytes(wq), g.wq_total_bytes);

    const gaudi_tensor_view wd = moe_slot_quant_wd_view(base + g.wq_total_bytes, g);
    EXPECT_EQ(wd.device_addr, base + g.wq_total_bytes);
    EXPECT_EQ(wd.element_size, 2u);
    EXPECT_EQ(wd.dims[0], g.wd_plane_elems);
    EXPECT_EQ(wd.dims[1], g.n_as);
    EXPECT_EQ(wd.dims[2], 0u);
    EXPECT_EQ(wd.strides[0], 1u);
    EXPECT_EQ(wd.strides[1], g.wd_plane_elems);
    EXPECT_EQ(gaudi_view_span_bytes(wd), g.wd_total_bytes);

    // h1458 Q8_0 sibling: same geometry (N_pad, B, w_d plane) as Q4_0, w_q is
    // one int8 per weight instead of two 4-bit codes. 272 MiB per tensor at
    // either fixture shape (256 experts x 1.0625 MiB): w_q 256 MiB + w_d
    // 16 MiB = 285,212,672 B. Both projections keep the same totals (K*N is
    // the same 1,048,576-element slice).
    moe_slot_quant_arena_spec q8g;
    ASSERT_TRUE(moe_slot_quant_arena_spec_of(GGML_TYPE_Q8_0, 2048, 512, 256, &q8g));
    EXPECT_EQ(q8g.k, 2048u);
    EXPECT_EQ(q8g.n, 512u);
    EXPECT_EQ(q8g.n_pad, 512u);
    EXPECT_EQ(q8g.n_as, 256u);
    EXPECT_EQ(q8g.nb, 64u);
    EXPECT_EQ(q8g.src_bytes, 512u * 64u * 34u);
    EXPECT_EQ(q8g.wq_plane_bytes, 1048576u);  // 512 rows x 2048 int8
    EXPECT_EQ(q8g.wd_plane_elems, 32768u);    // 512 rows x 64 blocks fp16
    EXPECT_EQ(q8g.wq_total_bytes, 256ull * 1048576ull);         // 256 MiB
    EXPECT_EQ(q8g.wd_total_bytes, 256ull * 65536ull);           // 16 MiB
    EXPECT_EQ(q8g.wq_total_bytes + q8g.wd_total_bytes, 256ull * 1114112ull);
    EXPECT_EQ(q8g.wq_total_bytes + q8g.wd_total_bytes, 272ull << 20);  // 272 MiB/tensor

    moe_slot_quant_arena_spec q8d;
    ASSERT_TRUE(moe_slot_quant_arena_spec_of(GGML_TYPE_Q8_0, 512, 2048, 256, &q8d));
    EXPECT_EQ(q8d.n_pad, 2048u);
    EXPECT_EQ(q8d.nb, 16u);
    EXPECT_EQ(q8d.src_bytes, 2048u * 16u * 34u);
    EXPECT_EQ(q8d.wq_plane_bytes, q8g.wq_plane_bytes);
    EXPECT_EQ(q8d.wd_plane_elems, q8g.wd_plane_elems);
    EXPECT_EQ(q8d.wq_total_bytes, q8g.wq_total_bytes);
    EXPECT_EQ(q8d.wd_total_bytes, q8g.wd_total_bytes);

    // the Q8_0 {plane, n_as} descriptors carry the same strides with the wider
    // w_q plane
    const gaudi_tensor_view q8wq = moe_slot_quant_wq_view(base, q8g);
    EXPECT_EQ(q8wq.element_size, 1u);
    EXPECT_EQ(q8wq.dims[0], 1048576u);
    EXPECT_EQ(q8wq.dims[1], 256u);
    EXPECT_EQ(q8wq.strides[0], 1u);
    EXPECT_EQ(q8wq.strides[1], 1048576u);
    EXPECT_EQ(gaudi_view_span_bytes(q8wq), q8g.wq_total_bytes);
    const gaudi_tensor_view q8wd = moe_slot_quant_wd_view(base + q8g.wq_total_bytes, q8g);
    EXPECT_EQ(q8wd.element_size, 2u);
    EXPECT_EQ(q8wd.dims[0], 32768u);
    EXPECT_EQ(q8wd.dims[1], 256u);
    EXPECT_EQ(q8wd.strides[0], 1u);
    EXPECT_EQ(q8wd.strides[1], 32768u);
    EXPECT_EQ(gaudi_view_span_bytes(q8wd), q8g.wd_total_bytes);
    EXPECT_EQ(moe_slot_quant_wq_slice_offset(q8g, 255) + q8g.wq_plane_bytes, q8g.wq_total_bytes);
    EXPECT_EQ(moe_slot_quant_wd_slice_offset(q8g, 255), 255ull * 32768ull);

    // refusals: Q4_0 and Q8_0 only, n_as > 1, K % 32 == 0, N % 256 == 0,
    // and the totals must fit the 32-bit launcher fields.
    moe_slot_quant_arena_spec bad;
    EXPECT_FALSE(moe_slot_quant_arena_spec_of(GGML_TYPE_F32, 2048, 512, 256, &bad));
    EXPECT_FALSE(moe_slot_quant_arena_spec_of(GGML_TYPE_Q4_0, 2048, 512, 1, &bad));
    EXPECT_FALSE(moe_slot_quant_arena_spec_of(GGML_TYPE_Q4_0, 2048, 512, 0, &bad));
    EXPECT_FALSE(moe_slot_quant_arena_spec_of(GGML_TYPE_Q4_0, 2048, 300, 256, &bad));
    EXPECT_FALSE(moe_slot_quant_arena_spec_of(GGML_TYPE_Q4_0, 48, 512, 256, &bad));
    EXPECT_FALSE(moe_slot_quant_arena_spec_of(GGML_TYPE_Q4_0, 0, 512, 256, &bad));
    EXPECT_FALSE(moe_slot_quant_arena_spec_of(GGML_TYPE_Q4_0, 2048, 0, 256, &bad));
    EXPECT_FALSE(moe_slot_quant_arena_spec_of(GGML_TYPE_Q8_0, 2048, 300, 256, &bad));
    EXPECT_FALSE(moe_slot_quant_arena_spec_of(GGML_TYPE_Q8_0, 48, 512, 256, &bad));
    EXPECT_FALSE(moe_slot_quant_arena_spec_of(GGML_TYPE_Q8_0, 2048, 512, 1, &bad));
}

TEST(GaudiMoeSlotQuant, ArenaStateClearsFieldsOnInvalidation) {
    using namespace ggml::gaudi;
    gaudi_tensor_extra ex{};
    ex.moe_slot_arena.entry.fd  = 7;
    ex.moe_slot_arena.entry.src = 0xDEADBEEFull;
    ex.moe_slot_arena.entry.allocs = { repack_alloc{ 0, 0x1000, 0, true, nullptr },
                                       repack_alloc{ 0, 0x2000, 0, true, nullptr } };
    ex.moe_slot_arena.has  = true;
    ex.moe_slot_arena.type = GGML_TYPE_Q8_0;
    ex.moe_slot_arena.k    = 2048;
    ex.moe_slot_arena.n    = 512;
    ex.moe_slot_arena.n_as = 256;

    // The clear() used by gaudi_gemv_repack_forget and gaudi_repack_extra_clear
    // after entry_clear resets the entry and every geometry field, so a stale
    // arena can never pass moe_slot_quant_arena_present.
    ex.moe_slot_arena.clear();
    EXPECT_FALSE(ex.moe_slot_arena.has);
    EXPECT_EQ(ex.moe_slot_arena.type, GGML_TYPE_Q4_0);
    EXPECT_EQ(ex.moe_slot_arena.entry.fd, -1);
    EXPECT_EQ(ex.moe_slot_arena.entry.src, 0ull);
    EXPECT_TRUE(ex.moe_slot_arena.entry.allocs.empty());
    EXPECT_EQ(ex.moe_slot_arena.k, 0u);
    EXPECT_EQ(ex.moe_slot_arena.n, 0u);
    EXPECT_EQ(ex.moe_slot_arena.n_as, 0u);
}

}  // namespace
