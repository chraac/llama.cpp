// test-gaudi-gdn-vplane-twin.cpp — h1484 Lane C: host twin for the default GDN
// recurrence body kernels/gated_delta_net_f32_gaudi2.c after taking its per-row
// v[j] scalar s_f32_ld_g loads off the row loop.
//
// Both real kernel sources are compiled on the host with the TPC intrinsics
// swapped for the scalar 64-lane loops in h1441-host-twin-shim.h under
// -ffp-contract=off:
//   * NEW  : kernels/gated_delta_net_f32_gaudi2.c — one 64-lane tensor load of
//            the block's v row window per item/token + v_broadcast_element_f32
//            per row (rb = r0 & ~63);
//   * OLD  : tests/h1484-gdn-scalar-ref.inc — the verbatim pre-h1484 body
//            (s_f32_ld_g on v per row), the same-binary control.
// Every output float of attn and s_out must match BIT FOR BIT. A second,
// independent double-precision recurrence (the CPU reference of the sim test
// kernels/tests/gated_delta_net_f32_test.cpp) is checked against the NEW arm
// within the sim body's tolerance so the comparison cannot pass vacuously.
//
// Shapes (27B head geometry plus the width/tail contracts):
//   * 27B decode: S_v 128, H_q=H_k 16, H_v 48, T 1, dense rows (head stride
//     128, token stride 10240 = the conv-output view's padded token row);
//   * 27B 3 tokens: the same with T 3 (t > 0 reads/writes s_out; the v load at
//     {rb, h, t} must use the token stride);
//   * 27B padded rows: head stride S_v + 24, T 2 (a wider conv view);
//   * S_v 64 (RP 32; both row blocks share rb = 0): T 1 and T 2, dense and
//     padded rows; head group of one.
//
// Host-only: no card, no backend, no ggml.

#define GAUDI_H1441_HOST_TWIN_CACHE_OPS 1
#include "h1441-host-twin-shim.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define GAUDI_H1441_HOST_TWIN 1

#define main h1484_gdn_vplane_main
#include "../kernels/gated_delta_net_f32_gaudi2.c"
#undef main
#undef GDN_TOKEN
#undef GDN_ROW_BLOCKS

#define main h1484_gdn_scalar_old_main
#include "h1484-gdn-scalar-ref.inc"
#undef main
#undef GDN_TOKEN
#undef GDN_ROW_BLOCKS

namespace {

uint32_t lcg_next(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

float lcg_f32(uint32_t & s) {
    return ((float) ((int) ((lcg_next(s) >> 8) % 2001) - 1000) * 0.001f);  // [-1, 1]
}

uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

h1441_host_tensor make_tensor(float * data, const int dims[5], const int strides[5]) {
    h1441_host_tensor t = {};
    t.data              = data;
    for (int i = 0; i < 5; i++) {
        t.dims[i]    = dims[i];
        t.strides[i] = strides[i];
    }
    t.elem_size = 4;
    return t;
}

struct gdn_shape {
    const char * name;
    int          sv;
    int          hq;
    int          hv;
    int          nt;
    int          pad;  // extra elements between adjacent head rows
};

struct gdn_data {
    int          sv, hq, hv, nt, pad;
    int          head_stride;
    int          token_stride;
    int          q_off, k_off, v_off;
    std::vector<float> qkv;   // one conv-output row per token: q | k | v
    std::vector<float> g;
    std::vector<float> beta;
    std::vector<float> s_in;
};

// Host tensors for the three operands the kernel reads from memory (+ the two
// dense outputs and state), built from gdn_data.
struct gdn_views {
    h1441_host_tensor q, k, v, g, beta, s_in;
};

gdn_views make_views(gdn_data & d) {
    // three descriptors share the single qkv buffer at the graph's offsets
    const int qdims[5]    = { d.sv, d.hq, d.nt > 1 ? d.nt : 0, 0, 0 };
    const int vdims[5]    = { d.sv, d.hv, d.nt > 1 ? d.nt : 0, 0, 0 };
    const int gdims[5]    = { 1, d.hv, d.nt > 1 ? d.nt : 0, 0, 0 };
    const int qstr[5]     = { 1, d.head_stride, d.token_stride, 0, 0 };
    const int gstr[5]     = { 1, 1, d.hv, 0, 0 };
    const int sdims[5]    = { d.sv, d.sv, d.hv, 0, 0 };
    const int sstr[5]     = { 1, d.sv, d.sv * d.sv, 0, 0 };
    gdn_views vw;
    vw.q    = make_tensor(d.qkv.data() + d.q_off, qdims, qstr);
    vw.k    = make_tensor(d.qkv.data() + d.k_off, qdims, qstr);
    vw.v    = make_tensor(d.qkv.data() + d.v_off, vdims, qstr);
    vw.g    = make_tensor(d.g.data(), gdims, gstr);
    vw.beta = make_tensor(d.beta.data(), gdims, gstr);
    vw.s_in = make_tensor(d.s_in.data(), sdims, sstr);
    return vw;
}

// Run one arm on a fresh sentinel output state / attn.
void run_arm(void (*fn)(tensor, tensor, tensor, tensor, tensor, tensor, tensor, tensor, tensor, tensor, tensor),
             gdn_data & d, gdn_views & vw, std::vector<float> & attn, std::vector<float> & s_out) {
    const int adims[5] = { d.sv * d.hv * d.nt, 0, 0, 0, 0 };
    const int astr[5]  = { 1, 0, 0, 0, 0 };
    const int sdims[5] = { d.sv, d.sv, d.hv, 0, 0 };
    const int sstr[5]  = { 1, d.sv, d.sv * d.sv, 0, 0 };
    attn.assign((size_t) d.sv * d.hv * d.nt, -777.0f);
    s_out.assign((size_t) d.sv * d.sv * d.hv, -777.0f);
    h1441_host_tensor t_attn = make_tensor(attn.data(), adims, astr);
    h1441_host_tensor t_sout = make_tensor(s_out.data(), sdims, sstr);

    const int off[5] = { 0, 0, 0, 0, 0 };
    const int sz[5]  = { d.hv * 2, 1, 1, 1, 1 };  // GDN_ROW_BLOCKS = 2
    h1441_host::set_index_space(off, sz);
    fn(&vw.q, &vw.k, &vw.v, &vw.g, &vw.beta, &vw.s_in, &t_attn, &t_sout, nullptr, nullptr, nullptr);
}

void run_case(const gdn_shape & sh) {
    gdn_data d;
    d.sv          = sh.sv;
    d.hq          = sh.hq;
    d.hv          = sh.hv;
    d.nt          = sh.nt;
    d.pad         = sh.pad;
    d.head_stride = sh.sv + sh.pad;
    d.token_stride = (2 * sh.hq + sh.hv) * d.head_stride;
    d.q_off       = 0;
    d.k_off       = sh.hq * d.head_stride;
    d.v_off       = 2 * sh.hq * d.head_stride;

    uint32_t seed = 0x47444E31u ^ (uint32_t) (sh.sv * 131 + sh.hv * 17 + sh.nt * 7 + sh.pad);
    d.qkv.assign((size_t) d.nt * d.token_stride, 0.0f);
    for (int t = 0; t < d.nt; t++) {
        float * row = d.qkv.data() + (size_t) t * d.token_stride;
        for (int h = 0; h < d.hq; h++) {
            for (int j = 0; j < d.sv; j++) {
                row[d.q_off + h * d.head_stride + j] = 0.5f * lcg_f32(seed);
                row[d.k_off + h * d.head_stride + j] = 0.5f * lcg_f32(seed);
            }
        }
        for (int h = 0; h < d.hv; h++) {
            for (int j = 0; j < d.sv; j++) {
                row[d.v_off + h * d.head_stride + j] = 2.0f * lcg_f32(seed);
            }
        }
    }
    d.g.assign((size_t) d.hv * d.nt, 0.0f);
    d.beta.assign((size_t) d.hv * d.nt, 0.0f);
    for (int i = 0; i < d.hv * d.nt; i++) {
        d.g[i]    = -0.5f * (float) (i % 4);  // exp(g) in (0, 1]
        d.beta[i] = 0.25f + 0.75f * (float) (i % 3) / 2.0f;
    }
    d.s_in.assign((size_t) d.sv * d.sv * d.hv, 0.0f);
    for (float & x : d.s_in) {
        x = 1.5f * lcg_f32(seed);
    }

    gdn_views vw = make_views(d);
    std::vector<float> attn_new, s_new, attn_old, s_old;
    run_arm(h1484_gdn_vplane_main, d, vw, attn_new, s_new);
    run_arm(h1484_gdn_scalar_old_main, d, vw, attn_old, s_old);

    // ---- bit-exactness: NEW vs OLD on every output float ----
    size_t attn_bad = 0, state_bad = 0, sentinel = 0;
    for (size_t i = 0; i < attn_new.size(); i++) {
        if (attn_new[i] == -777.0f) {
            sentinel++;
        }
        if (f32_bits(attn_new[i]) != f32_bits(attn_old[i])) {
            attn_bad++;
        }
    }
    for (size_t i = 0; i < s_new.size(); i++) {
        if (s_new[i] == -777.0f) {
            sentinel++;
        }
        if (f32_bits(s_new[i]) != f32_bits(s_old[i])) {
            state_bad++;
        }
    }
    EXPECT_EQ(sentinel, 0u) << sh.name << ": unwritten output elements";
    EXPECT_EQ(attn_bad, 0u) << sh.name << ": attn not bit-exact vs the scalar body";
    EXPECT_EQ(state_bad, 0u) << sh.name << ": state not bit-exact vs the scalar body";

    // ---- independent double-precision reference (non-vacuity) ----
    // st[h*sv*sv + j*sv + i]; attn[j + sv*h + sv*hv*t]
    std::vector<double> st((size_t) d.sv * d.sv * d.hv);
    for (size_t i = 0; i < st.size(); i++) {
        st[i] = (double) d.s_in[i];
    }
    std::vector<double> want((size_t) d.sv * d.hv * d.nt, 0.0);
    const double inv_sqrt = 1.0 / std::sqrt((double) d.sv);
    for (int h = 0; h < d.hv; h++) {
        const int qh = h % d.hq;
        const int kh = h % d.hq;
        for (int t = 0; t < d.nt; t++) {
            const double eg = std::exp((double) d.g[t * d.hv + h]);
            const double bt = (double) d.beta[t * d.hv + h];
            double * sh_p   = st.data() + (size_t) h * d.sv * d.sv;
            for (int i = 0; i < d.sv * d.sv; i++) {
                sh_p[i] *= eg;
            }
            const float * krow = d.qkv.data() + (size_t) t * d.token_stride + d.k_off + (size_t) kh * d.head_stride;
            const float * qrow = d.qkv.data() + (size_t) t * d.token_stride + d.q_off + (size_t) qh * d.head_stride;
            const float * vrow = d.qkv.data() + (size_t) t * d.token_stride + d.v_off + (size_t) h * d.head_stride;
            std::vector<double> dd((size_t) d.sv);
            for (int j = 0; j < d.sv; j++) {
                double dot = 0.0;
                for (int i = 0; i < d.sv; i++) {
                    dot += sh_p[(size_t) j * d.sv + i] * (double) krow[i];
                }
                dd[j] = ((double) vrow[j] - dot) * bt;
                for (int i = 0; i < d.sv; i++) {
                    sh_p[(size_t) j * d.sv + i] += (double) krow[i] * dd[j];
                }
            }
            for (int j = 0; j < d.sv; j++) {
                double dot = 0.0;
                for (int i = 0; i < d.sv; i++) {
                    dot += sh_p[(size_t) j * d.sv + i] * (double) qrow[i];
                }
                want[(size_t) j + (size_t) (h + t * d.hv) * d.sv] = dot * inv_sqrt;
            }
        }
    }
    size_t ref_bad = 0;
    double max_abs = 0.0;
    for (size_t i = 0; i < want.size(); i++) {
        const double diff = std::fabs((double) attn_new[i] - want[i]);
        max_abs           = std::max(max_abs, diff);
        if (diff > 1e-4 * std::fabs(want[i]) + 1e-5) {
            ref_bad++;
        }
    }
    for (size_t i = 0; i < want.size(); i++) {
        const double diff = std::fabs((double) s_new[i] - st[i]);
        if (diff > 1e-4 * std::fabs(st[i]) + 1e-4) {
            ref_bad++;
        }
    }
    std::printf("[H1484 GDN TWIN] shape=%s sv=%d hq=%d hv=%d nt=%d pad=%d values=%zu "
                "attn_mismatches=%zu state_mismatches=%zu unwritten=%zu ref_bad=%zu max_abs=%.3e\n",
                sh.name, d.sv, d.hq, d.hv, d.nt, d.pad, attn_new.size() + s_new.size(), attn_bad,
                state_bad, sentinel, ref_bad, max_abs);
    fflush(stdout);
    EXPECT_EQ(ref_bad, 0u) << sh.name << ": double reference mismatch (max_abs " << max_abs << ")";
}

}  // namespace

// the 27B's head shapes at decode (dense rows; token stride 10240)
TEST(GdnVPlaneTwin, Shape27BDecode) { run_case({ "27b_decode", 128, 16, 48, 1, 0 }); }
// the same head shapes over three tokens (t > 0 uses the token stride)
TEST(GdnVPlaneTwin, Shape27BThreeTokens) { run_case({ "27b_3tok", 128, 16, 48, 3, 0 }); }
// padded head rows: the conv-output view's rows are wider than S_v
TEST(GdnVPlaneTwin, Shape27BPaddedRows) { run_case({ "27b_padded", 128, 16, 48, 2, 24 }); }
// 64-wide state: RP = 32, both row blocks load from rb = 0
TEST(GdnVPlaneTwin, Shape64Decode) { run_case({ "64_decode", 64, 2, 8, 1, 0 }); }
TEST(GdnVPlaneTwin, Shape64TwoTokensPadded) { run_case({ "64_2tok_padded", 64, 2, 8, 2, 24 }); }
// head group of one (q/k rows shared by every v head)
TEST(GdnVPlaneTwin, Shape64GroupOne) { run_case({ "64_group1", 64, 1, 4, 2, 0 }); }
