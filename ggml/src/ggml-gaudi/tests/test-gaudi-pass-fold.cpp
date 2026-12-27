// tests/test-gaudi-pass-fold.cpp — h1369: the L10 prepared-pass key fold, the
// reference fold vs the fast fold, host-side and device-free.
//
// The prepared-pass cache lookup requires the key to stay bit-identical: the
// words are compared word-for-word and the FNV-1a hash selects the candidate.
// Every case drives both ggml::gaudi::gaudi_pass_words (the pre-h1369 body) and
// ggml::gaudi::gaudi_pass_words_fast (the h1369 body) on the same graph and
// pins the full word list, the key, the word classes and the structure key.
// The golden record's key/classes/struct-key literals were derived independently
// from the fold specification (the GGML_OP / GGML_TYPE values in ggml.h).
//
// Also pins the constructor-read knob: GGML_GAUDI_PASS_KEY_FAST is default ON
// since h1385 (unset/empty and every value except exactly "0" are ON; "0" opts
// out).

#include "gaudi-pass-fold.h"
#if !defined(_WIN32)
// knob_env.h's env_writer is POSIX-only; the fold cases above it are portable
// so the MSVC smoke harness can run the differential without it.
#    include "knob_env.h"
#endif

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using namespace ggml::gaudi;

uint64_t fnv_words(const std::vector<uint64_t> & words) {
    uint64_t h = pass_fold_offset;
    for (uint64_t w : words) {
        h = (h ^ w) * pass_fold_prime;
    }
    return h;
}

uint64_t fnv_struct_key(const std::vector<uint64_t> & words, const std::vector<uint8_t> & classes) {
    uint64_t h = pass_fold_offset;
    for (size_t i = 0; i < words.size(); i++) {
        const uint8_t cls = classes[i];
        const bool    volatile_word = cls == PC_DST_VA || cls == PC_SRC_VA || cls == PC_OP_PARAMS;
        h = (h ^ (volatile_word ? 0ull : words[i])) * pass_fold_prime;
    }
    return h;
}

// A graph's tensor storage: sized once so every tensor pointer stays stable
// while sources and nodes are linked.
struct tensor_pool {
    std::vector<ggml_tensor>   pool;
    std::vector<uint8_t>       data;
    std::vector<ggml_tensor *> nodes;
    size_t                     cursor = 0;

    explicit tensor_pool(size_t n) : pool(n), data(n * 64, 0x5a) {}

    ggml_tensor * make(ggml_op op, ggml_type type, uint64_t seed, bool compute = true) {
        ggml_tensor * t = &pool[cursor];
        std::memset(t, 0, sizeof(*t));
        t->op    = op;
        t->type  = type;
        t->flags = compute ? GGML_TENSOR_FLAG_COMPUTE : 0;
        t->data  = data.data() + cursor * 64;
        t->ne[0] = 5120 + (int64_t) (seed % 7);
        t->ne[1] = 1 + (int64_t) (seed % 3);
        t->ne[2] = 1;
        t->ne[3] = 1;
        t->nb[0] = 1 + (seed % 5);
        t->nb[1] = t->nb[0] * (size_t) t->ne[0];
        t->nb[2] = t->nb[1] * (size_t) t->ne[1];
        t->nb[3] = t->nb[2] * (size_t) t->ne[2];
        for (int k = 0; k < GGML_MAX_OP_PARAMS / (int) sizeof(int32_t); k++) {
            t->op_params[k] = (int32_t) (seed * 131 + (uint64_t) k * 7) - (k == 1 ? 1000 : 0);
        }
        cursor++;
        return t;
    }
};

ggml_type type_cycle(int i) {
    switch (i % 5) {
        case 0: return GGML_TYPE_F32;
        case 1: return GGML_TYPE_F16;
        case 2: return GGML_TYPE_Q4_0;
        case 3: return GGML_TYPE_Q8_0;
        default: return GGML_TYPE_Q4_K;
    }
}

// A decode-shaped graph: mixed non-null source counts (including a source in a
// high slot), a skipped op, a non-compute node, a null node entry and an empty
// tensor interleaved.
void build_decode_graph(tensor_pool & g, int n_nodes, int salt, bool with_skipped) {
    for (int i = 0; i < n_nodes; i++) {
        if (with_skipped && i % 6 == 5) {
            g.nodes.push_back(g.make(GGML_OP_RESHAPE, GGML_TYPE_F32, (uint64_t) (salt + i)));
            continue;
        }
        if (with_skipped && i % 7 == 6) {
            g.nodes.push_back(nullptr);
            continue;
        }
        if (with_skipped && i % 8 == 7) {
            ggml_tensor * empty_node = g.make(GGML_OP_ADD, GGML_TYPE_F32, (uint64_t) (salt + i));
            empty_node->ne[3]             = 0;  // ggml_is_empty
            g.nodes.push_back(empty_node);
            continue;
        }
        ggml_tensor * t = g.make((i % 3 == 0) ? GGML_OP_ADD : (i % 3 == 1) ? GGML_OP_MUL_MAT : GGML_OP_MUL,
                                 type_cycle(i + salt), (uint64_t) (salt + i));
        const int nsrc  = 1 + (i + salt) % 3;  // 1..3 non-null sources
        for (int s = 0; s < nsrc; s++) {
            t->src[s] = g.make(GGML_OP_NONE, type_cycle(i + s + 1), (uint64_t) (salt + i * 11 + s));
        }
        if (i % 4 == 0) {
            t->src[GGML_MAX_SRC - 1] = g.make(GGML_OP_NONE, GGML_TYPE_F16, (uint64_t) (salt + i * 13 + 9));
        }
        g.nodes.push_back(t);
    }
    // one node without the COMPUTE flag, when the graph is large enough
    if (with_skipped && n_nodes >= 6) {
        ggml_tensor * nocompute = g.make(GGML_OP_MUL, GGML_TYPE_F32, (uint64_t) (salt + 77), false);
        g.nodes.push_back(nocompute);
    }
}

struct golden_graph {
    tensor_pool * p;
    ggml_tensor * a;
    ggml_tensor * a_src0;
    ggml_tensor * a_src2;
    ggml_tensor * skip;
    ggml_tensor * b;
    ggml_tensor * b_src0;
};

// The address-independent golden record: every data pointer is null (so every
// VA word is 0) and every other folded field is fixed.
golden_graph make_golden(tensor_pool & g) {
    golden_graph r = {};
    r.p            = &g;

    r.a          = g.make(GGML_OP_ADD, GGML_TYPE_F32, 0);
    r.a->data    = nullptr;
    r.a->ne[0]   = 4;
    r.a->ne[1]   = 2;
    r.a->ne[2]   = 1;
    r.a->ne[3]   = 1;
    r.a->nb[0]   = 4;
    r.a->nb[1]   = 16;
    r.a->nb[2]   = 32;
    r.a->nb[3]   = 64;
    r.a->op_params[0] = -1;
    r.a->op_params[1] = std::numeric_limits<int32_t>::min();
    for (int k = 2; k <= 14; k++) {
        r.a->op_params[k] = k - 2;
    }
    r.a->op_params[15] = 0x7f7f7f7f;

    r.a_src0            = g.make(GGML_OP_NONE, GGML_TYPE_Q4_0, 1);
    r.a_src0->data      = nullptr;
    r.a_src0->ne[0]     = 8;
    r.a_src0->ne[1]     = 3;
    r.a_src0->ne[2]     = 1;
    r.a_src0->ne[3]     = 1;
    r.a_src0->nb[0]     = 1;
    r.a_src0->nb[1]     = 8;
    r.a_src0->nb[2]     = 24;
    r.a_src0->nb[3]     = 24;

    r.a_src2        = g.make(GGML_OP_NONE, GGML_TYPE_F16, 2);
    r.a_src2->data  = nullptr;
    r.a_src2->ne[0] = 16;
    r.a_src2->ne[1] = 1;
    r.a_src2->ne[2] = 1;
    r.a_src2->ne[3] = 1;
    r.a_src2->nb[0] = 2;
    r.a_src2->nb[1] = 32;
    r.a_src2->nb[2] = 32;
    r.a_src2->nb[3] = 32;

    r.a->src[0] = r.a_src0;
    r.a->src[2] = r.a_src2;

    r.skip = g.make(GGML_OP_RESHAPE, GGML_TYPE_F32, 3);  // skipped by op

    r.b        = g.make(GGML_OP_MUL_MAT, GGML_TYPE_Q4_K, 4);
    r.b->data  = nullptr;
    r.b->ne[0] = 5120;
    r.b->ne[1] = 1;
    r.b->ne[2] = 1;
    r.b->ne[3] = 1;
    r.b->nb[0] = 1;
    r.b->nb[1] = 5120;
    r.b->nb[2] = 5120;
    r.b->nb[3] = 5120;
    r.b->op_params[0] = 0x11223344;
    r.b->op_params[1] = -5;
    for (int k = 2; k <= 15; k++) {
        r.b->op_params[k] = 4 + k;  // 6..19
    }

    r.b_src0        = g.make(GGML_OP_NONE, GGML_TYPE_Q8_0, 5);
    r.b_src0->data  = nullptr;
    r.b_src0->ne[0] = 5120;
    r.b_src0->ne[1] = 1;
    r.b_src0->ne[2] = 1;
    r.b_src0->ne[3] = 1;
    r.b_src0->nb[0] = 1;
    r.b_src0->nb[1] = 5120;
    r.b_src0->nb[2] = 5120;
    r.b_src0->nb[3] = 5120;

    r.b->src[0] = r.b_src0;
    g.nodes     = { r.a, r.skip, nullptr, r.b };
    return r;
}

void expect_same_fold(const std::vector<ggml_tensor *> & nodes, bool with_diff = true) {
    const ggml_tensor * const * ptr = nodes.empty() ? nullptr : nodes.data();
    const int                   n   = (int) nodes.size();

    std::vector<uint64_t> old_words;
    const uint64_t        old_h = gaudi_pass_words(ptr, n, old_words);

    std::vector<uint64_t> fast_words(37, 0xDEADBEEFCAFEBABEull);  // stale garbage must be overwritten
    const uint64_t        fast_h = gaudi_pass_words_fast(ptr, n, fast_words);

    EXPECT_EQ(old_words, fast_words);
    EXPECT_EQ(old_h, fast_h);
    EXPECT_EQ(old_h, fnv_words(old_words));
    EXPECT_EQ(old_words.size(), gaudi_pass_word_count(ptr, n));
    EXPECT_FALSE(old_words.empty());
    EXPECT_EQ(old_words.back(), pass_fold_term);

    if (!with_diff) {
        return;
    }
    std::vector<uint64_t> old_diag_words;
    std::vector<uint8_t>  old_classes;
    std::vector<uint8_t>  fast_classes(11, 0xEE);
    uint64_t              old_struct = 0;
    uint64_t              fast_struct = 0;
    const uint64_t        old_diag_h =
        gaudi_pass_words(ptr, n, old_diag_words, &old_classes, &old_struct);
    std::vector<uint64_t> fast_diag_words(37, 0xDEADBEEFCAFEBABEull);
    const uint64_t fast_diag_h =
        gaudi_pass_words_fast(ptr, n, fast_diag_words, &fast_classes, &fast_struct);
    EXPECT_EQ(old_diag_h, fast_diag_h);
    EXPECT_EQ(old_diag_h, old_h);
    EXPECT_EQ(fast_diag_words, old_diag_words);
    EXPECT_EQ(old_diag_words, old_words);
    EXPECT_EQ(fast_classes, old_classes);
    EXPECT_EQ(old_classes.size(), old_diag_words.size());
    EXPECT_EQ(old_struct, fast_struct);
    EXPECT_EQ(old_struct, fnv_struct_key(old_diag_words, old_classes));
}

}  // namespace

// An empty graph (and any graph with only skipped nodes) folds to the terminator
// alone; the hash is the pinned terminator-only FNV value.
TEST(GaudiPassFold, EmptyAndAllSkippedGraphsAreTerminatorOnly) {
    std::vector<uint64_t> words;
    const uint64_t        h = gaudi_pass_words(nullptr, 0, words);
    EXPECT_EQ(words, std::vector<uint64_t>{ pass_fold_term });
    EXPECT_EQ(h, 0x27a3eeb23259be90ull);

    std::vector<uint64_t> fast_words;
    const uint64_t        fast_h = gaudi_pass_words_fast(nullptr, 0, fast_words);
    EXPECT_EQ(fast_words, words);
    EXPECT_EQ(fast_h, h);

    // null node, every skipped op, a no-COMPUTE node and an empty tensor
    tensor_pool g(12);
    std::vector<ggml_tensor *> nodes;
    nodes.push_back(nullptr);
    nodes.push_back(g.make(GGML_OP_RESHAPE, GGML_TYPE_F32, 0));
    nodes.push_back(g.make(GGML_OP_TRANSPOSE, GGML_TYPE_F32, 1));
    nodes.push_back(g.make(GGML_OP_VIEW, GGML_TYPE_F16, 2));
    nodes.push_back(g.make(GGML_OP_PERMUTE, GGML_TYPE_F32, 3));
    nodes.push_back(g.make(GGML_OP_NONE, GGML_TYPE_F32, 4));
    nodes.push_back(g.make(GGML_OP_ADD, GGML_TYPE_F32, 5, /*compute=*/false));
    ggml_tensor * empty_node = g.make(GGML_OP_MUL_MAT, GGML_TYPE_Q4_0, 6);
    empty_node->ne[0]        = 0;
    nodes.push_back(empty_node);
    ggml_tensor * empty_node1 = g.make(GGML_OP_MUL_MAT, GGML_TYPE_Q4_0, 7);
    empty_node1->ne[1]        = 0;
    nodes.push_back(empty_node1);

    std::vector<uint64_t> old_words;
    const uint64_t        old_h = gaudi_pass_words(nodes.data(), (int) nodes.size(), old_words);
    std::vector<uint64_t> skipped_words;
    const uint64_t        skipped_h = gaudi_pass_words_fast(nodes.data(), (int) nodes.size(), skipped_words);
    EXPECT_EQ(old_words, std::vector<uint64_t>{ pass_fold_term });
    EXPECT_EQ(old_h, 0x27a3eeb23259be90ull);
    EXPECT_EQ(skipped_words, old_words);
    EXPECT_EQ(skipped_h, old_h);
}

// The golden two-node record, pinned word-for-word and hash-for-hash. The key
// 0x4947e0c212d1ec80, the structure key 0x0f0d5e31d5b4c1e4 and the 102-word
// length come from an independent fold of the same fields.
TEST(GaudiPassFold, GoldenTwoNodeRecordKeyAndStructureKey) {
    tensor_pool  g(8);
    golden_graph r = make_golden(g);

    const ggml_tensor * const * ptr = g.nodes.data();
    const int                   n   = (int) g.nodes.size();

    std::vector<uint64_t> old_words;
    std::vector<uint8_t>  old_classes;
    uint64_t              old_struct = 0;
    const uint64_t        old_h = gaudi_pass_words(ptr, n, old_words, &old_classes, &old_struct);

    std::vector<uint64_t> fast_words;
    std::vector<uint8_t>  fast_classes;
    uint64_t              fast_struct = 0;
    const uint64_t        fast_h = gaudi_pass_words_fast(ptr, n, fast_words, &fast_classes, &fast_struct);

    EXPECT_EQ(old_words.size(), 102u);
    EXPECT_EQ(gaudi_pass_word_count(ptr, n), 102u);
    EXPECT_EQ(old_h, 0x4947e0c212d1ec80ull);
    EXPECT_EQ(old_struct, 0x0f0d5e31d5b4c1e4ull);
    EXPECT_EQ(fast_h, old_h);
    EXPECT_EQ(fast_struct, old_struct);
    EXPECT_EQ(fast_words, old_words);
    EXPECT_EQ(fast_classes, old_classes);
    EXPECT_EQ(fast_h, fnv_words(fast_words));
    EXPECT_EQ(fast_struct, fnv_struct_key(fast_words, fast_classes));

    // the first twelve words: op, dstVA, dstType, dst ne0/nb0/ne1/nb1/ne2/nb2/ne3/nb3
    // and op_params[0] = -1 (zero-extended to 0xffffffff)
    const uint64_t head[12] = { (uint64_t) GGML_OP_ADD, 0, (uint64_t) GGML_TYPE_F32, 4, 4,
                                2,                     16, 1,                     32, 1, 64, 0xffffffffull };
    for (int i = 0; i < 12; i++) {
        ASSERT_EQ(old_words[(size_t) i], head[i]);
    }
    EXPECT_EQ(old_words.back(), pass_fold_term);
    // class order of the head and the terminator
    EXPECT_EQ(old_classes[0], (uint8_t) PC_OP);
    EXPECT_EQ(old_classes[1], (uint8_t) PC_DST_VA);
    EXPECT_EQ(old_classes[2], (uint8_t) PC_DST_TYPE);
    EXPECT_EQ(old_classes[3], (uint8_t) PC_DST_NE);
    EXPECT_EQ(old_classes[4], (uint8_t) PC_DST_NB);
    EXPECT_EQ(old_classes[11], (uint8_t) PC_OP_PARAMS);
    EXPECT_EQ(old_classes.back(), (uint8_t) PC_TERM);
    // the skipped node contributed nothing, and the null source slots are VA=0
    // words only (a.s src[1] and src[3..9] are ten words before b)
    (void) r;
}

// Every folded field mutation changes the key, and the fast fold tracks the
// reference fold on each one (op, dst VA/type/ne/nb/op_params, src VA/type/ne/nb,
// source presence, compute flag).
TEST(GaudiPassFold, FieldMutationsKeepTheFoldsIdentical) {
    tensor_pool  g(8);
    // baseline on the golden record with data pointers made non-null so the VA
    // mutations have a pointer to change
    golden_graph r = make_golden(g);
    r.a->data      = g.data.data();
    r.a_src0->data = g.data.data() + 64;
    r.a_src2->data = g.data.data() + 128;
    r.b->data      = g.data.data() + 192;
    r.b_src0->data = g.data.data() + 256;

    const ggml_tensor * const * ptr = g.nodes.data();
    const int                   n   = (int) g.nodes.size();

    auto fold_both = [&](std::vector<uint64_t> & ref_words) -> bool {
        std::vector<uint64_t> ow;
        const uint64_t        oh = gaudi_pass_words(ptr, n, ow);
        std::vector<uint64_t> fw;
        const uint64_t        fh = gaudi_pass_words_fast(ptr, n, fw);
        ref_words = ow;
        return oh == fh && ow == fw;
    };

    std::vector<uint64_t> base_words;
    ASSERT_TRUE(fold_both(base_words));
    const uint64_t base_h = fnv_words(base_words);

    auto check_changed = [&](const char * what) {
        std::vector<uint64_t> words;
        const bool            same = fold_both(words);
        EXPECT_TRUE(same);
        EXPECT_NE(fnv_words(words), base_h);
        (void) what;
    };

    ggml_tensor * saved = r.a;
    r.a->op             = GGML_OP_MUL;
    check_changed("dst op");
    r.a->op = saved->op;

    auto * saved_data = r.a->data;
    r.a->data         = g.data.data() + 512;
    check_changed("dst VA");
    r.a->data = saved_data;

    const ggml_type saved_type = r.a->type;
    r.a->type                  = GGML_TYPE_F16;
    check_changed("dst type");
    r.a->type = saved_type;

    const int64_t saved_ne = r.a->ne[0];
    r.a->ne[0]             = saved_ne + 1;
    check_changed("dst ne");
    r.a->ne[0] = saved_ne;

    const size_t saved_nb = r.a->nb[2];
    r.a->nb[2]            = saved_nb + 1;
    check_changed("dst nb");
    r.a->nb[2] = saved_nb;

    const int32_t saved_param = r.a->op_params[15];
    r.a->op_params[15]        = saved_param + 1;
    check_changed("op_params");
    r.a->op_params[15] = saved_param;

    auto * saved_src_data = r.a_src0->data;
    r.a_src0->data        = g.data.data() + 576;
    check_changed("src VA");
    r.a_src0->data = saved_src_data;

    const ggml_type saved_src_type = r.a_src0->type;
    r.a_src0->type                 = GGML_TYPE_Q8_0;
    check_changed("src type");
    r.a_src0->type = saved_src_type;

    const int64_t saved_src_ne = r.a_src0->ne[0];
    r.a_src0->ne[0]            = saved_src_ne + 1;
    check_changed("src ne");
    r.a_src0->ne[0] = saved_src_ne;

    const size_t saved_src_nb = r.a_src0->nb[3];
    r.a_src0->nb[3]           = saved_src_nb + 1;
    check_changed("src nb");
    r.a_src0->nb[3] = saved_src_nb;

    r.a->src[1] = r.a_src2;  // a previously-null source slot becomes non-null
    std::vector<uint64_t> src1_words;
    EXPECT_TRUE(fold_both(src1_words));
    EXPECT_EQ(src1_words.size(), base_words.size() + 9u);
    EXPECT_NE(fnv_words(src1_words), base_h);
    r.a->src[1] = nullptr;

    r.a->flags &= ~GGML_TENSOR_FLAG_COMPUTE;  // node skipped entirely
    std::vector<uint64_t> skipped_words;
    EXPECT_TRUE(fold_both(skipped_words));
    EXPECT_EQ(skipped_words.size(), base_words.size() - 55u);
    r.a->flags |= GGML_TENSOR_FLAG_COMPUTE;
}

// The decode shapes: an average-sized (7-node) graph and a 13-node graph, with
// skipped nodes/sources interleaved. Also pins scratch reuse across changing
// graph sizes and both diagnostic-argument subsets.
TEST(GaudiPassFold, DecodeShapeGraphsDifferentialAndScratchReuse) {
    tensor_pool g7(7 * 8 + 32);
    build_decode_graph(g7, 7, 0, /*with_skipped=*/true);
    tensor_pool g13(13 * 8 + 32);
    build_decode_graph(g13, 13, 3, /*with_skipped=*/true);

    expect_same_fold(g7.nodes);
    expect_same_fold(g13.nodes);

    // the constructed shapes carry the intended word scale (340 words around a
    // 6.6-node graph, ~670 around 13 nodes), and the exact count agrees
    std::vector<uint64_t> ref7;
    std::vector<uint64_t> ref13;
    const uint64_t        h7  = gaudi_pass_words(g7.nodes.data(), (int) g7.nodes.size(), ref7);
    const uint64_t        h13 = gaudi_pass_words(g13.nodes.data(), (int) g13.nodes.size(), ref13);
    EXPECT_EQ(ref7.size(), gaudi_pass_word_count(g7.nodes.data(), (int) g7.nodes.size()));
    EXPECT_EQ(ref13.size(), gaudi_pass_word_count(g13.nodes.data(), (int) g13.nodes.size()));
    EXPECT_GT(ref7.size(), 200u);
    EXPECT_GT(ref13.size(), 400u);
    EXPECT_LT(ref7.size(), ref13.size());

    // one scratch vector, alternating graph sizes: the fast fold overwrites and
    // resizes exactly, leaving no stale tail
    std::vector<uint64_t> scratch;
    EXPECT_EQ(gaudi_pass_words_fast(g13.nodes.data(), (int) g13.nodes.size(), scratch), h13);
    EXPECT_EQ(scratch, ref13);
    EXPECT_EQ(gaudi_pass_words_fast(g7.nodes.data(), (int) g7.nodes.size(), scratch), h7);
    EXPECT_EQ(scratch, ref7);
    EXPECT_EQ(gaudi_pass_words_fast(g13.nodes.data(), (int) g13.nodes.size(), scratch), h13);
    EXPECT_EQ(scratch, ref13);

    // diagnostic subsets: classes only (struct_key untouched), struct_key only
    // (classes untouched)
    {
        std::vector<uint8_t> old_cls;
        std::vector<uint8_t> fast_cls;
        const uint64_t oh = gaudi_pass_words(g13.nodes.data(), (int) g13.nodes.size(), ref13);
        const uint64_t fh =
            gaudi_pass_words_fast(g13.nodes.data(), (int) g13.nodes.size(), scratch, &fast_cls, nullptr);
        std::vector<uint64_t> ref_words;
        const uint64_t oh2 = gaudi_pass_words(g13.nodes.data(), (int) g13.nodes.size(), ref_words, &old_cls,
                                              nullptr);
        EXPECT_EQ(oh2, oh);
        EXPECT_EQ(fh, oh);
        EXPECT_EQ(fast_cls, old_cls);
        EXPECT_EQ(fast_cls.size(), ref_words.size());

        uint64_t old_sk = 0;
        uint64_t fast_sk = 0;
        std::vector<uint64_t> ref_words2;
        const uint64_t oh3 = gaudi_pass_words(g13.nodes.data(), (int) g13.nodes.size(), ref_words2, nullptr,
                                              &old_sk);
        const uint64_t fh3 = gaudi_pass_words_fast(g13.nodes.data(), (int) g13.nodes.size(), scratch, nullptr,
                                                   &fast_sk);
        EXPECT_EQ(oh3, oh);
        EXPECT_EQ(fh3, oh);
        EXPECT_EQ(old_sk, fast_sk);
    }
}

// h1406: L10 content-dependence rule for MoE MUL_MAT_ID. The prepared-pass
// fold is content-blind (it folds metadata/addresses, never tensor contents),
// so a graph containing a dispatched MUL_MAT_ID must neither replay nor store
// a pass: its host-grouped launch list is a function of the ids VALUES.
// Dense graphs keep their keys (the golden record is untouched) and their
// store decision.
TEST(GaudiPassFold, ContentDependentMulMatIdRefusesStoreAndReplay) {
    using namespace ggml::gaudi;

    // The refusal class is the pinned h1406 value and is distinct from FILL.
    EXPECT_EQ((int) pass_cache_refused_moe_ids, 5);
    EXPECT_NE((int) pass_cache_refused_moe_ids, (int) pass_cache_refused_fill);
    EXPECT_NE((int) pass_cache_refused_moe_ids, (int) pass_cache_refused_holds);

    tensor_pool g(16);
    ggml_tensor * mat = g.make(GGML_OP_MUL_MAT, GGML_TYPE_F32, 1);
    ggml_tensor * add = g.make(GGML_OP_ADD, GGML_TYPE_F32, 2);
    ggml_tensor * ids = g.make(GGML_OP_NONE, GGML_TYPE_I32, 3);
    ggml_tensor * moe = g.make(GGML_OP_MUL_MAT_ID, GGML_TYPE_F32, 4);
    moe->src[0] = g.make(GGML_OP_NONE, GGML_TYPE_Q4_0, 5);
    moe->src[1] = g.make(GGML_OP_NONE, GGML_TYPE_F32, 6);
    moe->src[2] = ids;
    ids->data   = g.data.data() + 9 * 64;

    // Dense graph: not content-dependent; the store decision is unchanged and
    // the golden key is byte-for-byte the pre-h1406 literal.
    {
        std::vector<ggml_tensor *> nodes = { mat, add };
        EXPECT_FALSE(gaudi_pass_graph_content_dependent(nodes.data(), (int) nodes.size()));
        EXPECT_EQ(gaudi_pass_store_refusal(false, true, false, false, false, false), 0);
        EXPECT_EQ(gaudi_pass_store_refusal(false, true, false, true, false, false),
                  (int) pass_cache_refused_holds);
        EXPECT_EQ(gaudi_pass_store_refusal(true, false, false, false, false, false),
                  (int) pass_cache_refused_fill);
        EXPECT_EQ(gaudi_pass_store_refusal(true, true, true, false, false, false),
                  (int) pass_cache_refused_fill);

        tensor_pool  gd(8);
        golden_graph r = make_golden(gd);
        EXPECT_FALSE(gaudi_pass_graph_content_dependent(gd.nodes.data(), (int) gd.nodes.size()));
        std::vector<uint64_t> words;
        const uint64_t h = gaudi_pass_words(gd.nodes.data(), (int) gd.nodes.size(), words);
        EXPECT_EQ(h, 0x4947e0c212d1ec80ull);
        EXPECT_EQ(words.size(), 102u);
        (void) r;
    }

    // A graph with a dispatched MUL_MAT_ID is content-dependent and refuses
    // with moe_ids; the refusal wins over a fill/hold refusal.
    {
        std::vector<ggml_tensor *> nodes = { mat, moe, add };
        EXPECT_TRUE(gaudi_pass_graph_content_dependent(nodes.data(), (int) nodes.size()));
        EXPECT_EQ(gaudi_pass_store_refusal(false, true, false, false, true, false),
                  (int) pass_cache_refused_moe_ids);
        EXPECT_EQ(gaudi_pass_store_refusal(true, false, true, true, true, false),
                  (int) pass_cache_refused_moe_ids);
    }

    // h1446: a graph whose build read the per-token cast cache is refused even
    // when nothing else would refuse it (its pass has no cast chunk, so a
    // replay on a later token would read the old token's plane). The earlier
    // refusals keep winning.
    {
        EXPECT_EQ(gaudi_pass_store_refusal(false, true, false, false, false, true),
                  (int) pass_cache_refused_token_cache);
        EXPECT_EQ(gaudi_pass_store_refusal(true, false, false, false, false, true),
                  (int) pass_cache_refused_fill);
        EXPECT_EQ(gaudi_pass_store_refusal(false, true, false, true, false, true),
                  (int) pass_cache_refused_holds);
        EXPECT_EQ(gaudi_pass_store_refusal(false, true, false, false, true, true),
                  (int) pass_cache_refused_moe_ids);
    }

    // h1407: ADD_ID is host-grouped too (its gather table depends on the ids
    // values), so a dispatched ADD_ID is content-dependent as well.
    {
        ggml_tensor * add_id = g.make(GGML_OP_ADD_ID, GGML_TYPE_F32, 10);
        add_id->src[0]       = g.make(GGML_OP_NONE, GGML_TYPE_F32, 11);
        add_id->src[1]       = g.make(GGML_OP_NONE, GGML_TYPE_F32, 12);
        add_id->src[2]       = ids;
        std::vector<ggml_tensor *> nodes = { mat, add_id, add };
        EXPECT_TRUE(gaudi_pass_graph_content_dependent(nodes.data(), (int) nodes.size()));
        ggml_tensor * nocompute_add = g.make(GGML_OP_ADD_ID, GGML_TYPE_F32, 13, /*compute=*/false);
        std::vector<ggml_tensor *> dense = { mat, nocompute_add, add };
        EXPECT_FALSE(gaudi_pass_graph_content_dependent(dense.data(), (int) dense.size()));
    }

    // The same graph with skipped/absent MUL_MAT_ID nodes is dense:
    // a no-COMPUTE node, an empty node, or a metadata VIEW is not dispatched
    // and must not trigger the rule.
    {
        ggml_tensor * nocompute = g.make(GGML_OP_MUL_MAT_ID, GGML_TYPE_F32, 7, /*compute=*/false);
        ggml_tensor * empty     = g.make(GGML_OP_MUL_MAT_ID, GGML_TYPE_F32, 8);
        empty->ne[3]            = 0;
        ggml_tensor * view      = g.make(GGML_OP_VIEW, GGML_TYPE_F32, 9);
        std::vector<ggml_tensor *> nodes = { mat, nullptr, nocompute, empty, view, add };
        EXPECT_FALSE(gaudi_pass_graph_content_dependent(nodes.data(), (int) nodes.size()));
        EXPECT_EQ(gaudi_pass_store_refusal(false, true, false, false, false, false), 0);
        EXPECT_FALSE(gaudi_pass_graph_content_dependent(nullptr, 5));
    }

    // Planted fault: a storage rule not keyed to the op would store the MoE
    // graph. Mutating the node to MUL_MAT flips the predicate (and the fold's
    // key, since the op word changes); it must be the op that decides.
    {
        std::vector<ggml_tensor *> nodes = { mat, moe, add };
        const ggml_op saved = moe->op;
        moe->op             = GGML_OP_MUL_MAT;
        EXPECT_FALSE(gaudi_pass_graph_content_dependent(nodes.data(), (int) nodes.size()));
        moe->op = saved;
        EXPECT_TRUE(gaudi_pass_graph_content_dependent(nodes.data(), (int) nodes.size()));
    }

    // Why the rule is needed: the fold never reads ids contents, so two
    // different routing assignments produce the SAME key and the predicate
    // must refuse the graph regardless.
    {
        std::vector<ggml_tensor *> nodes = { mat, moe, add };
        std::vector<uint64_t> w1, w2;
        const uint64_t h1 = gaudi_pass_words_fast(nodes.data(), (int) nodes.size(), w1);
        const int32_t pattern[] = { 7, 7, 7, 7, 7, 7, 7, 7 };
        std::memcpy(ids->data, pattern, sizeof(pattern));
        const uint64_t h2 = gaudi_pass_words_fast(nodes.data(), (int) nodes.size(), w2);
        EXPECT_EQ(h1, h2);
        EXPECT_EQ(w1, w2);
        EXPECT_TRUE(gaudi_pass_graph_content_dependent(nodes.data(), (int) nodes.size()));
    }
}

// h1450 route C: a MUL_MAT_ID node that takes the static-slot TPC path is
// content-independent (the fused kernel reads the ids on the device), so with
// GGML_GAUDI_MOE_SLOT_TPC on a qualifying graph folds, stores and replays; with
// the knob off the same graph still refuses with moe-ids, and every non-
// qualifying shape stays content-dependent. A pass that read the per-token cast
// cache is still not stored.
#if !defined(_WIN32)
namespace {

using ggml::gaudi::gaudi_tensor_extra;

// A synthetic qualifying MUL_MAT_ID node: F8_E4M3 [K, N, n_as] expert weight
// with the MME expert plane and its row_mult installed on its extra (the two
// allocations every F8 tensor carries; no TPC plane), F32 activation [K,
// b_rows, 1], I32 ids [n_used, 1], dense F32 dst [N, n_used, 1] and the
// fixture's contiguous per-channel-expert weight scale [N, n_as].
struct slot_fixture {
    tensor_pool                     & g;
    ggml_tensor *                     moe = nullptr;
    ggml_tensor *                     w   = nullptr;
    ggml_tensor *                     b   = nullptr;
    ggml_tensor *                     ids = nullptr;
    ggml_tensor *                     sa  = nullptr;
    ggml::gaudi::gaudi_tensor_extra   ex{};

    // gate/up: K = 2048, N = 512, b_rows = 1; down: K = 512, N = 2048,
    // b_rows = 8. n_used = 8, n_as = 256.
    slot_fixture(tensor_pool & pool, int64_t K = 2048, int64_t N = 512, int64_t b_rows = 1)
        : g(pool) {
        constexpr int64_t n_as   = 256;
        constexpr int64_t n_used = 8;
        w          = g.make(GGML_OP_NONE, GGML_TYPE_F8_E4M3, 1);
        w->ne[0]   = K;
        w->ne[1]   = N;
        w->ne[2]   = n_as;
        w->ne[3]   = 1;
        w->nb[0]   = 1;
        w->nb[1]   = (size_t) K;
        w->nb[2]   = (size_t) K * (size_t) N;
        w->nb[3]   = w->nb[2] * (size_t) n_as;
        ex.has_fp8plane         = true;
        ex.fp8plane.src         = (uint64_t) w->data;
        ex.fp8plane.allocs      = { ggml::gaudi::repack_alloc{ 0, 0x1000, 0, false, nullptr },
                                    ggml::gaudi::repack_alloc{ 0, 0x2000, 0, false, nullptr } };
        ex.fp8_plane_n          = (uint32_t) N;
        ex.fp8_plane_k          = (uint32_t) K;
        ex.fp8_plane_n_as       = (uint32_t) n_as;
        w->extra                = &ex;

        b        = g.make(GGML_OP_NONE, GGML_TYPE_F32, 2);
        b->ne[0] = K;
        b->ne[1] = b_rows;
        b->ne[2] = 1;
        b->ne[3] = 1;
        b->nb[0] = 4;
        b->nb[1] = (size_t) K * 4;
        b->nb[2] = b->nb[1] * (size_t) b_rows;
        b->nb[3] = b->nb[2];

        ids        = g.make(GGML_OP_NONE, GGML_TYPE_I32, 3);
        ids->ne[0] = n_used;
        ids->ne[1] = 1;
        ids->ne[2] = 1;
        ids->ne[3] = 1;
        ids->nb[0] = 4;
        ids->nb[1] = (size_t) n_used * 4;
        ids->nb[2] = ids->nb[1];
        ids->nb[3] = ids->nb[1];

        sa        = g.make(GGML_OP_NONE, GGML_TYPE_F32, 4);
        sa->ne[0] = N;
        sa->ne[1] = n_as;
        sa->ne[2] = 1;
        sa->ne[3] = 1;
        sa->nb[0] = 4;
        sa->nb[1] = (size_t) N * 4;
        sa->nb[2] = sa->nb[1] * (size_t) n_as;
        sa->nb[3] = sa->nb[2];

        moe        = g.make(GGML_OP_MUL_MAT_ID, GGML_TYPE_F32, 5);
        moe->ne[0] = N;
        moe->ne[1] = n_used;
        moe->ne[2] = 1;
        moe->ne[3] = 1;
        moe->nb[0] = 4;
        moe->nb[1] = (size_t) N * 4;
        moe->nb[2] = moe->nb[1] * (size_t) n_used;
        moe->nb[3] = moe->nb[2];
        moe->src[0] = w;
        moe->src[1] = b;
        moe->src[2] = ids;
        moe->src[3] = sa;
        moe->src[4] = nullptr;
    }
};

}  // namespace

TEST(GaudiPassFold, SlotTpcMulMatIdFoldsStoresAndReplays) {
    using namespace ggml::gaudi;

    // The knob is default ON (not_zero form): unset and empty are ON, "0" OFF.
    env_writer::unsetenv("GGML_GAUDI_MOE_SLOT_TPC");
    EXPECT_TRUE(backend_knobs::instance().moe_slot_tpc());
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_TPC", "0", 1);
    EXPECT_FALSE(backend_knobs::instance().moe_slot_tpc());
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_TPC", "", 1);
    EXPECT_TRUE(backend_knobs::instance().moe_slot_tpc());

    tensor_pool  g(16);
    slot_fixture f(g);
    ggml_tensor * mat = g.make(GGML_OP_MUL_MAT, GGML_TYPE_F32, 9);
    std::vector<ggml_tensor *> nodes = { mat, f.moe, mat };

    // Knob off ("0"): the same graph still refuses with moe-ids.
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_TPC", "0", 1);
    EXPECT_TRUE(gaudi_pass_graph_content_dependent(nodes.data(), (int) nodes.size()));
    EXPECT_EQ(gaudi_pass_store_refusal(false, true, false, false, true, false),
              (int) pass_cache_refused_moe_ids);
    EXPECT_FALSE(moe_slot_tpc_node(f.moe));

    // Knob on: the qualifying node is content-independent, so the graph folds,
    // stores (refusal 0) and is replayable — the key does not depend on the
    // ids values, so the pass stored for one routing is found for the next.
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_TPC", "1", 1);
    EXPECT_TRUE(backend_knobs::instance().moe_slot_tpc());
    EXPECT_TRUE(moe_slot_tpc_node(f.moe));
    EXPECT_FALSE(gaudi_pass_graph_content_dependent(nodes.data(), (int) nodes.size()));
    EXPECT_EQ(gaudi_pass_store_refusal(false, true, false, false, false, false), 0);

    std::vector<uint64_t> w1, w2;
    const int32_t ids_a[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    const int32_t ids_b[8] = { 200, 199, 198, 197, 196, 195, 194, 193 };
    std::memcpy(f.ids->data, ids_a, sizeof(ids_a));
    const uint64_t h1 = gaudi_pass_words_fast(nodes.data(), (int) nodes.size(), w1);
    std::memcpy(f.ids->data, ids_b, sizeof(ids_b));
    const uint64_t h2 = gaudi_pass_words_fast(nodes.data(), (int) nodes.size(), w2);
    EXPECT_EQ(h1, h2) << "the stored pass key must not depend on the routing";
    EXPECT_EQ(w1, w2);

    // A pass whose build read the per-token cast cache is still not stored,
    // even with every node of the graph content-independent.
    EXPECT_EQ(gaudi_pass_store_refusal(false, true, false, false, false, true),
              (int) pass_cache_refused_token_cache);

    // The down projection's form (b_rows = 8) qualifies too.
    {
        tensor_pool   gd(16);
        slot_fixture  fd(gd, /*K=*/512, /*N=*/2048, /*b_rows=*/8);
        std::vector<ggml_tensor *> dn = { fd.moe };
        EXPECT_TRUE(moe_slot_tpc_node(fd.moe));
        EXPECT_FALSE(gaudi_pass_graph_content_dependent(dn.data(), (int) dn.size()));
    }

    // Every condition of the shared predicate is load-bearing: changing one
    // makes the node content-dependent again (moe-ids refusal).
    auto expect_refused = [&](const char * what) {
        EXPECT_FALSE(moe_slot_tpc_node(f.moe)) << what;
        EXPECT_TRUE(gaudi_pass_graph_content_dependent(nodes.data(), (int) nodes.size())) << what;
        (void) what;
    };
    // 1. not F8_E4M3
    {
        const ggml_type saved = f.w->type;
        f.w->type             = GGML_TYPE_BF16;
        expect_refused("non-F8 weight");
        f.w->type = saved;
    }
    // 2. prefill (n_tok > 1)
    {
        f.b->ne[2] = 2;
        f.ids->ne[1] = 2;
        f.moe->ne[2] = 2;
        expect_refused("prefill n_tok = 2");
        f.b->ne[2] = 1;
        f.ids->ne[1] = 1;
        f.moe->ne[2] = 1;
    }
    // 3. N not a multiple of 256
    {
        const int64_t saved_n = f.w->ne[1];
        f.w->ne[1]            = 300;
        expect_refused("N % 256 != 0");
        f.w->ne[1] = saved_n;
    }
    // 4. the staged (non-contiguous) per-channel-expert weight scale
    {
        const size_t saved_nb0 = f.sa->nb[0];
        f.sa->nb[0]            = 8;
        expect_refused("sa_stage (nb0 != 4)");
        f.sa->nb[0] = saved_nb0;
    }
    // 5. the MME expert plane absent (no plane at all)
    {
        const bool saved = f.ex.has_fp8plane;
        f.ex.has_fp8plane = false;
        expect_refused("plane absent");
        f.ex.has_fp8plane = saved;
    }
    // 5b. the MME plane present but its row_mult vector absent
    {
        const std::vector<ggml::gaudi::repack_alloc> saved = f.ex.fp8plane.allocs;
        f.ex.fp8plane.allocs.resize(1);
        expect_refused("row_mult absent");
        f.ex.fp8plane.allocs = saved;
    }
    // 6. a per-expert input scale cannot be expressed by the kernel's x_scale
    {
        ggml_tensor * sb     = g.make(GGML_OP_NONE, GGML_TYPE_F32, 10);
        sb->ne[0]            = f.w->ne[2];  // [n_as]
        sb->ne[1]            = 1;
        sb->ne[2]            = 1;
        sb->ne[3]            = 1;
        sb->nb[0]            = 4;
        sb->nb[1]            = sb->nb[0] * (size_t) sb->ne[0];
        sb->nb[2]            = sb->nb[1];
        sb->nb[3]            = sb->nb[1];
        f.moe->src[4]        = sb;
        expect_refused("per-expert scale_b");
        f.moe->src[4] = nullptr;
    }
    // 7. the knob off again
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_TPC", "0", 1);
    expect_refused("knob off");

    // The predicate is back to true with the knob on and no mutation left.
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_TPC", "1", 1);
    EXPECT_TRUE(moe_slot_tpc_node(f.moe));
    EXPECT_FALSE(gaudi_pass_graph_content_dependent(nodes.data(), (int) nodes.size()));
    // Unset is the default ON.
    env_writer::unsetenv("GGML_GAUDI_MOE_SLOT_TPC");
    EXPECT_TRUE(moe_slot_tpc_node(f.moe));
    EXPECT_FALSE(gaudi_pass_graph_content_dependent(nodes.data(), (int) nodes.size()));
    (void) gaudi_tensor_extra{};
}


// h1458: the Q4_0 slot predicate is shared by the dispatch and this fold, and
// the default-ON (not_zero) knob. A qualifying Q4_0 slot node (arena
// present) folds/stores/replays; a host-grouped Q4_0 node (knob off, no arena,
// wrong shape/type, scale side tensor) or any other non-qualifying MUL_MAT_ID
// stays content-dependent and is refused with moe-ids.
namespace {

using ggml::gaudi::gaudi_tensor_extra;

struct quant_slot_fixture {
    tensor_pool                   & g;
    ggml_tensor *                   moe = nullptr;
    ggml_tensor *                   w   = nullptr;
    ggml_tensor *                   b   = nullptr;
    ggml_tensor *                   ids = nullptr;
    ggml::gaudi::gaudi_tensor_extra ex{};

    void install_arena(uint64_t base = 0x1000) {
        ex.moe_slot_arena.entry.src = (uint64_t) w->data;
        ex.moe_slot_arena.entry.allocs = {
            ggml::gaudi::repack_alloc{ 0, base, 0, true, nullptr },
            ggml::gaudi::repack_alloc{ 0, base + 0x1000, 0, true, nullptr },
        };
        ex.moe_slot_arena.has  = true;
        ex.moe_slot_arena.type = w->type;
        ex.moe_slot_arena.k    = (uint32_t) w->ne[0];
        ex.moe_slot_arena.n    = (uint32_t) w->ne[1];
        ex.moe_slot_arena.n_as = (uint32_t) w->ne[2];
    }

    quant_slot_fixture(tensor_pool & pool, int64_t K = 2048, int64_t N = 512, int64_t b_rows = 1,
                       ggml_type wtype = GGML_TYPE_Q4_0)
        : g(pool) {
        constexpr int64_t n_as   = 256;
        constexpr int64_t n_used = 8;
        w        = g.make(GGML_OP_NONE, wtype, 1);
        w->ne[0] = K;
        w->ne[1] = N;
        w->ne[2] = n_as;
        w->ne[3] = 1;
        w->nb[0] = ggml_type_size(wtype);
        w->nb[1] = ggml_row_size(wtype, K);
        w->nb[2] = w->nb[1] * (size_t) N;
        w->nb[3] = w->nb[2] * (size_t) n_as;
        install_arena();
        w->extra = &ex;

        b        = g.make(GGML_OP_NONE, GGML_TYPE_F32, 2);
        b->ne[0] = K;
        b->ne[1] = b_rows;
        b->ne[2] = 1;
        b->ne[3] = 1;
        b->nb[0] = 4;
        b->nb[1] = (size_t) K * 4;
        b->nb[2] = b->nb[1] * (size_t) b_rows;
        b->nb[3] = b->nb[2];

        ids        = g.make(GGML_OP_NONE, GGML_TYPE_I32, 3);
        ids->ne[0] = n_used;
        ids->ne[1] = 1;
        ids->ne[2] = 1;
        ids->ne[3] = 1;
        ids->nb[0] = 4;
        ids->nb[1] = (size_t) n_used * 4;
        ids->nb[2] = ids->nb[1];
        ids->nb[3] = ids->nb[1];

        moe        = g.make(GGML_OP_MUL_MAT_ID, GGML_TYPE_F32, 5);
        moe->ne[0] = N;
        moe->ne[1] = n_used;
        moe->ne[2] = 1;
        moe->ne[3] = 1;
        moe->nb[0] = 4;
        moe->nb[1] = (size_t) N * 4;
        moe->nb[2] = moe->nb[1] * (size_t) n_used;
        moe->nb[3] = moe->nb[2];
        moe->src[0] = w;
        moe->src[1] = b;
        moe->src[2] = ids;
        moe->src[3] = nullptr;
        moe->src[4] = nullptr;
    }
};

}  // namespace

TEST(GaudiPassFold, SlotQuantMulMatIdFoldsAndHostGroupedRefused) {
    using namespace ggml::gaudi;

    // Default ON (flagless flip, not_zero form): unset, empty and any value
    // but exactly "0" are ON; the literal "0" is the same-binary opt-out.
    env_writer::unsetenv("GGML_GAUDI_MOE_SLOT_QUANT");
    EXPECT_TRUE(backend_knobs::instance().moe_slot_quant());
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT", "", 1);
    EXPECT_TRUE(backend_knobs::instance().moe_slot_quant());
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT", "0", 1);
    EXPECT_FALSE(backend_knobs::instance().moe_slot_quant());
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT", "1", 1);
    EXPECT_TRUE(backend_knobs::instance().moe_slot_quant());

    tensor_pool  g(16);
    quant_slot_fixture f(g);
    ggml_tensor * mat = g.make(GGML_OP_MUL_MAT, GGML_TYPE_F32, 9);
    std::vector<ggml_tensor *> nodes = { mat, f.moe, mat };

    // Knob off: the host-grouped Q4_0 node is content-dependent (moe-ids).
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT", "0", 1);
    EXPECT_FALSE(moe_slot_quant_node(f.moe));
    EXPECT_TRUE(gaudi_pass_graph_content_dependent(nodes.data(), (int) nodes.size()));
    EXPECT_EQ(gaudi_pass_store_refusal(false, true, false, false, true, false),
              (int) pass_cache_refused_moe_ids);

    // Knob on with the arena present: the slot node is content-independent,
    // stores (refusal 0) and replays; the key does not depend on ids contents.
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT", "1", 1);
    EXPECT_TRUE(moe_slot_quant_node(f.moe));
    EXPECT_FALSE(gaudi_pass_graph_content_dependent(nodes.data(), (int) nodes.size()));
    EXPECT_EQ(gaudi_pass_store_refusal(false, true, false, false, false, false), 0);

    std::vector<uint64_t> w1, w2;
    const int32_t ids_a[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    const int32_t ids_b[8] = { 255, 254, 253, 252, 251, 250, 249, 248 };
    std::memcpy(f.ids->data, ids_a, sizeof(ids_a));
    const uint64_t h1 = gaudi_pass_words_fast(nodes.data(), (int) nodes.size(), w1);
    std::memcpy(f.ids->data, ids_b, sizeof(ids_b));
    const uint64_t h2 = gaudi_pass_words_fast(nodes.data(), (int) nodes.size(), w2);
    EXPECT_EQ(h1, h2);
    EXPECT_EQ(w1, w2);

    // Down projection (K=512, N=2048, b_rows=8) qualifies too.
    {
        tensor_pool        gd(16);
        quant_slot_fixture fd(gd, /*K=*/512, /*N=*/2048, /*b_rows=*/8);
        std::vector<ggml_tensor *> dn = { fd.moe };
        EXPECT_TRUE(moe_slot_quant_node(fd.moe));
        EXPECT_FALSE(gaudi_pass_graph_content_dependent(dn.data(), (int) dn.size()));
    }

    auto expect_refused = [&](const char * what) {
        EXPECT_FALSE(moe_slot_quant_node(f.moe)) << what;
        EXPECT_TRUE(gaudi_pass_graph_content_dependent(nodes.data(), (int) nodes.size())) << what;
    };
    // non-Q4_0 weight type under the Q4 knob alone (Q8_0's own knob is held
    // OFF here)
    {
        env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8", "0", 1);
        const ggml_type saved = f.w->type;
        f.w->type             = GGML_TYPE_Q8_0;
        expect_refused("Q8_0 weight");
        f.w->type = saved;
        env_writer::unsetenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8");
    }
    // N not a 256 multiple
    {
        const int64_t saved = f.w->ne[1];
        f.w->ne[1]          = 300;
        expect_refused("N % 256 != 0");
        f.w->ne[1] = saved;
    }
    // K not 32-aligned
    {
        const int64_t saved = f.w->ne[0];
        f.w->ne[0]          = 48;
        expect_refused("K % 32 != 0");
        f.w->ne[0] = saved;
    }
    // prefill n_tok = 2
    {
        f.b->ne[2] = 2;
        f.ids->ne[1] = 2;
        f.moe->ne[2] = 2;
        expect_refused("prefill n_tok = 2");
        f.b->ne[2] = 1;
        f.ids->ne[1] = 1;
        f.moe->ne[2] = 1;
    }
    // n_used not a multiple of b_rows
    {
        const int64_t saved = f.b->ne[1];
        f.b->ne[1]          = 3;
        expect_refused("n_used % b_rows != 0");
        f.b->ne[1] = saved;
    }
    // non-contiguous b
    {
        const size_t saved = f.b->nb[0];
        f.b->nb[0]         = 8;
        expect_refused("b not contiguous");
        f.b->nb[0] = saved;
    }
    // ids stride not a whole int32
    {
        const size_t saved = f.ids->nb[0];
        f.ids->nb[0]       = 6;
        expect_refused("ids stride not whole int32");
        f.ids->nb[0] = saved;
    }
    // dst shape mismatch
    {
        const int64_t saved = f.moe->ne[1];
        f.moe->ne[1]        = 7;
        expect_refused("dst shape mismatch");
        f.moe->ne[1] = saved;
    }
    // a scale side tensor is not admitted for Q4_0
    {
        ggml_tensor * sa = g.make(GGML_OP_NONE, GGML_TYPE_F32, 10);
        f.moe->src[3]    = sa;
        expect_refused("scale side tensor");
        f.moe->src[3] = nullptr;
    }
    // arena absent (the shipped host-grouped route)
    {
        const bool saved = f.ex.moe_slot_arena.has;
        f.ex.moe_slot_arena.has = false;
        expect_refused("arena absent");
        f.ex.moe_slot_arena.has = saved;
    }
    // arena stale (tensor rewritten at a new VA)
    {
        const uint64_t saved = f.ex.moe_slot_arena.entry.src;
        f.ex.moe_slot_arena.entry.src += 1;
        expect_refused("arena stale src");
        f.ex.moe_slot_arena.entry.src = saved;
    }
    // arena geometry mismatch (built for a different shape)
    {
        const uint32_t saved = f.ex.moe_slot_arena.k;
        f.ex.moe_slot_arena.k = 1024;
        expect_refused("arena geometry mismatch");
        f.ex.moe_slot_arena.k = saved;
    }
    // arena allocation missing
    {
        const std::vector<ggml::gaudi::repack_alloc> saved = f.ex.moe_slot_arena.entry.allocs;
        f.ex.moe_slot_arena.entry.allocs.resize(1);
        expect_refused("arena allocation missing");
        f.ex.moe_slot_arena.entry.allocs = saved;
    }

    // Back to the qualifying state with the knob on, then restore unset
    // (which is ON by default).
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT", "1", 1);
    EXPECT_TRUE(moe_slot_quant_node(f.moe));
    EXPECT_FALSE(gaudi_pass_graph_content_dependent(nodes.data(), (int) nodes.size()));
    env_writer::unsetenv("GGML_GAUDI_MOE_SLOT_QUANT");
    EXPECT_TRUE(moe_slot_quant_node(f.moe));
}

// h1458: the Q4_0 slot dispatch fills the tensor-level arena on demand when
// the shape predicate passes and the weight is device-resident, so a
// decode-only first pass (no prefill) takes the slot path. These host tests
// drive the pure dispatch gate with a fake ensure callback: the on-demand
// fill path, every fallback, and invalidation (clear/stale/geometry/alloc)
// re-entering the fill path.
TEST(GaudiPassFold, SlotQuantOnDemandArenaFillPath) {
    using namespace ggml::gaudi;
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT", "1", 1);
    tensor_pool        g(16);
    quant_slot_fixture f(g);

    // The fixture starts with a valid arena: the dispatch takes the slot path
    // without calling the ensure callback.
    EXPECT_TRUE(moe_slot_quant_shape_ok(f.moe));
    EXPECT_TRUE(moe_slot_quant_arena_present(f.w));
    EXPECT_TRUE(moe_slot_quant_node(f.moe));
    int fill_calls = 0;
    EXPECT_TRUE(moe_slot_quant_dispatch_ready(f.moe, true, true, [&]() {
        fill_calls++;
        return true;
    }));
    EXPECT_EQ(fill_calls, 0);

    // Absent arena: shape still qualifies, the full predicate is false, and the
    // dispatch attempts the on-demand fill exactly once.
    f.ex.moe_slot_arena.clear();
    EXPECT_TRUE(moe_slot_quant_shape_ok(f.moe));
    EXPECT_FALSE(moe_slot_quant_arena_present(f.w));
    EXPECT_FALSE(moe_slot_quant_node(f.moe));
    fill_calls = 0;
    EXPECT_TRUE(moe_slot_quant_dispatch_ready(f.moe, true, true, [&]() {
        fill_calls++;
        f.install_arena(0x4000);
        return true;
    }));
    EXPECT_EQ(fill_calls, 1);
    EXPECT_TRUE(moe_slot_quant_arena_present(f.w));
    EXPECT_TRUE(moe_slot_quant_node(f.moe));

    // Once filled, the next dispatch does not call the fill again.
    fill_calls = 0;
    EXPECT_TRUE(moe_slot_quant_dispatch_ready(f.moe, true, true, [&]() {
        fill_calls++;
        return true;
    }));
    EXPECT_EQ(fill_calls, 0);

    // Down projection (K=512, N=2048) takes the same on-demand path.
    {
        tensor_pool        gd(16);
        quant_slot_fixture fd(gd, /*K=*/512, /*N=*/2048, /*b_rows=*/8);
        fd.ex.moe_slot_arena.clear();
        int calls = 0;
        EXPECT_TRUE(moe_slot_quant_dispatch_ready(fd.moe, true, true, [&]() {
            calls++;
            fd.install_arena(0x6000);
            return true;
        }));
        EXPECT_EQ(calls, 1);
        EXPECT_TRUE(moe_slot_quant_node(fd.moe));
    }
    env_writer::unsetenv("GGML_GAUDI_MOE_SLOT_QUANT");
}

TEST(GaudiPassFold, SlotQuantOnDemandFillFallback) {
    using namespace ggml::gaudi;
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT", "1", 1);
    tensor_pool        g(16);
    quant_slot_fixture f(g);
    f.ex.moe_slot_arena.clear();
    int fill_calls = 0;

    // Not device-resident: no fill attempt, host-grouped fallback.
    EXPECT_FALSE(moe_slot_quant_dispatch_ready(f.moe, true, false, [&]() {
        fill_calls++;
        f.install_arena();
        return true;
    }));
    EXPECT_EQ(fill_calls, 0);
    EXPECT_FALSE(moe_slot_quant_arena_present(f.w));

    // Mock/stub launcher (not real device): no fill attempt.
    EXPECT_FALSE(moe_slot_quant_dispatch_ready(f.moe, false, true, [&]() {
        fill_calls++;
        f.install_arena();
        return true;
    }));
    EXPECT_EQ(fill_calls, 0);
    EXPECT_FALSE(moe_slot_quant_arena_present(f.w));

    // Ensure fails: the dispatch falls back and leaves the arena absent.
    EXPECT_FALSE(moe_slot_quant_dispatch_ready(f.moe, true, true, [&]() {
        fill_calls++;
        return false;
    }));
    EXPECT_EQ(fill_calls, 1);
    EXPECT_FALSE(moe_slot_quant_arena_present(f.w));

    // Ensure reports success but does not install an arena: still fallback.
    EXPECT_FALSE(moe_slot_quant_dispatch_ready(f.moe, true, true, [&]() {
        fill_calls++;
        return true;
    }));
    EXPECT_EQ(fill_calls, 2);
    EXPECT_FALSE(moe_slot_quant_arena_present(f.w));

    // Knob off: shape predicate false, no fill attempt.
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT", "0", 1);
    EXPECT_FALSE(moe_slot_quant_shape_ok(f.moe));
    EXPECT_FALSE(moe_slot_quant_dispatch_ready(f.moe, true, true, [&]() {
        fill_calls++;
        f.install_arena();
        return true;
    }));
    EXPECT_EQ(fill_calls, 2);
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT", "1", 1);

    // Wrong N (not a 256 multiple): no fill attempt.
    const int64_t saved_n = f.w->ne[1];
    f.w->ne[1]            = 300;
    EXPECT_FALSE(moe_slot_quant_shape_ok(f.moe));
    EXPECT_FALSE(moe_slot_quant_dispatch_ready(f.moe, true, true, [&]() {
        fill_calls++;
        f.install_arena();
        return true;
    }));
    EXPECT_EQ(fill_calls, 2);
    f.w->ne[1] = saved_n;
    EXPECT_TRUE(moe_slot_quant_shape_ok(f.moe));

    env_writer::unsetenv("GGML_GAUDI_MOE_SLOT_QUANT");
}

TEST(GaudiPassFold, SlotQuantOnDemandFillAfterInvalidation) {
    using namespace ggml::gaudi;
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT", "1", 1);
    tensor_pool        g(16);
    quant_slot_fixture f(g);
    int fill_calls = 0;

    // Invalidated by forget/extra_clear (state clear) -> fill path re-entered.
    f.ex.moe_slot_arena.clear();
    EXPECT_FALSE(moe_slot_quant_arena_present(f.w));
    EXPECT_FALSE(moe_slot_quant_node(f.moe));
    EXPECT_TRUE(moe_slot_quant_dispatch_ready(f.moe, true, true, [&]() {
        fill_calls++;
        f.install_arena(0x8000);
        return true;
    }));
    EXPECT_EQ(fill_calls, 1);
    EXPECT_TRUE(moe_slot_quant_node(f.moe));

    // Stale source VA (tensor rewritten) -> arena not present -> fill path.
    f.ex.moe_slot_arena.entry.src += 4;
    EXPECT_FALSE(moe_slot_quant_arena_present(f.w));
    EXPECT_FALSE(moe_slot_quant_node(f.moe));
    EXPECT_TRUE(moe_slot_quant_dispatch_ready(f.moe, true, true, [&]() {
        fill_calls++;
        f.install_arena(0x9000);
        return true;
    }));
    EXPECT_EQ(fill_calls, 2);
    EXPECT_TRUE(moe_slot_quant_node(f.moe));

    // Geometry mismatch -> arena not present -> fill path.
    f.ex.moe_slot_arena.k = 1024;
    EXPECT_FALSE(moe_slot_quant_arena_present(f.w));
    EXPECT_TRUE(moe_slot_quant_dispatch_ready(f.moe, true, true, [&]() {
        fill_calls++;
        f.install_arena(0xA000);
        return true;
    }));
    EXPECT_EQ(fill_calls, 3);
    EXPECT_TRUE(moe_slot_quant_node(f.moe));

    // Missing allocation -> arena not present -> fill path.
    f.ex.moe_slot_arena.entry.allocs.resize(1);
    EXPECT_FALSE(moe_slot_quant_arena_present(f.w));
    EXPECT_TRUE(moe_slot_quant_dispatch_ready(f.moe, true, true, [&]() {
        fill_calls++;
        f.install_arena(0xB000);
        return true;
    }));
    EXPECT_EQ(fill_calls, 4);
    EXPECT_TRUE(moe_slot_quant_node(f.moe));

    env_writer::unsetenv("GGML_GAUDI_MOE_SLOT_QUANT");
}

// h1458: the Q8_0 sibling of the quantized slot predicate. Knob
// GGML_GAUDI_MOE_SLOT_QUANT_Q8 (default ON since the flagless flip; unset,
// empty and any value but exactly "0" are ON, "0" is the opt-out), the same
// shared predicate (moe_slot_quant_node) the fold and the dispatch call,
// independent of the Q4_0 knob. A qualifying Q8_0 slot node (arena present)
// folds/stores/replays; the Q4_0 knob alone never admits it.
TEST(GaudiPassFold, SlotQuantQ8MulMatIdFoldsAndHostGroupedRefused) {
    using namespace ggml::gaudi;

    // not_zero form: unset, empty and any value but exactly "0" are ON;
    // exactly "0" is OFF.
    env_writer::unsetenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8");
    EXPECT_TRUE(backend_knobs::instance().moe_slot_quant_q8()) << "unset defaults ON";
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8", "", 1);
    EXPECT_TRUE(backend_knobs::instance().moe_slot_quant_q8()) << "empty is ON";
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8", "0", 1);
    EXPECT_FALSE(backend_knobs::instance().moe_slot_quant_q8()) << "\"0\" is OFF";
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8", "1", 1);
    EXPECT_TRUE(backend_knobs::instance().moe_slot_quant_q8()) << "\"1\" is ON";

    tensor_pool  g(16);
    quant_slot_fixture f(g, /*K=*/2048, /*N=*/512, /*b_rows=*/1, GGML_TYPE_Q8_0);
    ggml_tensor * mat = g.make(GGML_OP_MUL_MAT, GGML_TYPE_F32, 9);
    std::vector<ggml_tensor *> nodes = { mat, f.moe, mat };

    // Default unset: the Q8_0 node folds/stores/replays.
    env_writer::unsetenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8");
    EXPECT_TRUE(moe_slot_quant_node(f.moe));
    EXPECT_FALSE(gaudi_pass_graph_content_dependent(nodes.data(), (int) nodes.size()));

    // Knob off (explicit "0"): the Q8_0 node is content-dependent (moe-ids)
    // even with the Q4_0 knob at its default ON.
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8", "0", 1);
    EXPECT_TRUE(backend_knobs::instance().moe_slot_quant());
    EXPECT_FALSE(moe_slot_quant_node(f.moe));
    EXPECT_TRUE(gaudi_pass_graph_content_dependent(nodes.data(), (int) nodes.size()));
    EXPECT_EQ(gaudi_pass_store_refusal(false, true, false, false, true, false),
              (int) pass_cache_refused_moe_ids);

    // Knob on with the arena present: the slot node is content-independent,
    // stores (refusal 0) and replays; the key does not depend on ids contents.
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8", "1", 1);
    EXPECT_TRUE(moe_slot_quant_node(f.moe));
    EXPECT_FALSE(gaudi_pass_graph_content_dependent(nodes.data(), (int) nodes.size()));
    EXPECT_EQ(gaudi_pass_store_refusal(false, true, false, false, false, false), 0);

    std::vector<uint64_t> w1, w2;
    const int32_t ids_a[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    const int32_t ids_b[8] = { 255, 254, 253, 252, 251, 250, 249, 248 };
    std::memcpy(f.ids->data, ids_a, sizeof(ids_a));
    const uint64_t h1 = gaudi_pass_words_fast(nodes.data(), (int) nodes.size(), w1);
    std::memcpy(f.ids->data, ids_b, sizeof(ids_b));
    const uint64_t h2 = gaudi_pass_words_fast(nodes.data(), (int) nodes.size(), w2);
    EXPECT_EQ(h1, h2);
    EXPECT_EQ(w1, w2);

    // Down projection (K=512, N=2048, b_rows=8) qualifies too.
    {
        tensor_pool        gd(16);
        quant_slot_fixture fd(gd, /*K=*/512, /*N=*/2048, /*b_rows=*/8, GGML_TYPE_Q8_0);
        std::vector<ggml_tensor *> dn = { fd.moe };
        EXPECT_TRUE(moe_slot_quant_node(fd.moe));
        EXPECT_FALSE(gaudi_pass_graph_content_dependent(dn.data(), (int) dn.size()));
    }

    auto expect_refused = [&](const char * what) {
        EXPECT_FALSE(moe_slot_quant_node(f.moe)) << what;
        EXPECT_TRUE(gaudi_pass_graph_content_dependent(nodes.data(), (int) nodes.size())) << what;
    };
    // the type's own knob off (Q4_0 knob stays ON)
    {
        env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8", "0", 1);
        expect_refused("Q8 knob off");
        env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8", "1", 1);
    }
    // N not a 256 multiple
    {
        const int64_t saved = f.w->ne[1];
        f.w->ne[1]          = 300;
        expect_refused("N % 256 != 0");
        f.w->ne[1] = saved;
    }
    // K not 32-aligned
    {
        const int64_t saved = f.w->ne[0];
        f.w->ne[0]          = 48;
        expect_refused("K % 32 != 0");
        f.w->ne[0] = saved;
    }
    // prefill n_tok = 2
    {
        f.b->ne[2] = 2;
        f.ids->ne[1] = 2;
        f.moe->ne[2] = 2;
        expect_refused("prefill n_tok = 2");
        f.b->ne[2] = 1;
        f.ids->ne[1] = 1;
        f.moe->ne[2] = 1;
    }
    // n_used not a multiple of b_rows
    {
        const int64_t saved = f.b->ne[1];
        f.b->ne[1]          = 3;
        expect_refused("n_used % b_rows != 0");
        f.b->ne[1] = saved;
    }
    // non-contiguous b
    {
        const size_t saved = f.b->nb[0];
        f.b->nb[0]         = 8;
        expect_refused("b not contiguous");
        f.b->nb[0] = saved;
    }
    // ids stride not a whole int32
    {
        const size_t saved = f.ids->nb[0];
        f.ids->nb[0]       = 6;
        expect_refused("ids stride not whole int32");
        f.ids->nb[0] = saved;
    }
    // dst shape mismatch
    {
        const int64_t saved = f.moe->ne[1];
        f.moe->ne[1]        = 7;
        expect_refused("dst shape mismatch");
        f.moe->ne[1] = saved;
    }
    // a scale side tensor is not admitted for Q8_0
    {
        ggml_tensor * sa = g.make(GGML_OP_NONE, GGML_TYPE_F32, 10);
        f.moe->src[3]    = sa;
        expect_refused("scale side tensor");
        f.moe->src[3] = nullptr;
    }
    // arena absent (the shipped host-grouped route)
    {
        const bool saved = f.ex.moe_slot_arena.has;
        f.ex.moe_slot_arena.has = false;
        expect_refused("arena absent");
        f.ex.moe_slot_arena.has = saved;
    }
    // arena stale (tensor rewritten at a new VA)
    {
        const uint64_t saved = f.ex.moe_slot_arena.entry.src;
        f.ex.moe_slot_arena.entry.src += 1;
        expect_refused("arena stale src");
        f.ex.moe_slot_arena.entry.src = saved;
    }
    // arena built for the other weight type
    {
        const ggml_type saved = f.ex.moe_slot_arena.type;
        f.ex.moe_slot_arena.type = GGML_TYPE_Q4_0;
        expect_refused("arena type mismatch");
        f.ex.moe_slot_arena.type = saved;
    }
    // arena geometry mismatch (built for a different shape)
    {
        const uint32_t saved = f.ex.moe_slot_arena.k;
        f.ex.moe_slot_arena.k = 1024;
        expect_refused("arena geometry mismatch");
        f.ex.moe_slot_arena.k = saved;
    }
    // arena allocation missing
    {
        const std::vector<ggml::gaudi::repack_alloc> saved = f.ex.moe_slot_arena.entry.allocs;
        f.ex.moe_slot_arena.entry.allocs.resize(1);
        expect_refused("arena allocation missing");
        f.ex.moe_slot_arena.entry.allocs = saved;
    }

    // Qualifying again, then restore unset (default ON).
    EXPECT_TRUE(moe_slot_quant_node(f.moe));
    EXPECT_FALSE(gaudi_pass_graph_content_dependent(nodes.data(), (int) nodes.size()));
    env_writer::unsetenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8");
    EXPECT_TRUE(moe_slot_quant_node(f.moe));
}

// h1458: the Q4_0 and Q8_0 slot knobs are independent: neither admits the
// other's weight type, and the Q4_0 default (unset = ON) is unchanged.
TEST(GaudiPassFold, SlotQuantQ8KnobIndependentOfQ4) {
    using namespace ggml::gaudi;
    tensor_pool        g4(16);
    tensor_pool        g8(16);
    quant_slot_fixture f4(g4, 2048, 512, 1, GGML_TYPE_Q4_0);
    quant_slot_fixture f8(g8, 2048, 512, 1, GGML_TYPE_Q8_0);

    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT", "1", 1);
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8", "0", 1);
    EXPECT_TRUE(moe_slot_quant_node(f4.moe));
    EXPECT_FALSE(moe_slot_quant_node(f8.moe));

    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT", "0", 1);
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8", "1", 1);
    EXPECT_FALSE(moe_slot_quant_node(f4.moe));
    EXPECT_TRUE(moe_slot_quant_node(f8.moe));

    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT", "1", 1);
    EXPECT_TRUE(moe_slot_quant_node(f4.moe));
    EXPECT_TRUE(moe_slot_quant_node(f8.moe));

    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT", "0", 1);
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8", "0", 1);
    EXPECT_FALSE(moe_slot_quant_node(f4.moe));
    EXPECT_FALSE(moe_slot_quant_node(f8.moe));

    // Restored defaults: both knobs unset are ON.
    env_writer::unsetenv("GGML_GAUDI_MOE_SLOT_QUANT");
    env_writer::unsetenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8");
    EXPECT_TRUE(moe_slot_quant_node(f4.moe));
    EXPECT_TRUE(moe_slot_quant_node(f8.moe));
}

// h1458: the Q8_0 slot dispatch fills the tensor-level arena on demand when
// the shape predicate passes and the weight is device-resident; the same
// pure dispatch gate as Q4_0, exercised with a fake ensure callback.
TEST(GaudiPassFold, SlotQuantQ8OnDemandArenaFillPath) {
    using namespace ggml::gaudi;
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8", "1", 1);
    tensor_pool        g(16);
    quant_slot_fixture f(g, /*K=*/2048, /*N=*/512, /*b_rows=*/1, GGML_TYPE_Q8_0);

    EXPECT_TRUE(moe_slot_quant_shape_ok(f.moe));
    EXPECT_TRUE(moe_slot_quant_arena_present(f.w));
    EXPECT_TRUE(moe_slot_quant_node(f.moe));
    int fill_calls = 0;
    EXPECT_TRUE(moe_slot_quant_dispatch_ready(f.moe, true, true, [&]() {
        fill_calls++;
        return true;
    }));
    EXPECT_EQ(fill_calls, 0);

    f.ex.moe_slot_arena.clear();
    EXPECT_TRUE(moe_slot_quant_shape_ok(f.moe));
    EXPECT_FALSE(moe_slot_quant_arena_present(f.w));
    EXPECT_FALSE(moe_slot_quant_node(f.moe));
    fill_calls = 0;
    EXPECT_TRUE(moe_slot_quant_dispatch_ready(f.moe, true, true, [&]() {
        fill_calls++;
        f.install_arena(0x4000);
        return true;
    }));
    EXPECT_EQ(fill_calls, 1);
    EXPECT_TRUE(moe_slot_quant_arena_present(f.w));
    EXPECT_TRUE(moe_slot_quant_node(f.moe));

    fill_calls = 0;
    EXPECT_TRUE(moe_slot_quant_dispatch_ready(f.moe, true, true, [&]() {
        fill_calls++;
        return true;
    }));
    EXPECT_EQ(fill_calls, 0);

    // Down projection (K=512, N=2048) takes the same on-demand path.
    {
        tensor_pool        gd(16);
        quant_slot_fixture fd(gd, /*K=*/512, /*N=*/2048, /*b_rows=*/8, GGML_TYPE_Q8_0);
        fd.ex.moe_slot_arena.clear();
        int calls = 0;
        EXPECT_TRUE(moe_slot_quant_dispatch_ready(fd.moe, true, true, [&]() {
            calls++;
            fd.install_arena(0x6000);
            return true;
        }));
        EXPECT_EQ(calls, 1);
        EXPECT_TRUE(moe_slot_quant_node(fd.moe));
    }
    env_writer::unsetenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8");
}

TEST(GaudiPassFold, SlotQuantQ8OnDemandFillFallback) {
    using namespace ggml::gaudi;
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8", "1", 1);
    tensor_pool        g(16);
    quant_slot_fixture f(g, 2048, 512, 1, GGML_TYPE_Q8_0);
    f.ex.moe_slot_arena.clear();
    int fill_calls = 0;

    // Not device-resident: no fill attempt, host-grouped fallback.
    EXPECT_FALSE(moe_slot_quant_dispatch_ready(f.moe, true, false, [&]() {
        fill_calls++;
        f.install_arena();
        return true;
    }));
    EXPECT_EQ(fill_calls, 0);
    EXPECT_FALSE(moe_slot_quant_arena_present(f.w));

    // Mock/stub launcher (not real device): no fill attempt.
    EXPECT_FALSE(moe_slot_quant_dispatch_ready(f.moe, false, true, [&]() {
        fill_calls++;
        f.install_arena();
        return true;
    }));
    EXPECT_EQ(fill_calls, 0);
    EXPECT_FALSE(moe_slot_quant_arena_present(f.w));

    // Ensure fails: fallback, arena stays absent.
    EXPECT_FALSE(moe_slot_quant_dispatch_ready(f.moe, true, true, [&]() {
        fill_calls++;
        return false;
    }));
    EXPECT_EQ(fill_calls, 1);
    EXPECT_FALSE(moe_slot_quant_arena_present(f.w));

    // Ensure reports success but installs nothing: still fallback.
    EXPECT_FALSE(moe_slot_quant_dispatch_ready(f.moe, true, true, [&]() {
        fill_calls++;
        return true;
    }));
    EXPECT_EQ(fill_calls, 2);
    EXPECT_FALSE(moe_slot_quant_arena_present(f.w));

    // Knob off: shape predicate false, no fill attempt.
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8", "0", 1);
    EXPECT_FALSE(moe_slot_quant_shape_ok(f.moe));
    EXPECT_FALSE(moe_slot_quant_dispatch_ready(f.moe, true, true, [&]() {
        fill_calls++;
        f.install_arena();
        return true;
    }));
    EXPECT_EQ(fill_calls, 2);
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8", "1", 1);

    // Wrong N (not a 256 multiple): no fill attempt.
    const int64_t saved_n = f.w->ne[1];
    f.w->ne[1]            = 300;
    EXPECT_FALSE(moe_slot_quant_shape_ok(f.moe));
    EXPECT_FALSE(moe_slot_quant_dispatch_ready(f.moe, true, true, [&]() {
        fill_calls++;
        f.install_arena();
        return true;
    }));
    EXPECT_EQ(fill_calls, 2);
    f.w->ne[1] = saved_n;
    EXPECT_TRUE(moe_slot_quant_shape_ok(f.moe));

    env_writer::unsetenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8");
}

TEST(GaudiPassFold, SlotQuantQ8OnDemandFillAfterInvalidation) {
    using namespace ggml::gaudi;
    env_writer::setenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8", "1", 1);
    tensor_pool        g(16);
    quant_slot_fixture f(g, 2048, 512, 1, GGML_TYPE_Q8_0);
    int fill_calls = 0;

    // Invalidated by forget/extra_clear (state clear) -> fill path re-entered.
    f.ex.moe_slot_arena.clear();
    EXPECT_FALSE(moe_slot_quant_arena_present(f.w));
    EXPECT_FALSE(moe_slot_quant_node(f.moe));
    EXPECT_TRUE(moe_slot_quant_dispatch_ready(f.moe, true, true, [&]() {
        fill_calls++;
        f.install_arena(0x8000);
        return true;
    }));
    EXPECT_EQ(fill_calls, 1);
    EXPECT_TRUE(moe_slot_quant_node(f.moe));

    // Stale source VA (tensor rewritten) -> arena not present -> fill path.
    f.ex.moe_slot_arena.entry.src += 4;
    EXPECT_FALSE(moe_slot_quant_arena_present(f.w));
    EXPECT_FALSE(moe_slot_quant_node(f.moe));
    EXPECT_TRUE(moe_slot_quant_dispatch_ready(f.moe, true, true, [&]() {
        fill_calls++;
        f.install_arena(0x9000);
        return true;
    }));
    EXPECT_EQ(fill_calls, 2);
    EXPECT_TRUE(moe_slot_quant_node(f.moe));

    // Wrong weight type in the arena state -> arena not present -> fill path.
    f.ex.moe_slot_arena.type = GGML_TYPE_Q4_0;
    EXPECT_FALSE(moe_slot_quant_arena_present(f.w));
    EXPECT_FALSE(moe_slot_quant_node(f.moe));
    EXPECT_TRUE(moe_slot_quant_dispatch_ready(f.moe, true, true, [&]() {
        fill_calls++;
        f.install_arena(0xA000);
        return true;
    }));
    EXPECT_EQ(fill_calls, 3);
    EXPECT_TRUE(moe_slot_quant_node(f.moe));

    // Geometry mismatch -> arena not present -> fill path.
    f.ex.moe_slot_arena.k = 1024;
    EXPECT_FALSE(moe_slot_quant_arena_present(f.w));
    EXPECT_TRUE(moe_slot_quant_dispatch_ready(f.moe, true, true, [&]() {
        fill_calls++;
        f.install_arena(0xB000);
        return true;
    }));
    EXPECT_EQ(fill_calls, 4);
    EXPECT_TRUE(moe_slot_quant_node(f.moe));

    // Missing allocation -> arena not present -> fill path.
    f.ex.moe_slot_arena.entry.allocs.resize(1);
    EXPECT_FALSE(moe_slot_quant_arena_present(f.w));
    EXPECT_TRUE(moe_slot_quant_dispatch_ready(f.moe, true, true, [&]() {
        fill_calls++;
        f.install_arena(0xC000);
        return true;
    }));
    EXPECT_EQ(fill_calls, 5);
    EXPECT_TRUE(moe_slot_quant_node(f.moe));

    env_writer::unsetenv("GGML_GAUDI_MOE_SLOT_QUANT_Q8");
}

#endif  // !_WIN32

// GGML_GAUDI_PASS_KEY_FAST is default ON since h1385: unset, empty and every
// value except exactly "0" are ON; exactly "0" is OFF.
#if !defined(_WIN32)
TEST(GaudiPassFold, KnobDefaultOnOptOut) {
    env_writer::unsetenv("GGML_GAUDI_PASS_KEY_FAST");
    EXPECT_TRUE(ggml::gaudi::backend_knobs::instance().pass_key_fast());
    env_writer::setenv("GGML_GAUDI_PASS_KEY_FAST", "", 1);
    EXPECT_TRUE(ggml::gaudi::backend_knobs::instance().pass_key_fast());
    env_writer::setenv("GGML_GAUDI_PASS_KEY_FAST", "0", 1);
    EXPECT_FALSE(ggml::gaudi::backend_knobs::instance().pass_key_fast());
    env_writer::setenv("GGML_GAUDI_PASS_KEY_FAST", "1", 1);
    EXPECT_TRUE(ggml::gaudi::backend_knobs::instance().pass_key_fast());
    env_writer::setenv("GGML_GAUDI_PASS_KEY_FAST", "yes", 1);
    EXPECT_TRUE(ggml::gaudi::backend_knobs::instance().pass_key_fast());
    env_writer::setenv("GGML_GAUDI_PASS_KEY_FAST", "00", 1);
    EXPECT_TRUE(ggml::gaudi::backend_knobs::instance().pass_key_fast());
    env_writer::unsetenv("GGML_GAUDI_PASS_KEY_FAST");
}
#endif
