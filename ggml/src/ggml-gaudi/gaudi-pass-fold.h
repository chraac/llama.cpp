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
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

// gaudi-pass-fold.h — the L10 prepared-pass key fold (the word list + its FNV-1a
// key), as one header so the device-free host test exercises the same code the
// backend calls.
//
// Hoisted out of ggml-gaudi.cpp at h1369. Two folds live here:
//
//   gaudi_pass_words        the reference fold: the exact pre-h1369 body
//                           (appends to `words` / `classes`).
//   gaudi_pass_words_fast   the h1369 fast fold: the same word sequence in the
//                           same order, overwriting `words` / `classes` after
//                           one exact resize, writing through a raw pointer with
//                           no per-word push_back, and checking "empty" inline
//                           instead of calling the out-of-line ggml_is_empty.
//
// The two are pinned word-for-word and hash-for-hash by
// tests/test-gaudi-pass-fold.cpp; the L10 prepared-pass cache requires the
// key to stay bit-identical.

#pragma once

#include "ggml.h"
#include "gaudi-launch.h"  // h1406: pass_cache_refused_* codes
#include "gaudi-moe-slot-gate.h"  // h1450 route C: the shared slot-path predicate
#include "gaudi-router-chain.h"   // h1451 Stage B: absorbed router-chain nodes

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ggml::gaudi {

// h878 item 0 — the word classes. A record word's class is what a key-diff
// census has to name: the route out of a 0.5 % hit rate is different for
// "op_params only" (patch per pass) than for "addresses" (re-patch the CBs or
// need address-stable buffers). Keep in sync with the folds below.
enum pc_word_class : uint8_t {
    PC_OP       = 0,
    PC_DST_VA   = 1,
    PC_DST_TYPE = 2,
    PC_DST_NE   = 3,
    PC_DST_NB   = 4,
    PC_OP_PARAMS = 5,
    PC_SRC_VA   = 6,
    PC_SRC_TYPE = 7,
    PC_SRC_NE   = 8,
    PC_SRC_NB   = 9,
    PC_TERM     = 10,
    PC_CLASS_N  = 11,
};

// The FNV-1a constants and the terminator word of the record.
inline constexpr uint64_t pass_fold_offset = 0xcbf29ce484222325ull;
inline constexpr uint64_t pass_fold_prime  = 0x100000001b3ull;
inline constexpr uint64_t pass_fold_term   = 0x9E3779B97F4A7C15ull;

inline bool gaudi_pass_node(const ggml_tensor * node) {
    return !(ggml_is_empty(node) || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_TRANSPOSE ||
             node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_NONE) &&
           (node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
}

// The exact pre-h1369 fold. Appends to `words` (and `classes` when non-null):
// the caller passes a fresh vector. `nodes` is the backend graph's node array,
// `n_nodes` its length (the graph loop skips null entries).
//
// h1451 Stage B: `router_plan` is the same per-graph plan the dispatch uses
// (gaudi-router-chain.h). Its absorbed SUM_ROWS / CLAMP nodes are left out of
// the folded node selection exactly as the dispatch skips their launches; the
// DIV node that launches the fused kernel stays in. A null plan is the shipped
// (no-fusion) fold.
inline uint64_t gaudi_pass_words(const ggml_tensor * const * nodes, int n_nodes, std::vector<uint64_t> & words,
                                 std::vector<uint8_t> *           classes    = nullptr,
                                 uint64_t *                       struct_key = nullptr,
                                 const router_chain_plan *        router_plan = nullptr) {
    uint64_t h  = pass_fold_offset;  // FNV-1a, the launcher's own fold
    uint64_t hs = pass_fold_offset;  // the same fold with the volatile classes zeroed
    auto     eat = [&](uint64_t v, uint8_t cls) {
        words.push_back(v);
        h = (h ^ v) * pass_fold_prime;
        if (classes != nullptr) {
            classes->push_back(cls);
        }
        if (struct_key != nullptr) {
            const bool volatile_word = cls == PC_DST_VA || cls == PC_SRC_VA || cls == PC_OP_PARAMS;
            hs = (hs ^ (volatile_word ? 0ull : v)) * pass_fold_prime;
        }
    };
    for (int i = 0; i < n_nodes; i++) {
        const ggml_tensor * n = nodes[i];
        if (n == nullptr || !gaudi_pass_node(n) || (router_plan != nullptr && router_plan->absorbed(n))) {
            continue;
        }
        eat((uint64_t) (uint32_t) n->op, PC_OP);
        eat((uint64_t) (uintptr_t) n->data, PC_DST_VA);
        eat((uint64_t) (uint32_t) n->type, PC_DST_TYPE);
        for (int d = 0; d < GGML_MAX_DIMS; d++) {
            eat(n->ne[d], PC_DST_NE);
            eat(n->nb[d], PC_DST_NB);
        }
        // the op's scalar arguments (scale, eps, ...) — part of the descriptor
        for (size_t k = 0; k < sizeof(n->op_params) / sizeof(n->op_params[0]); k++) {
            eat((uint64_t) (uint32_t) n->op_params[k], PC_OP_PARAMS);
        }
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            const ggml_tensor * src = n->src[s];
            eat(src != nullptr ? (uint64_t) (uintptr_t) src->data : 0ull, PC_SRC_VA);
            if (src == nullptr) {
                continue;
            }
            eat((uint64_t) (uint32_t) src->type, PC_SRC_TYPE);
            for (int d = 0; d < GGML_MAX_DIMS; d++) {
                eat(src->ne[d], PC_SRC_NE);
                eat(src->nb[d], PC_SRC_NB);
            }
        }
    }
    eat(pass_fold_term, PC_TERM);  // terminator: an empty list has its own key
    if (struct_key != nullptr) {
        *struct_key = hs;
    }
    return h;
}

// The node predicate with the empty test inlined: ggml_is_empty is the same
// four-dims-zero check (ggml.c), and the backend's copy is an out-of-line call
// into libggml per node.
inline bool gaudi_pass_node_fast(const ggml_tensor * node) {
    static_assert(GGML_MAX_DIMS == 4, "gaudi_pass_node_fast unrolls the four dims");
    return !((node->ne[0] == 0 || node->ne[1] == 0 || node->ne[2] == 0 || node->ne[3] == 0) ||
             node->op == GGML_OP_RESHAPE || node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW ||
             node->op == GGML_OP_PERMUTE || node->op == GGML_OP_NONE) &&
           (node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
}

// Exact word count of the fast fold's output: one terminator, then per selected
// node its op/dst/type + dst ne/nb + op_params + one VA word per source slot,
// plus type + ne/nb for each non-null source.
inline size_t gaudi_pass_word_count(const ggml_tensor * const * nodes, int n_nodes,
                                    const router_chain_plan * router_plan = nullptr) {
    constexpr size_t op_param_words = sizeof(((const ggml_tensor *) nullptr)->op_params) / sizeof(int32_t);
    constexpr size_t node_base      = 3 + 2 * GGML_MAX_DIMS + op_param_words + GGML_MAX_SRC;
    constexpr size_t src_extra      = 1 + 2 * GGML_MAX_DIMS;  // type + ne/nb past the VA word
    size_t           total          = 1;                       // terminator
    for (int i = 0; i < n_nodes; i++) {
        const ggml_tensor * n = nodes[i];
        if (n == nullptr || !gaudi_pass_node_fast(n) || (router_plan != nullptr && router_plan->absorbed(n))) {
            continue;
        }
        total += node_base;
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            if (n->src[s] != nullptr) {
                total += src_extra;
            }
        }
    }
    return total;
}

// The same fold, resized once and written through a raw pointer. OVERWRITES
// `words` (and `classes` when non-null) instead of appending: a caller that
// reuses one scratch vector across graph_compute calls does not pay a fresh
// allocation or reallocation per pass.
template <bool Diag>
inline uint64_t gaudi_pass_words_impl(const ggml_tensor * const * nodes, int n_nodes,
                                      std::vector<uint64_t> & words, std::vector<uint8_t> * classes,
                                      uint64_t * struct_key, const router_chain_plan * router_plan) {
    const size_t total = gaudi_pass_word_count(nodes, n_nodes, router_plan);
    words.resize(total);
    if constexpr (Diag) {
        if (classes != nullptr) {
            classes->resize(total);
        }
    }
    uint64_t * w  = words.data();
    uint8_t *  c  = Diag && classes != nullptr ? classes->data() : nullptr;
    size_t     ci = 0;
    uint64_t   h  = pass_fold_offset;
    uint64_t   hs = pass_fold_offset;
    (void) classes;
    (void) struct_key;
    auto       put = [&](uint64_t v, uint8_t cls) {
        *w++ = v;
        h    = (h ^ v) * pass_fold_prime;
        if constexpr (Diag) {
            if (c != nullptr) {
                c[ci] = cls;
            }
            ci++;
            if (struct_key != nullptr) {
                const bool volatile_word = cls == PC_DST_VA || cls == PC_SRC_VA || cls == PC_OP_PARAMS;
                hs = (hs ^ (volatile_word ? 0ull : v)) * pass_fold_prime;
            }
        } else {
            (void) cls;
        }
    };
    for (int i = 0; i < n_nodes; i++) {
        const ggml_tensor * n = nodes[i];
        if (n == nullptr || !gaudi_pass_node_fast(n) || (router_plan != nullptr && router_plan->absorbed(n))) {
            continue;
        }
        put((uint64_t) (uint32_t) n->op, PC_OP);
        put((uint64_t) (uintptr_t) n->data, PC_DST_VA);
        put((uint64_t) (uint32_t) n->type, PC_DST_TYPE);
        for (int d = 0; d < GGML_MAX_DIMS; d++) {
            put((uint64_t) n->ne[d], PC_DST_NE);
            put((uint64_t) n->nb[d], PC_DST_NB);
        }
        for (size_t k = 0; k < sizeof(n->op_params) / sizeof(n->op_params[0]); k++) {
            put((uint64_t) (uint32_t) n->op_params[k], PC_OP_PARAMS);
        }
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            const ggml_tensor * src = n->src[s];
            put(src != nullptr ? (uint64_t) (uintptr_t) src->data : 0ull, PC_SRC_VA);
            if (src == nullptr) {
                continue;
            }
            put((uint64_t) (uint32_t) src->type, PC_SRC_TYPE);
            for (int d = 0; d < GGML_MAX_DIMS; d++) {
                put((uint64_t) src->ne[d], PC_SRC_NE);
                put((uint64_t) src->nb[d], PC_SRC_NB);
            }
        }
    }
    put(pass_fold_term, PC_TERM);
    if constexpr (Diag) {
        if (struct_key != nullptr) {
            *struct_key = hs;
        }
    }
    return h;
}

inline uint64_t gaudi_pass_words_fast(const ggml_tensor * const * nodes, int n_nodes,
                                      std::vector<uint64_t> & words, std::vector<uint8_t> * classes = nullptr,
                                      uint64_t * struct_key = nullptr, const router_chain_plan * router_plan = nullptr) {
    if (classes == nullptr && struct_key == nullptr) {
        return gaudi_pass_words_impl<false>(nodes, n_nodes, words, nullptr, nullptr, router_plan);
    }
    return gaudi_pass_words_impl<true>(nodes, n_nodes, words, classes, struct_key, router_plan);
}

// ---------------------------------------------------------------------------
// h1406: L10 content-dependence rule for MoE MUL_MAT_ID.
//
// The fold above keys a prepared pass on tensor METADATA only and never on
// tensor contents. A MUL_MAT_ID's host-grouped launch list is a function of
// the ids VALUES (which experts are active, how many rows each gets), so a
// stored pass replayed for another token would run the previous token's
// expert set. Any graph containing a DISPATCHED MUL_MAT_ID node (the same
// node selection the fold and the graph loop use) must therefore neither
// replay nor store a prepared pass; dense graphs keep their current
// store/hit behaviour, and a dense graph's word list/key is untouched.
//
// ADD_ID is in the predicate too since h1407: the dispatch reads ids on the
// host (candidate A grouping) to build its gather table, so its launch list
// also depends on the ids values.
//
// h1450 route C: a MUL_MAT_ID node that takes the static-slot TPC path
// (moe_slot_tpc_node in gaudi-moe-slot-gate.h — the SAME predicate the
// dispatch calls) has a launch list that does not depend on the ids values:
// the fused device-routed kernel reads the ids at their tensor address, the
// three launches are fixed by shape, and the ids contents never reach the
// host. Such a node is therefore not content-dependent and its graph folds,
// stores and replays like a dense graph. h1458 adds the quantized Q4_0 / Q8_0
// slot predicate (moe_slot_quant_node, the same shared header; Q4_0 under
// GGML_GAUDI_MOE_SLOT_QUANT, Q8_0 under GGML_GAUDI_MOE_SLOT_QUANT_Q8; both
// default ON, exactly "0" off): its two launches (quantize + slot GEMV) are
// fixed by shape and ids are read on the device from the tensor-level plane
// arena. Every other MUL_MAT_ID (knob off, prefill, another shape/type/no
// arena, or the shipped host-grouped route) and every ADD_ID keeps the
// content-dependent rule.
// ---------------------------------------------------------------------------
inline bool gaudi_pass_node_content_dependent(const ggml_tensor * node, const router_chain_plan * router_plan = nullptr) {
    if (node == nullptr || !gaudi_pass_node_fast(node) || (router_plan != nullptr && router_plan->absorbed(node))) {
        return false;
    }
    if (node->op == GGML_OP_MUL_MAT_ID) {
        return !moe_slot_tpc_node(node) && !moe_slot_quant_node(node);
    }
    return node->op == GGML_OP_ADD_ID;
}

// The node selection here is the fold's (absorbed router-chain nodes are left
// out, as the dispatch skips their launches); none of them is MUL_MAT_ID /
// ADD_ID, so the result is unchanged, but the selection stays consistent.
inline bool gaudi_pass_graph_content_dependent(const ggml_tensor * const * nodes, int n_nodes,
                                               const router_chain_plan * router_plan = nullptr) {
    if (nodes == nullptr) {
        return false;
    }
    for (int i = 0; i < n_nodes; i++) {
        if (gaudi_pass_node_content_dependent(nodes[i], router_plan)) {
            return true;
        }
    }
    return false;
}

// The end-of-graph store decision (graph_compute), in one place so the host
// test pins the precedence: a content-dependent graph reports moe_ids even if
// a FILL/hold would also refuse it; otherwise the pre-h1406 order holds.
// h1446: a graph whose build read the per-token cast cache refuses last, with
// pass_cache_refused_token_cache (its pass carries no cast chunk, so a replay
// on a later token would read the old token's plane).
// Returns 0 to store, else a pass_cache_refused_* code for
// pass_cache_note_refused.
inline int gaudi_pass_store_refusal(bool graph_has_fill, bool pass_cache_fill_on, bool graph_host_fill,
                                    bool holds_armed, bool graph_content_dependent,
                                    bool graph_read_token_cache) {
    if (graph_content_dependent) {
        return pass_cache_refused_moe_ids;
    }
    if ((graph_has_fill && !pass_cache_fill_on) || graph_host_fill) {
        return pass_cache_refused_fill;
    }
    if (holds_armed) {
        return pass_cache_refused_holds;
    }
    if (graph_read_token_cache) {
        return pass_cache_refused_token_cache;
    }
    return 0;
}

}  // namespace ggml::gaudi
