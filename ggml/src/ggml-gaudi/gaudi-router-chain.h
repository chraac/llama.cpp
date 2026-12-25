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

// gaudi-router-chain.h — h1451 Stage B: the fused router chain plan.
//
// The MoE router's decode chain is three consecutive backend ops:
//
//   SUM_ROWS [8,1] -> [1,1]   (sum = weights row sum, binary64 accumulation)
//   CLAMP    [1,1]            (clamped = clamp(sum, 2^-14, +inf))
//   DIV      [8,1] / [1,1]    (norm = weights / clamped)
//
// With GGML_GAUDI_ROUTER_NORM_EXACT + GGML_GAUDI_ROUTER_NORM_FUSED (both
// default ON, `=0` off), the graph's SUM_ROWS and CLAMP nodes are absorbed into
// ONE fused launch at the DIV node (kernels/router_norm_f32_exact_gaudi2.c),
// which reads the SUM_ROWS source weights and the CLAMP op_params bounds.
//
// One plan is built per graph_compute from the node list and shared by:
//   - the pass-cache fold (gaudi-pass-fold.h): absorbed nodes are not part of
//     the folded node selection, exactly as the dispatch skips their launches;
//   - the graph_compute node loop: absorbed nodes are skipped like the
//     RESHAPE/VIEW/... nodes, and the DIV node launches the fused kernel.
// Sharing one plan is what keeps the fold and the dispatch from disagreeing.
//
// Pass-cache key soundness with the absorbed nodes skipped: the fused launch
// depends only on the weights (DIV src[0] = SUM_ROWS src[0]), the DIV
// destination, and the CLAMP bounds. The DIV node's folded words carry the
// weights and destination VAs/types/dims/strides plus the CLAMP destination
// tensor's (src[1]) metadata; the bounds are pinned to 2^-14 / +inf by
// router_clamp_refusal (a chain with any other bound is not absorbed and folds
// all three nodes). Every input of the fused launch is therefore represented
// in the folded record.
//
// Single-consumer rule: the two upstream nodes are absorbed only when each of
// their destination tensors has exactly one consumer in the graph, and that
// consumer is the next node in the chain (CLAMP for the SUM_ROWS dst, DIV for
// the CLAMP dst). Any other reference — including a skipped VIEW/RESHAPE node
// or a second consumer — makes the chain fall back to the three kernels.
//
// The plan reads no environment: the knobs are backend_knobs members read once
// at init. Header-only, C++ standard library only.

#pragma once

#include "gaudi-backend-knobs.h"
#include "gaudi-router-claim.h"

#include <cstdint>
#include <vector>

namespace ggml::gaudi {

// The fused path is armed only when BOTH default-ON knobs are on:
// GGML_GAUDI_ROUTER_NORM_EXACT claims the three ops; GGML_GAUDI_ROUTER_NORM_FUSED
// switches the recognised chain to the fused kernel. Both default ON (`=0` off).
inline bool router_norm_fused_armed() {
    const backend_knobs & kb = backend_knobs::instance();
    return kb.router_norm_exact() && kb.router_norm_fused();
}

// One recognised router chain. `weights` is the SUM_ROWS source and the DIV
// dividend (the same tensor); `sum` and `clamp` are the absorbed upstream nodes;
// `div` is the node that launches the fused kernel.
struct router_chain_entry {
    const ggml_tensor * weights = nullptr;
    const ggml_tensor * sum     = nullptr;
    const ggml_tensor * clamp   = nullptr;
    const ggml_tensor * div     = nullptr;
};

// The per-graph plan: the absorbed chains, in node order.
struct router_chain_plan {
    std::vector<router_chain_entry> chains;

    bool empty() const { return chains.empty(); }

    // true for an absorbed upstream node (SUM_ROWS or CLAMP) that the dispatch
    // skips and the pass fold leaves out of its node selection.
    bool absorbed(const ggml_tensor * n) const {
        for (const router_chain_entry & c : chains) {
            if (n == c.sum || n == c.clamp) {
                return true;
            }
        }
        return false;
    }

    // the chain whose DIV node launches the fused kernel, or nullptr.
    const router_chain_entry * fused_div(const ggml_tensor * n) const {
        for (const router_chain_entry & c : chains) {
            if (n == c.div) {
                return &c;
            }
        }
        return nullptr;
    }
};

// The node-selection predicate the graph loop and the pass fold share: a node
// is dispatched (and folded) only when it is non-empty, not a metadata-only
// op, and carries the COMPUTE flag. Keep identical to gaudi_pass_node_fast in
// gaudi-pass-fold.h and the `skipped` lambda in ggml-gaudi.cpp.
inline bool router_chain_selected(const ggml_tensor * n) {
    return n != nullptr && !ggml_is_empty(n) && n->op != GGML_OP_RESHAPE && n->op != GGML_OP_TRANSPOSE &&
           n->op != GGML_OP_VIEW && n->op != GGML_OP_PERMUTE && n->op != GGML_OP_NONE &&
           (n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
}

// Build the per-graph chain plan. `armed` is router_norm_fused_armed() gated on
// a usable device fd by the caller; when false the plan is empty (the shipped
// no-fusion path, zero scans and no allocation). Pure: reads node metadata
// only, never a buffer and never the environment.
inline router_chain_plan build_router_chain_plan(const ggml_tensor * const * nodes, int n_nodes, bool armed) {
    router_chain_plan plan;
    if (!armed || nodes == nullptr || n_nodes <= 0) {
        return plan;
    }

    // Pass 1: candidate chains, from the DIV node backwards through the chain
    // links. Claims all three ops with the shared router form predicates.
    using candidate = router_chain_entry;
    std::vector<candidate> cands;
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * div = nodes[i];
        if (!router_chain_selected(div) || div->op != GGML_OP_DIV || router_div_refusal(div) != nullptr) {
            continue;
        }
        const ggml_tensor * clamp = div->src[1];
        if (clamp == nullptr || clamp->op != GGML_OP_CLAMP || router_clamp_refusal(clamp) != nullptr) {
            continue;
        }
        const ggml_tensor * sum = clamp->src[0];
        if (sum == nullptr || sum->op != GGML_OP_SUM_ROWS || router_sum_rows_refusal(sum) != nullptr) {
            continue;
        }
        const ggml_tensor * weights = sum->src[0];
        if (weights == nullptr || div->src[0] != weights) {
            continue;  // the DIV dividend must be the SUM_ROWS source
        }
        cands.push_back({ weights, sum, clamp, div });
    }
    if (cands.empty()) {
        return plan;
    }

    // Pass 2: the three nodes must all be selected graph nodes in chain order,
    // and each upstream destination must have exactly one consumer: the next
    // node of the chain. Consumer references are counted over EVERY node
    // (including skipped metadata nodes such as VIEW, which alias the bytes).
    std::vector<int>     sum_pos(cands.size(), -1);
    std::vector<int>     clamp_pos(cands.size(), -1);
    std::vector<int>     div_pos(cands.size(), -1);
    std::vector<int>     sum_refs(cands.size(), 0);
    std::vector<int>     clamp_refs(cands.size(), 0);
    std::vector<uint8_t> sum_by_clamp(cands.size(), 0);
    std::vector<uint8_t> clamp_by_div(cands.size(), 0);
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * n = nodes[i];
        if (n == nullptr) {
            continue;
        }
        const bool sel = router_chain_selected(n);
        for (size_t c = 0; c < cands.size(); ++c) {
            if (sel && n == cands[c].sum) {
                sum_pos[c] = sum_pos[c] == -1 ? i : -2;  // duplicate node: refuse
            }
            if (sel && n == cands[c].clamp) {
                clamp_pos[c] = clamp_pos[c] == -1 ? i : -2;
            }
            if (sel && n == cands[c].div) {
                div_pos[c] = div_pos[c] == -1 ? i : -2;
            }
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = n->src[s];
                if (src == nullptr) {
                    continue;
                }
                if (src == cands[c].sum) {
                    sum_refs[c]++;
                    if (n == cands[c].clamp && s == 0) {
                        sum_by_clamp[c] = 1;
                    }
                }
                if (src == cands[c].clamp) {
                    clamp_refs[c]++;
                    if (n == cands[c].div && s == 1) {
                        clamp_by_div[c] = 1;
                    }
                }
            }
        }
    }
    for (size_t c = 0; c < cands.size(); ++c) {
        if (sum_pos[c] < 0 || clamp_pos[c] < 0 || div_pos[c] < 0) {
            continue;
        }
        if (!(sum_pos[c] < clamp_pos[c] && clamp_pos[c] < div_pos[c])) {
            continue;
        }
        if (sum_refs[c] != 1 || sum_by_clamp[c] == 0) {
            continue;
        }
        if (clamp_refs[c] != 1 || clamp_by_div[c] == 0) {
            continue;
        }
        plan.chains.push_back(cands[c]);
    }
    return plan;
}

}  // namespace ggml::gaudi
