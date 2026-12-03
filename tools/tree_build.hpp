// Draft-tree builder for tree speculative decoding (DDTree-style best-first
// expansion). Method-agnostic: takes per-depth top-k draft candidates and
// produces a tree laid out in depth order (positions non-decreasing), ready for
// llama_set_tree_mask + a tree verify batch.
//
// References: DDTree (ddtree.py build_ddtree_tree, heap best-first) and MNN
// tokentree.hpp (top_k round expansion by cumulative log-prob).
#pragma once
#include <cstdint>
#include <vector>
#include <queue>
#include <algorithm>
#include <numeric>

struct draft_tree {
    std::vector<int32_t> tokens;   // node -> token id
    std::vector<int32_t> parents;  // node -> parent node index (-1 = root child)
    std::vector<int32_t> depths;   // node -> depth (0-based; = position offset)
};

// topk_tok[d][k], topk_logp[d][k]: the k-th best draft token/log-prob at depth d.
// budget: max number of tree nodes. Greedily grows the highest cumulative-log-prob
// frontier (sibling + child on each pop), then reorders nodes by depth so the
// verify batch has non-decreasing positions.
inline draft_tree build_draft_tree(
        const std::vector<std::vector<int32_t>> & topk_tok,
        const std::vector<std::vector<float>>   & topk_logp,
        int budget) {
    const int D = (int) topk_tok.size();
    draft_tree t;
    if (D == 0 || budget <= 0) return t;

    // heap entry: highest cumulative log-prob first
    struct Cand { double cum; int parent; int depth; int rank; };
    struct Cmp { bool operator()(const Cand&a, const Cand&b) const { return a.cum < b.cum; } };
    std::priority_queue<Cand, std::vector<Cand>, Cmp> pq;

    // build order (best-first); parent indices refer into these vectors
    std::vector<int32_t> b_tok, b_par, b_dep;

    pq.push({ (double) topk_logp[0][0], -1, 0, 0 });
    while (!pq.empty() && (int) b_tok.size() < budget) {
        Cand c = pq.top(); pq.pop();
        const int idx = (int) b_tok.size();
        b_tok.push_back(topk_tok[c.depth][c.rank]);
        b_par.push_back(c.parent);
        b_dep.push_back(c.depth);

        // sibling: same parent/depth, next rank
        if (c.rank + 1 < (int) topk_tok[c.depth].size()) {
            pq.push({ c.cum - topk_logp[c.depth][c.rank] + topk_logp[c.depth][c.rank+1],
                      c.parent, c.depth, c.rank + 1 });
        }
        // child: next depth, best rank, parented to this node
        if (c.depth + 1 < D) {
            pq.push({ c.cum + topk_logp[c.depth+1][0], idx, c.depth + 1, 0 });
        }
    }

    // reorder by depth (stable) so positions are non-decreasing; remap parents
    const int n = (int) b_tok.size();
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b){ return b_dep[a] < b_dep[b]; });
    std::vector<int> old2new(n);
    for (int i = 0; i < n; ++i) old2new[order[i]] = i;

    t.tokens.resize(n); t.parents.resize(n); t.depths.resize(n);
    for (int i = 0; i < n; ++i) {
        const int o = order[i];
        t.tokens[i]  = b_tok[o];
        t.depths[i]  = b_dep[o];
        t.parents[i] = b_par[o] < 0 ? -1 : old2new[b_par[o]];
    }
    return t;
}
