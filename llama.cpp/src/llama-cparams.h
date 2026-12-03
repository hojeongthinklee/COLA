#pragma once

#include "llama.h"

#include <cstdint>
#include <vector>

#define LLAMA_MAX_SEQ 256

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    uint32_t n_outputs_max;   // max outputs supported by the context
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_gdn_ar;       // use fused gated delta net (autoregressive)
    bool fused_gdn_ch;       // use fused gated delta net (chunked)
    bool auto_fgdn;
    bool fused_lid;          // use fused lightning indexer
    bool auto_flid;
    bool no_perf;
    bool warmup;             // TODO: remove [TAG_LLAMA_GRAPH_NO_WARMUP]
    bool op_offload;
    bool kv_unified;
    bool pipeline_parallel;

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer

    // tree attention (speculative tree verify): when non-empty, batch token i attends
    // only to its tree ancestors (path to root) instead of causally. Indexed in batch
    // order; tree_parents[i] = parent batch index of token i, or -1 for a root token.
    std::vector<int32_t> tree_parents;

    // KV prefix streaming (llama_set_kv_prefix): the cache holds only the tail of the
    // sequence; the first P positions' K / V^T of layer il live in backend-owned tensors
    // the provider hands out, and build_attn attends to both pieces (see build_attn_mha).
    llama_kv_prefix_fn kv_prefix_fn = nullptr;
    void *             kv_prefix_ud = nullptr;

    // SpecExtend cross-model retrieval.
    //
    // specextend_budget > 0 on the *target* context makes the graph tap the last
    // layer's attention (see build_attn_mha). On the *drafter* context,
    // kv_select_keep lists the KV positions the drafter is allowed to attend to;
    // everything else in its cache is masked out. Empty = attend to everything,
    // which is the default and byte-identical to before.
    //
    // Positions, not cells: the drafter's cache is position-tagged and the
    // selection is computed from the target's positions, so the two line up
    // without a cell mapping.
    uint32_t             specextend_budget = 0;
    std::vector<llama_pos> kv_select_keep;

    // attn_probe builds the same tap without selecting anything. It exists to
    // compare where the target looks against where the drafter looks in the same
    // round, so it must be settable on either context and must never change what
    // the model attends to -- the run it measures has to be the unbudgeted one.
    bool                 attn_probe = false;

    enum llama_context_type ctx_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    llama_context * ctx_other;
};
