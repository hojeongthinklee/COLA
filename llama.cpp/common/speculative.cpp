#include "speculative.h"

#include "common.h"
#include "ggml.h"
#include "llama.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"

#include "../src/llama-ext.h" // staging API: llama_set_embeddings_nextn / llama_get_embeddings_nextn_ith (used by MTP)

#ifndef _WIN32
#include <dlfcn.h> // DFlash NPU bridge, loaded at runtime (LLAMA_DFLASH_NPU)
#endif

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <map>
#include <cinttypes>

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",          COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",  COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",  COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",     COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"ngram-simple",  COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",   COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v", COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",     COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",   COMMON_SPECULATIVE_TYPE_NGRAM_CACHE}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

static bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq) : type(type), n_seq(n_seq) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const llama_batch & batch) = 0;

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}

    // true if this implementation requires the target context to extract post-norm embeddings
    virtual bool need_embd() const = 0;

    // true if this implementation requires the target context to extract pre-norm embeddings
    virtual bool need_embd_nextn() const { return false; }
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    llama_batch batch;

    std::vector<common_sampler_ptr> smpls;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = llama_batch_init(llama_n_batch(ctx_dft), 0, 1);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers = {
                COMMON_SAMPLER_TYPE_TOP_K,
            };

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    ~common_speculative_impl_draft_simple() override {
        llama_batch_free(batch);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const llama_batch & batch) override {
        auto * ctx_dft = params.ctx_dft;

        llama_batch batch_dft = batch;
        batch_dft.logits = nullptr;

        const int ret = llama_decode(ctx_dft, batch_dft);

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            common_batch_add(batch, dp.id_last, dp.n_past, { seq_id }, true);
        }

        int ret = llama_decode(ctx_dft, batch);
        if (ret != 0) {
            SPC_ERR("llama_decode returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            common_batch_clear(batch);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                common_batch_add(batch, id, dp.n_past + i + 1, { seq_id }, true);
            }

            if (batch.n_tokens == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_decode(ctx_dft, batch);
            if (ret != 0) {
                SPC_ERR("llama_decode[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }

    bool need_embd() const override {
        return false;
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    llama_batch batch;

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;

        const int32_t n_b = (int32_t) llama_n_batch(ctx_dft);
        batch = llama_batch_init(/*n_tokens=*/ n_b, /*embd=*/ n_embd_dec, /*n_seq_max=*/ 1);
        // llama_batch_init allocates only one of token/embd; eagle3 decoder needs both.
        // TODO: fix, how to call without malloc
        batch.token = (llama_token *) malloc(sizeof(llama_token) * n_b);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();

        if (batch.token != nullptr) {
            free(batch.token);
            batch.token = nullptr;
        }
        llama_batch_free(batch);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const llama_batch & batch_in) override {
        if (batch_in.n_tokens <= 0) {
            return true;
        }

        if (batch_in.token == nullptr || batch_in.embd != nullptr) {
            return true;
        }

        const int32_t n_tokens = batch_in.n_tokens;

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            GGML_ASSERT(batch_in.n_seq_id[k] == 1);
            const llama_seq_id seq_id = batch_in.seq_id[k][0];
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_encode() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            llama_batch enc_batch = {
                /*.n_tokens =*/ n_chunk,
                /*.token    =*/ nullptr,
                /*.embd     =*/ features_buf.data() + (size_t) i * n_embd_enc,
                /*.pos      =*/ nullptr,
                /*.n_seq_id =*/ nullptr,
                /*.seq_id   =*/ nullptr,
                /*.logits   =*/ nullptr,
            };
            const int32_t rc = llama_encode(ctx_dft, enc_batch);
            if (rc != 0) {
                SPC_ERR("llama_encode(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        common_batch_clear(batch);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.pos[beg]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    common_batch_add(batch, batch_in.token[beg], pending_pos, { seq_id }, /*logits=*/ false);
                    std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec,
                                pending_g_last[seq_id].data(), row_bytes);
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                common_batch_add(batch, batch_in.token[k + 1], batch_in.pos[k], { seq_id }, /*logits=*/ false);
                std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec,
                            g_embd + (size_t) k * n_embd_dec, row_bytes);
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.pos[beg];
            pending_pos_last[seq_id] = batch_in.pos[end];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.n_tokens > 0) {
            const int32_t rc = llama_decode(ctx_dft, batch);
            if (rc != 0) {
                SPC_ERR("llama_decode(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.n_tokens, (int) batch_in.pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            common_batch_add(batch, dp.id_last, pending_pos_last[seq_id], { seq_id }, true);
            std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec,
                        pending_g_last[seq_id].data(),
                        row_bytes);
        }

        if (batch.n_tokens == 0) {
            return;
        }

        int ret = llama_decode(ctx_dft, batch);
        if (ret != 0) {
            SPC_ERR("llama_decode returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            common_batch_clear(batch);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                common_batch_add(batch, id, pending_pos_last[seq_id] + (i + 1), { seq_id }, true);
                std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec, prenorm, row_bytes);
            }

            if (batch.n_tokens == 0) {
                break;
            }

            ret = llama_decode(ctx_dft, batch);
            if (ret != 0) {
                SPC_ERR("llama_decode[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }

    bool need_embd() const override {
        return false;
    }
};

// DFlash: block-diffusion drafting with a draft-side KV cache injection
// Runs the DFlash drafter on the Hexagon NPU instead of on the GPU
// (LLAMA_DFLASH_NPU=<context.bin>).
//
// dlopen'd on purpose: the bridge lives in the mllm tree and links the QNN
// runtime, so linking it here would drag that whole dependency into every
// llama.cpp build. Resolved at runtime, this file compiles and runs unchanged
// when the .so is absent -- the drafter simply stays on the GPU.
//
// The C ABI is mllm/examples/dflash_npu_bridge/dflash_npu.h. Signatures are
// duplicated here rather than included for the same reason; they are checked
// against that header, and a mismatch would be caught by the smoke test at
// init (dims and encodings are read back from the graph).
struct dflash_npu_api {
    void * lib = nullptr;

    void * (*init)     (const char *, const char *, int, int)              = nullptr;
    void   (*release)  (void *)                                            = nullptr;
    void   (*dims)     (void *, int *, int *, int *, int *, int *)         = nullptr;
    int    (*draft)    (void *, const float *, int, int, int32_t, int32_t *) = nullptr;
    int    (*cache_len)(void *)                                            = nullptr;
    // Optional: only .bin files baked with a prefill graph have these.
    int    (*prefill)      (void *, const float *, int, int)               = nullptr;
    int    (*prefill_width)(void *)                                        = nullptr;
    // Optional: embed-removed graphs (the noise input is the id_last embedding
    // row, not token ids) and the probe that says which kind a .bin is.
    int    (*draft_embed)  (void *, const float *, int, int, const float *, int32_t *) = nullptr;
    int    (*embed_input)  (void *)                                        = nullptr;
    int    (*vocab)        (void *)                                        = nullptr;

    bool load(const char * path) {
#ifdef _WIN32
        (void) path;
        return false; // device-only (Android arm64)
#else
        lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!lib) {
            LOG_ERR("%s: dlopen(%s) failed: %s\n", __func__, path, dlerror());
            return false;
        }
        // NOLINTBEGIN(clang-diagnostic-cast-function-type)
        init      = (decltype(init))      dlsym(lib, "dflash_npu_init");
        release   = (decltype(release))   dlsym(lib, "dflash_npu_free");
        dims      = (decltype(dims))      dlsym(lib, "dflash_npu_dims");
        draft     = (decltype(draft))     dlsym(lib, "dflash_npu_draft");
        cache_len = (decltype(cache_len)) dlsym(lib, "dflash_npu_cache_len");
        // Absent in older bridges; the draft path covers for them.
        prefill       = (decltype(prefill))       dlsym(lib, "dflash_npu_prefill");
        prefill_width = (decltype(prefill_width)) dlsym(lib, "dflash_npu_prefill_width");
        draft_embed   = (decltype(draft_embed))   dlsym(lib, "dflash_npu_draft_embed");
        embed_input   = (decltype(embed_input))   dlsym(lib, "dflash_npu_embed_input");
        vocab         = (decltype(vocab))         dlsym(lib, "dflash_npu_vocab");
        // NOLINTEND(clang-diagnostic-cast-function-type)

        if (!init || !release || !dims || !draft || !cache_len) {
            LOG_ERR("%s: %s is missing dflash_npu_* symbols\n", __func__, path);
            dlclose(lib);
            lib = nullptr;
            return false;
        }
        return true;
#endif
    }

    ~dflash_npu_api() {
#ifndef _WIN32
        if (lib) {
            dlclose(lib);
        }
#endif
    }
};

// The context brought up by common_speculative_dflash_npu_preload(), waiting for
// npu_init() to adopt it. The bridge holds one QNN context per process, so there
// is one of these and npu_init() must either take it or release it -- a stale one
// would block the real init and hold its memory for nothing.
struct dflash_npu_preload {
    dflash_npu_api api;
    void *      ctx     = nullptr;
    std::string bin;
    int32_t     block   = 0;
    int32_t     ctx_len = 0;
};

static dflash_npu_preload g_dflash_npu_preload;

static void dflash_npu_preload_discard() {
    if (g_dflash_npu_preload.ctx) {
        g_dflash_npu_preload.api.release(g_dflash_npu_preload.ctx);
        g_dflash_npu_preload.ctx = nullptr;
    }
}

void common_speculative_dflash_npu_preload() {
    const char * bin = getenv("LLAMA_DFLASH_NPU");
    if (!bin || g_dflash_npu_preload.ctx) {
        return;
    }

    const char * lib = getenv("LLAMA_DFLASH_NPU_LIB");
    if (!g_dflash_npu_preload.api.load(lib ? lib : "libdflash_npu.so")) {
        return; // npu_init reports; the GPU path is unchanged
    }

    int32_t ctx_len = 4096;
    if (const char * env = getenv("LLAMA_DFLASH_NPU_CTX")) {
        ctx_len = atoi(env);
    }

    // The one thing not knowable this early: block comes from the drafter GGUF's
    // dflash.block_size, and no model is loaded yet. It is 16 in every .bin baked
    // so far. A wrong guess is not a correctness problem -- npu_init() compares it
    // against the drafter and starts over -- only a wasted load.
    int32_t block = 16;
    if (const char * env = getenv("LLAMA_DFLASH_NPU_BLOCK")) {
        block = atoi(env);
    }

    const char * graph = getenv("LLAMA_DFLASH_NPU_GRAPH");

    void * ctx = g_dflash_npu_preload.api.init(bin, graph, block, ctx_len);
    if (!ctx) {
        LOG_WRN("%s: early dflash_npu_init(%s, block=%d, ctx=%d) failed; leaving it "
                "to common_speculative_init\n", __func__, bin, block, ctx_len);
        return;
    }

    g_dflash_npu_preload.ctx     = ctx;
    g_dflash_npu_preload.bin     = bin;
    g_dflash_npu_preload.block   = block;
    g_dflash_npu_preload.ctx_len = ctx_len;

    LOG_INF("%s: NPU context up before the models -- %s (block %d, ctx %d)\n",
            __func__, bin, block, ctx_len);
}

struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    llama_batch batch;        // noise tokens
    llama_batch batch_inject; // target features for KV cache injection

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chains, one per sequence; null where offload was refused
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;

    // process() is not covered by the t_begin/t_draft/t_accept meters, so its three
    // stages -- pulling the target's hidden states out, running them through the
    // encoder, and injecting the result into the draft's KV -- are timed here.
    int64_t t_extract_us = 0;
    int64_t t_encode_us  = 0;
    int64_t t_inject_us  = 0;
    int64_t t_ext_prev   = 0;   // previous totals, to log a per-step delta
    int64_t t_enc_prev   = 0;
    int64_t t_inj_prev   = 0;

    // --- SpecExtend cross-model retrieval (LLAMA_DFLASH_SPECEXTEND=<budget>) ---
    //
    // Instead of letting the drafter attend over every injected KV entry, keep only
    // the chunks the target's own attention ranked highest. The drafter only
    // proposes -- the target verifies every token -- so a bad selection costs
    // acceptance, not correctness.
    //
    // Follows the paper's reduction: last layer only, averaged over heads, and the
    // query row taken at the last accepted position. Chunked at 32 tokens so the
    // selection comes out as whole blocks rather than scattered cells, refreshed
    // every 8 rounds with newly written positions always kept.
    uint32_t se_budget      = 0;   // tokens the drafter may see; 0 = off
    uint32_t se_chunk       = 32;
    uint32_t se_every       = 8;
    int64_t  se_round       = 0;
    llama_pos se_pos_max    = -1;  // highest position injected so far
    std::vector<llama_pos> se_keep;

    // Attention probe (LLAMA_DFLASH_ATTN_PROBE=1). Selects nothing -- it taps both
    // contexts on an otherwise untouched full-context run and reports whether the
    // target's attention predicts the drafter's, which is the premise SpecExtend
    // rests on. Never set together with se_budget.
    bool      ap_on         = false;
    bool      se_debug      = false;
    uint32_t  ap_every      = 64;
    std::vector<llama_token> ap_tok;   // position -> token, filled in process()
    std::vector<float>       ap_row_d; // drafter mask-row mean, taken in draft()
    std::vector<llama_pos>   ap_pos_d;

    // --- NPU drafter (LLAMA_DFLASH_NPU=<context.bin>) ---
    //
    // The injection decode still runs on the GPU: it is what applies `fc`, which
    // stays f16 (66 MB) and is too big to stream onto the NPU every round. Only
    // its result crosses over -- the post-fc, post-norm hidden that dflash.cpp
    // tags as `enc_norm_out` and exposes through t_layer_inp[0]. That is exactly
    // the `ctx_hidden` the NPU graph takes as input.
    //
    // So in this mode llama_decode(ctx_dft, batch_inject) is kept (for `fc`) and
    // llama_decode(ctx_dft, batch) -- the denoising pass -- is what the bridge
    // replaces.
    dflash_npu_api npu;
    void *  npu_ctx    = nullptr;
    int32_t npu_block  = 0;   // graph block size; it drafts npu_block - 1 tokens
    int32_t npu_slots  = 0;   // injection slots per graph run
    // enc_norm_out rows collected in process(), consumed by draft(). The bridge
    // takes injection and drafting as one call, but llama.cpp splits them across
    // two, so the rows wait here in between.
    std::vector<float> npu_pend;
    int32_t            npu_pend_n   = 0;
    llama_pos          npu_pend_pos = 0;   // position of row 0
    // The bridge always writes its draft, so the prefill flushes need somewhere
    // to put the tokens they are going to discard.
    std::vector<int32_t> npu_flush_out;
    int32_t              npu_prefill_w = 0;   // 0 = this .bin has no prefill graph
    // Row width the graph wants, which says where fc runs: n_embd_dec (2560) means
    // the host applies fc and hands the hidden over, n_embd_enc (12800) means the
    // graph carries fc and takes the target's features raw. Read from the .bin so
    // one build drives either.
    int32_t              npu_row       = 0;
    bool                 npu_fc_on_npu = false;
    // Embed-removed graphs (dflash_npu_embed_input() == 1): the 741.9 MiB
    // embed_tokens table is out of the .bin, so the host supplies the one row
    // that varies -- id_last's -- read from the table the server dumped out of
    // the .mllm (LLAMA_DFLASH_NPU_EMBED, raw uint16 rows). Same table, same
    // encoding, so the quantization round-trips exactly and the graph sees the
    // very bytes the removed gather would have produced.
    bool                  npu_embed_mode   = false;
    FILE *                npu_embed_fp     = nullptr;
    float                 npu_embed_scale  = 0.0f;
    int32_t               npu_embed_offset = 0;   // QNN keeps -zero_point; real = scale * (q + offset)
    int32_t               npu_vocab        = 0;
    std::vector<uint16_t> npu_embed_q;    // one quantized row
    std::vector<float>    npu_embed_row;  // the same row, dequantized for the bridge
    llama_token           npu_embed_cached = -1;

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, n_seq)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
        }
        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));

        LOG_INF("%s: adding speculative implementation 'draft-dflash'\n", __func__);
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u\n", __func__, block_size, mask_token_id, target_layer_ids_n);

        // DFlash input is [id_last, <mask> * (block_size-1)], so it can draft at most block_size-1 tokens per step
        if (this->params.n_max > block_size - 1 || this->params.n_min > block_size - 1) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained DFlash block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, block_size - 1);
            this->params.n_max = std::min(this->params.n_max, block_size - 1);
            this->params.n_min = std::min(this->params.n_min, block_size - 1);
        }

        batch        = llama_batch_init(llama_n_batch(ctx_dft), 0,          n_seq);
        // carries the target's tapped features now, not the fc output: fc moved
        // into the injection graph so this context runs one graph fewer per round
        batch_inject = llama_batch_init(llama_n_batch(ctx_dft), n_embd_enc, n_seq);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // Offload draft sampling to the backend. DFlash never did this -- the
        // eagle3 and mtp impls do, but this one only ever built CPU samplers, so
        // --spec-draft-backend-sampling had no effect here whatever it was set
        // to. It matters more for a block draft than for either of those: the
        // block asks for candidates at every position, and without this the
        // whole logits row comes down per position (151936 floats = 608KB).
        // needs_raw_logits() then skips the logits copy entirely, since every
        // output token of this sequence has a backend sampler.
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    LOG_WRN("%s: backend offload failed for seq_id=%d; using CPU sampler\n", __func__, (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }

        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);
        llama_set_causal_attn(ctx_dft, false); // DFlash needs non-causal attention

        if (const char * env = getenv("LLAMA_DFLASH_SPECEXTEND")) {
            se_budget = (uint32_t) std::max(0, atoi(env));
        }
        if (const char * env = getenv("LLAMA_DFLASH_SE_CHUNK")) {
            se_chunk = (uint32_t) std::max(1, atoi(env));
        }
        if (const char * env = getenv("LLAMA_DFLASH_SE_EVERY")) {
            se_every = (uint32_t) std::max(1, atoi(env));
        }
        se_debug = getenv("LLAMA_DFLASH_SE_DEBUG") != nullptr;

        if (se_budget > 0) {
            llama_set_specextend_budget(ctx_tgt, se_budget);
            LOG_INF("%s: - SpecExtend retrieval: budget=%u, chunk=%u, every=%u\n",
                    __func__, se_budget, se_chunk, se_every);
        }

        if (getenv("LLAMA_DFLASH_ATTN_PROBE") && se_budget == 0) {
            ap_on = true;
            if (const char * env = getenv("LLAMA_DFLASH_AP_EVERY")) {
                ap_every = (uint32_t) std::max(1, atoi(env));
            }
            llama_set_attn_probe(ctx_tgt, true);
            llama_set_attn_probe(ctx_dft, true);
            LOG_INF("%s: - attention probe: every=%u rounds, chunk=%u (no selection)\n",
                    __func__, ap_every, se_chunk);
        }

        // Last, so it can see what the probe and SpecExtend settled on and warn
        // that neither survives moving the drafter off the GPU.
        if (const char * env = getenv("LLAMA_DFLASH_NPU")) {
            npu_init(env);
        }
    }

    // Brings up the NPU drafter. Every failure below leaves npu_ctx null, which
    // means the GPU path runs unchanged -- this mode is opt-in and must never
    // half-apply.
    void npu_init(const char * context_bin) {
        auto * ctx_dft = this->params.ctx_dft;

        if (n_seq != 1) {
            LOG_ERR("%s: LLAMA_DFLASH_NPU needs n_seq == 1 (have %u); staying on the GPU\n",
                    __func__, n_seq);
            dflash_npu_preload_discard();
            return;
        }

        const char * lib = getenv("LLAMA_DFLASH_NPU_LIB");
        if (!npu.load(lib ? lib : "libdflash_npu.so")) {
            dflash_npu_preload_discard();
            return;
        }

        // The graph is compiled for one context length; it has to be told which
        // one, because the .bin does not say. Must match the .bin that was baked.
        int32_t ctx_len = 4096;
        if (const char * env = getenv("LLAMA_DFLASH_NPU_CTX")) {
            ctx_len = atoi(env);
        }

        // The bridge derives "model.<ctx>.s<block>" when this is null, which is the
        // current naming. Older .bin files name the graph "model.0.s16", so allow
        // the name to be given independently of ctx_len -- ctx_len still has to be
        // right, since the bridge sizes its past K/V tensors from it.
        const char * graph = getenv("LLAMA_DFLASH_NPU_GRAPH");

        // The graph's block does not have to be the trained block_size. The GPU
        // path already drafts with n_draft+1-sized blocks every round (see the
        // full_block note in draft()), so a smaller graph is just a smaller
        // draft. The grid .bins carry block 2..16; this picks which one to stand
        // up -- the preload reads the same variable, so the adoption below still
        // matches. Larger than trained stays refused (checked after dims()).
        int32_t block = block_size;
        if (const char * env = getenv("LLAMA_DFLASH_NPU_BLOCK")) {
            block = atoi(env);
        }

        // Adopt the context the caller brought up before the models, when it is
        // the one we would have made anyway. Anything else -- a different .bin, a
        // block the drafter disagrees with -- and it is dropped and remade, which
        // costs the load twice but is never wrong.
        if (g_dflash_npu_preload.ctx &&
            g_dflash_npu_preload.bin     == context_bin &&
            g_dflash_npu_preload.block   == block      &&
            g_dflash_npu_preload.ctx_len == ctx_len) {
            npu_ctx = g_dflash_npu_preload.ctx;
            g_dflash_npu_preload.ctx = nullptr;
            LOG_INF("%s: adopting the NPU context brought up before the models\n", __func__);
        } else {
            if (g_dflash_npu_preload.ctx) {
                LOG_WRN("%s: the preloaded context does not match the drafter "
                        "(block %d vs %d, ctx %d vs %d); reloading\n", __func__,
                        (int) g_dflash_npu_preload.block, (int) block,
                        (int) g_dflash_npu_preload.ctx_len, (int) ctx_len);
                dflash_npu_preload_discard();
            }
            npu_ctx = npu.init(context_bin, graph, block, ctx_len);
        }

        if (!npu_ctx) {
            LOG_ERR("%s: dflash_npu_init(%s, block=%d, ctx=%d) failed; staying on the GPU\n",
                    __func__, context_bin, block, ctx_len);
            return;
        }

        int b = 0, c = 0, h = 0, s = 0, cap = 0;
        npu.dims(npu_ctx, &b, &c, &h, &s, &cap);
        npu_block = b;
        npu_slots = s;
        npu_flush_out.resize((size_t) std::max(1, b - 1));

        // The graph's row width says where fc runs. Anything but the two the
        // drafter can produce means the .bin was baked for a different model than
        // the GGUF; both would run and only the tokens would be wrong, so refuse.
        npu_row       = h;
        npu_fc_on_npu = (h == n_embd_enc);

        // The plate stays strict; the block only refuses *larger* than trained.
        // Smaller is just a smaller draft -- the GPU path already runs
        // n_draft+1-sized blocks every round (full_block note in draft()), and
        // the trained block_size only caps how many rows the model has seen.
        if ((h != n_embd_dec && h != n_embd_enc) || b > block_size) {
            LOG_ERR("%s: %s does not match the drafter: graph hidden=%d block=%d, "
                    "model hidden=%d or %d, block<=%d; staying on the GPU\n",
                    __func__, context_bin, h, b, (int) n_embd_dec, (int) n_embd_enc,
                    (int) block_size);
            npu.release(npu_ctx);
            npu_ctx = nullptr;
            return;
        }

        if (b != block_size) {
            // The graph can hold b-1 drafts, not the trained block_size-1 --
            // ask for what it gives. n_min follows so it cannot exceed n_max.
            LOG_INF("%s: graph block %d < trained %d -- drafting %d tokens a round\n",
                    __func__, b, (int) block_size, b - 1);
            this->params.n_max = std::min(this->params.n_max, b - 1);
            this->params.n_min = std::min(this->params.n_min, b - 1);
        }

        if (!npu_fc_on_npu) {
            // Hand the injection graph's post-fc hidden back to us. dflash.cpp tags
            // it as enc_norm_out and publishes it as t_layer_inp[0] for this purpose.
            // Not needed when the graph carries fc -- there is no injection decode
            // to read anything back from.
            llama_set_embeddings_layer_inp(ctx_dft, 0, true);
        }

        // Embed-removed graphs need the id_last row from outside. Everything has
        // to be present -- a half-configured embed mode would run and be silently
        // wrong, which is the one failure class this project keeps paying for.
        if (npu.embed_input && npu.embed_input(npu_ctx) == 1) {
            const char * tab = getenv("LLAMA_DFLASH_NPU_EMBED");
            const char * sc  = getenv("LLAMA_DFLASH_NPU_EMBED_SCALE");
            const char * off = getenv("LLAMA_DFLASH_NPU_EMBED_OFFSET");
            if (!npu.draft_embed || !tab || !sc || !off) {
                LOG_ERR("%s: %s is an embed-removed .bin -- it needs a bridge with "
                        "dflash_npu_draft_embed and LLAMA_DFLASH_NPU_EMBED, "
                        "LLAMA_DFLASH_NPU_EMBED_SCALE, LLAMA_DFLASH_NPU_EMBED_OFFSET; "
                        "staying on the GPU\n", __func__, context_bin);
                npu.release(npu_ctx);
                npu_ctx = nullptr;
                return;
            }
            npu_embed_fp = fopen(tab, "rb");
            if (!npu_embed_fp) {
                LOG_ERR("%s: cannot open embed table %s; staying on the GPU\n", __func__, tab);
                npu.release(npu_ctx);
                npu_ctx = nullptr;
                return;
            }
            npu_vocab = npu.vocab ? npu.vocab(npu_ctx) : 0;
            if (npu_vocab > 0) {
                // The table is raw uint16 rows; a wrong file would index garbage
                // and be silently wrong, so the size has to match exactly.
                fseek(npu_embed_fp, 0, SEEK_END);
                const long want = (long) npu_vocab * (long) n_embd_dec * 2;
                if (ftell(npu_embed_fp) != want) {
                    LOG_ERR("%s: embed table %s is %ld bytes, want %ld "
                            "(vocab %d x hidden %d x 2); staying on the GPU\n",
                            __func__, tab, ftell(npu_embed_fp), want,
                            (int) npu_vocab, (int) n_embd_dec);
                    fclose(npu_embed_fp);
                    npu_embed_fp = nullptr;
                    npu.release(npu_ctx);
                    npu_ctx = nullptr;
                    return;
                }
            }
            npu_embed_scale  = (float) atof(sc);
            npu_embed_offset = atoi(off);
            npu_embed_q.resize((size_t) n_embd_dec);
            npu_embed_row.resize((size_t) n_embd_dec);
            npu_embed_mode = true;
            LOG_INF("%s: embed-removed graph -- id_last row from %s (scale %g, offset %d)\n",
                    __func__, tab, npu_embed_scale, (int) npu_embed_offset);
        }

        if (npu.prefill && npu.prefill_width) {
            npu_prefill_w = npu.prefill_width(npu_ctx);
        }

        LOG_INF("%s: NPU drafter on -- %s (block %d, ctx %d, hidden %d, slots %d, past_cap %d, "
                "prefill %d, fc %s)\n",
                __func__, context_bin, b, c, h, s, cap, (int) npu_prefill_w,
                npu_fc_on_npu ? "on NPU" : "on GPU");

        if (npu_prefill_w == 0) {
            LOG_WRN("%s: no prefill graph in this .bin -- the prompt goes through the draft "
                    "graph %d rows at a time, which is what makes the first token dear\n",
                    __func__, (int) npu_slots);
        }

        // Both of these read the drafter's attention, which no longer runs here.
        if (ap_on || se_budget > 0) {
            LOG_WRN("%s: LLAMA_DFLASH_ATTN_PROBE / SPECEXTEND read the drafter's "
                    "attention, which now runs on the NPU -- they will report nothing\n",
                    __func__);
        }
        if (params.p_min > 0.0f) {
            LOG_WRN("%s: p_min=%.3f ignored -- the NPU path returns greedy tokens, "
                    "not probabilities\n", __func__, params.p_min);
        }
    }

    ~common_speculative_impl_draft_dflash() override {
        if (npu_embed_fp) {
            fclose(npu_embed_fp);
            npu_embed_fp = nullptr;
        }
        if (npu_ctx) {
            npu.release(npu_ctx);
            npu_ctx = nullptr;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (params.ctx_dft) {
                llama_set_sampler(params.ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();

        llama_batch_free(batch);
        llama_batch_free(batch_inject);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    bool process(const llama_batch & batch_in) override {
        if (batch_in.n_tokens <= 0) {
            return true;
        }

        if (batch_in.token == nullptr || batch_in.embd != nullptr) {
            return true;
        }

        // Remember what token sat at each position so the probe can print the text
        // behind a selected chunk. This is the only place the driver sees tokens and
        // positions together -- the drafter is fed hidden states, not tokens.
        if (ap_on || se_debug) {
            for (int32_t k = 0; k < batch_in.n_tokens; ++k) {
                const llama_pos p = batch_in.pos[k];
                if (p < 0) {
                    continue;
                }
                if ((size_t) p >= ap_tok.size()) {
                    ap_tok.resize((size_t) p + 1, -1);
                }
                ap_tok[p] = batch_in.token[k];
            }
        }

        const int32_t n_tokens = batch_in.n_tokens;

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            GGML_ASSERT(batch_in.n_seq_id[k] == 1);
            const llama_seq_id seq_id = batch_in.seq_id[k][0];
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                // gather this chunk's target features, interleaved by extract layer
                const int64_t t_ext0 = ggml_time_us();
                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) (i_batch_beg[seq_id] + offset + i) * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }
                t_extract_us += ggml_time_us() - t_ext0;

                // When the NPU graph carries fc, the features go straight over and
                // the injection decode does not run at all. It exists to apply fc;
                // the K/V it also writes into ctx_dft is read by nobody in NPU mode,
                // since the bridge keeps its own cache. Measured at 21.8ms a round
                // on AIME against 8.0 on the GPU path, the difference being the
                // synchronize that reading the post-fc hidden back forces.
                if (npu_ctx && npu_fc_on_npu) {
                    const int64_t t_inj0 = ggml_time_us();
                    npu_collect(n_chunk, batch_in.pos[i_batch_beg[seq_id] + offset], features_buf.data());
                    t_inject_us += ggml_time_us() - t_inj0;

                    for (int32_t i = 0; i < n_chunk; ++i) {
                        se_pos_max = std::max(se_pos_max, batch_in.pos[i_batch_beg[seq_id] + offset + i]);
                    }
                    continue;
                }

                // hand the raw target features to the injection graph: fc and its
                // norm run inside it now, so there is no separate encode pass
                const int64_t t_enc0 = ggml_time_us();
                batch_inject.n_tokens = n_chunk;
                std::memcpy(batch_inject.embd, features_buf.data(),
                            (size_t) n_chunk * n_embd_enc * sizeof(float));
                t_encode_us += ggml_time_us() - t_enc0;
                int32_t rc = 0;

                for (int32_t i = 0; i < n_chunk; ++i) {
                    batch_inject.pos[i]       = batch_in.pos[i_batch_beg[seq_id] + offset + i];
                    batch_inject.n_seq_id[i]  = 1;
                    batch_inject.seq_id[i][0] = seq_id;
                    batch_inject.logits[i]    = false;
                    // highest position written into the drafter's cache -- the
                    // retrieval driver needs it to know when the budget binds
                    se_pos_max = std::max(se_pos_max, batch_inject.pos[i]);
                }
                const int64_t t_inj0 = ggml_time_us();
                rc = llama_decode(ctx_dft, batch_inject);
                if (rc != 0) {
                    LOG_ERR("%s: llama_decode(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
                // npu_collect has to sit inside this meter. It reads the post-fc
                // hidden back, and that getter synchronizes -- which is where the
                // injection decode's real cost lands in NPU mode, since llama_decode
                // above only submits it. Leaving it outside put that wait in no
                // meter at all and made the drafter comparison look better than it
                // is: on the GPU path the same wait lands inside draft(), pulled in
                // by common_sampler_sample.
                if (npu_ctx) {
                    npu_collect(n_chunk, batch_inject.pos[0]);
                }

                t_inject_us += ggml_time_us() - t_inj0;
            }
        }

        // LLAMA_SPEC_PROC_SYNC=1: charge the inject graph to proc instead of to
        // whoever synchronizes next.
        //
        // llama_decode returns without waiting, so process() only measures the
        // submission. The kernels keep running and the wait lands on the first
        // getter that follows -- common_sampler_sample's llama_synchronize inside
        // sample_and_accept_n. Measured at b16 V2 on SM8650 that is 7.7ms charged
        // to proc and 8.3ms charged to accept for one inject graph, so neither
        // label describes its own work: proc reads too cheap and accept too dear.
        // Same inversion llama_synchronize after the target decode exists to stop
        // (see LLAMA_SPEC_VERIFY_TIMER in server-context.cpp), which was never
        // applied on this side.
        //
        // Gated and off by default for the same reason that one is: the wait is
        // only free if nothing between here and the next sync would have used it.
        // There are ~170 lines of server loop in that gap, so turning this on can
        // cost real overlap -- and the on/off delta in round latency is exactly a
        // measurement of how much.
        {
            static const bool proc_sync = getenv("LLAMA_SPEC_PROC_SYNC") != nullptr;
            if (proc_sync) {
                const int64_t t_sync0 = ggml_time_us();
                llama_synchronize(ctx_dft);
                t_inject_us += ggml_time_us() - t_sync0;
            }
        }

        if (gen_perf) {
            LOG_INF("spec_proc: extract_us = %" PRId64 ", encode_us = %" PRId64 ", inject_us = %" PRId64 "\n",
                    t_extract_us - t_ext_prev, t_encode_us - t_enc_prev, t_inject_us - t_inj_prev);
            t_ext_prev = t_extract_us;
            t_enc_prev = t_encode_us;
            t_inj_prev = t_inject_us;
        }

        return true;
    }

    // Pulls this chunk's post-fc hidden out of the injection decode and parks it
    // until draft() needs it.
    // src is the rows to hand over, or null to take them from the injection
    // decode's output. Which one depends on where fc runs: with fc on the NPU the
    // caller passes the raw target features straight through, and with fc on the
    // GPU there is a decode to read the post-fc hidden back from.
    // One entry point for both graph kinds. Table-carrying graphs take the token
    // id; embed-removed ones take its embedding row, fetched from the dumped
    // table. The row is 5 KB and id_last repeats across the flush loop, so the
    // one-row cache does most of the work.
    int32_t npu_call_draft(const float * rows, int32_t n, llama_pos pos, llama_token id_last, int32_t * out) {
        if (!npu_embed_mode) {
            return npu.draft(npu_ctx, rows, (int) n, (int) pos, (int32_t) id_last, out);
        }
        if (id_last != npu_embed_cached) {
            if (id_last < 0 || (npu_vocab > 0 && id_last >= npu_vocab)) {
                LOG_ERR("%s: id_last %d outside the embed table (vocab %d)\n",
                        __func__, (int) id_last, (int) npu_vocab);
                return -100;
            }
            fseek(npu_embed_fp, (long) id_last * (long) n_embd_dec * 2, SEEK_SET);
            if (fread(npu_embed_q.data(), 2, (size_t) n_embd_dec, npu_embed_fp) != (size_t) n_embd_dec) {
                LOG_ERR("%s: short read from the embed table at row %d\n", __func__, (int) id_last);
                return -100;
            }
            for (int32_t i = 0; i < n_embd_dec; ++i) {
                npu_embed_row[(size_t) i] = npu_embed_scale * (float) ((int32_t) npu_embed_q[(size_t) i] + npu_embed_offset);
            }
            npu_embed_cached = id_last;
        }
        return npu.draft_embed(npu_ctx, rows, (int) n, (int) pos, npu_embed_row.data(), out);
    }

    void npu_collect(int32_t n_chunk, llama_pos pos0, const float * src = nullptr) {
        const float * h = src;
        if (!h) {
            h = llama_get_embeddings_layer_inp(params.ctx_dft, 0);
        }
        if (!h) {
            GGML_ABORT("DFlash NPU: enc_norm_out not extracted -- dflash.cpp must set "
                       "res->t_layer_inp[0]");
        }

        // The bridge takes one starting position for the whole run, so the rows it
        // gets have to be contiguous. process() walks the batch in order, so they
        // are -- but a gap would silently place K/V at the wrong offsets.
        if (npu_pend_n == 0) {
            npu_pend_pos = pos0;
        } else if (pos0 != npu_pend_pos + npu_pend_n) {
            if (pos0 >= npu_pend_pos && pos0 < npu_pend_pos + npu_pend_n) {
                // The chunk overlaps what we already hold, which happens for the
                // same reason draft() has to truncate at n_past: llama.cpp hands
                // process() positions it has handed over before. The later rows
                // are the current ones, so drop the tail they replace rather than
                // the whole buffer -- discarding it would lose confirmed context.
                npu_pend_n = pos0 - npu_pend_pos;
                npu_pend.resize((size_t) npu_pend_n * npu_row);
            } else {
                LOG_WRN("%s: non-contiguous inject (%d after %d+%d); flushing\n",
                        __func__, (int) pos0, (int) npu_pend_pos, (int) npu_pend_n);
                npu_pend.clear();
                npu_pend_n   = 0;
                npu_pend_pos = pos0;
            }
        }

        npu_pend.insert(npu_pend.end(), h, h + (size_t) n_chunk * npu_row);
        npu_pend_n += n_chunk;

        // Commit whole slots' worth as they arrive, keeping the last partial one
        // for draft(). Without this the prompt's rows all wait here and go over
        // in one draft() call -- 99 bridge rounds for a 1585-token prompt, ~3.4s,
        // charged to the first decode round and so to the decode rate rather
        // than the prefill it is.
        //
        // The bound is what makes it safe. A verify batch is id_last plus at most
        // n_draft drafts, so it never exceeds npu_slots and never trips this;
        // only the prompt does, and the prompt's rows are all confirmed. Flushing
        // a decode batch here would inject the drafts the target rejected, which
        // is the defect draft() truncates at n_past to avoid.
        // Prefer the prefill graph when the .bin has one: it computes K/V only,
        // and its width is much larger than the draft graph's 16 slots. Same
        // values either way -- it just skips the noise attention, the MLP,
        // lm_head and the argmax, all of which the draft graph runs and discards.
        // Stops at npu_slots, not at npu_prefill_w: a prompt that is not a
        // multiple of the width would otherwise leave up to width-1 rows for the
        // draft path, which is the expensive one. The bridge takes a partial
        // batch -- it pads the rest with the encoding's zero and commits only the
        // rows given -- so the tail costs one prefill call instead of dozens of
        // draft calls. A 1023-row prompt is the bad case: one prefill call and
        // then 31 draft calls, ~1.2s, for want of this.
        //
        // The bound is still npu_slots, the same one the draft loop below uses,
        // so a verify batch (id_last plus at most n_draft, never more than
        // npu_slots) still cannot reach either loop.
        while (npu_prefill_w > 0 && npu_pend_n > npu_slots) {
            // Leave npu_slots rows behind. draft() has to inject at least one row
            // -- the bridge takes n_new >= 1 -- and taking the tail here would
            // empty the buffer and cost the round its draft.
            const int32_t n = std::min(npu_pend_n - npu_slots, npu_prefill_w);

            const int rc = npu.prefill(npu_ctx, npu_pend.data(), n, (int) npu_pend_pos);
            if (rc < 0) {
                LOG_ERR("%s: dflash_npu_prefill failed rc=%d (pos=%d, n=%d); falling back\n",
                        __func__, rc, (int) npu_pend_pos, (int) n);
                npu_prefill_w = 0;
                break;
            }
            npu_pend.erase(npu_pend.begin(), npu_pend.begin() + (size_t) n * npu_row);
            npu_pend_n   -= n;
            npu_pend_pos += n;
        }

        while (npu_pend_n > npu_slots) {
            const int rc = npu_call_draft(npu_pend.data(), npu_slots,
                                          npu_pend_pos, /*id_last=*/0, npu_flush_out.data());
            if (rc < 0) {
                LOG_ERR("%s: dflash_npu_draft failed rc=%d during prefill (pos=%d)\n",
                        __func__, rc, (int) npu_pend_pos);
                break;
            }
            npu_pend.erase(npu_pend.begin(), npu_pend.begin() + (size_t) npu_slots * npu_row);
            npu_pend_n   -= npu_slots;
            npu_pend_pos += npu_slots;
        }
    }

    // The NPU counterpart of draft(). The bridge injects and denoises in one call,
    // so the whole round happens here.
    void draft_npu(common_speculative_draft_params_vec & dparams) {
        auto & dp = dparams[0];
        if (!dp.drafting) {
            npu_pend.clear();
            npu_pend_n = 0;
            return;
        }

        if (npu_pend_n == 0) {
            LOG_WRN("%s: nothing to inject -- process() did not run before draft()\n", __func__);
            return;
        }

        // Keep only the rows the target actually confirmed. process() is handed the
        // batch the target just decoded, and that batch still holds the drafts it
        // rejected -- llama.cpp re-evaluates them every round rather than restoring
        // the draft context (server-context.cpp, TAG_SPEC_AVOID_DRAFT_REEVAL).
        //
        // Injecting them would be wrong twice over: the drafter would attend to
        // tokens that were never accepted, and the noise block sits at pos_base +
        // n_new, which would then land past the real end of the sequence. n_past is
        // the boundary -- positions below it are confirmed, and id_last is the token
        // that goes at n_past itself.
        const int32_t n_use = std::min(npu_pend_n, (int32_t) dp.n_past - npu_pend_pos);
        if (n_use <= 0) {
            LOG_WRN("%s: nothing confirmed to inject (n_past=%d, pending starts at %d)\n",
                    __func__, (int) dp.n_past, (int) npu_pend_pos);
            npu_pend.clear();
            npu_pend_n = 0;
            return;
        }

        int32_t n_draft = params.n_max;
        if (dp.n_max > 0) {
            n_draft = std::min(n_draft, dp.n_max);
        }
        // The graph is baked at one block size, so unlike the GPU path this cannot
        // shrink the block to n_draft -- it always denoises the full block and the
        // extra predictions are dropped. Same thing LLAMA_DFLASH_FULL_BLOCK does.
        n_draft = std::min(n_draft, npu_block - 1);

        std::vector<int32_t> out(npu_block - 1);

        // A prompt injects more rows than the graph has slots, so it takes several
        // runs. Only the last one's tokens are the draft; the earlier ones run to
        // fill K/V and their output is discarded. The graph produces K/V and logits
        // together, so there is no cheaper inject-only path to take here.
        // The bridge call is the whole drafter round: quantize, mask, execute on the
        // NPU, append K/V, sample. Timed separately because the drafter no longer
        // shows up in any of llama.cpp's meters once it runs off-device.
        const int64_t t_npu0 = ggml_time_us();

        int32_t rc   = -1;
        int32_t done = 0;
        while (done < n_use) {
            const int32_t n = std::min(npu_slots, n_use - done);
            rc = npu_call_draft(npu_pend.data() + (size_t) done * npu_row, n,
                                npu_pend_pos + done, dp.id_last,
                                out.data());
            if (rc < 0) {
                LOG_ERR("%s: dflash_npu_draft failed rc=%d (n=%d, pos=%d)\n",
                        __func__, rc, n, (int) (npu_pend_pos + done));
                break;
            }
            done += n;
        }

        LOG_INF("spec_npu: draft_us = %" PRId64 ", n_inject = %d, pos_base = %d, n_past = %d\n",
                ggml_time_us() - t_npu0, (int) n_use, (int) npu_pend_pos, (int) dp.n_past);

        npu_pend.clear();
        npu_pend_n = 0;

        if (rc < 0) {
            return;
        }

        auto & result = *dp.result;
        for (int32_t i = 0; i < n_draft && i < rc; ++i) {
            result.push_back(out[i]);
        }

        if (result.size() < (size_t) params.n_min) {
            result.clear();
        }
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        if (npu_ctx) {
            draft_npu(dparams);
            return;
        }

        auto & ctx_dft = params.ctx_dft;

        // Counterpart of spec_npu, so the two drafters can be compared with the same
        // instrument. Covers the decode and the sampling loop together on purpose:
        // llama_decode returns without waiting, so the decode's real cost only lands
        // when common_sampler_sample synchronizes. Timing the decode alone would
        // report the submission and flatter this path.
        const int64_t t_gpu0 = ggml_time_us();

        common_batch_clear(batch);

        // build one batch holding every drafting sequence's noise block into a single decode)
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.n_past;

            int32_t n_draft = params.n_max;
            if (dp.n_max > 0) {
                n_draft = std::min(n_draft, dp.n_max);
            }

            // The block fed to the draft is normally sized to n_max, which makes
            // drafting cheaper but deviates from the trained block_size. Setting
            // LLAMA_DFLASH_FULL_BLOCK=1 always denoises a full block and keeps only
            // the first n_draft predictions, to measure what that truncation costs.
            static const bool full_block = getenv("LLAMA_DFLASH_FULL_BLOCK") != nullptr;

            const int32_t n_block_tokens = n_draft + 1; // id_last + n_draft * <mask>
            const int32_t n_batch_tokens = full_block ? block_size : n_block_tokens;

            i_block_beg[seq_id] = batch.n_tokens;
            n_block    [seq_id] = n_block_tokens;   // how many predictions we read back
            for (int32_t i = 0; i < n_batch_tokens; ++i) {
                common_batch_add(batch, i == 0 ? dp.id_last : mask_token_id, n + i, { seq_id }, true);
            }
        }

        if (batch.n_tokens == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_decode(ctx_dft, batch);
        if (ret != 0) {
            LOG_WRN("%s: llama_decode returned %d\n", __func__, ret);
            return;
        }

        // LLAMA_DFLASH_SPLIT_DRAFT=1: split spec_gpu into the forward and the
        // sampling that follows it, so it can be put next to the NPU path's exec
        // and sample. Needs an explicit wait -- llama_decode only submits, and the
        // cost otherwise lands in whichever getter synchronizes first, which here
        // is common_sampler_sample. That wait is normally overlapped, so this
        // changes what it measures and is off by default.
        static const bool split_draft = getenv("LLAMA_DFLASH_SPLIT_DRAFT") != nullptr;

        int64_t t_fwd_us = 0;
        if (split_draft) {
            llama_synchronize(ctx_dft);
            t_fwd_us = ggml_time_us() - t_gpu0;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                common_sampler_sample(smpl, ctx_dft, beg + i, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                if (cur_p->data[0].p < params.p_min) {
                    break;
                }

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }

        // The drafter's scores have to be taken here, not in accept(): the DFlash
        // graph is dual-mode (dflash.cpp:153) and the injection pass that runs
        // between here and accept() only projects and writes K/V -- it builds no
        // attention at all, so by then the tap is empty. Averaging the mask rows
        // now also matches what we want: row 0 is the anchor and its output is
        // discarded by the read loop above.
        if (ap_on) {
            ap_capture_draft();
        }

        const int64_t t_gpu_us = ggml_time_us() - t_gpu0;
        if (split_draft) {
            LOG_INF("spec_gpu: draft_us = %" PRId64 ", fwd_us = %" PRId64 ", sample_us = %" PRId64
                    ", n_tokens = %d\n",
                    t_gpu_us, t_fwd_us, t_gpu_us - t_fwd_us, (int) batch.n_tokens);
        } else {
            LOG_INF("spec_gpu: draft_us = %" PRId64 ", n_tokens = %d\n",
                    t_gpu_us, (int) batch.n_tokens);
        }
    }

    void ap_capture_draft() {
        uint32_t n_kv = 0, n_tok = 0, n_pos = 0;
        const float * s = llama_get_attn_scores(params.ctx_dft, &n_kv, &n_tok);
        const llama_pos * p = llama_get_attn_score_positions(params.ctx_dft, &n_pos);

        ap_row_d.clear();
        ap_pos_d.clear();
        if (s == nullptr || p == nullptr || n_kv == 0 || n_tok == 0 || n_pos < n_kv) {
            return;
        }

        const uint32_t r0 = n_tok > 1 ? 1 : 0;   // skip the anchor row
        ap_row_d.assign(n_kv, 0.0f);
        for (uint32_t r = r0; r < n_tok; ++r) {
            for (uint32_t i = 0; i < n_kv; ++i) {
                ap_row_d[i] += s[(size_t) r * n_kv + i];
            }
        }
        const float inv = 1.0f / (float) std::max<uint32_t>(1, n_tok - r0);
        for (auto & v : ap_row_d) {
            v *= inv;
        }
        ap_pos_d.assign(p, p + n_kv);
    }

    // Chunk-mean a score row onto the position axis. Columns are cache cells, so
    // the caller passes the positions that go with them; a cell may be empty (-1)
    // or hold a position beyond the confirmed context (the current block), and
    // both are skipped. Returns chunk index -> mean.
    std::vector<float> ap_chunk_means(const float * row, const llama_pos * pos,
                                      uint32_t n_kv, llama_pos pos_end, uint32_t n_chunks) const {
        std::vector<float> sum(n_chunks, 0.0f);
        std::vector<uint32_t> cnt(n_chunks, 0);
        for (uint32_t i = 0; i < n_kv; ++i) {
            const llama_pos p = pos[i];
            if (p < 0 || p >= pos_end) {
                continue;
            }
            const uint32_t c = (uint32_t) p / se_chunk;
            if (c < n_chunks) {
                sum[c] += row[i];
                cnt[c]++;
            }
        }
        for (uint32_t c = 0; c < n_chunks; ++c) {
            sum[c] = cnt[c] ? sum[c] / (float) cnt[c] : -INFINITY;
        }
        return sum;
    }

    static std::vector<uint32_t> ap_topk(const std::vector<float> & means, uint32_t k) {
        std::vector<uint32_t> idx(means.size());
        for (uint32_t i = 0; i < idx.size(); ++i) {
            idx[i] = i;
        }
        k = std::min<uint32_t>(k, (uint32_t) idx.size());
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](uint32_t a, uint32_t b) { return means[a] > means[b]; });
        idx.resize(k);
        return idx;
    }

    std::string ap_chunk_text(uint32_t c) const {
        std::string s;
        for (uint32_t p = c * se_chunk; p < (c + 1) * se_chunk && p < ap_tok.size(); ++p) {
            if (ap_tok[p] < 0) {
                continue;
            }
            s += common_token_to_piece(params.ctx_dft, ap_tok[p]);
            // Log preview length. Truncated to 48 chars by default, but when chunk selection must be
            // checked against the actual text, LLAMA_DFLASH_SE_TEXT raises it up to 400 chars.
            if (s.size() > (getenv("LLAMA_DFLASH_SE_TEXT") ? 400u : 48u)) {
                break;
            }
        }
        for (auto & ch : s) {
            if (ch == '\n' || ch == '\r' || ch == '\t') {
                ch = ' ';
            }
        }
        return s;
    }

    // Does the target's attention predict the drafter's? That is the premise
    // SpecExtend rests on, and nothing here selects anything -- the run being
    // measured is the ordinary full-context one.
    void attn_probe(uint16_t n_accepted) {
        se_round++;
        if ((se_round % ap_every) != 0) {
            return;
        }

        uint32_t nk_t = 0, nt_t = 0, np_t = 0;
        const float * s_t = llama_get_attn_scores(params.ctx_tgt, &nk_t, &nt_t);
        const llama_pos * p_t = llama_get_attn_score_positions(params.ctx_tgt, &np_t);

        // the drafter's side was captured in draft(), before the injection pass
        const uint32_t nk_d = (uint32_t) ap_row_d.size();
        const float * s_d = ap_row_d.empty() ? nullptr : ap_row_d.data();
        const llama_pos * p_d = ap_pos_d.empty() ? nullptr : ap_pos_d.data();

        if (!s_t || !s_d || !p_t || !p_d || np_t < nk_t) {
            LOG_INF("%s: ap round=%lld -- scores unavailable (tgt %u/%u, dft %u)\n",
                    __func__, (long long) se_round, nk_t, np_t, nk_d);
            return;
        }

        const llama_pos pos_end = se_pos_max + 1;   // confirmed context, excludes the block
        if (pos_end <= (llama_pos) se_chunk) {
            return;
        }
        const uint32_t n_chunks = ((uint32_t) pos_end + se_chunk - 1) / se_chunk;

        // Target: the row of the last accepted token. Drafter: the mask rows, which
        // are the ones that actually produce the draft -- row 0 is the anchor and
        // its output is discarded (see the read loop in draft()).
        std::vector<float> row_t(nk_t, 0.0f);
        {
            const uint32_t r = std::min<uint32_t>(n_accepted, nt_t - 1);
            std::copy(s_t + (size_t) r * nk_t, s_t + (size_t) (r + 1) * nk_t, row_t.begin());
        }

        const auto m_t = ap_chunk_means(row_t.data(), p_t, nk_t, pos_end, n_chunks);
        const auto m_d = ap_chunk_means(s_d,          p_d, nk_d, pos_end, n_chunks);

        const uint32_t k = std::max<uint32_t>(1, std::min<uint32_t>(16, n_chunks / 2));
        const auto top_t = ap_topk(m_t, k);
        const auto top_d = ap_topk(m_d, k);

        const std::set<uint32_t> set_t(top_t.begin(), top_t.end());
        const std::set<uint32_t> set_d(top_d.begin(), top_d.end());
        const uint32_t recent_lo = n_chunks > k ? n_chunks - k : 0;

        uint32_t both = 0, t_recent = 0, d_recent = 0;
        for (uint32_t c : top_t) {
            if (set_d.count(c)) { both++; }
            if (c >= recent_lo)  { t_recent++; }
        }
        for (uint32_t c : top_d) {
            if (c >= recent_lo)  { d_recent++; }
        }

        // sink magnitude: how much of the row sits on position 0's chunk
        const auto & mean_of = [](const std::vector<float> & m) {
            double s = 0.0; uint32_t n = 0;
            for (float v : m) { if (std::isfinite(v)) { s += v; n++; } }
            return n ? s / n : 0.0;
        };

        LOG_INF("%s: ap round=%lld pos_end=%d chunks=%u k=%u | tgt^dft=%u/%u (%.0f%%) "
                "tgt^recent=%u dft^recent=%u | chunk0 tgt=%.2fx dft=%.2fx avg\n",
                __func__, (long long) se_round, (int) pos_end, n_chunks, k,
                both, k, 100.0 * both / k, t_recent, d_recent,
                m_t[0] / std::max(1e-12, mean_of(m_t)),
                m_d[0] / std::max(1e-12, mean_of(m_d)));

        for (uint32_t i = 0; i < std::min<uint32_t>(3, k); ++i) {
            LOG_INF("%s: ap   tgt#%u chunk=%u pos=%u..%u '%s'\n", __func__, i, top_t[i],
                    top_t[i] * se_chunk, (top_t[i] + 1) * se_chunk - 1, ap_chunk_text(top_t[i]).c_str());
            LOG_INF("%s: ap   dft#%u chunk=%u pos=%u..%u '%s'\n", __func__, i, top_d[i],
                    top_d[i] * se_chunk, (top_d[i] + 1) * se_chunk - 1, ap_chunk_text(top_d[i]).c_str());
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        if (ap_on) {
            attn_probe(n_accepted);
            return;
        }

        if (se_budget == 0) {
            return;
        }

        se_round++;

        // Everything injected so far still fits -- nothing to leave out yet.
        const int64_t n_ctx_pos = (int64_t) se_pos_max + 1;
        if (n_ctx_pos <= (int64_t) se_budget) {
            se_keep.clear();
            llama_set_kv_select(params.ctx_dft, nullptr, 0);
            return;
        }

        // Between refreshes keep the current selection and just admit whatever was
        // written this round -- the newest positions are the ones the next draft
        // continues from, and their score does not exist yet anyway.
        if ((se_round % se_every) != 0) {
            for (llama_pos p = se_pos_max - (llama_pos) n_accepted + 1; p <= se_pos_max; ++p) {
                if (p >= 0) {
                    se_keep.push_back(p);
                }
            }
            std::sort(se_keep.begin(), se_keep.end());
            se_keep.erase(std::unique(se_keep.begin(), se_keep.end()), se_keep.end());
            llama_set_kv_select(params.ctx_dft, se_keep.data(), (int32_t) se_keep.size());
            return;
        }

        uint32_t n_kv = 0, n_tok = 0;
        const float * scores = llama_get_attn_scores(params.ctx_tgt, &n_kv, &n_tok);
        if (scores == nullptr || n_kv == 0 || n_tok == 0) {
            return;
        }

        // The query row is only known once accept has run: row 0 is the anchor and
        // row i the i-th drafted position, so the last accepted one is n_accepted.
        const uint32_t row = std::min<uint32_t>(n_accepted, n_tok - 1);
        const float * srow = scores + (size_t) row * n_kv;

        // Chunk means over the cached positions. n_kv is the padded cache width, so
        // clamp to what has actually been written.
        const uint32_t n_pos    = (uint32_t) std::min<int64_t>(n_ctx_pos, n_kv);
        const uint32_t n_chunks = (n_pos + se_chunk - 1) / se_chunk;
        const uint32_t k_want   = std::max<uint32_t>(1, se_budget / se_chunk);

        std::vector<std::pair<float, uint32_t>> ranked;
        ranked.reserve(n_chunks);
        for (uint32_t c = 0; c < n_chunks; ++c) {
            const uint32_t beg = c * se_chunk;
            const uint32_t end = std::min(beg + se_chunk, n_pos);
            float sum = 0.0f;
            for (uint32_t i = beg; i < end; ++i) {
                sum += srow[i];
            }
            ranked.emplace_back(sum / (float) (end - beg), c);
        }

        const uint32_t k = std::min<uint32_t>(k_want, n_chunks);
        std::partial_sort(ranked.begin(), ranked.begin() + k, ranked.end(),
                          [](const auto & a, const auto & b) { return a.first > b.first; });

        se_keep.clear();
        se_keep.reserve((size_t) k * se_chunk);
        for (uint32_t i = 0; i < k; ++i) {
            const uint32_t beg = ranked[i].second * se_chunk;
            const uint32_t end = std::min(beg + se_chunk, n_pos);
            for (uint32_t p = beg; p < end; ++p) {
                se_keep.push_back((llama_pos) p);
            }
        }
        std::sort(se_keep.begin(), se_keep.end());

        // Diagnostic: if the selector is working, and recency is what matters here,
        // the kept set should look like the recent window. Report how much of it
        // actually does, plus where the attention peak sits relative to the head.
        if (se_debug && (se_round % (se_every * 8)) == 0) {
            float srow_mean = 0.0f;
            for (uint32_t i = 0; i < n_pos; ++i) {
                srow_mean += srow[i];
            }
            srow_mean /= (float) std::max<uint32_t>(1, n_pos);

            const llama_pos lo = (llama_pos) n_pos - (llama_pos) se_budget;
            size_t in_recent = 0;
            for (llama_pos p : se_keep) {
                if (p >= lo) { in_recent++; }
            }
            uint32_t amax = 0;
            for (uint32_t i = 1; i < n_pos; ++i) {
                if (srow[i] > srow[amax]) { amax = i; }
            }
            LOG_INF("%s: se_dbg round=%lld n_pos=%u row=%u/%u argmax=%u (%+d from head) "
                    "keep=%zu recent_overlap=%.0f%%\n",
                    __func__, (long long) se_round, n_pos, row, n_tok, amax,
                    (int) amax - (int) n_pos + 1, se_keep.size(),
                    100.0 * (double) in_recent / (double) std::max<size_t>(1, se_keep.size()));

            // Which chunks survived, as a map over the whole context: '#' kept,
            // '.' dropped. The tail of this string is the recent region, so a run
            // of dots on the right is a hole in what the drafter just wrote.
            std::set<uint32_t> kept;
            for (uint32_t i = 0; i < k; ++i) {
                kept.insert(ranked[i].second);
            }
            std::string map;
            map.reserve(n_chunks);
            for (uint32_t c = 0; c < n_chunks; ++c) {
                map += kept.count(c) ? '#' : '.';
            }
            LOG_INF("%s: se_map  [%s]  (oldest -> newest, %u chunks of %u)\n",
                    __func__, map.c_str(), n_chunks, se_chunk);

            for (uint32_t i = 0; i < std::min<uint32_t>(3, k); ++i) {
                const uint32_t c = ranked[i].second;
                LOG_INF("%s: se_top  #%u chunk=%u pos=%u..%u score=%.2fx  '%s'\n",
                        __func__, i, c, c * se_chunk,
                        std::min((c + 1) * se_chunk, n_pos) - 1,
                        ranked[i].first / std::max(1e-12f, srow_mean),
                        ap_chunk_text(c).c_str());
            }
        }

        llama_set_kv_select(params.ctx_dft, se_keep.data(), (int32_t) se_keep.size());
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    llama_batch batch;

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_out(llama_get_model(ctx_dft));
        GGML_ASSERT(n_embd == llama_model_n_embd(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        const int32_t n_b = (int32_t) llama_n_batch(ctx_dft);
        batch = llama_batch_init(/*n_tokens=*/ n_b, /*embd=*/ n_embd, /*n_seq_max=*/ 1);
        // llama_batch_init allocates only one of token/embd; MTP needs both.
        // TODO: fix, how to call without malloc
        batch.token = (llama_token *) malloc(sizeof(llama_token) * n_b);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt;
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_mtp() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();

        if (batch.token != nullptr) {
            free(batch.token);
            batch.token = nullptr;
        }
        llama_batch_free(batch);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);

        if (pos_max < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / logits=1 on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    bool process(const llama_batch & batch_in) override {
        if (batch_in.n_tokens <= 0) {
            return true;
        }

        // TODO: how to make it work with vision tokens?
        if (batch_in.token == nullptr || batch_in.embd != nullptr) {
            return true;
        }

        const int32_t n_tokens = batch_in.n_tokens;

        // remember the frist and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                GGML_ASSERT(batch_in.n_seq_id[k] == 1);

                if (batch_in.seq_id[k][0] == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared) {
            common_batch_clear(batch);

            for (int k = 0; k < n_tokens; ++k) {
                common_batch_add(batch, batch_in.token[k], batch_in.pos[k], { batch_in.seq_id[k][0] }, 0);
            }

            // shift the tgt embeddings to the right by one position
            // assumes that the tokens in the batch are sequential for each sequence
            // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
            //                                                       ^--- this is a problem
            // TODO:this is generally true, but would be nice to assert it
            {
                const float * h_tgt = llama_get_embeddings_nextn(ctx_tgt);
                std::memcpy(batch.embd + (size_t) 1 * n_embd, h_tgt, row_bytes * (n_tokens-1));
            }

            // fill the pending embeddings from a previous run
            auto set_h = [&](int idx, const float * h_row) {
                std::memcpy(batch.embd + (size_t) idx * n_embd, h_row, row_bytes);
            };

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_beg[seq_id] < 0) {
                    continue;
                }

                set_h(i_batch_beg[seq_id], pending_h[seq_id].data());
            }

            auto * mem_dft = llama_get_memory(ctx_dft);

            bool ok = true;
            for (int head = 0; head < n_mtp_layers; ++head) {
                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_batch_beg[seq_id] < 0) {
                            continue;
                        }
                        llama_memory_seq_rm(mem_dft, seq_id, batch_in.pos[i_batch_beg[seq_id]], -1);
                    }
                    llama_set_nextn_layer_offset(ctx_dft, head);
                }

                const int32_t rc = llama_decode(ctx_dft, batch);
                if (rc != 0) {
                    SPC_ERR("llama_decode(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                            head, (int) rc, (int) batch_in.pos[0]);
                    ok = false;
                    break;
                }
            }

            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            }
            if (!ok) {
                return false;
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            verify_h_rows[seq_id] = n_rows;
            verify_h[seq_id].resize((size_t) n_rows * n_embd);

            for (int32_t i = 0; i < n_rows; ++i) {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, i_batch_beg[seq_id] + i);
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (n_rows - 1) * n_embd, row_bytes);
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            common_batch_add(batch, dp.id_last, dp.n_past, { seq_id }, true);
            std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, pending_h[seq_id].data(), row_bytes);

            i_last[seq_id] = batch.n_tokens - 1;

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        int i = 0;

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < n_past
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is n_past, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].n_past, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            int ret = llama_decode(ctx_dft, batch);
            if (ret != 0) {
                SPC_ERR("llama_decode[%d] returned %d\n", i, ret);
                break;
            }

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            common_batch_clear(batch);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        common_batch_add(batch, tok, dp.n_past + t, { seq_id }, t == n_rows - 1);
                        std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd,
                                    chain_h[seq_id].data() + (size_t) t * n_embd, row_bytes);
                    }
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    common_batch_add(batch, id, dp.n_past, { seq_id }, true);
                    std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, h_row, row_bytes);
                } else {
                    common_batch_add(batch, id, dp.n_past + i + 1, { seq_id }, true);
                    std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, h_row, row_bytes);
                }

                i_last[seq_id] = batch.n_tokens - 1;
            }

            if (batch.n_tokens == 0) {
                break;
            }

            ++i;
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
    }

    bool need_embd() const override {
        return false;
    }

    bool need_embd_nextn() const override {
        return true;
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    bool save_dynamic;
    bool save_static;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft,
            const std::string & path_static,
            const std::string & path_dynamic,
            bool save_dynamic,
            bool save_static)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq)
        , params(params.ngram_cache)
        , n_draft(n_draft)
        , save_dynamic(save_dynamic)
        , save_static(save_static)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                path_static.empty() ? "none" : path_static.c_str(),
                path_dynamic.empty() ? "none" : path_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!path_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(path_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (...) {
                SPC_ERR("failed to open static lookup cache: %s", path_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!path_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(path_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (...) {
                SPC_ERR("failed to open dynamic lookup cache: %s", path_dynamic.c_str());
                GGML_ABORT("Couldn't read dynamic lookup cache");
            }
        }
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        if (sinfo.cache_size < prompt.size() + 1) {
            llama_tokens tokens_new;
            tokens_new.reserve(prompt.size() + 1 - sinfo.cache_size);
            for (size_t j = sinfo.cache_size; j < prompt.size(); ++j) {
                tokens_new.push_back(prompt[j]);
            }
            tokens_new.push_back(dparams.id_last); // add the last token

            // Update context ngram cache with new dparams.prompt:
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    tokens_new, tokens_new.size(), false);
            sinfo.cache_size = prompt.size() + 1;
        }

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static common_speculative_impl_ngram_cache create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq,
        const std::string & path_static,
        const std::string & path_dynamic) {
    uint16_t n_draft = 8; // TODO get from config?

    // TODO bool param in common/common.h to set save_static/save_dynamic?
    bool save_static = false;
    bool save_dynamic = false;

    common_speculative_impl_ngram_cache state(config.params, n_seq, n_draft, path_static, path_dynamic, save_static, save_dynamic);

    return state;
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:          return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:  return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:  return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:     return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:  return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:  return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:   return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:     return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:   return "ngram-cache";
        default:                                    return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return n_max;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    if (has_draft) {
        result.devices               = params_spec.devices;
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;
    result.n_outputs_max = params.n_parallel;

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    llama_context_ptr context;
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
    GGML_ASSERT(has_draft || spec_mtp);

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_TRC("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        llama_model * model_dft = llama_model_load_from_file(params.model.path.c_str(), mparams);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_TRC("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        bool has_draft_simple = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE));
        bool has_draft_eagle3 = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3)) && params.draft.ctx_dft != nullptr;
        bool has_draft_mtp    = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_MTP))    && params.draft.ctx_dft != nullptr;
        bool has_draft_dflash = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)) && params.draft.ctx_dft != nullptr;



        bool has_ngram_cache   = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_CACHE));
        bool has_ngram_simple  = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE));
        bool has_ngram_map_k   = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K));
        bool has_ngram_map_k4v = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V));
        bool has_ngram_mod     = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MOD));

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 10);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        if (has_ngram_simple) {
            // This implementation can guess a lot of tokens without any draft model.
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, params));
        }
        if (has_ngram_map_k) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K, params));
        }
        if (has_ngram_map_k4v) {
            // This implementation can guess tokens with high acceptance rate but is more expensive.
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, params));
        }
        if (has_ngram_mod) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, params));
        }
        if (has_ngram_cache) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, params));
        }
        if (has_draft_simple) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, params));
        }
        if (has_draft_eagle3) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, params));
        }
        if (has_draft_mtp) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, params));
        }
        if (has_draft_dflash) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, params));
        }
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                auto state = create_state_ngram_cache(
                        config, n_seq,
                        params.ngram_cache.lookup_cache_static,
                        params.ngram_cache.lookup_cache_dynamic);
                impls.push_back(std::make_unique<common_speculative_impl_ngram_cache>(state));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    auto * result = new common_speculative {
        /* .dparams   = */ common_speculative_draft_params_vec(n_seq),
        /* .impls     = */ std::move(impls),
        /* .impl_last = */ std::vector<common_speculative_impl *>(n_seq, nullptr)
    };

    return result;
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

bool common_speculative_process(common_speculative * spec, const llama_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

bool common_speculative_need_embd(common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->need_embd()) {
            return true;
        }
    }

    return false;
}

bool common_speculative_need_embd_nextn(common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->need_embd_nextn()) {
            return true;
        }
    }

    return false;
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    for (auto & impl : spec->impls) {
        const int64_t t_draft_prev = impl->t_draft_us;
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }
        // t_draft_us is only reported as a run total, which cannot show how draft
        // generation and target verification divide up a single decode step
        if (impl->gen_perf) {
            LOG_INF("spec_step: impl = %s, draft_us = %" PRId64 "\n",
                    common_speculative_type_to_str(impl->type).c_str(), impl->t_draft_us - t_draft_prev);
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            auto & result = *dp.result;

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                dp.drafting = false;

                if (dp.n_max > 0) {
                    if (!result.empty() && (int) result.size() > dp.n_max) {
                        SPC_DBG("truncating draft to %d tokens\n", dp.n_max);
                        result.resize(dp.n_max);
                    }
                }

                if (!result.empty()) {
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    common_speculative_impl * impl = spec->impl_last[seq_id];

    GGML_ASSERT(impl);

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());
    }
}
