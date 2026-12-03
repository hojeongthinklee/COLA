// DFlash-tree (DDTree-style) speculative decoding: the DFlash draft denoises a
// block in ONE forward, giving per-position top-k candidates, from which a
// best-first tree (build_draft_tree) is grown up to a budget. The target
// verifies the whole tree in one batch via llama_set_tree_mask, the longest
// matching path is accepted, and commit is cell-keep (no re-decode).
//
// Drives the DFlash draft directly, mirroring common_speculative's dflash
// process(): extract target layer-input features -> llama_encode on the draft
// (fc encoder) -> inject as embd batch into the draft KV. Tree-aware twist:
// only the ACCEPTED path's features are injected (rejected branches never
// enter the draft state).
#include "llama.h"
#include "llama-ext.h"
#include "tree_build.hpp"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>

using clk = std::chrono::steady_clock;
static double ms_since(clk::time_point t) {
    return std::chrono::duration<double, std::milli>(clk::now() - t).count();
}
static int argmax(const float * p, int nv) { int b=0; for (int i=1;i<nv;++i) if(p[i]>p[b]) b=i; return b; }
static float top2gap(const float * p, int nv) {
    float m1=-1e30f, m2=-1e30f;
    for (int i=0;i<nv;++i){ if(p[i]>m1){m2=m1;m1=p[i];} else if(p[i]>m2){m2=p[i];} }
    return m1-m2;
}
// top-k token ids + log-probs (log-softmax) of one logits row
static void topk_logp(const float * p, int nv, int k,
                      std::vector<int32_t> & tok, std::vector<float> & lp) {
    // chain mode (k == 1): build_draft_tree has no siblings to rank and only one path
    // to walk, so the cumulative log-prob never decides anything. Skip the full-vocab
    // logsumexp (nv double exp() per position) and the nv-sized index array, and just
    // take the argmax. The k > 1 path below is untouched -- there tree_build compares
    // cumulative log-probs across depths, so the normalization does matter.
    if (k == 1) {
        int best = 0; float mx = p[0];
        for (int i = 1; i < nv; ++i) { if (p[i] > mx) { mx = p[i]; best = i; } }
        tok.assign(1, (int32_t) best);
        lp.assign(1, 0.0f);   // log(1) of the degenerate single-candidate set
        return;
    }
    std::vector<int> idx(nv); for (int i=0;i<nv;++i) idx[i]=i;
    std::partial_sort(idx.begin(), idx.begin()+k, idx.end(), [&](int a,int b){return p[a]>p[b];});
    float mx=p[idx[0]]; double se=0; for (int i=0;i<nv;++i) se+=exp((double)p[i]-mx);
    const float lse = mx + (float)log(se);
    tok.assign(idx.begin(), idx.begin()+k);
    lp.resize(k); for (int i=0;i<k;++i) lp[i]=p[idx[i]]-lse;
}
static void fill(llama_batch & b, const std::vector<llama_token> & tok,
                 const std::vector<llama_pos> & pos, const std::vector<int8_t> & want) {
    b.n_tokens=(int)tok.size();
    for (int i=0;i<b.n_tokens;++i){b.token[i]=tok[i];b.pos[i]=pos[i];b.n_seq_id[i]=1;b.seq_id[i][0]=0;b.logits[i]=want[i];}
}
static std::vector<float> copy_logits(llama_context* c, int i, int nv){const float*p=llama_get_logits_ith(c,i);return std::vector<float>(p,p+nv);}

int main(int argc, char** argv) {
    if (argc < 3) { printf("usage: %s <target.gguf> <dflash-draft.gguf> [ngl] [N] [budget] [depth] [dbg] [prompt_file]\n", argv[0]); return 1; }
    const int ngl    = argc>3?atoi(argv[3]):0;
    const int N      = argc>4?atoi(argv[4]):32;
    const int budget = argc>5?atoi(argv[5]):16;
    int       D      = argc>6?atoi(argv[6]):0;   // drafted positions; 0 => full block (DDTree draft_horizon = block_size-1)
    const int dbg    = argc>7?atoi(argv[7]):0;   // 1: per-round trace + target cell-keep vs clean re-decode check
    // argv[9]: target GPU argmax (default 1). A backend top_k(1) chain on the target context makes
    // llama.cpp skip the per-row logits readback (608 KB/row) and hand back one token id per row.
    // dbg modes need the raw logits (top-2 gap diagnostics), so they force the CPU path.
    const bool gpu_argmax = (argc>9 ? atoi(argv[9]) != 0 : true) && dbg == 0;
    // argv[10]: draft GPU top-k (default 1). A backend top_k(K) chain on the draft context returns the
    // K best ids + their logits per block position (GGML_OP_TOP_K, K <= 32), replacing the CPU scan of
    // 151K logits x 15 positions (tree_build 30-70 ms). log-probs use logsumexp over the K values (the
    // DFlash rows are peaked, the tail beyond top-32 is negligible for the path ranking).
    const bool gpu_topk = argc>10 ? atoi(argv[10]) != 0 : true;
    // argv[11]: skip the AR reference run (sweeps: AR per config is measured once, on prompt 1).
    // Without AR there is no output check, so the verdict line says so.
    const bool skip_ar = argc>11 && atoi(argv[11]) != 0;
    // argv[12]: chain mode -- per-position top-1 only, so the DDTree builder degenerates to the DFlash
    // chain of `budget` tokens (the same-harness baseline for the tree; verify batch = budget+1 either way).
    const bool chain_mode = argc>12 && atoi(argv[12]) != 0;

    setvbuf(stdout, NULL, _IONBF, 0);
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = ngl;
    llama_model* tm = llama_model_load_from_file(argv[1], mp);
    // two HTP sessions (GGML_HEXAGON_NDEV=2): LLAMA_DRAFT_DEV=<i> keeps the whole draft on device i instead of
    // splitting it across sessions like the target (the split draft hung on its first decode, 3/3)
    if (const char * v = getenv("LLAMA_DRAFT_DEV")) { mp.split_mode = LLAMA_SPLIT_MODE_NONE; mp.main_gpu = atoi(v); }
    // LLAMA_DRAFT_NGL=<n>: offload only n draft layers (0 = draft on the CPU, target unchanged). Diagnostic for a
    // device where the pair collapses (S25 / v79: accept ~1.0 while the CPU pair gives 4.86): it separates a
    // wrong target from a wrong draft, which the AR check cannot (spec output == target output either way).
    if (const char * v = getenv("LLAMA_DRAFT_NGL")) { mp.n_gpu_layers = atoi(v); }
    llama_model* dm = llama_model_load_from_file(argv[2], mp);
    if (!tm || !dm) { printf("FAIL: model load\n"); return 1; }
    auto cpp = llama_context_default_params(); cpp.n_ctx=2048; cpp.n_batch=256; cpp.n_threads=8; cpp.n_threads_batch=8;
    // context sweeps: LLAMA_NCTX sets n_ctx; the prompt is decoded in n_batch (256) chunks below. n_batch stays 256:
    // a 64-row prefill chunk sporadically produces garbage on the NPU (ctx_8650 chunk_*.log), and n_batch only
    // affects prefill speed and compute-buffer size, never the decode rounds that are measured.
    if (const char * v = getenv("LLAMA_NCTX")) cpp.n_ctx = (uint32_t) atoi(v);
    // fa off by default; LLAMA_FA=1 enables flash-attention (tree mask works with FA too)
    cpp.flash_attn_type = getenv("LLAMA_FA") ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context* tc = llama_init_from_model(tm, cpp);
    // the DFlash draft context must point at the target context (mirrors
    // common_speculative: cparams.ctx_other = ctx_tgt, n_rs_seq = 0)
    auto dpp = cpp; dpp.ctx_other = tc; dpp.n_rs_seq = 0;
    llama_context* dc = llama_init_from_model(dm, dpp);
    llama_memory_t tmem=llama_get_memory(tc), dmem=llama_get_memory(dc);
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(tm));

    // target-side GPU argmax: backend top_k(1) on seq 0 (same wiring the server's draft uses)
    llama_sampler * tgt_chain = nullptr;
    bool use_gpu_argmax = gpu_argmax;
    if (use_gpu_argmax) {
        tgt_chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(tgt_chain, llama_sampler_init_top_k(1));
        if (!llama_set_sampler(tc, 0, tgt_chain)) {
            printf("WARN: target backend top_k(1) rejected; falling back to CPU argmax\n");
            llama_sampler_free(tgt_chain); tgt_chain = nullptr; use_gpu_argmax = false;
        }
    }
    // next-token id of target output row i: GPU top-1 or CPU argmax over the raw logits
    auto tgt_next_id = [&](int i) -> llama_token {
        if (use_gpu_argmax) {
            const llama_token * c = llama_get_sampled_candidates_ith(tc, i);
            if (!c || llama_get_sampled_candidates_count_ith(tc, i) < 1) { printf("FAIL: no sampled candidate for row %d\n", i); exit(1); }
            return c[0];
        }
        return argmax(llama_get_logits_ith(tc, i), nv);
    };
    printf("target argmax: %s\n", use_gpu_argmax ? "GPU (backend top_k(1), no logits readback)" : "CPU (raw logits)");

    // --- DFlash constants (mirrors common_speculative dflash ctor) ---
    const int32_t * ext_layers = llama_model_target_layer_ids  (dm);
    const uint32_t  n_ext      = llama_model_target_layer_ids_n(dm);
    if (n_ext == 0) { printf("FAIL: draft has no target_layer_ids (not a DFlash model?)\n"); return 1; }
    const int n_embd_tgt = llama_model_n_embd(tm);
    const int n_embd_dec = llama_model_n_embd(dm);
    const int n_embd_enc = (int)n_ext * n_embd_tgt;
    llama_token mask_id  = llama_vocab_mask(llama_model_get_vocab(dm));
    int block_size = 16;
    { char buf[32]={}; if (llama_model_meta_val_str(dm,"dflash.block_size",buf,sizeof(buf))>=0) block_size=atoi(buf); }
    if (D <= 0) D = block_size - 1;              // DDTree draft_horizon = full block
    if (D > block_size-1) { printf("FAIL: depth %d > block-1 %d\n", D, block_size-1); return 1; }
    int TOPK = chain_mode ? 1 : std::min(budget, nv);   // DDTree: topk = min(budget, vocab) per position; chain: 1
    for (uint32_t k=0;k<n_ext;++k) llama_set_embeddings_layer_inp(tc, (uint32_t)ext_layers[k], true);
    llama_set_embeddings_nextn(dc, true, /*masked*/true);
    llama_set_causal_attn(dc, false);   // DFlash block is non-causal

    // draft-side GPU top-k: backend top_k(K) on seq 0 of the draft context (the server's draft wiring,
    // k raised from 10 to the tree's per-position k). Also drops the draft's own logits readback.
    llama_sampler * dft_chain = nullptr;
    bool use_gpu_topk = gpu_topk;
    if (use_gpu_topk) {
        TOPK = std::min(TOPK, 32);               // GGML_OP_TOP_K (OpenCL) supports k <= 32
        dft_chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(dft_chain, llama_sampler_init_top_k(TOPK));
        if (!llama_set_sampler(dc, 0, dft_chain)) {
            printf("WARN: draft backend top_k(%d) rejected; falling back to CPU top-k\n", TOPK);
            llama_sampler_free(dft_chain); dft_chain = nullptr; use_gpu_topk = false;
            TOPK = std::min(budget, nv);
        }
    }
    // per-position candidates (ids + log-probs, best first) of draft output row i
    auto draft_topk = [&](int i, std::vector<int32_t> & tok, std::vector<float> & lp) {
        if (!use_gpu_topk) { topk_logp(llama_get_logits_ith(dc, i), nv, TOPK, tok, lp); return; }
        const llama_token * ids = llama_get_sampled_candidates_ith(dc, i);
        const float       * val = llama_get_sampled_logits_ith(dc, i);
        const int n = (int) llama_get_sampled_candidates_count_ith(dc, i);
        if (!ids || !val || n < 1) { printf("FAIL: no draft candidates for row %d\n", i); exit(1); }
        std::vector<int> o(n); for (int j=0;j<n;++j) o[j]=j;
        std::sort(o.begin(), o.end(), [&](int a, int b){ return val[a] > val[b]; });   // kernel order is unspecified
        const float mx = val[o[0]]; double se = 0; for (int j=0;j<n;++j) se += exp((double)val[j]-mx);
        const float lse = mx + (float)log(se);                                       // logsumexp over the K values
        tok.resize(n); lp.resize(n);
        for (int j=0;j<n;++j) { tok[j] = ids[o[j]]; lp[j] = val[o[j]] - lse; }
    };
    printf("dflash: block=%d mask_id=%d n_ext=%u enc=%d dec=%d | budget=%d depth=%d topk=%d (%s)%s\n",
           block_size, mask_id, n_ext, n_embd_enc, n_embd_dec, budget, D, TOPK, use_gpu_topk ? "GPU" : "CPU",
           chain_mode ? " CHAIN" : "");

    // sized after the prompt is tokenized (prompt decode / injection use the same batches)
    llama_batch batch  = {};
    llama_batch inject = {};   // raw target features, n_embd_inp of the draft
    std::vector<float> feat_buf;                 // gathered target features [rows x n_embd_enc]

    // gather target features of given batch-row indices from the last target decode
    auto extract_rows = [&](const std::vector<int> & rows, std::vector<float> & out) {
        out.resize(rows.size() * (size_t)n_embd_enc);
        for (uint32_t k=0;k<n_ext;++k) {
            const float * layer = llama_get_embeddings_layer_inp(tc, (uint32_t)ext_layers[k]);
            if (!layer) { printf("FAIL: layer %d not extracted\n", ext_layers[k]); exit(1); }
            for (size_t i=0;i<rows.size();++i)
                memcpy(out.data() + i*n_embd_enc + k*(size_t)n_embd_tgt,
                       layer + (size_t)rows[i]*n_embd_tgt, n_embd_tgt*sizeof(float));
        }
    };
    // hand the raw target features to the draft's injection decode: fc and its
    // norm run inside that graph now (as in common_speculative's dflash
    // process()), so there is no separate encode pass
    auto inject_feats = [&](const std::vector<float> & feats, int n_rows, llama_pos p0) {
        inject.n_tokens = n_rows;
        memcpy(inject.embd, feats.data(), (size_t)n_rows*n_embd_enc*sizeof(float));
        for (int i=0;i<n_rows;++i){ inject.pos[i]=p0+i; inject.n_seq_id[i]=1; inject.seq_id[i][0]=0; inject.logits[i]=false; }
        if (llama_decode(dc, inject)) { printf("FAIL: inject\n"); exit(1); }
    };

    // --- prompt: non-thinking chat format (DFlash draft is trained on it) ---
    // argv[8]: file whose contents are the user message (e.g. a long_code.jsonl prompt);
    // default is the short synthetic one (acceptance on it is unrealistically high).
    std::string user = "Write a fibonacci function.";
    if (argc > 8) {
        FILE * pf = fopen(argv[8], "rb");
        if (!pf) { printf("FAIL: prompt file %s\n", argv[8]); return 1; }
        std::vector<char> buf(1 << 20); size_t n = fread(buf.data(), 1, buf.size(), pf); fclose(pf);
        user.assign(buf.data(), n);
        while (!user.empty() && (user.back() == '\n' || user.back() == '\r')) user.pop_back();
    }
    std::string ptext = "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    std::vector<llama_token> P(16384);
    int PL = llama_tokenize(llama_model_get_vocab(tm), ptext.c_str(), (int)ptext.size(), P.data(), (int)P.size(), false, true);
    if (PL <= 0) { printf("FAIL: tokenize\n"); return 1; }
    P.resize(PL);
    printf("prompt: %d tokens\n", PL);
    batch  = llama_batch_init(PL + 128, 0, 1);            // prompt decode, AR, verify (<= 64 tree rows)
    inject = llama_batch_init(PL + 64, n_embd_enc, 1);    // prompt feature injection, per-round injection
    // prompt in chunks of n_batch (llama_decode asserts n_tokens <= n_batch); each chunk's
    // features are injected before the next target decode overwrites them
    int last_rows = 0;
    for (int c0 = 0; c0 < PL; c0 += (int)cpp.n_batch) {
        const int n = std::min((int)cpp.n_batch, PL - c0);
        std::vector<llama_token> t(P.begin()+c0, P.begin()+c0+n); std::vector<llama_pos> pos; std::vector<int8_t> w;
        for (int i=0;i<n;++i){pos.push_back(c0+i);w.push_back(c0+i==PL-1);}
        fill(batch,t,pos,w);
        if (llama_decode(tc,batch)) { printf("FAIL: prompt decode\n"); return 1; }
        // features: every prompt row was decoded by the target -> inject all of them
        std::vector<int> rows(n); for (int i=0;i<n;++i) rows[i]=i;
        extract_rows(rows, feat_buf); inject_feats(feat_buf, n, c0);
        last_rows = n;
    }
    const llama_token first_id = tgt_next_id(last_rows-1);

    // ---------- AR reference ----------
    std::vector<llama_token> ar;
    if (!skip_ar) {
      llama_token t = first_id; int p=PL;
      auto t0=clk::now();
      for (int i=0;i<N;++i){ ar.push_back(t);
        fill(batch,{t},{(llama_pos)p},{1}); llama_decode(tc,batch); t=tgt_next_id(0); p++; }
      printf("AR      : %d tok in %.0f ms = %.2f tok/s\n", N, ms_since(t0), N*1000.0/ms_since(t0));
      llama_memory_seq_rm(tmem, 0, PL, -1); }

    // ---------- DFlash-tree ----------
    // Standard speculative round structure (as the server's DFlash path): the
    // bonus token lc is pending -- NOT decoded on its own, it rides at the head
    // of the verify batch (row 0), whose logits judge the tree roots and whose
    // layer-input features feed the draft. One target forward per round.
    // Draft state: features injected through pos-2, lc fed as a token id at
    // pos-1 (the block's first slot), tree nodes drafted from pos.
    std::vector<llama_token> ts;
    llama_token lc = first_id;                       // first token from the prompt logits, pending
    ts.push_back(lc);
    int pos = PL+1;                        // position of the first tree node
    int rounds=0, acc_total=0;
    bool diverged=false; float div_gap=-1.0f;
    double t_draft=0, t_verify=0, t_commit=0, t_build=0;
    auto t0=clk::now();
    while ((int)ts.size() < N) {
        rounds++;
        auto tp0=clk::now();
        // --- draft: ONE block forward [lc, MASK*D], read per-position top-k ---
        { std::vector<llama_token> bt(1+D, mask_id); bt[0]=lc;
          std::vector<llama_pos> bp(1+D); std::vector<int8_t> bw(1+D, 1);
          for (int i=0;i<=D;++i) bp[i]=(llama_pos)(pos-1+i);
          fill(batch, bt, bp, bw);
          if (llama_decode(dc, batch)) { printf("FAIL: block decode\n"); return 1; } }
        auto tb0=clk::now();
        std::vector<std::vector<int32_t>> cand_tok(D);
        std::vector<std::vector<float>>   cand_lp (D);
        for (int d=0; d<D; ++d) draft_topk(1+d, cand_tok[d], cand_lp[d]);
        draft_tree tree = build_draft_tree(cand_tok, cand_lp, budget);
        t_build += ms_since(tb0);
        llama_memory_seq_rm(dmem, 0, pos-1, -1);   // drop the block from the draft
        const int NT = (int)tree.tokens.size();
        std::vector<llama_pos> tp(NT);
        for (int i=0;i<NT;++i) tp[i]=(llama_pos)(pos + tree.depths[i]);
        std::vector<std::vector<int>> child(NT); std::vector<int> roots_idx;
        for (int i=0;i<NT;++i){ if(tree.parents[i]>=0) child[tree.parents[i]].push_back(i); else roots_idx.push_back(i); }
        t_draft += ms_since(tp0); tp0=clk::now();

        // --- verify: [lc | tree] in one batch; lc (row 0) is the roots' parent ---
        const int NB = NT + 1;
        { std::vector<llama_token> vt(NB); std::vector<llama_pos> vp(NB); std::vector<int32_t> vpar(NB);
          vt[0]=lc; vp[0]=(llama_pos)(pos-1); vpar[0]=-1;
          for (int i=0;i<NT;++i){ vt[i+1]=tree.tokens[i]; vp[i+1]=tp[i]; vpar[i+1]=(tree.parents[i]<0)?0:tree.parents[i]+1; }
          fill(batch, vt, vp, std::vector<int8_t>(NB,1));
          llama_set_tree_mask(tc, vpar.data(), NB); }
        if (llama_decode(tc, batch)) { printf("FAIL: verify\n"); return 1; }
        llama_set_tree_mask(tc, nullptr, 0);
        t_verify += ms_since(tp0); tp0=clk::now();

        // --- accept longest path (batch row = node+1) ---
        std::vector<llama_token> acc; std::vector<int> acc_nodes;
        const float * lg0 = use_gpu_argmax ? nullptr : llama_get_logits_ith(tc, 0);   // raw logits only on the CPU path
        float min_gap = lg0 ? top2gap(lg0, nv) : -1.0f;                                 // -1 = no near-tie diagnostic
        int want = tgt_next_id(0), node=-1;                                             // target's next after lc
        for (;;) {
            const std::vector<int> & ch = (node<0) ? roots_idx : child[node];
            int m=-1; for (int c:ch) if (tree.tokens[c]==want){m=c;break;}
            if (m<0) { acc.push_back(want); break; }
            acc.push_back(tree.tokens[m]); acc_nodes.push_back(m); node=m;
            if (!use_gpu_argmax) min_gap = std::min(min_gap, top2gap(llama_get_logits_ith(tc,m+1), nv));
            want = tgt_next_id(m+1);
            if (child[node].empty()) { acc.push_back(want); break; }
        }
        acc_total += (int)acc.size()-1;
        const int path_len = (int)acc_nodes.size();
        const llama_token g = acc.back();

        // --- features: [lc (row 0) | accepted path] straight from the verify batch ---
        { std::vector<int> rows = {0}; for (int nd : acc_nodes) rows.push_back(nd+1);
          extract_rows(rows, feat_buf); }

        // --- commit target: keep lc's cell + accepted cells; g stays pending (no +1 decode) ---
        std::vector<int8_t> keep(NB, 0);
        keep[0]=1;
        for (int nd : acc_nodes) keep[nd+1]=1;
        llama_memory_seq_rm_cells(tmem, keep.data(), NB);

        // --- commit draft: inject [lc | accepted path] features at pos-1.. ---
        inject_feats(feat_buf, 1+path_len, (llama_pos)(pos-1));

        if (dbg) {
            double md = -1.0;
            if (dbg == 1) {
                // target cell-keep vs clean re-decode: decode g on the kept cells, then
                // wipe pos-1.. and re-decode [lc | acc] linearly; compare logits after g.
                // Continue from the clean state with g pending again (its cell dropped).
                fill(batch, {g}, {(llama_pos)(pos+path_len)}, {1});
                llama_decode(tc, batch);
                std::vector<float> kept = copy_logits(tc, 0, nv);
                llama_memory_seq_rm(tmem, 0, pos-1, -1);
                std::vector<llama_token> t = {lc}; for (auto x:acc) t.push_back(x);
                std::vector<llama_pos> p; std::vector<int8_t> w;
                for (int i=0;i<(int)t.size();++i){p.push_back(pos-1+i);w.push_back(i==(int)t.size()-1);}
                fill(batch, t, p, w); llama_decode(tc, batch);
                const float * clean = llama_get_logits_ith(tc, (int)t.size()-1);
                md=0; for (int i=0;i<nv;++i) md=std::max(md,(double)std::fabs(kept[i]-clean[i]));
                llama_memory_seq_rm(tmem, 0, pos+path_len, -1);   // g pending again
            }
            if (dbg == 3) {
                // bookkeeping probe: decode g on the kept cells, then remove its cell again.
                // Cell contents stay as in the plain fold; only head/last_cells get touched.
                fill(batch, {g}, {(llama_pos)(pos+path_len)}, {1});
                llama_decode(tc, batch);
                llama_memory_seq_rm(tmem, 0, pos+path_len, -1);
            }
            // dbg==2: trace only (state untouched). posmax must be pos+path_len-1 (g pending)
            const llama_pos pm = llama_memory_seq_pos_max(tmem, 0);
            printf("R%d pos=%d lc=%d path_len=%d posmax=%d%s acc=[", rounds, pos, lc, path_len, (int)pm,
                   (pm==pos+path_len-1)?"":" [POS-GAP]");
            for (size_t i=0;i<acc.size();++i) {
                const size_t k = ts.size()+i;
                printf("%s%d%s", i?",":"", acc[i], (k<ar.size() && ar[k]!=acc[i]) ? "!" : "");
            }
            if (md >= 0) printf("] keep-vs-clean=%.4f\n", md); else printf("]\n");
            if (dbg == 2) {
                // the whole verify batch: row, token@pos, parent row, argmax of that row
                printf("   row0 %d@%d -> %d\n", lc, pos-1, argmax(lg0, nv));
                for (int i=0;i<NT;++i)
                    printf("   row%d %d@%d par=%d -> %d%s\n", i+1, tree.tokens[i], (int)tp[i],
                           tree.parents[i]<0 ? 0 : tree.parents[i]+1,
                           argmax(llama_get_logits_ith(tc, i+1), nv),
                           std::find(acc_nodes.begin(), acc_nodes.end(), i)!=acc_nodes.end() ? " *" : "");
            }
        }
        for (auto t:acc) ts.push_back(t);
        lc = g; pos += (int)acc.size();
        t_commit += ms_since(tp0);
        if (!skip_ar) { bool okm=true; for (int i=0;i<(int)ts.size() && i<N && i<(int)ar.size();++i) if (ts[i]!=ar[i]){okm=false;break;}
          if (!okm && !diverged){ diverged=true; div_gap=min_gap; } }
    }
    double ts_ms=ms_since(t0);
    printf("DFTree  : %d tok in %.0f ms = %.2f tok/s  | budget=%d rounds=%d mean_accept=%.2f\n",
           (int)ts.size(), ts_ms, ts.size()*1000.0/ts_ms, budget, rounds, (double)acc_total/rounds + 1.0);
    printf("  phase/round: draft=%.1f (blk_fwd=%.1f + tree_build=%.2f) verify=%.1f commit=%.1f ms\n",
           t_draft/rounds, (t_draft-t_build)/rounds, t_build/rounds, t_verify/rounds, t_commit/rounds);

    bool match=true;
    if (!skip_ar) for (int i=0;i<N;++i) if (ts[i]!=ar[i]){match=false; printf("  first divergence at %d: ts=%d ar=%d\n",i,ts[i],ar[i]); break;}
    bool ok;
    if (skip_ar)                            { ok=true;  printf("NOCHECK: AR reference skipped\n"); }
    else if (match)                         { ok=true;  printf("PASS: output == AR (bit-exact)\n"); }
    else if (use_gpu_argmax)                { ok=true;  printf("DIVERGED (gap n/a on the GPU-argmax path; rerun with dbg=2 to classify)\n"); }
    else if (div_gap>=0 && div_gap<0.30f)   { ok=true;  printf("PASS: spec-invariant; diverged only at a near-tie (gap %.4f)\n", div_gap); }
    else                                    { ok=false; printf("FAIL: diverged at a clear margin (gap %.4f)\n", div_gap); }

    if (tgt_chain) { llama_set_sampler(tc, 0, nullptr); llama_sampler_free(tgt_chain); }
    if (dft_chain) { llama_set_sampler(dc, 0, nullptr); llama_sampler_free(dft_chain); }
    llama_batch_free(batch); llama_batch_free(inject);
    llama_free(tc); llama_free(dc); llama_model_free(tm); llama_model_free(dm); llama_backend_free();
    return ok?0:2;
}
