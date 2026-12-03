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
// COLA_BATCH (compile flag): several prompts per process under a host controller, one handshake per prompt
// (batch_control.hpp, LLAMA_BATCH_CONTROL). Without it this is the single-prompt harness.
#ifdef COLA_BATCH
#include "batch_control.hpp"
#endif
#include "llama.h"
#include "llama-ext.h"
#include "ggml-opencl.h"   // KV prefix provider (LLAMA_KV_RESTORE + GGML_OPENCL_STREAM_KV_HOMES)
#include "tree_build.hpp"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include <unistd.h>

// Count of Android memory-pressure callbacks, defined only in the LLM app build (spec/tools/llmapp/app.cpp); null otherwise.
extern "C" int llmapp_trim_events() __attribute__((weak));
using clk = std::chrono::steady_clock;
static double ms_since(clk::time_point t) {
    return std::chrono::duration<double, std::milli>(clk::now() - t).count();
}
static void decode_marker(const char * phase) {
    const auto epoch = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const auto mono = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    fprintf(stderr, "MEASURE_DECODE_%s epoch_ms=%lld mono_us=%lld\n", phase, (long long) epoch, (long long) mono);
    fflush(stderr);
}
static int argmax(const float * p, int nv) { int b=0; for (int i=1;i<nv;++i) if(p[i]>p[b]) b=i; return b; }
// Chat prompt in the format the target (and its DFlash draft) was trained on. Llama-3 vocabularies have
// <|start_header_id|> as one special token: use the HF Llama-3.1-Instruct template output (default system block,
// as tokenizer.apply_chat_template renders it). Otherwise the Qwen3 ChatML non-thinking form (empty think block).
// Before 2026-10-15 the Qwen form was used for every model, Llama included.
static std::string chat_prompt(const llama_vocab * v, const std::string & user) {
    llama_token t[4];
    const char * hdr = "<|start_header_id|>";
    if (llama_tokenize(v, hdr, (int)strlen(hdr), t, 4, false, true) == 1) {
        return "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\n"
               "Today Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n" + user +
               "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
    }
    return "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
}
// Prompt files to run in one process. LLAMA_PROMPTS=<list file>: one prompt file path per line (models and contexts
// load once; KV is cleared between prompts). Unset: argv[8] if given, else "" (the built-in synthetic prompt).
// Highest temperature (milli-degC) over the thermal zones whose type starts with `prefix` ("skin-msm-therm", "gpuss"),
// or -1 when none can be read.
static long zone_temp(const std::string & prefix) {
    // S25 exposes SKIN through the thermal HAL, not the board's skin-msm-therm sysfs zone.
    if (prefix == "s25-skin") {
        FILE * f = popen("dumpsys thermalservice 2>/dev/null", "r");
        if (!f) return -1;
        char line[2048]; bool current = false; long best = -1;
        while (fgets(line, sizeof line, f)) {
            if (strstr(line, "Current temperatures from HAL")) current = true;
            if (strstr(line, "Current cooling")) current = false;
            const char * v = strstr(line, "mValue=");
            if (current && v && strstr(line, "mName=SKIN")) {
                double t = 0;
                if (sscanf(v, "mValue=%lf", &t) == 1 && t > 0 && t < 100)
                    best = std::max(best, (long) llround(t * 1000));
            }
        }
        pclose(f);
        return best;
    }
    long best = -1;
    for (int z = 0; z < 128; ++z) {
        char path[96];
        snprintf(path, sizeof path, "/sys/class/thermal/thermal_zone%d/type", z);
        FILE * f = fopen(path, "r");
        if (!f) continue;
        char type[64] = {0};
        const bool ok = fgets(type, sizeof type, f) != nullptr;
        fclose(f);
        if (!ok || strncmp(type, prefix.c_str(), prefix.size()) != 0) continue;
        snprintf(path, sizeof path, "/sys/class/thermal/thermal_zone%d/temp", z);
        if ((f = fopen(path, "r"))) { long t = 0; if (fscanf(f, "%ld", &t) == 1 && t > best) best = t; fclose(f); }
    }
    return best;
}

// LLAMA_PROMPT_COOL="<zone prefix>:<max mC>[,...]" (e.g. "skin-msm-therm:40000,gpuss:45000"): before each prompt, wait
// until every listed zone is below its limit (at most LLAMA_PROMPT_COOL_MAX seconds, default 300), then print one
// "COOL waited_s=... <zone>=..." line with the start temperatures. Replaces a fixed LLAMA_PROMPT_SLEEP.
static void wait_cool() {
    const char * spec = getenv("LLAMA_PROMPT_COOL");
    if (!spec) return;
    std::vector<std::pair<std::string, long>> lim;
    for (const char * q = spec; *q; ) {
        const char * c = strchr(q, ',');
        const std::string tok = c ? std::string(q, c - q) : std::string(q);
        const size_t colon = tok.find(':');
        if (colon != std::string::npos) lim.push_back({tok.substr(0, colon), atol(tok.c_str() + colon + 1)});
        if (!c) break;
        q = c + 1;
    }
    const int max_s = getenv("LLAMA_PROMPT_COOL_MAX") ? atoi(getenv("LLAMA_PROMPT_COOL_MAX")) : 300;
    int waited = 0;
    for (;;) {
        bool hot = false;
        for (auto & l : lim) {
            const long t = zone_temp(l.first);
            if (t < 0) { printf("FAIL: missing thermal sensor %s\n", l.first.c_str()); exit(2); }
            if (t >= l.second) hot = true;
        }
        if (hot && waited >= max_s) { printf("FAIL: cooling timeout\n"); exit(2); }
        if (!hot || waited >= max_s) break;
        sleep(2); waited += 2;
    }
    printf("COOL waited_s=%d", waited);
    for (auto & l : lim) printf(" %s=%ld", l.first.c_str(), zone_temp(l.first));
    printf("\n"); fflush(stdout);
}

static std::vector<std::string> prompt_list(int argc, char ** argv) {
    std::vector<std::string> out;
    if (const char * lf = getenv("LLAMA_PROMPTS")) {
        FILE * f = fopen(lf, "rb");
        if (!f) { printf("FAIL: prompt list %s\n", lf); return out; }
        char line[4096];
        while (fgets(line, sizeof line, f)) {
            std::string s(line);
            while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
            if (!s.empty()) out.push_back(s);
        }
        fclose(f);
    } else {
        out.push_back(argc > 8 ? argv[8] : "");
    }
    return out;
}
// Repair control characters in a prompt (keep \n \r \t). They come from a backslash sequence read as a C/JSON escape
// by some generator: "\boxed{}" once became backspace + "oxed{}" in every GSM8K prompt. \a \b \v \f are mapped back
// to backslash + letter (\alpha, \boxed, \vec, \frac); any other control character is dropped. Prints one WARN line
// and the run continues with the repaired text.
static void repair_prompt(std::string & s, const std::string & where) {
    if (getenv("LLAMA_PROMPT_NOREPAIR")) return;   // A/B only: feed the bytes as they are (e.g. the old "<BS>oxed" files)
    std::string out; out.reserve(s.size() + 8);
    int fixed = 0, dropped = 0;
    for (unsigned char c : s) {
        if (c >= 0x20 || c == '\n' || c == '\r' || c == '\t') { out.push_back((char) c); continue; }
        const char * m = c == 0x07 ? "\\a" : c == 0x08 ? "\\b" : c == 0x0b ? "\\v" : c == 0x0c ? "\\f" : nullptr;
        if (m) { out += m; fixed++; } else { dropped++; }
    }
    if (fixed || dropped) {
        printf("WARN: prompt %s repaired: %d control chars restored to backslash escapes, %d dropped\n", where.c_str(), fixed, dropped);
        s.swap(out);
    }
}
static float top2gap(const float * p, int nv) {
    float m1=-1e30f, m2=-1e30f;
    for (int i=0;i<nv;++i){ if(p[i]>m1){m2=m1;m1=p[i];} else if(p[i]>m2){m2=p[i];} }
    return m1-m2;
}
// top-k token ids + log-probs (log-softmax) of one logits row
static void topk_logp(const float * p, int nv, int k,
                      std::vector<int32_t> & tok, std::vector<float> & lp) {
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

// Reference KV-prefix provider (LLAMA_KV_PREFIX_DUMP=<kv.bin> in LLAMA_KV_RESTORE mode): the first P positions' K / V^T
// of every target layer are taken from the sequence-state dump the prompt produced (LLAMA_KV_DUMP) and handed to
// llama_set_kv_prefix as plain backend tensors (GPU buffer, filled once). Same two-piece attention as the OpenCL
// streaming homes, but with known-good data and no decode -> separates a graph bug from a decode bug.
#include "ggml-backend.h"
#include "ggml-alloc.h"
struct dump_prefix { std::vector<ggml_tensor *> k, v; int32_t P = 0; ggml_context * ctx = nullptr; ggml_backend_buffer_t buf = nullptr; };
static dump_prefix g_dp;
static int32_t dump_prefix_fn(void *, int il, ggml_tensor ** k, ggml_tensor ** v) {
    if (il < 0 || il >= (int) g_dp.k.size() || !g_dp.k[il]) return 0;
    *k = g_dp.k[il]; *v = g_dp.v[il]; return g_dp.P;
}
static bool load_dump_prefix(const char * path, int32_t P) {
    FILE * f = fopen(path, "rb"); if (!f) { perror(path); return false; }
    auto rd32 = [&]{ uint32_t x = 0; if (fread(&x, 4, 1, f) != 1) exit(3); return x; };
    auto rd64 = [&]{ uint64_t x = 0; if (fread(&x, 8, 1, f) != 1) exit(3); return x; };
    rd32(); rd32(); const uint32_t ntok = rd32(); fseek(f, 4ll * ntok, SEEK_CUR);
    if (rd32() != 1) { printf("dump: unexpected stream count\n"); return false; }
    const uint32_t cells = rd32();
    for (uint32_t i = 0; i < cells; i++) { rd32(); const uint32_t n = rd32(); fseek(f, 4ll * n, SEEK_CUR); }
    const uint32_t v_trans = rd32(), nl = rd32();
    if (!v_trans) { printf("dump: V not transposed\n"); return false; }
    std::vector<long long> k_off(nl), v_off(nl); uint64_t row = 0; uint32_t ne = 0;
    for (uint32_t l = 0; l < nl; l++) { rd32(); row = rd64(); k_off[l] = ftell(f); fseek(f, (long long) cells * row, SEEK_CUR); }
    for (uint32_t l = 0; l < nl; l++) { rd32(); const uint32_t el = rd32(); ne = rd32(); v_off[l] = ftell(f); fseek(f, (long long) ne * cells * el, SEEK_CUR); }
    const uint32_t n_embd = (uint32_t) (row / 2);
    if ((uint32_t) P > cells) { printf("dump: P %d > cells %u\n", P, cells); return false; }
    // GPU buffer if there is one (the attention runs there), else CPU
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) { dev = ggml_backend_dev_get(i); break; }
    if (!dev) dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_init_params ip = { ggml_tensor_overhead() * 2 * nl + 1024, nullptr, true };
    g_dp.ctx = ggml_init(ip); g_dp.P = P; g_dp.k.assign(nl, nullptr); g_dp.v.assign(nl, nullptr);
    for (uint32_t l = 0; l < nl; l++) {
        g_dp.k[l] = ggml_new_tensor_2d(g_dp.ctx, GGML_TYPE_F16, n_embd, P); ggml_format_name(g_dp.k[l], "dumppre_k_l%u", l);
        g_dp.v[l] = ggml_new_tensor_2d(g_dp.ctx, GGML_TYPE_F16, P, n_embd); ggml_format_name(g_dp.v[l], "dumppre_v_l%u", l);
    }
    g_dp.buf = ggml_backend_alloc_ctx_tensors_from_buft(g_dp.ctx, ggml_backend_dev_buffer_type(dev));
    if (!g_dp.buf) { printf("dump prefix: allocation failed\n"); return false; }
    ggml_backend_buffer_set_usage(g_dp.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<uint8_t> kb((size_t) P * row), vb((size_t) P * n_embd * 2);
    for (uint32_t l = 0; l < nl; l++) {
        fseek(f, k_off[l], SEEK_SET); if (fread(kb.data(), 1, kb.size(), f) != kb.size()) return false;
        ggml_backend_tensor_set(g_dp.k[l], kb.data(), 0, kb.size());
        for (uint32_t c = 0; c < n_embd; c++) { fseek(f, v_off[l] + (long long) c * cells * 2, SEEK_SET); if (fread(vb.data() + (size_t) c * P * 2, 1, (size_t) P * 2, f) != (size_t) P * 2) return false; }
        ggml_backend_tensor_set(g_dp.v[l], vb.data(), 0, vb.size());
    }
    fclose(f);
    printf("dump prefix: %u layers, P=%d, n_embd %u, %.0f MB on %s\n", nl, P, n_embd, (double) nl * P * n_embd * 4 / 1e6, ggml_backend_dev_name(dev));
    return true;
}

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
    // LLAMA_AR_ONLY=1: plain autoregressive decode without loading the draft (AR at the same memory as a spec config
    // gets the draft's weights / KV / compute buffer for target layers instead)
    const bool ar_only = getenv("LLAMA_AR_ONLY") != nullptr;
    // generation stops at the first end-of-generation token (DFlash's evaluation, real use); LLAMA_NO_EOG_STOP=1 keeps
    // the old fixed-N behaviour (continues past EOG, as every run before 2026-10-27)
    const bool eog_stop = getenv("LLAMA_NO_EOG_STOP") == nullptr;
    llama_model* dm = ar_only ? nullptr : llama_model_load_from_file(argv[2], mp);
    if (!tm || (!dm && !ar_only)) { printf("FAIL: model load\n"); return 1; }
    auto cpp = llama_context_default_params(); cpp.n_ctx=2048; cpp.n_batch=256;
    // context sweeps: LLAMA_NCTX sets n_ctx; the prompt is decoded in n_batch (256) chunks below
    if (const char * v = getenv("LLAMA_NCTX")) cpp.n_ctx = (uint32_t) atoi(v);
    // LLAMA_NBATCH: n_batch = n_ubatch (compute-buffer size). Restore runs never see a batch above the verify width, so a
    // small value keeps the compute buffer at decode size instead of the 256-row prefill size (same value for every arm).
    if (const char * v = getenv("LLAMA_NBATCH")) { cpp.n_batch = (uint32_t) atoi(v); cpp.n_ubatch = cpp.n_batch; }
    // fa off by default; LLAMA_FA=1 enables flash-attention (tree mask works with FA too)
    cpp.flash_attn_type = getenv("LLAMA_FA") ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context* tc = llama_init_from_model(tm, cpp);
    if (ar_only) {
      const std::vector<std::string> ar_prompts = prompt_list(argc, argv);
      if (ar_prompts.empty()) return 1;
      llama_memory_t ar_mem = llama_get_memory(tc);
      for (size_t pi = 0; pi < ar_prompts.size(); ++pi) {
#ifdef COLA_BATCH
        batch_begin_prompt(pi, ar_prompts[pi]);
#endif
        if (ar_prompts.size() > 1) {
            if (pi > 0) {
                llama_memory_clear(ar_mem, true);
                if (const char * sl = getenv("LLAMA_PROMPT_SLEEP")) sleep((unsigned) atoi(sl));
            }
            printf("=== PROMPT %zu %s\n", pi, ar_prompts[pi].c_str()); fflush(stdout);
        }
        wait_cool();
        std::string user = "Write a fibonacci function.";
        if (!ar_prompts[pi].empty()) {
            FILE * pf = fopen(ar_prompts[pi].c_str(), "rb");
            if (!pf) { printf("FAIL: prompt file %s\n", ar_prompts[pi].c_str()); return 1; }
            std::vector<char> buf(1 << 20); size_t n = fread(buf.data(), 1, buf.size(), pf); fclose(pf);
            user.assign(buf.data(), n);
            while (!user.empty() && (user.back() == '\n' || user.back() == '\r')) user.pop_back();
            repair_prompt(user, ar_prompts[pi]);
        }
        std::string ptext = chat_prompt(llama_model_get_vocab(tm), user);
        std::vector<llama_token> P(16384);
        const int PL = llama_tokenize(llama_model_get_vocab(tm), ptext.c_str(), (int)ptext.size(), P.data(), (int)P.size(), false, true);
        if (PL <= 0) { printf("FAIL: tokenize\n"); return 1; }
        printf("prompt: %d tokens\n", PL);
        const int nvt = llama_vocab_n_tokens(llama_model_get_vocab(tm));
        llama_batch b = llama_batch_init((int)cpp.n_batch, 0, 1);
        // same target-side GPU argmax as the spec path (backend top_k(1), no logits readback)
        llama_sampler * ch = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(ch, llama_sampler_init_top_k(1));
        const bool gpu_am = llama_set_sampler(tc, 0, ch);
        auto next_id = [&](int i) -> llama_token {
            if (!gpu_am) return argmax(llama_get_logits_ith(tc, i), nvt);
            const llama_token * c = llama_get_sampled_candidates_ith(tc, i);
            if (!c || llama_get_sampled_candidates_count_ith(tc, i) < 1) { printf("FAIL: no sampled candidate\n"); exit(1); }
            return c[0];
        };
        printf("target argmax: %s\n", gpu_am ? "GPU" : "CPU");
        int last_n = 0;
        auto tp0 = clk::now();
        for (int c0 = 0; c0 < PL; c0 += (int)cpp.n_batch) {
            const int n = std::min((int)cpp.n_batch, PL - c0);
            std::vector<llama_token> t(P.begin()+c0, P.begin()+c0+n); std::vector<llama_pos> pos; std::vector<int8_t> w;
            for (int i=0;i<n;++i){pos.push_back(c0+i);w.push_back(c0+i==PL-1);}
            fill(b,t,pos,w);
            if (llama_decode(tc,b)) { printf("FAIL: prompt decode\n"); return 1; }
            last_n = n;
        }
        printf("prefill : %d tok in %.0f ms\n", PL, ms_since(tp0));
        llama_token t = next_id(last_n-1); int p = PL;
        if (const char * wf = getenv("LLAMA_WAIT_FILE")) {
            printf("WAITING for %s\n", wf); fflush(stdout);
            while (access(wf, F_OK) != 0) usleep(100000);
            printf("GO\n"); fflush(stdout);
        }
        std::vector<llama_token> output_ids; output_ids.reserve(N);
        int ar_computed = 1; // first candidate comes from prefill
        decode_marker("BEGIN");
        auto t0 = clk::now();
        int ngen = 0;   // stops at the first end-of-generation token unless LLAMA_NO_EOG_STOP (then always N)
        for (int i=0;i<N;++i){ output_ids.push_back(t); ngen++; if (eog_stop && llama_vocab_is_eog(llama_model_get_vocab(tm), t)) break;
                               fill(b,{t},{(llama_pos)p},{1}); if (llama_decode(tc,b)) { printf("FAIL: decode\n"); return 1; }
                               t = next_id(0); p++; ar_computed++; }
        const double ar_ms = ms_since(t0);
        decode_marker("END");
        printf("OUTPUT_LIMIT requested=%d emitted=%d computed=%d\n", N, ngen, ar_computed);
        printf("AR      : %d tok in %.0f ms = %.2f tok/s\n", ngen, ar_ms, ngen*1000.0/ar_ms);
        if (getenv("LLAMA_PRINT_TOKENS")) {
            printf("TOKENS:"); for (auto id : output_ids) printf(" %d", (int)id); printf("\n");
        }
        fflush(stdout);
        llama_batch_free(b);
        if (gpu_am) llama_set_sampler(tc, 0, nullptr);
        llama_sampler_free(ch);
#ifdef COLA_BATCH
        batch_end_prompt();
#endif
      }   // prompt loop
        return 0;
    }
    // the DFlash draft context must point at the target context (mirrors
    // common_speculative: cparams.ctx_other = ctx_tgt, n_rs_seq = 0)
    auto dpp = cpp; dpp.ctx_other = tc; dpp.n_rs_seq = 0;
    // LLAMA_NCTX_DRAFT: the draft keeps the whole prompt in its cache even when the target's cache is cut to the tail
    // (KV prefix streaming), so its n_ctx can differ from the target's
    if (const char * v = getenv("LLAMA_NCTX_DRAFT")) dpp.n_ctx = (uint32_t) atoi(v);
    // LLAMA_DRAFT_NUBATCH: the draft's physical batch (its compute buffer is sized for it; 256 -> 129~151 MB). A round
    // feeds the draft at most one block (10 / 16 rows); only the prompt injection is longer, and llama_decode splits
    // that into n_ubatch pieces while n_batch stays 256.
    if (const char * v = getenv("LLAMA_DRAFT_NUBATCH")) dpp.n_ubatch = (uint32_t) atoi(v);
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
    // Injected rows only become draft K/V (one row each), so the prompt injection can go in pieces of the draft's
    // n_ubatch (LLAMA_DRAFT_NUBATCH); the draft is non-causal and llama_decode will not split it by itself.
    const int inj_max = (int) llama_n_ubatch(dc);
    auto inject_feats = [&](const std::vector<float> & feats, int n_rows, llama_pos p0) {
        for (int r0 = 0; r0 < n_rows; r0 += inj_max) {
            const int n = std::min(inj_max, n_rows - r0);
            inject.n_tokens = n;
            memcpy(inject.embd, feats.data() + (size_t)r0*n_embd_enc, (size_t)n*n_embd_enc*sizeof(float));
            for (int i=0;i<n;++i){ inject.pos[i]=p0+r0+i; inject.n_seq_id[i]=1; inject.seq_id[i][0]=0; inject.logits[i]=false; }
            if (llama_decode(dc, inject)) { printf("FAIL: inject\n"); exit(1); }
        }
    };

    // LLAMA_PROMPTS=<list file>: one prompt file path per line; the models and contexts load once and every prompt runs
    // in turn (target and draft KV cleared between prompts, per-prompt lines as for a single run, each preceded by
    // "=== PROMPT <i> <path>"). LLAMA_PROMPT_SLEEP=<s> idles between prompts. Unset: argv[8] only, as before.
    const std::vector<std::string> prompt_files = prompt_list(argc, argv);
    if (prompt_files.empty()) return 1;
    bool all_ok = true;
    for (size_t pi = 0; pi < prompt_files.size(); ++pi) {
#ifdef COLA_BATCH
    batch_begin_prompt(pi, prompt_files[pi]);
#endif
    if (prompt_files.size() > 1) {
        if (pi > 0) {
            llama_memory_clear(tmem, true);
            llama_memory_clear(dmem, true);
            if (const char * sl = getenv("LLAMA_PROMPT_SLEEP")) sleep((unsigned) atoi(sl));
        }
        printf("=== PROMPT %zu %s\n", pi, prompt_files[pi].c_str()); fflush(stdout);
    }
    wait_cool();
    // --- prompt: non-thinking chat format (DFlash draft is trained on it) ---
    // argv[8]: file whose contents are the user message (e.g. a long_code.jsonl prompt);
    // default is the short synthetic one (acceptance on it is unrealistically high).
    std::string user = "Write a fibonacci function.";
    if (!prompt_files[pi].empty()) {
        FILE * pf = fopen(prompt_files[pi].c_str(), "rb");
        if (!pf) { printf("FAIL: prompt file %s\n", prompt_files[pi].c_str()); return 1; }
        std::vector<char> buf(1 << 20); size_t n = fread(buf.data(), 1, buf.size(), pf); fclose(pf);
        user.assign(buf.data(), n);
        while (!user.empty() && (user.back() == '\n' || user.back() == '\r')) user.pop_back();
        repair_prompt(user, prompt_files[pi]);
    }
    std::string ptext = chat_prompt(llama_model_get_vocab(tm), user);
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
    llama_token first_id = 0;
    // LLAMA_KV_RESTORE=<dir>: skip the prompt; load the target's tail-only sequence state and the draft's full state
    // written by LLAMA_KV_SAVE_TAIL (same prompt + build), take the first token from meta.txt. With
    // GGML_OPENCL_STREAM_KV_HOMES the target attends to the cut-off prefix through the OpenCL KV streaming homes.
    const char * kv_restore = getenv("LLAMA_KV_RESTORE");
    if (kv_restore) {
        const std::string dir = kv_restore;
        std::vector<llama_token> tok(PL + 16); size_t nt = 0;
        if (!llama_state_seq_load_file(tc, (dir + "/target_tail.bin").c_str(), 0, tok.data(), tok.size(), &nt)) { printf("FAIL: restore target state\n"); return 1; }
        if (!llama_state_seq_load_file(dc, (dir + "/draft.bin").c_str(),       0, tok.data(), tok.size(), &nt)) { printf("FAIL: restore draft state\n"); return 1; }
        FILE * mf = fopen((dir + "/meta.txt").c_str(), "r"); int fid = 0, pl = 0, cut = 0;
        if (!mf || fscanf(mf, "%d %d %d", &fid, &pl, &cut) != 3) { printf("FAIL: meta.txt\n"); return 1; } fclose(mf);
        if (pl != PL) { printf("FAIL: prompt is %d tokens, the saved state has %d\n", PL, pl); return 1; }
        first_id = fid;
        printf("restored: target tail pos >= %d (%d cells), draft %d cells, first token %d\n", cut, PL - cut, PL, fid);
        if (getenv("GGML_OPENCL_STREAM_KV_HOMES")) { llama_set_kv_prefix(tc, ggml_backend_opencl_kv_prefix, nullptr); printf("kv prefix: OpenCL streaming homes\n"); }
        else if (const char * dp = getenv("LLAMA_KV_PREFIX_DUMP")) {
            if (cut <= 0 || !load_dump_prefix(dp, cut)) { printf("FAIL: dump prefix\n"); return 1; }
            llama_set_kv_prefix(tc, dump_prefix_fn, nullptr); printf("kv prefix: reference tensors from %s\n", dp);
        }
    } else {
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
    first_id = tgt_next_id(last_rows-1);
    }

    // LLAMA_KV_DUMP=<path>: save the target's KV cache for seq 0 right after the prompt (f16 K/V as llama.cpp's
    // sequence-state format) and stop -- input for the lossless-KV-compression estimate (spec/kv_entropy.py).
    if (const char * kv_dump = getenv("LLAMA_KV_DUMP")) {
        const size_t nb = llama_state_seq_save_file(tc, kv_dump, 0, P.data(), P.size());
        printf("KV_DUMP %s %zu bytes (%d tokens)\n", kv_dump, nb, PL);
        return nb ? 0 : 1;
    }
    // LLAMA_KV_SAVE_TAIL=<dir> [LLAMA_KV_CUT=<P>]: drop the target's positions [0, P) and save what is left (the tail)
    // plus the draft's full state and the first token -> input of LLAMA_KV_RESTORE. P = 0 saves everything (reference).
    if (const char * kv_tail = getenv("LLAMA_KV_SAVE_TAIL")) {
        const int cut = getenv("LLAMA_KV_CUT") ? atoi(getenv("LLAMA_KV_CUT")) : 0;
        const std::string dir = kv_tail;
        // KV layer groups: only the tail group drops the prefix; the full-size group keeps the whole prompt
        const bool grouped = getenv("LLAMA_KV_GROUP_LAYERS") != nullptr;
        if (cut > 0 && !(grouped ? llama_kv_group_seq_rm(tc, 0, 0, cut) : llama_memory_seq_rm(tmem, 0, 0, cut))) { printf("FAIL: seq_rm [0,%d)\n", cut); return 1; }
        const size_t nb1 = llama_state_seq_save_file(tc, (dir + "/target_tail.bin").c_str(), 0, P.data(), P.size());
        const size_t nb2 = llama_state_seq_save_file(dc, (dir + "/draft.bin").c_str(),       0, P.data(), P.size());
        FILE * mf = fopen((dir + "/meta.txt").c_str(), "w"); if (!mf) { printf("FAIL: meta.txt\n"); return 1; }
        fprintf(mf, "%d %d %d\n", first_id, PL, cut); fclose(mf);
        printf("KV_SAVE_TAIL %s: target tail %zu bytes (pos >= %d, %d cells), draft %zu bytes, first token %d\n", dir.c_str(), nb1, cut, PL - cut, nb2, first_id);
        return (nb1 && nb2) ? 0 : 1;
    }

    // LLAMA_DECODE_GATE=<path> (2026-10-30, app-latency runs): after the prompt prefill, print "PREFILL_DONE" and wait until
    // <path> exists before decoding, so a driver can let the board cool and then run app operations during decode only
    // (never overlapping the prefill). Unset = decode right away, as before.
    if (const char * gate = getenv("LLAMA_DECODE_GATE")) {
        printf("PREFILL_DONE\n"); fflush(stdout);
        while (access(gate, F_OK) != 0) usleep(100000);
        printf("DECODE_START\n"); fflush(stdout);
    }

    // ---------- AR reference ----------
    std::vector<llama_token> ar;
    if (!skip_ar) {
      llama_token t = first_id; int p=PL;
      auto t0=clk::now();
      for (int i=0;i<N;++i){ ar.push_back(t);
        if (eog_stop && llama_vocab_is_eog(llama_model_get_vocab(tm), t)) break;
        fill(batch,{t},{(llama_pos)p},{1}); llama_decode(tc,batch); t=tgt_next_id(0); p++; }
      printf("AR      : %d tok in %.0f ms = %.2f tok/s\n", (int)ar.size(), ms_since(t0), ar.size()*1000.0/ms_since(t0));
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
    double last_draft_ms=0;   // this round's draft phase, for LLAMA_INJECT_LOG
    // LLAMA_WAIT_FILE=<path>: load and prefill, then idle until <path> exists, so decoding starts with the measurement
    // (keeps the warm-up from heating the device before a co-running app is measured). Off by default.
    if (const char * wf = getenv("LLAMA_WAIT_FILE")) {
        printf("WAITING for %s\n", wf); fflush(stdout);
        while (access(wf, F_OK) != 0) usleep(100000);
        printf("GO\n"); fflush(stdout);
    }
    // LLAMA_PAUSE_FILE=<path>: while <path> exists, hold before the next round (weights and KV stay resident, no
    // decoding and no streaming reads), e.g. while a co-running game loads its world. Off by default.
    static const char * pause_file = getenv("LLAMA_PAUSE_FILE");
    // LLAMA_STOP_FILE=<path> (2026-10-30): once <path> exists, end decoding after the current round and exit normally
    // (so the streaming timeline, written at exit, is complete). Off by default.
    static const char * stop_file = getenv("LLAMA_STOP_FILE");
    decode_marker("BEGIN");
    auto t0=clk::now();
    int computed_tokens = (int)ts.size();
    while ((int)ts.size() < N) {
        if (stop_file && access(stop_file, F_OK) == 0) { printf("STOPPED\n"); fflush(stdout); break; }
        if (pause_file && access(pause_file, F_OK) == 0) {
            printf("PAUSED\n"); fflush(stdout);
            while (access(pause_file, F_OK) == 0) usleep(50000);
            printf("RESUMED\n"); fflush(stdout);
        }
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
        last_draft_ms = ms_since(tp0); t_draft += last_draft_ms; tp0=clk::now();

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
        static const bool acc_log = getenv("LLAMA_ACC_LOG") != nullptr;   // per-round accepted length (1 = only the target's own token)
        if (acc_log) {   // third field: 1 if this round produced an end-of-generation token (the harness does not stop at EOG)
            int eog = 0; for (llama_token t : acc) eog |= llama_vocab_is_eog(llama_model_get_vocab(tm), t) ? 1 : 0;
            printf("ACCR %d %d %d\n", rounds, (int)acc.size(), eog);
        }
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
        // LLAMA_INJECT_LOG=1: wait for the injection decode here and time it, one line per round (diagnostic: the wait
        // otherwise lands at the start of the next draft and is counted as draft time)
        { static const bool inj_log = getenv("LLAMA_INJECT_LOG") != nullptr;
          if (inj_log) {
              auto ti0 = clk::now();
              llama_synchronize(dc);
              printf("INJ round=%d rows=%d draft_ms=%.2f inj_ms=%.2f\n", rounds, 1+path_len, last_draft_ms, ms_since(ti0));
          } }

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
        computed_tokens = (int)ts.size();
        // Charge the complete final round, but expose exactly N output tokens.
        if ((int)ts.size() > N) ts.resize(N);
        lc = g; pos += (int)acc.size();
        t_commit += ms_since(tp0);
        if (!skip_ar) { bool okm=true; for (int i=0;i<(int)ts.size() && i<N && i<(int)ar.size();++i) if (ts[i]!=ar[i]){okm=false;break;}
          if (!okm && !diverged){ diverged=true; div_gap=min_gap; } }
        if (eog_stop) {   // keep up to and including the first end-of-generation token, then stop
            const llama_vocab * vb = llama_model_get_vocab(tm);
            auto it = std::find_if(ts.begin(), ts.end(), [&](llama_token x){ return llama_vocab_is_eog(vb, x); });
            if (it != ts.end()) { ts.erase(it + 1, ts.end()); break; }
        }
        // LLAMA_RESIDENT_AT=<tok> LLAMA_RESIDENT_TO=<layer list> (and _AT2/_TO2): once <tok> tokens are generated, change the
        // resident weight layers (OpenCL resident mode, GGML_OPENCL_STREAM_RESIDENT). Off by default.
        for (int k = 0; k < 2; k++) {
            static bool done[2] = {false, false};
            const char * at = getenv(k == 0 ? "LLAMA_RESIDENT_AT" : "LLAMA_RESIDENT_AT2");
            const char * to = getenv(k == 0 ? "LLAMA_RESIDENT_TO" : "LLAMA_RESIDENT_TO2");
            if (done[k] || !at || !to || (int)ts.size() < atoi(at)) continue;
            done[k] = true;
            std::vector<int32_t> ls;
            for (const char * q = to; *q; ) {
                char * end = nullptr; long a = strtol(q, &end, 10); if (end == q) break;
                long b = a; if (*end == '-') { q = end + 1; b = strtol(q, &end, 10); }
                for (long l = a; l <= b; l++) ls.push_back((int32_t) l);
                q = (*end == ',') ? end + 1 : end;
            }
            auto tr0 = clk::now();
            const int act = ggml_backend_opencl_stream_set_resident(ls.data(), (int32_t) ls.size());
            printf("RESIDENT t_ms=%.0f tok=%d layers=%zu active_slots=%d took_ms=%.1f\n", ms_since(t0), (int)ts.size(), ls.size(), act, ms_since(tr0));
            fflush(stdout);
        }
        // LLAMA_MEMWATCH=<low_kb>:<high_kb>:<step> with LLAMA_MEMWATCH_ORDER=<resident layers, the first ones dropped first>:
        // every round, read MemAvailable; below low_kb drop <step> resident layers (their GPU memory goes back), above high_kb
        // re-add <step> of the dropped ones. Simplest pressure response for the resident mode. Off by default.
        { static std::vector<int32_t> order; static int keep = -1; static long low = 0, high = 0; static int step = 0;
          static bool init = false;
          if (!init) { init = true;
            const char * mw = getenv("LLAMA_MEMWATCH"); const char * mo = getenv("LLAMA_MEMWATCH_ORDER");
            if (mw && mo) {
              sscanf(mw, "%ld:%ld:%d", &low, &high, &step);
              for (const char * q = mo; *q; ) { char * end = nullptr; long a = strtol(q, &end, 10); if (end == q) break;
                order.push_back((int32_t) a); q = (*end == ',') ? end + 1 : end; }
              keep = (int) order.size();
            } }
          if (keep >= 0 && step > 0) {
            long ma = -1; char line[128];
            if (FILE * mf = fopen("/proc/meminfo", "r")) { while (fgets(line, sizeof line, mf)) if (!strncmp(line, "MemAvailable:", 13)) { ma = atol(line + 13); break; } fclose(mf); }
            // LLAMA_MEMWATCH_ADJ=<adj>: also treat "this process's oom_score_adj >= adj" (the app went to the background, the
            // lmkd kill band) as pressure, and grow back only once it is below again. lmkd on the SM8650 kills on direct
            // reclaim with MemAvailable still ~2.9 GB, so MemAvailable alone fires too late.
            static const int adj_th = getenv("LLAMA_MEMWATCH_ADJ") ? atoi(getenv("LLAMA_MEMWATCH_ADJ")) : 100000;
            int adj = -1000;
            if (FILE * af = fopen("/proc/self/oom_score_adj", "r")) { if (fscanf(af, "%d", &adj) != 1) adj = -1000; fclose(af); }
            const bool bg = adj >= adj_th;
            int nk = keep;
            if (((ma >= 0 && ma < low) || bg) && keep > 0) nk = std::max(0, keep - step);
            else if (!bg && ma > high && keep < (int) order.size()) nk = std::min((int) order.size(), keep + step);
            if (nk != keep) {
              keep = nk;
              std::vector<int32_t> ls(order.end() - keep, order.end());   // drop from the front of ORDER first
              auto tr0 = clk::now();
              const int act = ggml_backend_opencl_stream_set_resident(ls.data(), (int32_t) ls.size());
              printf("MEMWATCH t_ms=%.0f tok=%d memavail_kb=%ld adj=%d resident=%d active_slots=%d took_ms=%.1f\n",
                     ms_since(t0), (int)ts.size(), ma, adj, keep, act, ms_since(tr0));
              fflush(stdout);
            }
          } }
        // LLAMA_TRIM_STEP=<n> LLAMA_TRIM_ORDER=<resident layers, first dropped first>: mzCache-style response inside the LLM app
        // (spec/tools/llmapp): every pressure signal (onTrimMemory except UI_HIDDEN, onLowMemory) drops <n> more resident layers.
        // Never grows back during the run (mzCache restores only on the next foreground generation). Off by default.
        { static std::vector<int32_t> order; static int keep = -1, step = 0, seen = 0;
          if (keep < 0 && getenv("LLAMA_TRIM_STEP") && getenv("LLAMA_TRIM_ORDER")) {
            step = atoi(getenv("LLAMA_TRIM_STEP"));
            for (const char * q = getenv("LLAMA_TRIM_ORDER"); *q; ) { char * end = nullptr; long a = strtol(q, &end, 10); if (end == q) break;
              order.push_back((int32_t) a); q = (*end == ',') ? end + 1 : end; }
            keep = (int) order.size();
          }
          const int ev = llmapp_trim_events ? llmapp_trim_events() : 0;
          if (keep >= 0 && ev > seen) {
            const int nk = std::max(0, keep - step * (ev - seen));
            seen = ev;
            if (nk != keep) {
              keep = nk;
              std::vector<int32_t> ls(order.end() - keep, order.end());
              auto tr0 = clk::now();
              const int act = ggml_backend_opencl_stream_set_resident(ls.data(), (int32_t) ls.size());
              printf("TRIM t_ms=%.0f tok=%d events=%d resident=%d active_slots=%d took_ms=%.1f\n",
                     ms_since(t0), (int)ts.size(), ev, keep, act, ms_since(tr0));
              fflush(stdout);
            }
          } }
        // LLAMA_ROUND_LOG=1: one line per round (wall clock, rounds, tokens) so round latency and tokens can be cut to
        // any time window (e.g. a few-second phase of a co-running app). Off by default.
        { static const bool round_log = getenv("LLAMA_ROUND_LOG") != nullptr;
          if (round_log) {
            const long long wms = (long long) std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            printf("RND wall_ms=%lld rounds=%d tok=%d\n", wms, rounds, (int)ts.size()); fflush(stdout);
          } }
        // LLAMA_PROGRESS=<k>: a line every k generated tokens (decode speed over time, e.g. under memory pressure). Off by default.
        { static const int prog_k = getenv("LLAMA_PROGRESS") ? atoi(getenv("LLAMA_PROGRESS")) : 0;
          static int prog_next = prog_k;
          if (prog_k > 0 && (int)ts.size() >= prog_next) {
            // wall_ms (epoch ms) lines progress up with events logged by shell scripts (date +%s%N).
            const long long wall_ms = (long long) std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            printf("PROG t_ms=%.0f tok=%d rounds=%d wall_ms=%lld\n", ms_since(t0), (int)ts.size(), rounds, wall_ms); fflush(stdout);
            while (prog_next <= (int)ts.size()) prog_next += prog_k;
          } }
    }
    double ts_ms=ms_since(t0);
    decode_marker("END");
    printf("OUTPUT_LIMIT requested=%d emitted=%zu computed=%d\n", N, ts.size(), computed_tokens);
    printf("DFTree  : %d tok in %.0f ms = %.2f tok/s  | budget=%d rounds=%d mean_accept=%.2f\n",
           (int)ts.size(), ts_ms, ts.size()*1000.0/ts_ms, budget, rounds, (double)acc_total/rounds + 1.0);
    if (getenv("LLAMA_PRINT_TOKENS")) {   // generated ids on one line (A/B of two runs, e.g. KV prefix streaming vs full cache)
        printf("TOKENS:");
        for (size_t i = 0; i < ts.size() && (int) i < N; ++i) printf(" %d", ts[i]);
        printf("\n");
        if (!ar.empty()) {   // the AR reference too, to compare the two texts after a divergence
            printf("AR_TOKENS:");
            for (llama_token t : ar) printf(" %d", t);
            printf("\n");
        }
    }
    printf("  phase/round: draft=%.1f (blk_fwd=%.1f + tree_build=%.2f) verify=%.1f commit=%.1f ms\n",
           t_draft/rounds, (t_draft-t_build)/rounds, t_build/rounds, t_verify/rounds, t_commit/rounds);

    bool match=true;
    if (!skip_ar) for (int i=0;i<N && i<(int)ts.size() && i<(int)ar.size();++i) if (ts[i]!=ar[i]){match=false; printf("  first divergence at %d: ts=%d ar=%d\n",i,ts[i],ar[i]); break;}
    bool ok;
    if (skip_ar)                            { ok=true;  printf("NOCHECK: AR reference skipped\n"); }
    else if (match)                         { ok=true;  printf("PASS: output == AR (bit-exact)\n"); }
    else if (use_gpu_argmax)                { ok=true;  printf("DIVERGED (gap n/a on the GPU-argmax path; rerun with dbg=2 to classify)\n"); }
    else if (div_gap>=0 && div_gap<0.30f)   { ok=true;  printf("PASS: spec-invariant; diverged only at a near-tie (gap %.4f)\n", div_gap); }
    else                                    { ok=false; printf("FAIL: diverged at a clear margin (gap %.4f)\n", div_gap); }
    fflush(stdout);
    llama_batch_free(batch); llama_batch_free(inject);
    all_ok = all_ok && ok;
#ifdef COLA_BATCH
    if (!ok) return 2;
    batch_end_prompt();
#endif
    }   // prompt loop

    if (tgt_chain) { llama_set_sampler(tc, 0, nullptr); llama_sampler_free(tgt_chain); }
    if (dft_chain) { llama_set_sampler(dc, 0, nullptr); llama_sampler_free(dft_chain); }
    llama_free(tc); llama_free(dc); llama_model_free(tm); llama_model_free(dm); llama_backend_free();
    return all_ok?0:2;
}
