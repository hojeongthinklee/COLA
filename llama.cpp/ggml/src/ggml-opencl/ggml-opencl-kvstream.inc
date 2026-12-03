// KV prefix streaming (2026-10-01, measurement path). Included from ggml-opencl.cpp inside GGML_CL_STREAM_FILE_SRC.
//
// GGML_OPENCL_STREAM_KV=<file.kvst> (spec/tools/kvstream_encode.c): every round, the compressed K/V of tokens [0, P) of
// each target layer is read from flash (O_DIRECT, own worker thread, `nslots` staging buffers = prefetch depth) and
// decoded on the GPU (kv_queue) straight into the KV cache tensor's prefix. The layer's attention kernels wait on the
// decode marker (barrier on the main queue); the next round's decode waits on a marker enqueued when the layer's
// attention has been issued (last use). The cache itself keeps its full size, so this measures the round-latency and
// throughput of KV streaming with the real data path (reads, decode, waits, attention consuming the decoded bytes)
// while the memory it would free (P x n_layers x 4 KiB, minus the staging slots) is accounted for, not reclaimed.
//   GGML_OPENCL_STREAM_KV_SLOTS=3   staging buffers / prefetch depth
//   GGML_OPENCL_STREAM_KV_LWS=128   decode work-group size
//   GGML_OPENCL_STREAM_KV_VERIFY=n  first n layer fills: compare the decoded prefix with what the cache held (K + V rows)
//   GGML_OPENCL_STREAM_KV_SCRUB=1   zero the K prefix after each layer's use -> a late or missing fill corrupts the output
//                                   (proves the path is live: the attention really consumes what was streamed)
// Activation: the first kq mul_mat on the TARGET cache (buffer >= 512 MB, the draft's cache is ~160 MB) with <= 64 query
// rows = first decode graph after the prefill; the file must have been dumped from the same prompt + build.
struct ggml_cl_kvstream {
    bool inited = false, enabled = false, active = false, broken = false;
    int fd = -1; bool direct = false;
    uint32_t n_layers = 0, P = 0, kv_size = 0, n_embd = 0, lanes_k = 0, per_k = 0, lanes_v = 0, per_v = 0; uint64_t kv_bytes = 0;
    uint64_t stride = 0, off0 = 0;
    std::vector<uint32_t> k_words, v_words, used;
    std::vector<uint32_t> PL, lanes, per; uint32_t per_t = 440;   // per-layer P and derived lane geometry (same geom() as the encoder)
    // staging buffers vs prefetch depth are separate knobs: with immediate decode a buffer is held only from read
    // start to decode end (~16 ms, one read at a time), so 2 buffers serve any depth; depth = layers queued ahead
    // (GGML_OPENCL_STREAM_KV_DEPTH, default 2). Deferred (JIT) decode is what needs more buffers.
    int nslots = 2, depth = 2; size_t lws = 128;
    size_t piece = 4u << 20;   // home mode: blob pread piece (GGML_OPENCL_STREAM_KV_PIECE_MB); 1 MiB reads ran at ~1 GB/s, 4 MiB ~3.2 GB/s
    int readers = 1;           // GGML_OPENCL_STREAM_KV_READERS=n: the region is read by n threads at once (queue depth n against the weight reader's 1)
    // JIT decode (GGML_OPENCL_STREAM_KV_JIT=0 disables): the worker only reads; the decode of layers [W, next weight
    // layer) is issued by the main thread right before weight layer W's commit barrier, dependent on a marker at that
    // point, so it runs in the GPU's wait-for-weights window instead of time-slicing the inference kernels (the timeline
    // showed Adreno runs kernels from different queues one at a time: a decode inside a layer stretches it by ~90 % of
    // its duration, and only 28 % of KV decodes fell into idle windows). Layers whose read arrives late decode at their
    // own barrier as before. Boundary prefetch (GGML_OPENCL_STREAM_KV_BOUNDARY=k, default 8): at graph end the first k
    // layers of the next round are queued and decoded as soon as read (slot turnover), so the KV barrier waits that
    // clustered on layers 0..8 disappear.
    bool jit = false; int boundary_depth = 8;   // jit default OFF: measured no gain (see README), kept for experiments
    struct slot { cl_mem buf = nullptr; void * host = nullptr; cl_event busy = nullptr; int layer = -1; cl_event kev[2] = { nullptr, nullptr }; bool pending = false; };
    std::vector<slot> slots;
    cl_command_queue q = nullptr;
    cl_program prog = nullptr; cl_kernel kern = nullptr;
    struct layer { ggml_tensor * k = nullptr, * v = nullptr; cl_event last_use = nullptr; int home = -1; };
    std::vector<layer> L;
    // Home mode (GGML_OPENCL_STREAM_KV_HOMES=n, the memory-freeing path): the decoded prefix does not go back into the
    // cache (which llama runs at a small n_ctx holding only the tail) but into one of n "homes" — slots like the weight
    // slots, each large enough for the biggest layer's K+V prefix. llama attends to the home through two persistent
    // prefix tensors per layer (kvpre_k_l<N> [n_embd, P] row per token, kvpre_v_l<N> [P, n_embd] row per channel,
    // the cache's own K / transposed-V layouts) whose extra is re-pointed to the home right before the layer's kq.
    // Like the weight slots, the home is also the read target: the compressed region (file v2, blob first, metadata at
    // the tail) is pread to byte `region_at` of the home and decoded band by band in order into the front of the same
    // home (K at 0, V^T at 2*P*n_embd); the encoder chose region_at so that no band's output reaches its own or any later
    // band's input. The worker reuses a home once its occupant's last-use marker (enqueued after that layer's attention)
    // has completed, so n = prefetch depth + 1 homes hold the current layer and `depth` layers ahead.
    int nhomes = 0; size_t home_bytes = 0; ggml_backend_buffer_t home_buf = nullptr;   // home_buf: 4 KiB marker that gives the prefix tensors a backend buffer
    struct home_t { cl_mem buf = nullptr; void * host = nullptr; int layer = -1; cl_event last_use = nullptr; cl_event kev[2] = { nullptr, nullptr }; int n_pending = 0; };
    // Bundles (GGML_OPENCL_STREAM_KV_BUNDLE=k): k consecutive layers' regions are one pread (k x stride, contiguous in the
    // file) into one home that holds the k decoded outputs in front and the k regions at `b_region_at`. The in-place condition
    // of layer j in the bundle gains the slack the previous outputs (raw > stride) consume: b_region_at = max_j [sum_{i<j}
    // (raw_i - stride) + region_at_j]. A home is reused when the LAST layer of its bundle has been marked (n_pending).
    // Motivation (3.5k, 2026-10-02): a KV request scales with P (11.6 MB at 3.5k) and the UFS pays for small requests.
    int bundle = 1; std::vector<uint32_t> b_region_at;
    // Staging ring (GGML_OPENCL_STREAM_KV_STAGE=n, home mode, compressed files): the reader thread preads each bundle's
    // compressed regions into one of n host-mapped staging buffers, independent of the GPU's progress; a dispatcher thread
    // gives the bundle a home and enqueues its decode (staging -> home) with the previous occupant's last-use marker as a
    // GPU-side dependency, so no thread waits for the GPU except to recycle a staging buffer (decode done, a few ms).
    // Homes then hold only decoded data (4*n*(P+T) per layer). Why only KV needs it: every layer's KV has a deadline every
    // round, and with the home as read target a read could not start before the previous occupant's attention finished,
    // so KV reads could not use the flash's idle moments; weight reads are rarer and the GPU waits on them in read-bound runs.
    struct stage_t { cl_mem buf = nullptr; void * host = nullptr; cl_event busy = nullptr; bool pending = false; };   // pending: staged, decode not enqueued yet
    int nstage = 0; size_t stage_bytes = 0; std::vector<stage_t> stage;
    struct staged_t { int l0, l1, s; bool ok; };
    std::deque<staged_t> staged; bool disp_started = false; int disp_active = 0;
    // Unified home (GGML_OPENCL_STREAM_KV_TAIL=T, T = the tail cache's n_ctx): each layer's home area is [K: P+T rows][V^T:
    // n_embd rows of stride P+T]; the decode fills the first P, the graph copies the cache's [0, n_kv) rows behind it and
    // runs the ordinary single attention over P + n_kv (no two-piece split). Compressed regions shift by 4*T*n_embd bytes
    // (the V^T area moves by 2*T*n_embd and its rows stretch by at most another 2*T*n_embd), which keeps the in-place
    // condition the encoder established.
    uint32_t tail = 0;
    uint32_t cap(int l) const { return PL[l] + tail; }
    std::vector<home_t> homes;
    ggml_context * pctx = nullptr; std::vector<ggml_tensor *> pk, pv; std::vector<ggml_tensor_extra_cl> exk, exv;
    // file geometry: version, blocks per band, per-layer region placement and the byte offsets of each part inside a region
    uint32_t ver = 1, bpb = 32; uint64_t home_bytes_file = 0;
    // Raw file (v3 "KVST0003", spec/tools/kvstream_raw.c): uncompressed K/V in the unified home layout, per layer
    // [V^T: n_embd rows of stride P+T, first P filled][K: P rows] -> one pread into the home, no GPU decode at all.
    // For the compute-bound region, where the GPU is the limit and the flash has slack (a compressed KV costs GPU time there).
    bool raw = false; uint32_t raw_tail = 0;
    std::vector<uint32_t> region_at, o_wk, o_wv, o_offk, o_offv, o_tabk, o_tabv;
    // GGML_OPENCL_STREAM_KV_VERIFY_DUMP=<kv.bin> (+ _KV_VERIFY=n): after the first n home fills, compare the decoded
    // K prefix and some V^T rows with the sequence-state dump the file was encoded from
    struct { int fd = -1; uint32_t cells = 0, n_embd = 0; std::vector<uint64_t> k_off, v_off; } dump;
    std::unordered_map<const ggml_tensor *, bool> is_target;
    std::unordered_set<cl_mem> target_bufs; bool frozen = false;
    // worker
    std::mutex mtx; std::condition_variable cv; bool quit = false, started = false;
    std::deque<std::pair<int, bool>> queue; int active_layer = -1;   // (layer, decode immediately)
    struct done_t { int layer; cl_event ready; bool ok; int slot; bool decoded; int home; size_t out_off = 0; };   // out_off: byte offset of the layer's K in its home
    std::vector<done_t> done;
    int last_layer = -1;
    uint64_t n_fills = 0, n_waits = 0, n_graphs = 0, n_late = 0, n_jit = 0; int64_t wait_us = 0, read_us = 0;
    int verify_left = 0; bool scrub = false;
    cl_context ctx = nullptr;
};
static ggml_cl_kvstream g_cl_kv;

static const char * ggml_cl_kv_kernel_src = R"CL(
#define RN(x, q, pn, cnt, st) if (x < 65536u) { x = (x << 16) | (uint) q.s0; q = q.s12345670; if (++cnt == 8u) { q = vload8(0, st + pn); pn += 8; cnt = 0; } }
#define PAIR(x, q, pn, cnt, st, w) { uint s = x & 2047u; uint e = lt[s]; uint sym = e & 1023u; x = ((e >> 10) & 2047u) * (x >> 11) + s - (e >> 21); RN(x, q, pn, cnt, st) \
    uint ra = x & 2047u; x >>= 11; RN(x, q, pn, cnt, st) uint rb = x & 2047u; x >>= 11; RN(x, q, pn, cnt, st) \
    w = (((ra >> 10) << 15) | ((sym >> 5) << 10) | (ra & 1023u)) | ((((rb >> 10) << 15) | ((sym & 31u) << 10) | (rb & 1023u)) << 16); }
__kernel void kv_dec(__global const uchar * slot, uint tab_off, uint off_off, uint words_off,
                     __global ushort * out, ulong out_elem_off, uint per, uint lanes, uint row_len, uint row_stride, uint n_valid, uint lane_base) {
    __local uint lt[2048];
    __global const uint * T = (__global const uint *)(slot + tab_off);
    for (uint i = get_local_id(0); i < 2048u; i += get_local_size(0)) lt[i] = T[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint lane = get_global_id(0) + lane_base;
    if (lane >= lanes) return;
    __global const uint * off = (__global const uint *)(slot + off_off);
    __global const ushort * st = (__global const ushort *)(slot + words_off) + off[lane];
    uint x = ((uint) st[0] << 16) | st[1]; ushort8 q = vload8(0, st + 2); uint pn = 10, cnt = 0;
    const uint steps = per / 8u, b = lane / 64u, j = lane % 64u;
    for (uint k = 0; k < steps; ++k) {
        uint w0, w1, w2, w3;
        PAIR(x, q, pn, cnt, st, w0) PAIR(x, q, pn, cnt, st, w1) PAIR(x, q, pn, cnt, st, w2) PAIR(x, q, pn, cnt, st, w3)
        const uint g = b * 64u * per + k * 512u + j * 8u;
        if (g < n_valid) {
            const uint row = g / row_len, col = g - row * row_len;
            const ulong idx = out_elem_off + (ulong) row * row_stride + col;
            vstore4((uint4)(w0, w1, w2, w3), 0, (__global uint *)(out + idx));
        }
    }
}
)CL";

static void ggml_cl_kv_worker();

static bool ggml_cl_kv_init(ggml_backend_opencl_context * backend_ctx) {
    ggml_cl_kvstream & E = g_cl_kv;
    if (E.inited) return E.enabled;
    E.inited = true;
    const char * path = getenv("GGML_OPENCL_STREAM_KV");
    if (!path) return false;
    int pfd = open(path, O_RDONLY);
    if (pfd < 0) { fprintf(stderr, "[kvstream] open failed: %s\n", path); return false; }
    uint8_t h[4096];
    if (pread(pfd, h, 4096, 0) != 4096 || (memcmp(h, "KVST0001", 8) != 0 && memcmp(h, "KVST0002", 8) != 0 && memcmp(h, "KVST0003", 8) != 0)) { fprintf(stderr, "[kvstream] bad header\n"); close(pfd); return false; }
    E.ver = h[7] - '0';
    uint32_t u[10]; memcpy(u, h + 8, sizeof u);
    E.n_layers = u[1]; E.P = u[2]; E.kv_size = u[3]; E.n_embd = u[4]; E.lanes_k = u[5]; E.per_k = u[6]; E.lanes_v = u[7]; E.per_v = u[8];
    memcpy(&E.stride, h + 48, 8); memcpy(&E.off0, h + 56, 8);
    if (E.ver >= 2) { memcpy(&E.bpb, h + 64, 4); memcpy(&E.home_bytes_file, h + 72, 8); }
    E.k_words.resize(E.n_layers); E.v_words.resize(E.n_layers); E.used.resize(E.n_layers);
    E.PL.resize(E.n_layers); E.lanes.resize(E.n_layers); E.per.resize(E.n_layers); if (u[9]) E.per_t = u[9];
    E.region_at.assign(E.n_layers, 0); E.o_wk.resize(E.n_layers); E.o_wv.resize(E.n_layers); E.o_offk.resize(E.n_layers); E.o_offv.resize(E.n_layers); E.o_tabk.resize(E.n_layers); E.o_tabv.resize(E.n_layers);
    auto geom = [&](size_t n_real, uint32_t * lanes, uint32_t * per) {   // mirrors kvstream_encode.c geom()
        uint32_t l = (uint32_t)((n_real + E.per_t - 1) / E.per_t); l = (l + 63) / 64 * 64; *lanes = l; *per = (uint32_t)(((n_real + l - 1) / l + 7) / 8 * 8); };
    uint64_t kv_bytes = 0;
    for (uint32_t l = 0; l < E.n_layers; l++) {
        uint32_t t[8] = { 0 };
        if (E.ver >= 2) memcpy(t, h + 256 + l * 32, 32); else memcpy(t, h + 256 + l * 16, 16);
        E.k_words[l] = t[0]; E.v_words[l] = t[1]; E.used[l] = t[2]; E.region_at[l] = t[4];
        E.PL[l] = E.used[l] ? (t[3] ? t[3] : E.P) : 0;   // old files: 4th word 0 -> global P
        if (E.used[l]) { geom((size_t) E.PL[l] * E.n_embd, &E.lanes[l], &E.per[l]); kv_bytes += (uint64_t) E.PL[l] * E.n_embd * 4; } else { E.lanes[l] = E.per[l] = 0; }
        // byte offsets of the parts inside region l
        const uint32_t L4 = E.lanes[l] * 4;
        if (E.ver >= 2) {   // [wordsK][wordsV] pad4 [offK][offV][tabK][tabV]
            const uint32_t meta = ((E.k_words[l] + E.v_words[l]) * 2 + 3) / 4 * 4;
            E.o_wk[l] = 0; E.o_wv[l] = E.k_words[l] * 2; E.o_offk[l] = meta; E.o_offv[l] = meta + L4; E.o_tabk[l] = meta + 2 * L4; E.o_tabv[l] = E.o_tabk[l] + 8192;
        } else {            // [tabK][tabV][offK][offV][wordsK][wordsV]
            E.o_tabk[l] = 0; E.o_tabv[l] = 8192; E.o_offk[l] = 16384; E.o_offv[l] = 16384 + L4; E.o_wk[l] = 16384 + 2 * L4; E.o_wv[l] = E.o_wk[l] + E.k_words[l] * 2;
        }
    }
    E.kv_bytes = kv_bytes;
    if (const char * e = getenv("GGML_OPENCL_STREAM_KV_TAIL")) { int v = atoi(e); if (v > 0 && v <= 65536) E.tail = (uint32_t) v; }
    if (E.ver == 3) {
        E.raw = true; memcpy(&E.raw_tail, h + 64, 4);
        if (E.tail != E.raw_tail) { fprintf(stderr, "[kvstream] raw file was written for tail %u, GGML_OPENCL_STREAM_KV_TAIL=%u\n", E.raw_tail, E.tail); abort(); }
        for (uint32_t l = 0; l < E.n_layers; l++) E.region_at[l] = 0;
    } else if (E.tail) for (uint32_t l = 0; l < E.n_layers; l++) if (E.used[l]) E.region_at[l] += 4u * E.tail * E.n_embd;
    close(pfd);
    E.fd = open(path, O_RDONLY | O_DIRECT); E.direct = E.fd >= 0;
    if (E.fd < 0) { E.fd = open(path, O_RDONLY); fprintf(stderr, "[kvstream] O_DIRECT open failed, buffered reads\n"); }
    if (const char * e = getenv("GGML_OPENCL_STREAM_KV_SLOTS")) { int v = atoi(e); if (v >= 1 && v <= 16) E.nslots = v; }
    if (const char * e = getenv("GGML_OPENCL_STREAM_KV_LWS")) { int v = atoi(e); if (v >= 32 && v <= 1024) E.lws = (size_t) v; }
    if (const char * e = getenv("GGML_OPENCL_STREAM_KV_VERIFY")) E.verify_left = atoi(e);
    if (const char * e = getenv("GGML_OPENCL_STREAM_KV_DEPTH")) { int v = atoi(e); if (v >= 1 && v <= 35) E.depth = v; }
    if (const char * e = getenv("GGML_OPENCL_STREAM_KV_JIT")) E.jit = atoi(e) != 0;
    if (const char * e = getenv("GGML_OPENCL_STREAM_KV_BOUNDARY")) { int v = atoi(e); if (v >= 0 && v <= 36) E.boundary_depth = v; }
    if (const char * e = getenv("GGML_OPENCL_STREAM_KV_PIECE_MB")) { int v = atoi(e); if (v >= 1 && v <= 64) E.piece = (size_t) v << 20; }
    if (const char * e = getenv("GGML_OPENCL_STREAM_KV_READERS")) { int v = atoi(e); if (v >= 1 && v <= 8) E.readers = v; }
    g_cl_kv_priority = getenv("GGML_OPENCL_STREAM_KV_PRIORITY") && atoi(getenv("GGML_OPENCL_STREAM_KV_PRIORITY")) != 0;
    g_cl_arb.enabled = getenv("GGML_OPENCL_STREAM_IOQ") && atoi(getenv("GGML_OPENCL_STREAM_IOQ")) != 0;
    if (g_cl_arb.enabled) g_cl_kv_priority = false;   // the arbiter orders by need; the KV-first gate would only add waits
    E.scrub = getenv("GGML_OPENCL_STREAM_KV_SCRUB") != nullptr;
    if (const char * e = getenv("GGML_OPENCL_STREAM_KV_HOMES")) { int v = atoi(e); if (v >= 2 && v <= 36) E.nhomes = v; }
    if (E.nhomes) { E.jit = false; if (!getenv("GGML_OPENCL_STREAM_KV_VERIFY_DUMP")) E.verify_left = 0; }   // JIT / cache-verify belong to the measurement path
    if (E.nhomes && E.ver < 2) { fprintf(stderr, "[kvstream] home mode needs a v2 file (KVST0002, in-place layout); %s is v1\n", path); abort(); }
    if (const char * dp = getenv("GGML_OPENCL_STREAM_KV_VERIFY_DUMP")) {   // sequence-state dump: walk the header to the per-layer K / V data offsets
        int fd = open(dp, O_RDONLY);
        if (fd < 0) { fprintf(stderr, "[kvstream] verify dump open failed: %s\n", dp); }
        else {
            uint64_t o = 0; auto r32 = [&]{ uint32_t x = 0; pread(fd, &x, 4, (off_t) o); o += 4; return x; }; auto r64 = [&]{ uint64_t x = 0; pread(fd, &x, 8, (off_t) o); o += 8; return x; };
            r32(); r32(); const uint32_t ntok = r32(); o += 4ull * ntok; r32(); const uint32_t cells = r32();
            for (uint32_t i = 0; i < cells; i++) { r32(); const uint32_t n = r32(); o += 4ull * n; }
            r32(); const uint32_t nl = r32();
            E.dump.k_off.resize(nl); E.dump.v_off.resize(nl); uint64_t row = 0;
            for (uint32_t l = 0; l < nl; l++) { r32(); row = r64(); E.dump.k_off[l] = o; o += (uint64_t) cells * row; }
            for (uint32_t l = 0; l < nl; l++) { r32(); const uint32_t el = r32(), ne = r32(); E.dump.v_off[l] = o; o += (uint64_t) ne * cells * el; }
            E.dump.fd = fd; E.dump.cells = cells; E.dump.n_embd = (uint32_t) (row / 2);
            fprintf(stderr, "[kvstream] verify dump %s: %u cells, %u layers, n_embd %u\n", dp, cells, nl, E.dump.n_embd);
        }
    }
    E.ctx = backend_ctx->context;
    cl_int err;
    g_cl_tl.init();
    cl_queue_properties qprops[] = { CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0 };
    E.q = clCreateCommandQueueWithProperties(backend_ctx->context, backend_ctx->device, g_cl_tl.enabled ? qprops : NULL, &err); CL_CHECK(err);
    g_cl_tl.calibrate(E.q);
    E.prog = build_program_from_source(backend_ctx->context, backend_ctx->device, ggml_cl_kv_kernel_src, "-cl-std=CL2.0");
    E.kern = clCreateKernel(E.prog, "kv_dec", &err); CL_CHECK(err);
    const size_t slot_bytes = (size_t) E.stride;
    if (E.nhomes) E.nslots = 0;   // home mode: the home is the read target, no staging
    E.slots.resize(E.nslots);
    for (int s = 0; s < E.nslots; s++) {
        E.slots[s].buf = clCreateBuffer(backend_ctx->context, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, slot_bytes, NULL, &err); CL_CHECK(err);
        void * p = clEnqueueMapBuffer(E.q, E.slots[s].buf, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, slot_bytes, 0, NULL, NULL, &err); CL_CHECK(err);
        GGML_ASSERT(p && (((uintptr_t) p & 4095) == 0) && "kvstream slot map not 4K aligned");
        E.slots[s].host = p;
    }
    E.L.resize(E.n_layers);
    if (E.nhomes) {
        size_t hb = (size_t) E.home_bytes_file;
        for (uint32_t l = 0; l < E.n_layers; l++) if (E.used[l]) hb = std::max(hb, (size_t) E.region_at[l] + E.used[l]);
        if (const char * e = getenv("GGML_OPENCL_STREAM_KV_BUNDLE")) { int v = atoi(e); if (v >= 1 && v <= 8) E.bundle = v; }
        if (E.bundle > 1) {
            bool all_used = true; for (uint32_t l = 0; l < E.n_layers; l++) all_used = all_used && E.used[l];
            if (!all_used) { fprintf(stderr, "[kvstream] bundles need every layer to have a KV region; bundle = 1\n"); E.bundle = 1; }
        }
        if (const char * e = getenv("GGML_OPENCL_STREAM_KV_STAGE")) { int v = atoi(e); if (v >= 1 && v <= 32 && !E.raw && E.ver >= 2) E.nstage = v; }
        if (E.raw || E.nstage) {   // home area per layer = decoded K + V^T only (4 * n * (P+T)), no compressed region
            hb = 0;
            for (uint32_t b = 0; b < E.n_layers; b += E.bundle) {
                size_t a = 0; for (uint32_t l = b; l < std::min(E.n_layers, b + E.bundle); l++) a += (size_t) 4 * E.cap(l) * E.n_embd;
                hb = std::max(hb, a);
            }
        } else if (E.bundle > 1) {
            const uint32_t nb = (E.n_layers + E.bundle - 1) / E.bundle;
            E.b_region_at.assign(nb, 0); hb = 0;
            for (uint32_t b = 0; b < nb; b++) {
                size_t need = 0, outs = 0; const uint32_t l0 = b * E.bundle, l1 = std::min(E.n_layers, l0 + E.bundle);
                for (uint32_t l = l0; l < l1; l++) {
                    const size_t raw = (size_t) E.cap(l) * E.n_embd * 4;
                    const size_t rel = (l - l0) * (size_t) E.stride;                  // where region l lands inside the block
                    if (outs + E.region_at[l] > rel + need) need = outs + E.region_at[l] - rel;
                    outs += raw;
                }
                E.b_region_at[b] = (uint32_t) ((need + 4095) / 4096 * 4096);
                hb = std::max(hb, (size_t) E.b_region_at[b] + (l1 - l0) * (size_t) E.stride);
            }
        }
        E.home_bytes = (hb + 4095) / 4096 * 4096;
        if (E.nstage) {
            E.stage_bytes = (size_t) E.bundle * E.stride;
            E.stage.resize(E.nstage);
            for (int s = 0; s < E.nstage; s++) {
                E.stage[s].buf = clCreateBuffer(backend_ctx->context, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, E.stage_bytes, NULL, &err); CL_CHECK(err);
                void * p = clEnqueueMapBuffer(E.q, E.stage[s].buf, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, E.stage_bytes, 0, NULL, NULL, &err); CL_CHECK(err);
                GGML_ASSERT(p && (((uintptr_t) p & 4095) == 0) && "kvstream staging map not 4K aligned");
                E.stage[s].host = p;
            }
            fprintf(stderr, "[kvstream] staging ring: %d x %.1f MB (%.1f MB), homes hold decoded data only\n", E.nstage, E.stage_bytes / 1e6, E.nstage * E.stage_bytes / 1e6);
        }
        E.homes.resize(E.nhomes);
        for (int s = 0; s < E.nhomes; s++) {   // host-mapped like the staging slots: pread lands in the home, the decode reads and writes it in place
            E.homes[s].buf = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, E.home_bytes, NULL, &err); CL_CHECK(err);
            void * p = clEnqueueMapBuffer(E.q, E.homes[s].buf, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, E.home_bytes, 0, NULL, NULL, &err); CL_CHECK(err);
            GGML_ASSERT(p && (((uintptr_t) p & 4095) == 0) && "kvstream home map not 4K aligned");
            E.homes[s].host = p;
        }
        ggml_backend_dev_t kv_dev = ggml_backend_reg_dev_get(ggml_backend_opencl_reg(), 0);
        E.home_buf = ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(kv_dev), 4096);
        GGML_ASSERT(E.home_buf && "kvstream: marker buffer allocation failed");
        ggml_backend_buffer_set_usage(E.home_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);   // the scheduler keeps ops on these tensors on the OpenCL backend
        E.exk.resize(E.n_layers); E.exv.resize(E.n_layers); E.pk.assign(E.n_layers, nullptr); E.pv.assign(E.n_layers, nullptr);
        ggml_init_params ip = { ggml_tensor_overhead() * 2 * E.n_layers + 1024, nullptr, true };
        E.pctx = ggml_init(ip);
        char * base = (char *) ggml_backend_buffer_get_base(E.home_buf);
        for (uint32_t l = 0; l < E.n_layers; l++) {
            if (!E.used[l]) continue;
            E.exk[l] = { E.homes[0].buf, 0, 0 }; E.exv[l] = { E.homes[0].buf, 0, 0 };
            ggml_tensor * k = ggml_new_tensor_2d(E.pctx, GGML_TYPE_F16, E.n_embd, E.cap(l));   // row per token (cache K layout); [P, P+T) = tail copy
            ggml_tensor * v = ggml_new_tensor_2d(E.pctx, GGML_TYPE_F16, E.cap(l), E.n_embd);   // row per channel (cache V^T layout, stride P+T)
            ggml_format_name(k, "kvpre_k_l%u", l); ggml_format_name(v, "kvpre_v_l%u", l);
            k->buffer = E.home_buf; k->data = base; k->extra = &E.exk[l];
            v->buffer = E.home_buf; v->data = base; v->extra = &E.exv[l];
            E.pk[l] = k; E.pv[l] = v; E.L[l].k = k; E.L[l].v = v;
        }
    }
    E.enabled = true;
    fprintf(stderr, "[kvstream] ON: %s — %u layers, P=%u tokens (%.0f MB of KV per round, %.1f MB per layer compressed), kv_size %u, slots %d x %.1f MB, depth %d, lws %zu, jit %d, boundary %d%s%s%s\n",
            path, E.n_layers, E.P, (double) E.kv_bytes / 1e6, (double) E.stride / 1e6, E.kv_size, E.nslots, slot_bytes / 1e6, E.depth, E.lws,
            (int) E.jit, E.boundary_depth, E.verify_left ? " VERIFY" : "", E.scrub ? " SCRUB" : "", E.nhomes ? " HOMES" : "");
    if (E.nhomes) fprintf(stderr, "[kvstream] home mode: %d homes x %.1f MB (%.1f MB; raw K+V of the largest layer %.1f MB), in-place bands of %u blocks, prefix tensors kvpre_{k,v}_l<N>; the cache holds only the tail\n",
                          E.nhomes, E.home_bytes / 1e6, (double) E.nhomes * E.home_bytes / 1e6, (double) E.P * E.n_embd * 4 / 1e6, E.bpb, E.bundle);
    return true;
}

// llama's KV-prefix provider (llama_set_kv_prefix): layer il's streamed prefix length and its K / V^T prefix tensors.
int32_t ggml_backend_opencl_kv_prefix(void * ud, int il, ggml_tensor ** k, ggml_tensor ** v) {
    GGML_UNUSED(ud);
    ggml_cl_kvstream & E = g_cl_kv;
    if (!E.inited) ggml_cl_kv_init(ggml_cl_init(ggml_backend_reg_dev_get(ggml_backend_opencl_reg(), 0)));
    if (!E.enabled || !E.nhomes || il < 0 || il >= (int) E.n_layers || !E.used[il]) return 0;
    *k = E.pk[il]; *v = E.pv[il];
    return (int32_t) E.PL[il];
}

static bool ggml_cl_kv_has_locked(int layer) {
    ggml_cl_kvstream & E = g_cl_kv;
    // bundles: a layer is covered when any layer of its bundle is queued, being read or decoded (a duplicate queue entry
    // popped after its bundle was consumed would re-read the bundle for the next round and pin a home — deadlocked once)
    const int l0 = E.bundle > 1 ? layer / E.bundle * E.bundle : layer;
    const int l1 = E.bundle > 1 ? std::min((int) E.n_layers, l0 + E.bundle) : layer + 1;
    if (E.active_layer >= l0 && E.active_layer < l1) return true;
    for (auto & q : E.queue) if (q.first >= l0 && q.first < l1) return true;
    for (auto & d : E.done) if (d.layer >= l0 && d.layer < l1) return true;
    for (auto & st : E.staged) if (st.l0 <= layer && layer < st.l1) return true;
    if (E.disp_active > 0 && E.disp_active - 1 >= l0 && E.disp_active - 1 < l1) return true;
    return false;
}

static cl_event ggml_cl_kv_decode_now(int layer, int slot, cl_event extra_dep);

// called before an OpenCL buffer is freed: if it holds the target cache, stop the worker first (a boundary prefetch
// queued at the last graph end would otherwise decode into a freed buffer -> CL_INVALID_MEM_OBJECT at exit)
static void ggml_cl_kv_before_buffer_free(const std::vector<cl_mem> & bufs) {
    ggml_cl_kvstream & E = g_cl_kv;
    if (!E.enabled) return;
    bool mine = false; for (cl_mem b : bufs) if (E.target_bufs.count(b)) mine = true;
    if (!mine) return;
    {
        std::unique_lock<std::mutex> lk(E.mtx);
        E.quit = true; E.queue.clear(); E.cv.notify_all();
        E.cv.wait_for(lk, std::chrono::seconds(5), [&]{ return E.active_layer < 0 && E.disp_active == 0; });
        E.staged.clear();
        for (auto & d : E.done) if (d.ready) clReleaseEvent(d.ready);
        E.done.clear();
    }
    if (E.q) clFinish(E.q);
    E.enabled = false; E.active = false;
}

// JIT: before weight layer W's commit barrier, issue the decodes of the KV layers in [W, next streamed weight layer)
// whose reads are done, dependent on a marker at this point of the main queue (= where the GPU starts waiting for W).
static void ggml_cl_kv_launch_pending(ggml_backend_opencl_context * backend_ctx, int W) {
    ggml_cl_kvstream & E = g_cl_kv;
    if (!E.enabled || !E.active || !E.jit) return;
    // Range (W, nextW]: W's own KV was issued at the previous weight layer's point. Issuing it here would make W's kq
    // wait for a decode that can only start once the GPU reaches W — a pure stall whenever W's weights were on time
    // (measured: JIT with range [W, nextW) gained nothing, 561 vs 561 ms). One window earlier, the decode runs in W's
    // wait window or at worst overlaps W's compute as before, and is done long before nextW needs it.
    int nextW = (int) E.n_layers - 1;
    for (int l : g_cl_stream.layer_order) if (l > W && l < (int) E.n_layers) { nextW = l; break; }
    std::vector<std::pair<int, int>> todo;   // (layer, slot)
    {
        std::lock_guard<std::mutex> lk(E.mtx);
        for (auto & d : E.done) if (!d.decoded && d.ok && d.layer > W && d.layer <= nextW) todo.push_back({ d.layer, d.slot });
    }
    if (todo.empty()) return;
    cl_event mark; CL_CHECK(clEnqueueMarkerWithWaitList(backend_ctx->queue, 0, NULL, &mark));
    for (auto & t : todo) {
        clRetainEvent(mark);
        cl_event ready = ggml_cl_kv_decode_now(t.first, t.second, mark);   // consumes one ref of mark
        std::lock_guard<std::mutex> lk(E.mtx);
        for (auto & d : E.done) if (d.layer == t.first && !d.decoded) { d.decoded = true; d.ready = ready; break; }
    }
    clReleaseEvent(mark);
    E.cv.notify_all();
}

static void ggml_cl_kv_mark_last_use(ggml_backend_opencl_context * backend_ctx, int layer) {
    ggml_cl_kvstream & E = g_cl_kv;
    ggml_cl_kvstream::layer & Lr = E.L[layer];
    if (E.scrub && Lr.k) {
        ggml_tensor_extra_cl * ex = (ggml_tensor_extra_cl *) Lr.k->extra;
        const cl_ushort zero = 0;
        CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, ex->data_device, &zero, sizeof zero, ex->offset, (size_t) E.PL[layer] * E.n_embd * 2, 0, NULL, NULL));
    }
    cl_event ev; CL_CHECK(clEnqueueMarkerWithWaitList(backend_ctx->queue, 0, NULL, &ev));
    clFlush(backend_ctx->queue);   // the worker may block on a decode that waits for this marker
    std::lock_guard<std::mutex> lk(E.mtx);
    if (E.nhomes) {   // home mode: the marker frees the layer's home for the next occupant (bundles: after the last layer of the bundle)
        if (Lr.home >= 0 && E.homes[Lr.home].n_pending > 0) {
            ggml_cl_kvstream::home_t & H = E.homes[Lr.home];
            if (H.last_use) clReleaseEvent(H.last_use);
            if (--H.n_pending == 0) H.last_use = ev; else { H.last_use = nullptr; clReleaseEvent(ev); }
        } else { clReleaseEvent(ev); }
        Lr.home = -1;
        E.cv.notify_all();
        return;
    }
    if (Lr.last_use) clReleaseEvent(Lr.last_use);
    Lr.last_use = ev;
}

static void ggml_cl_kv_graph_end(ggml_backend_opencl_context * backend_ctx) {
    ggml_cl_kvstream & E = g_cl_kv;
    if (!E.enabled || !E.active) return;
    if (E.last_layer >= 0) {
        ggml_cl_kv_mark_last_use(backend_ctx, E.last_layer); E.last_layer = -1;
        // boundary prefetch: the next round's first layers, decoded as soon as read (no idle window to aim at here)
        std::lock_guard<std::mutex> lk(E.mtx);
        for (int j = 0, issued = 0; j < (int) E.n_layers && issued < E.boundary_depth; j++) {
            if (E.used[j] == 0) continue;
            if (E.L[j].k && E.L[j].v && !ggml_cl_kv_has_locked(j)) E.queue.push_back({ j, true });
            issued++;
        }
        E.cv.notify_all();
    }
    E.n_graphs++;
    if (g_cl_stream.counters && (E.n_graphs % 20) == 0) {
        fprintf(stderr, "[kvstream] graphs %llu fills %llu waits %llu wait %.1f ms read %.1f ms (per fill %.2f) jit %llu late %llu\n",
                (unsigned long long) E.n_graphs, (unsigned long long) E.n_fills, (unsigned long long) E.n_waits, E.wait_us / 1e3, E.read_us / 1e3, E.n_fills ? E.read_us / 1e3 / E.n_fills : 0.0,
                (unsigned long long) E.n_jit, (unsigned long long) E.n_late);
        if (g_cl_arb.enabled) fprintf(stderr, "[kvstream] ioq grants %llu waited %llu (%.1f ms total)\n", (unsigned long long) g_cl_arb.n_acq, (unsigned long long) g_cl_arb.n_waited, g_cl_arb.wait_us / 1e3);
    }
}

static void ggml_cl_kv_ensure_layer(ggml_backend_opencl_context * backend_ctx, int layer) {
    ggml_cl_kvstream & E = g_cl_kv;
    const int64_t _tl0 = ggml_time_us();
    if (g_cl_stream.submitprof) g_cl_tl.mark(backend_ctx->queue, "gk0", layer);
    if (!E.started) { E.started = true; std::thread(ggml_cl_kv_worker).detach(); }
    if (E.last_layer >= 0 && E.last_layer != layer) ggml_cl_kv_mark_last_use(backend_ctx, E.last_layer);
    E.last_layer = layer;
    g_cl_arb.cur.store(layer);   // flash arbiter deadline origin (home mode: every target layer passes here)
    cl_event ready = nullptr; bool ok = false; int dslot = -1; bool decoded = true; int home = -1;
    {
        std::unique_lock<std::mutex> lk(E.mtx);
        if (!ggml_cl_kv_has_locked(layer)) { E.queue.push_front({ layer, true }); E.n_waits++; E.cv.notify_all(); }
        const int64_t t0 = ggml_time_us();
        int di = -1;
        E.cv.wait(lk, [&]{ for (size_t i = 0; i < E.done.size(); i++) if (E.done[i].layer == layer) { di = (int) i; return true; } return false; });
        E.wait_us += ggml_time_us() - t0;
        ready = E.done[di].ready; ok = E.done[di].ok; dslot = E.done[di].slot; decoded = E.done[di].decoded; home = E.done[di].home; const size_t out_off = E.done[di].out_off; E.done.erase(E.done.begin() + di);
        if (E.nhomes && ok) {   // point the layer's prefix tensors at the home that holds its decoded K (front) / V^T (after K)
            const cl_ulong vt = (cl_ulong) E.cap(layer) * E.n_embd * 2;   // size of one of the two areas
            E.exk[layer].data_device = E.homes[home].buf; E.exk[layer].offset = E.raw ? (cl_ulong) out_off + vt : (cl_ulong) out_off;
            E.exv[layer].data_device = E.homes[home].buf; E.exv[layer].offset = E.raw ? (cl_ulong) out_off : (cl_ulong) out_off + vt;
            E.L[layer].home = home;
        }
        // prefetch the next layers (cyclic) up to the slot count — only layers whose cache tensors are known
        for (int j = 1, issued = 0; j < (int) E.n_layers && issued < E.depth; j++) {   // next `depth` layers that stream KV
            const int next = (int) ((layer + j) % E.n_layers);
            if (E.used[next] == 0) continue;
            if (!E.L[next].k || !E.L[next].v) { if (!E.broken) fprintf(stderr, "[kvstream] prefetch: layer %d tensors not registered yet\n", next); continue; }
            if (!ggml_cl_kv_has_locked(next)) E.queue.push_back({ next, false });
            issued++;
        }
        E.cv.notify_all();
    }
    if (ok && !decoded) { ready = ggml_cl_kv_decode_now(layer, dslot, nullptr); E.n_late++; }   // read arrived after the JIT point
    if (!ok) {
        if (E.nhomes) { fprintf(stderr, "[kvstream] fill of layer %d failed in home mode — no fallback copy exists\n", layer); abort(); }
        if (!E.broken) fprintf(stderr, "[kvstream] fill of layer %d failed — the cache keeps its own copy, continuing\n", layer); E.broken = true;
    }
    if (ready) { CL_CHECK(clEnqueueBarrierWithWaitList(backend_ctx->queue, 1, &ready, NULL)); clReleaseEvent(ready); }
    if (g_cl_stream.submitprof) g_cl_tl.mark(backend_ctx->queue, "gk1", layer);
    g_cl_tl.add("klay", layer, _tl0, ggml_time_us());
}

// node hook: kq / kqv mul_mat whose src0 is a view of the target's cache_k_l<N> / cache_v_l<N>
static void ggml_cl_kv_ensure_node(ggml_backend_opencl_context * backend_ctx, const ggml_tensor * node) {
    ggml_cl_kvstream & E = g_cl_kv;
    if (!E.inited && !ggml_cl_kv_init(backend_ctx)) return;
    if (!E.enabled) return;
    // unified home: the tail copy (CPY into a view of kvpre_{k,v}_l<N>) is the layer's first use of its home
    if (E.nhomes && E.tail && node->op == GGML_OP_CPY && node->src[1]) {
        const ggml_tensor * d = node->src[1];
        while (d->view_src) d = d->view_src;
        if (strncmp(d->name, "kvpre_k_l", 9) == 0 || strncmp(d->name, "kvpre_v_l", 9) == 0) {
            const int layer = atoi(d->name + 9);
            if (layer < 0 || layer >= (int) E.n_layers || !E.used[layer] || layer == E.last_layer) return;
            if (!E.active) { E.active = true; fprintf(stderr, "[kvstream] active from this graph (unified home, tail copy)\n"); }
            ggml_cl_kv_ensure_layer(backend_ctx, layer);
        }
        return;
    }
    if (node->op != GGML_OP_MUL_MAT || !node->src[0]) return;
    const ggml_tensor * root = node->src[0];
    while (root->view_src) root = root->view_src;
    int layer = -1; char kind = 0;
    if (strncmp(root->name, "cache_k_l", 9) == 0) { kind = 'k'; layer = atoi(root->name + 9); }
    else if (strncmp(root->name, "cache_v_l", 9) == 0) { kind = 'v'; layer = atoi(root->name + 9); }
    else if (E.nhomes && strncmp(root->name, "kvpre_k_l", 9) == 0) {   // home mode: the prefix kq — this is the layer's wait point
        layer = atoi(root->name + 9);
        if (layer < 0 || layer >= (int) E.n_layers || !E.used[layer] || (E.tail && layer == E.last_layer)) return;   // unified: already ensured at its tail copy
        if (!E.active) { E.active = true; fprintf(stderr, "[kvstream] active from this graph (prefix kq with %lld query rows)\n", (long long) node->src[1]->ne[1]); }
        ggml_cl_kv_ensure_layer(backend_ctx, layer);
        return;
    }
    else return;
    if (layer < 0 || layer >= (int) E.n_layers || !root->extra) return;
    auto it = E.is_target.find(root);
    if (it == E.is_target.end()) {
        // Which model owns this cache? The draft (DFlash) has cache tensors of the same names and shapes. The target's
        // graphs run first (its prefill precedes any draft graph) and its cache may span several buffers (1152 MiB is
        // split by the max allocation size), so: every buffer holding a matching tensor is the target's until a
        // cache_k_l0 shows up in a buffer we have not seen — that is the draft, and the set is frozen from then on.
        ggml_tensor_extra_cl * ex = (ggml_tensor_extra_cl *) root->extra;
        // home mode: the target runs at a small n_ctx (tail only), so only the row width identifies its cache
        const bool shape_ok = root->ne[0] == (int64_t) E.n_embd && (E.nhomes || root->ne[1] == (int64_t) E.kv_size);
        bool tgt = false;
        if (shape_ok) {
            if (E.target_bufs.count(ex->data_device)) tgt = true;
            else if (!E.frozen) {
                if (kind == 'k' && layer == 0 && !E.target_bufs.empty()) { E.frozen = true; }   // second model's layer 0
                else { E.target_bufs.insert(ex->data_device); tgt = true; }
            }
        }
        it = E.is_target.emplace(root, tgt).first;
    }
    if (!it->second) return;
    if (E.nhomes) return;   // home mode: the cache tensors are only tracked for the shutdown hook; the prefix lives in the homes
    if (kind == 'k') E.L[layer].k = (ggml_tensor *) root; else E.L[layer].v = (ggml_tensor *) root;
    if (kind != 'k') return;
    if (!E.active) {
        if (!node->src[1] || node->src[1]->ne[1] > 64) return;   // prefill chunk: the prefix is still being written
        E.active = true;
        int nreg = 0; for (auto & l : E.L) nreg += (l.k && l.v);
        fprintf(stderr, "[kvstream] active from this graph (kq with %lld query rows), %d / %u layers registered\n", (long long) node->src[1]->ne[1], nreg, E.n_layers);
    }
    if (!E.L[layer].v) { fprintf(stderr, "[kvstream] layer %d: V cache tensor not seen yet — skipped this round\n", layer); return; }
    if (E.used[layer] == 0) return;   // this layer keeps its KV resident (file has no region for it)
    ggml_cl_kv_ensure_layer(backend_ctx, layer);
}

// one decode launch: lanes [lane0, lane1) of part (0 = K, 1 = V) of layer `layer`, whose compressed region starts at byte
// `region_base` of `in`; output element offset `out_elem_off` of `out` (row_len / row_stride as the kernel takes them).
static void ggml_cl_kv_launch_band(int layer, int part, cl_mem in, size_t region_base, cl_mem out, cl_ulong out_elem_off,
                                   cl_uint row_len, cl_uint row_stride, cl_uint lane0, cl_uint lane1, cl_event * deps, cl_uint ndeps, cl_event * kev) {
    ggml_cl_kvstream & E = g_cl_kv;
    const cl_uint tab_off = (cl_uint) (region_base + (part == 0 ? E.o_tabk[layer] : E.o_tabv[layer]));
    const cl_uint off_off = (cl_uint) (region_base + (part == 0 ? E.o_offk[layer] : E.o_offv[layer]));
    const cl_uint words_off = (cl_uint) (region_base + (part == 0 ? E.o_wk[layer] : E.o_wv[layer]));
    const cl_uint per = E.per[layer], lanes = E.lanes[layer];
    const cl_uint n_valid = E.PL[layer] * E.n_embd;
    cl_kernel k = E.kern;
    CL_CHECK(clSetKernelArg(k, 0, sizeof(cl_mem), &in)); CL_CHECK(clSetKernelArg(k, 1, sizeof(cl_uint), &tab_off));
    CL_CHECK(clSetKernelArg(k, 2, sizeof(cl_uint), &off_off)); CL_CHECK(clSetKernelArg(k, 3, sizeof(cl_uint), &words_off));
    CL_CHECK(clSetKernelArg(k, 4, sizeof(cl_mem), &out)); CL_CHECK(clSetKernelArg(k, 5, sizeof(cl_ulong), &out_elem_off));
    CL_CHECK(clSetKernelArg(k, 6, sizeof(cl_uint), &per)); CL_CHECK(clSetKernelArg(k, 7, sizeof(cl_uint), &lanes));
    CL_CHECK(clSetKernelArg(k, 8, sizeof(cl_uint), &row_len)); CL_CHECK(clSetKernelArg(k, 9, sizeof(cl_uint), &row_stride)); CL_CHECK(clSetKernelArg(k, 10, sizeof(cl_uint), &n_valid));
    CL_CHECK(clSetKernelArg(k, 11, sizeof(cl_uint), &lane0));
    const size_t g = ((size_t) (lane1 - lane0) + E.lws - 1) / E.lws * E.lws;
    CL_CHECK(clEnqueueNDRangeKernel(E.q, k, 1, NULL, &g, &E.lws, ndeps, ndeps ? deps : NULL, kev));
}

// measurement path: whole part from staging slot `slot` into the cache tensor's prefix
static void ggml_cl_kv_launch(int layer, int slot, int part, cl_event * deps, cl_uint ndeps) {
    ggml_cl_kvstream & E = g_cl_kv;
    const ggml_tensor * t = part == 0 ? E.L[layer].k : E.L[layer].v;
    ggml_tensor_extra_cl * ex = (ggml_tensor_extra_cl *) t->extra;
    const cl_uint n_valid = E.PL[layer] * E.n_embd;
    const cl_uint row_len = part == 0 ? n_valid : E.PL[layer], row_stride = part == 0 ? 0 : E.kv_size;
    cl_event * kev = g_cl_tl.enabled ? &E.slots[slot].kev[part] : NULL;   // timeline: the kernel's own START/END
    ggml_cl_kv_launch_band(layer, part, E.slots[slot].buf, 0, ex->data_device, ex->offset / 2, row_len, row_stride, 0, E.lanes[layer], deps, ndeps, kev);
}

// home mode: pread region `layer` to byte region_at of home `h` (metadata tail first, then the blob in pieces) and decode
// each band as soon as its input is complete, in order on the in-order KV queue, into the front of the same home.
// Returns the completion marker (one reference for the caller), or nullptr on a read failure.
// bundle mode: one pread of layers [l0, l1) (k x stride bytes, contiguous in the file) to byte b_region_at of home h, then the
// bands of each layer in order into the front of the home (layer l's K at out_offs[l - l0], V^T after it).
static cl_event ggml_cl_kv_fill_bundle(int l0, int l1, int h, std::vector<size_t> & out_offs) {
    ggml_cl_kvstream & E = g_cl_kv;
    ggml_cl_kvstream::home_t & H = E.homes[h];
    const size_t base = E.b_region_at[l0 / E.bundle];
    char * host = (char *) H.host + base;
    const off_t foff = (off_t) (E.off0 + (uint64_t) l0 * E.stride);
    const size_t len = (size_t) (l1 - l0) * E.stride;
    const int64_t r0 = ggml_time_us();
    struct kv_rd_scope { kv_rd_scope() { g_cl_kv_reading++; } ~kv_rd_scope() { g_cl_kv_reading--; g_cl_kv_rd_cv.notify_all(); } } kv_rd_guard;
    ggml_cl_arb_acquire(l0, true);
    size_t got = 0;
    while (got < len) { ssize_t r = pread(E.fd, host + got, len - got, foff + (off_t) got); if (r <= 0) { ggml_cl_arb_release(); return nullptr; } got += (size_t) r; }
    ggml_cl_arb_release();
    E.read_us += ggml_time_us() - r0;
    g_cl_tl.add("kread", l0, r0, ggml_time_us());
    size_t out = 0;
    for (int l = l0; l < l1; l++) {
        const size_t region_base = base + (size_t) (l - l0) * E.stride;
        out_offs[l - l0] = out;
        const cl_uint lanes = E.lanes[l], n_valid = E.PL[l] * E.n_embd, step = 64 * E.bpb;
        for (int part = 0; part < 2; part++) {
            const cl_ulong out_elem_off = (cl_ulong) out / 2 + (part == 0 ? 0 : (cl_ulong) E.cap(l) * E.n_embd);
            const cl_uint row_len = part == 0 || !E.tail ? n_valid : E.PL[l], row_stride = part == 0 || !E.tail ? 0 : E.cap(l);
            for (cl_uint a = 0; a < lanes; a += step) {
                const cl_uint b = a + step < lanes ? a + step : lanes;
                ggml_cl_kv_launch_band(l, part, H.buf, region_base, H.buf, out_elem_off, row_len, row_stride, a, b, NULL, 0, nullptr);
            }
        }
        out += (size_t) E.cap(l) * E.n_embd * 4;
    }
    cl_event ready; CL_CHECK(clEnqueueMarkerWithWaitList(E.q, 0, NULL, &ready));
    clFlush(E.q);
    if (E.verify_left > 0 && E.dump.fd >= 0 && E.dump.n_embd == E.n_embd) {   // compare each decoded layer with the dump
        clWaitForEvents(1, &ready);
        for (int l = l0; l < l1 && E.verify_left > 0; l++) {
            E.verify_left--;
            const uint32_t P = E.PL[l]; const size_t nk = (size_t) P * E.n_embd;
            std::vector<uint16_t> got_k(nk), ref(nk);
            CL_CHECK(clEnqueueReadBuffer(E.q, H.buf, CL_TRUE, out_offs[l - l0], nk * 2, got_k.data(), 0, NULL, NULL));
            pread(E.dump.fd, ref.data(), nk * 2, (off_t) E.dump.k_off[l]);
            size_t badk = 0; for (size_t i = 0; i < nk; i++) badk += got_k[i] != ref[i];
            std::vector<uint16_t> gv(P), rv(P); size_t badv = 0;
            for (int c : { 0, 1, 511, (int) E.n_embd - 1 }) {
                CL_CHECK(clEnqueueReadBuffer(E.q, H.buf, CL_TRUE, out_offs[l - l0] + (size_t) E.cap(l) * E.n_embd * 2 + (size_t) c * (E.tail ? E.cap(l) : P) * 2, (size_t) P * 2, gv.data(), 0, NULL, NULL));
                pread(E.dump.fd, rv.data(), (size_t) P * 2, (off_t) (E.dump.v_off[l] + (uint64_t) c * E.dump.cells * 2));
                for (uint32_t t = 0; t < P; t++) badv += gv[t] != rv[t];
            }
            fprintf(stderr, "[kvstream] verify bundle home %d layer %d: K %zu / %zu mismatches, V rows 0/1/511/last %zu / %zu mismatches\n", h, l, badk, nk, badv, (size_t) 4 * P);
        }
    }
    return ready;
}

// raw mode: one pread per layer straight into the layer's home area (layer j of the bundle at j x 4*n*(P+T)); no decode.
static cl_event ggml_cl_kv_fill_raw(int l0, int l1, int h, std::vector<size_t> & out_offs) {
    ggml_cl_kvstream & E = g_cl_kv;
    ggml_cl_kvstream::home_t & H = E.homes[h];
    const int64_t r0 = ggml_time_us();
    struct kv_rd_scope { kv_rd_scope() { g_cl_kv_reading++; } ~kv_rd_scope() { g_cl_kv_reading--; g_cl_kv_rd_cv.notify_all(); } } kv_rd_guard;
    size_t out = 0;
    for (int l = l0; l < l1; l++) {
        out_offs[l - l0] = out;
        const size_t len = ((size_t) E.used[l] + 4095) / 4096 * 4096;
        const off_t foff = (off_t) (E.off0 + (uint64_t) l * E.stride);
        char * dst = (char *) H.host + out;
        ggml_cl_arb_acquire(l, true);
        size_t got = 0;
        while (got < len) { ssize_t r = pread(E.fd, dst + got, len - got, foff + (off_t) got); if (r <= 0) { ggml_cl_arb_release(); return nullptr; } got += (size_t) r; }
        ggml_cl_arb_release();
        out += (size_t) 4 * E.cap(l) * E.n_embd;
    }
    E.read_us += ggml_time_us() - r0;
    g_cl_tl.add("kread", l0, r0, ggml_time_us());
    cl_event ready; CL_CHECK(clEnqueueMarkerWithWaitList(E.q, 0, NULL, &ready));
    clFlush(E.q);
    return ready;
}

// staging mode: decode bundle [l0, l1) from staging buffer s into home h; the first band waits (on the GPU) for the previous
// occupant's last-use marker `prev`. Layer j of the bundle has its compressed region at j * stride in the staging buffer and
// its decoded area (K then V^T, unified layout) at out_offs[j] in the home.
static cl_event ggml_cl_kv_decode_stage(int l0, int l1, int s, int h, cl_event prev, std::vector<size_t> & out_offs) {
    ggml_cl_kvstream & E = g_cl_kv;
    ggml_cl_kvstream::home_t & H = E.homes[h];
    ggml_cl_kvstream::stage_t & S = E.stage[s];
    size_t out = 0; bool first = true;
    for (int l = l0; l < l1; l++) {
        out_offs[l - l0] = out;
        const size_t region_base = (size_t) (l - l0) * E.stride;
        const cl_uint lanes = E.lanes[l], n_valid = E.PL[l] * E.n_embd, step = 64 * E.bpb;
        for (int part = 0; part < 2; part++) {
            const cl_ulong out_elem_off = (cl_ulong) out / 2 + (part == 0 ? 0 : (cl_ulong) E.cap(l) * E.n_embd);
            const cl_uint row_len = part == 0 || !E.tail ? n_valid : E.PL[l], row_stride = part == 0 || !E.tail ? 0 : E.cap(l);
            for (cl_uint a = 0; a < lanes; a += step) {
                const cl_uint b = a + step < lanes ? a + step : lanes;
                cl_event dep = prev;
                ggml_cl_kv_launch_band(l, part, S.buf, region_base, H.buf, out_elem_off, row_len, row_stride, a, b,
                                       first && prev ? &dep : NULL, first && prev ? 1 : 0, nullptr);
                first = false;
            }
        }
        out += (size_t) 4 * E.cap(l) * E.n_embd;
    }
    cl_event ready; CL_CHECK(clEnqueueMarkerWithWaitList(E.q, 0, NULL, &ready));
    clFlush(E.q);
    clRetainEvent(ready);
    { std::lock_guard<std::mutex> lk(E.mtx); if (S.busy) clReleaseEvent(S.busy); S.busy = ready; S.pending = false; }   // staging reusable after the decode
    E.cv.notify_all();
    return ready;
}

// staging mode, dispatcher thread: in read order, give each staged bundle a free home and enqueue its decode.
static void ggml_cl_kv_dispatcher() {
    ggml_cl_kvstream & E = g_cl_kv;
    int rr = 0;
    for (;;) {
        ggml_cl_kvstream::staged_t st; int h = -1; cl_event prev = nullptr;
        {
            std::unique_lock<std::mutex> lk(E.mtx);
            E.cv.wait(lk, [&]{ return E.quit || !E.staged.empty(); });
            if (E.quit) return;
            st = E.staged.front(); E.staged.pop_front(); E.disp_active = st.l0 + 1;
            E.cv.wait(lk, [&]{
                if (E.quit) return true;
                for (int i = 0; i < E.nhomes; i++) { const int c = (rr + i) % E.nhomes; const ggml_cl_kvstream::home_t & C = E.homes[c];
                    if (C.layer < 0 || (C.n_pending == 0 && C.last_use != nullptr)) { h = c; return true; } }
                return false; });
            if (E.quit) { E.disp_active = 0; E.cv.notify_all(); return; }
            rr = h + 1;
            ggml_cl_kvstream::home_t & H0 = E.homes[h];
            prev = H0.last_use; H0.last_use = nullptr; H0.layer = st.l0; H0.n_pending = st.l1 - st.l0;
        }
        std::vector<size_t> out_offs(st.l1 - st.l0, 0);
        cl_event ready = st.ok ? ggml_cl_kv_decode_stage(st.l0, st.l1, st.s, h, prev, out_offs) : nullptr;
        if (!st.ok) { std::lock_guard<std::mutex> lk(E.mtx); E.stage[st.s].pending = false; }
        if (prev) clReleaseEvent(prev);
        {
            std::lock_guard<std::mutex> lk(E.mtx);
            for (int l = st.l0; l < st.l1; l++) {
                if (l > st.l0 && ready) clRetainEvent(ready);
                E.done.push_back({ l, ready, ready != nullptr, -1, true, h, out_offs[l - st.l0] });
            }
            E.disp_active = 0;
        }
        E.cv.notify_all();
    }
}

static cl_event ggml_cl_kv_fill_home(int layer, int h) {
    ggml_cl_kvstream & E = g_cl_kv;
    ggml_cl_kvstream::home_t & H = E.homes[h];
    char * host = (char *) H.host + E.region_at[layer];
    const off_t foff = (off_t) (E.off0 + (uint64_t) layer * E.stride);
    const size_t used4 = ((size_t) E.used[layer] + 4095) / 4096 * 4096;
    const size_t meta_lo = (size_t) E.o_offk[layer] / 4096 * 4096;   // first 4K page of the metadata (off tables + decode tables)
    auto rd = [&](size_t at, size_t len) -> bool {   // one arbiter grant per pread (deadline = this layer)
        size_t got = 0;
        ggml_cl_arb_acquire(layer, true);
        while (got < len) { ssize_t r = pread(E.fd, host + at + got, len - got, foff + (off_t) (at + got)); if (r <= 0) { ggml_cl_arb_release(); return false; } got += (size_t) r; }
        ggml_cl_arb_release();
        return true;
    };
    const int64_t r0 = ggml_time_us();
    struct kv_rd_scope { kv_rd_scope() { g_cl_kv_reading++; } ~kv_rd_scope() { g_cl_kv_reading--; g_cl_kv_rd_cv.notify_all(); } } kv_rd_guard;   // weight readers yield while this is alive
    if (!rd(meta_lo, used4 - meta_lo)) return nullptr;
    size_t got = 0;
    if (E.readers > 1 && meta_lo > 0) {   // whole blob at once, n threads on n equal 4K-aligned parts
        const size_t part = ((meta_lo / E.readers) + 4095) / 4096 * 4096;
        std::vector<std::thread> th; std::vector<char> okv(E.readers, 1);
        for (int i = 0; i < E.readers; i++) {
            const size_t a = std::min(meta_lo, (size_t) i * part), b = std::min(meta_lo, a + part);
            if (b <= a) continue;
            th.emplace_back([&, i, a, b]{ okv[i] = rd(a, b - a) ? 1 : 0; });
        }
        for (auto & t : th) t.join();
        for (int i = 0; i < E.readers; i++) if (!okv[i]) return nullptr;
        got = meta_lo;
    }
    const uint32_t * offk = (const uint32_t *) (host + E.o_offk[layer]), * offv = (const uint32_t *) (host + E.o_offv[layer]);
    const cl_uint lanes = E.lanes[layer], n_valid = E.PL[layer] * E.n_embd, step = 64 * E.bpb;
    const size_t region_base = (size_t) E.region_at[layer];
    const size_t piece = E.piece;
    int nb = 0; cl_event * kev_first = g_cl_tl.enabled ? &H.kev[0] : nullptr, * kev_last = g_cl_tl.enabled ? &H.kev[1] : nullptr;
    // bands in order: K lanes [0, lanes) then V lanes; a band may start once the blob holds its last lane's words
    for (int part = 0; part < 2; part++) {
        const uint32_t * off = part == 0 ? offk : offv;
        const uint32_t words = part == 0 ? E.k_words[layer] : E.v_words[layer];
        const size_t wbase = part == 0 ? E.o_wk[layer] : E.o_wv[layer];
        const cl_ulong out_elem_off = part == 0 ? 0 : (cl_ulong) E.cap(layer) * E.n_embd;
        const cl_uint row_len = part == 0 || !E.tail ? n_valid : E.PL[layer], row_stride = part == 0 || !E.tail ? 0 : E.cap(layer);
        for (cl_uint l0 = 0; l0 < lanes; l0 += step) {
            const cl_uint l1 = l0 + step < lanes ? l0 + step : lanes;
            const size_t in_end = wbase + 2 * (size_t) (l1 < lanes ? off[l1] : words);
            const size_t need = std::min(in_end, meta_lo);   // bytes at or past meta_lo are already in
            while (got < need) { const size_t n = std::min(piece, meta_lo - got); if (!rd(got, n)) return nullptr; got += n; }
            const bool last = part == 1 && l1 == lanes;
            ggml_cl_kv_launch_band(layer, part, H.buf, region_base, H.buf, out_elem_off, row_len, row_stride, l0, l1, NULL, 0, nb == 0 ? kev_first : (last ? kev_last : nullptr));
            nb++;
        }
    }
    E.read_us += ggml_time_us() - r0;
    g_cl_tl.add("kread", layer, r0, ggml_time_us());
    cl_event ready; CL_CHECK(clEnqueueMarkerWithWaitList(E.q, 0, NULL, &ready));
    clFlush(E.q);
    if (E.verify_left > 0 && E.dump.fd >= 0 && E.dump.n_embd == E.n_embd) {   // compare the decoded home with the dump
        E.verify_left--;
        clWaitForEvents(1, &ready);
        const uint32_t P = E.PL[layer]; const size_t nk = (size_t) P * E.n_embd;
        std::vector<uint16_t> got(nk), ref(nk);
        CL_CHECK(clEnqueueReadBuffer(E.q, H.buf, CL_TRUE, 0, nk * 2, got.data(), 0, NULL, NULL));
        pread(E.dump.fd, ref.data(), nk * 2, (off_t) E.dump.k_off[layer]);
        size_t badk = 0, firstk = (size_t) -1; for (size_t i = 0; i < nk; i++) if (got[i] != ref[i]) { badk++; if (firstk == (size_t) -1) firstk = i; }
        const int rows[4] = { 0, 1, 511, (int) E.n_embd - 1 }; size_t badv = 0; int badrow = -1;
        std::vector<uint16_t> gv(P), rv(P);
        for (int c : rows) {
            CL_CHECK(clEnqueueReadBuffer(E.q, H.buf, CL_TRUE, (size_t) E.cap(layer) * E.n_embd * 2 + (size_t) c * (E.tail ? E.cap(layer) : P) * 2, (size_t) P * 2, gv.data(), 0, NULL, NULL));
            pread(E.dump.fd, rv.data(), (size_t) P * 2, (off_t) (E.dump.v_off[layer] + (uint64_t) c * E.dump.cells * 2));
            size_t b = 0; for (uint32_t t = 0; t < P; t++) b += gv[t] != rv[t];
            if (b && badrow < 0) badrow = c; badv += b;
        }
        fprintf(stderr, "[kvstream] verify home %d layer %d: K %zu / %zu mismatches (first at %zu = token %zu), V rows 0/1/511/last %zu / %zu mismatches (first bad row %d)\n",
                h, layer, badk, nk, firstk == (size_t) -1 ? 0 : firstk, firstk == (size_t) -1 ? 0 : firstk / E.n_embd, badv, (size_t) 4 * P, badrow);
    }
    return ready;
}

// decode layer `layer` from staging slot `slot` on the KV queue: K then V, after the layer's last-use marker of the
// previous round (the prefix must not be overwritten while attention may still read it) and `extra_dep` (JIT marker,
// may be null; one reference is consumed). Returns the completion marker (one reference for the caller); the slot is
// marked busy with another reference.
static cl_event ggml_cl_kv_decode_now(int layer, int slot, cl_event extra_dep) {
    ggml_cl_kvstream & E = g_cl_kv;
    ggml_cl_kvstream::slot & S = E.slots[slot];
    cl_event deps[2]; cl_uint nd = 0;
    { std::lock_guard<std::mutex> lk(E.mtx); if (E.L[layer].last_use) { deps[nd++] = E.L[layer].last_use; E.L[layer].last_use = nullptr; } }
    if (extra_dep) deps[nd++] = extra_dep;
    ggml_cl_kv_launch(layer, slot, 0, deps, nd);
    ggml_cl_kv_launch(layer, slot, 1, NULL, 0);
    for (cl_uint i = 0; i < nd; i++) clReleaseEvent(deps[i]);
    cl_event ready; CL_CHECK(clEnqueueMarkerWithWaitList(E.q, 0, NULL, &ready));
    clFlush(E.q);
    clRetainEvent(ready);
    { std::lock_guard<std::mutex> lk(E.mtx); S.busy = ready; S.layer = layer; S.pending = false; if (extra_dep) E.n_jit++; }
    E.cv.notify_all();
    return ready;
}

static void ggml_cl_kv_verify(int layer, const std::vector<uint16_t> & before) {
    ggml_cl_kvstream & E = g_cl_kv;
    const uint32_t P = E.PL[layer];
    const size_t nk = (size_t) P * E.n_embd;
    std::vector<uint16_t> after(nk);
    ggml_tensor_extra_cl * exk = (ggml_tensor_extra_cl *) E.L[layer].k->extra;
    CL_CHECK(clEnqueueReadBuffer(E.q, exk->data_device, CL_TRUE, exk->offset, nk * 2, after.data(), 0, NULL, NULL));
    size_t bad = 0; for (size_t i = 0; i < nk; i++) bad += after[i] != before[i];
    size_t badv = 0; const int rows = 8;
    ggml_tensor_extra_cl * exv = (ggml_tensor_extra_cl *) E.L[layer].v->extra;
    std::vector<uint16_t> va(P), vb(P);
    for (int c = 0; c < rows; c++) {
        CL_CHECK(clEnqueueReadBuffer(E.q, exv->data_device, CL_TRUE, exv->offset + (size_t) c * E.kv_size * 2, (size_t) P * 2, va.data(), 0, NULL, NULL));
        for (uint32_t t = 0; t < P; t++) badv += va[t] != before[nk + (size_t) c * P + t];
    }
    fprintf(stderr, "[kvstream] verify layer %d: K %zu / %zu mismatches, V (first %d rows) %zu / %zu mismatches\n", layer, bad, nk, rows, badv, (size_t) rows * P);
}

static void ggml_cl_kv_worker() {
    ggml_cl_kvstream & E = g_cl_kv;
    int rr = 0;
    for (;;) {
        int layer; bool immediate;
        {
            std::unique_lock<std::mutex> lk(E.mtx);
            E.cv.wait(lk, [&]{ return E.quit || !E.queue.empty(); });
            if (E.quit) return;
            layer = E.queue.front().first; immediate = E.queue.front().second; E.queue.pop_front(); E.active_layer = layer;
        }
        if (E.nhomes) {   // home mode: wait for a free home, then read + decode in place into it
            const int l0 = E.bundle > 1 ? layer / E.bundle * E.bundle : layer;                       // bundle start
            const int l1 = E.bundle > 1 ? std::min((int) E.n_layers, l0 + E.bundle) : layer + 1;
            {   // a bundle already read (or being read) covers this layer -> nothing to do
                std::lock_guard<std::mutex> lk(E.mtx);
                bool covered = false;
                for (auto & d : E.done) if (d.layer >= l0 && d.layer < l1) covered = true;
                for (auto & st : E.staged) if (st.l0 == l0) covered = true;
                if (E.disp_active == l0 + 1) covered = true;
                if (covered) { E.active_layer = -1; E.cv.notify_all(); continue; }
            }
            if (E.nstage) {   // staging mode: read into a staging buffer now, the dispatcher decodes it when a home frees
                static int rs = 0;
                const int s = rs++ % E.nstage;
                ggml_cl_kvstream::stage_t & S = E.stage[s];
                cl_event b = nullptr;
                {   // its previous bundle must have been handed to the decoder (pending) and decoded (busy) before we overwrite it
                    std::unique_lock<std::mutex> lk(E.mtx);
                    E.cv.wait(lk, [&]{ return E.quit || !S.pending; });
                    if (E.quit) { E.active_layer = -1; E.cv.notify_all(); return; }
                    b = S.busy; S.busy = nullptr;
                }
                if (b) { clWaitForEvents(1, &b); clReleaseEvent(b); }
                const int64_t r0 = ggml_time_us();
                bool ok = true;
                {
                    struct kv_rd_scope { kv_rd_scope() { g_cl_kv_reading++; } ~kv_rd_scope() { g_cl_kv_reading--; g_cl_kv_rd_cv.notify_all(); } } kv_rd_guard;
                    const size_t len = (size_t) (l1 - l0) * E.stride;
                    const off_t foff = (off_t) (E.off0 + (uint64_t) l0 * E.stride);
                    size_t got = 0;
                    ggml_cl_arb_acquire(l0, true);
                    while (got < len) { ssize_t r = pread(E.fd, (char *) S.host + got, len - got, foff + (off_t) got); if (r <= 0) { ok = false; break; } got += (size_t) r; }
                    ggml_cl_arb_release();
                }
                E.read_us += ggml_time_us() - r0;
                g_cl_tl.add("kread", l0, r0, ggml_time_us());
                if (ok) E.n_fills += l1 - l0;
                {
                    std::lock_guard<std::mutex> lk(E.mtx);
                    E.staged.push_back({ l0, l1, s, ok }); S.pending = true; E.active_layer = -1;
                    if (!E.disp_started) { E.disp_started = true; std::thread(ggml_cl_kv_dispatcher).detach(); }
                }
                E.cv.notify_all();
                continue;
            }
            int h = -1;
            cl_event prev = nullptr; int prevl = -1;
            {   // any free home (empty, or its whole bundle marked), starting after the last one used
                std::unique_lock<std::mutex> lk(E.mtx);
                E.cv.wait(lk, [&]{
                    if (E.quit) return true;
                    for (int i = 0; i < E.nhomes; i++) { const int c = (rr + i) % E.nhomes; const ggml_cl_kvstream::home_t & C = E.homes[c];
                        if (C.layer < 0 || (C.n_pending == 0 && C.last_use != nullptr)) { h = c; return true; } }
                    return false; });
                if (E.quit) { E.active_layer = -1; E.cv.notify_all(); return; }
                rr = h + 1;
                ggml_cl_kvstream::home_t & H0 = E.homes[h];
                prev = H0.last_use; H0.last_use = nullptr; prevl = H0.layer; H0.layer = l0; H0.n_pending = l1 - l0;
            }
            ggml_cl_kvstream::home_t & H = E.homes[h];
            if (prev) { clWaitForEvents(1, &prev); clReleaseEvent(prev); }   // the previous occupant's attention has finished reading this home
            for (int i = 0; i < 2; i++) if (H.kev[i]) { g_cl_tl.add_gpu(i == 0 ? "kdecK" : "kdecV", prevl, H.kev[i]); clReleaseEvent(H.kev[i]); H.kev[i] = nullptr; }
            std::vector<size_t> out_offs(l1 - l0, 0);
            cl_event ready = E.raw ? ggml_cl_kv_fill_raw(l0, l1, h, out_offs)
                           : E.bundle > 1 ? ggml_cl_kv_fill_bundle(l0, l1, h, out_offs) : ggml_cl_kv_fill_home(layer, h);
            if (ready) E.n_fills += l1 - l0;
            {
                std::lock_guard<std::mutex> lk(E.mtx);
                for (int l = l0; l < l1; l++) {
                    if (l > l0 && ready) clRetainEvent(ready);   // one reference per done entry
                    E.done.push_back({ l, ready, ready != nullptr, -1, true, h, out_offs[l - l0] });
                }
                E.active_layer = -1;
            }
            E.cv.notify_all();
            continue;
        }
        const int slot = rr++ % E.nslots;
        ggml_cl_kvstream::slot & S = E.slots[slot];
        if (!E.L[layer].k || !E.L[layer].v) {   // tensors unknown (should not happen after registration) — report, no fill
            std::lock_guard<std::mutex> lk(E.mtx);
            E.done.push_back({ layer, nullptr, false, slot, true, -1 }); E.active_layer = -1; E.cv.notify_all(); continue;
        }
        { std::unique_lock<std::mutex> lk(E.mtx); E.cv.wait(lk, [&]{ return !S.pending; }); }   // JIT: undecoded data still in this slot
        cl_event busy = nullptr;
        { std::lock_guard<std::mutex> lk(E.mtx); busy = S.busy; S.busy = nullptr; }
        if (busy) {   // previous decode of this staging buffer
            clWaitForEvents(1, &busy); clReleaseEvent(busy);
            for (int i = 0; i < 2; i++) if (S.kev[i]) { g_cl_tl.add_gpu(i == 0 ? "kdecK" : "kdecV", S.layer, S.kev[i]); clReleaseEvent(S.kev[i]); S.kev[i] = nullptr; }
        }
        // reference copy for verify (before the decode overwrites the prefix): what the prefill left in the cache
        std::vector<uint16_t> before;
        const bool verify = E.verify_left > 0;
        if (verify) {
            E.verify_left--;
            cl_event lu = nullptr; { std::lock_guard<std::mutex> lk(E.mtx); lu = E.L[layer].last_use; }
            if (lu) { clWaitForEvents(1, &lu); }
            const uint32_t P = E.PL[layer]; const size_t nk = (size_t) P * E.n_embd; before.resize(nk + (size_t) 8 * P);
            ggml_tensor_extra_cl * exk = (ggml_tensor_extra_cl *) E.L[layer].k->extra;
            CL_CHECK(clEnqueueReadBuffer(E.q, exk->data_device, CL_TRUE, exk->offset, nk * 2, before.data(), 0, NULL, NULL));
            ggml_tensor_extra_cl * exv = (ggml_tensor_extra_cl *) E.L[layer].v->extra;
            for (int c = 0; c < 8; c++) CL_CHECK(clEnqueueReadBuffer(E.q, exv->data_device, CL_TRUE, exv->offset + (size_t) c * E.kv_size * 2, (size_t) P * 2, before.data() + nk + (size_t) c * P, 0, NULL, NULL));
        }
        const int64_t r0 = ggml_time_us();
        const size_t len = ((size_t) E.used[layer] + 4095) / 4096 * 4096;
        size_t got = 0; bool ok = true;
        while (got < len) {
            ssize_t r = pread(E.fd, (char *) S.host + got, len - got, (off_t)(E.off0 + (uint64_t) layer * E.stride + got));
            if (r <= 0) { ok = false; break; }
            got += (size_t) r;
        }
        E.read_us += ggml_time_us() - r0;
        g_cl_tl.add("kread", layer, r0, ggml_time_us());
        cl_event ready = nullptr; bool decoded = true;
        if (E.quit) { std::lock_guard<std::mutex> lk(E.mtx); E.active_layer = -1; E.cv.notify_all(); return; }   // shutting down: no decode into freed buffers
        if (ok) {
            E.n_fills++;
            if (E.jit && !immediate && !verify) {
                decoded = false;   // leave the compressed data in the slot; the main thread decodes it at the JIT point
                std::lock_guard<std::mutex> lk(E.mtx); S.pending = true; S.layer = layer;
            } else {
                ready = ggml_cl_kv_decode_now(layer, slot, nullptr);
                if (verify) { clWaitForEvents(1, &ready); ggml_cl_kv_verify(layer, before); }
            }
        }
        {
            std::lock_guard<std::mutex> lk(E.mtx);
            E.done.push_back({ layer, ready, ok, slot, decoded, -1 }); E.active_layer = -1;
        }
        E.cv.notify_all();
    }
}
