// ufsk2: two-sided storage probe for the S25 k=2 UFS stall. No LLM, no GPU, no app.
//
//   ufsk2 stream ...   LLM-side reader: k threads take 1 MiB pieces of one layer span from a shared
//                      counter and pread them with O_DIRECT (same pattern as ggml_cl_rdp_read /
//                      stk_load/io_only.hpp). The ORDER of the pieces inside a layer can be changed
//                      without changing k, the piece size or the bytes read.
//   ufsk2 probe ...    app-side reader: small reads issued one at a time (or b at a time), each timed.
//
// Build: see build.py. Everything is printed to stdout; nothing is written on the device.
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <sched.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifndef O_DIRECT
#define O_DIRECT 040000
#endif

static uint64_t clock_ns(clockid_t id) { timespec t; clock_gettime(id, &t); return t.tv_sec * 1000000000ULL + t.tv_nsec; }
static uint64_t now_ns() { return clock_ns(CLOCK_MONOTONIC); }
static void print_clocks(const char * tag) {
    // boottime is what Perfetto ftrace timestamps use; mono is what every time below uses.
    printf("%s mono_ns=%llu boot_ns=%llu real_ns=%llu\n", tag, (unsigned long long) now_ns(),
           (unsigned long long) clock_ns(CLOCK_BOOTTIME), (unsigned long long) clock_ns(CLOCK_REALTIME));
}
static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static uint64_t rng() { uint64_t x = rng_state; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return rng_state = x; }

// Pin the calling thread to one CPU (UFS 4.0 MCQ maps CPUs to hardware queues). cpu < 0 = leave alone.
static void pin_cpu(const char * tag, int index, int cpu) {
    if (cpu < 0) return;
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu, &set);
    const int rc = sched_setaffinity(0, sizeof(set), &set);
    printf("PIN %s=%d cpu=%d rc=%d\n", tag, index, cpu, rc); fflush(stdout);
}
static std::vector<int> cpu_list(const std::string & s) {
    std::vector<int> v;
    for (size_t i = 0; i < s.size();) { size_t j = s.find(',', i); if (j == std::string::npos) j = s.size(); v.push_back(atoi(s.substr(i, j - i).c_str())); i = j + 1; }
    return v;
}

typedef std::map<std::string, std::string> Args;
static Args parse(int argc, char ** argv, int from) {
    Args a;
    for (int i = from; i + 1 < argc; i += 2) {
        if (strncmp(argv[i], "--", 2) != 0) { fprintf(stderr, "bad option %s\n", argv[i]); exit(2); }
        a[argv[i] + 2] = argv[i + 1];
    }
    if ((argc - from) % 2) { fprintf(stderr, "option %s has no value\n", argv[argc - 1]); exit(2); }
    return a;
}
static std::string str(const Args & a, const char * k, const char * d) { auto it = a.find(k); return it == a.end() ? d : it->second; }
static long long num(const Args & a, const char * k, long long d) { auto it = a.find(k); return it == a.end() ? d : atoll(it->second.c_str()); }
static void check_known(const Args & a, const char * known) {
    for (auto & kv : a) {
        std::string needle = " " + kv.first + " ";
        if (!strstr(known, needle.c_str())) { fprintf(stderr, "unknown option --%s\n", kv.first.c_str()); exit(2); }
    }
}

struct Stats { size_t n = 0; double median = 0, p95 = 0, p99 = 0, max = 0; size_t gt5 = 0, gt20 = 0; };
static Stats stats_us(std::vector<uint32_t> v) {
    Stats s; s.n = v.size(); if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.median = v[v.size() / 2] / 1000.0; s.p95 = v[(size_t) (0.95 * (v.size() - 1))] / 1000.0;
    s.p99 = v[(size_t) (0.99 * (v.size() - 1))] / 1000.0; s.max = v.back() / 1000.0;
    for (uint32_t x : v) { s.gt5 += x > 5000; s.gt20 += x > 20000; }
    return s;
}

// ---- stream ------------------------------------------------------------------------------------
struct Pool {
    std::mutex m; std::condition_variable cv, done; unsigned gen = 0; int active = 0, k = 1; bool quit = false;
    std::atomic<size_t> next{0}; std::atomic<bool> failed{false}; std::atomic<uint64_t> bytes{0};
    int fd = -1; char * buf = nullptr; uint64_t base = 0, piece = 0, span = 0; const uint32_t * order = nullptr; size_t n = 0;
    std::vector<std::thread> threads; std::vector<std::vector<uint32_t>> lat; std::vector<int> cpus; bool split = false;
    void pieces(int me) {
        if (split) {   // every thread reads its own contiguous share of the order table: k separate streams
            for (size_t i = n * (size_t) me / (size_t) k; i < n * (size_t) (me + 1) / (size_t) k; i++) {
                const uint64_t pos = (uint64_t) order[i] * piece;
                const size_t len = (size_t) std::min<uint64_t>(piece, span - pos);
                const uint64_t a = now_ns();
                const ssize_t got = pread(fd, buf + pos, len, (off_t) (base + pos));
                const uint64_t b = now_ns();
                if (got != (ssize_t) len) failed = true;
                bytes += len;
                lat[me].push_back((uint32_t) std::min<uint64_t>((b - a) / 1000, 0xffffffffu));
            }
            return;
        }
        for (;;) {
            const size_t i = next.fetch_add(1);
            if (i >= n) return;
            const uint64_t pos = (uint64_t) order[i] * piece;
            const size_t len = (size_t) std::min<uint64_t>(piece, span - pos);
            const uint64_t a = now_ns();
            const ssize_t got = pread(fd, buf + pos, len, (off_t) (base + pos));
            const uint64_t b = now_ns();
            if (got != (ssize_t) len) failed = true;
            bytes += len;
            lat[me].push_back((uint32_t) std::min<uint64_t>((b - a) / 1000, 0xffffffffu));
        }
    }
    void worker(int me) {
        unsigned seen = 0;
        if (!cpus.empty()) pin_cpu("stream_thread", me, cpus[me % cpus.size()]);
        for (;;) {
            { std::unique_lock<std::mutex> lk(m); cv.wait(lk, [&] { return gen != seen || quit; }); if (quit) return; seen = gen; }
            pieces(me);
            { std::lock_guard<std::mutex> lk(m); if (--active == 0) done.notify_all(); }
        }
    }
    void start(int count) { k = count; lat.resize(k); if (!cpus.empty()) pin_cpu("stream_thread", 0, cpus[0]); for (auto & v : lat) v.reserve(1 << 18); for (int i = 1; i < k; i++) threads.emplace_back([this, i] { worker(i); }); }
    // read n pieces (indices in ord) of the span at file offset b; returns when all k threads are done.
    void read(uint64_t b, const uint32_t * ord, size_t count) {
        { std::lock_guard<std::mutex> lk(m); base = b; order = ord; n = count; next = 0; active = k - 1; ++gen; }
        cv.notify_all();
        pieces(0);
        std::unique_lock<std::mutex> lk(m); done.wait(lk, [&] { return active == 0; });
    }
    void stop() { { std::lock_guard<std::mutex> lk(m); quit = true; } cv.notify_all(); for (auto & t : threads) t.join(); }
};

static void make_order(std::vector<uint32_t> & o, size_t n, const std::string & mode, size_t run) {
    o.resize(n);
    for (size_t i = 0; i < n; i++) o[i] = (uint32_t) i;
    if (mode == "seq") return;
    if (mode == "reverse") { std::reverse(o.begin(), o.end()); return; }
    if (mode == "shuffle") { for (size_t i = n - 1; i > 0; i--) std::swap(o[i], o[rng() % (i + 1)]); return; }
    if (mode == "runs") {   // sequential inside runs of `run` pieces, runs visited in random order
        const size_t groups = (n + run - 1) / run;
        std::vector<uint32_t> g(groups);
        for (size_t i = 0; i < groups; i++) g[i] = (uint32_t) i;
        for (size_t i = groups - 1; i > 0; i--) std::swap(g[i], g[rng() % (i + 1)]);
        size_t w = 0;
        for (uint32_t gi : g) for (size_t p = (size_t) gi * run; p < std::min(n, ((size_t) gi + 1) * run); p++) o[w++] = (uint32_t) p;
        return;
    }
    fprintf(stderr, "unknown --order %s (seq|reverse|shuffle|runs)\n", mode.c_str()); exit(2);
}
static void verify_order(const std::vector<uint32_t> & o, size_t n) {
    std::vector<char> seen(n, 0);
    if (o.size() != n) { fprintf(stderr, "order size mismatch\n"); exit(3); }
    for (uint32_t x : o) { if (x >= n || seen[x]) { fprintf(stderr, "order is not a permutation\n"); exit(3); } seen[x] = 1; }
}

static int stream_main(const Args & a) {
    check_known(a, " file k piece_kib order run_mib chunk_mib pause_us seconds span_mib base layers layer_step seed buffered cpus split ");
    const std::string file = str(a, "file", "");
    const int k = (int) num(a, "k", 2);
    const uint64_t piece = (uint64_t) num(a, "piece_kib", 1024) << 10;
    const std::string order = str(a, "order", "seq");
    const size_t run = (size_t) std::max<long long>(1, (num(a, "run_mib", 8) << 20) / (long long) piece);
    const size_t chunk = (size_t) ((num(a, "chunk_mib", 0) << 20) / (long long) piece);   // 0 = whole layer
    const long long pause_us = num(a, "pause_us", 0);
    const double seconds = (double) num(a, "seconds", 30);
    const int layer_step = (int) num(a, "layer_step", 1);
    const bool buffered = num(a, "buffered", 0) != 0;
    if (num(a, "seed", 0)) rng_state ^= (uint64_t) num(a, "seed", 0) * 0x2545F4914F6CDD1DULL;
    if (file.empty() || k < 1 || k > 16 || piece < 4096 || piece % 4096 || layer_step < 1) { fprintf(stderr, "stream: bad arguments\n"); return 2; }

    struct stat st;
    if (stat(file.c_str(), &st) != 0) { fprintf(stderr, "stat %s: %s\n", file.c_str(), strerror(errno)); return 4; }
    uint64_t base, span; int layers;
    if (a.count("span_mib")) {   // any file: fixed-size spans from --base
        span = (uint64_t) num(a, "span_mib", 117) << 20; base = (uint64_t) num(a, "base", 4096); layers = (int) num(a, "layers", 32);
    } else {                     // the weight-stream cache: header as in stk_load/io_only.hpp
        unsigned char h[4096]; const int hf = open(file.c_str(), O_RDONLY);
        if (hf < 0 || pread(hf, h, sizeof(h), 0) != (ssize_t) sizeof(h)) { fprintf(stderr, "cannot read header\n"); return 5; }
        close(hf);
        unsigned long long magic, total; unsigned version, bits;
        memcpy(&magic, h, 8); memcpy(&version, h + 8, 4); memcpy(&bits, h + 12, 4); memcpy(&total, h + 16, 8);
        if (magic != 0x434c53584d323230ULL || version != 5) { fprintf(stderr, "not a stream cache (magic/version); pass --span_mib for a plain file\n"); return 6; }
        span = ((total - 4096 + 64 * 4096 - 1) / (64 * 4096)) * 4096; base = 4096; layers = (int) num(a, "layers", 32);
        printf("HEADER version=%u bits=%u total=%llu\n", version, bits, total);
    }
    if (span % 4096 || base % 4096) { fprintf(stderr, "span/base must be 4 KiB aligned\n"); return 7; }
    while (layers > 0 && base + (uint64_t) layers * span > (uint64_t) st.st_size) layers--;
    if (layers < 1) { fprintf(stderr, "file too small for one span\n"); return 8; }

    Pool p;
    p.fd = open(file.c_str(), O_RDONLY | (buffered ? 0 : O_DIRECT));
    if (p.fd < 0) { fprintf(stderr, "open %s%s: %s\n", file.c_str(), buffered ? "" : " (O_DIRECT)", strerror(errno)); return 9; }
    if (posix_memalign((void **) &p.buf, 4096, span)) { fprintf(stderr, "no memory for span\n"); return 10; }
    memset(p.buf, 0, span);
    p.piece = piece; p.span = span; p.cpus = cpu_list(str(a, "cpus", "")); p.split = num(a, "split", 0) != 0; p.start(k);
    const size_t n = (size_t) ((span + piece - 1) / piece);

    printf("STREAM_CONFIG file=%s k=%d piece_kib=%llu order=%s run_pieces=%zu chunk_pieces=%zu pause_us=%lld layers=%d layer_step=%d span_bytes=%llu pieces_per_layer=%zu direct=%d split=%d cpus=%s\n",
           file.c_str(), k, (unsigned long long) (piece >> 10), order.c_str(), run, chunk, pause_us, layers, layer_step,
           (unsigned long long) span, n, !buffered, (int) p.split, str(a, "cpus", "-").c_str());
    print_clocks("STREAM_CLOCK");
    fflush(stdout);

    std::vector<uint32_t> ord; std::vector<uint32_t> layer_us; layer_us.reserve(1 << 16);
    const uint64_t t0 = now_ns(); uint64_t tick = t0, tick_bytes = 0; bool ready = false; unsigned cycles = 0;
    for (bool stop = false; !stop; cycles++) {
        for (int l = 0; l < layers && !stop; l += layer_step) {
            make_order(ord, n, order, run); verify_order(ord, n);
            const uint64_t la = now_ns();
            if (!chunk) p.read(base + (uint64_t) l * span, ord.data(), n);
            else for (size_t off = 0; off < n; off += chunk) {
                p.read(base + (uint64_t) l * span, ord.data() + off, std::min(chunk, n - off));
                if (pause_us > 0) usleep((useconds_t) pause_us);
            }
            const uint64_t lb = now_ns();
            layer_us.push_back((uint32_t) ((lb - la) / 1000));
            if (p.failed) { printf("STREAM_READ_FAILED errno=%d\n", errno); fflush(stdout); return 11; }
            if (!ready) { ready = true; printf("STREAM_READY mono_ns=%llu\n", (unsigned long long) lb); fflush(stdout); }
            if (lb - tick >= 1000000000ULL) {
                const uint64_t b = p.bytes.load();
                printf("S t_s=%.1f GBs=%.3f\n", (lb - t0) / 1e9, (b - tick_bytes) / ((lb - tick) / 1e9) / 1e9); fflush(stdout);
                tick = lb; tick_bytes = b;
            }
            if ((lb - t0) / 1e9 >= seconds) stop = true;
        }
    }
    const uint64_t t1 = now_ns();
    p.stop();
    std::vector<uint32_t> all; for (auto & v : p.lat) all.insert(all.end(), v.begin(), v.end());
    const Stats ps = stats_us(all), ls = stats_us(layer_us);
    printf("STREAM_SUMMARY seconds=%.2f cycles=%u GBs=%.3f preads=%zu pread_ms_median=%.3f pread_ms_p99=%.3f pread_ms_max=%.3f layers_read=%zu layer_ms_median=%.2f layer_ms_max=%.2f\n",
           (t1 - t0) / 1e9, cycles, p.bytes.load() / ((t1 - t0) / 1e9) / 1e9, ps.n, ps.median, ps.p99, ps.max, ls.n, ls.median, ls.max);
    print_clocks("STREAM_END");
    fflush(stdout);
    return 0;
}

// ---- probe -------------------------------------------------------------------------------------
struct Batch {
    std::mutex m; std::condition_variable cv, done; unsigned gen = 0; int active = 0; bool quit = false;
    int fd = -1; size_t size = 0; bool buffered = false; long long companion_us = -1; int cpu = -1;
    std::vector<uint64_t> off; std::vector<char *> buf; std::vector<uint64_t> t_start, t_end; std::vector<char> ok;
    std::vector<std::thread> threads;
    void one(int i) {
        if (i > 0 && companion_us > 0) usleep((useconds_t) companion_us);   // companion: arrives this long after the primary read
        if (buffered) posix_fadvise(fd, (off_t) off[i], (off_t) size, POSIX_FADV_DONTNEED);
        t_start[i] = now_ns();
        const ssize_t got = pread(fd, buf[i], size, (off_t) off[i]);
        t_end[i] = now_ns();
        ok[i] = got == (ssize_t) size;
    }
    void worker(int i) {
        unsigned seen = 0;
        pin_cpu("probe_thread", i, cpu);
        for (;;) {
            { std::unique_lock<std::mutex> lk(m); cv.wait(lk, [&] { return gen != seen || quit; }); if (quit) return; seen = gen; }
            one(i);
            { std::lock_guard<std::mutex> lk(m); if (--active == 0) done.notify_all(); }
        }
    }
    void start(int b) {
        off.resize(b); t_start.resize(b); t_end.resize(b); ok.assign(b, 0); buf.resize(b);
        for (int i = 0; i < b; i++) if (posix_memalign((void **) &buf[i], 4096, size)) { fprintf(stderr, "no memory\n"); exit(10); }
        for (int i = 1; i < b; i++) threads.emplace_back([this, i] { worker(i); });
    }
    void run() {
        const int b = (int) off.size();
        if (b > 1) { { std::lock_guard<std::mutex> lk(m); active = b - 1; ++gen; } cv.notify_all(); }
        one(0);
        if (b > 1) { std::unique_lock<std::mutex> lk(m); done.wait(lk, [&] { return active == 0; }); }
    }
    void stop() { { std::lock_guard<std::mutex> lk(m); quit = true; } cv.notify_all(); for (auto & t : threads) t.join(); }
};

static int probe_main(const Args & a) {
    check_known(a, " file size_kib batch gap_us seconds start_mib len_mib seed buffered dump slow_us companion_us cpu seq ");
    const std::string file = str(a, "file", "");
    const size_t size = (size_t) num(a, "size_kib", 4) << 10;
    const long long companion_us = num(a, "companion_us", -1);
    const bool seq = num(a, "seq", 0) != 0;
    const int batch = companion_us > 0 ? 2 : (int) num(a, "batch", 1);
    const long long gap_us = num(a, "gap_us", 2000);
    const double seconds = (double) num(a, "seconds", 15);
    const bool buffered = num(a, "buffered", 0) != 0, dump = num(a, "dump", 0) != 0;
    const uint32_t slow_us = (uint32_t) num(a, "slow_us", 1000);
    if (num(a, "seed", 0)) rng_state ^= (uint64_t) num(a, "seed", 0) * 0x2545F4914F6CDD1DULL;
    if (file.empty() || size < 4096 || size % 4096 || batch < 1 || batch > 64) { fprintf(stderr, "probe: bad arguments\n"); return 2; }
    struct stat st;
    if (stat(file.c_str(), &st) != 0) { fprintf(stderr, "stat %s: %s\n", file.c_str(), strerror(errno)); return 4; }
    const uint64_t start = (uint64_t) num(a, "start_mib", 0) << 20;
    uint64_t len = a.count("len_mib") ? (uint64_t) num(a, "len_mib", 0) << 20 : (uint64_t) st.st_size - start;
    if (start + len > (uint64_t) st.st_size) len = (uint64_t) st.st_size - start;
    const uint64_t slots = len / size;
    if (start >= (uint64_t) st.st_size || slots < (uint64_t) batch * 4) { fprintf(stderr, "probe region too small\n"); return 8; }

    Batch b; b.size = size; b.buffered = buffered; b.companion_us = companion_us; b.cpu = (int) num(a, "cpu", -1);
    pin_cpu("probe_thread", 0, b.cpu);
    b.fd = open(file.c_str(), O_RDONLY | (buffered ? 0 : O_DIRECT));
    if (b.fd < 0) { fprintf(stderr, "open %s%s: %s\n", file.c_str(), buffered ? "" : " (O_DIRECT)", strerror(errno)); return 9; }
    if (buffered) posix_fadvise(b.fd, 0, 0, POSIX_FADV_RANDOM);   // no kernel readahead
    b.start(batch);
    printf("PROBE_CONFIG file=%s size_kib=%zu batch=%d gap_us=%lld region_mib=%llu+%llu direct=%d companion_us=%lld seq=%d cpu=%d\n", file.c_str(), size >> 10, batch, gap_us,
           (unsigned long long) (start >> 20), (unsigned long long) (len >> 20), !buffered, companion_us, (int) seq, b.cpu);
    print_clocks("PROBE_CLOCK");
    fflush(stdout);

    std::vector<uint32_t> lat, batch_lat, primary; lat.reserve(1 << 18); batch_lat.reserve(1 << 18); primary.reserve(1 << 18); uint64_t cursor = 0;
    const uint64_t t0 = now_ns(); size_t failed = 0, batches = 0;
    while ((now_ns() - t0) / 1e9 < seconds) {
        for (int i = 0; i < batch; i++) b.off[i] = start + (seq ? cursor++ % slots : rng() % slots) * size;
        b.run();
        uint64_t first = b.t_start[0], last = b.t_end[0];
        for (int i = 0; i < batch; i++) {
            const uint32_t us = (uint32_t) std::min<uint64_t>((b.t_end[i] - b.t_start[i]) / 1000, 0xffffffffu);
            lat.push_back(us); failed += !b.ok[i]; if (i == 0) primary.push_back(us);
            first = std::min(first, b.t_start[i]); last = std::max(last, b.t_end[i]);
            if (dump || us >= slow_us)
                printf("%s batch=%zu i=%d start_mono_ns=%llu dur_ms=%.3f offset=%llu\n", us >= slow_us ? "SLOW" : "P", batches, i,
                       (unsigned long long) b.t_start[i], us / 1000.0, (unsigned long long) b.off[i]);
        }
        batch_lat.push_back((uint32_t) std::min<uint64_t>((last - first) / 1000, 0xffffffffu));
        batches++;
        if (gap_us > 0) usleep((useconds_t) gap_us);
    }
    b.stop();
    const Stats s = stats_us(lat), bs = stats_us(batch_lat), pr = stats_us(primary);
    printf("PROBE_SUMMARY reads=%zu failed=%zu median_ms=%.3f p95_ms=%.3f p99_ms=%.3f max_ms=%.3f gt5ms=%zu gt20ms=%zu batches=%zu batch_ms_median=%.3f batch_ms_p99=%.3f batch_gt5ms=%zu primary_reads=%zu primary_median_ms=%.3f primary_p99_ms=%.3f primary_gt5ms=%zu\n",
           s.n, failed, s.median, s.p95, s.p99, s.max, s.gt5, s.gt20, bs.n, bs.median, bs.p99, bs.gt5, pr.n, pr.median, pr.p99, pr.gt5);
    print_clocks("PROBE_END");
    fflush(stdout);
    return failed ? 12 : 0;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc >= 2 && !strcmp(argv[1], "stream")) return stream_main(parse(argc, argv, 2));
    if (argc >= 2 && !strcmp(argv[1], "probe")) return probe_main(parse(argc, argv, 2));
    fprintf(stderr,
        "ufsk2 stream --file F [--k 2] [--piece_kib 1024] [--order seq|reverse|shuffle|runs] [--run_mib 8]\n"
        "             [--chunk_mib 0] [--pause_us 0] [--seconds 30] [--layers 32] [--layer_step 1]\n"
        "             [--span_mib N --base 4096]   (plain file instead of the stream cache)\n"
        "ufsk2 probe  --file F [--size_kib 4] [--batch 1] [--gap_us 2000] [--seconds 15]\n"
        "             [--start_mib 0] [--len_mib all] [--buffered 0] [--dump 0] [--slow_us 1000]\n");
    return 2;
}
