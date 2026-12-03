// Flash read bench (2026-10-04): can we keep the UFS queue only partly full and still read at the single-pread rate?
// Reads 54 MiB "layer spans" from a weight cache file with O_DIRECT, like the streaming reader, in one of three ways:
//   T = 1, piece = span      : one pread per span (what the backend does today)
//   T = 1, piece < span      : synchronous pieces, one after another (GGML_OPENCL_STREAM_PIECE)
//   T > 1, piece < span      : T threads pull pieces of the same span from a shared counter, so ~T pieces (2*piece_MB*T
//                              512 KB requests) stay in flight without gaps between pieces; spans still go one after another
// Optional probe thread = "another app": 4 KB O_DIRECT reads at random offsets, one at a time, latency recorded.
// Usage: iobench_inflight <file> <piece_MB> <threads> <nspans> <probe 0|1> [probe_only 0|1]
// Output: one line: piece, threads, in-flight requests, span ms (median), GB/s, probe p50/p99/p99.9 us and count.
// Build: aarch64-linux-android31-clang -O2 -pthread iobench_inflight.c -o iobench_inflight
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static int64_t now_us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (int64_t) t.tv_sec * 1000000 + t.tv_nsec / 1000; }

#define SPAN (54ull << 20)
static int g_fd; static char * g_buf; static size_t g_piece; static uint64_t g_off;
static atomic_int g_next; static int g_npieces;
static pthread_barrier_t g_b0, g_b1; static atomic_int g_quit;
// IOB_RANDOM=1: each piece is read from a random 4 KB-aligned position inside a random data span (sparse-weight readers such as
// LLM in a flash / PowerInfer-2 read small scattered chunks); the "span" is then just 54 MiB worth of such pieces
static int g_random; static uint64_t * g_slotp; static uint64_t g_nslot; static atomic_uint_fast64_t g_rng = 0x9E3779B97F4A7C15ull;

static void * worker(void * arg) {
    (void) arg;
    for (;;) {
        pthread_barrier_wait(&g_b0);
        if (atomic_load(&g_quit)) return NULL;
        for (;;) {
            int i = atomic_fetch_add(&g_next, 1);
            if (i >= g_npieces) break;
            size_t o = (size_t) i * g_piece, n = SPAN - o < g_piece ? SPAN - o : g_piece;
            uint64_t src = g_off + o;
            if (g_random) {
                uint64_t x = atomic_fetch_add(&g_rng, 0x9E3779B97F4A7C15ull); x ^= x >> 31; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 29;
                src = g_slotp[x % g_nslot] + ((x >> 20) % ((SPAN - n) / 4096 + 1)) * 4096;
            }
            if (pread(g_fd, g_buf + o, n, (off_t) src) != (ssize_t) n) { perror("pread"); exit(1); }
        }
        pthread_barrier_wait(&g_b1);
    }
}

// IOB_MODE (2026-10-06): read each 54 MiB span the way other readers do, single-threaded, to show the queue occupancy is a
// property of the submission path and not of our runtime:
//   buffered : one buffered pread() (cp / plain file read; the kernel paces it with the readahead window)
//   mmapwalk : mmap + touch every page in order (a page-fault reader; readahead-paced)
//   willneed : mmap + madvise(MADV_WILLNEED) over the span, then touch (upstream llama.cpp's default loader prefetch)
//   uring    : io_uring, 108 x 512 KB O_DIRECT reads submitted in one io_uring_enter (KVSwap-style batch), wait for all
// Buffered variants drop their pages afterwards (fadvise DONTNEED) so repeated spans still hit flash.
static int g_mode; static int g_fdb; static int g_bufpool, g_fdpool;
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
static void span_mode(uint64_t off) {
    if (g_mode == 1) {
        if (pread(g_fdb, g_buf, SPAN, (off_t) off) != (ssize_t) SPAN) { perror("buffered pread"); exit(1); }
        posix_fadvise(g_fdb, (off_t) off, SPAN, POSIX_FADV_DONTNEED);
    } else if (g_mode == 2 || g_mode == 3 || g_mode == 5) {
        // 5 = populate: mmap(MAP_POPULATE) faults the whole span in through the page-fault path (upstream llama.cpp's default
        // mmap loader on Linux), then the touch loop finds the pages present
        volatile char * p = mmap(NULL, SPAN, PROT_READ, MAP_PRIVATE | (g_mode == 5 ? MAP_POPULATE : 0), g_fdb, (off_t) off);
        if (p == MAP_FAILED) { perror("mmap"); exit(1); }
        if (g_mode == 3 && madvise((void *) p, SPAN, MADV_WILLNEED)) perror("madvise");
        uint64_t s = 0; for (size_t i = 0; i < SPAN; i += 4096) s += p[i];
        munmap((void *) p, SPAN); posix_fadvise(g_fdb, (off_t) off, SPAN, POSIX_FADV_DONTNEED);
        if (s == 1) printf("");
    } else if (g_mode == 4) {
        static int ring = -1; static struct io_uring_params pr; static unsigned * sq_head, * sq_tail, * sq_mask, * sq_arr, * cq_head, * cq_tail, * cq_mask;
        static struct io_uring_sqe * sqes; static struct io_uring_cqe * cqes;
        const unsigned N = (unsigned) (SPAN / (512u << 10));
        if (ring < 0) {
            memset(&pr, 0, sizeof pr);
            ring = (int) syscall(__NR_io_uring_setup, 256, &pr); if (ring < 0) { perror("io_uring_setup"); exit(1); }
            size_t sqsz = pr.sq_off.array + pr.sq_entries * sizeof(unsigned), cqsz = pr.cq_off.cqes + pr.cq_entries * sizeof(struct io_uring_cqe);
            char * sq = mmap(NULL, sqsz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring, IORING_OFF_SQ_RING);
            char * cq = mmap(NULL, cqsz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring, IORING_OFF_CQ_RING);
            sqes = mmap(NULL, pr.sq_entries * sizeof(struct io_uring_sqe), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring, IORING_OFF_SQES);
            if (sq == MAP_FAILED || cq == MAP_FAILED || sqes == MAP_FAILED) { perror("io_uring mmap"); exit(1); }
            sq_head = (unsigned *) (sq + pr.sq_off.head); sq_tail = (unsigned *) (sq + pr.sq_off.tail); sq_mask = (unsigned *) (sq + pr.sq_off.ring_mask);
            sq_arr = (unsigned *) (sq + pr.sq_off.array); cq_head = (unsigned *) (cq + pr.cq_off.head); cq_tail = (unsigned *) (cq + pr.cq_off.tail);
            cq_mask = (unsigned *) (cq + pr.cq_off.ring_mask); cqes = (struct io_uring_cqe *) (cq + pr.cq_off.cqes);
        }
        unsigned tail = *sq_tail;
        for (unsigned i = 0; i < N; i++) {
            unsigned idx = tail & *sq_mask; struct io_uring_sqe * e = &sqes[idx]; memset(e, 0, sizeof *e);
            e->opcode = IORING_OP_READ; e->fd = g_fd; e->addr = (uint64_t) (uintptr_t) (g_buf + (size_t) i * (512u << 10));
            e->len = 512u << 10; e->off = off + (uint64_t) i * (512u << 10); e->user_data = i; sq_arr[idx] = idx; tail++;
        }
        __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
        if (syscall(__NR_io_uring_enter, ring, N, N, IORING_ENTER_GETEVENTS, NULL, 0) < 0) { perror("io_uring_enter"); exit(1); }
        unsigned got = 0;
        while (got < N) {
            unsigned h = __atomic_load_n(cq_head, __ATOMIC_ACQUIRE), t = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            while (h != t) { struct io_uring_cqe * c = &cqes[h & *cq_mask]; if (c->res != (int) (512u << 10)) { fprintf(stderr, "uring res %d\n", c->res); exit(1); } h++; got++; }
            __atomic_store_n(cq_head, h, __ATOMIC_RELEASE);
            if (got < N && syscall(__NR_io_uring_enter, ring, 0, N - got, IORING_ENTER_GETEVENTS, NULL, 0) < 0) { perror("io_uring_enter wait"); exit(1); }
        }
    }
}

static atomic_int g_probe_run; static int64_t * g_lat; static int g_nlat, g_caplat; static uint64_t g_fsize;
static const char * g_path;
// IOB_WPROBE=<file>: the probe is a durability-sensitive writer instead of a reader — buffered pwrite(4 KB) at a random
// 4 KB-aligned offset of a preallocated file, then fdatasync(); the recorded latency is pwrite + fdatasync (one outstanding).
static const char * g_wprobe;
static void * probe_main(void * arg) {
    (void) arg;
    // IOB_PROBE_RT=1 (2026-10-06): the probe ("the app") runs in the RT I/O class. On kernels with the UFS Command Priority
    // patch (mainline 6.7, "Set the Command Priority (CP) flag for RT requests") its commands carry the CP flag, so a device
    // that honours CP serves them ahead of commands already queued inside it; without it RT only reorders the host scheduler.
    if (getenv("IOB_PROBE_RT") && syscall(SYS_ioprio_set, 1, 0, (1 << 13) | 0) != 0) perror("probe ioprio_set RT");
    char * b; if (posix_memalign((void **) &b, 4096, 4096)) exit(1);
    memset(b, 0x5a, 4096);
    uint64_t x = 88172645463325252ull;
    if (g_wprobe) {
        int fd = open(g_wprobe, O_RDWR);
        if (fd < 0) { perror(g_wprobe); exit(1); }
        struct stat st; fstat(fd, &st); const uint64_t pages = (uint64_t) st.st_size / 4096;
        // IOB_WRATE=n: open loop, one write every 1/n s (a write that finishes late starts the next one immediately);
        // unset = closed loop (next write as soon as the previous one returns)
        const char * re = getenv("IOB_WRATE"); const int64_t period = re && atoi(re) > 0 ? 1000000 / atoi(re) : 0;
        int64_t next = now_us();
        while (atomic_load(&g_probe_run)) {
            if (period) { int64_t now = now_us(); if (next > now) usleep((useconds_t) (next - now)); next += period; }
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            off_t o = (off_t) ((x % pages) * 4096);
            int64_t t0 = now_us();
            if (pwrite(fd, b, 4096, o) != 4096) { perror("probe pwrite"); exit(1); }
            if (fdatasync(fd)) { perror("probe fdatasync"); exit(1); }
            if (g_nlat < g_caplat) g_lat[g_nlat++] = now_us() - t0;
        }
        close(fd); free(b);
        return NULL;
    }
    // IOB_PSIZE=<KB> (2026-10-06): probe read size instead of 4 KB (a larger app read, e.g. a game's 256 KB readahead); such probes
    // are drawn from the data spans only, so none lands in a sparse-file hole. Unset = the original 4 KB probe over the whole file.
    const char * ps = getenv("IOB_PSIZE");
    const size_t psz = ps && atoi(ps) > 4 ? (size_t) atoi(ps) * 1024 : 4096;
    if (psz != 4096) { free(b); if (posix_memalign((void **) &b, 4096, psz)) exit(1); }
    int fd = open(g_path, O_RDONLY | O_DIRECT);
    // IOB_PRATE=n (2026-10-07): open-loop read probe, one read every 1/n s (an app that reads with gaps, e.g. faulting in a
    // file while it also computes) instead of back-to-back; unset = closed loop as before.
    const char * pr = getenv("IOB_PRATE"); const int64_t rperiod = pr && atoi(pr) > 0 ? 1000000 / atoi(pr) : 0;
    int64_t rnext = now_us();
    while (atomic_load(&g_probe_run)) {
        if (rperiod) { int64_t now = now_us(); if (rnext > now) usleep((useconds_t) (rnext - now)); rnext += rperiod; }
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        off_t o = (off_t) ((x % (g_fsize / 4096)) * 4096);
        if (psz != 4096) o = (off_t) (g_slotp[x % g_nslot] + ((x >> 20) % ((SPAN - psz) / 4096 + 1)) * 4096);
        int64_t t0 = now_us();
        if (pread(fd, b, psz, o) != (ssize_t) psz) { perror("probe pread"); exit(1); }
        if (g_nlat < g_caplat) g_lat[g_nlat++] = now_us() - t0;
    }
    close(fd); free(b);
    return NULL;
}
static int cmp64(const void * a, const void * b) { int64_t x = *(const int64_t *) a, y = *(const int64_t *) b; return (x > y) - (x < y); }
static int cmpd(const void * a, const void * b) { double x = *(const double *) a, y = *(const double *) b; return (x > y) - (x < y); }

int main(int argc, char ** argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s file piece_MB threads nspans probe [probe_only]\n", argv[0]); return 1; }
    g_path = argv[1];
    const int piece_mb = atoi(argv[2]), T = atoi(argv[3]), nspans = atoi(argv[4]), use_probe = atoi(argv[5]);
    const int probe_only = argc > 6 ? atoi(argv[6]) : 0;
    const int seed = argc > 7 ? atoi(argv[7]) : 3;   // span offset seed (vary per run so no run re-reads the previous run's spans)
    g_fd = open(g_path, O_RDONLY | O_DIRECT); if (g_fd < 0) { perror(g_path); return 1; }
    // IOB_BUFFERED=1|seq (2026-10-06): the piece/thread pool reads through the page cache instead (fd without O_DIRECT; "seq" also
    // sets POSIX_FADV_SEQUENTIAL, which doubles the readahead window); each span's pages are dropped after it. Tests whether the
    // page-cache path reaches full bandwidth with parallel readers, and what that costs the app.
    if (getenv("IOB_BUFFERED")) {
        const int fdb = open(g_path, O_RDONLY); if (fdb < 0) { perror("open buffered pool"); return 1; }
        if (!strcmp(getenv("IOB_BUFFERED"), "seq")) posix_fadvise(fdb, 0, 0, POSIX_FADV_SEQUENTIAL);
        close(g_fd); g_fd = fdb; g_bufpool = 1; g_fdpool = fdb;
    }
    struct stat st; fstat(g_fd, &st); g_fsize = (uint64_t) st.st_size;
    // the cache file is sparse (holes read as zeros without touching flash): use only spans that lie fully inside data extents
    uint64_t * slot = malloc(sizeof(uint64_t) * (g_fsize / SPAN + 1)); uint64_t nslots = 0;
    for (uint64_t o = 0; o + SPAN <= g_fsize; o += SPAN) {
        off_t d = lseek(g_fd, (off_t) o, SEEK_DATA), h = lseek(g_fd, (off_t) o, SEEK_HOLE);
        if (d == (off_t) o && h >= (off_t) (o + SPAN)) slot[nslots++] = o;
    }
    if (nslots < 8) { fprintf(stderr, "only %llu data spans\n", (unsigned long long) nslots); return 1; }
    g_slotp = slot; g_nslot = nslots; g_random = getenv("IOB_RANDOM") != NULL; g_wprobe = getenv("IOB_WPROBE");
    const char * md = getenv("IOB_MODE");
    g_mode = !md ? 0 : !strcmp(md, "buffered") ? 1 : !strcmp(md, "mmapwalk") ? 2 : !strcmp(md, "willneed") ? 3 : !strcmp(md, "uring") ? 4 : !strcmp(md, "populate") ? 5 : 0;
    if (g_mode) { g_fdb = open(g_path, O_RDONLY); if (g_fdb < 0) { perror("open buffered"); return 1; } }
    // piece: "<n>" = n MB, "<n>k" = n KB (4 KB multiple, for the in-flight byte sweep)
    const size_t len2 = strlen(argv[2]);
    const int piece_kb = len2 > 1 && argv[2][len2 - 1] == 'k' ? atoi(argv[2]) : 0;
    g_piece = piece_kb > 0 ? ((size_t) piece_kb << 10) : piece_mb <= 0 ? SPAN : ((size_t) piece_mb << 20);
    g_npieces = (int) ((SPAN + g_piece - 1) / g_piece);
    if (posix_memalign((void **) &g_buf, 4096, SPAN)) return 1;
    memset(g_buf, 0, SPAN);
    g_caplat = 1 << 20; g_lat = malloc(sizeof(int64_t) * g_caplat);
    pthread_t pt;
    if (use_probe) { atomic_store(&g_probe_run, 1); pthread_create(&pt, NULL, probe_main, NULL); }
    // IOB_IOPRIO=idle|be7 (2026-10-06): I/O priority class of OUR reader threads (set here, after the probe thread exists, so
    // the probe keeps the default best-effort class; worker threads inherit it). Tests whether lowering our priority helps the
    // app beyond the window: it can only reorder the host scheduler queue, not the device queue.
    const char * ip = getenv("IOB_IOPRIO");
    if (ip) {
        int v = strcmp(ip, "idle") == 0 ? (3 << 13) : (2 << 13) | 7;
        if (syscall(SYS_ioprio_set, 1 /* IOPRIO_WHO_PROCESS */, 0, v) != 0) perror("ioprio_set");
    }
    double * ms = calloc(nspans, sizeof(double));
    int64_t t_all = now_us();
    if (probe_only) { usleep((useconds_t) nspans * 20000); }
    else {
        pthread_barrier_init(&g_b0, NULL, T + 1); pthread_barrier_init(&g_b1, NULL, T + 1);
        pthread_t * th = malloc(sizeof(pthread_t) * T);
        for (int i = 0; i < T; i++) pthread_create(&th[i], NULL, worker, NULL);
        for (int s = 0; s < nspans; s++) {
            g_off = slot[(uint64_t) (s * 7 + seed) % nslots];   // spread over the file, never the same span twice in a row
            atomic_store(&g_next, 0);
            int64_t t0 = now_us();
            if (g_mode) span_mode(g_off);
            else { pthread_barrier_wait(&g_b0); pthread_barrier_wait(&g_b1); }
            ms[s] = (now_us() - t0) / 1000.0;
            if (g_bufpool) posix_fadvise(g_fdpool, (off_t) g_off, SPAN, POSIX_FADV_DONTNEED);   // keep later spans cold
        }
        atomic_store(&g_quit, 1); pthread_barrier_wait(&g_b0);
        for (int i = 0; i < T; i++) pthread_join(th[i], NULL);
    }
    const double wall = (now_us() - t_all) / 1e6;
    if (use_probe) { atomic_store(&g_probe_run, 0); pthread_join(pt, NULL); }
    double med = 0, gbs = 0, mn = 0, mx = 0, mean = 0;
    if (!probe_only) {
        // span 0 is warm-up (the first pread of a run can stall ~150 ms); stats over spans 1..n-1, read time only
        const int n = nspans - 1; double * m = ms + 1;
        double sum = 0; for (int s = 0; s < n; s++) sum += m[s];
        qsort(m, n, sizeof(double), cmpd); med = m[n / 2]; mn = m[0]; mx = m[n - 1]; mean = sum / n;
        gbs = (double) SPAN * n / (sum / 1e3) / 1e9;
        (void) wall;
    }
    int64_t p50 = 0, p99 = 0, p999 = 0, pmean = 0;
    if (use_probe && g_nlat > 0) {
        qsort(g_lat, g_nlat, sizeof(int64_t), cmp64);
        p50 = g_lat[g_nlat / 2]; p99 = g_lat[(int) (g_nlat * 0.99)]; p999 = g_lat[(int) (g_nlat * 0.999)];
        for (int i = 0; i < g_nlat; i++) pmean += g_lat[i];
        pmean /= g_nlat;
    }
    const int inflight = probe_only ? 0 : (int) (((g_piece >> 10) / 512 < 1 ? 1 : (g_piece >> 10) / 512) * T);
    const double window_mib = probe_only ? 0.0 : (double) (g_piece < SPAN ? g_piece : SPAN) * T / 1048576.0;   // bytes kept outstanding
    printf("dataspans %llu piece_MB %s threads %d window_MiB %.2f inflight_req %d span_ms med %.1f mean %.1f min %.1f max %.1f GBps %.2f probe_p50_us %lld p99_us %lld p999_us %lld probe_n %d probe_mean_us %lld\n",
           (unsigned long long) nslots, (piece_mb <= 0 && piece_kb <= 0) ? "single" : argv[2], T, window_mib, inflight, med, mean, mn, mx, gbs, (long long) p50, (long long) p99, (long long) p999, g_nlat, (long long) pmean);
    return 0;
}
