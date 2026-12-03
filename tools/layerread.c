// layerread.c -- how fast can one streamed layer (56,770,560 B) come off this UFS, and which
// read shape gets there? O_DIRECT, no memcpy, no DSP.
//
// The fill reads a layer with one pread on one thread. On the SM8650 board (UFS 4.0) that
// gives ~3 GB/s; on a Galaxy S25 128 GB (UFS 3.1) only ~1.7 GB/s. Before blaming the device,
// sweep the two things the fill controls:
//   - chunk size: the layer is split into chunks of this many bytes, and
//   - threads:    that many threads pull chunks concurrently (queue depth).
// Every measurement reads a different layer-sized span of the file (walking forward, then
// wrapping), so the device-side cache never serves a repeat. Each config reads n_layers
// layers back to back and reports the per-layer time of each, so a warm-up ramp (UFS
// power/gear state) shows up as a slow first layer.
//
// build: <ndk>/clang --target=aarch64-linux-android31 -O2 layerread.c -o layerread (pthread is in bionic libc)
// run:   ./layerread <file> <chunk_bytes> <threads> <n_layers> [start_layer] [buffered=0|1|2] [gap_ms] [group]
//   buffered=1 reads through the page cache instead of O_DIRECT (the file's cache is dropped with
//   posix_fadvise(DONTNEED) first, and again after each layer, so every layer hits the device);
//   gap_ms sleeps that long between layers, mimicking the fill's burst-then-idle pattern;
//   group=G reads G consecutive layers per burst (one span of G x 54 MiB) -- on the S25 a single
//   54 MiB burst never exceeds ~1.6 GB/s but 108+ MiB bursts reach ~3 GB/s, so layer grouping is
//   the lever there. Times are reported per layer.

#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define LAYER 56770560L

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

struct job {
    int      fd;
    uint8_t *buf;     // layer-sized, 4 KiB aligned
    off_t    base;    // file offset of the layer
    long     chunk;
    int      nchunks;
    int      tid, nthreads;
};

static const char *g_path;
static int g_buffered;
static long g_span = LAYER;   // bytes per burst = group x LAYER

static void *worker(void *p) {
    struct job *j = p;
    if (g_buffered) {
        // Buffered: each thread takes a CONTIGUOUS slice of the layer on its OWN fd, so the
        // kernel's per-fd sequential readahead engages. Interleaved chunks on a shared fd (the
        // O_DIRECT layout below) defeat readahead and measured ~1.5 GB/s on the S25, while
        // contiguous per-fd streams reached ~4 GB/s (seqread).
        int fd = open(g_path, O_RDONLY);
        if (fd < 0) { perror("open"); exit(1); }
        long slice = ((g_span + j->nthreads - 1) / j->nthreads + 4095) & ~4095L;
        long off = (long) j->tid * slice;
        long end = off + slice > g_span ? g_span : off + slice;
        while (off < end) {
            long len = end - off < j->chunk ? end - off : j->chunk;
            ssize_t r = pread(fd, j->buf + off, len, j->base + off);
            if (r <= 0) { perror("pread"); exit(1); }
            off += r;
        }
        close(fd);
        return NULL;
    }
    for (int c = j->tid; c < j->nchunks; c += j->nthreads) {
        long off = (long) c * j->chunk;
        long len = j->chunk;
        if (off + len > g_span) len = g_span - off;
        len = (len + 4095) & ~4095L;
        if (pread(j->fd, j->buf + off, len, j->base + off) < 0) {
            perror("pread");
            exit(1);
        }
    }
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <file> <chunk_bytes> <threads> <n_layers> [start_layer]\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    long chunk       = atol(argv[2]);
    int  nthreads    = atoi(argv[3]);
    int  nlayers     = atoi(argv[4]);
    int  start       = argc > 5 ? atoi(argv[5]) : 4;   // skip the file head (token_embd)
    int  buffered    = argc > 6 ? atoi(argv[6]) : 0;
    int  gap_ms      = argc > 7 ? atoi(argv[7]) : 0;
    int  group       = argc > 8 ? atoi(argv[8]) : 1;
    // same=1: every burst re-reads the SAME span (start .. start+group-1), the way streaming
    // re-reads its layer set every round -- shows whether a re-read of a recently read span is
    // faster than the first touch (mapping caches: f2fs extent cache / device L2P), with the
    // page cache still dropped between bursts.
    int  same        = argc > 9 ? atoi(argv[9]) : 0;
    if (group < 1) group = 1;
    g_span = (long) group * LAYER;
    if (chunk < 4096) chunk = 4096;
    chunk = (chunk + 4095) & ~4095L;

    g_path = path;
    g_buffered = buffered;
    int fd = open(path, O_RDONLY | (buffered ? 0 : O_DIRECT));
    if (fd < 0) { perror("open"); return 1; }
    if (buffered) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    // lseek, not fstat: a block device (raw-partition comparison) reports st_size 0
    const off_t size = lseek(fd, 0, SEEK_END);
    const int max_layer = (int) (size / LAYER) - 1;

    uint8_t *buf;
    if (posix_memalign((void **) &buf, 4096, g_span + 8192)) return 1;
    const int nchunks = (int) ((g_span + chunk - 1) / chunk);

    printf("%s, chunk %ld KiB x %d, threads %d, %d bursts of %d layer(s) from #%d, gap %d ms\n",
           buffered ? "buffered" : "O_DIRECT", chunk / 1024, nchunks, nthreads, nlayers, group, start, gap_ms);
    double sum = 0, sum_tail = 0;
    for (int l = 0; l < nlayers; l++) {
        int idx = same ? start : start + l * group;
        if (idx + group - 1 > max_layer) idx = 1 + (idx - 1) % (max_layer - group + 1);
        off_t base = ((off_t) idx * LAYER) & ~4095L;
        pthread_t th[64];
        struct job jobs[64];
        double t0 = now_ms();
        // buffered=2: ask the kernel to read the whole layer ahead in one go (WILLNEED issues
        // the readahead for the full range asynchronously), then copy it out; the deep queue
        // comes from the kernel instead of from many threads.
        if (buffered == 2) posix_fadvise(fd, base, g_span, POSIX_FADV_WILLNEED);
        for (int t = 0; t < nthreads; t++) {
            jobs[t] = (struct job) { fd, buf, base, chunk, nchunks, t, nthreads };
            pthread_create(&th[t], NULL, worker, &jobs[t]);
        }
        for (int t = 0; t < nthreads; t++) pthread_join(th[t], NULL);
        double dt = (now_ms() - t0) / group;   // per layer
        printf("  layer %2d%s: %6.1f ms/layer  %5.0f MB/s\n", idx, group > 1 ? "+" : "", dt, LAYER / 1048576.0 / dt * 1000);
        sum += dt;
        if (l > 0) sum_tail += dt;
        if (buffered) posix_fadvise(fd, base, g_span, POSIX_FADV_DONTNEED);   // no re-read from cache next time round
        if (gap_ms > 0) usleep(gap_ms * 1000);
    }
    printf("mean %.1f ms/layer (%.0f MB/s)", sum / nlayers, LAYER / 1048576.0 / (sum / nlayers) * 1000);
    if (nlayers > 1) printf(", excl. first %.1f ms/layer (%.0f MB/s)", sum_tail / (nlayers - 1),
                            LAYER / 1048576.0 / (sum_tail / (nlayers - 1)) * 1000);
    printf("\n");
    close(fd);
    free(buf);
    return 0;
}
