// cl_uevent.c -- can an OpenCL user event let the host keep enqueuing while a flash read is in
// flight, i.e. move the "wait for the weights" from the host to the GPU (the CUDA-stream style
// used by server offloading)? And does the Adreno driver still defer submission when the host is
// busy reading rather than blocked in a CL call?
//
// Three kernels stand in for "layer L (already loaded)", "layer L+1 (being read)", "layer L+2":
//   K1: no dependency         K2: waits on user event U      K3: in-order after K2
// A 54 MiB O_DIRECT pread on the host stands in for the fill of L+1; U is completed when it lands.
//
// modes: 0 user event, no clFlush          1 user event + clFlush right after the enqueues
//        2 host blocks: enqueue K1, read, then enqueue K2,K3 (today's design, no flush)
//        3 like 2 but clFlush after K1 before the read (PREFLUSH analog)
//        4 control: user event completed immediately, no read (pure GPU time)
// Per round it prints host-clock times (ms from the K1 enqueue): read end, U set, and the
// kernels' START/END from event profiling, aligned by assuming K1's QUEUED == the enqueue time.
//
// build: <ndk>/clang --target=aarch64-linux-android31 -O2 -I deps/OpenCL-Headers cl_uevent.c
//        -L deps/OpenCL-ICD-Loader/build-android -lOpenCL -o cl_uevent
// run:   LD_LIBRARY_PATH=/vendor/lib64 ./cl_uevent <mode> <rounds> <file> [burn_iters] [n_items]

#define CL_TARGET_OPENCL_VERSION 300
#define _GNU_SOURCE
#include <CL/cl.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static const char *KSRC =
    "__kernel void burn(__global float *a, int iters) {\n"
    "    int i = get_global_id(0);\n"
    "    float x = a[i], y = 1.0001f;\n"
    "    for (int k = 0; k < iters; k++) { x = fma(x, y, 0.5f); y = fma(y, 0.9999f, 0.0001f); }\n"
    "    a[i] = x + y;\n"
    "}\n";

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

#define CHK(e) do { cl_int _e = (e); if (_e != CL_SUCCESS) { fprintf(stderr, "CL error %d at line %d\n", _e, __LINE__); exit(1); } } while (0)

static double ev_ms(cl_event ev, cl_profiling_info what) {
    cl_ulong t = 0;
    clGetEventProfilingInfo(ev, what, sizeof(t), &t, NULL);
    return t / 1e6;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s <mode 0-4> <rounds> <file> [burn_iters] [n_items]\n", argv[0]); return 1; }
    setvbuf(stdout, NULL, _IONBF, 0);
    const int mode   = atoi(argv[1]);
    const int rounds = atoi(argv[2]);
    const char *path = argv[3];
    const int iters  = argc > 4 ? atoi(argv[4]) : 2000;
    const size_t n   = argc > 5 ? (size_t) atol(argv[5]) : (1u << 20);
    const size_t READ = 56770560;

    cl_platform_id plat; cl_device_id dev;
    CHK(clGetPlatformIDs(1, &plat, NULL));
    CHK(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL));
    cl_int err;
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err); CHK(err);
    cl_queue_properties qp[] = { CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0 };
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, qp, &err); CHK(err);
    cl_program prog = clCreateProgramWithSource(ctx, 1, &KSRC, NULL, &err); CHK(err);
    if (clBuildProgram(prog, 1, &dev, "", NULL, NULL) != CL_SUCCESS) {
        char log[4096]; clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof(log), log, NULL);
        fprintf(stderr, "build failed:\n%s\n", log); return 1;
    }
    cl_kernel k = clCreateKernel(prog, "burn", &err); CHK(err);
    cl_mem buf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, n * sizeof(float), NULL, &err); CHK(err);
    float zero = 0.f;
    CHK(clEnqueueFillBuffer(q, buf, &zero, sizeof(zero), 0, n * sizeof(float), 0, NULL, NULL));
    CHK(clSetKernelArg(k, 0, sizeof(buf), &buf));
    CHK(clSetKernelArg(k, 1, sizeof(int), &iters));

    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) { perror("open"); return 1; }
    void *rbuf; if (posix_memalign(&rbuf, 4096, READ + 8192)) return 1;
    const off_t roff = 500000000 & ~4095L;

    // warm-up: one kernel + one read (timed, so the burn length can be calibrated)
    printf("setup done, warming up\n");
    { double t = now_ms(); cl_event e; CHK(clEnqueueNDRangeKernel(q, k, 1, NULL, &n, NULL, 0, NULL, &e)); CHK(clWaitForEvents(1, &e)); clReleaseEvent(e);
      printf("warm-up kernel %.1f ms\n", now_ms() - t); }
    { double t = now_ms(); pread(fd, rbuf, READ, roff); printf("warm-up read %.1f ms\n", now_ms() - t); }

    static const char *names[] = { "uevent-noflush", "uevent+flush", "hostblock-noflush", "hostblock+flush-after-K1", "control-noread" };
    printf("mode %d (%s), burn iters %d, n_items %zu, read %zu B\n", mode, names[mode], iters, n, READ);
    printf("round  read_end   U_set  | K1 start-end | K2 start-end | K3 start-end | total  (ms from K1 enqueue)\n");
    for (int r = 0; r < rounds; r++) {
        cl_event e1, e2, e3;
        cl_event U = (mode <= 1 || mode == 4) ? clCreateUserEvent(ctx, &err) : NULL;
        double t_read_end = -1, t_set = -1;
        const double t0 = now_ms();
        CHK(clEnqueueNDRangeKernel(q, k, 1, NULL, &n, NULL, 0, NULL, &e1));
        if (mode <= 1 || mode == 4) {
            CHK(clEnqueueNDRangeKernel(q, k, 1, NULL, &n, NULL, 1, &U, &e2));
            CHK(clEnqueueNDRangeKernel(q, k, 1, NULL, &n, NULL, 0, NULL, &e3));
            if (mode == 1) clFlush(q);
            if (mode != 4) {
                if (pread(fd, rbuf, READ, roff + (off_t) (r % 8) * READ) < 0) { perror("pread"); return 1; }
                t_read_end = now_ms() - t0;
            }
            CHK(clSetUserEventStatus(U, CL_COMPLETE));
            t_set = now_ms() - t0;
        } else {
            if (mode == 3) clFlush(q);
            if (pread(fd, rbuf, READ, roff + (off_t) (r % 8) * READ) < 0) { perror("pread"); return 1; }
            t_read_end = now_ms() - t0;
            CHK(clEnqueueNDRangeKernel(q, k, 1, NULL, &n, NULL, 0, NULL, &e2));
            CHK(clEnqueueNDRangeKernel(q, k, 1, NULL, &n, NULL, 0, NULL, &e3));
            t_set = now_ms() - t0;   // = when K2 got enqueued
        }
        CHK(clWaitForEvents(1, &e3));
        const double total = now_ms() - t0;
        // device clock -> host: K1's QUEUED timestamp is taken as the enqueue instant t0
        const double base = ev_ms(e1, CL_PROFILING_COMMAND_QUEUED);
        printf("%5d  %8.1f %7.1f  | %6.1f-%6.1f | %6.1f-%6.1f | %6.1f-%6.1f | %6.1f\n", r, t_read_end, t_set,
               ev_ms(e1, CL_PROFILING_COMMAND_START) - base, ev_ms(e1, CL_PROFILING_COMMAND_END) - base,
               ev_ms(e2, CL_PROFILING_COMMAND_START) - base, ev_ms(e2, CL_PROFILING_COMMAND_END) - base,
               ev_ms(e3, CL_PROFILING_COMMAND_START) - base, ev_ms(e3, CL_PROFILING_COMMAND_END) - base, total);
        clReleaseEvent(e1); clReleaseEvent(e2); clReleaseEvent(e3);
        if (U) clReleaseEvent(U);
    }
    close(fd);
    return 0;
}
