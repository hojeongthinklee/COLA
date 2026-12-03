// Streaming timeline (2026-10-01): GGML_OPENCL_STREAM_TIMELINE=<csv path> records, in host microseconds, every flash read
// of the weight worker and the KV worker, every KV decode kernel's GPU interval (profiling events converted to host time),
// and the main thread's per-layer arrival / wait intervals, so the two resources' idle windows can be seen on one
// Gantt chart (spec/plot_stream_timeline.py). Written once at process exit (and every 4000 entries).
// kinds: wread (weight layer pread), kread (KV layer pread), kdec (KV decode on the GPU), wlay (main thread inside
// ensure of a weight layer: t0 = arrival, t1 = commit issued), klay (same for the KV barrier), graph (graph compute).
static void ggml_cl_tl_flush_atexit();
struct ggml_cl_timeline {
    bool enabled = false, inited = false;
    std::string path;
    std::mutex mtx;
    struct ent { char kind[6]; int layer; int64_t t0, t1; };
    std::vector<ent> v;
    int64_t gpu_off_ns = 0;   // host_us * 1000 = gpu_ns + gpu_off_ns
    void init() {
        if (inited) return; inited = true;
        const char * p = getenv("GGML_OPENCL_STREAM_TIMELINE");
        if (!p) return;
        path = p; enabled = true; v.reserve(1 << 16);
        atexit(ggml_cl_tl_flush_atexit);
    }
    void add(const char * kind, int layer, int64_t t0, int64_t t1) {
        if (!enabled) return;
        ent e; snprintf(e.kind, sizeof e.kind, "%s", kind); e.layer = layer; e.t0 = t0; e.t1 = t1;
        std::lock_guard<std::mutex> lk(mtx);
        v.push_back(e);
        if (v.size() >= 4000) flush_locked();
    }
    void flush() { std::lock_guard<std::mutex> lk(mtx); flush_locked(); }
    void flush_locked() {
        if (!enabled || v.empty()) return;
        FILE * f = fopen(path.c_str(), "a");
        if (!f) return;
        for (auto & e : v) fprintf(f, "%s,%d,%lld,%lld\n", e.kind, e.layer, (long long) e.t0, (long long) e.t1);
        fclose(f); v.clear();
    }
    // calibrate the GPU profiling clock against ggml_time_us using a marker on `q` (profiling-enabled queue)
    void calibrate(cl_command_queue q) {
        if (!enabled) return;
        cl_event ev; if (clEnqueueMarkerWithWaitList(q, 0, NULL, &ev) != CL_SUCCESS) return;
        clWaitForEvents(1, &ev);
        const int64_t host = ggml_time_us();
        cl_ulong end = 0; clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof end, &end, NULL);
        clReleaseEvent(ev);
        gpu_off_ns = host * 1000 - (int64_t) end;
    }
    // GPU-side position markers on a profiling-enabled queue (the main queue needs GGML_OPENCL_STREAM_SUBMITPROF=1):
    // the marker's END is when the GPU reached that point of the queue. mark() enqueues, reap() converts the completed
    // ones (called at graph end). kinds: gw0 = before the weight commit barrier, gk0 = before the KV barrier, gk1 = after it.
    struct pend { char kind[6]; int layer; cl_event ev; };
    std::vector<pend> pending;
    void mark(cl_command_queue q, const char * kind, int layer) {
        if (!enabled) return;
        cl_event ev; if (clEnqueueMarkerWithWaitList(q, 0, NULL, &ev) != CL_SUCCESS) return;
        pend p; snprintf(p.kind, sizeof p.kind, "%s", kind); p.layer = layer; p.ev = ev;
        std::lock_guard<std::mutex> lk(mtx); pending.push_back(p);
    }
    void reap() {
        if (!enabled) return;
        std::vector<pend> keep;
        std::vector<pend> done;
        { std::lock_guard<std::mutex> lk(mtx);
          for (auto & p : pending) { cl_int st = CL_COMPLETE; clGetEventInfo(p.ev, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof st, &st, NULL); (st == CL_COMPLETE ? done : keep).push_back(p); }
          pending.swap(keep); }
        for (auto & p : done) {
            cl_ulong e = 0; if (clGetEventProfilingInfo(p.ev, CL_PROFILING_COMMAND_END, sizeof e, &e, NULL) == CL_SUCCESS && e)
                add(p.kind, p.layer, ((int64_t) e + gpu_off_ns) / 1000, ((int64_t) e + gpu_off_ns) / 1000);
            clReleaseEvent(p.ev);
        }
    }
    void add_gpu(const char * kind, int layer, cl_event ev) {   // ev must be complete, from a profiling queue
        if (!enabled) return;
        cl_ulong s = 0, e = 0;
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof s, &s, NULL);
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof e, &e, NULL);
        add(kind, layer, ((int64_t) s + gpu_off_ns) / 1000, ((int64_t) e + gpu_off_ns) / 1000);
    }
};
static ggml_cl_timeline g_cl_tl;
static void ggml_cl_tl_flush_atexit() { g_cl_tl.flush(); }
