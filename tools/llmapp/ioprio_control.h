// Optional per-worker I/O priority, applied before harness_main creates readers.
// Audit goes to logcat's memory buffer, not a periodically written UFS file.
#pragma once
#include <cerrno>
#include <dirent.h>
#include <map>
#include <sys/syscall.h>
#include <time.h>

static long long ioprio_mono_us() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long) ts.tv_sec * 1000000 + ts.tv_nsec / 1000;
}

static bool configure_worker_ioprio() {
    const bool idle = getenv("LLAMA_IOPRIO_IDLE") != nullptr;
    int set_rc = 0, set_errno = 0;
    if (idle) {
        errno = 0;
        set_rc = (int) syscall(__NR_ioprio_set, 1 /* WHO_PROCESS */, 0, 3 << 13);
        set_errno = set_rc < 0 ? errno : 0;
    }
    errno = 0;
    const int raw = (int) syscall(__NR_ioprio_get, 1, 0);
    const int get_errno = raw < 0 ? errno : 0;
    const int cls = raw < 0 ? -1 : raw >> 13;
    const int tid = (int) syscall(__NR_gettid);
    const char * mode = idle ? "idle" : "default";
    LOGI("IOPRIO_CONFIG mode=%s tid=%d attempted=%d set_rc=%d set_errno=%d raw=%d class=%d get_errno=%d",
         mode, tid, idle, set_rc, set_errno, raw, cls, get_errno);
    printf("IOPRIO_CONFIG mode=%s tid=%d attempted=%d set_rc=%d set_errno=%d raw=%d class=%d get_errno=%d\n",
           mode, tid, idle, set_rc, set_errno, raw, cls, get_errno);
    // Never silently run an IDLE trial with a failed or mismatched setting.
    return raw >= 0 && (!idle || (set_rc == 0 && cls == 3));
}

static void audit_thread_ioprio() {
    if (!getenv("LLAMA_IOPRIO_AUDIT")) return;
    static std::map<int, unsigned long long> previous;
    std::map<int, unsigned long long> next;
    DIR * dir = opendir("/proc/self/task");
    if (!dir) {
        LOGI("IOPRIO_AUDIT_ERROR errno=%d", errno);
        return;
    }
    const long long mono = ioprio_mono_us();
    while (dirent * entry = readdir(dir)) {
        const int tid = atoi(entry->d_name);
        if (tid <= 0) continue;
        char path[128], name[64] = "unknown";
        snprintf(path, sizeof(path), "/proc/self/task/%d/comm", tid);
        if (FILE * f = fopen(path, "r")) {
            if (fgets(name, sizeof(name), f)) {
                for (char * p = name; *p; ++p)
                    if (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') *p = '_';
            }
            fclose(f);
        }
        bool readable = false;
        unsigned long long bytes = 0;
        snprintf(path, sizeof(path), "/proc/self/task/%d/io", tid);
        if (FILE * f = fopen(path, "r")) {
            char line[256];
            while (fgets(line, sizeof(line), f)) {
                if (sscanf(line, "read_bytes: %llu", &bytes) == 1) {
                    readable = true;
                    break;
                }
            }
            fclose(f);
        }
        const auto before = previous.find(tid);
        const bool delta_valid = readable && before != previous.end() && bytes >= before->second;
        const auto delta = delta_valid ? bytes - before->second : 0;
        if (readable) next[tid] = bytes;
        errno = 0;
        const int raw = (int) syscall(__NR_ioprio_get, 1, tid);
        const int err = raw < 0 ? errno : 0;
        LOGI("IOPRIO_THREAD mono_us=%lld pid=%d tid=%d name=%s raw=%d class=%d error=%d io_readable=%d delta_valid=%d read_bytes=%llu read_bytes_delta=%llu",
             mono, getpid(), tid, name, raw, raw < 0 ? -1 : raw >> 13, err,
             readable, delta_valid, bytes, delta);
    }
    closedir(dir);
    previous.swap(next);
}
