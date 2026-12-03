// LLM-as-an-app (2026-10-20): runs the DFlash harness (spec/tools/tree_spec_dflash.cpp, its main() renamed harness_main) inside
// a NativeActivity so the process is registered with ActivityManager and therefore visible to lmkd (an adb-launched process
// inherits adj -1000 and is never a kill candidate). Config: <files>/config.txt, one item per line:
//   KEY=VALUE        environment variable (GGML_OPENCL_STREAM_*, LLAMA_AR_ONLY, ...), set before the harness runs
//   arg <value>      harness argument, in order (argv[1..])
//   iters <n>        how many harness runs back to back (default 1000, i.e. until killed)
// Paths in config are relative to the app's files dir unless absolute. Harness stdout/stderr go to <files>/run.log (appended).
// Logcat tag LLMAPP: a heartbeat every second (pid, run index, MemAvailable, own VmRSS) and every low-memory callback.
#include <android/log.h>
#include <android/native_activity.h>
#include <android/window.h>
#include <pthread.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "android_native_app_glue.h"

#define TAG "LLMAPP"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)

int harness_main(int argc, char ** argv);

// Memory callbacks from LlmActivity.java: count of pressure signals mzCache reacts to (every onTrimMemory level except
// UI_HIDDEN = 20, plus onLowMemory = -1). The harness polls llmapp_trim_events() each round.
#include <jni.h>
#include <atomic>
static std::atomic<int> g_trim_events{0};
extern "C" JNIEXPORT void JNICALL Java_cola_llmapp_LlmActivity_nativeTrim(JNIEnv *, jclass, jint level) {
    if (level != 20) g_trim_events++;
}
extern "C" int llmapp_trim_events() { return g_trim_events.load(); }

static std::string g_files;
static volatile int g_run = 0;
static volatile int g_done = 0;

static long read_kb(const char * path, const char * key) {
    FILE * f = fopen(path, "r");
    if (!f) return -1;
    char line[256];
    long v = -1;
    const size_t kl = strlen(key);
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, key, kl) == 0) { v = atol(line + kl); break; }
    }
    fclose(f);
    return v;
}

// Which memory-pressure sources can an ordinary app (untrusted_app) read? Logged once at start, tag LLMAPP_PROBE: for each
// path whether open/read works (errno otherwise) and its first line; and whether a PSI trigger can be registered (needs write).
#include <cerrno>
#include <fcntl.h>
#include <poll.h>
static void probe_sources() {
    const std::string pid = std::to_string(getpid()), uid = std::to_string(getuid());
    const std::vector<std::string> paths = {
        "/proc/meminfo", "/proc/vmstat", "/proc/zoneinfo", "/proc/pressure/memory", "/proc/pressure/cpu", "/proc/pressure/io",
        "/proc/swaps", "/proc/loadavg", "/sys/block/zram0/mm_stat", "/sys/class/kgsl/kgsl/page_alloc",
        "/sys/devices/virtual/kgsl/kgsl/proc/" + pid + "/gpumem_mapped", "/sys/fs/cgroup/memory.pressure",
        "/sys/fs/cgroup/uid_" + uid + "/pid_" + pid + "/memory.pressure", "/sys/fs/cgroup/uid_" + uid + "/memory.pressure",
        "/dev/memcg/memory.pressure_level", "/proc/self/oom_score_adj", "/proc/self/status"};
    for (const auto & p : paths) {
        FILE * f = fopen(p.c_str(), "r");
        if (!f) { LOGI("PROBE %s : open FAIL errno=%d (%s)", p.c_str(), errno, strerror(errno)); continue; }
        char line[256] = {0};
        if (!fgets(line, sizeof line, f)) { LOGI("PROBE %s : read FAIL errno=%d (%s)", p.c_str(), errno, strerror(errno)); fclose(f); continue; }
        fclose(f);
        line[strcspn(line, "\n")] = 0;
        LOGI("PROBE %s : OK | %s", p.c_str(), line);
    }
    // PSI trigger: write "some <stall_us> <window_us>" and poll for POLLPRI (how lmkd itself is woken).
    int fd = open("/proc/pressure/memory", O_RDWR | O_NONBLOCK);
    if (fd < 0) { LOGI("PROBE psi-trigger : open rw FAIL errno=%d (%s)", errno, strerror(errno)); return; }
    const char * trig = "some 150000 1000000";
    if (write(fd, trig, strlen(trig) + 1) < 0) LOGI("PROBE psi-trigger : write FAIL errno=%d (%s)", errno, strerror(errno));
    else LOGI("PROBE psi-trigger : OK (registered)");
    close(fd);
}

static void * heartbeat(void *) {
    while (!g_done) {
        LOGI("HB pid=%d run=%d memavail_kb=%ld vmrss_kb=%ld", getpid(), g_run,
             read_kb("/proc/meminfo", "MemAvailable:"), read_kb("/proc/self/status", "VmRSS:"));
        sleep(1);
    }
    return nullptr;
}

static void * worker(void *) {
    std::vector<std::string> args = {"harness"};
    int iters = 1000;
    FILE * cf = fopen((g_files + "/config.txt").c_str(), "r");
    if (!cf) { LOGI("no config.txt in %s", g_files.c_str()); g_done = 1; return nullptr; }
    char line[4096];
    while (fgets(line, sizeof line, cf)) {
        line[strcspn(line, "\r\n")] = 0;
        if (!line[0] || line[0] == '#') continue;
        if (strncmp(line, "arg ", 4) == 0) {
            std::string a = line + 4;
            if (a.size() > 2 && a[0] == '@') a = g_files + "/" + a.substr(1);   // @name -> files dir path
            args.push_back(a);
        } else if (strncmp(line, "iters ", 6) == 0) {
            iters = atoi(line + 6);
        } else if (char * eq = strchr(line, '=')) {
            *eq = 0;
            std::string v = eq + 1;
            if (v.size() > 1 && v[0] == '@') v = g_files + "/" + v.substr(1);
            setenv(line, v.c_str(), 1);
            LOGI("env %s=%s", line, v.c_str());
        }
    }
    fclose(cf);
    freopen((g_files + "/run.log").c_str(), "a", stdout);
    freopen((g_files + "/run.log").c_str(), "a", stderr);
    setvbuf(stdout, nullptr, _IOLBF, 0);
    // LLAMA_IOPRIO_IDLE=1 (config, 2026-11-08): the app's counterpart of launching the shell harness under `ionice -c 3`.
    // Sets this (harness) thread to the IDLE I/O class before the harness starts; threads it creates (the streaming reader
    // among them) inherit it. Lowering one's own I/O priority needs no privilege.
    if (getenv("LLAMA_IOPRIO_IDLE")) {
        const long rc = syscall(__NR_ioprio_set, 1 /* IOPRIO_WHO_PROCESS */, 0, 3 << 13 /* IOPRIO_CLASS_IDLE */);
        printf("IOPRIO_IDLE rc=%ld errno=%d\n", rc, rc ? errno : 0);
        LOGI("ioprio_set idle rc=%ld errno=%d", rc, rc ? errno : 0);
    }
    std::vector<char *> argv;
    for (auto & a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    for (int i = 1; i <= iters; i++) {
        g_run = i;
        printf("=== LLMAPP run %d pid %d\n", i, getpid());
        LOGI("run %d start", i);
        const int rc = harness_main((int) args.size(), argv.data());
        LOGI("run %d end rc=%d", i, rc);
        fflush(stdout);
    }
    g_done = 1;
    // LLAMA_APP_EXIT=1 (config, 2026-11-08): leave the process after the runs, so atexit handlers run (the stream timeline,
    // GGML_OPENCL_STREAM_TIMELINE, is written in chunks of 4000 entries and the rest at exit; a force-stop loses it)
    if (getenv("LLAMA_APP_EXIT")) {
        LOGI("exit after %d run(s)", iters);
        exit(0);
    }
    return nullptr;
}

// Demo chat screen (ChatActivity.java): starts the same harness worker in this process, without the NativeActivity, after
// the activity has written the user's prompt into the files dir. Once per process.
extern "C" JNIEXPORT void JNICALL Java_cola_llmapp_ChatActivity_nativeStart(JNIEnv * env, jclass, jstring files) {
    static bool started = false;
    if (started) return;
    started = true;
    const char * s = env->GetStringUTFChars(files, nullptr);
    g_files = s;
    env->ReleaseStringUTFChars(files, s);
    pthread_t th;
    pthread_create(&th, nullptr, worker, nullptr);
    pthread_detach(th);
    LOGI("chat: worker started in %s", g_files.c_str());
}

static void on_cmd(struct android_app *, int32_t cmd) {
    if (cmd == APP_CMD_LOW_MEMORY) LOGI("APP_CMD_LOW_MEMORY memavail_kb=%ld", read_kb("/proc/meminfo", "MemAvailable:"));
    if (cmd == APP_CMD_PAUSE) LOGI("APP_CMD_PAUSE");
    if (cmd == APP_CMD_RESUME) LOGI("APP_CMD_RESUME");
    if (cmd == APP_CMD_STOP) LOGI("APP_CMD_STOP");
}

void android_main(struct android_app * app) {
    g_files = app->activity->internalDataPath;
    app->onAppCmd = on_cmd;
    ANativeActivity_setWindowFlags(app->activity, AWINDOW_FLAG_KEEP_SCREEN_ON, 0);
    static bool started = false;
    if (!started) {
        started = true;
        probe_sources();
        pthread_t th, hb;
        pthread_create(&hb, nullptr, heartbeat, nullptr);
        pthread_create(&th, nullptr, worker, nullptr);
        pthread_detach(hb);
        pthread_detach(th);
    }
    while (true) {
        int events;
        struct android_poll_source * src;
        while (ALooper_pollOnce(200, nullptr, &events, (void **) &src) >= 0) {
            if (src) src->process(app, src);
            if (app->destroyRequested) { LOGI("destroyRequested"); return; }
        }
    }
}
