// Whisper model load inside a real foreground app (2026-10-21): on launch, time whisper_init_from_file_with_params (open -> all
// tensors read into memory, CPU backend) from an ordinary app process, so the reads come from the foreground app's cgroup
// (blkio/top on the S25 -> Samsung SSG BOOST), unlike a shell probe. Model path: first line of <files>/config.txt, else
// /data/local/tmp/hexlat-s25/ggml-base.bin. Result on logcat, tag WHISPERAPP: "LOAD_MS <ms>" (or "LOAD_FAIL").
#include <android/log.h>
#include <android/native_activity.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>

#include "android_native_app_glue.h"
#include "whisper.h"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "WHISPERAPP", __VA_ARGS__)

void android_main(struct android_app * app) {
    static bool done = false;
    if (!done) {
        done = true;
        std::string model = "/data/local/tmp/hexlat-s25/ggml-base.bin";
        if (FILE * f = fopen((std::string(app->activity->internalDataPath) + "/config.txt").c_str(), "r")) {
            char line[512];
            if (fgets(line, sizeof line, f)) { line[strcspn(line, "\r\n")] = 0; if (line[0]) model = line; }
            fclose(f);
        }
        whisper_context_params cp = whisper_context_default_params();
        cp.use_gpu = false;
        const auto t0 = std::chrono::steady_clock::now();
        whisper_context * ctx = whisper_init_from_file_with_params(model.c_str(), cp);
        const auto t1 = std::chrono::steady_clock::now();
        if (!ctx) LOGI("LOAD_FAIL %s", model.c_str());
        else { LOGI("LOAD_MS %.2f", std::chrono::duration<double, std::milli>(t1 - t0).count()); whisper_free(ctx); }
    }
    while (true) {
        int events;
        struct android_poll_source * src;
        while (ALooper_pollOnce(200, nullptr, &events, (void **) &src) >= 0) {
            if (src) src->process(app, src);
            if (app->destroyRequested) return;
        }
    }
}
