// Model load latency probe (2026-10-16): time whisper_init_from_file_with_params (open -> all tensors read into memory)
// on the CPU backend, then optionally transcribe a 16 kHz mono f32 raw file once to show the model is usable.
// Built against whisper.cpp (static libs, CPU only) as whisper-loadtime; see README.
// Usage: whisper-loadtime <model.bin> [audio.f32] -> "LOAD_MS <ms>" (+ "TEXT ..." when audio is given)
#include "whisper.h"

#include <chrono>
#include <cstdio>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s model.bin [audio.f32]\n", argv[0]); return 1; }
    whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = false;
    const auto t0 = std::chrono::steady_clock::now();
    whisper_context * ctx = whisper_init_from_file_with_params(argv[1], cp);
    const auto t1 = std::chrono::steady_clock::now();
    if (!ctx) { printf("LOAD_FAIL\n"); return 1; }
    printf("LOAD_MS %.2f\n", std::chrono::duration<double, std::milli>(t1 - t0).count());
    if (argc > 2) {
        FILE * f = fopen(argv[2], "rb");
        if (!f) { printf("AUDIO_FAIL\n"); whisper_free(ctx); return 1; }
        std::vector<float> pcm;
        float buf[4096];
        size_t n;
        while ((n = fread(buf, sizeof(float), 4096, f)) > 0) pcm.insert(pcm.end(), buf, buf + n);
        fclose(f);
        whisper_full_params wp = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
        wp.n_threads = 4;
        wp.print_progress = false;
        wp.print_timestamps = false;
        const auto t2 = std::chrono::steady_clock::now();
        if (whisper_full(ctx, wp, pcm.data(), (int) pcm.size()) == 0) {
            const auto t3 = std::chrono::steady_clock::now();
            printf("ASR_MS %.2f\nTEXT", std::chrono::duration<double, std::milli>(t3 - t2).count());
            for (int i = 0; i < whisper_full_n_segments(ctx); i++) printf("%s", whisper_full_get_segment_text(ctx, i));
            printf("\n");
        }
    }
    whisper_free(ctx);
    return 0;
}
