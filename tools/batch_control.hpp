#pragma once
// Per-prompt handshake. Model/context initialization occurs only once per process.
// The controller prepares a new output directory and cold gate for EVERY prompt.
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <chrono>
#include <fcntl.h>
#include <unistd.h>

static std::string batch_control;
static size_t batch_index;

static std::string batch_signal(const char * suffix) {
    return batch_control + "/" + std::to_string(batch_index) + suffix;
}
static void batch_touch(const char * suffix) {
    const auto path = batch_signal(suffix);
    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0) { perror(path.c_str()); exit(71); }
    close(fd);
}
static void batch_wait(const char * suffix) {
    const auto path = batch_signal(suffix);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(40);
    while (access(path.c_str(), F_OK) != 0) {
        if (std::chrono::steady_clock::now() >= deadline) {
            fprintf(stderr, "FAIL: batch controller timeout %s\n", path.c_str()); exit(72);
        }
        usleep(100000);
    }
}
static void batch_begin_prompt(size_t index, const std::string & prompt) {
    const char * ctl = getenv("LLAMA_BATCH_CONTROL");
    if (!ctl || !*ctl) { fprintf(stderr, "FAIL: batch control required\n"); exit(73); }
    batch_control = ctl; batch_index = index;
    batch_touch(".ready");
    batch_wait(".start");
    FILE * f = fopen(batch_signal(".case").c_str(), "rb");
    char line[4096];
    if (!f || !fgets(line, sizeof line, f)) { fprintf(stderr, "FAIL: batch case path\n"); exit(74); }
    fclose(f);
    std::string out(line);
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
    if (out.empty() || out.front() != '/') exit(74);
    const std::string log = out + "/run.log", go = out + "/go";
    // A stale gate must never let another prompt start decoding without cooling.
    if (access(go.c_str(), F_OK) == 0) exit(75);
    fflush(nullptr);
    const int fd = open(log.c_str(), O_WRONLY | O_APPEND);
    if (fd < 0 || dup2(fd, STDOUT_FILENO) < 0 || dup2(fd, STDERR_FILENO) < 0) exit(76);
    if (fd > STDERR_FILENO) close(fd);
    setenv("LLAMA_WAIT_FILE", go.c_str(), 1);
    printf("BATCH_PROMPT_BEGIN index=%zu prompt=%s\n", index, prompt.c_str());
    fflush(stdout);
}
static void batch_end_prompt() {
    printf("BATCH_PROMPT_END index=%zu\n", batch_index);
    fflush(nullptr);
    batch_touch(".done");
    // Hold before the next KV reset/prefill until snapshots are durably saved.
    batch_wait(".ack");
}
