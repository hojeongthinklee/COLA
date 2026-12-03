# COLA: Co-Optimizing LLM Inference and App Responsiveness

This branch runs COLA on a **Galaxy S25** (SM-S931N, Snapdragon 8 Elite, UFS 4.0) **without root**. The Mobile HDK version
is the `main` branch; the runtime, the harness and the experiment designs are the same, and the differences are
listed in [What differs from the Mobile HDK](#what-differs-from-the-mobile-hdk).

**Steps:** [1. Requirements](#1-requirements) → [2. Build](#2-build) → [3. Device setup](#3-device-setup) →
[4. Running the experiments](#4-running-the-experiments)

| Path | Contents |
|---|---|
| `llama.cpp/` | llama.cpp with COLA's flash-backed LLM inference: app-aware weight streaming, flash and GPU coordination, and decoding pipeline optimization. |
| `tools/` | The harness that runs COLA (`tree_spec_dflash.cpp`), the app that hosts it on the phone (`llmapp/`), the Whisper helpers, and the flash probe `ufsk2.cpp`. |
| `scripts/device/` | Scripts that run on the phone for the experiments without an app (`config.sh` holds their defaults; the host scripts pass the values of `config.json`). |
| `scripts/host/` | Host-side scripts that drive the phone over adb, collect the results and turn them into numbers and figures (`config.json` holds every device path and setting they use). |
| `datasets/` | Scripts that generate the evaluation prompts (written to `datasets/prompts/`). |

### What differs from the Mobile HDK

| | Mobile HDK (`main`) | Galaxy S25 (this branch) |
|---|---|---|
| Privileges | root adb | none: `adb shell` user and one debuggable app |
| Cold page cache | `drop_caches` before each operation | **the phone is rebooted before every measured cell** |
| LLM during the app experiments | shell process, or `llmapp` with `APPMODE=1` | always inside `llmapp` as a foreground service; the scripts check that it stays in the background state (`oom_score_adj` 200, blkio `/low`) |
| Experiment control | shell scripts on the device | Python on the host over adb (reboots, screen, taps, screen recording) |
| Temperature gate | sysfs `skin-msm-therm` < 40 °C | thermal HAL skin, 29 °C for the app experiments, 36.5 °C after prefill for the throughput runs |
| COLA read window | 1 MiB × 3 in flight | **1 MiB × 2 in flight** ([4.1](#41-in-flight-window)) |
| 8B target model | `Llama-3.1-8B-Instruct-Q4_0.gguf` | `Llama-3.1-8B-Q4_0-embQ8_0.gguf` (Q4_0 with the embedding tensors in Q8_0) |
| Runtime build | OpenMP off | OpenMP on (cmake default); `libomp.so` is shipped with the binaries |

---

## 1. Requirements

### Device
- **Galaxy S25** with USB debugging enabled and the screen lock removed (the scripts wake the phone after every reboot).
- The phone must keep trusting the host across reboots, because every measured cell reboots it: accept the USB debugging
  dialog with **"Always allow from this computer"**, and turn the authorization timeout off (Developer options →
  "Disable adb authorization timeout", or `adb shell settings put global adb_allowed_connection_time 0`). If a run stops
  with `device unauthorized` after a reboot, this is the reason.
- No root. Tens of GB free: the models and three caches per model under `/data/local/tmp/cola`, and a second copy of
  the models and of one cache per model inside the LLM app's own directory.
- The phone stays connected over USB for the whole run. For the SuperTuxKart and Genshin Impact operations it lies in
  **landscape with the camera end on the right** (`ROTATION_270`); the reference screenshots were taken that way.
  Turn the phone itself, and **turn auto-rotate off**: the two games rotate themselves, while the home screen and the
  other apps must stay in portrait (in landscape the messenger reference no longer matches and the launches read
  longer; the same happens when the rotation is forced with `wm`). The app-latency scripts refuse to start with
  auto-rotate on.

### Host
- Android NDK (r29 or later), CMake, Ninja, and the OpenCL headers and ICD loader built for Android
  ([2.1](#21-runtime-libraries))
- Python 3.11+ with `numpy`, `Pillow` and `matplotlib`; `datasets` and `tokenizers` for the prompt generators;
  `perfetto` only for `trace_check.py`
- `adb`, `cmake` and `ffmpeg` on the PATH (the app operations are timed from screen recordings)
- For the helper apps: JDK 17 or later (we used 21), Android build-tools (`aapt2`, `zipalign`, `lib/d8.jar`,
  `lib/apksigner.jar`) and an `android.jar`. No Gradle or Android Studio is needed.
- On a Windows host whose default code page is not UTF-8, set `PYTHONUTF8=1` for the runtime build (the OpenCL kernels
  are embedded by a Python script that reads them as text).

On a PC without any of the Android parts, the SDK's command-line tools install all of them. Unpack
[platform-tools](https://developer.android.com/tools/releases/platform-tools) (`adb`) and the
[command-line tools](https://developer.android.com/studio#command-line-tools-only) (as `<sdk>/cmdline-tools/latest`)
into one SDK directory, then:
```sh
yes | <sdk>/cmdline-tools/latest/bin/sdkmanager --licenses        # sdkmanager.bat on Windows
<sdk>/cmdline-tools/latest/bin/sdkmanager "ndk;29.0.14206865" "cmake;3.31.6" "build-tools;35.0.1" "platforms;android-34"
```
These are the versions we used, with adb 37.0.1. The CMake package contains Ninja. Put `<sdk>/platform-tools` and
`<sdk>/cmake/3.31.6/bin` on the PATH. The host scripts look for the SDK in `$ANDROID_HOME`, then `$ANDROID_SDK_ROOT`,
then `%LOCALAPPDATA%\Android\Sdk`; without `adb` on the PATH they stop at once.

---

## 2. Build

On Windows run the commands in Git Bash. `bash` can resolve to WSL first (`C:\Windows\System32\bash.exe`, for example
from PowerShell), which is a different environment. `$NDK` is the NDK directory (`<sdk>/ndk/29.0.14206865`); we wrote
it and the other paths given to CMake in the `C:/...` form.

### 2.1 Runtime libraries
The runtime is compiled against the Khronos OpenCL headers and linked against the Khronos ICD loader built for Android:
```sh
git clone --depth 1 https://github.com/KhronosGroup/OpenCL-Headers.git
git clone --depth 1 https://github.com/KhronosGroup/OpenCL-ICD-Loader.git
cmake -S OpenCL-ICD-Loader -B icd-build-android -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-31 \
  -DCMAKE_BUILD_TYPE=Release -DOPENCL_ICD_LOADER_HEADERS_DIR=<dir>/OpenCL-Headers -DBUILD_TESTING=OFF
cmake --build icd-build-android -j 8        # icd-build-android/libOpenCL.so
```
We used OpenCL-Headers `82f6031` and OpenCL-ICD-Loader `d0be526`. This `libOpenCL.so` is needed only to link: neither
`deploy` nor the APK carries it, and the phone's own OpenCL library is the one loaded at run time.

Then the runtime, with `<dir>` the directory of the two clones:
```sh
cd llama.cpp
cmake -S . -B build-android-cl -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-31 \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_OPENCL=ON -DGGML_OPENCL_EMBED_KERNELS=ON -DGGML_OPENCL_USE_ADRENO_KERNELS=ON -DGGML_OPENCL_TARGET_VERSION=300 \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DOpenCL_INCLUDE_DIR=<dir>/OpenCL-Headers -DOpenCL_LIBRARY=<dir>/icd-build-android/libOpenCL.so
cmake --build build-android-cl --target llama ggml-opencl -j 8
```

### 2.2 Harness
The harness is the LLM program every experiment runs. It loads the target model and its DFlash draft, generates with
speculative decoding, and applies COLA's settings (which layers to stream, streaming slots, read window,
transformed-weight cache) from `GGML_OPENCL_STREAM_*` environment variables, which the experiment scripts set. It logs
throughput, round latency, the decode interval and the timeline of flash reads.
```sh
python scripts/host/run_throughput.py build
```
This compiles `tools/tree_spec_dflash.cpp` twice into `llama.cpp/build-android-cl/bin/`: `tree_spec_dflash` (one prompt
per process) and `tree_spec_dflash_batch` (`-DCOLA_BATCH`: several prompts per model load, each released by the host),
and copies the NDK's `libomp.so` next to them. `$NDK` selects the NDK; otherwise the newest one under the Android SDK is
used.

### 2.3 Apps
```sh
NDK=<ndk> JDK=<jdk> BUILD_TOOLS=<build-tools/NN> ANDROID_JAR=<platforms/android-NN/android.jar> \
WHISPER=<whisper.cpp> bash tools/build_apks.sh build-apk
```
This builds `build-apk/llmapp.apk`, `whisperapp.apk` and `whisper-loadtime`.
- **`llmapp`** (`cola.llmapp`) runs the harness inside an ordinary app as a foreground service. Every app-latency
  run on the S25 uses it.
- **The Whisper parts** need a [whisper.cpp](https://github.com/ggml-org/whisper.cpp) tree built for Android as static,
  CPU-only libraries in `<whisper.cpp>/build-android`. Leave `WHISPER` unset to build only `llmapp`.
  ```sh
  cd <whisper.cpp>
  cmake -S . -B build-android -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-31 \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DWHISPER_BUILD_EXAMPLES=OFF -DWHISPER_BUILD_TESTS=OFF
  cmake --build build-android -j 8
  ```
- Every build writes a new `llmapp.apk`. The app-latency scripts compare the installed app with that file, so install
  it again after rebuilding (`adb install -r build-apk/llmapp.apk`).
- The APK is signed with `build-apk/debug.ks`, which the script creates on first use, so every PC signs with its own
  key. Over an `llmapp` installed from another PC's build, `adb install -r` fails with
  `INSTALL_FAILED_UPDATE_INCOMPATIBLE`: run `adb uninstall cola.llmapp` first. That also removes the copies of the
  models and caches inside the app (19 GB on our phone); `run_app_latency.py` copies them again on its next run.

---

## 3. Device setup

Everything lives under one device directory, `/data/local/tmp/cola`, and **`scripts/host/config.json` is the one place
to change a path or a setting**. Its other paths are written as `{cola_dir}/...`, so moving the directory is one line,
and the host scripts start the device scripts with these values (paths, models, draft budgets, clock limits).
`scripts/device/config.sh` keeps the same defaults for a device script started by hand, and the decode gate of the
throughput runs.
Settings of one site (the phone's serial, other paths) go in `scripts/host/config.local.json`, which is merged over
`config.json` and is not committed; with one phone connected the serial is found automatically.

### 3.1 Binaries and scripts
```sh
python scripts/host/run_throughput.py deploy
adb install -r build-apk/llmapp.apk
```
`deploy` pushes the harness binaries, the runtime libraries and `scripts/device/` to the phone and records their
hashes; later runs refuse to start if the phone or the local build differs from that record.

### 3.2 Models
Put these in `/data/local/tmp/cola/models/`:

| File | Source |
|---|---|
| `Qwen3-4B-Q4_0.gguf` | [`unsloth/Qwen3-4B-GGUF`](https://huggingface.co/unsloth/Qwen3-4B-GGUF), Q4_0 |
| `Llama-3.1-8B-Q4_0-embQ8_0.gguf` | Llama-3.1-8B-Instruct, Q4_0 with `token_embd` and `output` in Q8_0, made as below |
| `Qwen3-4B-DFlash-Q4fc16.gguf` | [`z-lab/Qwen3-4B-DFlash-b16`](https://huggingface.co/z-lab/Qwen3-4B-DFlash-b16), converted as below |
| `Llama-3.1-8B-DFlash-Q4fc16.gguf` | [`z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat`](https://huggingface.co/z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat), converted as below |

The DFlash drafts are converted with this repo's converter, which reads the tokenizer from the target model. They are then
quantized to Q4_0, keeping the `fc` projection in f16. `llama-quantize` comes from a build with `-DLLAMA_BUILD_TOOLS=ON`.
```sh
python llama.cpp/convert_hf_to_gguf.py <draft checkpoint> --target-model-dir <target HF dir (tokenizer files)> \
  --outtype f16 --outfile Qwen3-4B-DFlash-f16.gguf
llama-quantize --tensor-type fc=f16 Qwen3-4B-DFlash-f16.gguf Qwen3-4B-DFlash-Q4fc16.gguf Q4_0
```
The 8B target keeps its two vocabulary-sized tensors (`token_embd`, `output`) in Q8_0 and every layer in Q4_0. It is
requantized from a Llama-3.1-8B-Instruct GGUF; ours came from
[`bartowski/Meta-Llama-3.1-8B-Instruct-GGUF`](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF):
```sh
llama-quantize --allow-requantize --token-embedding-type q8_0 --output-tensor-type q8_0 \
  <Llama-3.1-8B-Instruct>.gguf Llama-3.1-8B-Q4_0-embQ8_0.gguf Q4_0
```

### 3.3 Prompts
These scripts download [GSM8K](https://huggingface.co/datasets/openai/gsm8k),
[HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) and
[MT-Bench](https://huggingface.co/datasets/HuggingFaceH4/mt_bench_prompts) from Hugging Face and pick the prompts
deterministically (seed 42).
```sh
python datasets/make_eval30.py      # 30 prompts per dataset (MT-Bench: first turn)
adb push datasets/prompts/. /data/local/tmp/cola/prompts/
```

### 3.4 Transformed-weight caches
Every streaming run reads the layers from a cache of pre-transformed weights. Build the caches once per model before any
measured run: one for layer streaming (COLA, Lever and the app experiments) and the two FlexInfer-style tensor sets.
```sh
python scripts/host/run_throughput.py plan --model 4b --slots 3 --streamed 8 --plan results/throughput/plans/first_4b.json
python scripts/host/run_throughput.py prep --plan results/throughput/plans/first_4b.json
```
(`--model 8b` for Llama-3.1-8B.) The caches are written to `/data/local/tmp/cola/cache/<4b|8b>/<full|flex_ffn|flex_gate_qkv>/`.
After a new build or a change in `scripts/device/`, run `deploy` and then `prep` again.

If `prep` stops with `Rejected cache preparation: ['sampled_decode_clock_cap']`, let the phone cool and run the same
command again; the caches already built are skipped.

### 3.5 App data (app-latency experiments only)
- **LLM app files:** nothing to do. `run_app_latency.py` sets them up in the app's own directory on its first run.
- **Gallery:** `bash tools/fetch_test_photos.sh <adb serial>` downloads 100 photos (Lorem Picsum), pushes them to
  `/sdcard/DCIM/LLMBench/` and registers them as one album. Put the album's bucket id in `apps.gallery` of `config.json`.
- **Messenger (Samsung Messages):** prepare one long conversation by hand and put its `thread_uri` in
  `apps.message_open`. No script sends or inserts messages.
- **Whisper:** put `build-apk/whisper-loadtime` and `ggml-small.bin` (from
  [`ggerganov/whisper.cpp`](https://huggingface.co/ggerganov/whisper.cpp)) in `/data/local/tmp/cola/whisper/` and make
  the program executable (`adb shell chmod 755 /data/local/tmp/cola/whisper/whisper-loadtime`).
- **SuperTuxKart and Genshin Impact:** install them, start each once, and download the game data. SuperTuxKart also
  needs its track data.

Then check what is still missing: `python scripts/host/run_apps.py inspect --model 4b`.

> **Screen references and coordinates.** The SuperTuxKart menu route, the tap positions, the regions compared against
> the reference screenshots (`scripts/host/references/`) and the race-scene model are set in `apps` of `config.json` for
> the S25's 2340×1080 screen and the app versions we used. On another phone or after an app update, bring the app to
> the screen in question and retake the reference with `python scripts/host/run_apps.py calibrate --apps <app>`, then
> adjust the coordinates. The race-scene model of the SuperTuxKart track load (`stk_track_scene_s25_20261110.npz`: the
> frames that count as "race started") was fitted by hand to one recording on our phone; this repository has no tool
> that rebuilds it, so `stk_track` works only with the same screen size, track and game version.

---

## 4. Running the experiments

The S25 throttles its GPU clock when warm, so every script waits for a temperature gate before the measured part and
records the clock caps during it. A fan on the phone shortens the waits considerably. Results are written under
`results/` on the host.

**Read methods** (`--modes` in the app-latency script):

| Mode | Method |
|---|---|
| `none` | no LLM |
| `res` | all layers resident |
| `full` | Default: one pread per layer |
| `idle` | Priority: Default with the IDLE I/O class |
| `seq1` | Sequential: 1 MiB pieces, one at a time |
| `ours` | COLA: 1 MiB × 2 in flight |

> **The window on other devices.** Find the window size with `run_wread.py` and check its effect on other readers with
> `run_seqtest.py` ([4.1](#41-in-flight-window)). Then set `ours` in `scripts/host/config.json` (`inflight`,
> `piece_MiB`); every script takes the window from there.

### 4.1 In-flight window
```sh
python scripts/host/run_wread.py --out results/wread_k                       # LLM side: read bandwidth and tok/s per window
python scripts/host/run_seqtest.py --out results/seq_check --only nostream k1_seq k2_seq --reps 1
python scripts/host/run_seqtest.py --out results/seq_a                       # app side: do other reads wait?
python scripts/host/run_seqtest.py --out results/seq_b --group cause2 --trace
python scripts/host/run_seqtest.py --out results/seq_c --group cause3 --trace
python scripts/host/companion.py results/seq_b
python scripts/host/trace_check.py results/seq_b/r1_00_k2_seq
```
`run_wread.py` is the Mobile HDK's procedure: windowed readers against one pread per layer inside the real LLM, with
98 % of the read bandwidth as the criterion. On the S25 the 1 MiB × 2 window averaged 98.0 % (not every repeat reached
98 %), 1 MiB × 3 to 9 stayed at 94-97 %, and 1 MiB × 1 at 77 %; we use 1 MiB × 2. Every run first waits for the
28 °C skin gate: without a fan, one block of one reader (`--readers k2s1 --blocks 1`, three runs) took about 26
minutes on a phone that started at 33 °C, 17 of them waiting before the first run.

`run_seqtest.py` needs no LLM and no app: one program streams the 8B cache like the runtime's reader while another
issues single 4 KiB reads and times each. It reads the 8B layer cache and the two target models named under `seqtest`
in `config.json`, so build the 8B cache first ([3.4](#34-transformed-weight-caches) with `--model 8b`) or pass any
other multi-GB file with `--stream_file`. Per condition it reports how many of the 4 KiB reads took more than 5 ms and
the stream's read rate.

### 4.2 App latency and LLM bandwidth
```sh
python scripts/host/run_app_latency.py prepare --out results/app1
python scripts/host/run_app_latency.py run --out results/app1 --stage track     # SuperTuxKart track load
python scripts/host/run_app_latency.py run --out results/app1 --stage pilot     # every other app, once
python scripts/host/run_app_latency.py run --out results/app1 --stage final     # everything, three repetitions
python scripts/host/run_app_latency.py report --out results/app1
```
Apps: `stk_track`, `stk_start`, `message_launch`, `message_open`, `gallery`, `whisper`, `genshin`; models: Qwen3-4B
(18 of 36 layers streamed) and Llama-3.1-8B (all 32), 3 slots. To run a selection instead, pass it to `prepare` and use
the `check` stage:
```sh
python scripts/host/run_app_latency.py prepare --out results/app_check --apps gallery whisper --models 4b --modes none full ours
python scripts/host/run_app_latency.py run --out results/app_check --stage check
```
Each cell is one read method × one app operation: reboot, 60 s, load and prefill the LLM in `llmapp`, cool with the
screen off to 29 °C skin, start decoding, 5 s, the app operation. Cells are not repeated: a cell with a GPU clock cap
during decode is kept and flagged, and a cell that fails a check stops the stage (`run --keep-going` records it and
goes on to the next cell). Per cell the scripts report the app latency,
the LLM round latency and the LLM's logical read rate (decimal GB/s); `final` also writes
`<model>_mean_three_metrics.png`. `<out>/STOP_AFTER_CURRENT` stops after the running cell.

The two LLM numbers of a cell cover its decode window, not only the app operation: from the start of decoding (5 s
before the operation) to the end of the measurement, which for the operations timed from a screen recording
(`stk_start`, `message_open`) includes the rest of the recording. `stk_track` is the exception: its read rate is taken
from the tap to the first race frame, and its round latency from the start of decoding to that frame. Compare a
method with Default within one app, not the absolute numbers across apps.

Checks that fail a cell, and what to do:
- **Launch was not COLD** (`message_launch`, `gallery`): the system started the app's process on its own between the
  preparation and the measurement, which happens when the cooling wait is long. Run the cell again; a fan helps.
- **Recording does not cover the pre/post window** (`stk_start`, `stk_track`): the screen recording did not bracket the
  operation. Seen when the display rotation was forced; see the device requirements.
- **Reference not reached** (`genshin`, `stk_*`): the app is not on the expected screen. Genshin Impact sometimes asks
  to log in again; SuperTuxKart's reference is not reached when the phone lies the other way round (`ROTATION_90`).
- **`<out>/<stage>` already exists**: a stage runs once per `--out`, also after a failed cell. Start again with a new
  `--out`: `prepare`, then `run`.
- **Phone did not come back within 300 s after the reboot**: the message shows what `adb devices` reports. Seen once,
  on a Windows host: the phone had booted, but adb listed it as `offline` without a serial, and restarting the adb
  server did not help. Reconnect the USB cable, remove `campaign.lock` (next item) and start again.
- **`campaign.lock` on the phone**: a run that lost the phone (cable, adb authorization) cannot remove its lock. If no
  other run is active: `adb shell rm -r /data/local/tmp/cola/campaign.lock`.

### 4.3 Throughput across memory budgets
```sh
python scripts/host/run_throughput.py curve --model 4b --slots 3 --streamed 6 7 8 10 12 16 20 24 28 32 36 --datasets gsm8k humaneval mtbench --count 30
python scripts/host/run_throughput.py curve --model 8b --slots 3 --streamed 5 6 7 8 12 16 20 24 28 32 --datasets gsm8k humaneval mtbench --count 10
python scripts/host/plot_throughput.py
```
Each `--streamed` value is one memory budget and covers COLA, Lever+DFlash, FlexInfer-style AR and the all-resident AR
and DFlash baselines (the last three are measured once and shared). The model is loaded once per method and dataset;
every prompt is prefilled, waits for the decode gate and decodes 128 tokens. A run is accepted only if its tokens equal
the all-resident run of the same mode. A restarted command continues after the accepted runs.

---

## License

The code under `llama.cpp/` keeps llama.cpp's MIT license (`llama.cpp/LICENSE`). The datasets and models are
downloaded from their original sources and follow their own licenses.
