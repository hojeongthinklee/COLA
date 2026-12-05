# COLA: Co-Optimizing LLM Inference and App Responsiveness

## Demo
While an LLM keeps decoding in the background, the user multitasks in another app (Qwen3-4B, Snapdragon 8 Gen 3 Mobile
HDK). Each video compares the app's latency without LLM, and with background LLM decoding (Baseline vs. Ours).

**Genshin Impact: app launch** [[Download](demo/demo_genshin.mp4)]

https://github.com/user-attachments/assets/e5586857-00d7-4a7f-8032-f529e06d76a1

**SuperTuxKart: race track loading** [[Download](demo/demo_stk_track.mp4)]

https://github.com/user-attachments/assets/bcb40bda-a0c1-4eef-a019-c3f6f5073d39

**Gallery: app launch** [[Download](demo/demo_gallery.mp4)]

https://github.com/user-attachments/assets/778251d7-4f71-48bb-b249-8e4de9917fb9

---

## Steps
[1. Requirements](#1-requirements) → [2. Build](#2-build) → [3. Device setup](#3-device-setup) →
[4. Running the experiments](#4-running-the-experiments)

| Path | Contents |
|---|---|
| `llama.cpp/` | llama.cpp with COLA's flash-backed LLM inference: app-aware weight streaming, flash and GPU coordination, and decoding pipeline optimization. |
| `tools/` | The harness that runs COLA (`tree_spec_dflash.cpp`), and code that supports the experiments: helper apps for the app-latency experiments (`llmapp/`, `whisperapp/`, `whisper_loadtime.cpp`, built by `build_apks.sh`) and flash measurement tools. |
| `scripts/device/` | Experiment scripts that run on the device (`config.sh` holds every device path and setting). |
| `scripts/host/` | Host-side scripts that start the device runs over adb and collect their results, the run lists, and the scripts that turn the results into numbers and figures. |
| `datasets/` | Scripts that generate the evaluation prompts (written to `datasets/prompts/`). |

---

## 1. Requirements

### Device
- **Snapdragon 8 Gen 3 Mobile HDK (SM8650)**: Adreno 750 GPU, UFS storage.
- **Root adb** (`adb root`). The scripts drop the page cache, read kgsl and thermal nodes, and set ftrace events.
- For the **Galaxy S25** (no root), use the `s25` branch. There the page cache is emptied by **rebooting the phone** before
  each cold measurement.

### Host
- Android NDK r29, CMake, Ninja, and the OpenCL headers and ICD loader built for Android
- Python 3 with the packages in `requirements.txt` (`pip install -r requirements.txt`); converting models also needs
  `pip install -r llama.cpp/requirements.txt`
- For the helper apps only: JDK 17, Android build-tools 34 (`aapt2`, `zipalign`, `lib/d8.jar`, `lib/apksigner.jar`) and
  `android.jar` of platform 34. No Gradle or Android Studio is needed.

---

## 2. Build

### 2.1 Runtime libraries
```sh
cd llama.cpp
cmake -S . -B build-android-cl -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-31 \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_OPENCL=ON -DGGML_OPENCL_EMBED_KERNELS=ON -DGGML_OPENCL_USE_ADRENO_KERNELS=ON -DGGML_OPENCL_TARGET_VERSION=300 \
  -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DOpenCL_INCLUDE_DIR=<OpenCL-Headers> -DOpenCL_LIBRARY=<OpenCL-ICD-Loader for Android>/libOpenCL.so
cmake --build build-android-cl --target llama ggml-opencl -j 8
```

### 2.2 Harness
The harness is the LLM program every experiment runs. It loads the target model and its DFlash draft, generates with
speculative decoding, and applies COLA's settings (which layers to stream, streaming slots, read window, transformed-weight
cache) from `GGML_OPENCL_STREAM_*` environment variables, which the experiment scripts set. It logs throughput, round
latency, memory and the timeline of flash reads.
```sh
cd llama.cpp
$NDK/toolchains/llvm/prebuilt/<host>/bin/clang++ --target=aarch64-linux-android31 -O2 -std=c++17 \
  -Iinclude -Isrc -Iggml/include -I../tools ../tools/tree_spec_dflash.cpp \
  -Lbuild-android-cl/bin -lllama -lggml -lggml-base -lggml-opencl -o build-android-cl/bin/tree_spec_dflash
```

### 2.3 Helper apps (app-latency experiments only)
```sh
NDK=<ndk> JDK=<jdk17> BUILD_TOOLS=<build-tools/34.x> ANDROID_JAR=<platforms/android-34/android.jar> \
WHISPER=<whisper.cpp> bash tools/build_apks.sh build-apk
```
This builds `build-apk/llmapp.apk`, `whisperapp.apk` and `whisper-loadtime`.
- **`llmapp`** runs the harness inside an ordinary app as a foreground service. The `APPMODE=1` runs use it, and its
  "LLM Chat" screen (the demo video) streams the answer to a typed prompt. The chat screen reads the same
  `files/config.txt`, which must also set `LLAMA_STREAM_TEXT=@stream.txt` and `LLAMA_ROUND_LOG=1` and pass
  `@prompt_demo.txt` as the prompt.
- **The Whisper parts** need a [whisper.cpp](https://github.com/ggml-org/whisper.cpp) tree built for Android as static,
  CPU-only libraries in `<whisper.cpp>/build-android` (`-DBUILD_SHARED_LIBS=OFF`, same NDK toolchain options as above).
  Leave `WHISPER` unset to build only `llmapp`.

---

## 3. Device setup

Everything lives under one device directory, `COLA_DIR` (default `/data/local/tmp/cola`). The paths below are the
defaults in `scripts/device/config.sh`. Edit that file, or override any `COLA_*` variable, to use other locations.

### 3.1 Binaries and scripts
```sh
adb root
adb shell mkdir -p /data/local/tmp/cola/bin
adb push llama.cpp/build-android-cl/bin/{libllama.so,libggml.so,libggml-base.so,libggml-cpu.so,libggml-opencl.so,tree_spec_dflash} /data/local/tmp/cola/bin/
adb push $NDK/toolchains/llvm/prebuilt/<host>/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so /data/local/tmp/cola/bin/
adb push scripts/device/. /data/local/tmp/cola/
```

### 3.2 Models
Put these in `$COLA_DIR/models/`:

| File | Source |
|---|---|
| `Qwen3-4B-Q4_0.gguf` | [`unsloth/Qwen3-4B-GGUF`](https://huggingface.co/unsloth/Qwen3-4B-GGUF), Q4_0 |
| `Llama-3.1-8B-Instruct-Q4_0.gguf` | [`unsloth/Llama-3.1-8B-Instruct-GGUF`](https://huggingface.co/unsloth/Llama-3.1-8B-Instruct-GGUF), Q4_0 |
| `Qwen3-4B-DFlash-Q4fc16.gguf` | [`z-lab/Qwen3-4B-DFlash-b16`](https://huggingface.co/z-lab/Qwen3-4B-DFlash-b16), converted as below |
| `Llama-3.1-8B-DFlash-Q4fc16.gguf` | [`z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat`](https://huggingface.co/z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat), converted as below |

The DFlash drafts are converted with this repo's converter, which reads the tokenizer from the target model. They are then
quantized to Q4_0, keeping the `fc` projection in f16. `llama-quantize` comes from a build with `-DLLAMA_BUILD_TOOLS=ON`,
for the host or for the device.
```sh
python llama.cpp/convert_hf_to_gguf.py <draft checkpoint> --target-model-dir <target HF dir (tokenizer files)> \
  --outtype f16 --outfile Qwen3-4B-DFlash-f16.gguf
llama-quantize --tensor-type fc=f16 Qwen3-4B-DFlash-f16.gguf Qwen3-4B-DFlash-Q4fc16.gguf Q4_0
```

### 3.3 Prompts
These scripts download [GSM8K](https://huggingface.co/datasets/openai/gsm8k),
[HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) and
[MT-Bench](https://huggingface.co/datasets/HuggingFaceH4/mt_bench_prompts) from Hugging Face and pick the prompts
deterministically (seed 42).
```sh
python datasets/make_eval30.py      # 30 prompts per dataset (MT-Bench: first turn)
python datasets/make_eval10.py      # the first 10 of each (Llama-3.1-8B runs)
adb push datasets/prompts/. /data/local/tmp/cola/prompts/
```

### 3.4 Transformed-weight caches
Every streaming run reads the layers from a cache of pre-transformed weights. Build the cache once per model before any
measured run. It covers COLA, Lever and all other layer-streaming configurations, plus the two FlexInfer-style tensor sets.
```sh
adb shell sh /data/local/tmp/cola/build_cache.sh 4b     # ~1.5 min, ~6.6 GB
adb shell sh /data/local/tmp/cola/build_cache.sh 8b     # ~13.8 GB
```

### 3.5 App data (app-latency experiments only)
- **Gallery:** `bash tools/fetch_test_photos.sh <adb serial>` downloads 100 photos (Lorem Picsum), pushes them to
  `/sdcard/DCIM/LLMBench/` and registers them as one album.
- **Messenger:** `adb shell sh /data/local/tmp/cola/smsfill.sh` inserts 30 conversations × 50 messages. Remove them with
  `content delete --uri content://sms --where "address LIKE '+1555000%'"`.
- **Whisper:**
  - For the shell probe, put `whisper-loadtime` and the `ggml-base.bin` / `ggml-small.bin` models in `$COLA_DIR/whisper/`.
  - For the app, install `whisperapp.apk`, create `/data/data/cola.whisperapp/files/`, copy the model into it, and write its path
    on the first line of `files/config.txt`.
- **SuperTuxKart and Genshin Impact:** install them, start each once, and download the game data. SuperTuxKart also needs
  its track data.
- **`APPMODE=1`:** install `llmapp.apk`, create `/data/data/cola.llmapp/files/` (`adb shell mkdir -p …`), and copy the
  target and draft models (`target.gguf`, `draft.gguf`) and the prompt (`prompt18.txt`) into it. Then let the app build
  its own cache in `files/cache/`: `adb shell sh /data/local/tmp/cola/build_cache_app.sh` (it also hands `files/` to the
  app's user).

> **Screen coordinates.** The app operations tap fixed screen positions and use fixed identifiers, set for the Mobile
> HDK's 2400×1080 landscape screen:
> - the SuperTuxKart menu route in `run_app18.sh` and `run_app18_paced.py`
> - the Genshin Impact taps in `scripts/host/genshin.py`
> - the gallery album id in `run_app18.sh`
> - the timer crop and templates of `stk_timer_ocr.py`
>
> Other devices have other screen sizes and layouts, so set these values for the device in use before running.

---

## 4. Running the experiments

Every script waits until the device has cooled down before each measurement: the Mobile HDK's skin temperature must be
below 40 °C. Device scripts write to `$COLA_DIR/<experiment>/`. Pull a directory into `results/` on the host before
running the matching analysis script.

**Read methods** (`COND` in the app-latency scripts):

| `COND` | Method |
|---|---|
| `none` | no LLM |
| `res` | all layers resident |
| `full` | Default: one pread per layer |
| `idle` | Priority: IDLE I/O class |
| `seq1` | Sequential: 1 MiB pieces, one at a time |
| `win3` | COLA: 1 MiB × 3 in-flight window |

> **W\* on other devices.** The 3 MiB window of `win3` is the W\* we measured on the Mobile HDK. On another device, find
> W\* with the App-Aware Weight Streaming procedure in [4.1](#41-in-flight-window-w). Then set `COLA_WIN_PIECE` (MiB per piece) × `COLA_WIN_INFLIGHT` (pieces in flight) in
> `scripts/device/config.sh`. Every script's COLA condition uses these two values.

### 4.1 In-flight window W\*
```sh
adb shell sh /data/local/tmp/cola/run_pipe_wread.sh wread_k single 1x1 1x2 1x3 1x4 1x6 single
python scripts/host/wread_check.py results/wread_k
```
For the app side, run `run_app18.sh whisper` across window sizes and plot with `plot_wstar_app.py`.

### 4.2 App latency and LLM bandwidth
```sh
adb shell "CONDS='none full idle seq1 win3' sh /data/local/tmp/cola/run_app18.sh gallery 3"   # gallery | whisper | wapp | sstart | track
adb shell "CONDS='none full idle seq1 win3' sh /data/local/tmp/cola/run_app18_msg.sh"         # messenger launch and chat open
python scripts/host/run_app18_paced.py genshin results/app18_genshin 3                          # Genshin Impact, from the host
python scripts/host/run_app18_paced.py track results/app18_track 3                              # SuperTuxKart track load
python scripts/host/app18_summary.py results/<app dir>     # app latency per condition, LLM round latency and bandwidth
python scripts/host/app18_llm_bw.py results/<app dir>      # LLM bandwidth, round latency and tok/s during the operations
```
`MODEL=8b` selects Llama-3.1-8B, and `APPMODE=1` runs the LLM inside `llmapp` instead of a shell process.

### 4.3 Throughput across memory budgets
```sh
bash scripts/host/run_final_list.sh scripts/host/final_runs_4b.txt
EVALSET=eval10 bash scripts/host/run_final_list.sh scripts/host/final_runs_8b.txt
python scripts/host/plot_final.py results/final_4b_8650 Qwen3-4B 4b
python scripts/host/plot_final.py results/final_8b_8650 Llama-3.1-8B 8b
```
Each run list covers COLA, Lever+DFlash, FlexInfer-style AR and the all-resident AR and DFlash baselines. A restarted list
skips the runs already pulled.

---

## License

The code under `llama.cpp/` keeps llama.cpp's MIT license (`llama.cpp/LICENSE`). The datasets and models are
downloaded from their original sources and follow their own licenses.
