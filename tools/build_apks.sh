#!/usr/bin/env bash
# Builds the two helper apps used by the app-latency experiments, without Gradle:
#   llmapp.apk     (cola.llmapp)     the harness inside a NativeActivity app + foreground service (APPMODE=1 runs)
#   whisperapp.apk (cola.whisperapp) Whisper model load inside an ordinary app (run_app18.sh wapp)
# and the shell probe whisper-loadtime (run_app18.sh whisper).
# Needs: the Android build of this repo (llama.cpp/build-android-cl, see README), the Android NDK, a JDK (17), Android
# build-tools (aapt2, zipalign, lib/d8.jar, lib/apksigner.jar) and android.jar of platform 34, and for the Whisper parts a
# whisper.cpp tree built for Android as static libraries (build-android/, CPU only).
# Usage (from the repo root):
#   NDK=<ndk> JDK=<jdk> BUILD_TOOLS=<build-tools dir> ANDROID_JAR=<android.jar> [WHISPER=<whisper.cpp dir>] \
#     bash tools/build_apks.sh [out dir, default build-apk]
# Signing uses <out>/debug.ks (created on first use; password "android").
set -eu
: "$NDK" "$JDK" "$BUILD_TOOLS" "$ANDROID_JAR"
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=$(mkdir -p "${1:-build-apk}" && cd "${1:-build-apk}" && pwd)
HOST=$(ls "$NDK/toolchains/llvm/prebuilt" | head -1)
case "$HOST" in windows*) EXT=.cmd; X=.exe;; *) EXT=; X=;; esac
CXX="$NDK/toolchains/llvm/prebuilt/$HOST/bin/aarch64-linux-android31-clang++$EXT"
CC="$NDK/toolchains/llvm/prebuilt/$HOST/bin/aarch64-linux-android31-clang$EXT"
G="$NDK/sources/android/native_app_glue"
LIB="$ROOT/llama.cpp/build-android-cl/bin"
JAVA="$JDK/bin/java$X"
[ -f "$OUT/debug.ks" ] || "$JDK/bin/keytool$X" -genkeypair -keystore "$OUT/debug.ks" -storepass android -keypass android \
  -alias dbg -keyalg RSA -keysize 2048 -validity 3650 -dname "CN=cola" > /dev/null

package() {   # name manifest staging_dir
  local n=$1 m=$2 s=$3
  ( cd "$OUT" && rm -f "$n.base.apk" "$n.aligned.apk" "$n.apk"
    "$BUILD_TOOLS/aapt2$X" link -o "$n.base.apk" --manifest "$m" -I "$ANDROID_JAR"
    ( cd "$s" && python -c "
import os, sys, zipfile
z = zipfile.ZipFile(sys.argv[1], 'a')
for d, _, fs in os.walk('.'):
    for f in sorted(fs):
        p = os.path.relpath(os.path.join(d, f)).replace(os.sep, '/')
        z.write(p, p, compress_type=zipfile.ZIP_DEFLATED)
z.close()" "$OUT/$n.base.apk" )
    "$BUILD_TOOLS/zipalign$X" -f -p 4 "$n.base.apk" "$n.aligned.apk"
    "$JAVA" -jar "$BUILD_TOOLS/lib/apksigner.jar" sign --ks debug.ks --ks-pass pass:android --key-pass pass:android \
      --out "$n.apk" "$n.aligned.apk"
    rm -f "$n.base.apk" "$n.aligned.apk" "$n.apk.idsig" )
  echo "built $OUT/$n.apk"
}

# llmapp: harness (main -> harness_main) + app.cpp + native_app_glue, the runtime libraries next to it, a small dex
# (LlmActivity, LlmService, Dummy; the dex also makes <uses-native-library libOpenCL.so> take effect)
L="$ROOT/tools/llmapp"; W="$OUT/llmapp"; rm -rf "$W"; mkdir -p "$W/apk/lib/arm64-v8a" "$W/cls"
"$CC" -O2 -fPIC -I"$G" -c "$G/android_native_app_glue.c" -o "$W/glue.o"
"$CXX" -O2 -fPIC -std=c++17 -I"$G" -c "$L/app.cpp" -o "$W/app.o"
( cd "$ROOT/llama.cpp" && "$CXX" -O3 -DNDEBUG -fPIC -std=c++17 -Iinclude -Isrc -Iggml/include -I"$ROOT/tools" -Dmain=harness_main \
    -c "$ROOT/tools/tree_spec_dflash.cpp" -o "$W/harness.o" )
"$CXX" -shared -o "$W/apk/lib/arm64-v8a/libllmapp.so" "$W/app.o" "$W/harness.o" "$W/glue.o" -u ANativeActivity_onCreate \
  -L"$LIB" -lllama -lggml -lggml-base -lggml-opencl -landroid -llog -static-libstdc++
for l in libllama.so libggml.so libggml-base.so libggml-cpu.so libggml-opencl.so; do cp "$LIB/$l" "$W/apk/lib/arm64-v8a/"; done
# The S25 runtime is built with OpenMP (cmake default); its libraries then need the NDK's libomp.so next to them.
if grep -qa 'libomp\.so' "$LIB/libggml-base.so"; then
  cp "$(ls "$NDK/toolchains/llvm/prebuilt/$HOST"/lib/clang/*/lib/linux/aarch64/libomp.so | tail -1)" "$W/apk/lib/arm64-v8a/"
fi
"$JDK/bin/javac$X" -source 8 -target 8 -bootclasspath "$ANDROID_JAR" -d "$W/cls" "$L/Dummy.java" "$L/LlmActivity.java" \
  "$L/LlmService.java" 2> "$W/javac.log"
"$JAVA" -cp "$BUILD_TOOLS/lib/d8.jar" com.android.tools.r8.D8 --lib "$ANDROID_JAR" --min-api 31 --output "$W/apk" \
  $(cd "$W/cls" && find . -name '*.class' | sed "s#^\.#$W/cls#")
package llmapp "$L/AndroidManifest.xml" "$W/apk"

# whisperapp + whisper-loadtime: need a whisper.cpp tree with build-android/ (static libwhisper.a + ggml, CPU only)
if [ -n "${WHISPER:-}" ]; then
  WA="$ROOT/tools/whisperapp"; V="$OUT/whisperapp"; rm -rf "$V"; mkdir -p "$V/apk/lib/arm64-v8a"
  WL="$WHISPER/build-android/src/libwhisper.a $WHISPER/build-android/ggml/src/libggml.a $WHISPER/build-android/ggml/src/libggml-cpu.a $WHISPER/build-android/ggml/src/libggml-base.a"
  "$CC" -O2 -fPIC -I"$G" -c "$G/android_native_app_glue.c" -o "$V/glue.o"
  "$CXX" -O2 -fPIC -std=c++17 -I"$WHISPER/include" -I"$WHISPER/ggml/include" -I"$G" -c "$WA/app.cpp" -o "$V/app.o"
  "$CXX" -shared -o "$V/apk/lib/arm64-v8a/libwhisperapp.so" "$V/app.o" "$V/glue.o" -u ANativeActivity_onCreate $WL \
    -landroid -llog -static-libstdc++ -fopenmp -static-openmp
  package whisperapp "$WA/AndroidManifest.xml" "$V/apk"
  "$CXX" -O2 -std=c++17 -I"$WHISPER/include" -I"$WHISPER/ggml/include" "$ROOT/tools/whisper_loadtime.cpp" $WL \
    -static-libstdc++ -fopenmp -static-openmp -o "$OUT/whisper-loadtime"
  echo "built $OUT/whisper-loadtime"
fi
