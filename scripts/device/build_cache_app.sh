#!/system/bin/sh
# Builds the Qwen3-4B transformed-weight cache inside the LLM app (APPMODE=1 runs): the app itself streams every target
# layer once (16 tokens) and writes <files>/cache/, as build_cache.sh does for the shell runs. Needs llmapp.apk installed
# and target.gguf, draft.gguf and prompt18.txt in the app's files dir.
# Usage: build_cache_app.sh
AP=cola.llmapp; AF=/data/data/$AP/files
own() { chown $(stat -c %u:%g /data/data/$AP) "$@"; }   # the app's user (its data dir is the app's)
am force-stop $AP
# files copied in by root (adb) belong to root: hand the whole files dir to the app so it can write its log and cache
mkdir -p $AF; own -R $AF
rm -rf $AF/cache; mkdir -p $AF/cache; own $AF/cache
printf '%s\n' GGML_OPENCL_STREAM_XFORM_CACHE=1 "GGML_OPENCL_STREAM_CACHE_DIR=@cache" GGML_OPENCL_STREAM_LAYERS=0-35 \
  GGML_OPENCL_STREAM_SLOTS=4 LLAMA_DRAFT_NUBATCH=32 LLAMA_APP_EXIT=1 "arg @target.gguf" "arg @draft.gguf" "arg 99" "arg 16" \
  "arg 15" "arg 0" "arg 0" "arg @prompt18.txt" "arg 1" "arg 1" "arg 1" "arg 1" "iters 1" > $AF/config.txt
own $AF/config.txt; rm -f $AF/run.log
svc power stayon usb; input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; sleep 2   # the app needs the screen on
am start -n $AP/.LlmActivity > /dev/null
# wait for the run to finish; give up if the log stops growing for 120 s
k=0; last=0; still=0
while [ $k -lt 1800 ] && ! grep -q DFTree $AF/run.log 2>/dev/null; do
  sleep 2; k=$((k+2)); n=$(stat -c %s $AF/run.log 2>/dev/null || echo 0)
  if [ "$n" = "$last" ]; then still=$((still+2)); else still=0; last=$n; fi
  [ $still -ge 120 ] && { echo "FAILED: run.log stopped growing ($(tail -1 $AF/run.log))"; break; }
done
sleep 3; am force-stop $AP
echo "$(grep -m1 'streaming enabled' $AF/run.log) | $(ls -l $AF/cache | awk 'NR>1 {printf "%s %d MB", $NF, $5/1048576}')"
