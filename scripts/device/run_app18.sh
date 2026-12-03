#!/system/bin/sh
# App latency under 18 streamed layers, one app per call (2026-10-30; same design as run_app18_msg.sh, which did the
# messenger). Usage: run_app18.sh APP [N]   APP = gallery | whisper | sstart | track, N ops per block (default 3).
# Qwen3-4B Q4_0 + DFlash, GSM8K prompt 1 decoding past EOG, 18 evenly spaced streamed layers, slots 4 + PREFLUSH; only the
# reader changes: none (no LLM) / res (all resident) / full (default: one pread per layer) / idle (default + ionice -c 3) /
# seq1 (1 MiB pieces one at a time) / win3 (ours, 1 MiB x 3). One LLM per block: load + prefill, hold on LLAMA_DECODE_GATE,
# cool to skin < 40 C, open the gate, 5 s settle, N ops during decode, then LLAMA_STOP_FILE (clean exit -> complete timeline).
# Ops (each cold: caches dropped right before):
#   gallery: force-stop, `am start -W` into the 100-photo album grid, TotalTime
#   whisper: whisper.cpp whisper-loadtime on ggml-base.bin (141 MiB, buffered reads; WMODEL env picks another file), LOAD_MS
#   sstart : SuperTuxKart cold start home -> main menu, low-res screen recording, analysed on the laptop (scripts/host/game_load_frames.py)
#   track  : SuperTuxKart Black Forest time trial load (tap -> race start), in-race timer read from a screenshot ~12 s after the
#            tap (scripts/host/stk_timer_ocr.py); includes the fixed countdown
# ops.csv: per op the measured value (or a placeholder for the laptop-side ones), monotonic and wall ms around the op, LLM alive.
. "$(dirname "$0")/config.sh"
APP=$1; N=${2:-3}   # OTAG (env): suffix of the output directory, e.g. _b for extra runs
D=$COLA_BIN
T=$COLA_MODEL_4B
F=$COLA_DRAFT_4B
P=$COLA_PROMPTS/eval30/gsm8k/gsm8k_1.txt
W=$COLA_DIR/whisper
O=$COLA_DIR/app18/$APP${OTAG}; mkdir -p $O; rm -f $O/*
L18="1,3,5,7,9,11,13,15,17,18,20,22,24,26,28,30,32,34"
# MODEL=8b (env, 2026-10-30): Llama-3.1-8B + DFlash, all 32 layers streamed, slots 3 (its S*), draft budget 9; default 4b as above
CACHE=${CACHEDIR:-$COLA_CACHE_4B}; SL=4; BUD=15   # CACHEDIR (env, 11-08): another copy of the same cache file
if [ "${MODEL:-4b}" = 8b ]; then
  T=$COLA_MODEL_8B; F=$COLA_DRAFT_8B
  CACHE=$COLA_CACHE_8B; SL=3; BUD=9
  L18="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31"
fi
L18=${LAYERS:-$L18}   # LAYERS (env, 11-10): another streamed-layer list, e.g. 0-35 for the W* sweep with all layers streamed
GP=com.android.gallery3d; GA=$GP/.app.GalleryActivity
URI="content://media/external/images/media?bucketId=-1504688267"
SP=org.supertuxkart.stk; SA=$SP/.SuperTuxKartActivity
export LD_LIBRARY_PATH=$D
skin() { for z in /sys/class/thermal/thermal_zone*; do
  if [ "$(cat $z/type 2>/dev/null)" = skin-msm-therm ]; then cat $z/temp; return; fi; done; }
hal() { dumpsys thermalservice 2>/dev/null | grep -m1 'mName=skin,' | sed 's/.*mValue=\([0-9.]*\).*/\1/'; }
cool() { k=0; while [ $k -lt 600 ]; do t=$(skin); [ -z "$t" ] && return; [ $t -lt 40000 ] && return; sleep 10; k=$((k+10)); done; }
now_ms() { awk '/^now at/{print int($3/1000000); exit}' /proc/timer_list; }
wall_ms() { date +%s%3N; }
drop() { sync; echo 3 > /proc/sys/vm/drop_caches; sleep 2; }
LP=""
alive() { [ -n "$LP" ] && kill -0 $LP 2>/dev/null && echo 1 || echo 0; }
wake() { input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; }
start_llm() {   # cond
  X=""; IO=""
  case $1 in
    win3) X="GGML_OPENCL_STREAM_INFLIGHT=$COLA_WIN_INFLIGHT GGML_OPENCL_STREAM_PIECE=$COLA_WIN_PIECE" ;;
    win2|win4) X="GGML_OPENCL_STREAM_INFLIGHT=${1#win} GGML_OPENCL_STREAM_PIECE=1" ;;   # 11-10: W* sweep (k x 1 MiB)
    idle) IO="ionice -c 3" ;;
    seq1) X="GGML_OPENCL_STREAM_PIECE=1" ;;
  esac
  [ $1 = res ] && S="" || S="GGML_OPENCL_STREAM_XFORM_CACHE=1 GGML_OPENCL_STREAM_CACHE_DIR=$CACHE GGML_OPENCL_STREAM_LAYERS=$L18 GGML_OPENCL_STREAM_SLOTS=$SL GGML_OPENCL_STREAM_PREFLUSH=1 GGML_OPENCL_STREAM_TIMELINE=$O/tl_$1.csv"
  rm -f $O/gate_$1 $O/stop_$1
  cd $D
  $IO env $S $X LLAMA_DRAFT_NUBATCH=32 LLAMA_NO_EOG_STOP=1 LLAMA_ROUND_LOG=1 LLAMA_DECODE_GATE=$O/gate_$1 LLAMA_STOP_FILE=$O/stop_$1 \
      ./tree_spec_dflash $T $F 99 4000 $BUD 0 0 $P 1 1 1 1 > $O/llm_$1.log 2>&1 &
  LP=$!
  k=0; while [ $k -lt 180 ] && ! grep -q '^PREFILL_DONE' $O/llm_$1.log 2>/dev/null; do sleep 1; k=$((k+1)); done
  echo "$1 pid=$LP ioprio=$(ionice -p $LP 2>&1) prefill_wait=${k}s" >> $O/out.txt
}
stop_llm() {   # cond
  touch $O/stop_$1
  k=0; while [ $k -lt 60 ] && kill -0 $LP 2>/dev/null; do sleep 1; k=$((k+1)); done
  kill -0 $LP 2>/dev/null && { echo "$1 did not stop, killed" >> $O/out.txt; kill $LP; }
  wait $LP 2>/dev/null; LP=""
}
# APPMODE=1 (env, 2026-11-08): the LLM runs inside cola.llmapp as a foreground service (rebuilt with the fcnew libraries
# and the current harness) instead of a shell process; same settings, files in the app's own dir (models there are byte
# copies of $T/$F, cache = copy of $CACHE's xform cache, prompt18.txt = $P). 4B only. Checks that the shell-process results
# carry over to an app-hosted LLM (oom_score_adj logged, 200 expected).
if [ "$APPMODE" = 1 ]; then
  AP=cola.llmapp; AF=/data/data/$AP/files
  start_llm() {
    X=""
    case $1 in win3) X="GGML_OPENCL_STREAM_INFLIGHT=$COLA_WIN_INFLIGHT
GGML_OPENCL_STREAM_PIECE=$COLA_WIN_PIECE" ;; seq1) X="GGML_OPENCL_STREAM_PIECE=1" ;;
      idle) X="LLAMA_IOPRIO_IDLE=1" ;; esac   # the app lowers its own I/O class (app.cpp); the shell LLM uses ionice -c 3
    am force-stop $AP; rm -f $AF/gate $AF/stop $AF/pause $AF/run.log $AF/tl.csv; touch $AF/fgs; chmod 666 $AF/fgs
    { [ $1 != res ] && printf '%s\n' GGML_OPENCL_STREAM_XFORM_CACHE=1 "GGML_OPENCL_STREAM_CACHE_DIR=$AF/cache" "GGML_OPENCL_STREAM_LAYERS=$L18" \
        "GGML_OPENCL_STREAM_SLOTS=$SL" GGML_OPENCL_STREAM_PREFLUSH=1 "GGML_OPENCL_STREAM_TIMELINE=$AF/tl.csv"
      [ -n "$X" ] && echo "$X"
      printf '%s\n' LLAMA_DRAFT_NUBATCH=32 LLAMA_NO_EOG_STOP=1 LLAMA_ROUND_LOG=1 "LLAMA_DECODE_GATE=$AF/gate" "LLAMA_STOP_FILE=$AF/stop" \
        "arg $AF/target.gguf" "arg $AF/draft.gguf" "arg 99" "arg 4000" "arg $BUD" "arg 0" "arg 0" "arg $AF/prompt18.txt" \
        "arg 1" "arg 1" "arg 1" "arg 1" "iters 1"; } > $AF/config.txt
    chmod 644 $AF/config.txt
    am start -n $AP/cola.llmapp.LlmActivity > /dev/null
    k=0; while [ $k -lt 180 ] && ! grep -q '^PREFILL_DONE' $AF/run.log 2>/dev/null; do sleep 1; k=$((k+1)); done
    input keyevent KEYCODE_HOME; sleep 3; LP=$(pidof $AP)
    echo "$1 app pid=$LP adj=$(cat /proc/$LP/oom_score_adj) prefill_wait=${k}s ioprio=[$(for t in /proc/$LP/task/*; do ionice -p ${t##*/}; done | sort | uniq -c | tr '\n' ';')]" >> $O/out.txt
    LLMLOG=$AF/run.log
  }
  stop_llm() {
    touch $AF/stop $AF/gate
    k=0; while [ $k -lt 60 ] && ! grep -q '^STOPPED' $AF/run.log; do sleep 1; k=$((k+1)); done
    echo "$1 app adj_end=$(cat /proc/$LP/oom_score_adj 2>/dev/null)" >> $O/out.txt
    cp $AF/run.log $O/llm_$1.log; cp $AF/tl.csv $O/tl_$1.csv 2>/dev/null
    rm -f $AF/fgs; am force-stop $AP; LP=""
  }
  alive() { [ -n "$LP" ] && kill -0 $LP 2>/dev/null && echo 1 || echo 0; }
fi
rec() { screenrecord --time-limit $1 --size 540x1200 --bit-rate 2000000 $O/$2.mp4 & RP=$!; sleep 2; }
op() {   # cond i
  tag=${APP}_$1_$2
  wake
  case $APP in
    gallery)
      am force-stop $GP; input keyevent KEYCODE_HOME; sleep 1; drop; a0=$(alive); m0=$(now_ms); w0=$(wall_ms)
      v=$(am start -W -a android.intent.action.VIEW -t vnd.android.cursor.dir/image -d "$URI" -n $GA 2>&1 | grep TotalTime | awk '{print $2}')
      m1=$(now_ms); w1=$(wall_ms); sleep 1; am force-stop $GP ;;
    whisper)
      drop; a0=$(alive); m0=$(now_ms); w0=$(wall_ms)
      v=$(cd $W && ./whisper-loadtime ${WMODEL:-ggml-base.bin} 2>/dev/null | grep LOAD_MS | awk '{print $2}')
      m1=$(now_ms); w1=$(wall_ms) ;;
    wapp)   # 11-09: the same small-model load inside the Whisper app (tools/whisperapp, model copy in its files dir)
      WP=cola.whisperapp; am force-stop $WP; input keyevent KEYCODE_HOME; sleep 1; drop; logcat -c; a0=$(alive); m0=$(now_ms); w0=$(wall_ms)
      am start -n $WP/android.app.NativeActivity > /dev/null
      k=0; v=""; while [ $k -lt 300 ] && [ -z "$v" ]; do sleep 0.2; v=$(logcat -d -s WHISPERAPP | grep -oE "LOAD_MS [0-9.]+|LOAD_FAIL" | tail -1); k=$((k+1)); done
      m1=$(now_ms); w1=$(wall_ms); v=${v#LOAD_MS }; am force-stop $WP ;;
    sstart)
      am force-stop $SP; input keyevent KEYCODE_HOME; sleep 1; a0=$(alive)
      rec 18 $tag; drop; m0=$(now_ms); w0=$(wall_ms)
      am start -W -n $SA > /dev/null 2>&1
      wait $RP; m1=$(now_ms); w1=$(wall_ms); v=video; am force-stop $SP ;;
    track)
      am force-stop $SP; am start -W -n $SA > /dev/null 2>&1; sleep 15
      input tap 768 640; sleep 3; input tap 2154 908; sleep 3; input tap 520 744; sleep 3; input tap 190 810; sleep 3
      a0=$(alive); drop
      m0=$(now_ms); w0=$(wall_ms); input tap 2004 940; sleep 12
      screencap -p /dev/null   # pulls screencap's own pages back in, so the measured call starts promptly
      ts=$(now_ms); screencap -p $O/$tag.png; m1=$ts; w1=$(wall_ms); v="shot@$ts"
      am force-stop $SP ;;
  esac
  [ -z "$v" ] && v=NA
  echo "$APP,$1,$2,$v,$m0,$m1,$w0,$w1,$a0,$(alive),$(skin)" >> $O/ops.csv
  sleep 1
}
block() {   # cond
  [ $1 != none ] && start_llm $1
  cool; echo "block $1 skin=$(skin) hal=$(hal) gpu_cap=$(cat /sys/class/kgsl/kgsl-3d0/thermal_pwrlevel)" >> $O/out.txt
  if [ $1 != none ]; then
    if [ "$APPMODE" = 1 ]; then GF=$AF/gate; LF=$AF/run.log; else GF=$O/gate_$1; LF=$O/llm_$1.log; fi
    touch $GF
    k=0; while [ $k -lt 30 ] && ! grep -q '^DECODE_START' $LF; do sleep 1; k=$((k+1)); done
    sleep 5
  fi
  for i in $(seq 1 $N); do op $1 $i; done
  if [ -n "$LP" ]; then
    echo "$1 alive_at_end=$(alive) rounds_logged=$(grep -c '^RND' $LF) gpu_cap_end=$(cat /sys/class/kgsl/kgsl-3d0/thermal_pwrlevel)" >> $O/out.txt
    stop_llm $1
  fi
}
echo "kind,cond,i,value,mono0,mono1,wall0,wall1,llm_before,llm_after,skin" > $O/ops.csv
for c in ${CONDS:-none res full idle seq1 win3}; do block $c; done
input keyevent KEYCODE_HOME; input keyevent KEYCODE_SLEEP
echo APPDONE >> $O/out.txt
