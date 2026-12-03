#!/system/bin/sh
# App latency under 18 streamed layers, messenger stage (2026-10-30). Qwen3-4B Q4_0 + DFlash, GSM8K prompt 1 (decodes past
# EOG with LLAMA_NO_EOG_STOP, checked: varied text, steady 2.6 GB/s), 18 evenly spaced streamed layers, slots 4 + PREFLUSH for
# every streaming condition -- only the reader changes:
#   none   : no LLM
#   res    : all layers resident (decoding, no flash reads)
#   full   : old reader, one O_DIRECT pread per layer
#   win3   : ours, 1 MiB x 3 in-flight window
#   idle   : old reader with the LLM in the IDLE I/O class (ionice -c 3)
#   seq1   : 1 MiB pieces read one at a time (GGML_OPENCL_STREAM_PIECE=1, no window)
# Per block: start the LLM with LLAMA_DECODE_GATE (load + prefill, then hold) -> wait until skin < 40 C -> open the gate ->
# 5 s settle -> 3 x (messenger cold launch, chat-room cold open) during decode -> kill the LLM (by PID).
# Ops: launch = force-stop, drop caches, `am start -W` ConversationList TotalTime; open = drop caches, VIEW
# content://mms-sms/conversations/<id> TotalTime, back. Monotonic op times (ms, /proc/timer_list) are logged so the LLM read
# timeline (GGML_OPENCL_STREAM_TIMELINE, host clock) and round log (LLAMA_ROUND_LOG, wall clock) can be cut to the op windows.
. "$(dirname "$0")/config.sh"
D=$COLA_BIN
T=$COLA_MODEL_4B
F=$COLA_DRAFT_4B
P=$COLA_PROMPTS/eval30/gsm8k/gsm8k_1.txt
O=$COLA_DIR/app18/msg${OTAG}; mkdir -p $O; rm -f $O/*
L18="1,3,5,7,9,11,13,15,17,18,20,22,24,26,28,30,32,34"
# MODEL=8b (env, 2026-10-30): Llama-3.1-8B + DFlash, all 32 layers streamed, slots 3 (its S*), draft budget 9; default 4b as above
CACHE=$COLA_CACHE_4B; SL=4; BUD=15
if [ "${MODEL:-4b}" = 8b ]; then
  T=$COLA_MODEL_8B; F=$COLA_DRAFT_8B
  CACHE=$COLA_CACHE_8B; SL=3; BUD=9
  L18="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31"
fi
PKG=com.android.mms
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
    res)  ;;
    win3) X="GGML_OPENCL_STREAM_INFLIGHT=$COLA_WIN_INFLIGHT GGML_OPENCL_STREAM_PIECE=$COLA_WIN_PIECE" ;;
    idle) IO="ionice -c 3" ;;
    seq1) X="GGML_OPENCL_STREAM_PIECE=1" ;;
  esac
  [ $1 = res ] && S="" || S="GGML_OPENCL_STREAM_XFORM_CACHE=1 GGML_OPENCL_STREAM_CACHE_DIR=$CACHE GGML_OPENCL_STREAM_LAYERS=$L18 GGML_OPENCL_STREAM_SLOTS=$SL GGML_OPENCL_STREAM_PREFLUSH=1 GGML_OPENCL_STREAM_TIMELINE=$O/tl_$1.csv"
  rm -f $O/gate_$1
  cd $D
  $IO env $S $X LLAMA_DRAFT_NUBATCH=32 LLAMA_NO_EOG_STOP=1 LLAMA_ROUND_LOG=1 LLAMA_DECODE_GATE=$O/gate_$1 \
      ./tree_spec_dflash $T $F 99 3000 $BUD 0 0 $P 1 1 1 1 > $O/llm_$1.log 2>&1 &
  LP=$!
  k=0; while [ $k -lt 180 ] && ! grep -q '^PREFILL_DONE' $O/llm_$1.log 2>/dev/null; do sleep 1; k=$((k+1)); done
  echo "$1 pid=$LP ioprio=$(ionice -p $LP 2>&1) prefill_wait=${k}s" >> $O/out.txt
}
op() {   # kind cond i
  wake
  if [ $1 = launch ]; then
    am force-stop $PKG; input keyevent KEYCODE_HOME; sleep 1; drop; a0=$(alive); m0=$(now_ms); w0=$(wall_ms)
    t=$(am start -W -n $PKG/.ui.ConversationList 2>&1 | grep TotalTime | awk '{print $2}')
  else
    drop; a0=$(alive); m0=$(now_ms); w0=$(wall_ms)
    t=$(am start -W -a android.intent.action.VIEW -d content://mms-sms/conversations/$TH -n $PKG/.ui.ComposeMessageActivity 2>&1 | grep TotalTime | awk '{print $2}')
    TH=$((TH + 1)); [ $TH -gt 21 ] && TH=2
  fi
  m1=$(now_ms); w1=$(wall_ms); [ -z "$t" ] && t=NA
  echo "$1,$2,$3,$t,$m0,$m1,$w0,$w1,$a0,$(alive),$(skin)" >> $O/ops.csv
  if [ $1 = open ]; then sleep 1; input keyevent KEYCODE_BACK; fi
  sleep 1
}
block() {   # cond
  [ $1 != none ] && start_llm $1
  cool; echo "block $1 skin=$(skin) hal=$(hal) gpu_cap=$(cat /sys/class/kgsl/kgsl-3d0/thermal_pwrlevel)" >> $O/out.txt
  if [ $1 != none ]; then
    touch $O/gate_$1
    k=0; while [ $k -lt 30 ] && ! grep -q '^DECODE_START' $O/llm_$1.log; do sleep 1; k=$((k+1)); done
    sleep 5
  fi
  for i in $(seq 1 ${N:-3}); do op launch $1 $i; op open $1 $i; done   # N (env): ops per block, default 3
  if [ -n "$LP" ]; then
    echo "$1 alive_at_end=$(alive) rounds_logged=$(grep -c '^RND' $O/llm_$1.log)" >> $O/out.txt
    kill $LP 2>/dev/null; wait $LP 2>/dev/null; LP=""
  fi
  am force-stop $PKG
}
TH=2
echo "kind,cond,i,total_ms,mono0,mono1,wall0,wall1,llm_before,llm_after,skin" > $O/ops.csv
for c in ${CONDS:-none res full win3 idle seq1}; do block $c; done
input keyevent KEYCODE_HOME; input keyevent KEYCODE_SLEEP
echo MSGDONE >> $O/out.txt
