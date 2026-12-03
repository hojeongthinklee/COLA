#!/system/bin/sh
# LLM side of the laptop-driven 18-layer app runs (2026-10-30; same LLM as run_app18.sh).
#   llm18.sh start COND DIR   load + prefill, hold on DIR/gate_COND (LLAMA_DECODE_GATE); prints the PID once PREFILL_DONE
#   llm18.sh go COND DIR      open the gate (decode starts)
#   llm18.sh pause|resume COND DIR   LLAMA_PAUSE_FILE: hold before the next round (weights and KV stay), or continue
#   llm18.sh stop COND DIR    LLAMA_STOP_FILE: clean exit after the current round (complete timeline), kill after 60 s
# COND: res (all resident) / full (one pread per layer) / idle (full + ionice -c 3) / seq1 (1 MiB pieces one at a time) /
# win3 (ours, 1 MiB x 3). 18 evenly spaced streamed layers, slots 4 + PREFLUSH, GSM8K prompt 1 decoding past EOG.
. "$(dirname "$0")/config.sh"
cmd=$1; c=$2; O=$3; mkdir -p $O
D=$COLA_BIN
T=$COLA_MODEL_4B
F=$COLA_DRAFT_4B
P=$COLA_PROMPTS/eval30/gsm8k/gsm8k_1.txt
L18="1,3,5,7,9,11,13,15,17,18,20,22,24,26,28,30,32,34"
# MODEL=8b (env, 2026-10-30): Llama-3.1-8B + DFlash, all 32 layers streamed, slots 3 (its S*), draft budget 9; default 4b as above
CACHE=$COLA_CACHE_4B; SL=4; BUD=15
if [ "${MODEL:-4b}" = 8b ]; then
  T=$COLA_MODEL_8B; F=$COLA_DRAFT_8B
  CACHE=$COLA_CACHE_8B; SL=3; BUD=9
  L18="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31"
fi
case $cmd in
  start)
    X=""; IO=""
    case $c in
      win3) X="GGML_OPENCL_STREAM_INFLIGHT=$COLA_WIN_INFLIGHT GGML_OPENCL_STREAM_PIECE=$COLA_WIN_PIECE" ;;
      idle) IO="ionice -c 3" ;;
      seq1) X="GGML_OPENCL_STREAM_PIECE=1" ;;
    esac
    [ $c = res ] && S="" || S="GGML_OPENCL_STREAM_XFORM_CACHE=1 GGML_OPENCL_STREAM_CACHE_DIR=$CACHE GGML_OPENCL_STREAM_LAYERS=$L18 GGML_OPENCL_STREAM_SLOTS=$SL GGML_OPENCL_STREAM_PREFLUSH=1 GGML_OPENCL_STREAM_TIMELINE=$O/tl_$c.csv"
    rm -f $O/gate_$c $O/stop_$c $O/pause_$c $O/tl_$c.csv
    cd $D
    LD_LIBRARY_PATH=$D nohup $IO env $S $X LLAMA_DRAFT_NUBATCH=32 LLAMA_NO_EOG_STOP=1 LLAMA_ROUND_LOG=1 LLAMA_DECODE_GATE=$O/gate_$c \
        LLAMA_STOP_FILE=$O/stop_$c LLAMA_PAUSE_FILE=$O/pause_$c \
        ./tree_spec_dflash $T $F 99 4000 $BUD 0 0 $P 1 1 1 1 > $O/llm_$c.log 2>&1 < /dev/null &
    echo $! > $O/pid_$c
    k=0; while [ $k -lt 180 ] && ! grep -q '^PREFILL_DONE' $O/llm_$c.log 2>/dev/null; do sleep 1; k=$((k+1)); done
    echo "pid=$(cat $O/pid_$c) prefill_wait=${k}s ioprio=$(ionice -p $(cat $O/pid_$c) 2>&1)" ;;
  go)     touch $O/gate_$c ;;
  pause)  touch $O/pause_$c ;;
  resume) rm -f $O/pause_$c ;;
  stop)
    rm -f $O/pause_$c; touch $O/stop_$c $O/gate_$c; p=$(cat $O/pid_$c)   # gate too: an LLM still held at the gate exits at once
    k=0; while [ $k -lt 60 ] && kill -0 $p 2>/dev/null; do sleep 1; k=$((k+1)); done
    kill -0 $p 2>/dev/null && { kill $p; echo killed; } || echo stopped ;;
  alive)  kill -0 $(cat $O/pid_$c) 2>/dev/null && echo 1 || echo 0 ;;
esac
