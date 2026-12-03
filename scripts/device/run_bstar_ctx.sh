#!/system/bin/sh
# B* by context length on LongBench-E prompts (2026-11-11), Qwen3-4B + DFlash (draft resident), the paper's procedure:
#   stage a: res (T_c) and 2 slots + all 36 layers streamed with timeline (T_f, T_idle)   -> N_hat = floor((T_c - T_idle) / T_f)
#   stage b: 2 slots + N_hat layers with timeline (T_gap near the transition)             -> B* = max(2, 1 + floor(T_gap / T_f))
# Prompts: prompts/lb/gov_report_3k.txt (~3.5k tokens, n_ctx 4096), prompts/lb/qasper.txt (~7k tokens, n_ctx 8192). 128 tokens, no EOG stop
# (qasper answers end in ~9 rounds otherwise), PREFLUSH, W* reader (3 MiB), no GPU markers. skin < 40 C before each run.
# Usage: run_bstar_ctx.sh a            -> res + s2 all-layer for both prompts
#        run_bstar_ctx.sh b NG NQ      -> s2 at N_hat (gov_report NG layers, qasper NQ layers)
# Output: $COLA_DIR/bstar/ctx
. "$(dirname "$0")/config.sh"
D=$COLA_BIN
R=$COLA_DIR/bstar/ctx; mkdir -p $R
T=$COLA_MODEL_4B
F=$COLA_DRAFT_4B
LB=$COLA_PROMPTS/lb
cd $D
export LD_LIBRARY_PATH=$D LLAMA_DRAFT_NUBATCH=32 LLAMA_NO_EOG_STOP=1
skin() { for z in /sys/class/thermal/thermal_zone*; do
  if [ "$(cat $z/type 2>/dev/null)" = skin-msm-therm ]; then cat $z/temp; return; fi; done; }
cool() { k=0; while [ $k -lt 900 ]; do [ $(skin) -lt 40000 ] && return; sleep 10; k=$((k+10)); done; }
even() { i=0; o=""; while [ $i -lt $1 ]; do o="$o${o:+,}$(( (2*i+1)*36 / (2*$1) ))"; i=$((i+1)); done; echo $o; }
run() { # tag prompt nctx layers(none|list)
  cool; t0=$(skin)
  ( export LLAMA_NCTX=$3 LLAMA_NCTX_DRAFT=$3
    if [ "$4" != none ]; then
      export GGML_OPENCL_STREAM_XFORM_CACHE=1 GGML_OPENCL_STREAM_CACHE_DIR=$COLA_CACHE_4B \
             GGML_OPENCL_STREAM_PREFLUSH=1 GGML_OPENCL_STREAM_INFLIGHT=$COLA_WIN_INFLIGHT GGML_OPENCL_STREAM_PIECE=$COLA_WIN_PIECE \
             GGML_OPENCL_STREAM_SLOTS=2 GGML_OPENCL_STREAM_LAYERS="$4" GGML_OPENCL_STREAM_TIMELINE=$R/$1.csv
    fi
    timeout 1800 ./tree_spec_dflash $T $F 99 128 15 0 0 $2 1 1 1 1 > $R/$1.log 2>&1 )
  echo "$1 rc=$? skin $t0 -> $(skin) | $(grep -m1 '^prompt:' $R/$1.log) | $(grep DFTree $R/$1.log | sed 's/.*ms = //') | $(grep 'phase/round' $R/$1.log | sed 's/ *phase\/round: //') | $(grep -m1 -o 'streaming enabled: [0-9]* layers, [0-9]* slots' $R/$1.log)" >> $R/out.txt
}
if [ "$1" = a ]; then
  rm -f $R/*
  run gov_res $LB/gov_report_3k.txt 4096 none
  run gov_s2_n36_tl $LB/gov_report_3k.txt 4096 0-35
  run qas_res $LB/qasper.txt 8192 none
  run qas_s2_n36_tl $LB/qasper.txt 8192 0-35
  echo STAGEADONE >> $R/out.txt
else
  run gov_s2_n$2_tl $LB/gov_report_3k.txt 4096 $(even $2)
  run qas_s2_n$3_tl $LB/qasper.txt 8192 $(even $3)
  echo STAGEBDONE >> $R/out.txt
fi
