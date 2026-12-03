#!/system/bin/sh
# B* prediction on length-matched LongBench (v1) prompts (2026-11-11), Qwen3-4B + DFlash (draft resident), paper procedure per prompt:
#   stage a: res (T_c) and 2 buffers + all 36 layers with timeline (T_f, T_idle)   -> N_hat per prompt (computed on the laptop)
#   stage b: 2 buffers + N_hat layers with timeline (T_gap)                        -> B* = max(2, 1 + floor(T_gap / T_f))
# Prompts prompts/lb_v1/{gov_report_4k_1..4, qasper_8k_1..4}.txt (datasets/make_lb_v1_prompts.py, manifest_v1.tsv).
# n_ctx 4608 (gov_report ~4k) / 8704 (qasper ~8k), 128 tokens, no EOG stop, PREFLUSH, W* reader (3 MiB), no GPU markers.
# Usage: run_bstar_v1_predict.sh a                         -> res + s2 all-layer for the 8 prompts
#        run_bstar_v1_predict.sh b "name:N" ["name:N" ...] -> s2 at N_hat (name = prompt file without .txt)
# Output: $COLA_DIR/bstar/v1predict. skin < 40 C before each run.
. "$(dirname "$0")/config.sh"
D=$COLA_BIN
R=$COLA_DIR/bstar/v1predict; mkdir -p $R
T=$COLA_MODEL_4B
F=$COLA_DRAFT_4B
LB=$COLA_PROMPTS/lb_v1
cd $D
export LD_LIBRARY_PATH=$D LLAMA_DRAFT_NUBATCH=32 LLAMA_NO_EOG_STOP=1
skin() { for z in /sys/class/thermal/thermal_zone*; do
  if [ "$(cat $z/type 2>/dev/null)" = skin-msm-therm ]; then cat $z/temp; return; fi; done; }
cool() { k=0; while [ $k -lt 900 ]; do [ $(skin) -lt 40000 ] && return; sleep 10; k=$((k+10)); done; }
even() { i=0; o=""; while [ $i -lt $1 ]; do o="$o${o:+,}$(( (2*i+1)*36 / (2*$1) ))"; i=$((i+1)); done; echo $o; }
nctx() { case $1 in gov*) echo 4608 ;; *) echo 8704 ;; esac; }
run() { # tag prompt-name layers(none|list)
  cool; t0=$(skin); nc=$(nctx $2)
  ( export LLAMA_NCTX=$nc LLAMA_NCTX_DRAFT=$nc
    if [ "$3" != none ]; then
      export GGML_OPENCL_STREAM_XFORM_CACHE=1 GGML_OPENCL_STREAM_CACHE_DIR=$COLA_CACHE_4B \
             GGML_OPENCL_STREAM_PREFLUSH=1 GGML_OPENCL_STREAM_INFLIGHT=$COLA_WIN_INFLIGHT GGML_OPENCL_STREAM_PIECE=$COLA_WIN_PIECE \
             GGML_OPENCL_STREAM_SLOTS=2 GGML_OPENCL_STREAM_LAYERS="$3" GGML_OPENCL_STREAM_TIMELINE=$R/$1.csv
    fi
    timeout 1800 ./tree_spec_dflash $T $F 99 128 15 0 0 $LB/$2.txt 1 1 1 1 > $R/$1.log 2>&1 )
  echo "$1 rc=$? skin $t0 -> $(skin) | $(grep -m1 '^prompt:' $R/$1.log) | $(grep DFTree $R/$1.log | sed 's/.*ms = //') | $(grep 'phase/round' $R/$1.log | sed 's/ *phase\/round: //') | $(grep -m1 -o 'streaming enabled: [0-9]* layers, [0-9]* slots' $R/$1.log)" >> $R/out.txt
}
if [ "$1" = a ]; then
  rm -f $R/*
  for p in gov_report_4k_1 gov_report_4k_2 gov_report_4k_3 gov_report_4k_4 qasper_8k_1 qasper_8k_2 qasper_8k_3 qasper_8k_4; do
    run ${p}_res $p none
    run ${p}_s2_n36_tl $p 0-35
  done
  echo STAGEADONE >> $R/out.txt
else
  shift
  for a in "$@"; do p=${a%%:*}; n=${a##*:}; run ${p}_s2_n${n}_tl $p $(even $n); done
  echo STAGEBDONE >> $R/out.txt
fi
