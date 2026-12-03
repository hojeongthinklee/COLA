#!/system/bin/sh
# B* same-memory sweep over length-matched LongBench (v1) prompts (2026-11-11), Qwen3-4B + DFlash (draft resident), multi-prompt
# mode (one model load per configuration, every prompt of the list in turn, per-prompt wait until skin < 40 C, max 300 s).
# Memory as the single LongBench-E sweeps, so the five prompts of a task share every configuration:
#   gov_report ~4k: B5 + 15 layers -> "2 12" "3 13" "4 14" "5 15" "6 16" "7 17"   (n_ctx 4608)
#   qasper ~8k:     B6 + 21 layers -> "2 17" "4 19" "5 20" "6 21" "7 22" "8 23"   (n_ctx 8704)
# 128 tokens, no EOG stop, PREFLUSH, W* reader (3 MiB), no GPU markers, paper placement floor((2i+1)*36/(2N)).
# kgsl peak / GPU clock / thermal power level sampled every second.
# Usage: run_bstar_v1_sweep.sh TAG LIST NCTX "B N" ["B N" ...]
# Output: $COLA_DIR/bstar/v1sweep_<TAG>/ (B<b>_N<n>.log, .mem.csv, out.txt)
. "$(dirname "$0")/config.sh"
tag=$1; LIST=$2; NC=$3; shift 3
D=$COLA_BIN
R=$COLA_DIR/bstar/v1sweep_$tag; mkdir -p $R; rm -f $R/*
T=$COLA_MODEL_4B
F=$COLA_DRAFT_4B
cd $D
export LD_LIBRARY_PATH=$D LLAMA_DRAFT_NUBATCH=32 LLAMA_NO_EOG_STOP=1 LLAMA_NCTX=$NC LLAMA_NCTX_DRAFT=$NC \
       LLAMA_PROMPTS=$LIST LLAMA_PROMPT_COOL="skin-msm-therm:40000,gpuss:99000" LLAMA_PROMPT_COOL_MAX=300
even() { i=0; o=""; while [ $i -lt $1 ]; do o="$o${o:+,}$(( (2*i+1)*36 / (2*$1) ))"; i=$((i+1)); done; echo $o; }
monitor() { echo "page_alloc_B,gpuclk_Hz,thermal_pwrlevel" > $1
  while [ ! -f $2 ]; do echo "$(cat /sys/class/kgsl/kgsl/page_alloc),$(cat /sys/class/kgsl/kgsl-3d0/gpuclk),$(cat /sys/class/kgsl/kgsl-3d0/thermal_pwrlevel)" >> $1; sleep 1; done; }
echo "lib $(md5sum $D/libggml-opencl.so | cut -c1-8) list $LIST nctx $NC" > $R/out.txt
for pair in "$@"; do
  set -- $pair; b=$1; n=$2; L=$(even $n); t=B${b}_N$n
  rm -f $R/stop
  monitor $R/$t.mem.csv $R/stop &
  ( export GGML_OPENCL_STREAM_XFORM_CACHE=1 GGML_OPENCL_STREAM_CACHE_DIR=$COLA_CACHE_4B \
           GGML_OPENCL_STREAM_PREFLUSH=1 GGML_OPENCL_STREAM_INFLIGHT=$COLA_WIN_INFLIGHT GGML_OPENCL_STREAM_PIECE=$COLA_WIN_PIECE \
           GGML_OPENCL_STREAM_SLOTS=$b GGML_OPENCL_STREAM_LAYERS="$L"
    timeout 7200 ./tree_spec_dflash $T $F 99 128 15 0 0 "" 1 1 1 1 > $R/$t.log 2>&1 )
  rc=$?; touch $R/stop; wait
  pk=$(awk -F, 'NR>1{if($1>m)m=$1}END{printf "%d", m/1048576}' $R/$t.mem.csv)
  lv=$(awk -F, 'NR>1{if($3>m)m=$3}END{printf "%d", m}' $R/$t.mem.csv)
  echo "$t rc=$rc peak_pg_MB=$pk max_pwrlevel=$lv prompts=$(grep -c '^=== PROMPT' $R/$t.log) layers $L" >> $R/out.txt
done
echo V1SWEEPDONE >> $R/out.txt
