#!/system/bin/sh
# B* same-memory sweep over eval10 GSM8K 1-10 (2026-11-11), both models, multi-prompt mode as run_final_one.sh:
# one model load per configuration, up to 128 tokens and stop at EOG, per-prompt wait until skin < 40 C (max 300 s),
# draft resident (n_ubatch 32), PREFLUSH, W* reader (3 MiB), no GPU markers, no timeline. kgsl peak and GPU clock /
# thermal power level sampled every second (same-memory check, cap check).
#   4B: knee budget B4 + 10 layers -> B2 N8, B3 N9, B4 N10, B5 N11, B6 N12 (floor((2i+1)*36/(2N)); each holds one of blk.0-3)
#   8B: knee budget B3 + 7 layers  -> B2 N6, B3 N7, B4 N8, B5 N9       (floor((2i+1)*32/(2N)))
# Output: $COLA_DIR/bstar/multi/<model>_B<b>_N<n>/ (run.log, mem.csv, summary.txt, DONE).
. "$(dirname "$0")/config.sh"
D=$COLA_BIN
ROOT=$COLA_DIR/bstar/multi; mkdir -p $ROOT
LIST=$COLA_PROMPTS/eval10/gsm8k/list_board.txt
even() { i=0; o=""; while [ $i -lt $2 ]; do o="$o${o:+,}$(( (2*i+1)*$1 / (2*$2) ))"; i=$((i+1)); done; echo $o; }
memavail() { awk '/MemAvailable/{print $2}' /proc/meminfo; }
pgalloc()  { cat /sys/class/kgsl/kgsl/page_alloc; }
gpuclk()   { echo "$(cat /sys/class/kgsl/kgsl-3d0/gpuclk),$(cat /sys/class/kgsl/kgsl-3d0/thermal_pwrlevel)"; }
monitor() { echo "memavail_kB,page_alloc_B,gpuclk_Hz,thermal_pwrlevel" > $1
  while [ ! -f $2 ]; do echo "$(memavail),$(pgalloc),$(gpuclk)" >> $1; sleep 1; done; }
one() { # model B N
  model=$1; b=$2; n=$3
  if [ $model = 4b ]; then
    T=$COLA_MODEL_4B; F=$COLA_DRAFT_4B
    C=$COLA_CACHE_4B; BUD=15; L=$(even 36 $n)
  else
    T=$COLA_MODEL_8B; F=$COLA_DRAFT_8B
    C=$COLA_CACHE_8B; BUD=9; L=$(even 32 $n)
  fi
  R=$ROOT/${model}_B${b}_N$n; rm -rf $R; mkdir -p $R
  cd $D
  monitor $R/mem.csv $R/stop &
  ( export LD_LIBRARY_PATH=$D LLAMA_PROMPTS=$LIST LLAMA_PROMPT_COOL="skin-msm-therm:40000,gpuss:99000" LLAMA_PROMPT_COOL_MAX=300 \
           LLAMA_DRAFT_NUBATCH=32 GGML_OPENCL_STREAM_XFORM_CACHE=1 GGML_OPENCL_STREAM_CACHE_DIR=$C \
           GGML_OPENCL_STREAM_PREFLUSH=1 GGML_OPENCL_STREAM_INFLIGHT=$COLA_WIN_INFLIGHT GGML_OPENCL_STREAM_PIECE=$COLA_WIN_PIECE \
           GGML_OPENCL_STREAM_SLOTS=$b GGML_OPENCL_STREAM_LAYERS="$L"
    timeout 7200 ./tree_spec_dflash $T $F 99 128 $BUD 0 0 "" 1 1 1 1 > $R/run.log 2>&1 )
  rc=$?
  touch $R/stop; wait
  pk=$(awk -F, 'NR>1{if($2>m)m=$2}END{printf "%d", m/1048576}' $R/mem.csv)
  { echo "$model B=$b N=$n layers=$L rc=$rc peak_pg_MB=$pk lib=$(md5sum $D/libggml-opencl.so | cut -c1-8)"
    grep -E '^(=== PROMPT|COOL|DFTree|WARN|FAIL)|phase/round|streaming enabled' $R/run.log; } > $R/summary.txt
  touch $R/DONE
  echo "$model B$b N$n rc=$rc peak_pg_MB=$pk" >> $ROOT/out.txt
}
rm -f $ROOT/out.txt
for b in 2 3 4 5 6; do one 4b $b $((b + 6)); done
for b in 2 3 4 5; do one 8b $b $((b + 4)); done
echo MULTIDONE >> $ROOT/out.txt
