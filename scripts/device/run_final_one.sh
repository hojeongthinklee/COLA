#!/system/bin/sh
# Final memory-budget runs (2026-10-27): one configuration x one dataset per call, driven from the laptop
# (scripts/host/run_final_list.sh), which pulls each run as soon as it finishes.
# Usage: run_final_one.sh MODEL(4b|8b) TAG DATASET LAYERS(none|list) SLOTS PREFLUSH(0|1) READER(win|pr) MODE(spec|ar) SUFFIX(-|prefixes)
# All runs: optimized library + current harness in fcnew, eval30 prompts of DATASET (30, multi-prompt, one model load),
# up to 128 tokens and stop at EOG, draft resident with n_ubatch 32, per-prompt wait until skin < 40 C (max 300 s; GPU zones logged only),
# kgsl peak, GPU clock and thermal power level sampled every second. Output in $ROOT/<model>/<tag>_<dataset>/ (run.log, mem.csv, summary.txt, DONE).
. "$(dirname "$0")/config.sh"
model=$1; tag=$2; ds=$3; layers=$4; s=$5; pf=$6; rd=$7; mode=$8; suffix=$9
D=$COLA_BIN
ROOT=$COLA_DIR/final
R=$ROOT/$model/${tag}_$ds; rm -rf $R; mkdir -p $R
if [ $model = 4b ]; then
  T=$COLA_MODEL_4B
  F=$COLA_DRAFT_4B
  C=$COLA_CACHE_4B; CF=$COLA_CACHE_4B_FLEX; B=15
else
  T=$COLA_MODEL_8B
  F=$COLA_DRAFT_8B
  C=$COLA_CACHE_8B; CF=$COLA_CACHE_8B_FLEX; B=9
fi
cd $D
# EVALSET=eval10 (2026-10-29, the 8B runs): the first 10 prompts of each eval30 set; unset = eval30 (the 4B runs)
export LD_LIBRARY_PATH=$D LLAMA_PROMPTS=$COLA_PROMPTS/${EVALSET:-eval30}/$ds/list_board.txt \
       LLAMA_PROMPT_COOL="skin-msm-therm:40000,gpuss:99000" LLAMA_PROMPT_COOL_MAX=300 LLAMA_DRAFT_NUBATCH=32 LLAMA_PRINT_TOKENS=1
[ $mode = ar ] && export LLAMA_AR_ONLY=1
if [ "$layers" != none ]; then
  export GGML_OPENCL_STREAM_XFORM_CACHE=1 GGML_OPENCL_STREAM_CACHE_DIR=$C GGML_OPENCL_STREAM_LAYERS="$layers" \
         GGML_OPENCL_STREAM_SLOTS=$s
  [ $pf = 1 ] && export GGML_OPENCL_STREAM_PREFLUSH=1
  [ $rd = win ] && export GGML_OPENCL_STREAM_INFLIGHT=$COLA_WIN_INFLIGHT GGML_OPENCL_STREAM_PIECE=$COLA_WIN_PIECE
  [ "$suffix" != - ] && export GGML_OPENCL_STREAM_SUFFIX="$suffix" GGML_OPENCL_STREAM_CACHE_DIR=$CF
fi
memavail() { awk '/MemAvailable/{print $2}' /proc/meminfo; }
pgalloc()  { cat /sys/class/kgsl/kgsl/page_alloc; }
gpuclk()   { echo "$(cat /sys/class/kgsl/kgsl-3d0/gpuclk),$(cat /sys/class/kgsl/kgsl-3d0/thermal_pwrlevel)"; }
monitor() { echo "memavail_kB,page_alloc_B,gpuclk_Hz,thermal_pwrlevel" > $1
  while [ ! -f $2 ]; do echo "$(memavail),$(pgalloc),$(gpuclk)" >> $1; sleep 1; done; }
monitor $R/mem.csv $R/stop &
timeout 7200 ./tree_spec_dflash $T $F 99 128 $B 0 0 "" 1 1 1 1 > $R/run.log 2>&1
rc=$?
touch $R/stop; wait
pk=$(awk -F, 'NR>1{if($2>m)m=$2}END{printf "%d", m/1048576}' $R/mem.csv)
{
  echo "$model $tag $ds layers=$layers S=$s pf=$pf rd=$rd mode=$mode suffix=$suffix rc=$rc peak_pg_MB=$pk lib=$(md5sum libggml-opencl.so | cut -c1-8)"
  grep -E '^(=== PROMPT|COOL|AR |DFTree|WARN|FAIL)|streaming enabled' $R/run.log
} > $R/summary.txt
touch $R/DONE
