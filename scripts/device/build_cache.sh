#!/system/bin/sh
# Builds the transformed-weight caches (GGML_OPENCL_STREAM_XFORM_CACHE) of one model before any measured run, so no run
# pays for filling it. Each cache is filled by a short run (16 tokens) that streams every target layer once:
#   $COLA_CACHE_<M>       all target layers streamed (ours, Lever and every other streaming configuration)
#   $COLA_CACHE_<M>_FLEX  the two FlexInfer-style tensor sets of run_final_one.sh (AR only, per-tensor streaming)
# Usage: build_cache.sh MODEL(4b|8b)     Output: $COLA_DIR/cache_build/<MODEL>/*.log and summary.txt
. "$(dirname "$0")/config.sh"
model=$1
D=$COLA_BIN
R=$COLA_DIR/cache_build/$model; rm -rf $R; mkdir -p $R
if [ $model = 4b ]; then
  T=$COLA_MODEL_4B; F=$COLA_DRAFT_4B; C=$COLA_CACHE_4B; CF=$COLA_CACHE_4B_FLEX; B=15; ALL=0-35; S=4
else
  T=$COLA_MODEL_8B; F=$COLA_DRAFT_8B; C=$COLA_CACHE_8B; CF=$COLA_CACHE_8B_FLEX; B=9; ALL=0-31; S=3
fi
mkdir -p $C $CF
cd $D
export LD_LIBRARY_PATH=$D LLAMA_DRAFT_NUBATCH=32
P1=$COLA_PROMPTS/eval30/gsm8k/gsm8k_1.txt
fill() {   # tag cache_dir slots [suffix]
  ( export GGML_OPENCL_STREAM_XFORM_CACHE=1 GGML_OPENCL_STREAM_CACHE_DIR=$2 GGML_OPENCL_STREAM_LAYERS=$ALL GGML_OPENCL_STREAM_SLOTS=$3
    [ -n "$4" ] && export GGML_OPENCL_STREAM_SUFFIX="$4" LLAMA_AR_ONLY=1
    timeout 1800 ./tree_spec_dflash $T $F 99 16 $B 0 0 $P1 1 1 1 1 > $R/$1.log 2>&1 )
  echo "$1 rc=$? $(grep -oE 'streaming enabled: [0-9]+ layers' $R/$1.log | tail -1) | $(ls -l $2 | awk 'NR>1 {printf "%s %d MB; ", $NF, $5/1048576}')" >> $R/summary.txt
}
fill main $C $S
fill flex_ffnres $CF 3 attn
fill flex_ffn1kvq $CF 3 attn_output,ffn_up,ffn_down
cat $R/summary.txt
