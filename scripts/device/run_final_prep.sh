#!/system/bin/sh
# Before the final runs of MODEL (2026-10-27):
#  1. cache fill: stream every target layer once (16 tokens) so no measured run reads an unfilled transform cache
#  2. correctness: the first 3 eval30 prompts of each dataset, all resident, CPU argmax, AR reference (PASS = bit-exact
#     or diverged only at a near-tie), same harness settings as the final runs
# Usage: run_final_prep.sh MODEL(4b|8b)
. "$(dirname "$0")/config.sh"
model=$1
D=$COLA_BIN
R=$COLA_DIR/final/$model/prep; rm -rf $R; mkdir -p $R
if [ $model = 4b ]; then
  T=$COLA_MODEL_4B; F=$COLA_DRAFT_4B
  C=$COLA_CACHE_4B; B=15; ALL=0-35; S=4
else
  T=$COLA_MODEL_8B; F=$COLA_DRAFT_8B
  C=$COLA_CACHE_8B; B=9; ALL=0-31; S=3
fi
cd $D
export LD_LIBRARY_PATH=$D LLAMA_DRAFT_NUBATCH=32
P1=$COLA_PROMPTS/eval30/gsm8k/gsm8k_1.txt
GGML_OPENCL_STREAM_XFORM_CACHE=1 GGML_OPENCL_STREAM_CACHE_DIR=$C GGML_OPENCL_STREAM_LAYERS=$ALL GGML_OPENCL_STREAM_SLOTS=$S \
  timeout 900 ./tree_spec_dflash $T $F 99 16 $B 0 0 $P1 1 1 1 1 > $R/cachefill.log 2>&1
echo "cachefill rc=$? $(grep -oE 'streaming enabled: [0-9]+ layers' $R/cachefill.log | tail -1)" > $R/summary.txt
for ds in gsm8k humaneval mtbench; do head -3 $COLA_PROMPTS/eval30/$ds/list_board.txt; done > $R/list9.txt
LLAMA_PROMPTS=$R/list9.txt LLAMA_PROMPT_COOL="skin-msm-therm:40000" LLAMA_PRINT_TOKENS=1 \
  timeout 3600 ./tree_spec_dflash $T $F 99 128 $B 0 0 "" 0 1 0 1 > $R/correct.log 2>&1
echo "correct rc=$?" >> $R/summary.txt
grep -E '^(=== PROMPT|COOL|AR |DFTree|PASS|FAIL|DIVERGED)|divergence' $R/correct.log >> $R/summary.txt
touch $R/DONE
