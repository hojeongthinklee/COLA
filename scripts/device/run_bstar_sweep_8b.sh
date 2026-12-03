#!/system/bin/sh
# B* same-memory sweep, Llama-3.1-8B + DFlash (draft resident), 2026-11-11: B = 2..5 at the knee budget B3 + 7 layers
# (buffer +1 <-> streamed layer +1: B2 N6, B3 N7, B4 N8, B5 N9). eval30 GSM8K #1, 128 tokens, budget 9, PREFLUSH,
# W* reader (3 MiB), no GPU markers, no timeline. Evenly spaced floor((2i+1)*32/(2N)) as run_8b_slots_opt*.sh
# (those runs found equal kgsl peaks for S4 N8 = S3 N7). Output: $COLA_DIR/bstar/sweep8b_N7.
. "$(dirname "$0")/config.sh"
D=$COLA_BIN
R=$COLA_DIR/bstar/sweep8b_N7; mkdir -p $R; rm -f $R/*
T=$COLA_MODEL_8B
F=$COLA_DRAFT_8B
G=$COLA_PROMPTS/eval30/gsm8k/gsm8k_1.txt
cd $D
export LD_LIBRARY_PATH=$D LLAMA_DRAFT_NUBATCH=32
skin() { for z in /sys/class/thermal/thermal_zone*; do
  if [ "$(cat $z/type 2>/dev/null)" = skin-msm-therm ]; then cat $z/temp; return; fi; done; }
cool() { k=0; while [ $k -lt 900 ]; do [ $(skin) -lt 40000 ] && return; sleep 10; k=$((k+10)); done; }
even() { i=0; o=""; while [ $i -lt $1 ]; do o="$o${o:+,}$(( (2*i+1)*32 / (2*$1) ))"; i=$((i+1)); done; echo $o; }
echo "lib $(md5sum $D/libggml-opencl.so | cut -c1-8)" > $R/out.txt
for B in 2 3 4 5; do
  N=$((B + 4)); L=$(even $N)
  cool; t0=$(skin)
  ( export GGML_OPENCL_STREAM_XFORM_CACHE=1 GGML_OPENCL_STREAM_CACHE_DIR=$COLA_CACHE_8B \
           GGML_OPENCL_STREAM_PREFLUSH=1 GGML_OPENCL_STREAM_INFLIGHT=$COLA_WIN_INFLIGHT GGML_OPENCL_STREAM_PIECE=$COLA_WIN_PIECE \
           GGML_OPENCL_STREAM_SLOTS=$B GGML_OPENCL_STREAM_LAYERS="$L"
    timeout 900 ./tree_spec_dflash $T $F 99 128 9 0 0 $G 1 1 1 1 > $R/B${B}_N$N.log 2>&1 )
  echo "B$B N$N rc=$? skin $t0 -> $(skin) | $(grep DFTree $R/B${B}_N$N.log | sed 's/.*ms = //') | $(grep 'phase/round' $R/B${B}_N$N.log | sed 's/ *phase\/round: //') | $(grep -m1 -o 'streaming enabled: [0-9]* layers, [0-9]* slots' $R/B${B}_N$N.log) | layers $L" >> $R/out.txt
done
echo SWEEPDONE >> $R/out.txt
