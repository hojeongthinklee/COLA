#!/system/bin/sh
# B* prediction inputs (2026-11-11), README "S* = max(2, ceil(W/r))" procedure steps 1, 2, 4 with today's binary:
# Qwen3-4B + DFlash (draft resident), eval30 GSM8K #1, 128 tokens, PREFLUSH, W* reader (3 MiB = 3 x 1 MiB), no GPU markers.
#   res        : all resident                      -> T_c = round (draft + verify + commit)
#   s2_n36_tl  : all 36 layers streamed, 2 slots   -> r (median layer read, read-bound), W0
#   s2_n12_tl  : 12 layers streamed, 2 slots       -> W near the knee (w_from_reads.py)
# Output: $COLA_DIR/bstar/predict (this session's own directory). skin < 40 C before each run.
. "$(dirname "$0")/config.sh"
D=$COLA_BIN
R=$COLA_DIR/bstar/predict; mkdir -p $R; rm -f $R/*
T=$COLA_MODEL_4B
F=$COLA_DRAFT_4B
G=$COLA_PROMPTS/eval30/gsm8k/gsm8k_1.txt
cd $D
export LD_LIBRARY_PATH=$D LLAMA_DRAFT_NUBATCH=32
skin() { for z in /sys/class/thermal/thermal_zone*; do
  if [ "$(cat $z/type 2>/dev/null)" = skin-msm-therm ]; then cat $z/temp; return; fi; done; }
cool() { k=0; while [ $k -lt 900 ]; do [ $(skin) -lt 40000 ] && return; sleep 10; k=$((k+10)); done; }
run() { # tag slots layers(none|list)
  cool; t0=$(skin)
  ( if [ "$3" != none ]; then
      export GGML_OPENCL_STREAM_XFORM_CACHE=1 GGML_OPENCL_STREAM_CACHE_DIR=$COLA_CACHE_4B \
             GGML_OPENCL_STREAM_PREFLUSH=1 GGML_OPENCL_STREAM_INFLIGHT=$COLA_WIN_INFLIGHT GGML_OPENCL_STREAM_PIECE=$COLA_WIN_PIECE \
             GGML_OPENCL_STREAM_SLOTS=$2 GGML_OPENCL_STREAM_LAYERS="$3" GGML_OPENCL_STREAM_TIMELINE=$R/$1.csv
    fi
    timeout 900 ./tree_spec_dflash $T $F 99 128 15 0 0 $G 1 1 1 1 > $R/$1.log 2>&1 )
  echo "$1 rc=$? skin $t0 -> $(skin) | $(grep DFTree $R/$1.log | sed 's/.*ms = //') | $(grep 'phase/round' $R/$1.log | sed 's/ *phase\/round: //')" >> $R/out.txt
}
run res 2 none
run s2_n36_tl 2 0-35
run s2_n12_tl 2 1,4,7,10,13,16,19,22,25,28,31,34
echo PREDICTDONE >> $R/out.txt
