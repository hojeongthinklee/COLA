#!/system/bin/sh
# Step 4 with the read-time criterion (2026-10-28): the window's effective read bandwidth inside the real LLM, from the
# runtime timeline (GGML_OPENCL_STREAM_TIMELINE, "wread" = one layer's pread interval, slot waits excluded), compared
# with the single pread's; pass = >= 98 %. tok/s reported alongside. 4B, 36 layers streamed, S4, PREFLUSH, eval30 GSM8K #1,
# 64 tokens, no co-running app. Order single -> 1x3 -> 1x2 -> single (first vs last single = heat drift check).
# Usage: run_pipe_wread.sh [out subdir] [READER...]   (READER = single | <piece_MB>x<threads>, default
# single 1x3 1x2 single). The k sweep (bandwidth vs window curve):
#   run_pipe_wread.sh wread_k single 1x1 1x2 1x3 1x4 1x6 single
. "$(dirname "$0")/config.sh"
D=$COLA_BIN; T=$COLA_MODEL_4B; F=$COLA_DRAFT_4B; P=$COLA_PROMPTS/eval30/gsm8k/gsm8k_1.txt
C=$COLA_CACHE_4B; R=$COLA_DIR/wread
if [ $# -gt 0 ]; then R=$COLA_DIR/$1; shift; fi
READERS=${*:-single 1x3 1x2 single}
mkdir -p $R; rm -f $R/*; cd $D
export LD_LIBRARY_PATH=$D LLAMA_DRAFT_NUBATCH=32 GGML_OPENCL_STREAM_XFORM_CACHE=1 GGML_OPENCL_STREAM_CACHE_DIR=$C \
       GGML_OPENCL_STREAM_LAYERS=0-35 GGML_OPENCL_STREAM_SLOTS=${SLOTS:-4} GGML_OPENCL_STREAM_PREFLUSH=1   # SLOTS (env): default 4
zt() { best=0; for z in /sys/class/thermal/thermal_zone*; do t=$(cat $z/type 2>/dev/null)
  case "$t" in $1*) v=$(cat $z/temp 2>/dev/null); [ -n "$v" ] && [ $v -gt $best ] && best=$v;; esac; done; echo $best; }
bat() { b=$(dumpsys battery 2>/dev/null | grep -m1 ' temperature' | tr -dc 0-9); echo ${b:-0}; }
# cool-down: skin-msm-therm < 40 C
cool() { k=0; while [ $k -lt 900 ]; do
  [ $(zt skin-msm-therm) -lt 40000 ] && return
  sleep 10; k=$((k+10)); done; }
temps() { echo "skin=$(zt skin-msm-therm) sys=$(zt sys-therm-0) gpu=$(zt gpuss) bat=$(bat) hal=$(dumpsys thermalservice 2>/dev/null | grep -m1 'Thermal Status' | tr -dc 0-9)"; }
i=0
for rd in $READERS; do
  i=$((i+1)); cool; t0=$(temps)
  ( unset GGML_OPENCL_STREAM_INFLIGHT GGML_OPENCL_STREAM_PIECE
    export GGML_OPENCL_STREAM_TIMELINE=$R/${i}_$rd.csv
    if [ $rd != single ]; then export GGML_OPENCL_STREAM_PIECE=${rd%x*} GGML_OPENCL_STREAM_INFLIGHT=${rd#*x}; fi
    timeout 900 ./tree_spec_dflash $T $F 99 64 15 0 0 $P 1 1 1 1 > $R/${i}_$rd.log 2>&1 )
  echo "${i}_$rd | $(grep DFTree $R/${i}_$rd.log | sed 's/.*ms = //') | $(grep 'phase/round' $R/${i}_$rd.log | sed 's/ *phase\/round: //') | before $t0 | after $(temps)" >> $R/out.txt
done
echo PIPEDONE >> $R/out.txt
