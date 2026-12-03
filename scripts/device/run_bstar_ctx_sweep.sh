#!/system/bin/sh
# B* same-memory check at a long input (2026-11-11), Qwen3-4B + DFlash (draft resident): one prompt, B and N pairs given on the
# command line (buffer +1 <-> streamed layer +1), paper placement floor((2i+1)*36/(2N)), 128 tokens, no EOG stop, PREFLUSH,
# W* reader (3 MiB), no GPU markers, no timeline. kgsl peak / GPU clock / thermal power level sampled every second.
# Usage: run_bstar_ctx_sweep.sh TAG PROMPT NCTX "B N" ["B N" ...]
#   e.g. run_bstar_ctx_sweep.sh gov prompts/lb/gov_report_3k.txt 4096 "2 9" "3 10" "4 11" "5 12" "6 13" "7 14"
# Output: $COLA_DIR/bstar/ctxsweep_<TAG>/ (B<b>_N<n>.log, B<b>_N<n>.mem.csv, out.txt)
. "$(dirname "$0")/config.sh"
tag=$1; P=$2; NC=$3; shift 3
D=$COLA_BIN
R=$COLA_DIR/bstar/ctxsweep_$tag; mkdir -p $R; rm -f $R/*
T=$COLA_MODEL_4B
F=$COLA_DRAFT_4B
cd $D
export LD_LIBRARY_PATH=$D LLAMA_DRAFT_NUBATCH=32 LLAMA_NO_EOG_STOP=1 LLAMA_NCTX=$NC LLAMA_NCTX_DRAFT=$NC
skin() { for z in /sys/class/thermal/thermal_zone*; do
  if [ "$(cat $z/type 2>/dev/null)" = skin-msm-therm ]; then cat $z/temp; return; fi; done; }
COOL_MC=${COOL_MC:-40000}   # skin gate in milli-degC before each run (env, 2026-11-11; default 40 C as before)
cool() { k=0; while [ $k -lt 900 ]; do [ $(skin) -lt $COOL_MC ] && return; sleep 10; k=$((k+10)); done; }
even() { i=0; o=""; while [ $i -lt $1 ]; do o="$o${o:+,}$(( (2*i+1)*36 / (2*$1) ))"; i=$((i+1)); done; echo $o; }
monitor() { echo "page_alloc_B,gpuclk_Hz,thermal_pwrlevel" > $1
  while [ ! -f $2 ]; do echo "$(cat /sys/class/kgsl/kgsl/page_alloc),$(cat /sys/class/kgsl/kgsl-3d0/gpuclk),$(cat /sys/class/kgsl/kgsl-3d0/thermal_pwrlevel)" >> $1; sleep 1; done; }
echo "lib $(md5sum $D/libggml-opencl.so | cut -c1-8) prompt $P nctx $NC cool_mC $COOL_MC" > $R/out.txt
for pair in "$@"; do
  set -- $pair; b=$1; n=$2; L=$(even $n); t=B${b}_N$n
  cool; t0=$(skin); rm -f $R/stop
  monitor $R/$t.mem.csv $R/stop &
  ( export GGML_OPENCL_STREAM_XFORM_CACHE=1 GGML_OPENCL_STREAM_CACHE_DIR=$COLA_CACHE_4B \
           GGML_OPENCL_STREAM_PREFLUSH=1 GGML_OPENCL_STREAM_INFLIGHT=$COLA_WIN_INFLIGHT GGML_OPENCL_STREAM_PIECE=$COLA_WIN_PIECE \
           GGML_OPENCL_STREAM_SLOTS=$b GGML_OPENCL_STREAM_LAYERS="$L"
    timeout 1800 ./tree_spec_dflash $T $F 99 128 15 0 0 $P 1 1 1 1 > $R/$t.log 2>&1 )
  rc=$?; touch $R/stop; wait
  pk=$(awk -F, 'NR>1{if($1>m)m=$1}END{printf "%d", m/1048576}' $R/$t.mem.csv)
  lv=$(awk -F, 'NR>1{if($3>m)m=$3}END{printf "%d", m}' $R/$t.mem.csv)
  echo "$t rc=$rc skin $t0 -> $(skin) peak_pg_MB=$pk max_pwrlevel=$lv | $(grep -m1 '^prompt:' $R/$t.log) | $(grep DFTree $R/$t.log | sed 's/.*ms = //') | $(grep 'phase/round' $R/$t.log | sed 's/ *phase\/round: //') | $(grep -m1 -o 'streaming enabled: [0-9]* layers, [0-9]* slots' $R/$t.log) | layers $L" >> $R/out.txt
done
echo CTXSWEEPDONE >> $R/out.txt
