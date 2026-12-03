#!/system/bin/sh
# Third motivation at the motivation setup (2026-10-18): same experiment as run_residency_point.sh, but at the 25-streamed-layer
# memory budget used in the other motivations (F25 = the app/submission experiments' set). Equal memory: slots 4 stream 2 more.
#   GL25  front 11-35, slots 2   GL4_27 front 9-35, slots 4   GF25 F25 slots 2   GS4F27 formula F27 slots 4
# F25 and F27 both contain three of blk.0-3 (0,2,3); the tail sets contain none (~36 MB lower).
# Prediction: read-bound -> interleaved slots 2 ~ slots 4 (+-2 %, as 09-30 at 2,058 MB); front-contiguous slots 2 ~ slots 4
#   (same cancellation as at 11 layers); front-contiguous 10-15 % below interleaved (only the front segment loses overlap).
# --- original header follows ---
# Third motivation, one memory point (2026-10-18): does a deeper buffer rescue front-contiguous residency?
# Same harness, prompts, kgsl page_alloc memory monitor and layer sets as run_policy_fold.sh (09-30), current lib, all
# PREFLUSH on, one session. Memory budget = slots-4 / 11-layer point (~2,897 MB on 09-30):
#   GL9   front-contiguous residency (layers 27-35 streamed), slots 2      (09-30: 18.38 tok/s)
#   GL4_11 front-contiguous residency (layers 25-35 streamed), slots 4     (new; same memory: +2 streamed layers, +2 slots)
#   GF9   interleaved formula set F9, slots 2                              (09-30: 24.22)
#   GS4F11 interleaved formula set F11, slots 4                            (09-30: 26.61)
# Note: F9/F11 each contain one of blk.0-3 (their Q4_1 ffn_down stays on the GPU, ~12 MB); the tail sets contain none, so the
#   front-contiguous points sit ~12 MB lower in memory. Recorded, not corrected.
# Prediction: GL4_11 ~19-21 tok/s: the 4 slots prefetch 4 tail layers while the 25 resident layers compute, the other 7 tail
#   layers stay serialized. Verdict: GL4_11 well below GS4F11 -> placement matters independently of buffer depth;
#   GL4_11 ~ GS4F11 -> the front-contiguous loss was only shallow prefetch.
# Order: prompt-major interleave so drift spreads over all four configs.
. "$(dirname "$0")/config.sh"
D=$COLA_BIN
T=$COLA_MODEL_4B
F=$COLA_DRAFT_4B
R=$COLA_DIR/iobench/respoint25; mkdir -p $R; rm -f $R/*
CB=$COLA_CACHE_4B
cd $D
export LD_LIBRARY_PATH=$D
memavail() { awk '/MemAvailable/{print $2}' /proc/meminfo; }
cached()   { awk '/^Cached/{print $2}' /proc/meminfo; }
pgalloc()  { cat /sys/class/kgsl/kgsl/page_alloc; }
skin() { for z in /sys/class/thermal/thermal_zone*; do
  if [ "$(cat $z/type 2>/dev/null)" = skin-msm-therm ]; then cat $z/temp; return; fi; done; }
cool() { k=0; while [ $k -lt 600 ]; do tt=$(skin); [ -z "$tt" ] && return
  if [ $tt -lt 40000 ]; then return; fi; sleep 10; k=$((k+10)); done; }
wait_idle() { i=0; while [ $i -lt 30 ]; do m=$(memavail); if [ $((m + 204800)) -ge $1 ]; then return; fi; sleep 1; i=$((i+1)); done; }
monitor() { echo "t_s,memavail_kB,cached_kB,page_alloc_B,vmrss_kB" > $1; t0=$(date +%s)
  while [ ! -f $2 ]; do pid=$(pidof $3 2>/dev/null | awk '{print $1}'); rss=0; [ -n "$pid" ] && rss=$(awk '/VmRSS/{print $2}' /proc/$pid/status 2>/dev/null)
    echo "$(( $(date +%s) - t0 )),$(memavail),$(cached),$(pgalloc),$rss" >> $1; sleep 1; done; }
BASE_MA=$(memavail)
echo "board baseline: memavail=$BASE_MA kB cached=$(cached) kB page_alloc=$(pgalloc) B" >> $R/out.txt
echo "lib md5 $(md5sum libggml-opencl.so | cut -c1-8)" >> $R/out.txt
run() {   # TAG LAYERS SLOTS PROMPT
  export GGML_OPENCL_STREAM_XFORM_CACHE=1 GGML_OPENCL_STREAM_CACHE_DIR=$CB GGML_OPENCL_STREAM_LAYERS="$2" \
         GGML_OPENCL_STREAM_SLOTS=$3 GGML_OPENCL_STREAM_PREFLUSH=1
  tag=${1}_p$4
  L=$R/$tag.log
  cool; wait_idle $BASE_MA
  b_ma=$(memavail); b_pg=$(pgalloc)
  rm -f $R/done_$tag
  monitor $R/mem_$tag.csv $R/done_$tag tree_spec_dflash &
  timeout 300 ./tree_spec_dflash $T $F 99 128 15 0 0 $COLA_PROMPTS/eval30/gsm8k/gsm8k_$4.txt 1 1 1 1 > $L 2>&1
  touch $R/done_$tag; wait
  echo "$tag skin=$(skin) base_ma=$b_ma base_pg=$b_pg $(grep -E 'DFTree' $L | sed 's/.*ms = //; s/ tok\/s  |/ tok\/s/') streamed=$(grep -oE 'streaming enabled: [0-9]+ layers' $L | tail -1)" >> $R/out.txt
}
F25="0,2,3,5,6,7,9,10,12,13,15,16,18,19,20,22,23,25,26,28,29,30,32,33,35"
F27="0,2-4,6-8,10-12,14-16,18-20,22-24,26-28,30-32,34-35"
for P in 1 2 3 4 5; do
  run GL25 "11-35" 2 $P
  run GL4_27 "9-35" 4 $P
  run GF25 "$F25" 2 $P
  run GS4F27 "$F27" 4 $P
done
echo RESPOINT25DONE >> $R/out.txt
