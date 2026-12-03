#!/system/bin/sh
# B* same-memory sweep (2026-11-11): B = 2..6 streaming buffers at one memory budget (buffer +1 <-> streamed layer +1),
# Qwen3-4B + DFlash (draft resident), eval30 GSM8K #1, 128 tokens, PREFLUSH, W* reader (3 MiB), no GPU markers, no timeline.
# Usage: run_bstar_sweep.sh N4   (streamed layers of the B=4 point; B=b runs N4-4+b layers). Evenly spaced sets
# floor((2i+1)*36/(2N)); N6..N13 each hold exactly one of blk.0-3 (Q4_1 ffn_down), so all points free the same bytes.
# Output: $COLA_DIR/bstar/sweep_N<N4>. skin < 40 C before each run.
. "$(dirname "$0")/config.sh"
N4=$1
D=$COLA_BIN
R=$COLA_DIR/bstar/sweep_N$N4; mkdir -p $R; rm -f $R/*
T=$COLA_MODEL_4B
F=$COLA_DRAFT_4B
G=$COLA_PROMPTS/eval30/gsm8k/gsm8k_1.txt
cd $D
export LD_LIBRARY_PATH=$D LLAMA_DRAFT_NUBATCH=32
skin() { for z in /sys/class/thermal/thermal_zone*; do
  if [ "$(cat $z/type 2>/dev/null)" = skin-msm-therm ]; then cat $z/temp; return; fi; done; }
cool() { k=0; while [ $k -lt 900 ]; do [ $(skin) -lt 40000 ] && return; sleep 10; k=$((k+10)); done; }
layers() { case $1 in
  6) echo 3,9,15,21,27,33 ;;
  7) echo 2,7,12,18,23,28,33 ;;
  8) echo 2,6,11,15,20,24,29,33 ;;
  9) echo 2,6,10,14,18,22,26,30,34 ;;
  10) echo 1,5,9,12,16,19,23,27,30,34 ;;
  11) echo 1,4,8,11,14,18,21,24,27,31,34 ;;
  12) echo 1,4,7,10,13,16,19,22,25,28,31,34 ;;
  13) echo 1,4,6,9,12,15,18,20,23,26,29,31,34 ;;
  *) echo BAD ;;
esac; }
for B in 2 3 4 5 6; do
  N=$((N4 - 4 + B)); L=$(layers $N)
  [ "$L" = BAD ] && { echo "B$B N$N: no layer set" >> $R/out.txt; continue; }
  cool; t0=$(skin)
  ( export GGML_OPENCL_STREAM_XFORM_CACHE=1 GGML_OPENCL_STREAM_CACHE_DIR=$COLA_CACHE_4B \
           GGML_OPENCL_STREAM_PREFLUSH=1 GGML_OPENCL_STREAM_INFLIGHT=$COLA_WIN_INFLIGHT GGML_OPENCL_STREAM_PIECE=$COLA_WIN_PIECE \
           GGML_OPENCL_STREAM_SLOTS=$B GGML_OPENCL_STREAM_LAYERS="$L"
    timeout 900 ./tree_spec_dflash $T $F 99 128 15 0 0 $G 1 1 1 1 > $R/B${B}_N$N.log 2>&1 )
  echo "B$B N$N rc=$? skin $t0 -> $(skin) | $(grep DFTree $R/B${B}_N$N.log | sed 's/.*ms = //') | $(grep 'phase/round' $R/B${B}_N$N.log | sed 's/ *phase\/round: //')" >> $R/out.txt
done
echo SWEEPDONE >> $R/out.txt
