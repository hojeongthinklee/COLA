#!/system/bin/sh
# Paper-procedure step 4 for GSM8K #1 (2026-11-11): T_gap at N_hat = floor((T_c - T_idle) / T_f) = floor((208.7 - 47.7) / 20.7) = 7,
# 2 buffers + timeline (the earlier short-input T_gap was taken at 12 layers, the README convention, not at N_hat).
# Same settings as run_bstar_predict.sh: Qwen3-4B + DFlash (draft resident), eval30 GSM8K #1, 128 tokens, PREFLUSH, 3 MiB window,
# no GPU markers. Waits for the gov_report sweep to finish (one experiment on the board at a time). skin < 40 C before the run.
. "$(dirname "$0")/config.sh"
while ! grep -q CTXSWEEPDONE $COLA_DIR/bstar/ctxsweep_gov15/out.txt 2>/dev/null; do sleep 30; done
D=$COLA_BIN
R=$COLA_DIR/bstar/predict
T=$COLA_MODEL_4B
F=$COLA_DRAFT_4B
G=$COLA_PROMPTS/eval30/gsm8k/gsm8k_1.txt
cd $D
export LD_LIBRARY_PATH=$D LLAMA_DRAFT_NUBATCH=32
skin() { for z in /sys/class/thermal/thermal_zone*; do
  if [ "$(cat $z/type 2>/dev/null)" = skin-msm-therm ]; then cat $z/temp; return; fi; done; }
k=0; while [ $k -lt 900 ]; do [ $(skin) -lt 40000 ] && break; sleep 10; k=$((k+10)); done
t0=$(skin)
( export GGML_OPENCL_STREAM_XFORM_CACHE=1 GGML_OPENCL_STREAM_CACHE_DIR=$COLA_CACHE_4B \
         GGML_OPENCL_STREAM_PREFLUSH=1 GGML_OPENCL_STREAM_INFLIGHT=$COLA_WIN_INFLIGHT GGML_OPENCL_STREAM_PIECE=$COLA_WIN_PIECE \
         GGML_OPENCL_STREAM_SLOTS=2 GGML_OPENCL_STREAM_LAYERS=2,7,12,18,23,28,33 GGML_OPENCL_STREAM_TIMELINE=$R/s2_n7_tl.csv
  timeout 900 ./tree_spec_dflash $T $F 99 128 15 0 0 $G 1 1 1 1 > $R/s2_n7_tl.log 2>&1 )
echo "s2_n7_tl rc=$? skin $t0 -> $(skin) | $(grep DFTree $R/s2_n7_tl.log | sed 's/.*ms = //') | $(grep 'phase/round' $R/s2_n7_tl.log | sed 's/ *phase\/round: //') | $(grep -m1 -o 'streaming enabled: [0-9]* layers, [0-9]* slots' $R/s2_n7_tl.log)" >> $R/out.txt
echo NHATDONE >> $R/out.txt
