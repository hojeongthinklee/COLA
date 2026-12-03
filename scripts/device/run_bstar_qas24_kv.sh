#!/system/bin/sh
# qasper ~8k B* check at the measured 8k knee (2026-11-11): memory B6 + 24 layers -> "2 20" "4 22" "5 23" "6 24" "7 25" "8 26".
# (At B6 + 22 every B from 4 to 8 tied: rounds sit ~19 ms above T_c, so the knee is ~2 layers past the T_c-only estimate.)
# The four length-matched v1 prompts, original conditions (prefill in 256-token chunks, skin gate 40 C), with the prompt state
# saved once per prompt (all resident, LLAMA_KV_SAVE_TAIL, whole KV) and restored for every run (LLAMA_KV_RESTORE).
# Output: $COLA_DIR/bstar/kv_qasper_8k_<i>/ (states), ctxsweep_qas24kv_<i>/ (runs per prompt).
. "$(dirname "$0")/config.sh"
B=$COLA_DIR/bstar
D=$COLA_BIN
LB=$COLA_PROMPTS/lb_v1
skin() { for z in /sys/class/thermal/thermal_zone*; do
  if [ "$(cat $z/type 2>/dev/null)" = skin-msm-therm ]; then cat $z/temp; return; fi; done; }
cool() { k=0; while [ $k -lt 900 ]; do [ $(skin) -lt 40000 ] && return; sleep 10; k=$((k+10)); done; }
rm -f $B/kv8k_save.txt
for i in 1 2 3 4; do
  K=$B/kv_qasper_8k_$i; rm -rf $K; mkdir -p $K
  cool; cd $D
  LD_LIBRARY_PATH=$D LLAMA_DRAFT_NUBATCH=32 LLAMA_NO_EOG_STOP=1 LLAMA_NCTX=8704 LLAMA_NCTX_DRAFT=8704 LLAMA_KV_SAVE_TAIL=$K \
    timeout 1800 ./tree_spec_dflash $COLA_MODEL_4B \
    $COLA_DRAFT_4B 99 128 15 0 0 $LB/qasper_8k_$i.txt 1 1 1 1 > $K/save.log 2>&1
  echo "qasper_8k_$i save rc=$? $(grep -m1 -E 'KV_SAVE_TAIL|FAIL' $K/save.log) | meta $(cat $K/meta.txt 2>/dev/null)" >> $B/kv8k_save.txt
done
sync
for i in 1 2 3 4; do
  LLAMA_KV_RESTORE=$B/kv_qasper_8k_$i sh $COLA_DIR/run_bstar_ctx_sweep.sh qas24kv_$i $LB/qasper_8k_$i.txt 8704 \
    "2 20" "4 22" "5 23" "6 24" "7 25" "8 26"
done
echo QAS24KVDONE > $B/qas24kv_done.txt
