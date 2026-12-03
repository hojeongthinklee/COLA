#!/system/bin/sh
# Driver (2026-11-11): gov_report ~4k four-prompt sweep at B5 + 15 layers, then one all-resident run on qasper_8k_1 (T_c, to place
# the qasper ~8k knee before its sweep). One experiment on the board at a time.
. "$(dirname "$0")/config.sh"
B=$COLA_DIR/bstar
sh $COLA_DIR/run_bstar_v1_sweep.sh gov $COLA_PROMPTS/lb_v1/list_gov_report.txt 4608 "2 12" "3 13" "4 14" "5 15" "6 16" "7 17"
D=$COLA_BIN; R=$B/v1predict; mkdir -p $R
skin() { for z in /sys/class/thermal/thermal_zone*; do
  if [ "$(cat $z/type 2>/dev/null)" = skin-msm-therm ]; then cat $z/temp; return; fi; done; }
k=0; while [ $k -lt 900 ]; do [ $(skin) -lt 40000 ] && break; sleep 10; k=$((k+10)); done
cd $D
LD_LIBRARY_PATH=$D LLAMA_DRAFT_NUBATCH=32 LLAMA_NO_EOG_STOP=1 LLAMA_NCTX=8704 LLAMA_NCTX_DRAFT=8704 \
  timeout 1800 ./tree_spec_dflash $COLA_MODEL_4B \
  $COLA_DRAFT_4B 99 128 15 0 0 $COLA_PROMPTS/lb_v1/qasper_8k_1.txt 1 1 1 1 \
  > $R/qasper_8k_1_res.log 2>&1
echo "qasper_8k_1_res rc=$? | $(grep -m1 '^prompt:' $R/qasper_8k_1_res.log) | $(grep 'phase/round' $R/qasper_8k_1_res.log | sed 's/ *phase\/round: //')" >> $R/out.txt
echo QASRESDONE >> $R/out.txt
