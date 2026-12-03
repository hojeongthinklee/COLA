#!/system/bin/sh
# Knee check before the full qasper ~8k sweep (2026-11-12): qasper_8k_1 only, memory B6 + 24 layers, B = 2,4,5,6,7,8 with the
# saved prompt state (LLAMA_KV_RESTORE, kv_qasper_8k_1 written by run_bstar_qas24_kv.sh). Original conditions: prefill state
# from 256-token chunks, skin gate 40 C. Expected if B6 + 24 is the 8k knee: B4-B6 tie, B7/B8 slower.
. "$(dirname "$0")/config.sh"
B=$COLA_DIR/bstar
LLAMA_KV_RESTORE=$B/kv_qasper_8k_1 sh $COLA_DIR/run_bstar_ctx_sweep.sh qas24kv_1 $COLA_PROMPTS/lb_v1/qasper_8k_1.txt 8704 \
  "2 20" "4 22" "5 23" "6 24" "7 25" "8 26"
echo QAS24CHECKDONE > $B/qas24check_done.txt
