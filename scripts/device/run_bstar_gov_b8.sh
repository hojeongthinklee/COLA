#!/system/bin/sh
# gov_report B8 + 18 layers (memory B5 + 15 layers, B* + 3), 2026-11-11: the four v1 ~4k prompts (multi-prompt) and the
# LongBench-E 3.5k prompt, so the five-prompt gov_report sweep reaches B = 8. Waits for run_bstar_v1_gov_then_qasres.sh.
. "$(dirname "$0")/config.sh"
B=$COLA_DIR/bstar
while ! grep -q QASRESDONE $B/v1predict/out.txt 2>/dev/null; do sleep 30; done
sh $COLA_DIR/run_bstar_v1_sweep.sh gov_b8 $COLA_PROMPTS/lb_v1/list_gov_report.txt 4608 "8 18"
sh $COLA_DIR/run_bstar_ctx_sweep.sh gov15_b8 $COLA_PROMPTS/lb/gov_report_3k.txt 4096 "8 18"
echo GOVB8DONE > $B/gov_b8_done.txt
