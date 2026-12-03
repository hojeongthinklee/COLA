#!/usr/bin/env bash
# Host-side runner for the final memory-budget runs (2026-10-27). Reads a run list (one run per line:
# "MODEL TAG DATASET LAYERS SLOTS PREFLUSH READER MODE SUFFIX"), runs each on the device with run_final_one.sh, pulls the
# result directory right away into results/final_<model>_8650/<tag>_<dataset>/, and skips runs already pulled
# (a DONE file there), so the list can be restarted after an interruption.
# Usage: bash scripts/host/run_final_list.sh <run list>
set -u
cd "$(dirname "$0")/../.."
export MSYS_NO_PATHCONV=1
DEV_DIR=${COLA_DIR:-/data/local/tmp/cola}   # device-side COLA_DIR (scripts/device/config.sh); adb picks the device from ANDROID_SERIAL
while read -r model tag ds layers s pf rd mode suffix; do
  [ -z "${model:-}" ] && continue
  case "$model" in \#*) continue;; esac
  dst=results/final_${model}_8650/${tag}_${ds}
  if [ -f "$dst/DONE" ]; then echo "skip $tag $ds"; continue; fi
  echo "$(date +%H:%M:%S) run $model $tag $ds"
  # EVALSET (env, e.g. eval10 for the 8B list) is passed to the board; unset = eval30
  adb shell "COLA_DIR=$DEV_DIR EVALSET=${EVALSET:-eval30} sh $DEV_DIR/run_final_one.sh $model $tag $ds '$layers' $s $pf $rd $mode '$suffix'" < /dev/null
  mkdir -p "$dst"
  adb pull $DEV_DIR/final/$model/${tag}_$ds/. "$dst/" > /dev/null < /dev/null
  if [ -f "$dst/DONE" ]; then echo "$(date +%H:%M:%S) done $tag $ds: $(head -1 "$dst/summary.txt" | grep -oE 'rc=[0-9]+ peak_pg_MB=[0-9]+')"
  else echo "$(date +%H:%M:%S) MISSING $tag $ds"; fi
done < "$1"
echo FINALDRIVERDONE
