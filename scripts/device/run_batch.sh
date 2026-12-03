#!/system/bin/sh
# One configuration x several prompts, one model load (started by scripts/host/run_throughput.py and run_ablation.py).
# Usage: run_batch.sh NAME   with $COLA_BATCH_ROOT/runs/NAME/ prepared by the host:
#   runtime.env   model mode layers slots pf k piece order suffix cache   (the configuration, as run_one.sh)
#   prompts.txt   one prompt file per line (the harness reads it: LLAMA_PROMPTS)
#   cases.txt     TAG|DATASET|PROMPT per line, same order
# Needs tree_spec_dflash_batch (the harness built with -DCOLA_BATCH). The model is loaded once; for every prompt the
# harness prefills, this script waits for the decode-start gate (common.sh) and releases the decode, and the harness
# clears the target and draft KV before the next prompt. Output per prompt in runs/NAME/cases/TAG/ (as run_one.sh).
# COLA_BATCH_ROOT (env): output root, default $COLA_DIR/throughput. COLA_TIMELINE=1: also the flash-read timeline.
set -eu
. "$(dirname "$0")/config.sh"
[ "$#" = 1 ] || exit 2
case "$1" in ''|*[!a-zA-Z0-9_-]*) exit 2;; esac
BROOT=${COLA_BATCH_ROOT:-$COLA_DIR/throughput}
BATCH=$BROOT/runs/$1
[ -f "$BATCH/runtime.env" ] || exit 2
. "$BATCH/runtime.env"
R=$BATCH; TOK=128
. "$(dirname "$0")/common.sh"
export LLAMA_PROMPTS=$BATCH/prompts.txt LLAMA_BATCH_CONTROL=$BATCH/control
[ "${COLA_TIMELINE:-0}" != 1 ] || export LLAMA_ROUND_LOG=1 GGML_OPENCL_STREAM_TIMELINE=$BATCH/timeline.csv
mkdir -p "$BATCH/control"

wait_signal() {
  signal=$1; limit=$(($(date +%s)+1800))
  while [ ! -f "$signal" ]; do
    [ ! -e "$COLA_DIR/STOP" ] || exit 130
    kill -0 "$BP" 2>/dev/null || { event 'FAIL model exited before signal'; exit 6; }
    [ "$(date +%s)" -lt "$limit" ] || exit 6
    sleep 1
  done
}
check_next() {
  b=$(battery); level=$(echo "$b" | sed -n 's/^  level: //p')
  if [ "$level" -le "$COLA_MIN_BATTERY" ]; then
    event "HOLD battery=$level"
    touch "$BATCH/HOLD"; exit 5
  fi
}
echo $$ > "$BATCH/controller.pid"
check_next
gate load
[ -f "$T" ] && [ -x "$D/tree_spec_dflash_batch" ] || exit 2
[ "$mode" = ar ] || [ -f "$F" ] || exit 2
if [ "$layers" != none ]; then [ -f "$C/READY.json" ] || exit 7; fi
"$D/tree_spec_dflash_batch" "$T" "$F" 99 "$TOK" "$BUD" 0 0 "" 1 1 1 1 > "$BATCH/init.log" 2>&1 & BP=$!
index=0
while IFS='|' read -r tag ds prompt; do
  case "$tag" in ''|*[!a-zA-Z0-9_-]*) exit 2;; esac
  case "$ds" in gsm8k|humaneval|mtbench) ;; *) exit 2;; esac
  case "$prompt" in ''|*[!0-9]*) exit 2;; esac
  R=$BATCH/cases/$tag
  [ ! -e "$R" ] || exit 2
  mkdir -p "$R"
  P=$COLA_PROMPTS/$ds/${ds}_$prompt.txt
  check_next
  gate load
  wait_signal "$BATCH/control/$index.ready"
  # Initialization output establishes the actual streaming layer/slot count.
  cat "$BATCH/init.log" > "$R/run.log"
  {
    echo "model=$model mode=$mode layers=$layers slots=$slots preflush=$pf workers=$k piece_MiB=$piece order=$order suffix=$suffix tokens=$TOK phase=measure"
    env | sort | grep -E '^(LLAMA_|GGML_OPENCL_|LD_LIBRARY_PATH=)'
    echo "LLAMA_WAIT_FILE=$R/go"
    sha256sum "$D/tree_spec_dflash_batch" "$D/libggml-opencl.so" "$D/libllama.so" "$P" "$0"
  } > "$R/config.txt"
  if [ "$layers" != none ]; then snapshot_cache before || exit 7; fi
  battery > "$R/battery_before.txt"
  dumpsys power | grep -E 'mWakefulness=|Display Power: state=' > "$R/screen_before.txt" || true
  grep -q 'mWakefulness=Awake' "$R/screen_before.txt" || exit 5
  monitor & MP=$!
  printf '%s\n' "$R" > "$BATCH/control/$index.case"
  event prompt_start
  touch "$BATCH/control/$index.start"
  limit=$(($(date +%s)+1800))
  while ! grep -q '^WAITING' "$R/run.log"; do
    [ ! -e "$COLA_DIR/STOP" ] || exit 130
    kill -0 "$BP" 2>/dev/null || exit 6
    [ "$(date +%s)" -lt "$limit" ] || exit 6
    sleep 1
  done
  event prefill_done
  gate decode
  thermal_edge decode_start
  event go
  touch "$R/go"
  wait_signal "$BATCH/control/$index.done"
  event prompt_done
  thermal_edge decode_end
  kill "$MP" 2>/dev/null || true
  wait "$MP" 2>/dev/null || true
  MP=
  battery > "$R/battery_after.txt"
  dumpsys power | grep -E 'mWakefulness=|Display Power: state=' > "$R/screen_after.txt" || true
  ! grep -q '^FAIL' "$R/run.log" || exit 6
  if [ "$layers" != none ]; then
    snapshot_cache after || exit 7
    for f in "$R"/before_*.header; do
      name=$(basename "$f")
      cmp -s "$f" "$R/after_${name#before_}" || { event 'FAIL cache changed'; exit 7; }
    done
  fi
  # Complete before acknowledging: an interruption cannot erase earlier prompts.
  touch "$R/FINISHED"
  touch "$BATCH/control/$index.ack"
  index=$((index+1))
done < "$BATCH/cases.txt"
rc=0; wait "$BP" || rc=$?; BP=
[ "$rc" = 0 ] || exit 6
touch "$BATCH/FINISHED"
