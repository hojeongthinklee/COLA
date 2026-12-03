#!/system/bin/sh
# One configuration x one prompt, one model load (shell process; started by scripts/host/run_throughput.py for cache
# preparation and single-prompt runs, and by scripts/host/run_wread.py for the read-window sweep).
# Usage: run_one.sh TAG MODEL MODE LAYERS SLOTS PREFLUSH K PIECE ORDER SUFFIX CACHE DATASET PROMPT TOKENS PHASE
#   MODEL   4b | 8b                         MODE    spec | ar
#   LAYERS  none | list of streamed layers  SLOTS   streaming slots        PREFLUSH 0 | 1
#   K PIECE windowed reader: K pieces of PIECE MiB in flight (0 0 = one pread per layer)   ORDER shuffle | split | -
#   SUFFIX  - | tensor-name suffixes (FlexInfer-style per-tensor streaming)                CACHE full | flex_ffn | flex_gate_qkv
#   PHASE   prep (writes the transformed-weight cache, 16 tokens) | measure
# Load and prefill, then wait for the decode-start gate (common.sh), then decode TOKENS tokens. Output in
# $COLA_DIR/results/TAG/: run.log, config.txt, therm.txt, thermal_edges.txt, events.txt, cache headers, FINISHED.
# COLA_TIMELINE=1 (env) also writes the flash-read timeline (timeline.csv).
set -eu
. "$(dirname "$0")/config.sh"
[ "$#" = 15 ] || exit 2
tag=$1; model=$2; mode=$3; layers=$4; slots=$5; pf=$6; k=$7; piece=$8; order=$9
shift 9
suffix=$1; cache=$2; ds=$3; prompt=$4; TOK=$5; phase=$6
case "$tag" in ''|*[!a-zA-Z0-9_-]*) exit 2;; esac
case "$cache" in full|flex_ffn|flex_gate_qkv) ;; *) exit 2;; esac
case "$ds" in gsm8k|humaneval|mtbench) ;; *) exit 2;; esac
case "$mode" in spec|ar) ;; *) exit 2;; esac
case "$phase" in prep|measure) ;; *) exit 2;; esac
case "$order" in shuffle|split|-) ;; *) exit 2;; esac
case "$layers" in none) ;; *[!0-9,-]*|'') exit 2;; esac
for val in "$slots" "$pf" "$k" "$piece" "$prompt" "$TOK"; do
  case "$val" in ''|*[!0-9]*) exit 2;; esac
done
R=$COLA_DIR/results/$tag
P=$COLA_PROMPTS/$ds/${ds}_$prompt.txt
. "$(dirname "$0")/common.sh"
[ ! -e "$R" ] || { echo "Refusing to overwrite $R"; exit 2; }
[ -f "$P" ] && [ -f "$T" ] && [ -x "$D/tree_spec_dflash" ] || exit 2
[ "$mode" = ar ] || [ -f "$F" ] || exit 2
mkdir -p "$R" "$C"
export LLAMA_WAIT_FILE=$R/go
[ "${COLA_TIMELINE:-0}" != 1 ] || export LLAMA_ROUND_LOG=1 GGML_OPENCL_STREAM_TIMELINE=$R/timeline.csv
cd "$R"
{
  echo "model=$model mode=$mode layers=$layers slots=$slots preflush=$pf workers=$k piece_MiB=$piece order=$order suffix=$suffix tokens=$TOK phase=$phase"
  env | sort | grep -E '^(LLAMA_|GGML_OPENCL_|LD_LIBRARY_PATH=)'
  sha256sum "$D/tree_spec_dflash" "$D/libggml-opencl.so" "$D/libllama.so" "$P" "$0"
} > config.txt
if [ "$phase" = measure ] && [ "$layers" != none ]; then
  [ -f "$C/READY.json" ] || { echo 'Cache prep missing'; exit 7; }
  snapshot_cache before || exit 7
fi
battery > battery_before.txt
dumpsys power | grep -E 'mWakefulness=|Display Power: state=' > screen_before.txt || true
gate load
grep -q 'mWakefulness=Awake' screen_before.txt || exit 5
monitor & MP=$!
event launch
"$D/tree_spec_dflash" "$T" "$F" 99 "$TOK" "$BUD" 0 0 "$P" 1 1 1 1 > run.log 2>&1 & BP=$!
deadline=$(($(date +%s)+1800))
while ! grep -q '^WAITING' run.log; do
  [ ! -e "$COLA_DIR/STOP" ] || exit 130
  kill -0 "$BP" 2>/dev/null || { event 'FAIL before gate'; exit 6; }
  [ "$(date +%s)" -lt "$deadline" ] || exit 6
  sleep 1
done
event prefill_done
gate decode
thermal_edge decode_start
event go
touch go
deadline=$(($(date +%s)+900))
while kill -0 "$BP" 2>/dev/null; do
  [ ! -e "$COLA_DIR/STOP" ] || exit 130
  [ "$(date +%s)" -lt "$deadline" ] || exit 6
  sleep 1
done
rc=0; wait "$BP" || rc=$?; BP=
thermal_edge decode_end
event "done rc=$rc"
kill "$MP" 2>/dev/null || true
wait "$MP" 2>/dev/null || true
MP=
battery > battery_after.txt
dumpsys power | grep -E 'mWakefulness=|Display Power: state=' > screen_after.txt || true
[ "$rc" = 0 ] && ! grep -q '^FAIL' run.log || exit 6
if [ "$layers" != none ]; then
  snapshot_cache after || exit 7
  if [ "$phase" = measure ]; then
    for f in "$R"/before_*.header; do
      name=$(basename "$f"); cmp -s "$f" "$R/after_${name#before_}" || { event 'FAIL cache changed during measurement'; exit 7; }
    done
  fi
fi
touch FINISHED
