#!/system/bin/sh
# Shared by run_one.sh and run_batch.sh (sourced after config.sh): the harness environment of one configuration, the
# decode-start gate, the sampler and the cache-header check. The caller sets
#   model mode layers slots pf k piece order suffix cache   the configuration (see run_one.sh)
#   R                                                       the directory the current run writes to
# No root: skin comes from the thermal HAL, clocks and zone temperatures from readable sysfs nodes, memory from kgsl.

case "$model" in
  4b) T=$COLA_MODEL_4B; F=$COLA_DRAFT_4B; BUD=$COLA_BUDGET_4B;;
  8b) T=$COLA_MODEL_8B; F=$COLA_DRAFT_8B; BUD=$COLA_BUDGET_8B;;
  *) exit 2;;
esac
D=$COLA_BIN
C=$COLA_CACHE/$model/$cache

export LD_LIBRARY_PATH=$D LLAMA_NCTX=2048 LLAMA_NCTX_DRAFT=2048 LLAMA_DRAFT_NUBATCH=32 LLAMA_PRINT_TOKENS=1
[ "${COLA_EOG_STOP:-0}" = 1 ] || export LLAMA_NO_EOG_STOP=1      # default: exactly TOK tokens, decoding past EOG
export GGML_OPENCL_Q4_0_GEMM_SPLITK=auto GGML_OPENCL_F16_GQA_FOLD=1
export GGML_OPENCL_F16_STRIDED_A=1 GGML_OPENCL_F16_BN16=1
if [ "$mode" = ar ]; then
  export LLAMA_AR_ONLY=1 GGML_OPENCL_Q6K_GEMM=0
else
  export GGML_OPENCL_Q6K_GEMM=1 GGML_OPENCL_TRANS_WEIGHT_MAX_ELEMS=1000000000
fi
if [ "$layers" != none ]; then
  export GGML_OPENCL_STREAM_XFORM_CACHE=1 GGML_OPENCL_STREAM_CACHE_DIR=$C
  export GGML_OPENCL_STREAM_LAYERS=$layers GGML_OPENCL_STREAM_SLOTS=$slots
  [ "$pf" = 0 ] || export GGML_OPENCL_STREAM_PREFLUSH=1
  if [ "$k" != 0 ]; then          # windowed reader: k pieces of `piece` MiB in flight; k = 0 is one pread per layer
    export GGML_OPENCL_STREAM_INFLIGHT=$k GGML_OPENCL_STREAM_PIECE=$piece
    [ "$order" = - ] || export GGML_OPENCL_STREAM_ORDER=$order
  fi
  [ "$suffix" = - ] || export GGML_OPENCL_STREAM_SUFFIX=$suffix
fi

CF=/sys/devices/system/cpu/cpufreq
KG=/sys/class/kgsl/kgsl-3d0
P0=$COLA_CPU0_MAX; P6=$COLA_CPU6_MAX; GM=$COLA_GPU_MAX
cpupaths=""; for i in $COLA_CPU_ZONES; do cpupaths="$cpupaths /sys/class/thermal/thermal_zone$i/temp"; done
gpupaths=""; for i in $COLA_GPU_ZONES; do gpupaths="$gpupaths /sys/class/thermal/thermal_zone$i/temp"; done
skin() { dumpsys thermalservice | sed -n '/^Current temperatures from HAL/,/^Current cooling/p' | grep -m1 'mName=SKIN' | sed 's/.*mValue=\([0-9.]*\).*/\1/'; }
cpu_temperature() { cat $cpupaths | sort -n | tail -1; }
gpu_temperature() { cat $gpupaths | sort -n | tail -1; }
battery() { dumpsys battery | grep -E '^  (AC|USB|Wireless|Dock) powered:|^  level:|^  temperature:'; }
event() { echo "$(date +%s%N) $*" >> "$R/events.txt"; }
BP=; MP=
cleanup() {
  [ -z "$BP" ] || kill "$BP" 2>/dev/null || true
  [ -z "$MP" ] || kill "$MP" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# gate load   : battery floor (and charger, if COLA_REQUIRE_UNPLUGGED=1) only; loading and prefill heat the phone anyway
# gate decode : wait until skin, CPU, GPU and battery temperatures are under the gate and no clock is capped, on two
#               checks five seconds apart
gate() {
  phase=$1; stable=0
  deadline=$(($(date +%s)+1200))
  while :; do
    [ ! -e "$COLA_DIR/STOP" ] || exit 130
    b=$(battery); level=$(echo "$b" | sed -n 's/^  level: //p')
    [ "$level" -ge "$COLA_MIN_BATTERY" ] || { event "STOP battery below experiment floor $COLA_MIN_BATTERY"; exit 5; }
    if [ "$COLA_REQUIRE_UNPLUGGED" = 1 ] && echo "$b" | grep -q 'powered: true'; then event 'STOP charger connected'; exit 5; fi
    if [ "$phase" = load ]; then event "load_check battery=$level"; return; fi
    s=$(skin || true); c=$(cpu_temperature); g=$(gpu_temperature); bt=$(echo "$b" | sed -n 's/^  temperature: //p')
    if [ -n "$s" ] && [ "$(echo "$s" | awk '{printf "%d", $1*10}')" -lt "$COLA_GATE_SKIN_DC" ] &&
       [ "$c" -le "$COLA_GATE_CPU_MC" ] && [ "$g" -le "$COLA_GATE_GPU_MC" ] && [ "$bt" -le "$COLA_GATE_BATTERY_DC" ] &&
       [ "$(cat $CF/policy0/scaling_max_freq)" = "$P0" ] &&
       [ "$(cat $CF/policy6/scaling_max_freq)" = "$P6" ] &&
       [ "$(cat $KG/max_gpuclk)" = "$GM" ]; then
      stable=$((stable+1))
      if [ "$stable" -ge 2 ]; then
        event "gate_ok skin=$s cpu_mC=$c gpu_mC=$g battery_temp=$bt battery=$level stable_checks=$stable"; return
      fi
    else
      stable=0
    fi
    [ "$(date +%s)" -lt "$deadline" ] || { event 'STOP cooling timeout'; exit 5; }
    sleep 5
  done
}
monitor() {
  echo 'epoch_ns skin_C cpu0_max cpu6_max gpu_max kgsl_bytes memavail_kB gpu_cur_Hz cpu_temp_mC gpu_temp_mC' > "$R/therm.txt"
  while :; do
    s=$(skin)
    p0=$(cat $CF/policy0/scaling_max_freq); p6=$(cat $CF/policy6/scaling_max_freq); gm=$(cat $KG/max_gpuclk)
    kg=$(cat /sys/class/kgsl/kgsl/page_alloc); ma=$(awk '/MemAvailable/{print $2}' /proc/meminfo); gc=$(cat $KG/devfreq/cur_freq)
    echo "$(date +%s%N) $s $p0 $p6 $gm $kg $ma $gc $(cpu_temperature) $(gpu_temperature)" >> "$R/therm.txt"
    sleep "$COLA_SAMPLE_S"
  done
}
# First 4 KiB of every cache file before and after a measured run: the run must not have rewritten the cache.
snapshot_cache() {
  prefix=$1; found=0
  for f in "$C"/*.cache; do
    [ -f "$f" ] || continue
    found=1
    dd if="$f" of="$R/${prefix}_$(basename "$f").header" bs=4096 count=1 2>/dev/null
  done
  [ "$found" = 1 ]
}
thermal_edge() {
  label=$1
  b=$(battery || true)
  bt=$(echo "$b" | sed -n 's/^  temperature: //p')
  printf '%s %s %s %s %s %s %s %s\n' "$label" "$(date +%s%N)" \
    "$(skin || true)" "$(cpu_temperature)" "$(gpu_temperature)" "$bt" \
    "$(cat $CF/policy0/scaling_max_freq)" "$(cat $KG/max_gpuclk)" >> "$R/thermal_edges.txt"
}
