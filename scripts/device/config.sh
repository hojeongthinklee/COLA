#!/system/bin/sh
# Defaults of the device scripts on the Galaxy S25. scripts/device/*.sh source this file from their own directory, so
# push the whole scripts/device/ directory to $COLA_DIR. Every value can be overridden from the environment.
# The host scripts start the device scripts with an empty environment plus the paths, models, draft budgets and clock
# limits of scripts/host/config.json, so set those there: the values below then matter only when a device script is
# started by hand. The read window and piece order are arguments of run_one.sh / the batch manifest (config.json: ours).
: ${COLA_DIR:=/data/local/tmp/cola}                       # scripts, prompts, caches and per-experiment output directories
: ${COLA_BIN:=$COLA_DIR/bin}                              # tree_spec_dflash, tree_spec_dflash_batch, libllama.so, libggml*.so, libomp.so
: ${COLA_MODEL_4B:=$COLA_DIR/models/Qwen3-4B-Q4_0.gguf}
: ${COLA_DRAFT_4B:=$COLA_DIR/models/Qwen3-4B-DFlash-Q4fc16.gguf}
: ${COLA_MODEL_8B:=$COLA_DIR/models/Llama-3.1-8B-Q4_0-embQ8_0.gguf}
: ${COLA_DRAFT_8B:=$COLA_DIR/models/Llama-3.1-8B-DFlash-Q4fc16.gguf}
: ${COLA_BUDGET_4B:=15}                                   # draft tree budget
: ${COLA_BUDGET_8B:=9}
: ${COLA_CACHE:=$COLA_DIR/cache}                          # transformed-weight caches: $COLA_CACHE/<4b|8b>/<full|flex_ffn|flex_gate_qkv>
: ${COLA_PROMPTS:=$COLA_DIR/prompts/eval30}               # datasets/make_eval30.py output: <dataset>/<dataset>_<n>.txt
# Decode-start gate, checked after prefill (the phone has no root: thermal HAL skin, readable thermal zones, battery).
: ${COLA_GATE_SKIN_DC:=365}                               # skin below this, in 0.1 C
: ${COLA_GATE_CPU_MC:=45000}                              # hottest CPU zone at or below this, in 0.001 C
: ${COLA_GATE_GPU_MC:=40000}                              # hottest GPU zone at or below this
: ${COLA_GATE_BATTERY_DC:=370}                            # battery temperature at or below this, in 0.1 C
: ${COLA_MIN_BATTERY:=60}                                 # stop below this battery level (percent)
: ${COLA_REQUIRE_UNPLUGGED:=0}                            # 1: stop when a charger is connected (adb over Wi-Fi runs)
: ${COLA_SAMPLE_S:=2}                                     # thermal / clock / memory sampling period during a run
: ${COLA_CPU0_MAX:=3532800}                               # nominal clock caps of the SM8750; a lower value during decode is flagged
: ${COLA_CPU6_MAX:=4473600}
: ${COLA_GPU_MAX:=1200000000}
: ${COLA_CPU_ZONES:="1 2 3 4 5 6 7 8 9 10 11 12 16 17 18 19"}   # thermal_zone numbers of the CPU sensors
: ${COLA_GPU_ZONES:="23 24 25 26 27 28 29 30"}                   # and of the GPU sensors (gpuss-0..7)
export COLA_DIR COLA_BIN COLA_MODEL_4B COLA_DRAFT_4B COLA_MODEL_8B COLA_DRAFT_8B COLA_BUDGET_4B COLA_BUDGET_8B COLA_CACHE \
       COLA_PROMPTS COLA_GATE_SKIN_DC COLA_GATE_CPU_MC COLA_GATE_GPU_MC \
       COLA_GATE_BATTERY_DC COLA_MIN_BATTERY COLA_REQUIRE_UNPLUGGED COLA_SAMPLE_S COLA_CPU0_MAX COLA_CPU6_MAX COLA_GPU_MAX \
       COLA_CPU_ZONES COLA_GPU_ZONES
