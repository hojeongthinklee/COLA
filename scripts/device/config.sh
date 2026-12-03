#!/system/bin/sh
# Device paths for the device scripts. Every scripts/device/*.sh sources this file from its own directory, so push the whole
# scripts/device/ directory to $COLA_DIR. Each value can be overridden from the environment.
: ${COLA_DIR:=/data/local/tmp/cola}                       # scripts, prompts and per-experiment output directories
: ${COLA_BIN:=$COLA_DIR/bin}                              # tree_spec_dflash + libllama.so, libggml*.so, libc++_shared.so
: ${COLA_MODEL_4B:=$COLA_DIR/models/Qwen3-4B-Q4_0.gguf}
: ${COLA_DRAFT_4B:=$COLA_DIR/models/Qwen3-4B-DFlash-Q4fc16.gguf}
: ${COLA_MODEL_8B:=$COLA_DIR/models/Llama-3.1-8B-Instruct-Q4_0.gguf}
: ${COLA_DRAFT_8B:=$COLA_DIR/models/Llama-3.1-8B-DFlash-Q4fc16.gguf}
: ${COLA_CACHE_4B:=$COLA_DIR/cache/4b}                    # transformed-weight caches (GGML_OPENCL_STREAM_XFORM_CACHE),
: ${COLA_CACHE_8B:=$COLA_DIR/cache/8b}                    # written on the first streamed run
: ${COLA_CACHE_4B_FLEX:=$COLA_DIR/cache/4b_flex}          # FlexInfer-style baseline (per-tensor streaming)
: ${COLA_CACHE_8B_FLEX:=$COLA_DIR/cache/8b_flex}
: ${COLA_PROMPTS:=$COLA_DIR/prompts}                      # datasets/ output: eval30/, eval10/, lb/, lb_v1/
# COLA's in-flight read window (the win3 / win condition): PIECE MiB x INFLIGHT pieces = W*. 1 x 3 = 3 MiB is the W*
# measured on the Mobile HDK; on another device find W* first (README, "In-flight window W*") and set it here.
: ${COLA_WIN_PIECE:=1}
: ${COLA_WIN_INFLIGHT:=3}
# NPU (ggml-hexagon) part of run_submit25.sh only
: ${COLA_NPU_BIN:=$COLA_DIR/bin-npu}                      # tree_spec_dflash_npu + libggml-hexagon.so + libggml-htp-v75.so
: ${COLA_NPU_MODEL:=$COLA_DIR/models/Qwen3-4B-embQ8_0.gguf}
: ${COLA_NPU_LAYERS:=$COLA_DIR/models/layers.bin}         # repacked streamed layers (GGML_HEXAGON_REPACK_DUMP)
export COLA_DIR COLA_BIN COLA_MODEL_4B COLA_DRAFT_4B COLA_MODEL_8B COLA_DRAFT_8B COLA_CACHE_4B COLA_CACHE_8B COLA_CACHE_4B_FLEX \
       COLA_CACHE_8B_FLEX COLA_PROMPTS COLA_WIN_PIECE COLA_WIN_INFLIGHT COLA_NPU_BIN COLA_NPU_MODEL COLA_NPU_LAYERS
