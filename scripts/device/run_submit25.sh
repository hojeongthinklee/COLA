#!/system/bin/sh
# Delayed accelerator submission at the motivation setup (2026-10-17): Qwen3-4B + DFlash, the same 25 streamed layers as the
# app experiments (F25), GSM8K prompt 1. Earlier numbers used N=16 (GPU, gf.sh) and N=36 (NPU, ob.sh).
# GPU (current lib baaef534, tree_spec_dflash, cache4b_draft, COUNTERS on, 320 tokens):
#   slots 2 / 4 x PREFLUSH off / on, two reps (second reversed). Metrics: tok/s, round = draft + verify + commit,
#   [diag] per graph: fills, io_wait, graph -> io_wait per fill (host wait per streamed-layer read).
#   Then slots 2 x PREFLUSH off / on once more with kgsl ftrace (adreno_cmdbatch_submitted: which thread submitted; no observer
#   effect, unlike OpenCL profiling) -> submitter shares.
# NPU (COLA_NPU_* in config.sh, slots 2, 128 tokens, STATS on):
#   OPBATCH 16 / 1024 (upstream default) x PRESUBMIT off / on, two reps. Metrics: tok/s, round, stream-stats (slot wait).
# Prediction: GPU slots 2: PREFLUSH -7..-10 % round, io_wait/fill ~19.7 -> ~16.8 ms; slots 4: small (+-3 %), extra slots hide
# the late submission. NPU: -6..-12 %, larger at OPBATCH 1024; slot wait ~80-95 -> ~0-2 ms per graph.
# Rest to skin < 34 C (>= 45 s) before every run.
. "$(dirname "$0")/config.sh"
D=$COLA_BIN
H=$COLA_DIR
O=$H/iobench/submit25; mkdir -p $O; rm -f $O/*
T=$COLA_MODEL_4B
F=$COLA_DRAFT_4B
F25="0,2,3,5,6,7,9,10,12,13,15,16,18,19,20,22,23,25,26,28,29,30,32,33,35"
TR=/sys/kernel/tracing
EV="kgsl/adreno_cmdbatch_submitted kgsl/adreno_cmdbatch_retired kgsl/adreno_drawctxt_wait_start kgsl/adreno_drawctxt_wait_done"
skin() { for z in /sys/class/thermal/thermal_zone*; do
  if [ "$(cat $z/type 2>/dev/null)" = skin-msm-therm ]; then cat $z/temp; return; fi; done; }
rest() { sleep 45; i=45; while [ $i -lt 400 ]; do t=$(skin); [ -z "$t" ] && return
  if [ $t -lt 34000 ]; then return; fi; sleep 5; i=$((i+5)); done; }
summ() {   # log
  grep -h DFTree $1 | sed 's/.*ms = \([0-9.]*\) tok.*mean_accept=\([0-9.]*\)/\1 t\/s acc \2/' | tr -d '\n'
  grep -h "phase/round" $1 | sed 's/.*draft=\([0-9.]*\) .*verify=\([0-9.]*\) commit=\([0-9.]*\).*/ \1 \2 \3/' |
    awk '{ printf "  ROUND %.1f (draft %s verify %s commit %s)", $1+$2+$3, $1, $2, $3 }'
  grep -q DFTree $1 || printf "  FAILED"
  echo
}
gpu() {   # tag slots preflush trace(0/1)
  rest; s0=$(skin)
  cd $D
  if [ "$3" = 1 ]; then PF="GGML_OPENCL_STREAM_PREFLUSH=1"; else PF="GGML_OPENCL_STREAM_NOOP=1"; fi
  if [ "$4" = 1 ]; then
    echo 0 > $TR/tracing_on; echo > $TR/trace; echo 16384 > $TR/buffer_size_kb
    for e in $EV; do echo 1 > $TR/events/$e/enable; done; echo 1 > $TR/tracing_on
  fi
  timeout 300 env LD_LIBRARY_PATH=$D GGML_OPENCL_STREAM_XFORM_CACHE=1 GGML_OPENCL_STREAM_CACHE_DIR=$COLA_CACHE_4B \
    GGML_OPENCL_STREAM_COUNTERS=1 GGML_OPENCL_STREAM_LAYERS="$F25" GGML_OPENCL_STREAM_SLOTS=$2 $PF \
    ./tree_spec_dflash $T $F 99 320 15 0 0 $COLA_PROMPTS/eval30/gsm8k/gsm8k_1.txt 1 1 1 1 > $O/$1.log 2>&1
  if [ "$4" = 1 ]; then
    echo 0 > $TR/tracing_on; for e in $EV; do echo 0 > $TR/events/$e/enable; done
    cat $TR/trace > $O/$1.trace; echo > $TR/trace; echo 1408 > $TR/buffer_size_kb
  fi
  printf "%-8s slots=%s pf=%s skin %s->%s " "$1" "$2" "$3" "$s0" "$(skin)" >> $O/out.txt
  summ $O/$1.log >> $O/out.txt
  grep -h "\[diag\] graph#" $O/$1.log | awk 'NR>1 {
      for (i=1;i<=NF;i++) {
        if ($i ~ /^fills=/)   { split($i,a,"="); f+=a[2] }
        if ($i ~ /^io_wait=/) { split($i,a,"="); sub(/ms.*/,"",a[2]); w+=a[2] }
        if ($i ~ /^graph=/)   { split($i,a,"="); sub(/ms.*/,"",a[2]); g+=a[2] }
      } n++ }
    END { if (n) printf "    DIAG graphs %d fills %.1f io_wait %.1f graph %.1f | io_wait/fill %.2f\n", n, f/n, w/n, g/n, w/f }' >> $O/out.txt
}
npu() {   # tag opbatch presubmit
  rest; s0=$(skin)
  cd $COLA_NPU_BIN
  if [ "$3" = 1 ]; then PS=GGML_HEXAGON_STREAM_PRESUBMIT=1; else PS=GGML_HEXAGON_STREAM_NOOP=1; fi
  timeout 500 env LD_LIBRARY_PATH=$COLA_NPU_BIN:/vendor/lib64 ADSP_LIBRARY_PATH=$COLA_NPU_BIN \
    GGML_HEXAGON_NO_MM_ROW_LIMIT=1 GGML_HEXAGON_OPPOLL=1 GGML_HEXAGON_MM_PIPELINE_MIN=4 LLAMA_FA=1 GGML_HEXAGON_OPBATCH=$2 \
    GGML_HEXAGON_STREAM_LAYERS=$F25 GGML_HEXAGON_STREAM_FILE=$COLA_NPU_LAYERS GGML_HEXAGON_STREAM_SLOTS=2 GGML_HEXAGON_STREAM_STATS=1 $PS \
    ./tree_spec_dflash_npu $COLA_NPU_MODEL $F 99 128 15 0 0 $COLA_PROMPTS/eval30/gsm8k/gsm8k_1.txt 0 0 1 1 > $O/$1.log 2>&1
  printf "%-10s ob=%-4s ps=%s skin %s->%s " "$1" "$2" "$3" "$s0" "$(skin)" >> $O/out.txt
  summ $O/$1.log >> $O/out.txt
  grep -h "stream-stats" $O/$1.log | awk 'NR>1 { n++; f+=$6; g+=$8; r+=$10; c+=$12; w+=$14; d+=$19 }
    END { if (n) printf "    STAT graph %.1f read %.1f copy %.1f wait %.1f drain %.1f rest %.1f | fill %.2f\n",
      g/n, r/n, c/n, w/n, d/n, (g-r-c-w-d)/n, (r+c)/f }' >> $O/out.txt
}
echo "gpu lib $(md5sum $D/libggml-opencl.so | cut -c1-8)" >> $O/out.txt
for x in g2off:2:0 g2on:2:1 g4off:4:0 g4on:4:1 g4on_b:4:1 g4off_b:4:0 g2on_b:2:1 g2off_b:2:0; do
  t=${x%%:*}; r=${x#*:}; gpu $t ${r%%:*} ${r##*:} 0
done
gpu kt_off 2 0 1; gpu kt_on 2 1 1
echo "npu lib $(md5sum $COLA_NPU_BIN/libggml-hexagon.so | cut -c1-8)" >> $O/out.txt
for x in o1024_off:1024:0 o1024_on:1024:1 o16_off:16:0 o16_on:16:1 o16_on_b:16:1 o16_off_b:16:0 o1024_on_b:1024:1 o1024_off_b:1024:0; do
  t=${x%%:*}; r=${x#*:}; npu $t ${r%%:*} ${r##*:}
done
echo "tracing_on=$(cat $TR/tracing_on) buf=$(cat $TR/buffer_size_kb)" >> $O/out.txt
echo SUBMIT25DONE >> $O/out.txt
