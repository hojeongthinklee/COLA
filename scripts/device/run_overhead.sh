#!/system/bin/sh
# Runtime overhead per read method (2026-11-12): CPU utilization, GPU utilization and round latency during decoding.
# LLM = llm18.sh (Qwen3-4B + DFlash, 18 evenly spaced streamed layers, slots 4 + PREFLUSH, GSM8K prompt 1, past EOG).
# Usage: run_overhead.sh COND [SECS]   COND as llm18.sh (full = Default, idle, seq1, win3 = Ours, res). Window = SECS (20)
# of decoding from the gate opening, nothing else running. Output $COLA_DIR/overhead/<COND>/:
#   cpu0.txt / cpu1.txt  /proc/stat cpu line + per-thread "tid comm utime stime" (ticks) at window start / end
#   cpu.csv              every INT s (3rd arg, 0.5): "T <uptime>", /proc/stat cpu0..cpu7 lines (per-core, all processes), then "tid comm run_ns" per thread (schedstat, ns resolution)
#   gpu.csv              every INT s: uptime, gpubusy "busy total" (us; the node resets on read), gpuclk (Hz)
#   llm_<COND>.log       harness log with RND wall_ms lines (round latency = successive differences)
. "$(dirname "$0")/config.sh"
c=$1; SECS=${2:-20}; INT=${3:-0.5}
H=$COLA_DIR
O=$H/overhead/$c; mkdir -p $O; rm -f $O/*
K=/sys/class/kgsl/kgsl-3d0
skin() { for z in /sys/class/thermal/thermal_zone*; do
  if [ "$(cat $z/type 2>/dev/null)" = skin-msm-therm ]; then cat $z/temp; return; fi; done; }
snap() {   # $1 = output file
  { head -1 /proc/stat
    for t in /proc/$p/task/*; do
      s=$(cat $t/stat 2>/dev/null) || continue
      echo "$s" | awk '{ i = index($0, ") "); n = substr($0, index($0, "(") + 1, i - index($0, "(") - 1); gsub(/ /, "_", n);
                         split(substr($0, i + 2), f, " "); print $1, n, f[12], f[13] }'
    done; } > $1; }
echo "start $(sh $H/llm18.sh start $c $O)" > $O/out.txt
p=$(cat $O/pid_$c)
k=0; while [ $k -lt 900 ] && [ $(skin) -ge 40000 ]; do sleep 10; k=$((k+10)); done
echo "skin_start $(skin) thermal_pwrlevel $(cat $K/thermal_pwrlevel)" >> $O/out.txt
cat $K/gpubusy > /dev/null   # reset the busy accumulator
snap $O/cpu0.txt; u0=$(cut -d' ' -f1 /proc/uptime); e0=$(date +%s%3N)
sh $H/llm18.sh go $c $O
n=$(awk -v s=$SECS -v d=$INT 'BEGIN { print int(s / d + 0.5) }'); i=0
while [ $i -lt $n ]; do
  sleep $INT; echo "$(cut -d' ' -f1 /proc/uptime) $(cat $K/gpubusy) $(cat $K/gpuclk)" >> $O/gpu.csv
  { echo "T $(cut -d' ' -f1 /proc/uptime)"; grep '^cpu[0-9]' /proc/stat
    for t in /proc/$p/task/*; do echo "${t##*/} $(tr ' ' _ < $t/comm) $(cut -d' ' -f1 $t/schedstat)"; done; } >> $O/cpu.csv
  i=$((i+1)); done
snap $O/cpu1.txt; u1=$(cut -d' ' -f1 /proc/uptime); e1=$(date +%s%3N)
echo "window uptime $u0 $u1 epoch_ms $e0 $e1 skin_end $(skin) thermal_pwrlevel $(cat $K/thermal_pwrlevel) alive $(sh $H/llm18.sh alive $c $O)" >> $O/out.txt
echo "stop $(sh $H/llm18.sh stop $c $O)" >> $O/out.txt
echo OVERHEADDONE >> $O/out.txt
