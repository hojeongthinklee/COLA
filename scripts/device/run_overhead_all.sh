#!/system/bin/sh
# Runtime overhead, remaining read methods after Default (2026-11-12): Priority, Sequential, Ours, 20 s each, 0.5 s samples.
. "$(dirname "$0")/config.sh"
H=$COLA_DIR
rm -f $H/overhead/alldone
for c in idle seq1 win3; do sh $H/run_overhead.sh $c 20 0.5; done
echo ALLDONE > $H/overhead/alldone
