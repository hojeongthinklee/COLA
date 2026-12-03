#!/usr/bin/env bash
# Test photos for the gallery app-latency runs (2026-10-05; recorded as a script 2026-11-06).
# Downloads 100 photo-sized JPEGs (4032x3024, Lorem Picsum, ~96 MB) on the laptop, pushes them to the device's
# /sdcard/DCIM/LLMBench/ and registers them with the media provider, so the gallery shows one 100-photo album
# (bucket_display_name LLMBench; bucket_id -1504688267 on both the SM8650 board and the S25).
# Picsum ids start at 10 and go up; missing ids and files under 200 KB are skipped, so the names (IMG_<id>.jpg) have gaps.
#   bash spec/tools/fetch_test_photos.sh <adb serial> [photo dir]
# Remove afterwards with: adb -s <serial> shell rm -r /sdcard/DCIM/LLMBench  (then rescan, as below).
set -eu
SER=$1
DIR=${2:-photos}
mkdir -p "$DIR"
ok=$(ls "$DIR"/IMG_*.jpg 2>/dev/null | wc -l)
for i in $(seq 10 200); do
  [ "$ok" -ge 100 ] && break
  f="$DIR/IMG_$(printf %04d "$i").jpg"
  [ -f "$f" ] && continue
  if curl -s -L -f -o "$f" "https://picsum.photos/id/$i/4032/3024.jpg" && [ "$(stat -c %s "$f")" -gt 200000 ]; then
    ok=$((ok + 1))
  else
    rm -f "$f"
  fi
done
echo "photos: $(ls "$DIR"/IMG_*.jpg | wc -l) in $DIR ($(du -sh "$DIR" | cut -f1))"
export MSYS_NO_PATHCONV=1
adb -s "$SER" shell mkdir -p /sdcard/DCIM/LLMBench
adb -s "$SER" push "$DIR/." /sdcard/DCIM/LLMBench/ | tail -1
adb -s "$SER" shell content call --uri content://media/ --method scan_volume --arg external_primary > /dev/null
sleep 5
adb -s "$SER" shell "content query --uri content://media/external/images/media --projection bucket_id --where \"bucket_display_name='LLMBench'\" | wc -l" \
  | sed 's/^/registered: /'
