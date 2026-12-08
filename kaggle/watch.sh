#!/usr/bin/env bash
# Watch a Kaggle kernel: re-push if it stays QUEUED too long, download outputs when COMPLETE.
# usage: kaggle/watch.sh <owner/slug> <token-file> <build-dir> <out-dir> [max_queue_minutes]
set -u
K="$1"; TOKF="$2"; BUILD="$3"; OUT="$4"; MAXQ="${5:-25}"
KG="../.venv-kaggle/Scripts/kaggle"
export KAGGLE_API_TOKEN="$(cat "$TOKF")"
q=0
for i in $(seq 1 400); do
  s=$(timeout 60 $KG kernels status "$K" 2>&1 | tail -1)
  case "$s" in
    *COMPLETE*) break;;
    *ERROR*|*CANCEL*) echo "status: $s"; break;;
    *QUEUED*) q=$((q+1)); if [ "$q" -ge "$MAXQ" ]; then
                 echo "queued ${q}min -> re-push"; timeout 300 $KG kernels push -p "$BUILD" 2>&1 | tail -1; q=0; fi;;
    *) q=0;;
  esac
  sleep 60
done
echo "final: $s"
mkdir -p "$OUT"
for j in 1 2 3 4 5 6; do
  timeout 900 $KG kernels output "$K" -p "$OUT" >/dev/null 2>&1
  [ -f "$OUT/log.txt" ] && break
done
grep -E "A0 exact|base model|^\[(dev|test|full)\]|FAILED|ALL DONE" "$OUT/log.txt"
