#!/bin/sh
# Final full-data runs, one short-lived process per seed (memory safety).
# $1 = JSON overrides for V2Config, then one or more seeds.
set -u
WT="<repo>/.claude/worktrees/agent-a08f22fcece721b34"
W="<work>"
export PYTHONPATH="$WT/src;$WT"
export AIREWS_DATA_ROOT="<repo>/data"

OVERRIDES="$1"
shift
cd "$WT" || exit 1
for SEED in "$@"; do
  echo "=== final seed $SEED starting at $(date +%H:%M:%S)" >> "$W/final.log"
  python scripts/train_visual_classifier_v2.py \
      --cache-dir "$W/cache" --results-dir "$W/results" \
      final --epochs 6 --patience 6 --seeds "$SEED" \
      --overrides "$OVERRIDES" \
      --weights-tmp-dir "$W/weights" >> "$W/final.log" 2>&1
  echo "=== final seed $SEED finished rc=$? at $(date +%H:%M:%S)" >> "$W/final.log"
done
echo "ALL FINAL RUNS DONE"
