#!/bin/sh
# One short-lived process per ablation cell, so memory is released between runs
# (the single long process was reaped for memory pressure).
set -u
WT="<repo>/.claude/worktrees/agent-a08f22fcece721b34"
W="<work>"
export PYTHONPATH="$WT/src;$WT"
export AIREWS_DATA_ROOT="<repo>/data"

cd "$WT" || exit 1
for RUN in "$@"; do
  echo "=== starting $RUN at $(date +%H:%M:%S)" >> "$W/ablate.log"
  python scripts/train_visual_classifier_v2.py \
      --cache-dir "$W/cache" --results-dir "$W/results" \
      ablate --epochs 5 --patience 6 --train-subsample 5000 --val-subsample 3000 \
      --only "$RUN" >> "$W/ablate.log" 2>&1
  echo "=== finished $RUN rc=$? at $(date +%H:%M:%S)" >> "$W/ablate.log"
done
echo "ALL ABLATIONS DONE"
