#!/bin/sh
# Shared environment for every T-6-21 run (sourced from the worktree root).
WT="<repo>/.claude/worktrees/agent-a08f22fcece721b34"
export PYTHONPATH="$WT/src;$WT"
export AIREWS_DATA_ROOT="<repo>/data"
export WORK="<work>"
export CACHE="$WORK/cache"
export RESULTS="$WORK/results"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
