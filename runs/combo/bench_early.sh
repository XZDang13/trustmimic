#!/bin/bash
# Benchmark the early checkpoints of arms of run_arm.sh on the training subset, for the curve of benchmark return
# against iteration (runs/combo/plot_curves.py): the raw policy at @1,000 to @4,000, and the averaged policy (tau 1,000,
# started at @5,000, where it equals the raw one) at @5,000, @6,000 and @8,000. run_arm.sh benchmarks @10,000 onward.
#   ./runs/combo/bench_early.sh xs base s        TAGS="2000 4000" for other checkpoints
# Run from the repository root; a benchmark already there is skipped.
CODE=${CODE:-runs/sampler/code}; TRAIN=${TRAIN:-data/motions/train15_23dof.npz}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$CODE:${EXTRA_PATH:-}
PY=${PY:-~/miniconda3/envs/isaaclab/bin/python}
for t in ${TAGS:-4000 2000 6000_ema1000 1000 8000_ema1000 3000 5000_ema1000}; do
  for arm in "$@"; do
    d=runs/combo/$arm
    [ -f $d/model_$t.pt ] || { echo "$arm: no model_$t.pt"; continue; }
    [ -f $d/full/${t}_1.pt ] && { echo "$arm $t already there"; continue; }
    $PY scripts/benchmark.py $d/model_$t.pt --motions $TRAIN --out $d/full/${t}_1.pt 2>&1 | grep -E "^benchmark|saved" | tail -2 > $d/full/${t}_1.out
    rm -f /tmp/diag_difficulty/* 2>/dev/null; sync
    echo "early $arm $t done $(date +%H:%M)"
  done
done
echo "early done $(date +%H:%M)"
