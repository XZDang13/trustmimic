#!/bin/bash
# Benchmark arms of run_arm.sh on the weighted evaluation subset of the full library (scripts/eval_subset.py): 17,600
# clips, 14,979 of them outside the 15% training subset. Each arm's averaged policy (tau 1,000) at the snapshots in SNAPS
# (default @15,000) goes to runs/combo/<arm>/eval/<snapshot>_ema1000_1.pt; runs/combo/compare_eval.py reads them.
#   ./runs/combo/bench_eval.sh xs ks ts ...        SNAPS="13000 14000 15000" for more snapshots
# Run from the repository root; a benchmark already there is skipped.
CODE=${CODE:-runs/sampler/code}; EVAL=${EVAL:-data/motions/eval_subset_23dof.npz}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$CODE:${EXTRA_PATH:-}
PY=${PY:-~/miniconda3/envs/isaaclab/bin/python}
for arm in "$@"; do
  d=runs/combo/$arm; mkdir -p $d/eval
  for i in ${SNAPS:-15000}; do
    t=${i}_ema1000
    [ -f $d/model_$t.pt ] || { echo "$arm: no model_$t.pt"; continue; }
    [ -f $d/eval/${t}_1.pt ] && { echo "$arm $t already there"; continue; }
    $PY scripts/benchmark.py $d/model_$t.pt --motions $EVAL --out $d/eval/${t}_1.pt 2>&1 | grep -E "^benchmark|saved" | tail -2 > $d/eval/${t}_1.out
    rm -f /tmp/diag_difficulty/* 2>/dev/null; sync
    echo "eval $arm $t done $(date +%H:%M)"
  done
done
echo "eval done $(date +%H:%M)"
