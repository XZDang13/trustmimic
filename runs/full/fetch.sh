#!/bin/bash
# Fetch from a training machine what the benchmarks of runs/full/run.sh need: of every run, the log, timing.txt, the
# raw checkpoints before the policy average starts, the averaged ones, and the last raw one with its start table
# (the raw checkpoints at FINALS, "15000 25000 50000": a run's length is in its iterations.txt).
#   ./runs/full/fetch.sh user@host:path/to/trustmimic            every run of the robot (ROBOT, g1_29dof by default)
#   RSH="ssh -p 2222 -i ~/.ssh/key" ./runs/full/fetch.sh user@host:trustmimic qs base_s1
# It can be run while the machine still trains: files already here are skipped, and a checkpoint being written is
# picked up complete the next time. Then, here:   BENCH_ONLY=1 ./runs/full/queue.sh qs base:1 ...   or follow.sh.
src=$1; shift
[ -n "$src" ] || { echo "usage: $0 user@host:path/to/trustmimic [run directory names ...]"; exit 1; }
ROBOT=${ROBOT:-g1_29dof}; dof=${ROBOT#g1_}${SET:+_$SET}${TAG:+_$TAG}; FINALS=${FINALS:-15000 25000 50000 $ITERATIONS}; EMA_START=${EMA_START:-5000}; SAVE=${SAVE:-1000}
mkdir -p runs/full/$dof
filter=(--exclude='model_final*' --exclude='/*/*/' --include='*/' --include='train.log' --include='timing.txt' --include='iterations.txt' --include='model_*_ema1000.pt')
for i in $FINALS; do filter+=(--include="model_$i.pt" --include="model_${i}_start.pt"); done
for i in $(seq $SAVE $SAVE $((EMA_START - SAVE))); do filter+=(--include="model_$i.pt"); done
filter+=(--exclude='*')
if [ $# -gt 0 ]; then for r in "$@"; do from+=("$src/runs/full/$dof/$r"); done; else from=("$src/runs/full/$dof/"); to=/; fi
# An interrupted transfer stays in .rsync-partial, never under the file's own name: with --partial, a fetch cut off when
# the pod stopped (18 Nov 2026) left a truncated hs_s2/model_9000_ema1000.pt in place of the complete one.
rsync -a --partial-dir=.rsync-partial --info=stats1 -e "${RSH:-ssh}" "${filter[@]}" "${from[@]}" runs/full/$dof${to:-/} | grep -E "transferred|Total transferred" | head -n 2
for d in runs/full/$dof/*/; do
  n=$(ls $d | grep -c '^model_.*\.pt$'); last=$(ls $d | sed -n 's/^model_\([0-9]*\)\.pt$/\1/p' | sort -n | tail -n 1)
  echo "  $(basename $d): $n checkpoint files, last raw @${last:-none}, $(ls $d/test 2>/dev/null | grep -c '\.pt$') test benchmarks done"
done
