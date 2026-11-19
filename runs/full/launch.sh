#!/bin/bash
# Spread runs over the GPUs of this machine, in the order given: the first goes to the first GPU, the second to the
# second, and so on around; each GPU then works through its share one after another (queue.sh), detached.
#   ./runs/full/launch.sh "0 1 2 3" qs base qs:1 base:1 qs:2 base:2 xs:0:15000 q:0:15000 s:0:15000    (arm[:seed[:iterations]])
#   ROBOT=g1_23dof ./runs/full/launch.sh "0" qs
# Logs: runs/full/queue_<host>_gpu<k>.out. Starting it again adds to what is there: run.sh skips what is done and
# takes an interrupted run up from its last checkpoint. A GPU that already has a queue of this script running is refused.
gpus=($1); shift
[ ${#gpus[@]} -gt 0 ] && [ $# -gt 0 ] || { echo "usage: $0 \"<gpu indices>\" <arm[:seed]> ..."; exit 1; }
mkdir -p runs/full
declare -A share
i=0; for a in "$@"; do g=${gpus[$((i % ${#gpus[@]}))]}; share[$g]="${share[$g]} $a"; i=$((i + 1)); done
for g in "${gpus[@]}"; do
  [ -n "${share[$g]}" ] || continue
  lock=runs/full/.queue_$(hostname)_gpu$g.pid
  if [ -f $lock ] && kill -0 $(cat $lock) 2>/dev/null; then echo "GPU $g: a queue is already running (pid $(cat $lock)), not started:${share[$g]}"; continue; fi
  log=runs/full/queue_$(hostname)_gpu$g.out
  GPU=$g nohup ./runs/full/queue.sh ${share[$g]} >> $log 2>&1 < /dev/null &
  echo $! > $lock
  echo "GPU $g:${share[$g]}   (log $log)"
done
