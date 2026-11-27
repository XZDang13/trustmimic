#!/bin/bash
# Run arms of run.sh one after another on one GPU: GPU=0 ./runs/full/queue.sh qs base:1 qs:1 xs:0:15000
# Each is ARM[:SEED[:ITERATIONS]], seed 0 and the environment's ITERATIONS (25,000) by default.
# An item may set run.sh's variables for itself, before a slash: SET=lafan/base:0:15000 ROBOT=g1_23dof,TAG=v2/qs
# The environment of run.sh (ROBOT, ITERATIONS, PRUNE, ...) is passed on. A run that fails does not stop the queue.
for a in "$@"; do
  vars=""; run=$a
  case $a in */*) vars=${a%%/*}; run=${a#*/} ;; esac
  IFS=: read arm seed its <<< "$run"
  env ITERATIONS=${its:-$ITERATIONS} ${vars//,/ } ./runs/full/run.sh $arm ${seed:-0} || echo "FAILED $a $(date +%H:%M)"
done
echo "queue done $(date '+%F %H:%M')"
