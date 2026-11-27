#!/bin/bash
# Benchmark here what a training machine produces, as it produces it: fetch (fetch.sh), benchmark every run that is
# here (run.sh with BENCH_ONLY), wait, and again, until every run has its last checkpoint and all its benchmarks.
#   ./runs/full/follow.sh user@host:path/to/trustmimic [user@host2:path ...]   WAIT=20 minutes between passes; GPU, ROBOT, RSH as in run.sh, fetch.sh
# Several machines: all of them as arguments, fetched in turn and benchmarked here one run after another; the runs' names must differ.
[ $# -gt 0 ] || { echo "usage: $0 user@host:path/to/trustmimic [user@host2:path ...]"; exit 1; }
ROBOT=${ROBOT:-g1_29dof}; dof=${ROBOT#g1_}${SET:+_$SET}${TAG:+_$TAG}; ITERATIONS=${ITERATIONS:-25000}; SAVE=${SAVE:-1000}; CURVE_STEP=${CURVE_STEP:-1000}; EMA_START=${EMA_START:-5000}
complete() {  # run directory: the last checkpoint is here and no benchmark of run.sh is missing
  local d=$1 i ITERATIONS=$ITERATIONS
  [ -f $d/iterations.txt ] && ITERATIONS=$(cat $d/iterations.txt)
  [ -f $d/model_$ITERATIONS.pt ] && [ -f $d/test/$ITERATIONS.pt ] || return 1
  [ "${TRAIN_BENCH:-${SET:+0}}" = 0 ] || [ -f $d/train/${ITERATIONS}_ema1000.pt ] || return 1
  for i in $(seq $((ITERATIONS - 5 * SAVE)) $SAVE $ITERATIONS); do [ $i -lt $EMA_START ] || [ -f $d/test/${i}_ema1000.pt ] || return 1; done
  [ "${CURVE:-1}" = 0 ] && return 0
  for i in $(seq $CURVE_STEP $CURVE_STEP $((ITERATIONS - 6 * SAVE))); do
    if [ $i -lt $EMA_START ]; then [ -f $d/test/$i.pt ] || return 1; else [ -f $d/test/${i}_ema1000.pt ] || return 1; fi
  done
}
while :; do
  for src in "$@"; do ./runs/full/fetch.sh "$src" || echo "fetch from $src failed $(date +%H:%M), trying again later"; done
  left=0
  for d in runs/full/$dof/*/; do
    d=${d%/}; complete $d && continue
    left=$((left + 1)); name=$(basename $d)
    case $name in *_s[0-9]*) arm=${name%_s*}; seed=${name##*_s} ;; *) arm=$name; seed=0 ;; esac
    BENCH_ONLY=1 ITERATIONS= ./runs/full/run.sh $arm $seed | grep -vE "^g1_|^all done"
  done
  [ $left -eq 0 ] && [ -n "$(ls runs/full/$dof 2>/dev/null)" ] && { echo "every run is benchmarked $(date '+%F %H:%M')"; break; }
  echo "pass done $(date +%H:%M): $left runs not complete; next in ${WAIT:-20} min"; sleep $(( ${WAIT:-20} * 60 ))
done
