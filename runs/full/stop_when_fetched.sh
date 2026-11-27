#!/bin/bash
# Stop each training pod once everything fetch.sh takes from it is here: its queue is done, nothing failed, every run
# is trained to its last iteration, and after one more fetch every file fetch.sh takes is here at the pod's size.
# A pod with a failed run is left running (its full checkpoints are only there), and so is one that does not stop.
#   RSH="ssh -F runs/full/pods.ssh_config" setsid nohup ./runs/full/stop_when_fetched.sh pod-a pod-b > runs/full/stop_pods.out 2>&1 &
# Checks every WAIT (20) minutes; DRY=1 says what it would do and stops nothing. The pod stops itself with
# runpodctl and its own key; a stop clears its container disk.
RSH=${RSH:-ssh}; ROBOT=${ROBOT:-g1_29dof}; dof=${ROBOT#g1_}${SET:+_$SET}${TAG:+_$TAG}; FINALS=${FINALS:-15000 25000 50000 $ITERATIONS}
EMA_START=${EMA_START:-5000}; SAVE=${SAVE:-1000}; dir=${POD_DIR:-/workspace/trustmimic}
pending=("$@"); [ ${#pending[@]} -gt 0 ] || { echo "usage: $0 <ssh host> ..."; exit 1; }
declare -A tries

taken() {  # file name -> whether fetch.sh takes it
  local f=$1 i
  case $f in model_final*) return 1 ;; train.log|timing.txt|iterations.txt|model_*_ema1000.pt) return 0 ;; esac
  for i in $FINALS; do [ "$f" = model_$i.pt ] || [ "$f" = model_${i}_start.pt ] && return 0; done
  for i in $(seq $SAVE $SAVE $((EMA_START - SAVE))); do [ "$f" = model_$i.pt ] && return 0; done
  return 1
}

ready() {  # host -> 0 when the pod can be stopped; says why not otherwise
  local h=$1 q missing=0 run f size
  q=$($RSH $h "cat $dir/runs/full/queue_*_gpu0.out" 2>/dev/null) || { echo "$h: not reachable"; return 1; }
  grep -q FAILED <<< "$q" && { echo "$h: a run FAILED, left running for you: $(grep FAILED <<< "$q" | tr '\n' ' ')"; return 2; }
  grep -q "queue done" <<< "$q" || { echo "$h: queue still running"; return 1; }
  # every run trained to the end
  for run in $($RSH $h "ls $dir/runs/full/$dof"); do
    $RSH $h "cd $dir/runs/full/$dof/$run && [ -f model_\$(cat iterations.txt).pt ]" || { echo "$h: $run not trained to its end"; return 2; }
  done
  RSH="$RSH" ./runs/full/fetch.sh $h:$dir > /dev/null || { echo "$h: fetch failed"; return 1; }
  while read -r run f size; do
    taken $f || continue
    [ "$(stat -c %s runs/full/$dof/$run/$f 2>/dev/null)" = "$size" ] || { echo "$h: $run/$f not here at its size"; missing=1; }
  done < <($RSH $h "cd $dir/runs/full/$dof && find . -mindepth 2 -maxdepth 2 -type f -printf '%h %f %s\n'" | sed 's#^\./##')
  [ $missing = 0 ] || return 1
  echo "$h: everything is here"
}

while [ ${#pending[@]} -gt 0 ]; do
  left=()
  for h in "${pending[@]}"; do
    ready $h; r=$?
    if [ $r = 2 ]; then continue; fi                     # failed run: leave the pod alone and stop watching it
    if [ $r = 1 ]; then left+=($h); continue; fi
    if [ -n "$DRY" ]; then echo "$h: would stop now (DRY)"; continue; fi
    echo "$h: stopping $(date '+%F %H:%M')"
    $RSH $h 'export $(tr "\0" "\n" < /proc/1/environ | grep -E "^RUNPOD_(API_KEY|POD_ID)=" | xargs); runpodctl stop pod $RUNPOD_POD_ID' 2>&1 | tail -n 2
    sleep 120
    if $RSH -o ConnectTimeout=15 $h true 2>/dev/null; then
      tries[$h]=$(( ${tries[$h]:-0} + 1 ))
      echo "$h: STOP FAILED, still reachable (attempt ${tries[$h]})"
      [ ${tries[$h]} -lt 3 ] && left+=($h)
    else
      echo "$h: stopped $(date '+%F %H:%M')"
    fi
  done
  pending=("${left[@]}")
  [ ${#pending[@]} -gt 0 ] || break
  echo "-- $(date +%H:%M): waiting for ${pending[*]}; next check in ${WAIT:-20} min"; sleep $(( ${WAIT:-20} * 60 ))
done
echo "done $(date '+%F %H:%M')"
