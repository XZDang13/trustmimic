#!/bin/bash
# Keep a rented machine's training queue alive: every WAIT minutes, from here, check that a queue started by launch.sh
# is training. A queue is
#   training     a queue.sh runs, and if a scripts/train.py runs, the newest train.log changed in the last STALL minutes
#   done         its log says "queue done" (the watchdog then exits; stop_when_fetched.sh stops the pod)
#   dead         no queue.sh and no "queue done": the container restarted or the queue was killed (17 Nov 2026, pod D:
#                a restart at 22:52 UTC left the GPU idle for 12 h, since stop_when_fetched.sh only waits for "done")
#   stalled      a train.py runs but no train.log changed for STALL minutes: hung; its queue and train.py are killed
#   unreachable  ssh fails
# Dead or stalled twice in a row, it starts launch.sh again with the same runs: run.sh skips the finished ones and takes
# an interrupted one up from its last checkpoint (noted in its timing.txt), so report which runs were resumed. At most
# MAX_RELAUNCH (3) times; after that, or UNREACHABLE (6) failed checks in a row, it stops and says so in its log.
# The patterns are written [r]uns, [s]cripts so that pgrep does not match the ssh command's own shell, whose command
# line holds them too and would make a dead queue look alive.
#   RSH="ssh -F runs/full/pods.ssh_config" setsid nohup ./runs/full/watchdog.sh pod-d "0" d:0:15000 hs:0:15000 \
#     > runs/full/watchdog_pod-d.out 2>&1 < /dev/null &
# The GPUs and runs are launch.sh's arguments; PY, ROBOT, SET and TRAIN_ONLY (default 1) are passed on to it.
host=$1; gpus=$2; shift 2
[ -n "$host" ] && [ -n "$gpus" ] && [ $# -gt 0 ] || { echo "usage: $0 <ssh host> \"<gpu indices>\" <arm[:seed[:iterations]]> ..."; exit 1; }
RSH=${RSH:-ssh}; dir=${POD_DIR:-/workspace/trustmimic}; WAIT=${WAIT:-10}; STALL=${STALL:-30}
MAX_RELAUNCH=${MAX_RELAUNCH:-3}; UNREACHABLE=${UNREACHABLE:-6}
env="PY=${PY:-/workspace/fbenv/bin/python} TRAIN_ONLY=${TRAIN_ONLY:-1} ${ROBOT:+ROBOT=$ROBOT} ${SET:+SET=$SET}"
now() { date -u '+%F %H:%M UTC'; }
probe() {  # -> one of training, done, dead, stalled:<log>
  $RSH $host "cd $dir || exit 1
    q=\$(ls runs/full/queue_*_gpu*.out 2>/dev/null)
    [ -n \"\$q\" ] && ! grep -L 'queue done' \$q | grep -q . && { echo done; exit 0; }
    pgrep -f '[r]uns/full/queue.sh' > /dev/null || { echo dead; exit 0; }
    pgrep -f '[s]cripts/train.py' > /dev/null || { echo training; exit 0; }
    log=\$(ls -t runs/full/*/*/train.log 2>/dev/null | head -n 1)
    [ -n \"\$log\" ] && [ \$(( \$(date +%s) - \$(stat -c %Y \$log) )) -gt $((STALL * 60)) ] && { echo stalled:\$log; exit 0; }
    echo training"
}
echo "watching $host every $WAIT min from $(now): $gpus $*"
bad=0; relaunched=0; unreach=0
while true; do
  s=$(probe 2>/dev/null) || s=""
  case $s in
    training) bad=0; unreach=0 ;;
    done) echo "$(now) queue done$($RSH $host "grep -h FAILED $dir/runs/full/queue_*_gpu*.out" 2>/dev/null | sed 's/^/; /' | tr '\n' ' ')"; exit 0 ;;
    dead|stalled:*)
      unreach=0; bad=$((bad + 1)); echo "$(now) $s ($bad)"
      if [ $bad -ge 2 ]; then
        [ $relaunched -ge $MAX_RELAUNCH ] && { echo "$(now) GIVING UP: relaunched $relaunched times, the GPU may be idle"; exit 1; }
        [ "${s%%:*}" = stalled ] && $RSH $host "pkill -f '[r]uns/full/queue.sh'; pkill -f '[s]cripts/train.py'; sleep 10; pkill -9 -f '[s]cripts/train.py'" 2>/dev/null
        $RSH $host "cd $dir && rm -f runs/full/.queue_*_gpu*.pid && $env ./runs/full/launch.sh \"$gpus\" $* < /dev/null 2>&1 | tail -n 3"
        relaunched=$((relaunched + 1)); bad=0; echo "$(now) RELAUNCHED ($relaunched of $MAX_RELAUNCH)"
      fi ;;
    *) unreach=$((unreach + 1)); echo "$(now) unreachable ($unreach)"
       [ $unreach -ge $UNREACHABLE ] && { echo "$(now) GIVING UP: unreachable $unreach times"; exit 1; } ;;
  esac
  sleep $((WAIT * 60))
done
