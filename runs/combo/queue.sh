#!/bin/bash
# Run arms of run_arm.sh one after another: ./runs/combo/queue.sh base n s ns   (seed 0; ARM:SEED for others, e.g. ns:1)
# On the lab machine, from ~/Desktop/supermimic_sampler/fbdistill (a copy of fbdistill/, scripts/ and runs/combo/):
#   CODE=../amortized TRAIN=../train15_23dof.npz EXTRA_PATH=. ./runs/combo/queue.sh r l nsrl
for a in "$@"; do
  arm=${a%%:*}; seed=0; [ "$a" = "$arm" ] || seed=${a#*:}
  ./runs/combo/run_arm.sh $arm $seed
done
echo "queue done $(date +%H:%M)"
