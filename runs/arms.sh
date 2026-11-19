# The arms of the comparisons, named by letters; sourced by runs/combo/run_arm.sh and runs/full/run.sh.
#   base  SuperMimic: H32, 4,096 rollouts, the plain gradient, its own reset sampler
# One weighting letter:
#   n  normalize: H64, 1,024 rollouts, per-rollout normalized action gradient, policy learning rate x 2
#   h  n without normalize: H64, 1,024 rollouts, plain action gradient, policy learning rate x 2
#   k  n with each rollout's action gradient capped at 3 x the batch median in place of normalize
#   x  k with the cap at 10 x the batch median
#   y  k with the cap at 30 x the batch median
#   q  x with the imagination starts drawn from 8 x as many replay candidates, in proportion to a table of the
#      gradient norm by critic value, each rollout weighted by the inverse
#   a  q with the cap at 5 x the batch median
#   b  q with the cap at 7 x the batch median
#   g  q with the cap at 3 x the batch median
#   d  the policy learning rate x 2 alone, at SuperMimic's horizon and rollouts
# and one sampler letter:
#   s  no resets in a clip's last 50 frames; the hard share on the lowest 5% of bins by imagined return
#   u  s without the 50-frame mask: the same hard share, resets anywhere
#   c  s with the hard set ranked by the critic alone, H = 0
#   f  s with the hard set ranked by real failure rate
# The hard set is ranked 32,768 bins at a time (--hard-batch): the same ranking as at the default 4,096, four times faster.
# The method is qs; xs is qs without the start draw, q is qs with SuperMimic's sampler, s the sampler alone.
arm_flags() {  # arm -> its flags of scripts/train.py on stdout; non-zero on an unknown arm
  local arm=$1 flags="" c
  [ "$arm" = base ] && return 0
  [ $(echo $arm | tr -cd 'sucf' | wc -c) -le 1 ] || { echo "$arm: one sampler letter of s, u, c, f" >&2; return 1; }
  [ $(echo $arm | tr -cd 'nhkxyqabgd' | wc -c) -le 1 ] || { echo "$arm: one weighting letter of n, h, k, x, y, q, a, b, g, d" >&2; return 1; }
  for c in $(echo $arm | fold -w1); do
    case $c in
      n) flags="$flags --horizon 64 --imagine-batch 1024 --rollout-grad normalize --policy-lr-scale 2" ;;
      h) flags="$flags --horizon 64 --imagine-batch 1024 --policy-lr-scale 2" ;;
      k) flags="$flags --horizon 64 --imagine-batch 1024 --rollout-grad clip --rollout-clip 3 --policy-lr-scale 2" ;;
      x) flags="$flags --horizon 64 --imagine-batch 1024 --rollout-grad clip --rollout-clip 10 --policy-lr-scale 2" ;;
      y) flags="$flags --horizon 64 --imagine-batch 1024 --rollout-grad clip --rollout-clip 30 --policy-lr-scale 2" ;;
      q) flags="$flags --horizon 64 --imagine-batch 1024 --rollout-grad clip --rollout-clip 10 --start-pool 8 --policy-lr-scale 2" ;;
      a) flags="$flags --horizon 64 --imagine-batch 1024 --rollout-grad clip --rollout-clip 5 --start-pool 8 --policy-lr-scale 2" ;;
      b) flags="$flags --horizon 64 --imagine-batch 1024 --rollout-grad clip --rollout-clip 7 --start-pool 8 --policy-lr-scale 2" ;;
      g) flags="$flags --horizon 64 --imagine-batch 1024 --rollout-grad clip --rollout-clip 3 --start-pool 8 --policy-lr-scale 2" ;;
      d) flags="$flags --policy-lr-scale 2" ;;
      s) flags="$flags --sampler-min-frames-left 50 --hard-refresh 2000 --hard-fraction 0.05 --hard-batch 32768" ;;
      u) flags="$flags --hard-refresh 2000 --hard-fraction 0.05 --hard-batch 32768" ;;
      c) flags="$flags --sampler-min-frames-left 50 --hard-refresh 2000 --hard-fraction 0.05 --hard-horizon 0 --hard-batch 32768" ;;
      f) flags="$flags --sampler-min-frames-left 50 --hard-refresh 2000 --hard-fraction 0.05 --hard-score falls" ;;
      *) echo "unknown change $c in $arm" >&2; return 1 ;;
    esac
  done
  echo "$flags"
}
