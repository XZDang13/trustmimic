"""The arms of run_arm.sh on clips they were not trained on.

runs/combo/bench_eval.sh benchmarks each arm's averaged policy on the weighted evaluation subset of the full library
(scripts/eval_subset.py: the reference's hardest 10% of clips at weight 1, 5% of the rest at weight 20). 14,979 of its
17,600 clips are outside the 15% training subset; since that subset is a random 15% of every stratum, the weighted
statistics over them estimate the unseen 85% of the library. Per arm: weighted mean return, failed clips (weighted
count) and lowest 1% over the unseen clips, the mean over the seen ones, and the arm's training-subset benchmark of the
same snapshot. Then paired differences over the unseen clips: all, the hardest 10% and the rest.

    python runs/combo/compare_eval.py [--snap 15000] [arms ...]
"""
import argparse, os, sys
import numpy as np, torch
sys.path.insert(0, "scripts")
from eval_subset import lowest

R = "runs/combo/"
PAIRS = [("s", "base"), ("ds", "s"), ("hs", "s"), ("ns", "s"), ("ks", "s"), ("xs", "s"), ("ys", "s"), ("xs", "ks"), ("xs", "ns"), ("ys", "xs"), ("xs", "hs"),
         ("xs_s1", "xs"), ("ns_s1", "ns"), ("ks_s1", "ks"), ("x", "xs"), ("x", "s"), ("x", "base"), ("qs", "xs"), ("qs", "xs_s1"), ("qs", "s"),
         ("qs_s1", "qs"), ("qs_s1", "xs"), ("qs_s1", "xs_s1"), ("as", "qs"), ("as", "qs_s1"), ("as", "ks"), ("as", "s"), ("bs", "qs"), ("bs", "qs_s1"),
         ("bs", "as"), ("bs", "s"), ("gs", "qs"), ("gs", "qs_s1"), ("gs", "as"), ("gs", "ks"), ("gs", "s"), ("as_s1", "as"), ("as_s1", "qs"),
         ("as_s1", "qs_s1"), ("as_s1", "s"), ("q", "x"), ("qs", "q"), ("q", "xs"), ("q", "s"), ("q", "base")]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("arms", nargs="*")
    p.add_argument("--snap", type=int, nargs="+", default=[15000], help="snapshots averaged per clip")
    args = p.parse_args()
    ev = np.load("data/motions/eval_subset_23dof.npz", allow_pickle=True)
    w, index = ev["clip_weight"].astype(np.float64), ev["clip_index"]
    train = np.load("data/motions/train15_23dof.npz", mmap_mode="r")["clip_index"]
    seen, hard = np.isin(index, train), w == 1
    un = ~seen
    rng = np.random.default_rng(0)
    arms = args.arms or sorted(a for a in os.listdir(R) if os.path.isdir(R + a + "/eval"))
    X, F = {}, {}
    print(f"evaluation subset: {len(w)} clips, {int(un.sum())} unseen in training ({int((un & hard).sum())} of the hardest 10%, {int((un & ~hard).sum())} of the "
          f"rest at weight 20, standing for {w[un].sum():,.0f} clips); averaged policy at {args.snap}")
    print(f"  {'arm':6s} {'unseen mean':>11s} {'failed':>7s} {'lowest 1%':>9s} {'hardest 10%':>11s} {'rest':>7s} | {'seen mean':>9s} | training subset")
    for a in arms:
        snaps = [R + f"{a}/eval/{i}_ema1000_1.pt" for i in args.snap]
        if not all(os.path.exists(f) for f in snaps): continue
        d = [torch.load(f, weights_only=False) for f in snaps]
        X[a] = np.mean([x["clip_return"].numpy().astype(np.float64) for x in d], 0)
        F[a] = np.mean([x["failed"].numpy().astype(np.float64) for x in d], 0)
        mean = lambda m: (X[a][m] * w[m]).sum() / w[m].sum()
        own = [R + f"{a}/full/{i}_ema1000_1.pt" for i in args.snap]
        tr = np.mean([float(torch.load(f, weights_only=False)["clip_return"].double().mean()) for f in own]) if all(os.path.exists(f) for f in own) else np.nan
        print(f"  {a:6s} {mean(un):11.4f} {(F[a][un] * w[un]).sum():7.0f} {lowest(X[a][un], w[un], 0.01):9.4f} {mean(un & hard):11.4f} {mean(un & ~hard):7.4f} | "
              f"{mean(seen):9.4f} | {tr:.4f}")

    def boot(d, wt, k=400):
        i = rng.integers(0, len(d), (k, len(d)))
        b = (d[i] * wt[i]).sum(1) / wt[i].sum(1)
        return "%+.4f [%+.4f,%+.4f]" % ((d * wt).sum() / wt.sum(), *np.quantile(b, [.025, .975]))

    print("\npaired over the unseen clips (weighted): all, the hardest 10%, the rest; failed (weighted); and the same pair's difference on the seen clips")
    for a, c in PAIRS:
        if a not in X or c not in X: continue
        d = X[a] - X[c]
        print(f"  {a:6s} - {c:6s} {boot(d[un], w[un])}; hardest 10% {d[un & hard].mean():+.4f}, rest {d[un & ~hard].mean():+.4f}; "
              f"failed {(F[a][un] * w[un]).sum():.0f} vs {(F[c][un] * w[un]).sum():.0f}; seen {(d[seen] * w[seen]).sum() / w[seen].sum():+.4f}")


if __name__ == "__main__":
    main()
