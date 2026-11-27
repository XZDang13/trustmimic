"""The full-library comparison (runs/full/run.sh): each arm on the test set, the motions no one performed in training.

Per run: the averaged policy's benchmark return over the last six snapshots (mean, sd over snapshots), failed clips per
snapshot, clips failing in three or more of them, the lowest 1% and 0.1% of clips, and the training set at the last
snapshot beside the test set there. Per arm, over its seeds. Paired differences against the baseline and between arms,
on each clip's return averaged over snapshots and seeds; their intervals are a bootstrap over motions, since a
motion's clips (its actors and mirrors) are not independent. Then speed: the iteration at which a run's test return
first passes the baseline's final one (interpolated between benchmarked snapshots), and the time that takes.

    python runs/full/compare.py [--robot 29dof] [--iterations 25000] [--snapshots 6] [--base base] [arms ...]

Run from the repository root; arms default to every arm with results.
"""
import argparse, glob, os, re
import numpy as np, torch

rng = np.random.default_rng(0)


def load(f):
    d = torch.load(f, weights_only=False)
    return d["clip_return"].numpy().astype(np.float64), d["failed"].numpy().astype(bool)


def low(x, p):
    s = np.sort(x)
    return s[: max(1, int(len(s) * p))].mean()


def boot(d, motion, k=1000):
    """Mean of d over clips, with a 95% interval from resampling whole motions."""
    ids, inv = np.unique(motion, return_inverse=True)
    total, count = np.bincount(inv, d), np.bincount(inv)
    draw = rng.integers(0, len(ids), (k, len(ids)))
    b = total[draw].sum(1) / count[draw].sum(1)
    return "%+.4f [%+.4f, %+.4f]" % (d.mean(), *np.quantile(b, [.025, .975]))


def timing(run):
    """Seconds per iteration from the log, hours of training from timing.txt (None with a restart or no end), and the
    run's own length from iterations.txt (None without one)."""
    it = [float(m) for m in re.findall(r"iteration_s=([0-9.e+-]+)", open(run + "/train.log").read())] if os.path.exists(run + "/train.log") else []
    hours = None
    if os.path.exists(run + "/timing.txt"):
        t = open(run + "/timing.txt").read()
        a, b = re.findall(r"train start (\S+ \S+)", t), re.findall(r"train end (\S+ \S+)", t)
        if len(a) == 1 and len(b) == 1 and "restart" not in t:
            sec = lambda s: np.datetime64(s.replace(" ", "T")).astype("datetime64[s]").astype(np.int64)
            hours = (sec(b[0]) - sec(a[0])) / 3600
    n = int(open(run + "/iterations.txt").read()) if os.path.exists(run + "/iterations.txt") else None
    return (np.mean(it) if it else np.nan), hours, n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("arms", nargs="*")
    p.add_argument("--robot", default="29dof")
    p.add_argument("--set", default="", help="another motion set (run.sh SET): runs in runs/full/<robot>_<set>, clips of data/motions/<set>_<robot>.npz")
    p.add_argument("--tag", default="", help="run.sh TAG: the runs are in runs/full/<robot>[_<set>]_<tag>")
    p.add_argument("--iterations", type=int, default=25000)
    p.add_argument("--save", type=int, default=1000)
    p.add_argument("--base", default="base")
    p.add_argument("--snapshots", type=int, default=6, help="how many of the last snapshots are averaged")
    args = p.parse_args()
    R = f"runs/full/{args.robot}{'_' + args.set if args.set else ''}{'_' + args.tag if args.tag else ''}/"
    snaps = [f"{i}_ema1000" for i in range(args.iterations - (args.snapshots - 1) * args.save, args.iterations + 1, args.save)]
    lib = f"data/motions/{args.set}_{args.robot}.npz" if args.set else f"data/motions/bones_seed_test_{args.robot}.npz"
    motion = np.load(lib, allow_pickle=True)["clip_motion"]
    n = len(motion)

    runs = {}                                                            # arm -> {seed: run directory}
    for d in sorted(glob.glob(R + "*/")):
        name = os.path.basename(d.rstrip("/"))
        arm, seed = (name.rsplit("_s", 1) + ["0"])[:2] if re.search(r"_s\d+$", name) else (name, "0")
        if (not args.arms or arm in args.arms) and all(os.path.exists(f"{d}test/{s}.pt") for s in snaps):
            runs.setdefault(arm, {})[int(seed)] = d.rstrip("/")
    if not runs:
        print(f"no run under {R} has the snapshots {snaps[0]} ... {snaps[-1]} benchmarked on the test set"); return
    order = [a for a in ([args.base] + sorted(runs)) if a in runs]
    order = list(dict.fromkeys(order))

    print(f"{args.robot}: {n} test clips of {len(set(motion))} motions; averaged policy over @{snaps[0].split('_')[0]} ... @{snaps[-1].split('_')[0]}")
    print(f"  {'run':10s} {'return (sd)':>16s} {'failed per snapshot':>22s} {'>=3':>4s} {'lowest 10%':>10s} {'1%':>7s} {'0.1%':>7s} | last snapshot: test, train, raw test")
    X, F, curve, clock = {}, {}, {}, {}
    for arm in order:
        for seed, d in sorted(runs[arm].items()):
            x, f = map(np.stack, zip(*(load(f"{d}/test/{s}.pt") for s in snaps)))
            assert x.shape[1] == n, f"{d}: {x.shape[1]} clips benchmarked, {n} in the test library"
            X[arm, seed], F[arm, seed] = x.mean(0), f
            m = x.mean(1)
            train = load(f"{d}/train/{snaps[-1]}.pt")[0].mean() if os.path.exists(f"{d}/train/{snaps[-1]}.pt") else np.nan
            raw = load(f"{d}/test/{args.iterations}.pt")[0].mean() if os.path.exists(f"{d}/test/{args.iterations}.pt") else np.nan
            fails = f.sum(1)
            print(f"  {arm + ('' if seed == 0 else f'_s{seed}'):10s} {m.mean():.4f} ({m.std(ddof=1):.4f}) {str(fails.min()) + '-' + str(fails.max()):>22s} {int((f.sum(0) >= min(3, len(snaps))).sum()):4d} "
                  f"{low(X[arm, seed], .1):10.4f} {low(X[arm, seed], .01):7.4f} {low(X[arm, seed], .001):7.4f} | {x[-1].mean():.4f} {train:.4f} {raw:.4f}")
            pts = {}
            for f_ in glob.glob(f"{d}/test/*.pt"):
                t = os.path.basename(f_)[:-3]
                i = int(t.split("_")[0])
                if t == str(i) and os.path.exists(f"{d}/test/{i}_ema1000.pt"): continue      # the averaged one stands for the snapshot
                pts[i] = load(f_)[0].mean()
            curve[arm, seed], clock[arm, seed] = dict(sorted(pts.items())), timing(d)

    A = {arm: np.mean([X[arm, s] for s in runs[arm]], 0) for arm in order}                   # per clip, over the arm's seeds
    print("\nper arm, each clip's return averaged over its seeds")
    for arm in order:
        seeds = sorted(runs[arm])
        fail = [int((F[arm, s].sum(0) >= min(3, len(snaps))).sum()) for s in seeds]
        print(f"  {arm:6s} {len(seeds)} seed{'s' if len(seeds) > 1 else ' '} mean {A[arm].mean():.4f} (" + ", ".join(f"{X[arm, s].mean():.4f}" for s in seeds)
              + f"), lowest 10% {low(A[arm], .1):.4f}, 1% {low(A[arm], .01):.4f}, failing in three or more snapshots {fail}, distance to 1: {1 - A[arm].mean():.4f}")

    pairs = [(a, args.base) for a in order if a != args.base and args.base in A]
    pairs += [(a, b) for a, b in (("qs", "xs"), ("qs", "q"), ("qs", "s"), ("xs", "s"), ("q", "x"), ("xs", "x"), ("qs", "ns"), ("xs", "ns"), ("qs", "d"), ("qs", "hs"), ("xs", "hs"), ("hs", "s"), ("hs", "d")) if a in A and b in A]
    if pairs:
        print("\npaired on clips (interval: bootstrap over motions); worst groups by the mean of the pair; share of clips and of motions where the first is higher")
    for a, b in pairs:
        d = A[a] - A[b]; g = (A[a] + A[b]) / 2
        w = {q: g <= np.quantile(g, q) for q in (.1, .01)}
        ids, inv = np.unique(motion, return_inverse=True)
        per_motion = np.bincount(inv, d) / np.bincount(inv)
        print(f"  {a:6s} - {b:6s} all {boot(d, motion)}; worst 10% {boot(d[w[.1]], motion[w[.1]])}; worst 1% {d[w[.01]].mean():+.4f}; best 90% {d[~w[.1]].mean():+.4f}; "
              f"higher on {(d > 0).mean():.2f} of clips, {(per_motion > 0).mean():.2f} of motions")

    if args.base in A:
        target = np.mean([list(curve[args.base, s].values())[-1] for s in runs[args.base]])
        print(f"\nspeed: iterations to pass the baseline's final test return {target:.4f} (mean over its seeds), s per iteration, hours of the whole training, hours to pass")
        for arm in order:
            for seed in sorted(runs[arm]):
                c = curve[arm, seed]; it = list(c); v = list(c.values())
                hit = next((it[j - 1] + (it[j] - it[j - 1]) * (target - v[j - 1]) / (v[j] - v[j - 1]) for j in range(1, len(it)) if v[j - 1] < target <= v[j]), None)
                if hit is None and v and v[0] >= target: hit = it[0]
                sec, hours, n = clock[arm, seed]  # hours over the run's own length, which --iterations may cut short
                took = "-" if hit is None else (f"{hit * hours / (n or args.iterations):.2f} h" if hours else f"{hit * sec / 3600:.2f} h (iterations only)")
                print(f"  {arm + ('' if seed == 0 else f'_s{seed}'):10s} {'not reached' if hit is None else f'{hit:,.0f}':>12s}   {sec:.3f} s   "
                      f"{'%.2f h' % hours if hours else 'restarted or unfinished'}   {took}")
        print("\ntest return against iterations, mean over seeds (raw policy before the average starts)")
        its = sorted(set.intersection(*(set(curve[a, s]) for a in order for s in runs[a])))
        print("  " + " " * 8 + " ".join(f"{i:>7,d}" for i in its))
        for arm in order:
            print(f"  {arm:8s}" + " ".join(f"{np.mean([curve[arm, s][i] for s in runs[arm]]):7.4f}" for i in its))


if __name__ == "__main__":
    main()
