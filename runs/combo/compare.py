"""The combined comparison on the 15% training subset (runs/combo/run_arm.sh): each arm's policy average over the six
snapshots @10,000 to @15,000, benchmarked on the subset, and paired differences between arms. Run from the repository
root, with each arm's benchmarks under runs/combo/<arm>/full/ (the lab machine's copied over).

Clip groups are the original full-library run's clip returns at @25,000, restricted to the subset, so they do not
depend on any arm compared."""
import os, sys
import numpy as np, torch
R = "runs/combo/"
IT = [int(i) for i in os.environ.get("SNAPS", "").split()] or list(range(10000, 16000, 1000))   # SNAPS="11000 12000 ..." for other snapshots
sub = np.load("data/motions/train15_23dof.npz", mmap_mode="r")
ref = torch.load("runs/sampler/est_25000.pt", weights_only=False)["clip_return"].numpy().astype(np.float64)[sub["clip_index"]]
n = len(ref)
q = np.digitize(ref, np.quantile(ref, [.25, .5, .75]))
rng = np.random.default_rng(0)


def load(arm, tag):
    f = R + f"{arm}/full/{tag}_1.pt"
    if not os.path.exists(f): return None
    d = torch.load(f, weights_only=False)
    return d["clip_return"].numpy().astype(np.float64), d["failed"].numpy().astype(bool)


def lows(x):
    s = np.sort(x); return s[: max(1, n // 100)].mean(), s[: max(1, n // 1000)].mean()


arms = sys.argv[1:] or sorted(a for a in os.listdir(R) if os.path.isdir(R + a + "/full") and a != "smoke")
X, F = {}, {}
print(f"{n} clips; averaged policy (tau 1,000) over @{IT[0]:,}..@{IT[-1]:,} ({len(IT)} snapshots): return mean (sd over snapshots), failed per snapshot, "
      "clips failing in any / three or more (of them in the hardest quarter) / four or more, lowest 1% and 0.1% (min..max), "
      "and of the arm's own mean over snapshots; raw @15,000")
for a in arms:
    snaps = [load(a, f"{i}_ema1000") for i in IT]
    if any(s is None for s in snaps):
        print(f"  {a:6s} incomplete: {sum(s is not None for s in snaps)} of 6 snapshots"); continue
    x = np.stack([s[0] for s in snaps]); f = np.stack([s[1] for s in snaps]); m = x.mean(1); l = np.array([lows(r) for r in x]); k = f.sum(0)
    X[a], F[a] = x.mean(0), f
    raw = load(a, "15000")
    own = lows(X[a])
    print(f"  {a:6s} {m.mean():.4f} ({m.std(ddof=1):.4f}) failed {f.sum(1).tolist()} any {int((k > 0).sum())} >=3 {int((k >= 3).sum())} "
          f"({int(((k >= 3) & (q == 0)).sum())}) >=4 {int((k >= 4).sum())}; "
          f"lowest 1% {l[:, 0].min():.4f}..{l[:, 0].max():.4f}, 0.1% {l[:, 1].min():.4f}..{l[:, 1].max():.4f}, own {own[0]:.4f} {own[1]:.4f}"
          + (f" | raw @15,000 {raw[0].mean():.4f}, failed {int(raw[1].sum())}" if raw else "")
          + " | quartiles hard..easy " + " ".join(f"{X[a][q == j].mean():.4f}" for j in range(4)))


def boot(d, k=400):
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(k)]
    return "%+.4f [%+.4f,%+.4f]" % (d.mean(), *np.quantile(b, [.025, .975]))


PAIRS = [(a, "base") for a in X if a != "base"] + [("u", "s"), ("c", "s"), ("f", "s"), ("ns", "n"), ("ns", "s"), ("hs", "ns"), ("hs", "s"), ("ks", "ns"), ("ks", "hs"), ("ks", "s"), ("xs", "ks"),
         ("xs", "ns"), ("xs", "s"), ("ns_s1", "ns"), ("base_s1", "base"), ("xs_s1", "xs"), ("xs_s1", "ks"), ("xs_s1", "ns_s1"), ("xs_s1", "s"), ("ds", "s"),
         ("xs", "ds"), ("ks", "ds"), ("ns", "ds"), ("hs", "ds"), ("ys", "xs"), ("ys", "ks"), ("ys", "hs"), ("ys", "s"), ("ys", "ds"), ("ks_s1", "ks"),
         ("xs", "ks_s1"), ("xs_s1", "ks_s1"), ("ks_s1", "ns_s1"), ("x", "xs"), ("x", "s"), ("x", "n"), ("xs", "n"), ("x", "ds"), ("qs", "xs"),
         ("qs", "xs_s1"), ("qs", "ys"), ("qs", "s"), ("as", "qs"), ("as", "qs_s1"), ("as", "ks"), ("as", "xs"), ("as", "s"), ("bs", "qs"), ("bs", "qs_s1"),
         ("bs", "as"), ("bs", "xs"), ("bs", "s"), ("gs", "qs"), ("gs", "qs_s1"), ("gs", "as"), ("gs", "as_s1"), ("gs", "ks"), ("gs", "ks_s1"), ("gs", "xs"),
         ("gs", "s"), ("as_s1", "as"), ("as_s1", "qs"), ("as_s1", "qs_s1"), ("as_s1", "bs"), ("as_s1", "xs"), ("as_s1", "s"), ("q", "x"), ("qs", "q"),
         ("qs_s1", "q"), ("q", "xs"), ("q", "s"), ("q", "n"), ("qs_s1", "qs"), ("qs_s1", "xs"), ("qs_s1", "xs_s1"), ("qs_s1", "ks_s1"), ("qs_s1", "s")]
print("\npaired, per-clip return averaged over the snapshots; worst groups from the mean of the pair")
for a, c in PAIRS:
    if a not in X or c not in X: continue
    d = X[a] - X[c]; g = (X[a] + X[c]) / 2; w = {p: g <= np.percentile(g, p) for p in (0.1, 1, 10)}
    per = [(int(F[a][i].sum()), int(F[c][i].sum())) for i in range(len(IT))]
    print(f"  {a:5s} - {c:5s} all {boot(d)} higher on {(d > 0).mean():.2f}; worst 10% {d[w[10]].mean():+.4f} 1% {d[w[1]].mean():+.4f} "
          f"0.1% {d[w[0.1]].mean():+.4f}; best 90% {d[~w[10]].mean():+.4f}; quartiles hard..easy "
          + " ".join(f"{d[q == j].mean():+.4f}" for j in range(4)) + f"; failed per snapshot {[x for x, _ in per]} vs {[y for _, y in per]}"
          + f"; failing in three or more: {int((F[a].sum(0) >= 3).sum())} vs {int((F[c].sum(0) >= 3).sum())}, both {int(((F[a].sum(0) >= 3) & (F[c].sum(0) >= 3)).sum())}")


print("\naverage time constant: each arm with more averages than tau 1,000, the same six snapshots; paired against tau 1,000")
for a in X:
    for tau in (200, 3000):
        snaps = [load(a, f"{i}_ema{tau}") for i in IT]
        if any(s is None for s in snaps): continue
        x = np.stack([s[0] for s in snaps]); f = np.stack([s[1] for s in snaps]); m = x.mean(1); l = np.array([lows(r) for r in x]); k = f.sum(0)
        d = x.mean(0) - X[a]; g = (x.mean(0) + X[a]) / 2; w = g <= np.percentile(g, 1)
        print(f"  {a:5s} tau {tau:4d} {m.mean():.4f} ({m.std(ddof=1):.4f}) failed {f.sum(1).tolist()} any {int((k > 0).sum())} >=4 {int((k >= 4).sum())}; "
              f"lowest 1% {l[:, 0].min():.4f}..{l[:, 0].max():.4f} | - tau 1,000 {boot(d)} higher on {(d > 0).mean():.2f}, worst 1% {d[w].mean():+.4f}, "
              "quartiles hard..easy " + " ".join(f"{d[q == j].mean():+.4f}" for j in range(4)))
