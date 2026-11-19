"""Curves of the combined comparison (runs/combo/run_arm.sh): return against iteration and against training time.

Rows, each against iteration (left) and hours of training (right):
1. the training return in each arm's log (episodes finished in the environments, a centred mean over ``--window``
   iterations), over the whole run;
2. the same from iteration 3,000 on, where the arms differ;
3. the benchmark return, every clip of the subset from its first frame (runs/combo/<arm>/full/, as in compare.py): the
   averaged policy (tau 1,000) at the six snapshots @10,000 to @15,000, and where runs/combo/bench_early.sh has run,
   the raw policy at @1,000 to @4,000 and the averaged one from @5,000, where the average starts. The iteration at
   which each arm passes base's last value is printed;
4. the clips that fail in the same benchmarks, for the arms benchmarked early (linear to 10, logarithmic above).

The training return is measured under each arm's own resets: the sampler arms start a share of episodes in their own
hard set and never in a clip's last 50 frames, so it compares the weighting arms with each other, and base (other
resets, far shorter episodes) is left out of rows 1 and 2. Row 3 is the comparison on equal terms.

Hours are the logged time per iteration summed (within 1% of the checkpoints' timestamps); benchmarks are not counted.
A thin line is the arm's second seed. Run from the repository root:

    python runs/combo/plot_curves.py [--out runs/combo/curves.png] [arms ...]
"""
import argparse, os, re
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "runs/combo/"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
# arm: (label, colour, dashes). The weighting arms take the categorical slots in their fixed order; the arms without a
# weighting are neutral.
ARMS = {
    "qs": ("qs  clip 10x + start draw", "#e34948", None),
    "xs": ("xs  clip 10x", "#2a78d6", None),
    "ts": ("ts  clip 3x + return to 30x", "#eb6834", None),
    "zs": ("zs  clip 10x + return to 300x", "#1baf7a", None),
    "ks": ("ks  clip 3x", "#eda100", None),
    "ys": ("ys  clip 30x", "#e87ba4", None),
    "ns": ("ns  normalize", "#008300", None),
    "hs": ("hs  no weighting", "#6250d6", None),
    "s": ("s  sampler only", INK2, None),
    "ds": ("ds  sampler, lr x 2", MUTED, (4, 2)),
    "base": ("base  SuperMimic", MUTED, (1, 2)),
}
SNAPS = range(10000, 16000, 1000)


def log(arm):
    """Iteration, training return and hours of training at each line of the arm's log, or None."""
    f = R + arm + "/train.log"
    if not os.path.exists(f): return None
    rows = []
    for line in open(f):
        if not line.startswith("["): continue
        d = dict(re.findall(r"(\w+)=([-+.\de]+)", line))
        rows.append((int(line[1:line.index("]")]), float(d["return"]), float(d["iteration_s"])))
    if not rows: return None
    it, ret, sec = np.array(rows).T
    return it, ret, np.cumsum(sec * np.diff(np.r_[0, it])) / 3600


def smooth(it, y, window):
    """Centred mean over ``window`` iterations, over the lines there are near the ends."""
    k = max(1, int(round(window / np.median(np.diff(it)))) // 2)
    c = np.r_[0, np.cumsum(y)]
    lo, hi = np.maximum(np.arange(len(y)) - k, 0), np.minimum(np.arange(len(y)) + k + 1, len(y))
    return (c[hi] - c[lo]) / (hi - lo)


def bench(arm):
    """Mean benchmark return at each snapshot there is, the raw policy before the average starts at @5,000 and the
    averaged one from there: iterations, returns, failed clips."""
    out = []
    for i in range(1000, 16000, 1000):
        f = R + f"{arm}/full/{i}_1.pt" if i < 5000 else R + f"{arm}/full/{i}_ema1000_1.pt"
        if os.path.exists(f):
            d = torch.load(f, weights_only=False)
            out.append((i, float(d["clip_return"].double().mean()), int(d["failed"].sum())))
    return np.array(out).T if out else None


def spread(ys, gap):
    """Label heights no closer than ``gap``, in the order of ``ys`` and as near them as that allows."""
    order = np.argsort(ys); out = np.array(ys, dtype=float)[order]
    for i in range(1, len(out)): out[i] = max(out[i], out[i - 1] + gap)
    out -= (out - np.sort(ys)).mean()
    res = np.empty_like(out); res[order] = out
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("arms", nargs="*", default=list(ARMS))
    p.add_argument("--window", type=int, default=500, help="iterations averaged in the training return")
    p.add_argument("--zoom-from", type=int, default=3000)
    p.add_argument("--out", default=R + "curves.png")
    args = p.parse_args()

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE,
                         "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})
    fig, ax = plt.subplots(4, 2, figsize=(13, 16.5), gridspec_kw={"height_ratios": [.8, 1.3, 1.3, 1.1]})
    ends = {(r, c): [] for r in (1, 2, 3) for c in (0, 1)}  # (height, x, arm) of each line's end, for the labels
    handles, running = [], []

    for arm in args.arms:
        label, colour, dashes = ARMS[arm]
        for seed in (0, 1):
            name = arm if seed == 0 else arm + "_s1"
            style = dict(color=colour, lw=2 if seed == 0 else 1, alpha=1 if seed == 0 else .55, solid_capstyle="round",
                         solid_joinstyle="round", **({"dashes": dashes} if dashes else {}))
            L, B = log(name), bench(name)
            if L is not None:
                it, ret, hours = L
                if seed == 0 and it[-1] < 15000: running.append(f"{arm} at {int(it[-1]):,}")
                if arm != "base":
                    y = smooth(it, ret, args.window)
                    for c, x in enumerate((it, hours)):
                        line, = ax[0, c].plot(x, y, **style)
                        late = it >= args.zoom_from
                        ax[1, c].plot(x[late], y[late], **style)
                        if seed == 0: ends[1, c].append((y[-1], x[-1], arm))
                    if seed == 0: handles.append((line, label))
                elif seed == 0:
                    handles.append((plt.Line2D([], [], **style), label))
            if B is not None and L is not None:
                at = np.interp(B[0], L[0], L[2])
                for c, x in enumerate((B[0], at)):
                    ax[2, c].plot(x, B[1], marker="o", ms=5 if seed == 0 else 3.5, mec=SURFACE, mew=1, **style)
                    if seed == 0: ends[2, c].append((B[1][-1], x[-1], arm))
                    if len(B[0]) > 8:                              # benchmarked early: the failed clips over training
                        ax[3, c].plot(x, B[2], marker="o", ms=5 if seed == 0 else 3.5, mec=SURFACE, mew=1, **style)
                        if seed == 0: ends[3, c].append((B[2][-1], x[-1], arm))

    for c in (0, 1):
        ax[3, c].set_yscale("symlog", linthresh=10, linscale=.6)
        ax[3, c].set_ylim(-.6, 500)
        ax[3, c].set_yticks([0, 5, 10, 30, 100, 300]); ax[3, c].set_yticklabels(["0", "5", "10", "30", "100", "300"])
        ax[3, c].minorticks_off()
    for (r, c), items in ends.items():
        if not items: continue
        a = ax[r, c]; lo, hi = a.get_ylim(); x0, x1 = a.get_xlim()
        if r == 3:                                                  # labels evenly spaced below the top, in the lines' order
            order = np.argsort(np.argsort([h for h, _, _ in items]))
            heights = a.transData.inverted().transform(a.transAxes.transform([(0, .04 + .09 * k) for k in order]))[:, 1]
        else:
            heights = spread([h for h, _, _ in items], (hi - lo) * .052)
        for (h, x, arm), at in zip(items, heights):  # the leader is chrome, not data: a hairline in the axis grey
            a.annotate(arm, (x, h), xytext=(x1 + (x1 - x0) * .02, at), color=INK, fontsize=9, va="center", annotation_clip=False,
                       arrowprops=dict(arrowstyle="-", color=AXIS, lw=.7, shrinkA=3, shrinkB=2, relpos=(0, .5)))
            a.plot([x], [h], marker="o", ms=5, color=ARMS[arm][1], mec=SURFACE, mew=1, zorder=5)
        a.set_ylim(lo, hi)
        a.set_xlim(x0, x1)

    titles = [f"Training return, each arm's own resets (mean over {args.window} iterations)",
              f"The same from iteration {args.zoom_from:,}",
              "Benchmark return, whole clips (the averaged policy from @5,000)",
              "Clips that fail in the benchmark, of 18,237 (arms benchmarked from @1,000)"]
    for r in range(4):
        for c in range(2):
            a = ax[r, c]
            a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True); a.tick_params(length=3)
            a.set_xlabel("iteration" if c == 0 else "hours of training")
            a.set_ylabel(("failed clips" if r == 3 else "return") if c == 0 else "")
            a.set_title(titles[r] if c == 0 else "against training time", loc="left", color=INK, fontsize=10.5)
            if c == 0: a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    fig.legend([h for h, _ in handles], [l for _, l in handles], loc="upper center", ncol=6, frameon=False, fontsize=9.5,
               labelcolor=INK, bbox_to_anchor=(.5, .98), handlelength=2.4, columnspacing=1.8)
    note = "15% training subset, 18,237 clips. Thin line: an arm's second seed. base has other resets, so only its benchmark is drawn."
    if running: note += "  Still training: " + ", ".join(running) + "."
    fig.suptitle("Return against iteration and against training time", x=.06, y=.995, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.text(.06, .008, note, color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, .016, .985, .955), h_pad=2.2, w_pad=3.5)
    fig.savefig(args.out, dpi=140)
    print("saved", args.out)
    base = bench("base")
    if base is not None:                                      # where each arm's benchmark first passes base's last value
        for arm in args.arms:
            B, L = bench(arm), log(arm)
            if B is None or L is None or arm == "base" or B[1].max() < base[1][-1]: continue
            j = int(np.argmax(B[1] >= base[1][-1]))
            at = B[0][j] if j == 0 else B[0][j - 1] + (base[1][-1] - B[1][j - 1]) / (B[1][j] - B[1][j - 1]) * (B[0][j] - B[0][j - 1])
            print(f"  {arm:5s} passes base's {base[1][-1]:.4f} at iteration {at:,.0f} ({'its first benchmark' if j == 0 else 'interpolated'}), "
                  f"{np.interp(at, L[0], L[2]):.2f} h of training; base takes {np.interp(base[0][-1], *log('base')[::2]):.2f} h")


if __name__ == "__main__":
    main()
