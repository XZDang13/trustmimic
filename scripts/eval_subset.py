"""A weighted evaluation subset of a packed motion library, and the statistics that use its weights.

The hardest clips by a reference result are all kept at weight 1, and a random share of the rest stands in for the
others at weight 1 / share. A weighted statistic over the subset then estimates the full library's: the mean and a
failed-clip count without bias for any policy, and the lowest 1% and 0.1% as long as a policy's tail stays within the
kept clips (98% to 100% of every sampler arm's lowest 1% lies in the reference's hardest 10%; runs/sampler/subset.py).

    python scripts/eval_subset.py ../supermimic/data/motions/bones_seed_23dof.npz runs/sampler/est_25000.pt \\
        --out data/motions/eval_subset_23dof.npz

The output is a packed library like its source, plus ``clip_weight`` and ``clip_index`` (the clip's index in the
source), and diag_difficulty.py and eval_policy.py take it as they take the source.
"""

import argparse
import os

import numpy as np
import torch


def select(ref_return: np.ndarray, top: float = 0.1, rest: float = 0.05, seed: int = 0):
    """Indices (sorted) and weights of the clips kept: the lowest ``top`` of ``ref_return``, and ``rest`` of the others."""
    rank = ref_return.argsort().argsort() / len(ref_return)
    hard = rank < top
    keep = hard | (np.random.default_rng(seed).random(len(ref_return)) < rest)
    index = np.flatnonzero(keep)
    return index, np.where(hard[index], 1.0, 1.0 / rest).astype(np.float32)


def lowest(x, w, p: float) -> float:
    """Weighted mean of the lowest clips holding a share ``p`` of the weight (the clip at the edge counts in part)."""
    x, w = np.asarray(x, np.float64), np.asarray(w, np.float64)
    o = np.argsort(x, kind="stable")
    x, w = x[o], w[o]
    budget = p * w.sum()
    take = np.clip(budget - (np.cumsum(w) - w), 0.0, w)
    return float((x * take).sum() / take.sum())


def stats(clip_return, failed, weight) -> dict[str, float]:
    """Full-library estimates from a subset benchmark: mean return, failed clips, lowest 1% and 0.1%."""
    r, w = np.asarray(clip_return, np.float64), np.asarray(weight, np.float64)
    return {"mean": float((r * w).sum() / w.sum()), "failed": float((np.asarray(failed, np.float64) * w).sum()),
            "lowest_1": lowest(r, w, 0.01), "lowest_0.1": lowest(r, w, 0.001)}


def pack(library: str, index: np.ndarray, out: str, **extra):
    """Write the clips ``index`` of a packed library to ``out`` in the same format, with ``clip_index`` and ``extra``."""
    src = np.load(library, allow_pickle=True)
    lengths = src["clip_length"].astype(np.int64)
    start = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    frames = np.concatenate([np.arange(start[i], start[i] + lengths[i]) for i in index])
    data = {k: src[k] for k in src.files if k not in ("clip_names", "clip_length", "root_pos", "root_quat", "joint_pos")}
    data.update(clip_names=src["clip_names"][index], clip_length=lengths[index], clip_index=index,
                root_pos=src["root_pos"][frames], root_quat=src["root_quat"][frames], joint_pos=src["joint_pos"][frames], **extra)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez(out, **data)
    return len(frames), int(lengths.sum())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("library", help="packed source library (.npz)")
    p.add_argument("reference", help="diag_difficulty.py result on the source library, whose clip returns rank the clips")
    p.add_argument("--top", type=float, default=0.1, help="share of the hardest clips, all kept")
    p.add_argument("--rest", type=float, default=0.05, help="share of the other clips kept at random")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    ref = torch.load(args.reference, weights_only=False)["clip_return"].numpy()
    n_clips = len(np.load(args.library, mmap_mode="r")["clip_length"])
    assert n_clips == len(ref), f"{n_clips} clips in the library, {len(ref)} in the reference"
    index, weight = select(ref, args.top, args.rest, args.seed)
    kept, total = pack(args.library, index, args.out, clip_weight=weight,
                       subset_rule=np.array(f"lowest {args.top} of {os.path.basename(args.reference)} kept, "
                                            f"{args.rest} of the rest at random, seed {args.seed}"))
    hard = weight == 1.0
    print(f"{len(index)} of {len(ref)} clips ({len(index) / len(ref):.1%}), {kept} of {total} frames "
          f"({kept / total:.1%}): {hard.sum()} hardest at weight 1, {(~hard).sum()} others at {1 / args.rest:g}; "
          f"weights sum to {weight.sum():.0f}")


if __name__ == "__main__":
    main()
