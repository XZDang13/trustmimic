"""A random training subset of a packed motion library, for experiments cheaper than the full library.

The same fraction of clips is drawn at random from every stratum of reference clip return (deciles) by clip length
(terciles), so the subset keeps the library's mix of difficulty and length. Unlike eval_subset.py's, every clip stands
only for itself: train and benchmark on the subset as on a library of its own.

    python scripts/train_subset.py ../supermimic/data/motions/bones_seed_23dof.npz runs/sampler/est_25000.pt \\
        --fraction 0.15 --out data/motions/train15_23dof.npz
"""

import argparse
import os

import numpy as np
import torch

from eval_subset import pack


def select(ref_return: np.ndarray, length: np.ndarray, fraction: float, seed: int = 0) -> np.ndarray:
    """Sorted clip indices: ``fraction`` of each difficulty decile by length tercile stratum, at random."""
    rng = np.random.default_rng(seed)
    decile = np.digitize(ref_return, np.quantile(ref_return, np.linspace(0.1, 0.9, 9)))
    tercile = np.digitize(length, np.quantile(length, [1 / 3, 2 / 3]))
    keep = []
    for s in np.unique(decile * 3 + tercile):
        members = np.flatnonzero(decile * 3 + tercile == s)
        keep.append(rng.choice(members, int(round(fraction * len(members))), replace=False))
    return np.sort(np.concatenate(keep))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("library", help="packed source library (.npz)")
    p.add_argument("reference", help="diag_difficulty.py result on the source library, whose clip returns set the strata")
    p.add_argument("--fraction", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    ref = torch.load(args.reference, weights_only=False)["clip_return"].numpy()
    length = np.load(args.library, mmap_mode="r")["clip_length"].astype(np.int64)
    assert len(length) == len(ref), f"{len(length)} clips in the library, {len(ref)} in the reference"
    index = select(ref, length, args.fraction, args.seed)
    kept, total = pack(args.library, index, args.out, subset_rule=np.array(
        f"{args.fraction} of each decile of {os.path.basename(args.reference)} by length tercile, seed {args.seed}"))
    print(f"{len(index)} of {len(ref)} clips ({len(index) / len(ref):.1%}), {kept} of {total} frames ({kept / total:.1%}), "
          f"{kept / 50 / 3600:.1f} h")


if __name__ == "__main__":
    main()
