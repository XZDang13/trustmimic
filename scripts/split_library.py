"""Train and test libraries of BONES-SEED for several robots, split by motion.

A motion is the metadata's ``content_name`` with the mirror suffix folded: every actor's recording of it and every
mirror go to the same side, so no test motion was performed by anyone in training. Within each package (Locomotion,
Dances, ...) the motions are ordered by their number of clips and every 1 / ``test``-th one, from a random offset, is a
test motion: the test set keeps the library's mix of packages and of rare and frequent motions. The split is a function
of the clip name alone, drawn once over the clips any of the robots accepted, so the robots share it.

Each robot's accepted clips (the retargeter's output folder, searched recursively) are packed as by supermimic's
scripts/pack_motions.py (root height relative to the solver's ground estimate, root quaternion wxyz -> xyzw) into
<out>/bones_seed_train_<robot>.npz and bones_seed_test_<robot>.npz, with ``clip_index`` the clip's place in the sorted
list of the robot's accepted files (its index in the library pack_motions.py writes) and ``clip_motion`` its motion.
<out>/bones_seed_split.json holds the rule and the test motions.

    python scripts/split_library.py --metadata ~/Downloads/seed_metadata_v004.csv --test 0.1 --out data/motions \\
        g1_23dof=~/Desktop/bones_seed/g1_23dof/accepted g1_29dof=~/Desktop/bones_seed/g1_29dof/accepted
"""

import argparse
import collections
import csv
import glob
import json
import os
import re
from multiprocessing import Pool

import numpy as np


def motion_of(row) -> str:
    return re.sub(r"_M$", "", row["content_name"])


def split(rows: dict, clips: list[str], test: float, seed: int = 0) -> set[str]:
    """The test motions: within each package, every 1 / ``test``-th motion in order of size, from a random offset."""
    rng = np.random.default_rng(seed)
    size, package = collections.Counter(), collections.defaultdict(collections.Counter)
    for c in clips:
        m = motion_of(rows[c])
        size[m] += 1
        package[m][rows[c]["package"]] += 1
    by_package = collections.defaultdict(list)
    for m in sorted(size):
        by_package[package[m].most_common(1)[0][0]].append(m)
    out = set()
    for p in sorted(by_package):
        ms = by_package[p]
        ms = [ms[i] for i in rng.permutation(len(ms))]                   # ties in size in random order
        ms.sort(key=lambda m: size[m])
        t = (np.arange(len(ms)) + rng.uniform(0, 1 / test)) * test
        out |= {m for m, a, b in zip(ms, np.floor(t), np.floor(t - test)) if a != b}
    return out


def read(path):
    d = np.load(path, allow_pickle=True)
    root_pos = d["root_pos"].astype(np.float32)
    root_pos[:, 2] -= float(np.median(d["ground_height"]))
    return (float(d["fps"]), root_pos, d["root_quat"][:, [1, 2, 3, 0]].astype(np.float32),  # wxyz -> xyzw
            d["dof_pos"].astype(np.float32), tuple(str(n) for n in d["joint_names"]))


def accepted(folder: str) -> list[str]:
    return sorted(glob.glob(os.path.join(os.path.expanduser(folder), "**", "*.npz"), recursive=True))


def name_of(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("robots", nargs="+", help="robot=folder of the retargeter's accepted clips")
    p.add_argument("--metadata", required=True, help="BONES-SEED metadata csv")
    p.add_argument("--test", type=float, default=0.1, help="share of the motions held out")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--split-only", action="store_true", help="write the split and its counts, pack nothing")
    args = p.parse_args()

    rows = {r["filename"]: r for r in csv.DictReader(open(os.path.expanduser(args.metadata)))}
    files = {r.split("=")[0]: accepted(r.split("=")[1]) for r in args.robots}
    union = sorted({name_of(f) for fs in files.values() for f in fs})
    test = split(rows, union, args.test, args.seed)
    motions = {motion_of(rows[c]) for c in union}
    rule = (f"motions (content_name, mirror folded) of the clips accepted for {' or '.join(files)}; within each package every "
            f"1 / {args.test:g}-th motion by number of clips from a random offset is a test motion, seed {args.seed}")
    os.makedirs(args.out, exist_ok=True)
    json.dump({"rule": rule, "motions": len(motions), "test_motions": sorted(test)}, open(os.path.join(args.out, "bones_seed_split.json"), "w"), indent=0)
    print(f"{len(union)} clips of {len(motions)} motions accepted for any robot; {len(test)} test motions ({len(test) / len(motions):.1%})")
    packages = sorted({rows[c]["package"] for c in union})
    for robot, fs in files.items():
        side = np.array([motion_of(rows[name_of(f)]) in test for f in fs])
        pk = np.array([rows[name_of(f)]["package"] for f in fs])
        print(f"  {robot}: {len(fs)} clips, {int(side.sum())} test ({side.mean():.2%}); by package " + ", ".join(f"{q} {int((side & (pk == q)).sum())} of {int((pk == q).sum())} ({side[pk == q].mean():.1%})" for q in packages))
    if args.split_only: return

    for robot, fs in files.items():
        print(f"packing {robot}: {len(fs)} clips with {args.workers} workers", flush=True)
        fps = joints = None
        parts = {False: [], True: []}                                    # side -> (index, name, root_pos, root_quat, joint_pos)
        with Pool(args.workers) as pool:
            for i, (f, rp, rq, jp, jn) in enumerate(pool.imap(read, fs, chunksize=64)):
                fps, joints = (f, jn) if fps is None else (fps, joints)
                if abs(f - fps) > 1e-6 or jn != joints:
                    raise ValueError(f"{fs[i]}: {f} Hz / {len(jn)} joints differ from the first clip")
                name = name_of(fs[i])
                parts[motion_of(rows[name]) in test].append((i, name, rp, rq, jp))
                if (i + 1) % 20000 == 0: print(f"  {i + 1} / {len(fs)}", flush=True)
        for is_test, part in parts.items():
            out = os.path.join(args.out, f"bones_seed_{'test' if is_test else 'train'}_{robot.removeprefix('g1_')}.npz")
            lengths = np.array([len(x[2]) for x in part], dtype=np.int64)
            np.savez(out, fps=fps, joint_names=np.array(joints), clip_names=np.array([x[1] for x in part]), clip_length=lengths,
                     clip_index=np.array([x[0] for x in part], dtype=np.int64), clip_motion=np.array([motion_of(rows[x[1]]) for x in part]),
                     root_pos=np.concatenate([x[2] for x in part]), root_quat=np.concatenate([x[3] for x in part]),
                     joint_pos=np.concatenate([x[4] for x in part]), subset_rule=np.array(("test: " if is_test else "train: ") + rule))
            print(f"  wrote {out}: {len(part)} clips, {int(lengths.sum())} frames, {lengths.sum() / fps / 3600:.1f} h @ {fps:g} Hz", flush=True)
            del part
        parts.clear()


if __name__ == "__main__":
    main()
