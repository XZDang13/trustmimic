"""Pack the LAFAN1 G1 retarget (Unitree's, huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset, g1/*.csv)
into one library file at the library's 50 Hz, in the layout of the BONES-SEED libraries (scripts/split_library.py).

A CSV row is ``x, y, z, qx, qy, qz, qw`` of the pelvis and the 29 joint angles in the order of supermimic's
``g1.JOINT_NAMES``, at 30 fps. Each clip is resampled to 50 Hz as the motion library does (linear, slerp for the root).
``clip_motion`` is the take without its actor (walk1_subject2 -> walk1), so that a split by motion keeps every actor's
recording of a take on one side; ``clip_index`` is the clip's place in the sorted list of files.

The retarget's ground is lower than the BONES-SEED libraries': by forward kinematics the lowest foot point of the
walking clips has its median at +4.0 mm against +8.6 mm in BONES-SEED, and the lowest 1% of frames are 3 to 35 mm
below the floor. ``--lift`` (5 mm) raises every root by one constant to bring the two together; 0 keeps the retarget.

    python scripts/pack_lafan.py data/lafan1_g1/csv --out data/motions/lafan_29dof.npz
"""

import argparse
import glob
import os
import re

import numpy as np

from supermimic.motion.library import _resample
from supermimic.robots import g1
from supermimic.utils.math import quat_continuous, quat_normalize
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src", help="folder of the retarget's g1 CSV files")
    p.add_argument("--out", required=True)
    p.add_argument("--src-fps", type=float, default=30.0)
    p.add_argument("--fps", type=float, default=50.0, help="the library's rate (the env's control rate)")
    p.add_argument("--lift", type=float, default=0.005, help="metres added to every root height")
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.src, "*.csv")))
    if not files:
        raise FileNotFoundError(f"no CSV files in {args.src}")
    nj = len(g1.JOINT_NAMES)
    names, motions, lengths, rps, rqs, jps = [], [], [], [], [], []
    for f in files:
        a = np.loadtxt(f, delimiter=",", dtype=np.float32)
        if a.shape[1] != 7 + nj:
            raise ValueError(f"{f}: expected {7 + nj} columns, got {a.shape[1]}")
        rq = quat_continuous(quat_normalize(torch.from_numpy(a[:, 3:7]))).numpy()
        t_src = np.arange(len(a)) / args.src_fps
        t_dst = np.arange(0.0, t_src[-1] + 1e-9, 1.0 / args.fps)
        rp, rq, jp = _resample(t_src, t_dst, a[:, :3], rq, a[:, 7:])
        rp = rp.numpy().astype(np.float32); rp[:, 2] += args.lift
        name = os.path.splitext(os.path.basename(f))[0]
        names.append(name); motions.append(re.sub(r"_subject\d+$", "", name)); lengths.append(len(rp))
        rps.append(rp); rqs.append(quat_continuous(rq).numpy().astype(np.float32)); jps.append(jp.numpy().astype(np.float32))
    np.savez(args.out, fps=args.fps, joint_names=np.array(g1.JOINT_NAMES), clip_names=np.array(names),
             clip_length=np.array(lengths, dtype=np.int64), clip_index=np.arange(len(names), dtype=np.int64),
             clip_motion=np.array(motions), root_pos=np.concatenate(rps), root_quat=np.concatenate(rqs),
             joint_pos=np.concatenate(jps),
             subset_rule=np.array(f"LAFAN1 G1 retarget (Unitree), all {len(names)} clips, {args.src_fps:g} -> {args.fps:g} Hz, root lifted {args.lift:g} m"))
    frames = sum(lengths)
    print(f"wrote {args.out}: {len(names)} clips of {len(set(motions))} motions, {frames} frames, {frames / args.fps / 3600:.2f} h @ {args.fps:g} Hz")


if __name__ == "__main__":
    main()
