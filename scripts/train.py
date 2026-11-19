"""Train SuperMimic with the trustmimic policy update: a cap on each rollout's action gradient, starts drawn by it.

    PYTHONPATH=runs/sampler/code python scripts/train.py --robot g1_23dof --motions data/motions/bones_seed_train_23dof.npz \\
        --horizon 64 --imagine-batch 1024 --rollout-grad clip --rollout-clip 10 --start-pool 8 --policy-lr-scale 2 \\
        --sampler-min-frames-left 50 --hard-refresh 2000 --hard-fraction 0.05 --policy-ema 1000 --policy-ema-start 5000 \\
        --iterations 15000 --log-dir runs/qs
    python scripts/train.py --resume runs/qs/model_1000.pt

The reset sampler and the policy averages are in the reset-sampling tree (runs/sampler/code: supermimic ed8f2d4 with
runs/sampler/supermimic.patch), which has to come first on the path for their options.
"""

import argparse
import os
from dataclasses import fields
from pathlib import Path

# less fragmentation in torch's caching allocator, so the simulator's CUDA-graph launches still find memory
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from supermimic.envs import G1TrackingEnvCfg

from trustmimic.trainer import TrustMimicCfg, TrustMimicTrainer


def scale_policy_lr(trainer, scale):
    """Multiply the policy's learning rate and leave the world model's and the critic's; the decay carries on."""
    scheduler = trainer.schedulers[trainer.optimizers.index(trainer.policy_optimizer)]
    scheduler.base_lrs = [lr * scale for lr in scheduler.base_lrs]
    for group in trainer.policy_optimizer.param_groups:
        group["lr"] *= scale


def restore_policy_averages(trainer, checkpoint):
    """On a resume, take the eval-only policy averages up where the checkpoint left them.

    ``Trainer.save`` writes each average beside the checkpoint as ``<stem>_ema<tau>.pt`` but ``Trainer.load`` does not
    read them, so a resumed run would start its averages again from the raw policy. An average whose file is missing
    starts from the raw policy, as before."""
    path, names = Path(checkpoint), [n for n, _ in trainer.policy.named_parameters()]
    found = {}
    for tau in trainer.cfg.policy_ema:
        beside = path.with_name(f"{path.stem}_ema{tau}{path.suffix}")
        if beside.exists():
            policy = torch.load(beside, map_location=trainer.device)["policy"]
            found[tau] = [policy[n].clone() for n in names]
    if found:
        params = [p.detach() for p in trainer.policy.parameters()]
        trainer._policy_ema = {tau: found.get(tau) or [p.clone() for p in params] for tau in trainer.cfg.policy_ema}
        print(f"policy averages restored: {sorted(found)}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--motions", default="../supermimic/data/motions/bones_seed")
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--iterations", type=int, default=320_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-dir", default="runs/trustmimic")
    p.add_argument("--save-interval", type=int, default=1000)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--resume", default=None)
    p.add_argument("--warmup-steps", type=int, default=None,
                   help="simulator steps per env before the first update; a checkpoint holds no replay, so 1000 refills it")
    p.add_argument("--robot", default=None, help="robot variant, e.g. g1_23dof (default: the env's)")
    # reset sampling and policy averages: these exist only in the reset-sampling tree, so run with
    # PYTHONPATH=runs/sampler/code (supermimic ed8f2d4 with runs/sampler/supermimic.patch)
    p.add_argument("--sampler-min-frames-left", type=int, default=None, help="no resets closer to the clip end")
    p.add_argument("--sampler-average-visits", action="store_true", help="average a bin's first visits before the EMA")
    p.add_argument("--sampler-mix", type=float, nargs=3, default=None, help="uniform, hard and past shares of resets")
    p.add_argument("--hard-refresh", type=int, default=None, help="rank all bins by imagined return every so many iterations")
    p.add_argument("--hard-fraction", type=float, default=None, help="the hard share's set: this lowest share of bins")
    p.add_argument("--hard-horizon", type=int, default=None, help="imagined steps of the hard-set score; 0 is the critic alone")
    p.add_argument("--hard-batch", type=int, default=None,
                   help="bins scored at once when the hard set is ranked (default 4,096); larger is faster and gives the same ranking")
    p.add_argument("--hard-score", choices=("imagined", "falls"), default=None,
                   help="rank the hard set by imagined return or by real failure rate")
    p.add_argument("--policy-ema", type=int, nargs="*", default=None,
                   help="time constants, in iterations, of eval-only policy weight averages (model_<it>_ema<tau>.pt)")
    p.add_argument("--policy-ema-start", type=int, default=None, help="the averages start from the policy at this iteration")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--imagine-batch", type=int, default=None)
    p.add_argument("--horizon", type=int, default=None, help="imagination horizon H (default 32)")
    p.add_argument("--rollout-grad", choices=("none", "clip", "normalize"), default=None,
                   help="per-rollout weighting of the action gradient")
    p.add_argument("--rollout-clip", type=float, default=None, help="clip: cap at this x the batch median")
    p.add_argument("--start-pool", type=int, default=None,
                   help="draw the imagination starts from this x the batch of replay candidates, by the table of gradient norm")
    p.add_argument("--start-bins", type=int, default=None, help="value quantiles the table holds")
    p.add_argument("--start-tau", type=float, default=None, help="time constant of the table, in policy updates")
    p.add_argument("--start-ratio", type=float, default=None, help="most and least a bin is drawn, x the median bin")
    p.add_argument("--wm-batch-size", type=int, default=None)
    p.add_argument("--wm-batches", type=int, default=None, help="world-model updates per iteration (default 10)")
    p.add_argument("--learning-rate", type=float, default=None)
    p.add_argument("--policy-lr-scale", type=float, default=None, help="multiply the policy's learning rate only")
    p.add_argument("--checkpoint", action=argparse.BooleanOptionalAction, default=None,
                   help="recompute imagined activations in backward to save memory (default: off)")
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None,
                   help="bf16 autocast for the world-model fit and imagination (default: on)")
    args = p.parse_args()

    env_kw = {"robot": args.robot, "sampler_min_frames_left": args.sampler_min_frames_left,
              "sampler_average_visits": args.sampler_average_visits or None,
              "sampler_mix": tuple(args.sampler_mix) if args.sampler_mix else None}
    env_kw = {k: v for k, v in env_kw.items() if v is not None}
    known = {f.name for f in fields(G1TrackingEnvCfg)}
    if set(env_kw) - known:
        p.error(f"{sorted(set(env_kw) - known)} need the reset-sampling tree first on the path: PYTHONPATH=runs/sampler/code")
    env_cfg = G1TrackingEnvCfg(motion_files=args.motions, num_envs=args.num_envs, device=args.device, **env_kw)
    cfg = TrustMimicCfg()
    if args.imagine_batch:
        cfg.imagine_batch = args.imagine_batch
    if args.warmup_steps is not None:
        cfg.warmup_steps = args.warmup_steps
    for name in ("horizon", "rollout_grad", "rollout_clip", "start_pool", "start_bins", "start_tau", "start_ratio"):
        if getattr(args, name) is not None:
            setattr(cfg, name, getattr(args, name))
    if args.wm_batch_size:
        cfg.wm_batch_size = args.wm_batch_size
    if args.wm_batches is not None:
        cfg.wm_batches = args.wm_batches
    if args.learning_rate:
        cfg.learning_rate = args.learning_rate
    if args.checkpoint is not None:
        cfg.checkpoint_steps = args.checkpoint
    if args.bf16 is not None:
        cfg.bf16 = args.bf16
    sampling = {"hard_refresh": args.hard_refresh, "hard_fraction": args.hard_fraction, "hard_horizon": args.hard_horizon,
                "hard_score": args.hard_score, "hard_batch": args.hard_batch,
                "policy_ema": tuple(args.policy_ema) if args.policy_ema is not None else None,
                "policy_ema_start": args.policy_ema_start}
    for name, value in sampling.items():
        if value is not None:
            if not hasattr(cfg, name):
                p.error(f"--{name.replace('_', '-')} needs the reset-sampling tree first on the path: PYTHONPATH=runs/sampler/code")
            setattr(cfg, name, value)
    trainer = TrustMimicTrainer(env_cfg, cfg, seed=args.seed, log_dir=args.log_dir, use_wandb=args.wandb)
    print(trainer.env.motions)
    if args.resume:
        trainer.load(args.resume)
        restore_policy_averages(trainer, args.resume)
    if args.policy_lr_scale is not None:
        scale_policy_lr(trainer, args.policy_lr_scale)
    # torch.compile's C++ wrapper (TORCHINDUCTOR_CPP_WRAPPER=1) launches kernels through the CUDA driver API, which
    # needs a current context on the launching thread. Autograd runs CUDA backwards on its own device thread, and a
    # compiled backward read from the cache runs nothing there that would make the context current ("invalid device
    # context"): one eager backward does.
    warm = torch.zeros(1, device="cuda", requires_grad=True)
    (warm * 2).sum().backward()
    try:
        trainer.train(args.iterations, save_interval=args.save_interval, log_interval=args.log_interval)
    finally:
        trainer.close()


if __name__ == "__main__":
    main()
