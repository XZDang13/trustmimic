"""Benchmark a checkpoint on every clip of a motion library, and score each 1 s bin as a reset sampler would.

Every clip is played from its first frame by the policy, until the clip ends or the robot leaves the termination band.
Per clip: the normalized return and whether it failed. Per frame: the discounted return-to-go over the return
attainable from it, in [0, 1], averaged per 1 s bin (a fall earns nothing for the frames it cuts off). Beside that
ground truth, per bin:

* tabular: the sampler state in the checkpoint (reset windows only, a few visits per bin).
* value: the critic at the reference state of the bin's middle frame, over V_max. Needs no rollout.
* imagined: H steps of the policy through the world model from that reference state, bootstrapped with the critic.
* model error: the world model's one-step joint error along the benchmark rollouts.

Written to --out as per-bin and per-clip tensors (``clip_return`` and ``failed`` are what runs/full/compare.py reads).

    python scripts/benchmark.py runs/qs/model_25000_ema1000.pt --motions data/motions/bones_seed_test_29dof.npz --out runs/qs/test_25000.pt
"""

import argparse
from dataclasses import fields

import torch

from supermimic.eval import checkpoint_robot, eval_env_cfg
from supermimic.wm.trainer import SuperMimicCfg, Trainer

GAMMA = 0.99


@torch.no_grad()
def benchmark_pass(tr):
    """Per-frame score and one-step model error on every clip, longest clips first so chunks need few idle steps."""
    env, m, policy = tr.env, tr.env.motions, tr.policy
    N, r_max = env.num_envs, tr.value_max * (1.0 - GAMMA)
    score = torch.zeros(m.num_frames, device=tr.device)
    model_err = torch.zeros(m.num_frames, device=tr.device)
    clip_return = torch.zeros(m.num_clips, device=tr.device)
    failed = torch.zeros(m.num_clips, dtype=torch.bool, device=tr.device)
    order = m.clip_length.argsort(descending=True)
    for start in range(0, m.num_clips, N):
        clips = order[start : start + N]
        env_clip = torch.cat((clips, clips[-1:].expand(N - clips.numel())))
        length = m.clip_length[env_clip]
        T = max(int(length.max()) - 1, 1)
        obs = env.reset(frames=m.clip_start[env_clip])
        alive = torch.ones(N, dtype=torch.bool, device=tr.device)
        fell = torch.zeros_like(alive)
        rewards = torch.zeros(T, N, device=tr.device)
        errs = torch.zeros(T, N, device=tr.device)
        for t in range(T):
            action = policy(obs)
            state = obs["state"]
            with tr._autocast():
                predicted = tr.world_model(state, action, obs["context"]).float()
            obs, reward, terminated, truncated, info = env.step(action)
            reached = info["next_obs"]["state"]
            rewards[t] = reward * alive
            errs[t] = (predicted[:, 13:] - reached[:, 13:]).square().mean(-1).sqrt() * alive
            fell |= alive & terminated
            alive &= ~(terminated | truncated)
            if not alive.any():
                break
        go, ret = torch.zeros(N, device=tr.device), rewards.sum(0)
        steps = (length - 1).clamp_min(1).float()
        for t in reversed(range(T)):
            go = rewards[t] + GAMMA * go
            left = (length - 1 - t).clamp_min(1).float()
            attainable = r_max * (1.0 - GAMMA**left) / (1.0 - GAMMA)
            inside = t < length - 1
            f = m.clip_start[env_clip[inside]] + t
            score[f] = (go / attainable)[inside]
            model_err[f] = errs[t][inside]
        last = m.clip_start[env_clip] + (length - 1).clamp_min(0)
        score[last] = score[(last - 1).maximum(m.clip_start[env_clip])]  # no step leaves the last frame
        n = clips.numel()
        clip_return[clips] = (ret / (r_max * steps))[:n]
        failed[clips] = fell[:n]
        if (start // N) % 5 == 0:
            print(f"benchmark {start + n} / {m.num_clips}: {clip_return[order[: start + n]].mean():.4f}, "
                  f"failed {int(failed.sum())}", flush=True)
    return score, model_err, clip_return, failed


def value_of(tr, critic_obs):
    """V in float32: bf16 leaves only about 60 distinct values near V_max."""
    with torch.autocast("cuda", enabled=False):
        return tr._value(critic_obs.float()).float().squeeze(-1)


def per_bin(m, frame_values):
    total = torch.zeros(m.num_bins, device=frame_values.device).index_add_(0, m.frame_bin, frame_values)
    count = torch.zeros(m.num_bins, device=frame_values.device).index_add_(0, m.frame_bin, torch.ones_like(frame_values))
    return total / count


@torch.no_grad()
def amortized(tr, horizon, batch):
    """Critic value and imagined return from the reference state of each bin's middle frame."""
    env, m, task = tr.env, tr.env.motions, tr.task
    frames_all = (m.bin_start + m.bin_end) // 2
    value = torch.zeros(m.num_bins, device=tr.device)
    imagined = torch.zeros(m.num_bins, device=tr.device)
    survive = torch.zeros(m.num_bins, device=tr.device)
    H = tr.env_cfg.history_len
    scale, q0 = env.action_scale, env.default_joint_pos
    for i in range(0, m.num_bins, batch):
        frames = frames_all[i : i + batch]
        n = frames.numel()
        clip_end = m.clip_end[m.frame_clip[frames]]
        state = torch.cat((m.root_pos[frames], m.root_quat[frames], m.root_lin_vel[frames], m.root_ang_vel[frames],
                           m.joint_pos[frames], m.joint_vel[frames]), -1).float()
        prev_action = ((m.joint_pos[frames].float() - q0) / scale)
        context = torch.zeros(n, env.CONTEXT_DIM, device=tr.device)
        context[:, 0] = 1.0
        with tr._autocast():
            proprio = task.proprio(state, prev_action, context)
            goal = task.goal(state, frames, clip_end)
            value[i : i + n] = value_of(tr, task.critic_obs(proprio, state, goal, context))
            history = proprio[:, None].expand(-1, H, -1).clone()
            c = torch.ones(n, device=tr.device)
            live = (frames < clip_end).float()
            J = torch.zeros(n, device=tr.device)
            f = frames
            for t in range(horizon):
                state, history, prev_action, goal, reward, done, critic_obs = tr._imagine_step(
                    state, history, prev_action, goal, f, clip_end, context)
                f = torch.minimum(f + 1, clip_end)
                truncated = (f >= clip_end).float()
                J = J + GAMMA**t * c * live * reward.float()
                c = c * (1.0 - done.float())
                boot = live if t == horizon - 1 else truncated * live
                J = J + GAMMA ** (t + 1) * c * boot * value_of(tr, critic_obs)
                live = live * (1.0 - truncated)
        imagined[i : i + n] = J
        survive[i : i + n] = c
        if (i // batch) % 50 == 0:
            print(f"amortized {i + n} / {m.num_bins}", flush=True)
    return value / tr.value_max, imagined / tr.value_max, survive


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--motions", default="../supermimic/data/motions/bones_seed_23dof.npz")
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    known = {f.name for f in fields(SuperMimicCfg)}
    cfg = SuperMimicCfg(**{k: v for k, v in ckpt["cfg"].items() if k in known})
    cfg.compile, cfg.buffer_steps = False, 16
    env_cfg = eval_env_cfg(args.motions, args.num_envs, robot=checkpoint_robot(args.checkpoint))
    tr = Trainer(env_cfg, cfg, log_dir="/tmp/diag_difficulty")
    tr.load(args.checkpoint)
    tr.policy.eval(), tr.critic.eval(), tr.world_model.eval()
    m = tr.env.motions
    print(m, flush=True)

    value, imagined, survive = amortized(tr, args.horizon, args.num_envs)
    score, model_err, clip_return, failed = benchmark_pass(tr)
    torch.save({"checkpoint": args.checkpoint, "truth": per_bin(m, score).cpu(), "bin_err": per_bin(m, model_err).cpu(),
                "value": value.cpu(), "imagined": imagined.cpu(), "survive": survive.cpu(),
                "tabular": ckpt["sampler"]["bin_score"].float().cpu(), "visits": ckpt["sampler"]["bin_visits"].float().cpu(),
                "clip_return": clip_return.cpu(), "failed": failed.cpu(), "frame_clip": m.frame_clip[m.bin_start].cpu(),
                "bin_start": m.bin_start.cpu(), "bin_end": m.bin_end.cpu(), "clip_end": m.clip_end[m.frame_clip[m.bin_start]].cpu(),
                "bin_low": (score.new_full((m.num_bins,), 1.0).scatter_reduce_(0, m.frame_bin, score, "amin")).cpu()}, args.out)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
