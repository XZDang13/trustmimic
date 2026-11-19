"""SuperMimic's policy update with each rollout's action gradient weighted and the imagination starts drawn by it.

- Per-rollout weighting (``rollout_grad``): a few rollouts carry most of the gradient through the world model.
  Each rollout's action gradient norm G_b = ||∂J/∂a_{·,b}|| is capped at
  ``rollout_clip`` x the batch median ("clip"), or set to the median ("normalize").
- Starts drawn by their gradient norm (``start_pool``): a cap takes weight from the starts whose rollouts have large
  gradients. Drawing those starts more often and weighting each rollout by the inverse keeps the batch gradient's
  expectation and makes the rollouts' contributions more alike, so the cap removes less. The norm is predicted before the rollout
  from a table of its mean by quantile of the critic's value at the start, kept from the rollouts themselves.

Both change only the policy's update. The critic targets and the simulator reward stay as in SuperMimic. Everything
else (collection, world model, critic, reset sampling) is ``supermimic.wm.trainer``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from supermimic.wm.trainer import SuperMimicCfg, Trainer


ROLLOUT_STEPS_PER_PASS = 4096 * 8   # policy recompute in reweighted_backward, in rollout-steps per pass
WEIGHTINGS = ("clip", "normalize")


@dataclass
class TrustMimicCfg(SuperMimicCfg):
    rollout_grad: str = "none"              # per-rollout weighting of the action gradient: "none", "clip", "normalize"
    rollout_clip: float = 1.0               # "clip": cap each rollout's ||∂J/∂a|| at this x the batch median
    start_pool: int = 0                     # draw the imagination starts from this x the batch of replay candidates, in
                                            # proportion to the table's gradient norm at each candidate's value (0: off)
    start_bins: int = 32                    # value quantiles of the candidates that the table holds
    start_tau: float = 200.0                # time constant of the table, in policy updates
    start_ratio: float = 30.0               # a bin is drawn at most this x and at least 1 / this x as often as the median bin


class TrustMimicTrainer(Trainer):
    algorithm_name = "TrustMimic"
    log_keys = Trainer.log_keys[:-6] + ("policy/start_ess", "policy/start_spread") + Trainer.log_keys[-6:]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.cfg.rollout_grad not in ("none",) + WEIGHTINGS:
            raise ValueError(f"rollout_grad: {self.cfg.rollout_grad}")
        if self.cfg.start_pool > 1 and self.cfg.rollout_grad not in WEIGHTINGS:
            raise ValueError("start_pool needs a per-rollout weighting: the table is kept from the rollouts' gradient norms")
        self._start_table = None                                     # mean gradient norm by value quantile (start_bins,)
        self._start_weight = self._start_bin = None                  # of the batch in flight: (B,) each, or None
        self._transition_fn, self._readout_fn = self._imagine_transition, self._imagine_readout
        if self.cfg.compile:
            mode = "max-autotune-no-cudagraphs" if self.cfg.max_autotune else None
            self._transition_fn = torch.compile(self._imagine_transition, dynamic=False, mode=mode)
            self._readout_fn = torch.compile(self._imagine_readout, dynamic=False, mode=mode)

    def _imagine_transition(self, state, history, prev_action, goal, frames, clip_end, context, tap=None):
        """What the next step depends on. ``tap`` (B, A) is added to the action: its gradient is ∂J/∂a_t."""
        task = self.task
        action = self.policy({"policy": history, "goal": goal})
        if tap is not None:
            action = action + tap
        next_state = self.world_model(state, action, context)
        next_frames = torch.minimum(frames + 1, clip_end)
        proprio = task.proprio(next_state, action, context)
        next_goal = task.goal(next_state, next_frames, clip_end)
        history = torch.cat((history[:, 1:], task.add_noise(proprio)[:, None]), 1)
        return next_state, history, action, next_goal, proprio, next_frames

    def _imagine_readout(self, next_state, action, prev_action, next_frames, proprio, next_goal, context):
        """What no later step depends on, for one step or for all steps of a rollout flattened into one batch."""
        task = self.task
        reward, _ = task.reward(next_state, action, prev_action, next_frames)
        done = task.termination(next_state, next_frames)
        critic_obs = task.critic_obs(proprio, next_state, next_goal, context)
        return reward, done, critic_obs

    def _imagine_step(self, state, history, prev_action, goal, frames, clip_end, context, tap=None):
        """SuperMimic's seven-value imagined step, made of the two halves above."""
        next_state, history, action, next_goal, proprio, next_frames = self._imagine_transition(
            state, history, prev_action, goal, frames, clip_end, context, tap)
        reward, done, critic_obs = self._imagine_readout(next_state, action, prev_action, next_frames, proprio, next_goal, context)
        return next_state, history, action, next_goal, reward, done, critic_obs

    def reweighted_backward(self, loss, taps, obs, metrics):
        """The gradient Σ_t ∂J/∂a_t · ∂π(o_t)/∂θ with each rollout's ∂J/∂a weighted.

        The backward goes to the action taps only; the policy is then recomputed at the stored observations
        (held fixed), and the weighted action gradients are pushed into its parameters.
        """
        g = torch.stack(torch.autograd.grad(loss, taps))                           # (T, B, A)
        G = g.square().sum((0, 2)).sqrt()
        drawn = getattr(self, "_start_weight", None)
        if drawn is not None:                                                      # starts drawn by the table: a start
            self.update_start_table(G, metrics)                                    # drawn q times as often counts 1 / q,
            g = g * drawn[None, :, None]                                           # and the rule sees what it contributes
            G = G * drawn
        w = self.rollout_weights(G)
        g = g * w[None, :, None]
        T, B, A = g.shape
        chunk = max(1, ROLLOUT_STEPS_PER_PASS // B)                              # bounds the recompute's memory at long H
        for t in range(0, T, chunk):
            history = torch.cat([h for h, _ in obs[t : t + chunk]])
            goal = torch.cat([x for _, x in obs[t : t + chunk]])
            with self._autocast():
                action = self.policy({"policy": history, "goal": goal}).float()
            (action * g[t : t + chunk].flatten(0, 1)).sum().backward()
        top = G.square().sort(descending=True).values
        metrics["policy/rollout_top1_share"].append(top[: max(1, B // 100)].sum() / top.sum().clamp_min(1e-30))
        metrics["policy/rollout_weight_mean"].append(w.mean())
        c = w * G
        metrics["policy/rollout_ess"].append(c.sum().square() / c.square().sum().clamp_min(1e-30) / B)

    @staticmethod
    def draw_starts(value, table, batch, ratio):
        """``batch`` of the candidates, drawn in proportion to the table at each one's value quantile.

        ``value`` (P,) is the critic's value at the candidates and ``table`` (n,) the mean gradient norm of rollouts by
        value quantile of a pool, lowest value first. A bin is drawn at most ``ratio`` x, and at least 1 / ``ratio`` x,
        as often as the median bin. Returns the drawn indices (with replacement), each one's weight q̄ / q, under
        which a weighted mean over the draws estimates the mean over the candidates, and its bin."""
        n = table.numel()
        bins = (value.argsort().argsort() * n // value.numel()).clamp_max(n - 1)
        ref = table.median().clamp_min(1e-30)
        q = table.clamp(ref / ratio, ref * ratio)[bins]
        index = torch.multinomial(q, batch, replacement=True)
        return index, q.mean() / q[index], bins[index]

    def resampled_start(self, batch):
        """``imagination_start`` with the starts drawn from ``start_pool`` x as many candidates by ``draw_starts``.

        Before the table's first update the first ``batch`` candidates are taken as they come."""
        cfg = self.cfg
        pool = self.imagination_start(batch * cfg.start_pool)
        state, _, _, goal, _, _, context, proprio = pool
        with torch.no_grad(), self._autocast():
            value = self._value(self.task.critic_obs(proprio, state, goal, context)).reshape(-1).float()
        n = cfg.start_bins
        if self._start_table is None:
            index = torch.arange(batch, device=self.device)
            weight = torch.ones(batch, device=self.device)
            bins = (value.argsort().argsort() * n // value.numel()).clamp_max(n - 1)[index]
        else:
            index, weight, bins = self.draw_starts(value, self._start_table, batch, cfg.start_ratio)
        self._start_weight, self._start_bin = weight, bins
        return tuple(x[index] for x in pool)

    def update_start_table(self, G, metrics):
        """Move the table toward this batch's mean gradient norm per value bin, from the unweighted norms ``G`` (B,).

        Within a bin the starts are drawn as the replay holds them, so the bin's mean is unbiased. Norms count up to
        ``start_ratio`` x the replay's median (the batch's, weighted back), past which a draw could not follow them
        anyway; a bin with no rollout in the batch keeps its value."""
        cfg, weight, bins = self.cfg, self._start_weight, self._start_bin
        order = G.argsort()
        cum = weight[order].cumsum(0)
        median = G[order][torch.searchsorted(cum, cum[-1] / 2).clamp_max(G.numel() - 1)]
        g = G.clamp_max(cfg.start_ratio * median).float()
        total = torch.zeros(cfg.start_bins, device=G.device).index_add_(0, bins, g)
        count = torch.zeros(cfg.start_bins, device=G.device).index_add_(0, bins, torch.ones_like(g))
        mean = total / count.clamp_min(1.0)
        if self._start_table is None:
            self._start_table = torch.where(count > 0, mean, g.mean())
        else:
            self._start_table = self._start_table + (count > 0).float() / max(cfg.start_tau, 1.0) * (mean - self._start_table)
        metrics["policy/start_ess"].append(weight.sum().square() / weight.square().sum() / weight.numel())
        metrics["policy/start_spread"].append(self._start_table.max() / self._start_table.median().clamp_min(1e-30))

    def update_critic(self, rec, metrics):
        """``Trainer.update_critic`` with each rollout weighted as its start was drawn, so the critic's loss stays a
        mean over the replay's starts. Without drawn starts it is the base update."""
        drawn = self._start_weight
        if drawn is None:
            return super().update_critic(rec, metrics)
        cfg = self.cfg
        obs = rec["critic_obs"]                                      # (T+1, B, C)
        T = obs.shape[0] - 1
        mask = rec["live"].bool()                                    # (T, B)
        if self.update_input_normalizers:
            self.critic.update_normalizers(obs[:-1].flatten(0, 1), mask.flatten())
        with torch.no_grad():
            values = self._value(obs.flatten(0, 1)).view(T + 1, -1)
            targets = torch.zeros_like(rec["reward"])
            next_return = values[T]
            for t in reversed(range(T)):
                next_return = torch.where(rec["truncated"][t].bool(), values[t + 1], next_return)
                targets[t] = rec["reward"][t] + cfg.gamma * (1.0 - rec["done"][t]) * (
                    (1.0 - cfg.lambda_) * values[t + 1] + cfg.lambda_ * next_return)
                next_return = targets[t]
        x, y, w = obs[:-1].flatten(0, 1), targets.flatten(), (mask.float() * drawn[None]).flatten()
        n = x.shape[0]
        size = max(1, n // cfg.critic_minibatches)
        for _ in range(cfg.critic_epochs):
            perm = torch.randperm(n, device=self.device)
            for i in range(cfg.critic_minibatches):
                idx = perm[i * size : (i + 1) * size]
                loss = self._critic_loss_fn(x[idx], y[idx], w[idx])
                self.critic_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
                self.critic_optimizer.step()
                metrics["critic/loss"].append(loss.detach())
        with torch.no_grad():
            pred = self.critic(x).value
            count = w.sum().clamp_min(1.0)
            y_mean = (w * y).sum() / count
            y_var = (w * (y - y_mean).square()).sum() / count
            res = y - pred
            res_var = (w * (res - (w * res).sum() / count).square()).sum() / count
            metrics["critic/explained_variance"].append(1.0 - res_var / y_var.clamp_min(1e-8))
            metrics["critic/value"].append((w * pred).sum() / count)
            metrics["critic/above_max"].append((w * (pred > self.value_max)).sum() / count)

    def save(self, path):
        """The checkpoint, and the start table beside it (``model_<i>_start.pt``) for a resumed run to take up."""
        super().save(path)
        if self._start_table is not None:
            torch.save({"table": self._start_table.detach().clone()}, Path(path).with_name(f"{Path(path).stem}_start.pt"))

    def load(self, path):
        super().load(path)
        beside = Path(path).with_name(f"{Path(path).stem}_start.pt")
        if self.cfg.start_pool > 1 and beside.exists():
            table = torch.load(beside, map_location=self.device, weights_only=True)["table"]
            if table.numel() == self.cfg.start_bins:
                self._start_table = table.float()

    def rollout_weights(self, G):
        """Per-rollout weights on the action gradient, from its norms G (B,)."""
        cfg = self.cfg
        ref = G.median().clamp_min(1e-12)
        if cfg.rollout_grad == "clip":
            return (cfg.rollout_clip * ref / G.clamp_min(1e-12)).clamp_max(1.0)
        if cfg.rollout_grad == "normalize":
            return ref / G.clamp_min(1e-12)
        raise ValueError(f"rollout_grad: {cfg.rollout_grad}")

    def imagine(self, metrics):
        cfg, task = self.cfg, self.task
        B, T, gamma = cfg.imagine_batch, cfg.horizon, cfg.gamma
        self._start_weight = self._start_bin = None
        start = self.resampled_start(B) if cfg.start_pool > 1 else self.imagination_start(B)
        state, history, prev_action, goal, frames, clip_end, context, proprio = start
        drawn = self._start_weight                                  # None, or each rollout's weight q̄ / q

        survival = torch.ones(B, device=self.device)                # ĉ_t
        live = (frames < clip_end).float()                          # not yet truncated at the clip end
        objective = torch.zeros(B, device=self.device)
        rec = defaultdict(list)
        path = [[] for _ in range(6)]                               # the readout's inputs, per step
        reweight = cfg.rollout_grad in WEIGHTINGS
        taps, obs = [], []
        rec["critic_obs"].append(task.critic_obs(proprio, state, goal, context))

        self.world_model.requires_grad_(False)
        self.critic.requires_grad_(False)
        try:
            with self._autocast():
                for t in range(T):
                    previous = prev_action
                    args = (state, history, prev_action, goal, frames, clip_end, context)
                    if reweight:
                        obs.append((history.detach(), goal.detach()))
                        taps.append(torch.zeros(B, prev_action.shape[-1], device=self.device, requires_grad=True))
                        args = args + (taps[-1],)
                    if cfg.checkpoint_steps:
                        out = checkpoint(self._transition_fn, *args, use_reentrant=False)
                    else:
                        out = self._transition_fn(*args)
                    state, history, prev_action, goal, proprio, frames = out
                    for x, v in zip(path, (state, prev_action, previous, frames, proprio, goal)):
                        x.append(v)
                # each pass costs its kernel launches whatever the batch, so all steps go through once
                reward, done, critic_obs = self._readout_fn(*(torch.cat(x) for x in path), context.repeat(T, 1))
                value = self._value(critic_obs).view(T, B)
                reward, done = reward.view(T, B), done.view(T, B)
                critic_obs = critic_obs.view(T, B, -1)
                for t in range(T):
                    truncated = (path[3][t] >= clip_end).float()
                    objective = objective + gamma**t * survival * live * reward[t]
                    rec["reward"].append(reward[t].detach())
                    rec["done"].append(done[t].detach())
                    rec["truncated"].append(truncated)
                    rec["live"].append(live)
                    rec["survival"].append(survival.detach())
                    rec["critic_obs"].append(critic_obs[t].detach())
                    survival = survival * (1.0 - done[t])
                    # clip end: the critic bootstraps the rest of the episode
                    bootstrap = truncated * live
                    if t == T - 1:
                        bootstrap = live
                    objective = objective + gamma ** (t + 1) * survival * bootstrap * value[t]
                    live = live * (1.0 - truncated)
            # backward while ω and ψ are frozen: checkpointed steps are recomputed here
            loss = -objective.mean() / T
            self.policy_optimizer.zero_grad(set_to_none=True)
            if reweight:
                self.reweighted_backward(loss, taps, obs, metrics)
            else:
                loss.backward()
        finally:
            self.world_model.requires_grad_(True)
            self.critic.requires_grad_(True)

        metrics["policy/grad_norm"].append(torch.nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm))
        torch.nn.utils.clip_grad_value_(self.policy.parameters(), cfg.max_grad_value)
        self.policy_optimizer.step()

        over = (lambda x: x.mean()) if drawn is None else (lambda x: (x * drawn).sum() / drawn.sum())
        metrics["policy/objective"].append(over(objective.detach()))
        metrics["imagine/reward"].append(over(torch.stack(rec["reward"]).mean(0)))
        metrics["imagine/survival_H"].append(over(survival.detach()))
        metrics["imagine/action_abs"].append(prev_action.detach().abs().mean())
        return {k: torch.stack(v) for k, v in rec.items()}
