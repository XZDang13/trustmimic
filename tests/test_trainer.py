import types
from collections import defaultdict

import torch

from trustmimic.trainer import TrustMimicTrainer


def test_reweighted_backward_matches_weighted_bptt():
    """Through a toy closed loop: the tap-based reweighted gradient equals the gradient of Σ_b w_b J_b, w from G_b."""
    torch.manual_seed(0)
    B, T, A, O = 6, 5, 3, 4
    policy = torch.nn.Sequential(torch.nn.Linear(O, 8), torch.nn.Tanh(), torch.nn.Linear(8, A))
    P = lambda obs: policy(obs["policy"][:, -1] + obs["goal"][:, 0])
    Wd = torch.randn(O, A)

    def rollout(taps=None):
        x, J, obs = torch.randn(B, O, generator=torch.Generator().manual_seed(1)), 0.0, []
        for t in range(T):
            o = {"policy": x[:, None], "goal": torch.zeros(B, 1, O)}
            obs.append((o["policy"].detach(), o["goal"]))
            a = P(o) + (0 if taps is None else taps[t])
            x = torch.tanh(x + a @ Wd.T)
            J = J - (x - 0.5).square().sum(-1) * (1 + torch.arange(B))  # rollouts of very different scales
        return J, obs

    host = types.SimpleNamespace(cfg=types.SimpleNamespace(rollout_grad="clip", rollout_clip=1.0), policy=P,
                                 _autocast=lambda: torch.autocast("cpu", enabled=False))
    host.rollout_weights = types.MethodType(TrustMimicTrainer.rollout_weights, host)
    taps = [torch.zeros(B, A, requires_grad=True) for _ in range(T)]
    J, obs = rollout(taps)
    TrustMimicTrainer.reweighted_backward(host, -J.sum(), taps, obs, defaultdict(list))
    got = [p.grad.clone() for p in policy.parameters()]

    # reference: the weights from the action-gradient norms, then the gradient of the weighted objective
    taps = [torch.zeros(B, A, requires_grad=True) for _ in range(T)]
    J, _ = rollout(taps)
    G = torch.stack(torch.autograd.grad(-J.sum(), taps)).square().sum((0, 2)).sqrt()
    w = host.rollout_weights(G).detach()
    policy.zero_grad()
    J, _ = rollout()
    (-(w * J).sum()).backward()
    for a, b in zip(got, (p.grad for p in policy.parameters())):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def test_drawn_starts_weighted_back_estimate_the_mean_over_the_candidates():
    """Starts drawn by the table and weighted q̄ / q: a weighted mean over the draws is the plain mean over the pool."""
    torch.manual_seed(0)
    P, n = 4096, 8
    value = torch.randn(P)
    table = torch.tensor([40.0, 9.0, 4.0, 2.0, 1.0, 1.0, 0.5, 0.02])            # lowest value first; 0.02 is below 1 / ratio
    f = torch.randn(P) + 3.0 * (value < value.median())                           # something that differs between bins
    index, weight, bins = TrustMimicTrainer.draw_starts(value, table, 400_000, ratio=10.0)
    assert abs(float((weight * f[index]).mean()) - float(f.mean())) < 0.02
    assert abs(float(weight.mean()) - 1.0) < 0.01
    # the lowest-value bin is drawn most, at the ratio's limit against the median bin (torch's median of these is 1):
    # 10 times as often, not 40, and the highest-value bin a tenth as often, not a fiftieth
    share = torch.bincount(bins, minlength=n).float() / bins.numel()
    q = table.clamp(1.0 / 10.0, 1.0 * 10.0)
    torch.testing.assert_close(share, q / q.sum(), atol=5e-3, rtol=0)
    assert torch.equal(bins, (value.argsort().argsort() * n // P)[index])


def test_the_start_table_follows_the_mean_norm_of_each_bin():
    host = types.SimpleNamespace(cfg=types.SimpleNamespace(start_bins=3, start_tau=4.0, start_ratio=30.0), _start_table=None,
                                 _start_weight=torch.ones(6), _start_bin=torch.tensor([0, 0, 1, 1, 1, 1]))
    update = lambda G: TrustMimicTrainer.update_start_table(host, torch.tensor(G), defaultdict(list))
    update([4.0, 6.0, 1.0, 1.0, 1.0, 1.0])
    torch.testing.assert_close(host._start_table, torch.tensor([5.0, 1.0, 14.0 / 6]))  # an empty bin starts at the batch mean
    update([9.0, 9.0, 1.0, 1.0, 1.0, 1.0])
    torch.testing.assert_close(host._start_table, torch.tensor([6.0, 1.0, 14.0 / 6]))  # a quarter of the way; the empty bin stays
    # a norm past ratio x the median counts as that: median 1, so 1000 counts 30
    host._start_table = None
    update([1000.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    torch.testing.assert_close(host._start_table, torch.tensor([15.5, 1.0, 35.0 / 6]))


def test_reweighted_backward_weights_drawn_starts_before_the_cap():
    """With drawn starts, the gradient is that of Σ_b w_b q_b J_b, the cap's w from the weighted norms q_b G_b, and the
    table is updated from the unweighted G_b."""
    torch.manual_seed(0)
    B, T, A, O = 6, 4, 3, 4
    policy = torch.nn.Sequential(torch.nn.Linear(O, 8), torch.nn.Tanh(), torch.nn.Linear(8, A))
    P = lambda obs: policy(obs["policy"][:, -1] + obs["goal"][:, 0])
    Wd = torch.randn(O, A)
    drawn = torch.tensor([0.2, 0.5, 1.0, 1.0, 2.0, 4.0])

    def rollout(taps):
        x, J, obs = torch.randn(B, O, generator=torch.Generator().manual_seed(1)), 0.0, []
        for t in range(T):
            o = {"policy": x[:, None], "goal": torch.zeros(B, 1, O)}
            obs.append((o["policy"].detach(), o["goal"]))
            x = torch.tanh(x + (P(o) + taps[t]) @ Wd.T)
            J = J - (x - 0.5).square().sum(-1) * (1 + torch.arange(B))
        return J, obs

    seen = []
    host = types.SimpleNamespace(cfg=types.SimpleNamespace(rollout_grad="clip", rollout_clip=1.0), policy=P,
                                 _autocast=lambda: torch.autocast("cpu", enabled=False), _start_weight=drawn,
                                 update_start_table=lambda G, metrics: seen.append(G.clone()))
    host.rollout_weights = types.MethodType(TrustMimicTrainer.rollout_weights, host)
    taps = [torch.zeros(B, A, requires_grad=True) for _ in range(T)]
    J, obs = rollout(taps)
    TrustMimicTrainer.reweighted_backward(host, -J.sum(), taps, obs, defaultdict(list))
    got = [p.grad.clone() for p in policy.parameters()]

    taps = [torch.zeros(B, A, requires_grad=True) for _ in range(T)]
    J, _ = rollout(taps)
    G = torch.stack(torch.autograd.grad(-J.sum(), taps)).square().sum((0, 2)).sqrt()
    torch.testing.assert_close(seen[0], G)
    w = host.rollout_weights(G * drawn).detach()
    policy.zero_grad()
    J, _ = rollout([torch.zeros(B, A) for _ in range(T)])
    (-(w * drawn * J).sum()).backward()
    for a, p in zip(got, policy.parameters()):
        torch.testing.assert_close(a, p.grad, rtol=1e-4, atol=1e-6)
