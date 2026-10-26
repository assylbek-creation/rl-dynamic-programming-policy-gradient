"""Shared REINFORCE (vanilla policy gradient) pieces used by CartPole and Pong.

Objective (Lab 4): maximize J(theta) = E[sum_t gamma^t r_t]. We minimize the pseudo-loss
    L(theta) = -(1/B) * sum_episodes sum_t log pi(a_t|s_t) * A_t
where A_t is the discounted reward-to-go G_t (Part 1) or G_t - b(s_t) (Part 2, baseline).
"""
import numpy as np
import torch
import torch.nn as nn


def discounted_returns(rewards, gamma, reset_on_nonzero=False, bootstrap=0.0):
    """Reward-to-go G_t = sum_{k>=t} gamma^(k-t) r_k, computed backwards in O(T).

    bootstrap: value of the state after the last step, added as gamma^(T-t) * bootstrap. Used when an
    episode is cut by a time limit (truncated) rather than ended by the environment.

    reset_on_nonzero: Pong-specific. A non-zero reward marks the end of a point (rally); the
    game is re-served afterwards, so actions in one point do not influence later points. We
    therefore restart the discounted sum at each point boundary (Karpathy, 2016).
    """
    G = np.zeros(len(rewards), dtype=np.float32)
    running = float(bootstrap)
    for t in reversed(range(len(rewards))):
        if reset_on_nonzero and rewards[t] != 0:
            running = 0.0
        running = rewards[t] + gamma * running
        G[t] = running
    return G


class MLP(nn.Module):
    """One hidden layer network; used for the policy (out = n_actions logits) and value (out = 1)."""

    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))

    def forward(self, x):
        return self.net(x)


def make_advantages(returns, baseline, values=None):
    """returns: tensor of G_t for the whole batch (all episodes concatenated).

    baseline = 'none'  -> A_t = G_t                         (Part 1, plain REINFORCE)
               'mean'  -> A_t = (G_t - mean(G)) / std(G)     (return standardization over the batch: a
                                                            heuristic, not a pure baseline -- the mean depends
                                                            on the sampled episode(s) and 1/std rescales)
               'value' -> A_t = G_t - V(s_t)                 (state-dependent, learned baseline)
    """
    if baseline == "none":
        return returns
    if baseline == "mean":
        std = returns.std()
        # Edge case: all returns equal (e.g. every point lost with identical timing) -> std = 0.
        return (returns - returns.mean()) / (std + 1e-8)
    if baseline == "value":
        assert values is not None
        return returns - values.detach()
    raise ValueError(f"unknown baseline {baseline}")
