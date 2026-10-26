"""Shuttle dispatching MDP and three exact solvers: enumeration (backward induction, finite T),
value iteration and policy iteration (infinite horizon, discount gamma).

Model (assumptions are stated in the report):
  state   s in {0, ..., s_max}         customers waiting at the decision epoch
  action  a in {0, 1}                  1 = dispatch a shuttle of capacity K
  cost    c(s, a) = c_f * a + c_h * max(s - K a, 0)
          the shuttle leaves first; customers still waiting after the dispatch are charged c_h
  next    s' = min(max(s - K a, 0) + A, s_max),  A ~ arrival distribution (Unif{1..5})
          arrivals that would push the queue above s_max are turned away (no cost)
We minimize expected discounted cost, so V(s) is a cost-to-go (the assignment's "value"
with reward = -cost). Ties between actions are broken towards "do not dispatch".
"""
from dataclasses import dataclass, field

import numpy as np

TIE_TOL = 1e-9


@dataclass
class ShuttleMDP:
    K: int = 15
    c_f: float = 100.0
    c_h: float = 2.0
    gamma: float = 0.95
    s_max: int = 200
    arrivals: np.ndarray = field(default_factory=lambda: np.arange(1, 6))
    probs: np.ndarray = field(default_factory=lambda: np.full(5, 0.2))

    def __post_init__(self):
        self.arrivals = np.asarray(self.arrivals)
        self.probs = np.asarray(self.probs, dtype=float)
        assert np.isclose(self.probs.sum(), 1.0) and np.all(self.probs >= 0)
        assert self.K >= 1 and self.s_max >= 0
        assert 0 <= self.gamma <= 1  # gamma = 1 only makes sense for finite-horizon enumeration
        self.S = np.arange(self.s_max + 1)
        self.cost, self.P = self._build()

    def remaining(self, s, a):
        return np.maximum(s - self.K * a, 0)

    def _build(self):
        n = self.s_max + 1
        cost = np.zeros((2, n))
        P = np.zeros((2, n, n))
        for a in (0, 1):
            left = self.remaining(self.S, a)
            cost[a] = self.c_f * a + self.c_h * left
            for A, p in zip(self.arrivals, self.probs):
                nxt = np.minimum(left + A, self.s_max)
                np.add.at(P[a], (self.S, nxt), p)
        assert np.allclose(P.sum(axis=2), 1.0), "rows of P must be probability distributions"
        return cost, P

    def q_values(self, V):
        """Q[a, s] = c(s, a) + gamma * E[V(s') | s, a]"""
        return self.cost + self.gamma * self.P @ V

    @staticmethod
    def greedy(Q):
        # dispatch only if strictly cheaper (tie-break towards not dispatching)
        return (Q[1] < Q[0] - TIE_TOL).astype(int)

    def evaluate(self, policy):
        """Exact policy evaluation: solve (I - gamma P_pi) v = c_pi."""
        idx = self.S
        P_pi = self.P[policy, idx]
        c_pi = self.cost[policy, idx]
        return np.linalg.solve(np.eye(len(idx)) - self.gamma * P_pi, c_pi)


def enumeration(mdp, T, V_T=None):
    """Backward induction over t = T-1, ..., 0. Returns V_0 and the (T, |S|) policy table."""
    V = np.zeros(len(mdp.S)) if V_T is None else np.asarray(V_T, dtype=float)
    policies = np.zeros((T, len(mdp.S)), dtype=int)
    for t in range(T - 1, -1, -1):
        Q = mdp.q_values(V)
        policies[t] = mdp.greedy(Q)
        V = Q.min(axis=0)
    return V, policies


def value_iteration(mdp, eps=1e-6, V0=None, max_iter=100_000):
    """Stops when ||V_{k+1} - V_k||_inf < eps (1 - gamma) / (2 gamma), which guarantees the greedy
    policy is eps-optimal (Puterman, Thm 6.3.1). Returns V, policy, number of iterations, history."""
    assert mdp.gamma < 1, "value iteration needs gamma < 1 (infinite horizon)"
    V = np.zeros(len(mdp.S)) if V0 is None else np.asarray(V0, dtype=float)
    tol = eps * (1 - mdp.gamma) / (2 * mdp.gamma) if mdp.gamma > 0 else eps
    history = []
    for k in range(1, max_iter + 1):
        V_new = mdp.q_values(V).min(axis=0)
        delta = np.max(np.abs(V_new - V))
        history.append(delta)
        V = V_new
        if delta < tol:
            break
    else:
        raise RuntimeError("value iteration did not converge")
    return V, mdp.greedy(mdp.q_values(V)), k, np.array(history)


def policy_iteration(mdp, policy0=None, max_iter=1000):
    """Howard's policy iteration with exact evaluation. Keeps the current action when it is tied
    with the best one, so the algorithm cannot cycle between equally good policies."""
    assert mdp.gamma < 1, "policy iteration needs gamma < 1 (infinite horizon)"
    policy = np.zeros(len(mdp.S), dtype=int) if policy0 is None else np.asarray(policy0).copy()
    values = []
    for k in range(1, max_iter + 1):
        V = mdp.evaluate(policy)
        values.append(V)
        Q = mdp.q_values(V)
        best = Q.min(axis=0)
        keep = Q[policy, mdp.S] <= best + TIE_TOL
        new_policy = np.where(keep, policy, Q.argmin(axis=0))
        if np.array_equal(new_policy, policy):
            return V, policy, k, values
        policy = new_policy
    raise RuntimeError("policy iteration did not converge")


def threshold(policy):
    """Smallest s with a dispatch, or None if the policy never dispatches."""
    idx = np.flatnonzero(policy)
    return int(idx[0]) if len(idx) else None
