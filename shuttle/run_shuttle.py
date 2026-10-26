"""Solve the shuttle MDP (K=15, c_f=100, c_h=2, A~Unif{1..5}, s_max=200, gamma=0.95) and make
the required plots:
  a) enumeration, T=500: V_0(s)            -> results/shuttle/a_enumeration_V0.png
  b) value iteration:    V*(s)             -> results/shuttle/b_value_iteration_V.png
  c) policy iteration:   pi*(s)            -> results/shuttle/c_policy_iteration_policy.png
plus supporting figures (comparison of the three methods,
value-iteration convergence).

    python shuttle/run_shuttle.py
"""
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mdp import ShuttleMDP, enumeration, policy_iteration, threshold, value_iteration

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "shuttle")


def main():
    os.makedirs(OUT, exist_ok=True)
    mdp = ShuttleMDP()
    s = mdp.S

    t0 = time.time(); V_enum, pol_t = enumeration(mdp, T=500); t_enum = time.time() - t0
    t0 = time.time(); V_vi, pol_vi, it_vi, hist = value_iteration(mdp, eps=1e-6); t_vi = time.time() - t0
    t0 = time.time(); V_pi, pol_pi, it_pi, _ = policy_iteration(mdp); t_pi = time.time() - t0

    summary = {
        "threshold_enumeration_t0": threshold(pol_t[0]),
        "threshold_value_iteration": threshold(pol_vi),
        "threshold_policy_iteration": threshold(pol_pi),
        "value_iteration_iterations": it_vi, "policy_iteration_iterations": it_pi,
        "max_abs_diff_enum_vs_vi": float(np.max(np.abs(V_enum - V_vi))),
        "max_abs_diff_vi_vs_pi": float(np.max(np.abs(V_vi - V_pi))),
        "V_star_at": {int(k): round(float(V_pi[k]), 3) for k in (0, 5, 10, 13, 15, 50, 100, 200)},
        "runtime_s": {"enumeration": round(t_enum, 3), "value_iteration": round(t_vi, 3),
                      "policy_iteration": round(t_pi, 3)},
    }
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    np.savez(os.path.join(OUT, "solutions.npz"), V_enum=V_enum, V_vi=V_vi, V_pi=V_pi,
             pol_t=pol_t, pol_vi=pol_vi, pol_pi=pol_pi)
    print(json.dumps(summary, indent=2))

    sub = "K=15, $c_f$=100, $c_h$=2, $A_t$~Unif{1,...,5}, γ=0.95"

    def value_plot(V, title, fname, pol):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(s, V, lw=2)
        th = threshold(pol)
        if th is not None:
            ax.axvline(th, color="gray", ls="--", lw=1, label=f"dispatch threshold s = {th}")
            ax.legend()
        ax.set_xlabel("number of customers waiting, s")
        ax.set_ylabel("optimal expected discounted cost V(s)")
        ax.set_title(f"{title}\n{sub}", fontsize=11)
        ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, fname), dpi=150); plt.close(fig)

    value_plot(V_enum, "(a) Enumeration, T = 500: optimal value at t = 0", "a_enumeration_V0.png", pol_t[0])
    value_plot(V_vi, f"(b) Value iteration (T = ∞, {it_vi} iterations)", "b_value_iteration_V.png", pol_vi)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.step(s, pol_pi, where="mid", lw=2)
    ax.set_yticks([0, 1], ["0: wait", "1: dispatch"])
    ax.set_xlabel("number of customers waiting, s")
    ax.set_ylabel("optimal action π*(s)")
    ax.set_title(f"(c) Policy iteration ({it_pi} iterations): optimal policy, threshold s = {threshold(pol_pi)}\n{sub}",
                 fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "c_policy_iteration_policy.png"), dpi=150); plt.close(fig)

    # Supporting: zoom of the three value functions + policy, on s <= 40
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    m = s <= 40
    ax1.plot(s[m], V_enum[m], "o-", ms=4, label="enumeration V_0 (T=500)")
    ax1.plot(s[m], V_vi[m], "s--", ms=3, label="value iteration V*")
    ax1.plot(s[m], V_pi[m], "x:", ms=5, label="policy iteration V^π*")
    ax1.set_xlabel("customers waiting, s"); ax1.set_ylabel("V(s)"); ax1.legend(); ax1.grid(alpha=0.3)
    ax1.set_title("Three methods agree (zoom s ≤ 40)")
    ax2.step(s[m], pol_t[0][m] + 0.04, where="mid", label="enumeration π_0")
    ax2.step(s[m], pol_vi[m], where="mid", label="value iteration")
    ax2.step(s[m], pol_pi[m] - 0.04, where="mid", label="policy iteration")
    ax2.set_yticks([0, 1], ["wait", "dispatch"]); ax2.set_xlabel("customers waiting, s"); ax2.legend(); ax2.grid(alpha=0.3)
    ax2.set_title("Optimal policies (offset for visibility)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "compare_methods.png"), dpi=150); plt.close(fig)

    # Supporting: value-iteration convergence is geometric with rate gamma
    fig, ax = plt.subplots(figsize=(8, 4))
    k = np.arange(1, len(hist) + 1)
    ax.semilogy(k, hist, lw=2, label="‖V_k − V_{k−1}‖∞")
    ax.semilogy(k, hist[0] * mdp.gamma ** (k - 1), "--", label="γ^k reference")
    ax.set_xlabel("iteration k"); ax.set_ylabel("sup-norm change"); ax.legend(); ax.grid(alpha=0.3)
    ax.set_title("Value iteration convergence")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "value_iteration_convergence.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
