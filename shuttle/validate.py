"""Validation experiments for the shuttle MDP solvers. Each test states what theory predicts and
prints the measured number next to it; results go to results/shuttle/validation.json and figures.

    python shuttle/validate.py

T1  agreement     enumeration (T=500), value iteration and policy iteration give the same V and policy;
                  |V_0^T - V*| must be below the theoretical bound gamma^T * max|V*|
T2  Bellman       V* is a fixed point: max |T V* - V*| ~ 0; V_T = V* makes enumeration return V* for any T
T3  PI monotone   policy iteration never makes a policy worse: V^{pi_{k+1}} <= V^{pi_k} for every state
T4  Monte Carlo   simulating pi* in the stochastic environment reproduces V*(s): per-state |z| below the
                  Bonferroni bound for 6 states and pooled sum z^2 ~ chi2_6 not rejected at 1%
T5  deterministic with A_t = 3 always the dynamics are deterministic; one simulated trajectory must equal
                  the linear-solve value exactly
T6  limits        c_f = 0 -> dispatch whenever s > 0; c_f huge / c_h = 0 / gamma = 0 -> never dispatch
T7  monotone      threshold rises with c_f, falls with c_h; V(s) is non-decreasing in s
T8  cap binds?    raising s_max from 200 to 400 leaves V and pi* unchanged on every s <= 200: under pi*
                  the cap is never reached, so "turned away at no cost" does not affect the results
T9  VI start      value iteration converges to the same V* from very different V_0
T10 horizon       enumeration threshold at t=0 for growing T converges to the stationary threshold
T11 trace         first 10 steps of pi* from s=0: state, arrivals, action, cost, V
T12 closed forms  model-independent hand-derived numbers: deterministic-cycle value, never/always-dispatch
                  values, last-period value V_{T-1}(s) = c_h s, uncapped never-dispatch bound
T13 robustness    Q-value margin at the threshold and the threshold under a very loose VI tolerance
T4b calibration   T4 repeated with 40 seeds: z-scores ~ N(0,1), Bonferroni rejections ~5% of runs
T14 cost timing   holding cost charged after arrivals (V shifts by c_h E[A]/(1-g), same policy) or on s
                  before the dispatch: does the optimal threshold change?
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mdp import ShuttleMDP, enumeration, policy_iteration, threshold, value_iteration

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "shuttle")
results = {}


def report(name, ok, **info):
    results[name] = {"pass": bool(ok), **info}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: " + ", ".join(f"{k}={v}" for k, v in info.items()))


def simulate(mdp, policy, s0, n_paths, horizon, rng):
    """Discounted cost of n_paths independent trajectories of `policy` starting at s0."""
    s = np.full(n_paths, s0)
    total = np.zeros(n_paths)
    disc = 1.0
    for _ in range(horizon):
        a = policy[s]
        total += disc * mdp.cost[a, s]
        A = rng.choice(mdp.arrivals, size=n_paths, p=mdp.probs)
        s = np.minimum(mdp.remaining(s, a) + A, mdp.s_max)
        disc *= mdp.gamma
    return total


def main():
    os.makedirs(OUT, exist_ok=True)
    rng_mc, rng_start, rng_trace = (np.random.default_rng(k) for k in (1, 2, 3))
    mdp = ShuttleMDP()
    T = 500
    V_enum, pol_t = enumeration(mdp, T)
    V_vi, pol_vi, it_vi, _ = value_iteration(mdp, eps=1e-8)
    V_pi, pol_pi, it_pi, pi_values = policy_iteration(mdp)

    # T1
    bound = mdp.gamma ** T * np.max(np.abs(V_pi))
    d_enum = np.max(np.abs(V_enum - V_pi))
    d_vi = np.max(np.abs(V_vi - V_pi))
    report("T1_agreement", d_enum <= bound + 1e-8 and d_vi < 1e-6 and
           np.array_equal(pol_t[0], pol_pi) and np.array_equal(pol_vi, pol_pi),
           max_diff_enum_vs_pi=f"{d_enum:.2e}", theory_bound=f"{bound:.2e}", max_diff_vi_vs_pi=f"{d_vi:.2e}",
           thresholds=[threshold(pol_t[0]), threshold(pol_vi), threshold(pol_pi)])

    # T2
    resid = np.max(np.abs(mdp.q_values(V_pi).min(axis=0) - V_pi))
    V_fix, _ = enumeration(mdp, 37, V_T=V_pi)
    report("T2_bellman_fixed_point", resid < 1e-8 and np.max(np.abs(V_fix - V_pi)) < 1e-8,
           bellman_residual=f"{resid:.2e}", enum_from_VT_eq_Vstar_diff=f"{np.max(np.abs(V_fix - V_pi)):.2e}")

    # T3
    diffs = [float(np.max(b - a)) for a, b in zip(pi_values, pi_values[1:])]
    report("T3_policy_iteration_monotone", all(d <= 1e-8 for d in diffs), iterations=it_pi,
           max_increase_per_iteration=[f"{d:.1e}" for d in diffs],
           V0_per_iteration=[round(float(v[0]), 2) for v in pi_values])

    # T4
    # 400-step horizon: truncation error gamma^400 * max V ~ 1e-6, negligible next to the MC error.
    mc, zs = {}, []
    for s0 in (0, 12, 13, 50, 150, 200):
        c = simulate(mdp, pol_pi, s0, 20000, 400, rng_mc)
        mean, se = c.mean(), c.std(ddof=1) / np.sqrt(len(c))
        z = float((mean - V_pi[s0]) / se)
        zs.append(z)
        mc[s0] = {"V*": round(float(V_pi[s0]), 2), "MC_mean": round(float(mean), 2), "CI95": round(float(1.96 * se), 2),
                  "z": round(z, 2)}
    chi2 = float(np.sum(np.square(zs)))
    p_chi2 = float(np.exp(-chi2 / 2) * (1 + chi2 / 2 + (chi2 / 2) ** 2 / 2))  # chi2 survival function, 6 dof
    ok = max(abs(z) for z in zs) < 2.64 and p_chi2 > 0.01  # 2.64 = Bonferroni 95% bound for 6 tests
    # A suboptimal policy must cost more in simulation too (dispatch threshold 25 instead of 13)
    pol_bad = (mdp.S >= 25).astype(int)
    c_bad = simulate(mdp, pol_bad, 0, 20000, 400, rng_mc).mean()
    report("T4_monte_carlo", ok and c_bad > V_pi[0], per_state=mc, pooled_chi2_6dof=round(chi2, 2),
           p_value=round(p_chi2, 3),
           MC_cost_threshold25_from_0=round(float(c_bad), 2), exact_threshold25=round(float(mdp.evaluate(pol_bad)[0]), 2))

    # T5
    det = ShuttleMDP(arrivals=[3], probs=[1.0])
    Vd, pold, _, _ = policy_iteration(det)
    s, total, disc, path = 0, 0.0, 1.0, []
    for _ in range(800):
        a = pold[s]; path.append((int(s), int(a)))
        total += disc * det.cost[a, s]; disc *= det.gamma
        s = min(det.remaining(s, a) + 3, det.s_max)
    th = threshold(pold)
    # Hand derivation: the queue visits 0, then cycles 3, 6, 9, 12, 15 (dispatch at 15, the first multiple of 3
    # that is >= 13), costing 6, 12, 18, 24, 100 per cycle, so V(0) = gamma * (6 + 12g + 18g^2 + 24g^3 + 100g^4) / (1 - g^5)
    g = det.gamma
    closed = g * (6 + 12 * g + 18 * g ** 2 + 24 * g ** 3 + 100 * g ** 4) / (1 - g ** 5)
    report("T5_deterministic_arrivals", abs(total - Vd[0]) < 1e-6 and abs(closed - Vd[0]) < 1e-6, threshold=th,
           closed_form_V0=round(closed, 6), simulated_V0=round(total, 6), linear_solve_V0=round(float(Vd[0]), 6),
           first_states=[p[0] for p in path[:12]], first_actions=[int(p[1]) for p in path[:12]])

    # T6
    lim = {}
    m = ShuttleMDP(c_f=0.0); _, p, _, _ = policy_iteration(m); lim["c_f=0"] = threshold(p)
    m = ShuttleMDP(c_f=1e7); _, p, _, _ = policy_iteration(m); lim["c_f=1e7"] = threshold(p)
    m = ShuttleMDP(c_h=0.0); v, p, _, _ = policy_iteration(m); lim["c_h=0"] = threshold(p); vmax_ch0 = float(np.max(np.abs(v)))
    m = ShuttleMDP(gamma=0.0); _, p, _, _ = policy_iteration(m); lim["gamma=0"] = threshold(p)
    report("T6_limit_cases", lim["c_f=0"] == 1 and lim["c_f=1e7"] is None and lim["c_h=0"] is None
           and vmax_ch0 == 0 and lim["gamma=0"] is None, thresholds=lim, max_V_when_c_h_0=vmax_ch0,
           expected="c_f=0 -> 1 (s=0 is a tie, broken towards waiting); c_f huge, c_h=0 -> never; gamma=0 -> "
                    "never because the myopic cost 100 + 2(s-15)^+ > 2s for every s")

    # T7
    cfs = [0, 10, 25, 50, 100, 200, 400, 800]
    chs = [0.5, 1, 2, 4, 8]
    grid = np.full((len(chs), len(cfs)), np.nan)
    for i, ch in enumerate(chs):
        for j, cf in enumerate(cfs):
            _, p, _, _ = policy_iteration(ShuttleMDP(c_f=cf, c_h=ch))
            th_ = threshold(p)
            grid[i, j] = np.nan if th_ is None else th_
    g = np.nan_to_num(grid, nan=10_000)
    mono_cf = bool(np.all(np.diff(g, axis=1) >= 0))
    mono_ch = bool(np.all(np.diff(g, axis=0) <= 0))
    v_mono = bool(np.all(np.diff(V_pi) >= -1e-9))
    single_switch = bool(np.all(np.diff(pol_pi) >= 0))
    report("T7_monotonicity", mono_cf and mono_ch and v_mono and single_switch,
           threshold_nondecreasing_in_c_f=mono_cf, threshold_nonincreasing_in_c_h=mono_ch,
           V_nondecreasing_in_s=v_mono, policy_is_threshold=single_switch)
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(grid, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(cfs)), cfs); ax.set_yticks(range(len(chs)), chs)
    ax.set_xlabel("dispatch cost $c_f$"); ax.set_ylabel("holding cost $c_h$")
    for i in range(len(chs)):
        for j in range(len(cfs)):
            never = np.isnan(grid[i, j])
            ax.text(j, i, "never" if never else int(grid[i, j]), ha="center", va="center",
                    color="k" if never else "w", fontsize=9)
    ax.set_title("Optimal dispatch threshold (policy iteration) vs costs")
    fig.colorbar(im, ax=ax, label="threshold s")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "validation_threshold_sensitivity.png"), dpi=150); plt.close(fig)

    # T8
    big = ShuttleMDP(s_max=400)
    Vb, pb, _, _ = policy_iteration(big)
    d = np.max(np.abs(Vb[:201] - V_pi))
    report("T8_cap_never_binds_under_optimal_policy", d < 1e-6 and threshold(pb) == threshold(pol_pi),
           max_diff_V_on_all_s_le_200=f"{d:.2e}", threshold_smax400=threshold(pb),
           note="the actual boundary behaviour is checked against closed forms in T12")

    # T9
    starts = {"zeros": np.zeros(201), "constant_1e5": np.full(201, 1e5), "random": rng_start.uniform(-1e4, 1e4, 201)}
    finals = {k: value_iteration(mdp, eps=1e-8, V0=v0) for k, v0 in starts.items()}
    spread = max(np.max(np.abs(f[0] - V_pi)) for f in finals.values())
    report("T9_value_iteration_start", spread < 1e-6, max_diff_to_Vstar=f"{spread:.2e}",
           iterations={k: f[2] for k, f in finals.items()})

    # T10
    horizon = {}
    for Th in (1, 2, 3, 4, 5, 10, 20, 50, 100, 500):
        _, pt = enumeration(mdp, Th)
        horizon[Th] = threshold(pt[0])
    report("T10_horizon_effect", horizon[1] is None and horizon[500] == threshold(pol_pi), threshold_at_t0_by_T=horizon,
           note="T=1: dispatching never pays in the last period (c_f=100 > c_h*K=30)")
    last = {t: threshold(pol_t[t]) for t in range(T - 12, T)}
    results["enumeration_threshold_last_epochs"] = last
    fig, ax = plt.subplots(figsize=(8, 4))
    ts = list(last)
    ax.plot(ts, [np.nan if last[t] is None else last[t] for t in ts], "o-", lw=2, label="threshold of π_t")
    never_t = [t for t in ts if last[t] is None]
    ax.plot(never_t, [11.5] * len(never_t), "x", color="C3", ms=9, mew=2, label="never dispatch")
    ax.set_xlim(ts[0] - 0.5, ts[-1] + 0.5); ax.set_ylim(11, 14.5)
    ax.set_xlabel("decision epoch t (horizon T = 500, decisions t = 0..499)"); ax.set_ylabel("dispatch threshold")
    ax.legend(loc="upper left")
    last13 = max(t for t in range(T) if threshold(pol_t[t]) == 13 and all(threshold(pol_t[u]) == 13 for u in range(t)))
    ax.set_title(f"Enumeration: end-of-horizon effect (threshold is 13 for all t ≤ {last13})")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "enumeration_threshold_vs_t.png"), dpi=150); plt.close(fig)

    # T11
    s, trace = 0, []
    for t in range(10):
        a = int(pol_pi[s]); A = int(rng_trace.choice(mdp.arrivals, p=mdp.probs))
        nxt = int(min(mdp.remaining(s, a) + A, mdp.s_max))
        trace.append({"t": t, "s": int(s), "V*(s)": round(float(V_pi[s]), 2), "action": a,
                      "cost": float(mdp.cost[a, s]), "arrivals": A, "next_s": nxt})
        s = nxt
    results["T11_trace_first_10_steps"] = trace
    print("T11 trace (first 10 steps of pi* from s=0):")
    for r in trace:
        print("   ", r)

    # T12: numbers derived by hand, independent of the transition matrix and solvers
    g, ch, cf, K = mdp.gamma, mdp.c_h, mdp.c_f, mdp.K
    never = np.zeros(len(mdp.S), dtype=int)
    always = np.ones(len(mdp.S), dtype=int)
    V_never, V_always = mdp.evaluate(never), mdp.evaluate(always)
    V_last, _ = enumeration(mdp, 1)
    checks = {
        # at the cap with no dispatch the queue stays at 200 forever
        "V_never(200) = c_h*200/(1-g)": (float(V_never[200]), ch * 200 / (1 - g)),
        # always dispatching from s <= K empties the queue, arrivals (<= 5 <= K) keep it <= K
        "V_always(s<=K) = c_f/(1-g)": (float(np.max(np.abs(V_always[:K + 1] - cf / (1 - g)))) + cf / (1 - g),
                                       cf / (1 - g)),
        # last period: dispatch costs 100 + 2(s-15)^+ >= 2s for all s, so V_{T-1}(s) = c_h s
        "max |V_{T-1}(s) - c_h s|": (float(np.max(np.abs(V_last - ch * mdp.S))), 0.0),
    }
    ok = all(abs(a - b) < 1e-6 for a, b in checks.values())
    # without a cap the queue after t periods has mean 3t, so never dispatching costs sum g^t c_h 3t = 3 c_h g/(1-g)^2;
    # the cap can only lower that (fewer people charged), so the capped value must be smaller
    uncapped = 3 * ch * g / (1 - g) ** 2
    ok &= V_never[0] < uncapped
    report("T12_closed_forms", ok, **{k: f"{a:.6f} vs {b:.6f}" for k, (a, b) in checks.items()},
           V_never_0_capped=round(float(V_never[0]), 2), V_never_0_uncapped_closed_form=round(uncapped, 2))

    # T13: how robust is the threshold? Q-gap around it and VI with a very loose tolerance
    Q = mdp.q_values(V_pi)
    th = threshold(pol_pi)
    loose = {eps: threshold(value_iteration(mdp, eps=eps)[1]) for eps in (100.0, 10.0, 1.0, 1e-6)}
    report("T13_threshold_robustness", all(v == th for v in loose.values()),
           Q_wait_minus_Q_dispatch={int(k): round(float(Q[0, k] - Q[1, k]), 2) for k in (th - 1, th)},
           threshold_by_VI_eps=loose)

    # T4b: is the Monte Carlo check calibrated? Repeat it over 40 seeds; under a correct solver the
    # z-scores are ~N(0, 1) and the per-run Bonferroni rule rejects in about 5% of runs.
    zs, rejections = [], 0
    for seed in range(40):
        r = np.random.default_rng(1000 + seed)
        run = []
        for s0 in (0, 12, 13, 50, 150, 200):
            c = simulate(mdp, pol_pi, s0, 5000, 400, r)
            run.append((c.mean() - V_pi[s0]) / (c.std(ddof=1) / np.sqrt(len(c))))
        zs += run
        rejections += int(max(abs(z) for z in run) >= 2.64)
    zs = np.array(zs)
    report("T4b_monte_carlo_calibration", abs(zs.mean()) < 3 / np.sqrt(len(zs)) and 0.8 < zs.std() < 1.2,
           runs=40, z_mean=round(float(zs.mean()), 3), z_std=round(float(zs.std()), 3),
           runs_rejected_by_bonferroni=f"{rejections}/40 (expected about 2)")

    # T14: does the answer depend on when the holding cost is charged? Two alternative readings of
    # "cost per customer left waiting (incurred after dispatch)".
    after_arrivals = ShuttleMDP()
    after_arrivals.cost = after_arrivals.cost + after_arrivals.c_h * float(np.dot(after_arrivals.arrivals, after_arrivals.probs))
    Va, pa, _, _ = policy_iteration(after_arrivals)
    before_dispatch = ShuttleMDP()
    before_dispatch.cost = before_dispatch.c_f * np.array([[0.0], [1.0]]) + before_dispatch.c_h * before_dispatch.S[None, :]
    Vb2, pb2, _, _ = policy_iteration(before_dispatch)
    shift = Va - V_pi
    expected_shift = mdp.c_h * 3.0 / (1 - mdp.gamma)  # c_h E[A] / (1 - gamma), E[A] = 3
    report("T14_cost_timing", threshold(pa) == threshold(pol_pi) and np.allclose(shift, expected_shift, atol=1e-6),
           threshold_holding_after_arrivals=threshold(pa), V_shift=f"{shift.min():.4f}..{shift.max():.4f}",
           expected_shift=round(expected_shift, 4), threshold_holding_on_s_before_dispatch=threshold(pb2),
           V0_holding_on_s_before_dispatch=round(float(Vb2[0]), 2))

    with open(os.path.join(OUT, "validation.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    n_fail = sum(1 for v in results.values() if isinstance(v, dict) and v.get("pass") is False)
    print(f"\n{n_fail} test(s) failed")


if __name__ == "__main__":
    main()
